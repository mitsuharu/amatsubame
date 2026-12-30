import AmatsubameBackend
import AmatsubameCore
// GPU バックエンド上で GatedDeltaNet の Conv1D 履歴と再帰状態 S（約 2 MB/層）を
// VRAM 常駐させ、トークン毎の 120 MB PCIe 往復をゼロにする内部ホルダ。
import Foundation

// GPU バックエンド上で full_attention 層の KV キャッシュと Indexer Key を VRAM 常駐させ、
// 密アテンション範囲（totalKVLen <= indexerBudget）のトークン毎 PCIe 往復をゼロにするホルダ。

// 投機的デコードの検証バッチ内で各トークン位置の直後に記録する再帰状態スナップショット。
// KV キャッシュは切り詰め（truncate）で巻き戻せるが、GatedDeltaNet SSM と PLE は不可逆なため
// トークン単位のスナップショットから正確に復元する。

// 1 つの full_attention 層の KV キャッシュと Lightning Indexer Key の生バイトスナップショット。
// Radix Tree の異セッション復元およびディスク永続化で共通利用する。

// 全 10 Full Attention 層の KV/Indexer + 全 30 GatedDeltaNet SSM + Layer 1 PLE を
// 完全に自己完結で保持するスナップショット。
// 異なるセッション・ブランチ間での切替やサーバー再起動後のディスク復元をビット一致で実現する。

// GPU バックエンド上で Layer 1 PLE の dilated conv1d 履歴を VRAM 常駐させ、
// 毎トークンのホスト往復・フェンス同期をゼロにするホルダ。

// Qwen4 全体の推論状態キャッシュ（full_attention の KV、linear_attention の SSM、Layer 1 PLE）。
public final class DeltaNetDeviceStateBox: @unchecked Sendable {
  public struct LayerDeviceState {
    public let convHistory: TensorView
    public let recurrentState: TensorView
  }

  private static let maxPooledDeferredPerLayer = 3

  private let backend: any ComputeBackend
  private let lock = NSLock()
  private var states: [Int: LayerDeviceState] = [:]
  private var convHistoryAlts: [Int: TensorView] = [:]
  private var snapshots: [Int: [LayerDeviceState]] = [:]
  private var deferredPool: [Int: [LayerDeviceState]] = [:]
  private var activeDeferred: [Int: [Int: LayerDeviceState]] = [:]

  public init(backend: any ComputeBackend) {
    self.backend = backend
  }

  deinit {
    clear()
  }

  public var hasSnapshots: Bool {
    lock.lock()
    defer { lock.unlock() }
    return !snapshots.isEmpty
  }

  public func getOrCreate(
    layerIndex: Int,
    initial: GatedDeltaNetState
  ) throws -> LayerDeviceState {
    lock.lock()
    if let existing = states[layerIndex] {
      lock.unlock()
      return existing
    }
    lock.unlock()

    let histShape = try TensorShape([initial.convDim, max(initial.convHistoryLength, 1)])
    let convHistView: TensorView
    if initial.convHistoryLength == 0 || initial.isConvHistoryZero {
      convHistView = try backend.allocateZeroedTensor(shape: histShape, usage: .state)
    } else {
      convHistView = try backend.uploadFloat32(
        initial.convHistory, shape: histShape, usage: .state)
    }
    let stateShape = try TensorShape([initial.numVHeads, initial.headKDim, initial.headVDim])
    let stateView: TensorView
    do {
      if initial.isRecurrentStateZero {
        stateView = try backend.allocateZeroedTensor(shape: stateShape, usage: .state)
      } else {
        stateView = try backend.uploadFloat32(
          initial.recurrentState, shape: stateShape, usage: .state)
      }
    } catch {
      backend.release(convHistView.buffer)
      throw error
    }
    let created = LayerDeviceState(convHistory: convHistView, recurrentState: stateView)
    lock.lock()
    if let existing = states[layerIndex] {
      lock.unlock()
      backend.release(convHistView.buffer)
      backend.release(stateView.buffer)
      return existing
    }
    states[layerIndex] = created
    lock.unlock()
    return created
  }

  // 融合 Conv1D + GatedDeltaNet カーネルでレースフリー更新するための裏 convHistory バッファを遅延確保する。
  // 1 層あたり 96 KiB（30 層計 ~2.8 MiB）の追加 VRAM で 30 ディスパッチ・30 フルバリア・convOut 往復を撤廃する。
  public func getOrCreateConvHistoryAlt(layerIndex: Int) throws -> TensorView? {
    lock.lock()
    guard let current = states[layerIndex] else {
      lock.unlock()
      return nil
    }
    if let existingAlt = convHistoryAlts[layerIndex],
      existingAlt.shape == current.convHistory.shape
    {
      lock.unlock()
      return existingAlt
    }
    let oldAlt = convHistoryAlts.removeValue(forKey: layerIndex)
    lock.unlock()

    if let oldAlt {
      backend.release(oldAlt.buffer)
    }
    let created = try backend.allocateTensor(shape: current.convHistory.shape, usage: .state)
    lock.lock()
    if let raced = convHistoryAlts[layerIndex], raced.shape == current.convHistory.shape {
      lock.unlock()
      backend.release(created.buffer)
      return raced
    }
    convHistoryAlts[layerIndex] = created
    lock.unlock()
    return created
  }

  // 融合カーネルが convHistoryAlt へ書き出した最新履歴を現在状態と O(1) ポインタ交換する。
  public func swapConvHistoryWithAlt(layerIndex: Int) {
    lock.lock()
    defer { lock.unlock() }
    guard let current = states[layerIndex], let alt = convHistoryAlts[layerIndex] else {
      return
    }
    states[layerIndex] = LayerDeviceState(
      convHistory: alt, recurrentState: current.recurrentState)
    convHistoryAlts[layerIndex] = current.convHistory
  }

  public func syncLayerToHost(layerIndex: Int, into state: inout GatedDeltaNetState) throws {
    lock.lock()
    let existing = states[layerIndex]
    lock.unlock()
    guard let existing else { return }
    if state.convHistoryLength > 0 {
      state.convHistory = try backend.downloadFloat32(existing.convHistory)
    }
    state.recurrentState = try backend.downloadFloat32(existing.recurrentState)
  }

  // デバイス上の全 GatedDeltaNet 層の convHistory と recurrentState を単一 downloadBatch で一括回収する。
  // 個別 downloadFloat32 による 60 回の同期フェンス往復を GPU あたり 1 回へ集約する。
  public func syncAllLayersToHost(into hostStates: inout [Int: GatedDeltaNetState]) throws {
    lock.lock()
    let snapshotEntries = states
    lock.unlock()
    guard !snapshotEntries.isEmpty else { return }

    struct TargetSlot {
      let layerIndex: Int
      let isConvHistory: Bool
      let elementCount: Int
    }

    var segments: [BufferDownloadSegment] = []
    var slots: [TargetSlot] = []
    segments.reserveCapacity(snapshotEntries.count * 2)
    slots.reserveCapacity(snapshotEntries.count * 2)

    for layerIdx in snapshotEntries.keys.sorted() {
      guard let dev = snapshotEntries[layerIdx], let host = hostStates[layerIdx] else { continue }
      if host.convHistoryLength > 0 {
        let count = dev.convHistory.shape.elementCount
        segments.append(
          BufferDownloadSegment(
            buffer: dev.convHistory.buffer,
            offset: dev.convHistory.byteOffset,
            byteCount: count * MemoryLayout<Float>.size
          )
        )
        slots.append(TargetSlot(layerIndex: layerIdx, isConvHistory: true, elementCount: count))
      }
      let recCount = dev.recurrentState.shape.elementCount
      segments.append(
        BufferDownloadSegment(
          buffer: dev.recurrentState.buffer,
          offset: dev.recurrentState.byteOffset,
          byteCount: recCount * MemoryLayout<Float>.size
        )
      )
      slots.append(TargetSlot(layerIndex: layerIdx, isConvHistory: false, elementCount: recCount))
    }

    guard !segments.isEmpty else { return }
    let blobs = try backend.downloadBatch(segments)
    for (slot, blob) in zip(slots, blobs) {
      var floats = [Float](repeating: 0, count: slot.elementCount)
      floats.withUnsafeMutableBytes { dst in
        blob.withUnsafeBytes { src in
          if src.count == dst.count {
            dst.copyMemory(from: src)
          }
        }
      }
      if slot.isConvHistory {
        hostStates[slot.layerIndex]?.convHistory = floats
      } else {
        hostStates[slot.layerIndex]?.recurrentState = floats
      }
    }
  }

  // 投機的デコード検証バッチ用のスナップショットバッファ（count 個）を事前確保して返す。
  public func ensureSnapshotBuffers(layerIndex: Int, count: Int) throws -> [LayerDeviceState] {
    if count <= 0 { return [] }
    lock.lock()
    guard let current = states[layerIndex] else {
      lock.unlock()
      return []
    }
    var layerSnaps = snapshots[layerIndex] ?? []
    lock.unlock()

    while layerSnaps.count < count {
      let histBuf = try backend.allocateTensor(shape: current.convHistory.shape, usage: .state)
      let stateBuf: TensorView
      do {
        stateBuf = try backend.allocateTensor(shape: current.recurrentState.shape, usage: .state)
      } catch {
        backend.release(histBuf.buffer)
        throw error
      }
      layerSnaps.append(LayerDeviceState(convHistory: histBuf, recurrentState: stateBuf))
    }

    lock.lock()
    snapshots[layerIndex] = layerSnaps
    lock.unlock()
    return Array(layerSnaps.prefix(count))
  }

  // Conv1D 履歴のみ（96 KiB）をスナップショットスロットへコピーする。
  // 再帰状態 S（2 MiB）は gatedDeltaNetRecurrenceWithSnapshots が直接書き出すためコピー不要。
  public func captureConvHistorySnapshot(layerIndex: Int, slotIndex: Int) throws {
    let snaps = try ensureSnapshotBuffers(layerIndex: layerIndex, count: slotIndex + 1)
    lock.lock()
    guard let current = states[layerIndex], slotIndex < snaps.count else {
      lock.unlock()
      return
    }
    lock.unlock()
    try backend.copyTensorSlice(
      srcK: current.convHistory,
      srcV: nil,
      dstK: snaps[slotIndex].convHistory.buffer,
      dstV: nil,
      dstElementOffset: 0
    )
  }

  // 投機的デコード検証バッチ内の各位置 t の直後に、GPU->GPU コピーのみで
  // Conv1D 履歴と再帰状態 S のスナップショットを保存する（PCIe 転送ゼロ）。
  public func captureSnapshot(layerIndex: Int, slotIndex: Int) throws {
    let snaps = try ensureSnapshotBuffers(layerIndex: layerIndex, count: slotIndex + 1)
    lock.lock()
    guard let current = states[layerIndex], slotIndex < snaps.count else {
      lock.unlock()
      return
    }
    lock.unlock()

    let target = snaps[slotIndex]
    try backend.copyTensorSlice(
      srcK: current.convHistory,
      srcV: nil,
      dstK: target.convHistory.buffer,
      dstV: nil,
      dstElementOffset: 0
    )
    try backend.copyTensorSlice(
      srcK: current.recurrentState,
      srcV: nil,
      dstK: target.recurrentState.buffer,
      dstV: nil,
      dstElementOffset: 0
    )
  }

  // 棄却発生時に GPU スナップショットスロット slotIndex と現在状態を O(1) バッファポインタ交換で
  // 即座に復元する（30 層 × 2 MiB の GPU コピーを完全ゼロ化）。
  public func restoreAllFromSnapshot(slotIndex: Int) throws -> Bool {
    lock.lock()
    defer { lock.unlock() }
    let expectedCount = states.count
    guard expectedCount > 0, slotIndex >= 0 else {
      return false
    }
    for layerIdx in states.keys {
      guard let layerSnaps = snapshots[layerIdx], slotIndex < layerSnaps.count else {
        return false
      }
    }
    for layerIdx in states.keys {
      guard let current = states[layerIdx], var layerSnaps = snapshots[layerIdx] else {
        continue
      }
      let restored = layerSnaps[slotIndex]
      layerSnaps[slotIndex] = current
      states[layerIdx] = restored
      snapshots[layerIdx] = layerSnaps
    }
    return true
  }

  // ホスト側スナップショットから既存の GPU バッファへ直接上書き復元する（VRAM 再確保を回避）。
  public func restoreAllFromHost(_ hostStates: [Int: GatedDeltaNetState]) throws -> Bool {
    lock.lock()
    let entries = Array(states)
    lock.unlock()
    for (layerIdx, current) in entries {
      guard let host = hostStates[layerIdx] else { return false }
      let expectedHistCount =
        host.convHistoryLength > 0 ? host.convHistoryElementCount : host.convDim
      guard expectedHistCount == current.convHistory.shape.elementCount,
        host.recurrentElementCount == current.recurrentState.shape.elementCount
      else {
        return false
      }
      if host.convHistoryLength == 0 || host.isConvHistoryZero {
        try backend.clearBuffer(
          current.convHistory.buffer,
          offset: current.convHistory.byteOffset,
          byteCount: expectedHistCount * MemoryLayout<Float>.size
        )
      } else {
        let histData = host.convHistory
        guard histData.count == expectedHistCount else { return false }
        try histData.withUnsafeBytes { raw in
          try backend.upload(
            raw, to: current.convHistory.buffer, offset: current.convHistory.byteOffset)
        }
      }
      if host.isRecurrentStateZero {
        try backend.clearBuffer(
          current.recurrentState.buffer,
          offset: current.recurrentState.byteOffset,
          byteCount: host.recurrentElementCount * MemoryLayout<Float>.size
        )
      } else {
        let recData = host.recurrentState
        guard recData.count == host.recurrentElementCount else { return false }
        try recData.withUnsafeBytes { raw in
          try backend.upload(
            raw, to: current.recurrentState.buffer, offset: current.recurrentState.byteOffset)
        }
      }
    }
    return true
  }

  private func recycleDeferredMap(_ map: [Int: LayerDeviceState]) {
    guard !map.isEmpty else { return }
    var toRelease: [LayerDeviceState] = []
    lock.lock()
    for (layerIdx, entry) in map {
      var pool = deferredPool[layerIdx] ?? []
      if states[layerIdx] != nil && pool.count < Self.maxPooledDeferredPerLayer {
        pool.append(entry)
        deferredPool[layerIdx] = pool
      } else {
        toRelease.append(entry)
      }
    }
    lock.unlock()
    for entry in toRelease {
      backend.release(entry.convHistory.buffer)
      backend.release(entry.recurrentState.buffer)
    }
  }

  // TTFT 区間や Decode ストリーミング中に PCIe 転送・フェンス待機を発生させず、
  // 再利用プール上の VRAM バッファへ GPU->GPU コピーのみで境界状態を退避する。
  public func captureDeferredCheckpoint(slotId: Int) throws {
    lock.lock()
    let entries = Array(states).sorted { $0.key < $1.key }
    lock.unlock()
    guard !entries.isEmpty else { return }

    var capturedForSlot: [Int: LayerDeviceState] = [:]
    capturedForSlot.reserveCapacity(entries.count)
    do {
      for (layerIdx, current) in entries {
        let target: LayerDeviceState
        lock.lock()
        if var pool = deferredPool[layerIdx], !pool.isEmpty {
          let reused = pool.removeLast()
          deferredPool[layerIdx] = pool
          lock.unlock()
          if reused.convHistory.shape == current.convHistory.shape
            && reused.recurrentState.shape == current.recurrentState.shape
          {
            target = reused
          } else {
            backend.release(reused.convHistory.buffer)
            backend.release(reused.recurrentState.buffer)
            let histBuf = try backend.allocateTensor(
              shape: current.convHistory.shape, usage: .state)
            do {
              let stateBuf = try backend.allocateTensor(
                shape: current.recurrentState.shape, usage: .state)
              target = LayerDeviceState(convHistory: histBuf, recurrentState: stateBuf)
            } catch {
              backend.release(histBuf.buffer)
              throw error
            }
          }
        } else {
          lock.unlock()
          let histBuf = try backend.allocateTensor(shape: current.convHistory.shape, usage: .state)
          do {
            let stateBuf = try backend.allocateTensor(
              shape: current.recurrentState.shape, usage: .state)
            target = LayerDeviceState(convHistory: histBuf, recurrentState: stateBuf)
          } catch {
            backend.release(histBuf.buffer)
            throw error
          }
        }
        capturedForSlot[layerIdx] = target
        try backend.copyTensorSlice(
          srcK: current.convHistory,
          srcV: nil,
          dstK: target.convHistory.buffer,
          dstV: nil,
          dstElementOffset: 0
        )
        try backend.copyTensorSlice(
          srcK: current.recurrentState,
          srcV: nil,
          dstK: target.recurrentState.buffer,
          dstV: nil,
          dstElementOffset: 0
        )
      }
    } catch {
      recycleDeferredMap(capturedForSlot)
      throw error
    }

    lock.lock()
    let replaced = activeDeferred.updateValue(capturedForSlot, forKey: slotId)
    lock.unlock()
    if let replaced {
      recycleDeferredMap(replaced)
    }
  }

  // 現在状態と遅延退避スロットを単一 downloadBatch で一括回収し、使用済みスロットをプールへ返却する。
  public func downloadCurrentAndDeferred(
    includeCurrent: Bool,
    currentHost: inout [Int: GatedDeltaNetState],
    deferredSlotIds: [Int],
    deferredHosts: inout [Int: [Int: GatedDeltaNetState]]
  ) throws {
    lock.lock()
    let currentEntries = includeCurrent ? states : [:]
    var takenDeferred: [Int: [Int: LayerDeviceState]] = [:]
    for sid in deferredSlotIds {
      if let map = activeDeferred.removeValue(forKey: sid) {
        takenDeferred[sid] = map
      }
    }
    lock.unlock()
    defer {
      for map in takenDeferred.values {
        recycleDeferredMap(map)
      }
    }

    struct TargetSlot {
      let deferredSlotId: Int?
      let layerIndex: Int
      let isConvHistory: Bool
      let elementCount: Int
    }

    var segments: [BufferDownloadSegment] = []
    var slots: [TargetSlot] = []
    let estimatedPairs =
      currentEntries.count * 2 + takenDeferred.values.reduce(0) { $0 + $1.count * 2 }
    guard estimatedPairs > 0 else { return }
    segments.reserveCapacity(estimatedPairs)
    slots.reserveCapacity(estimatedPairs)

    if includeCurrent {
      for layerIdx in currentEntries.keys.sorted() {
        guard let dev = currentEntries[layerIdx], let host = currentHost[layerIdx] else { continue }
        if host.convHistoryLength > 0 {
          let count = dev.convHistory.shape.elementCount
          segments.append(
            BufferDownloadSegment(
              buffer: dev.convHistory.buffer,
              offset: dev.convHistory.byteOffset,
              byteCount: count * MemoryLayout<Float>.size
            )
          )
          slots.append(
            TargetSlot(
              deferredSlotId: nil, layerIndex: layerIdx, isConvHistory: true, elementCount: count))
        }
        let recCount = dev.recurrentState.shape.elementCount
        segments.append(
          BufferDownloadSegment(
            buffer: dev.recurrentState.buffer,
            offset: dev.recurrentState.byteOffset,
            byteCount: recCount * MemoryLayout<Float>.size
          )
        )
        slots.append(
          TargetSlot(
            deferredSlotId: nil, layerIndex: layerIdx, isConvHistory: false, elementCount: recCount)
        )
      }
    }

    for sid in deferredSlotIds {
      guard let map = takenDeferred[sid] else { continue }
      for layerIdx in map.keys.sorted() {
        guard let dev = map[layerIdx],
          let host = deferredHosts[sid]?[layerIdx] ?? currentHost[layerIdx]
        else { continue }
        if host.convHistoryLength > 0 {
          let count = dev.convHistory.shape.elementCount
          segments.append(
            BufferDownloadSegment(
              buffer: dev.convHistory.buffer,
              offset: dev.convHistory.byteOffset,
              byteCount: count * MemoryLayout<Float>.size
            )
          )
          slots.append(
            TargetSlot(
              deferredSlotId: sid, layerIndex: layerIdx, isConvHistory: true, elementCount: count))
        }
        let recCount = dev.recurrentState.shape.elementCount
        segments.append(
          BufferDownloadSegment(
            buffer: dev.recurrentState.buffer,
            offset: dev.recurrentState.byteOffset,
            byteCount: recCount * MemoryLayout<Float>.size
          )
        )
        slots.append(
          TargetSlot(
            deferredSlotId: sid, layerIndex: layerIdx, isConvHistory: false, elementCount: recCount)
        )
      }
    }

    guard !segments.isEmpty else { return }
    let blobs = try backend.downloadBatch(segments)
    for (slot, blob) in zip(slots, blobs) {
      var floats = [Float](repeating: 0, count: slot.elementCount)
      floats.withUnsafeMutableBytes { dst in
        blob.withUnsafeBytes { src in
          if src.count == dst.count {
            dst.copyMemory(from: src)
          }
        }
      }
      if let sid = slot.deferredSlotId {
        if slot.isConvHistory {
          deferredHosts[sid]?[slot.layerIndex]?.convHistory = floats
        } else {
          deferredHosts[sid]?[slot.layerIndex]?.recurrentState = floats
        }
      } else {
        if slot.isConvHistory {
          currentHost[slot.layerIndex]?.convHistory = floats
        } else {
          currentHost[slot.layerIndex]?.recurrentState = floats
        }
      }
    }
  }

  public func discardDeferredCheckpoints(slotIds: [Int]? = nil) {
    lock.lock()
    let taken: [[Int: LayerDeviceState]]
    if let slotIds {
      taken = slotIds.compactMap { activeDeferred.removeValue(forKey: $0) }
    } else {
      taken = Array(activeDeferred.values)
      activeDeferred.removeAll(keepingCapacity: true)
    }
    lock.unlock()
    for map in taken {
      recycleDeferredMap(map)
    }
  }

  public func invalidateLayer(_ layerIndex: Int) {
    lock.lock()
    let removed = states.removeValue(forKey: layerIndex)
    let removedAlt = convHistoryAlts.removeValue(forKey: layerIndex)
    let removedSnaps = snapshots.removeValue(forKey: layerIndex)
    let removedPool = deferredPool.removeValue(forKey: layerIndex) ?? []
    var removedActive: [LayerDeviceState] = []
    for sid in Array(activeDeferred.keys) {
      if let entry = activeDeferred[sid]?.removeValue(forKey: layerIndex) {
        removedActive.append(entry)
      }
    }
    lock.unlock()
    if let removed {
      backend.release(removed.convHistory.buffer)
      backend.release(removed.recurrentState.buffer)
    }
    if let removedAlt {
      backend.release(removedAlt.buffer)
    }
    if let removedSnaps {
      for snap in removedSnaps {
        backend.release(snap.convHistory.buffer)
        backend.release(snap.recurrentState.buffer)
      }
    }
    for entry in removedPool + removedActive {
      backend.release(entry.convHistory.buffer)
      backend.release(entry.recurrentState.buffer)
    }
  }

  public func clear() {
    lock.lock()
    let all = Array(states.values)
    let allAlts = Array(convHistoryAlts.values)
    let allSnaps = snapshots.values.flatMap { $0 }
    let allPooled = deferredPool.values.flatMap { $0 }
    let allActive = activeDeferred.values.flatMap { $0.values }
    states.removeAll()
    convHistoryAlts.removeAll()
    snapshots.removeAll()
    deferredPool.removeAll()
    activeDeferred.removeAll()
    lock.unlock()
    for alt in allAlts {
      backend.release(alt.buffer)
    }
    for entry in all + allSnaps + allPooled + allActive {
      backend.release(entry.convHistory.buffer)
      backend.release(entry.recurrentState.buffer)
    }
  }
}
public final class AttentionDeviceKVBox: @unchecked Sendable {
  private struct LayerDeviceKV {
    var kBuffer: DeviceBuffer
    var vBuffer: DeviceBuffer
    var capacity: Int
    var seqLen: Int
    let numKVHeads: Int
    let headDim: Int
    var indexerKBuffer: DeviceBuffer?
    var indexerCapacity: Int
    var indexerSeqLen: Int
    var indexerRowDim: Int
    var indexerGroupKBuffer: DeviceBuffer?
    var indexerGroupCapacity: Int
    var indexerCompleteGroups: Int
    var indexerCompressRatio: Int

    var kvRowDim: Int { numKVHeads * headDim }
  }

  private let backend: any ComputeBackend
  public let storageDType: DType
  private let lock = NSLock()
  private var layers: [Int: LayerDeviceKV] = [:]

  public init(backend: any ComputeBackend, storageDType: DType = .float32) {
    self.backend = backend
    switch storageDType {
    case .float16: self.storageDType = .float16
    case .int8: self.storageDType = .int8
    default: self.storageDType = .float32
    }
  }

  private func kvTokenBytes(numKVHeads: Int, headDim: Int) -> Int {
    switch storageDType {
    case .float16:
      return numKVHeads * headDim * 2
    case .int8:
      return numKVHeads * Q8KVBlockLayout.headRowBytes(headDim: headDim)
    default:
      return numKVHeads * headDim * 4
    }
  }

  deinit {
    clear()
  }

  public func hasLayer(_ layerIndex: Int) -> Bool {
    lock.lock()
    defer { lock.unlock() }
    return layers[layerIndex] != nil
  }

  public func seqLen(for layerIndex: Int) -> Int? {
    lock.lock()
    defer { lock.unlock() }
    return layers[layerIndex]?.seqLen
  }

  public var activeBytes: Int {
    lock.lock()
    defer { lock.unlock() }
    var total = 0
    for entry in layers.values {
      total += entry.seqLen * kvTokenBytes(numKVHeads: entry.numKVHeads, headDim: entry.headDim) * 2
      if entry.indexerKBuffer != nil {
        total += entry.indexerSeqLen * entry.indexerRowDim * 4
      }
      if entry.indexerGroupKBuffer != nil {
        total += entry.indexerCompleteGroups * entry.indexerRowDim * 4
      }
    }
    return total
  }

  public func appendKV(
    layerIndex: Int,
    kStep: TensorView,
    vStep: TensorView,
    numKVHeads: Int,
    headDim: Int
  ) throws -> (kView: TensorView, vView: TensorView, totalLen: Int) {
    let seqLen = kStep.shape.dimensions[0]
    let kvRowDim = numKVHeads * headDim

    lock.lock()
    var entry = layers[layerIndex]
    lock.unlock()

    let tokenBytes = kvTokenBytes(numKVHeads: numKVHeads, headDim: headDim)
    if entry == nil {
      let cap = max(512, seqLen)
      let bytes = cap * tokenBytes
      let kBuf = try backend.allocate(bytes: bytes, usage: .state)
      let vBuf: DeviceBuffer
      do {
        vBuf = try backend.allocate(bytes: bytes, usage: .state)
      } catch {
        backend.release(kBuf)
        throw error
      }
      entry = LayerDeviceKV(
        kBuffer: kBuf,
        vBuffer: vBuf,
        capacity: cap,
        seqLen: 0,
        numKVHeads: numKVHeads,
        headDim: headDim,
        indexerKBuffer: nil,
        indexerCapacity: 0,
        indexerSeqLen: 0,
        indexerRowDim: 0,
        indexerGroupKBuffer: nil,
        indexerGroupCapacity: 0,
        indexerCompleteGroups: 0,
        indexerCompressRatio: 0
      )
    }

    var current = entry!
    let needed = current.seqLen + seqLen
    if needed > current.capacity {
      let newCap = max(current.capacity * 2, needed)
      let newBytes = newCap * tokenBytes
      let newK = try backend.allocate(bytes: newBytes, usage: .state)
      let newV: DeviceBuffer
      do {
        newV = try backend.allocate(bytes: newBytes, usage: .state)
      } catch {
        backend.release(newK)
        throw error
      }
      if current.seqLen > 0 {
        let oldShape = try TensorShape([current.seqLen, numKVHeads, headDim])
        let oldKView = try TensorView(buffer: current.kBuffer, shape: oldShape, dtype: storageDType)
        let oldVView = try TensorView(buffer: current.vBuffer, shape: oldShape, dtype: storageDType)
        try backend.copyTensorSlice(
          srcK: oldKView,
          srcV: oldVView,
          dstK: newK,
          dstV: newV,
          dstElementOffset: 0,
          dstDType: storageDType
        )
      }
      backend.release(current.kBuffer)
      backend.release(current.vBuffer)
      current.kBuffer = newK
      current.vBuffer = newV
      current.capacity = newCap
    }

    try backend.copyTensorSlice(
      srcK: kStep,
      srcV: vStep,
      dstK: current.kBuffer,
      dstV: current.vBuffer,
      dstElementOffset: current.seqLen * kvRowDim,
      dstDType: storageDType
    )
    current.seqLen = needed

    lock.lock()
    layers[layerIndex] = current
    lock.unlock()

    let fullShape = try TensorShape([needed, numKVHeads, headDim])
    let kView = try TensorView(buffer: current.kBuffer, shape: fullShape, dtype: storageDType)
    let vView = try TensorView(buffer: current.vBuffer, shape: fullShape, dtype: storageDType)
    return (kView, vView, needed)
  }

  public func appendIndexerK(
    layerIndex: Int,
    kNormed: TensorView,
    rowDim: Int,
    compressRatio: Int = 0
  ) throws {
    let seqLen = kNormed.shape.dimensions[0]
    lock.lock()
    guard var current = layers[layerIndex] else {
      lock.unlock()
      return
    }
    lock.unlock()

    let needed = current.indexerSeqLen + seqLen
    if current.indexerKBuffer == nil || needed > current.indexerCapacity {
      let newCap = max(max(512, current.indexerCapacity * 2), needed)
      let newBuf = try backend.allocate(bytes: newCap * rowDim * 4, usage: .state)
      if let oldBuf = current.indexerKBuffer, current.indexerSeqLen > 0 {
        let oldShape = try TensorShape([current.indexerSeqLen, rowDim])
        let oldView = try TensorView(buffer: oldBuf, shape: oldShape, dtype: .float32)
        try backend.copyTensorSlice(
          srcK: oldView,
          srcV: nil,
          dstK: newBuf,
          dstV: nil,
          dstElementOffset: 0
        )
        backend.release(oldBuf)
      } else if let oldBuf = current.indexerKBuffer {
        backend.release(oldBuf)
      }
      current.indexerKBuffer = newBuf
      current.indexerCapacity = newCap
      current.indexerRowDim = rowDim
    }

    if let dstBuf = current.indexerKBuffer {
      try backend.copyTensorSlice(
        srcK: kNormed,
        srcV: nil,
        dstK: dstBuf,
        dstV: nil,
        dstElementOffset: current.indexerSeqLen * rowDim
      )
      current.indexerSeqLen = needed

      // デバイス完結スパースバックエンド利用時は、完了した圧縮グループキーも GPU 上で増分プーリングする。
      if compressRatio > 0, let sparseBackend = backend as? any DeviceSparseAttentionBackend {
        let newComplete = needed / compressRatio
        current.indexerCompressRatio = compressRatio
        if newComplete > current.indexerCompleteGroups {
          if current.indexerGroupKBuffer == nil || newComplete > current.indexerGroupCapacity {
            let newGrpCap = max(max(256, current.indexerGroupCapacity * 2), newComplete)
            let newGrpBuf = try backend.allocate(bytes: newGrpCap * rowDim * 4, usage: .state)
            if let oldGrp = current.indexerGroupKBuffer, current.indexerCompleteGroups > 0 {
              let oldGrpShape = try TensorShape([current.indexerCompleteGroups, rowDim])
              let oldGrpView = try TensorView(buffer: oldGrp, shape: oldGrpShape, dtype: .float32)
              try backend.copyTensorSlice(
                srcK: oldGrpView,
                srcV: nil,
                dstK: newGrpBuf,
                dstV: nil,
                dstElementOffset: 0
              )
              backend.release(oldGrp)
            } else if let oldGrp = current.indexerGroupKBuffer {
              backend.release(oldGrp)
            }
            current.indexerGroupKBuffer = newGrpBuf
            current.indexerGroupCapacity = newGrpCap
          }
          if let grpBuf = current.indexerGroupKBuffer {
            try sparseBackend.poolIndexerKeyGroups(
              rawKeys: dstBuf,
              groupKeys: grpBuf,
              startGroup: current.indexerCompleteGroups,
              groupCount: newComplete - current.indexerCompleteGroups,
              compressRatio: compressRatio,
              rowDim: rowDim
            )
            current.indexerCompleteGroups = newComplete
          }
        }
      }
    }

    lock.lock()
    layers[layerIndex] = current
    lock.unlock()
  }

  public func indexerGroupKView(
    layerIndex: Int,
    numKVHeads: Int,
    headDim: Int
  ) throws -> TensorView? {
    lock.lock()
    let entry = layers[layerIndex]
    lock.unlock()
    guard let entry, let grpBuf = entry.indexerGroupKBuffer, entry.indexerCompleteGroups > 0 else {
      return nil
    }
    return try TensorView(
      buffer: grpBuf,
      shape: try TensorShape([entry.indexerCompleteGroups, numKVHeads, headDim]),
      dtype: .float32
    )
  }

  // スパース境界（indexerBudget）超過時に GPU 常駐 KV と Indexer Key をホストキャッシュへ一括移行する。
  public func migrateLayerToHost(layerIndex: Int, into hostCache: inout LayerKVCache) throws {
    lock.lock()
    let removed = layers.removeValue(forKey: layerIndex)
    lock.unlock()
    guard let entry = removed else { return }
    defer {
      backend.release(entry.kBuffer)
      backend.release(entry.vBuffer)
      if let idxBuf = entry.indexerKBuffer {
        backend.release(idxBuf)
      }
      if let grpBuf = entry.indexerGroupKBuffer {
        backend.release(grpBuf)
      }
    }
    if entry.seqLen > 0 {
      let fullShape = try TensorShape([entry.seqLen, entry.numKVHeads, entry.headDim])
      let kHost: [Float]
      let vHost: [Float]
      if storageDType == .float16 {
        var kBits = [UInt16](repeating: 0, count: fullShape.elementCount)
        var vBits = [UInt16](repeating: 0, count: fullShape.elementCount)
        try kBits.withUnsafeMutableBytes {
          try backend.download(from: entry.kBuffer, offset: 0, into: $0)
        }
        try vBits.withUnsafeMutableBytes {
          try backend.download(from: entry.vBuffer, offset: 0, into: $0)
        }
        kHost = kBits.map { Float16Bits(bitPattern: $0).floatValue }
        vHost = vBits.map { Float16Bits(bitPattern: $0).floatValue }
      } else if storageDType == .int8 {
        let headRows = entry.seqLen * entry.numKVHeads
        let totalBytes = headRows * Q8KVBlockLayout.headRowBytes(headDim: entry.headDim)
        var kRaw = [UInt8](repeating: 0, count: totalBytes)
        var vRaw = [UInt8](repeating: 0, count: totalBytes)
        try kRaw.withUnsafeMutableBytes {
          try backend.download(from: entry.kBuffer, offset: 0, into: $0)
        }
        try vRaw.withUnsafeMutableBytes {
          try backend.download(from: entry.vBuffer, offset: 0, into: $0)
        }
        kHost = kRaw.withUnsafeBytes {
          Q8KVBlockLayout.dequantizeHeadRows($0, headRows: headRows, headDim: entry.headDim)
        }
        vHost = vRaw.withUnsafeBytes {
          Q8KVBlockLayout.dequantizeHeadRows($0, headRows: headRows, headDim: entry.headDim)
        }
      } else {
        let kView = try TensorView(buffer: entry.kBuffer, shape: fullShape, dtype: .float32)
        let vView = try TensorView(buffer: entry.vBuffer, shape: fullShape, dtype: .float32)
        kHost = try backend.downloadFloat32(kView)
        vHost = try backend.downloadFloat32(vView)
      }
      try hostCache.append(keys: kHost, values: vHost, tokenCount: entry.seqLen)
    }
    if let idxBuf = entry.indexerKBuffer, entry.indexerSeqLen > 0, hostCache.indexerKeyCache != nil
    {
      let idxShape = try TensorShape([entry.indexerSeqLen, entry.indexerRowDim])
      let idxView = try TensorView(buffer: idxBuf, shape: idxShape, dtype: .float32)
      let idxHost = try backend.downloadFloat32(idxView)
      try hostCache.indexerKeyCache?.append(keys: idxHost, tokenCount: entry.indexerSeqLen)
    }
  }

  // 指定層の GPU 常駐 KV・Indexer バッファを完全に解放・削除し、ホスト KV フォールバック時に
  // `hasLayer` が false・`seqLen(for:)` が nil を返す一貫した状態へ戻す。
  public func clearLayer(layerIndex: Int) {
    lock.lock()
    let removed = layers.removeValue(forKey: layerIndex)
    lock.unlock()
    guard let entry = removed else { return }
    backend.release(entry.kBuffer)
    backend.release(entry.vBuffer)
    if let idxBuf = entry.indexerKBuffer {
      backend.release(idxBuf)
    }
    if let grpBuf = entry.indexerGroupKBuffer {
      backend.release(grpBuf)
    }
  }

  // 指定層のみ確保済み VRAM バッファを温存したまま系列長を切り詰める（他層には影響させない）。
  public func truncateLayer(layerIndex: Int, to newSeqLen: Int) {
    let clamped = max(0, newSeqLen)
    lock.lock()
    defer { lock.unlock() }
    if var entry = layers[layerIndex] {
      entry.seqLen = min(entry.seqLen, clamped)
      entry.indexerSeqLen = min(entry.indexerSeqLen, clamped)
      if entry.indexerCompressRatio > 0 {
        entry.indexerCompleteGroups = entry.indexerSeqLen / entry.indexerCompressRatio
      } else {
        entry.indexerCompleteGroups = 0
      }
      layers[layerIndex] = entry
    }
  }

  public func truncateAll(to newSeqLen: Int) {
    lock.lock()
    defer { lock.unlock() }
    for key in layers.keys {
      if var entry = layers[key] {
        entry.seqLen = min(entry.seqLen, newSeqLen)
        entry.indexerSeqLen = min(entry.indexerSeqLen, newSeqLen)
        if entry.indexerCompressRatio > 0 {
          entry.indexerCompleteGroups = entry.indexerSeqLen / entry.indexerCompressRatio
        }
        layers[key] = entry
      }
    }
  }

  // 単一層の GPU 常駐 KV・IndexerK を生バイト列（FP16 または FP32）のままダウンロードする。
  // FP16<->FP32 変換を介さないため高速かつビット完全一致でスナップショット化できる。
  public func captureLayerRaw(layerIndex: Int, maxTokens: Int? = nil) throws -> LayerKVSnapshot? {
    lock.lock()
    let entryOpt = layers[layerIndex]
    lock.unlock()
    guard let entry = entryOpt else { return nil }
    let seqLen = min(entry.seqLen, maxTokens ?? entry.seqLen)
    let kvBytes = seqLen * kvTokenBytes(numKVHeads: entry.numKVHeads, headDim: entry.headDim)
    var kData = Data(count: kvBytes)
    var vData = Data(count: kvBytes)
    if kvBytes > 0 {
      try kData.withUnsafeMutableBytes { dst in
        try backend.download(from: entry.kBuffer, offset: 0, into: dst)
      }
      try vData.withUnsafeMutableBytes { dst in
        try backend.download(from: entry.vBuffer, offset: 0, into: dst)
      }
    }

    var idxSeqLen = 0
    var idxData = Data()
    if let idxBuf = entry.indexerKBuffer, entry.indexerSeqLen > 0, entry.indexerRowDim > 0 {
      idxSeqLen = min(entry.indexerSeqLen, maxTokens ?? entry.indexerSeqLen)
      let idxBytes = idxSeqLen * entry.indexerRowDim * 4
      idxData = Data(count: idxBytes)
      if idxBytes > 0 {
        try idxData.withUnsafeMutableBytes { dst in
          try backend.download(from: idxBuf, offset: 0, into: dst)
        }
      }
    }

    return LayerKVSnapshot(
      seqLen: seqLen,
      numKVHeads: entry.numKVHeads,
      headDim: entry.headDim,
      storageDType: storageDType,
      kRawBytes: kData,
      vRawBytes: vData,
      indexerSeqLen: idxSeqLen,
      indexerRowDim: entry.indexerRowDim,
      indexerCompressRatio: entry.indexerCompressRatio,
      indexerRawBytes: idxData
    )
  }

  // このデバイスボックスが保持する全 Attention 層の KV・IndexerK を単一 downloadBatch で一括回収する。
  public func captureAllLayersRaw(maxTokens: Int? = nil) throws -> [Int: LayerKVSnapshot] {
    lock.lock()
    let snapshotLayers = layers
    lock.unlock()
    guard !snapshotLayers.isEmpty else { return [:] }

    struct LayerCapturePlan {
      let layerIndex: Int
      let seqLen: Int
      let numKVHeads: Int
      let headDim: Int
      let kSlot: Int?
      let vSlot: Int?
      let idxSeqLen: Int
      let indexerRowDim: Int
      let indexerCompressRatio: Int
      let idxSlot: Int?
    }

    var segments: [BufferDownloadSegment] = []
    var plans: [LayerCapturePlan] = []
    segments.reserveCapacity(snapshotLayers.count * 3)
    plans.reserveCapacity(snapshotLayers.count)

    for layerIdx in snapshotLayers.keys.sorted() {
      guard let entry = snapshotLayers[layerIdx] else { continue }
      let seqLen = min(entry.seqLen, maxTokens ?? entry.seqLen)
      let kvBytes = seqLen * kvTokenBytes(numKVHeads: entry.numKVHeads, headDim: entry.headDim)
      var kSlot: Int? = nil
      var vSlot: Int? = nil
      if kvBytes > 0 {
        kSlot = segments.count
        segments.append(BufferDownloadSegment(buffer: entry.kBuffer, offset: 0, byteCount: kvBytes))
        vSlot = segments.count
        segments.append(BufferDownloadSegment(buffer: entry.vBuffer, offset: 0, byteCount: kvBytes))
      }

      var idxSeqLen = 0
      var idxSlot: Int? = nil
      if let idxBuf = entry.indexerKBuffer, entry.indexerSeqLen > 0, entry.indexerRowDim > 0 {
        idxSeqLen = min(entry.indexerSeqLen, maxTokens ?? entry.indexerSeqLen)
        let idxBytes = idxSeqLen * entry.indexerRowDim * 4
        if idxBytes > 0 {
          idxSlot = segments.count
          segments.append(BufferDownloadSegment(buffer: idxBuf, offset: 0, byteCount: idxBytes))
        }
      }

      plans.append(
        LayerCapturePlan(
          layerIndex: layerIdx,
          seqLen: seqLen,
          numKVHeads: entry.numKVHeads,
          headDim: entry.headDim,
          kSlot: kSlot,
          vSlot: vSlot,
          idxSeqLen: idxSeqLen,
          indexerRowDim: entry.indexerRowDim,
          indexerCompressRatio: entry.indexerCompressRatio,
          idxSlot: idxSlot
        )
      )
    }

    let blobs = segments.isEmpty ? [] : try backend.downloadBatch(segments)
    var out: [Int: LayerKVSnapshot] = [:]
    out.reserveCapacity(plans.count)
    for plan in plans {
      out[plan.layerIndex] = LayerKVSnapshot(
        seqLen: plan.seqLen,
        numKVHeads: plan.numKVHeads,
        headDim: plan.headDim,
        storageDType: storageDType,
        kRawBytes: plan.kSlot.map { blobs[$0] } ?? Data(),
        vRawBytes: plan.vSlot.map { blobs[$0] } ?? Data(),
        indexerSeqLen: plan.idxSeqLen,
        indexerRowDim: plan.indexerRowDim,
        indexerCompressRatio: plan.indexerCompressRatio,
        indexerRawBytes: plan.idxSlot.map { blobs[$0] } ?? Data()
      )
    }
    return out
  }

  // スナップショットの生バイト列から単一層の GPU 常駐 KV・IndexerK・圧縮グループキーを一括復元する。
  // 既存バッファ容量が足りる場合は再利用し、セッション切替時の VRAM 再確保をゼロに抑える。
  public func restoreLayerRaw(layerIndex: Int, snapshot: LayerKVSnapshot) throws -> Bool {
    guard snapshot.storageDType == storageDType else { return false }
    let tokenBytes = kvTokenBytes(numKVHeads: snapshot.numKVHeads, headDim: snapshot.headDim)
    let expectedKVBytes = snapshot.seqLen * tokenBytes
    guard snapshot.kRawBytes.count == expectedKVBytes,
      snapshot.vRawBytes.count == expectedKVBytes
    else {
      return false
    }

    if snapshot.seqLen == 0 {
      truncateLayer(layerIndex: layerIndex, to: 0)
      return true
    }

    lock.lock()
    var entryOpt = layers[layerIndex]
    lock.unlock()

    if var existing = entryOpt,
      existing.numKVHeads == snapshot.numKVHeads,
      existing.headDim == snapshot.headDim
    {
      if snapshot.seqLen > existing.capacity {
        let newCap = max(existing.capacity * 2, snapshot.seqLen)
        let newBytes = newCap * tokenBytes
        let newK = try backend.allocate(bytes: newBytes, usage: .state)
        let newV: DeviceBuffer
        do {
          newV = try backend.allocate(bytes: newBytes, usage: .state)
        } catch {
          backend.release(newK)
          throw error
        }
        backend.release(existing.kBuffer)
        backend.release(existing.vBuffer)
        existing.kBuffer = newK
        existing.vBuffer = newV
        existing.capacity = newCap
      }
      entryOpt = existing
    } else {
      if let old = entryOpt {
        backend.release(old.kBuffer)
        backend.release(old.vBuffer)
        if let idx = old.indexerKBuffer { backend.release(idx) }
        if let grp = old.indexerGroupKBuffer { backend.release(grp) }
      }
      let cap = max(512, snapshot.seqLen)
      let bytes = cap * tokenBytes
      let kBuf = try backend.allocate(bytes: bytes, usage: .state)
      let vBuf: DeviceBuffer
      do {
        vBuf = try backend.allocate(bytes: bytes, usage: .state)
      } catch {
        backend.release(kBuf)
        throw error
      }
      entryOpt = LayerDeviceKV(
        kBuffer: kBuf,
        vBuffer: vBuf,
        capacity: cap,
        seqLen: 0,
        numKVHeads: snapshot.numKVHeads,
        headDim: snapshot.headDim,
        indexerKBuffer: nil,
        indexerCapacity: 0,
        indexerSeqLen: 0,
        indexerRowDim: 0,
        indexerGroupKBuffer: nil,
        indexerGroupCapacity: 0,
        indexerCompleteGroups: 0,
        indexerCompressRatio: 0
      )
    }

    var current = entryOpt!
    try snapshot.kRawBytes.withUnsafeBytes { raw in
      try backend.upload(raw, to: current.kBuffer, offset: 0)
    }
    try snapshot.vRawBytes.withUnsafeBytes { raw in
      try backend.upload(raw, to: current.vBuffer, offset: 0)
    }
    current.seqLen = snapshot.seqLen

    if snapshot.indexerSeqLen > 0, snapshot.indexerRowDim > 0,
      snapshot.indexerRawBytes.count == snapshot.indexerSeqLen * snapshot.indexerRowDim * 4
    {
      if current.indexerKBuffer == nil
        || snapshot.indexerSeqLen > current.indexerCapacity
        || current.indexerRowDim != snapshot.indexerRowDim
      {
        if let oldIdx = current.indexerKBuffer { backend.release(oldIdx) }
        let newCap = max(512, snapshot.indexerSeqLen)
        current.indexerKBuffer = try backend.allocate(
          bytes: newCap * snapshot.indexerRowDim * 4, usage: .state)
        current.indexerCapacity = newCap
        current.indexerRowDim = snapshot.indexerRowDim
      }
      if let dstIdx = current.indexerKBuffer {
        try snapshot.indexerRawBytes.withUnsafeBytes { raw in
          try backend.upload(raw, to: dstIdx, offset: 0)
        }
        current.indexerSeqLen = snapshot.indexerSeqLen
        current.indexerCompressRatio = snapshot.indexerCompressRatio
        current.indexerCompleteGroups = 0

        if snapshot.indexerCompressRatio > 0,
          let sparseBackend = backend as? any DeviceSparseAttentionBackend
        {
          let newComplete = snapshot.indexerSeqLen / snapshot.indexerCompressRatio
          if newComplete > 0 {
            if current.indexerGroupKBuffer == nil || newComplete > current.indexerGroupCapacity {
              if let oldGrp = current.indexerGroupKBuffer { backend.release(oldGrp) }
              let newGrpCap = max(256, newComplete)
              current.indexerGroupKBuffer = try backend.allocate(
                bytes: newGrpCap * snapshot.indexerRowDim * 4, usage: .state)
              current.indexerGroupCapacity = newGrpCap
            }
            if let grpBuf = current.indexerGroupKBuffer {
              try sparseBackend.poolIndexerKeyGroups(
                rawKeys: dstIdx,
                groupKeys: grpBuf,
                startGroup: 0,
                groupCount: newComplete,
                compressRatio: snapshot.indexerCompressRatio,
                rowDim: snapshot.indexerRowDim
              )
              current.indexerCompleteGroups = newComplete
            }
          }
        }
      }
    } else {
      current.indexerSeqLen = 0
      current.indexerCompleteGroups = 0
    }

    lock.lock()
    layers[layerIndex] = current
    lock.unlock()
    return true
  }

  public func clear() {
    lock.lock()
    let all = Array(layers.values)
    layers.removeAll()
    lock.unlock()
    for entry in all {
      backend.release(entry.kBuffer)
      backend.release(entry.vBuffer)
      if let idxBuf = entry.indexerKBuffer {
        backend.release(idxBuf)
      }
      if let grpBuf = entry.indexerGroupKBuffer {
        backend.release(grpBuf)
      }
    }
  }
}
public struct Qwen4StepStateSnapshot: Sendable {
  public var deltaNetStates: [Int: GatedDeltaNetState]
  public var pleStates: [Int: PLEState]

  public init(
    deltaNetStates: [Int: GatedDeltaNetState] = [:],
    pleStates: [Int: PLEState] = [:]
  ) {
    self.deltaNetStates = deltaNetStates
    self.pleStates = pleStates
  }

  public var estimatedBytes: Int {
    let gdnBytes = deltaNetStates.values.reduce(0) { acc, st in
      acc + (st.convHistoryElementCount + st.recurrentElementCount) * MemoryLayout<Float>.stride
    }
    let pleBytes = pleStates.values.reduce(0) { acc, st in
      acc + st.previousTokens.count * MemoryLayout<Int>.stride
        + st.convHistoryElementCount * MemoryLayout<Float>.stride
    }
    return gdnBytes + pleBytes
  }
}
public struct LayerKVSnapshot: Sendable, Equatable {
  public let seqLen: Int
  public let numKVHeads: Int
  public let headDim: Int
  public let storageDType: DType
  public let kRawBytes: Data
  public let vRawBytes: Data
  public let indexerSeqLen: Int
  public let indexerRowDim: Int
  public let indexerCompressRatio: Int
  public let indexerRawBytes: Data

  public init(
    seqLen: Int,
    numKVHeads: Int,
    headDim: Int,
    storageDType: DType,
    kRawBytes: Data,
    vRawBytes: Data,
    indexerSeqLen: Int = 0,
    indexerRowDim: Int = 0,
    indexerCompressRatio: Int = 0,
    indexerRawBytes: Data = Data()
  ) {
    self.seqLen = seqLen
    self.numKVHeads = numKVHeads
    self.headDim = headDim
    self.storageDType = storageDType
    self.kRawBytes = kRawBytes
    self.vRawBytes = vRawBytes
    self.indexerSeqLen = indexerSeqLen
    self.indexerRowDim = indexerRowDim
    self.indexerCompressRatio = indexerCompressRatio
    self.indexerRawBytes = indexerRawBytes
  }

  public var estimatedBytes: Int {
    kRawBytes.count + vRawBytes.count + indexerRawBytes.count
  }

  public func sliced(to newSeqLen: Int) -> LayerKVSnapshot {
    let clamped = max(0, min(seqLen, newSeqLen))
    let tokenBytes: Int
    switch storageDType {
    case .float16:
      tokenBytes = numKVHeads * headDim * 2
    case .int8:
      tokenBytes = numKVHeads * Q8KVBlockLayout.headRowBytes(headDim: headDim)
    default:
      tokenBytes = numKVHeads * headDim * 4
    }
    let keepBytes = clamped * tokenBytes
    let clampedIdx = max(0, min(indexerSeqLen, newSeqLen))
    let keepIdxBytes = clampedIdx * indexerRowDim * 4
    return LayerKVSnapshot(
      seqLen: clamped,
      numKVHeads: numKVHeads,
      headDim: headDim,
      storageDType: storageDType,
      kRawBytes: keepBytes == kRawBytes.count ? kRawBytes : Data(kRawBytes.prefix(keepBytes)),
      vRawBytes: keepBytes == vRawBytes.count ? vRawBytes : Data(vRawBytes.prefix(keepBytes)),
      indexerSeqLen: clampedIdx,
      indexerRowDim: indexerRowDim,
      indexerCompressRatio: indexerCompressRatio,
      indexerRawBytes: keepIdxBytes == indexerRawBytes.count
        ? indexerRawBytes : Data(indexerRawBytes.prefix(keepIdxBytes))
    )
  }
}
public struct Qwen4FullPrefixSnapshot: Sendable {
  public let tokenCount: Int
  public let kvPrecision: KVStoragePrecision
  public let kvLayers: [Int: LayerKVSnapshot]
  public let stepState: Qwen4StepStateSnapshot

  public init(
    tokenCount: Int,
    kvPrecision: KVStoragePrecision,
    kvLayers: [Int: LayerKVSnapshot],
    stepState: Qwen4StepStateSnapshot
  ) {
    self.tokenCount = tokenCount
    self.kvPrecision = kvPrecision
    self.kvLayers = kvLayers
    self.stepState = stepState
  }

  public var estimatedBytes: Int {
    let kvBytes = kvLayers.values.reduce(0) { $0 + $1.estimatedBytes }
    return kvBytes + stepState.estimatedBytes
  }

  // 因果的 KV の先頭 C トークンを O(1) スライスし、事前採取済みの中間 stepState と結合して
  // 追加 GPU ダウンロードゼロで中間チェックポイントの完全スナップショットを構築する。
  public func sliced(to prefixTokens: Int, stepState: Qwen4StepStateSnapshot)
    -> Qwen4FullPrefixSnapshot
  {
    let clamped = max(0, min(tokenCount, prefixTokens))
    var slicedKV: [Int: LayerKVSnapshot] = [:]
    slicedKV.reserveCapacity(kvLayers.count)
    for (layerIdx, snap) in kvLayers {
      slicedKV[layerIdx] = snap.sliced(to: clamped)
    }
    return Qwen4FullPrefixSnapshot(
      tokenCount: clamped,
      kvPrecision: kvPrecision,
      kvLayers: slicedKV,
      stepState: stepState
    )
  }
}
public final class PLEDeviceStateBox: @unchecked Sendable {
  private static let maxPooledDeferredPerLayer = 3

  private let backend: any ComputeBackend
  private let lock = NSLock()
  private var convHistories: [Int: TensorView] = [:]
  private var snapshots: [Int: [TensorView]] = [:]
  private var deferredPool: [Int: [TensorView]] = [:]
  private var activeDeferred: [Int: [Int: TensorView]] = [:]

  public init(backend: any ComputeBackend) {
    self.backend = backend
  }

  deinit {
    clear()
  }

  public func getOrCreate(layerIndex: Int, initial: PLEState) throws -> TensorView {
    lock.lock()
    if let existing = convHistories[layerIndex] {
      lock.unlock()
      return existing
    }
    lock.unlock()

    let histLen = max(1, initial.convHistoryLength)
    let shape = try TensorShape([initial.hcWidth, histLen])
    let uploaded: TensorView
    if initial.convHistoryLength == 0 || initial.isConvHistoryZero {
      uploaded = try backend.allocateZeroedTensor(shape: shape, usage: .state)
    } else {
      uploaded = try backend.uploadFloat32(initial.convHistory, shape: shape, usage: .state)
    }

    lock.lock()
    if let existing = convHistories[layerIndex] {
      lock.unlock()
      backend.release(uploaded.buffer)
      return existing
    }
    convHistories[layerIndex] = uploaded
    lock.unlock()
    return uploaded
  }

  public func syncLayerToHost(layerIndex: Int, into state: inout PLEState) throws {
    lock.lock()
    let existing = convHistories[layerIndex]
    lock.unlock()
    guard let existing, state.convHistoryLength > 0 else { return }
    state.convHistory = try backend.downloadFloat32(existing)
  }

  // 投機的デコード検証バッチ内の各位置 t の直後に、GPU->GPU コピーのみで
  // PLE の dilated conv1d 履歴スナップショットを保存する（PCIe 転送ゼロ）。
  public func captureSnapshot(layerIndex: Int, slotIndex: Int) throws {
    lock.lock()
    guard let current = convHistories[layerIndex] else {
      lock.unlock()
      return
    }
    var layerSnaps = snapshots[layerIndex] ?? []
    lock.unlock()

    while layerSnaps.count <= slotIndex {
      let snapView = try backend.allocateTensor(shape: current.shape, usage: .state)
      layerSnaps.append(snapView)
    }

    let target = layerSnaps[slotIndex]
    try backend.copyTensorSlice(
      srcK: current,
      srcV: nil,
      dstK: target.buffer,
      dstV: nil,
      dstElementOffset: 0
    )

    lock.lock()
    snapshots[layerIndex] = layerSnaps
    lock.unlock()
  }

  // 棄却発生時に GPU スナップショットスロット slotIndex から全 PLE 層の conv 履歴を復元する。
  public func restoreAllFromSnapshot(slotIndex: Int) throws -> Bool {
    lock.lock()
    let pairs: [(TensorView, TensorView)] = convHistories.compactMap { (layerIdx, current) in
      guard let layerSnaps = snapshots[layerIdx], slotIndex >= 0, slotIndex < layerSnaps.count
      else {
        return nil
      }
      return (layerSnaps[slotIndex], current)
    }
    let expectedCount = convHistories.count
    lock.unlock()

    guard expectedCount > 0, pairs.count == expectedCount else {
      return false
    }
    for (src, dst) in pairs {
      try backend.copyTensorSlice(
        srcK: src,
        srcV: nil,
        dstK: dst.buffer,
        dstV: nil,
        dstElementOffset: 0
      )
    }
    return true
  }

  // ホスト側 PLE スナップショットから既存の GPU conv 履歴バッファへ直接上書き復元する。
  public func restoreAllFromHost(_ hostStates: [Int: PLEState]) throws -> Bool {
    lock.lock()
    let entries = Array(convHistories)
    lock.unlock()
    for (layerIdx, current) in entries {
      guard let host = hostStates[layerIdx] else { return false }
      let expectedCount = host.convHistoryLength > 0 ? host.convHistoryElementCount : host.hcWidth
      guard expectedCount == current.shape.elementCount else { return false }
      if host.convHistoryLength == 0 || host.isConvHistoryZero {
        try backend.clearBuffer(
          current.buffer,
          offset: current.byteOffset,
          byteCount: expectedCount * MemoryLayout<Float>.size
        )
      } else {
        let data = host.convHistory
        guard data.count == expectedCount else { return false }
        try data.withUnsafeBytes { raw in
          try backend.upload(raw, to: current.buffer, offset: current.byteOffset)
        }
      }
    }
    return true
  }

  private func recycleDeferredViews(_ map: [Int: TensorView]) {
    guard !map.isEmpty else { return }
    var toRelease: [TensorView] = []
    lock.lock()
    for (layerIdx, view) in map {
      var pool = deferredPool[layerIdx] ?? []
      if convHistories[layerIdx] != nil && pool.count < Self.maxPooledDeferredPerLayer {
        pool.append(view)
        deferredPool[layerIdx] = pool
      } else {
        toRelease.append(view)
      }
    }
    lock.unlock()
    for view in toRelease {
      backend.release(view.buffer)
    }
  }

  public func captureDeferredCheckpoint(slotId: Int) throws {
    lock.lock()
    let entries = Array(convHistories).sorted { $0.key < $1.key }
    lock.unlock()
    guard !entries.isEmpty else { return }

    var capturedForSlot: [Int: TensorView] = [:]
    capturedForSlot.reserveCapacity(entries.count)
    do {
      for (layerIdx, current) in entries {
        let target: TensorView
        lock.lock()
        if var pool = deferredPool[layerIdx], !pool.isEmpty {
          let reused = pool.removeLast()
          deferredPool[layerIdx] = pool
          lock.unlock()
          if reused.shape == current.shape {
            target = reused
          } else {
            backend.release(reused.buffer)
            target = try backend.allocateTensor(shape: current.shape, usage: .state)
          }
        } else {
          lock.unlock()
          target = try backend.allocateTensor(shape: current.shape, usage: .state)
        }
        capturedForSlot[layerIdx] = target
        try backend.copyTensorSlice(
          srcK: current,
          srcV: nil,
          dstK: target.buffer,
          dstV: nil,
          dstElementOffset: 0
        )
      }
    } catch {
      recycleDeferredViews(capturedForSlot)
      throw error
    }

    lock.lock()
    let replaced = activeDeferred.updateValue(capturedForSlot, forKey: slotId)
    lock.unlock()
    if let replaced {
      recycleDeferredViews(replaced)
    }
  }

  public func downloadCurrentAndDeferred(
    includeCurrent: Bool,
    currentHost: inout [Int: PLEState],
    deferredSlotIds: [Int],
    deferredHosts: inout [Int: [Int: PLEState]]
  ) throws {
    lock.lock()
    let currentEntries = includeCurrent ? convHistories : [:]
    var takenDeferred: [Int: [Int: TensorView]] = [:]
    for sid in deferredSlotIds {
      if let map = activeDeferred.removeValue(forKey: sid) {
        takenDeferred[sid] = map
      }
    }
    lock.unlock()
    defer {
      for map in takenDeferred.values {
        recycleDeferredViews(map)
      }
    }

    struct TargetSlot {
      let deferredSlotId: Int?
      let layerIndex: Int
      let elementCount: Int
    }

    var segments: [BufferDownloadSegment] = []
    var slots: [TargetSlot] = []
    if includeCurrent {
      for layerIdx in currentEntries.keys.sorted() {
        guard let dev = currentEntries[layerIdx],
          let host = currentHost[layerIdx],
          host.convHistoryLength > 0
        else { continue }
        let count = dev.shape.elementCount
        segments.append(
          BufferDownloadSegment(
            buffer: dev.buffer,
            offset: dev.byteOffset,
            byteCount: count * MemoryLayout<Float>.size
          )
        )
        slots.append(TargetSlot(deferredSlotId: nil, layerIndex: layerIdx, elementCount: count))
      }
    }

    for sid in deferredSlotIds {
      guard let map = takenDeferred[sid] else { continue }
      for layerIdx in map.keys.sorted() {
        guard let dev = map[layerIdx],
          let host = deferredHosts[sid]?[layerIdx] ?? currentHost[layerIdx],
          host.convHistoryLength > 0
        else { continue }
        let count = dev.shape.elementCount
        segments.append(
          BufferDownloadSegment(
            buffer: dev.buffer,
            offset: dev.byteOffset,
            byteCount: count * MemoryLayout<Float>.size
          )
        )
        slots.append(TargetSlot(deferredSlotId: sid, layerIndex: layerIdx, elementCount: count))
      }
    }

    guard !segments.isEmpty else { return }
    let blobs = try backend.downloadBatch(segments)
    for (slot, blob) in zip(slots, blobs) {
      var floats = [Float](repeating: 0, count: slot.elementCount)
      floats.withUnsafeMutableBytes { dst in
        blob.withUnsafeBytes { src in
          if src.count == dst.count {
            dst.copyMemory(from: src)
          }
        }
      }
      if let sid = slot.deferredSlotId {
        deferredHosts[sid]?[slot.layerIndex]?.convHistory = floats
      } else {
        currentHost[slot.layerIndex]?.convHistory = floats
      }
    }
  }

  public func discardDeferredCheckpoints(slotIds: [Int]? = nil) {
    lock.lock()
    let taken: [[Int: TensorView]]
    if let slotIds {
      taken = slotIds.compactMap { activeDeferred.removeValue(forKey: $0) }
    } else {
      taken = Array(activeDeferred.values)
      activeDeferred.removeAll(keepingCapacity: true)
    }
    lock.unlock()
    for map in taken {
      recycleDeferredViews(map)
    }
  }

  public func invalidateLayer(_ layerIndex: Int) {
    lock.lock()
    let removed = convHistories.removeValue(forKey: layerIndex)
    let removedSnaps = snapshots.removeValue(forKey: layerIndex) ?? []
    let removedPool = deferredPool.removeValue(forKey: layerIndex) ?? []
    var removedActive: [TensorView] = []
    for sid in Array(activeDeferred.keys) {
      if let view = activeDeferred[sid]?.removeValue(forKey: layerIndex) {
        removedActive.append(view)
      }
    }
    lock.unlock()
    if let removed {
      backend.release(removed.buffer)
    }
    for snap in removedSnaps + removedPool + removedActive {
      backend.release(snap.buffer)
    }
  }

  public func clear() {
    lock.lock()
    let all = Array(convHistories.values)
    let allSnaps = snapshots.values.flatMap { $0 }
    let allPooled = deferredPool.values.flatMap { $0 }
    let allActive = activeDeferred.values.flatMap { $0.values }
    convHistories.removeAll()
    snapshots.removeAll()
    deferredPool.removeAll()
    activeDeferred.removeAll()
    lock.unlock()
    for view in all + allSnaps + allPooled + allActive {
      backend.release(view.buffer)
    }
  }
}
public struct Qwen4Cache: Sendable {
  private struct PendingDeferredCheckpoint: Sendable {
    let order: Int
    let slotId: Int
    let tokenCount: Int
    let isPinned: Bool
    let deltaNetBase: [Int: GatedDeltaNetState]
    let pleBase: [Int: PLEState]
  }

  private struct MaterializedDeferredCheckpoint: Sendable {
    let order: Int
    let tokenCount: Int
    let snapshot: Qwen4StepStateSnapshot
    let isPinned: Bool
  }

  private static let maxInFlightDeviceDeferredCheckpoints = 6

  public var kvCaches: [Int: LayerKVCache]
  public var deltaNetStates: [Int: GatedDeltaNetState]
  public var pleStates: [Int: PLEState]
  public let deltaNetDeviceStatesByLayer: [Int: DeltaNetDeviceStateBox]
  public let attentionDeviceKVByLayer: [Int: AttentionDeviceKVBox]
  public let pleDeviceStatesByLayer: [Int: PLEDeviceStateBox]
  private let uniqueDeltaNetBoxes: [DeltaNetDeviceStateBox]
  private let uniqueAttentionKVBoxes: [AttentionDeviceKVBox]
  private let uniquePLEBoxes: [PLEDeviceStateBox]
  private var pendingDeferredCheckpoints: [PendingDeferredCheckpoint] = []
  private var materializedDeferredBuffer: [MaterializedDeferredCheckpoint] = []
  private var nextDeferredSlotId: Int = 0
  private var nextDeferredOrder: Int = 0
  public private(set) var processedTokens: Int

  public init(
    kvCaches: [Int: LayerKVCache],
    deltaNetStates: [Int: GatedDeltaNetState],
    pleStates: [Int: PLEState],
    deltaNetDeviceStates: DeltaNetDeviceStateBox? = nil,
    attentionDeviceKV: AttentionDeviceKVBox? = nil,
    states: [Int: DeltaNetDeviceStateBox] = [:],
    kv: [Int: AttentionDeviceKVBox] = [:],
    ple: [Int: PLEDeviceStateBox] = [:]
  ) {
    self.kvCaches = kvCaches
    self.deltaNetStates = deltaNetStates
    self.pleStates = pleStates
    deltaNetDeviceStatesByLayer =
      deltaNetDeviceStates.map { box in deltaNetStates.mapValues { _ in box } } ?? states
    attentionDeviceKVByLayer =
      attentionDeviceKV.map { box in kvCaches.mapValues { _ in box } } ?? kv
    pleDeviceStatesByLayer = ple
    uniqueDeltaNetBoxes = Dictionary(
      grouping: deltaNetDeviceStatesByLayer.values, by: ObjectIdentifier.init
    ).values.compactMap(\.first)
    uniqueAttentionKVBoxes = Dictionary(
      grouping: attentionDeviceKVByLayer.values, by: ObjectIdentifier.init
    ).values.compactMap(\.first)
    uniquePLEBoxes = Dictionary(
      grouping: pleDeviceStatesByLayer.values, by: ObjectIdentifier.init
    ).values.compactMap(\.first)
    self.processedTokens = 0
  }

  public mutating func syncDeviceStatesToHost() throws {
    if !uniqueDeltaNetBoxes.isEmpty {
      for box in uniqueDeltaNetBoxes {
        try box.syncAllLayersToHost(into: &deltaNetStates)
      }
    } else {
      for key in deltaNetStates.keys {
        if let box = deltaNetDeviceStatesByLayer[key], var hostState = deltaNetStates[key] {
          try box.syncLayerToHost(layerIndex: key, into: &hostState)
          deltaNetStates[key] = hostState
        }
      }
    }
    for key in pleStates.keys {
      if let box = pleDeviceStatesByLayer[key], var hostState = pleStates[key] {
        try box.syncLayerToHost(layerIndex: key, into: &hostState)
        pleStates[key] = hostState
      }
    }
  }

  // 現在の不可逆状態（GatedDeltaNet SSM・PLE 履歴）をホストスナップショットとして採取する。
  public mutating func captureHostSnapshot() throws -> Qwen4StepStateSnapshot {
    try syncDeviceStatesToHost()
    return Qwen4StepStateSnapshot(deltaNetStates: deltaNetStates, pleStates: pleStates)
  }

  public var hasDeferredCheckpoints: Bool {
    !pendingDeferredCheckpoints.isEmpty || !materializedDeferredBuffer.isEmpty
  }

  // TTFT 区間や Decode ストリーミング中に PCIe 往復とフェンス待機を行わず、
  // GPU 上の再利用バッファへ不可逆状態（GDN / PLE convHistory）を退避する。
  // PLE の previousTokens（直近 N-1 トークン ID）は採取時点のホスト値を保持する。
  public mutating func captureDeferredCheckpoint(tokenCount: Int, isPinned: Bool = false) throws {
    let order = nextDeferredOrder
    nextDeferredOrder &+= 1

    if uniqueDeltaNetBoxes.isEmpty && uniquePLEBoxes.isEmpty {
      materializedDeferredBuffer.append(
        MaterializedDeferredCheckpoint(
          order: order,
          tokenCount: tokenCount,
          snapshot: Qwen4StepStateSnapshot(deltaNetStates: deltaNetStates, pleStates: pleStates),
          isPinned: isPinned
        )
      )
      return
    }

    if pendingDeferredCheckpoints.count >= Self.maxInFlightDeviceDeferredCheckpoints {
      try flushPendingDeviceDeferredToHost()
    }

    let slotId = nextDeferredSlotId
    nextDeferredSlotId &+= 1
    for box in uniqueDeltaNetBoxes {
      try box.captureDeferredCheckpoint(slotId: slotId)
    }
    for box in uniquePLEBoxes {
      try box.captureDeferredCheckpoint(slotId: slotId)
    }
    pendingDeferredCheckpoints.append(
      PendingDeferredCheckpoint(
        order: order,
        slotId: slotId,
        tokenCount: tokenCount,
        isPinned: isPinned,
        deltaNetBase: deltaNetStates,
        pleBase: pleStates
      )
    )
  }

  private mutating func flushPendingDeviceDeferredToHost(syncCurrent asCurrent: Bool = false) throws
  {
    if pendingDeferredCheckpoints.isEmpty {
      if asCurrent {
        try syncDeviceStatesToHost()
      }
      return
    }
    let pending = pendingDeferredCheckpoints
    pendingDeferredCheckpoints.removeAll(keepingCapacity: true)

    let slotIds = pending.map(\.slotId)
    var deferredGDN: [Int: [Int: GatedDeltaNetState]] = [:]
    var deferredPLE: [Int: [Int: PLEState]] = [:]
    deferredGDN.reserveCapacity(pending.count)
    deferredPLE.reserveCapacity(pending.count)
    for item in pending {
      deferredGDN[item.slotId] = item.deltaNetBase
      deferredPLE[item.slotId] = item.pleBase
    }

    if !uniqueDeltaNetBoxes.isEmpty {
      for box in uniqueDeltaNetBoxes {
        try box.downloadCurrentAndDeferred(
          includeCurrent: asCurrent,
          currentHost: &deltaNetStates,
          deferredSlotIds: slotIds,
          deferredHosts: &deferredGDN
        )
      }
    }
    if !uniquePLEBoxes.isEmpty {
      for box in uniquePLEBoxes {
        try box.downloadCurrentAndDeferred(
          includeCurrent: asCurrent,
          currentHost: &pleStates,
          deferredSlotIds: slotIds,
          deferredHosts: &deferredPLE
        )
      }
    } else if asCurrent {
      for key in pleStates.keys {
        if let box = pleDeviceStatesByLayer[key], var hostState = pleStates[key] {
          try box.syncLayerToHost(layerIndex: key, into: &hostState)
          pleStates[key] = hostState
        }
      }
    }

    for item in pending {
      let gdn = deferredGDN[item.slotId] ?? item.deltaNetBase
      let ple = deferredPLE[item.slotId] ?? item.pleBase
      materializedDeferredBuffer.append(
        MaterializedDeferredCheckpoint(
          order: item.order,
          tokenCount: item.tokenCount,
          snapshot: Qwen4StepStateSnapshot(deltaNetStates: gdn, pleStates: ple),
          isPinned: item.isPinned
        )
      )
    }
  }

  public mutating func materializeDeferredCheckpoints() throws
    -> [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot, isPinned: Bool)]
  {
    if !pendingDeferredCheckpoints.isEmpty {
      try flushPendingDeviceDeferredToHost(syncCurrent: false)
    }
    guard !materializedDeferredBuffer.isEmpty else { return [] }
    let sorted = materializedDeferredBuffer.sorted { $0.order < $1.order }
    materializedDeferredBuffer.removeAll(keepingCapacity: true)
    return sorted.map { ($0.tokenCount, $0.snapshot, $0.isPinned) }
  }

  public mutating func discardDeferredCheckpoints() {
    pendingDeferredCheckpoints.removeAll(keepingCapacity: true)
    materializedDeferredBuffer.removeAll(keepingCapacity: true)
    for box in uniqueDeltaNetBoxes {
      box.discardDeferredCheckpoints()
    }
    for box in uniquePLEBoxes {
      box.discardDeferredCheckpoints()
    }
  }

  private mutating func pruneDeferredCheckpoints(after maxTokenCount: Int) {
    materializedDeferredBuffer.removeAll { $0.tokenCount > maxTokenCount }
    guard !pendingDeferredCheckpoints.isEmpty else { return }
    var droppedSlots: [Int] = []
    pendingDeferredCheckpoints.removeAll { item in
      if item.tokenCount > maxTokenCount {
        droppedSlots.append(item.slotId)
        return true
      }
      return false
    }
    if !droppedSlots.isEmpty {
      for box in uniqueDeltaNetBoxes {
        box.discardDeferredCheckpoints(slotIds: droppedSlots)
      }
      for box in uniquePLEBoxes {
        box.discardDeferredCheckpoints(slotIds: droppedSlots)
      }
    }
  }

  // 遅延退避された全チェックポイントと末尾フルスナップショットを単一バッチ同期で一括回収する。
  public mutating func captureFullSnapshotAndDeferredCheckpoints(
    kvPrecision: KVStoragePrecision
  ) throws -> (
    fullSnapshot: Qwen4FullPrefixSnapshot,
    deferredCheckpoints: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot, isPinned: Bool)]
  ) {
    try flushPendingDeviceDeferredToHost(syncCurrent: true)
    let deferred = try materializeDeferredCheckpoints()
    let stepState = Qwen4StepStateSnapshot(deltaNetStates: deltaNetStates, pleStates: pleStates)
    let kvLayers = try captureAllKVLayersSnapshot(kvPrecision: kvPrecision)
    let full = Qwen4FullPrefixSnapshot(
      tokenCount: processedTokens,
      kvPrecision: kvPrecision,
      kvLayers: kvLayers,
      stepState: stepState
    )
    return (full, deferred)
  }

  // 全 KV / Indexer / GatedDeltaNet / PLE 状態を自己完結フルスナップショットとして採取する。
  public mutating func captureFullSnapshot(kvPrecision: KVStoragePrecision) throws
    -> Qwen4FullPrefixSnapshot
  {
    let stepState = try captureHostSnapshot()
    let kvLayers = try captureAllKVLayersSnapshot(kvPrecision: kvPrecision)
    return Qwen4FullPrefixSnapshot(
      tokenCount: processedTokens,
      kvPrecision: kvPrecision,
      kvLayers: kvLayers,
      stepState: stepState
    )
  }

  private func captureAllKVLayersSnapshot(kvPrecision: KVStoragePrecision) throws
    -> [Int: LayerKVSnapshot]
  {
    var kvLayers: [Int: LayerKVSnapshot] = [:]
    kvLayers.reserveCapacity(kvCaches.count)

    for devBox in uniqueAttentionKVBoxes {
      let batched = try devBox.captureAllLayersRaw(maxTokens: processedTokens)
      for (idx, snap) in batched {
        kvLayers[idx] = snap
      }
    }

    for layerIdx in kvCaches.keys.sorted() where kvLayers[layerIdx] == nil {
      if let devBox = attentionDeviceKVByLayer[layerIdx],
        let rawSnap = try devBox.captureLayerRaw(layerIndex: layerIdx, maxTokens: processedTokens)
      {
        kvLayers[layerIdx] = rawSnap
        continue
      }
      if let hostKV = kvCaches[layerIdx] {
        let clamped = min(hostKV.seqLen, processedTokens)
        let kVals = hostKV.keys
        let vVals = hostKV.values
        let elemCount = clamped * hostKV.numKVHeads * hostKV.headDim
        let kData: Data
        let vData: Data
        let dtype: DType
        if kvPrecision == .float16 {
          dtype = .float16
          var kBits = [UInt16](repeating: 0, count: elemCount)
          var vBits = [UInt16](repeating: 0, count: elemCount)
          for i in 0..<elemCount {
            kBits[i] = Float16Bits(kVals[i]).bitPattern
            vBits[i] = Float16Bits(vVals[i]).bitPattern
          }
          kData = kBits.withUnsafeBytes { Data($0) }
          vData = vBits.withUnsafeBytes { Data($0) }
        } else if kvPrecision == .int8Block32 && hostKV.headDim.isMultiple(of: 32) {
          dtype = .int8
          let kPacked = Q8KVBlockLayout.quantizeHeadRows(
            Array(kVals.prefix(elemCount)), headDim: hostKV.headDim)
          let vPacked = Q8KVBlockLayout.quantizeHeadRows(
            Array(vVals.prefix(elemCount)), headDim: hostKV.headDim)
          kData = kPacked.withUnsafeBytes { Data($0) }
          vData = vPacked.withUnsafeBytes { Data($0) }
        } else {
          dtype = .float32
          kData = kVals.prefix(elemCount).withUnsafeBytes { Data($0) }
          vData = vVals.prefix(elemCount).withUnsafeBytes { Data($0) }
        }
        var idxSeqLen = 0
        var idxRowDim = 0
        var idxRatio = 0
        var idxData = Data()
        if let idxCache = hostKV.indexerKeyCache, idxCache.seqLen > 0 {
          idxSeqLen = min(idxCache.seqLen, processedTokens)
          idxRowDim = idxCache.tokenStride
          idxRatio = idxCache.compressRatio
          let keepElems = idxSeqLen * idxRowDim
          idxData = idxCache.rawKeyValues.prefix(keepElems).withUnsafeBytes { Data($0) }
        }
        kvLayers[layerIdx] = LayerKVSnapshot(
          seqLen: clamped,
          numKVHeads: hostKV.numKVHeads,
          headDim: hostKV.headDim,
          storageDType: dtype,
          kRawBytes: kData,
          vRawBytes: vData,
          indexerSeqLen: idxSeqLen,
          indexerRowDim: idxRowDim,
          indexerCompressRatio: idxRatio,
          indexerRawBytes: idxData
        )
      }
    }
    return kvLayers
  }

  // 自己完結フルスナップショットから KV・Indexer・GDN・PLE の全状態を復元する。
  // 既存 GPU バッファを再利用し、異なるセッション間切替や再起動後の復元を高速かつビット一致で行う。
  public mutating func restoreFromFullSnapshot(_ full: Qwen4FullPrefixSnapshot) throws {
    discardDeferredCheckpoints()
    for layerIdx in kvCaches.keys.sorted() {
      guard let snap = full.kvLayers[layerIdx] else {
        attentionDeviceKVByLayer[layerIdx]?.clearLayer(layerIndex: layerIdx)
        kvCaches[layerIdx]?.reset()
        continue
      }
      if let devBox = attentionDeviceKVByLayer[layerIdx],
        try devBox.restoreLayerRaw(layerIndex: layerIdx, snapshot: snap)
      {
        kvCaches[layerIdx]?.reset()
        continue
      }
      // CPU ホスト KV キャッシュ（または storageDType 不一致時）へフォールバック復元する際は、
      // 旧セッションの GPU KV が残って混入しないよう該当層の GPU KV を確実にクリアする。
      attentionDeviceKVByLayer[layerIdx]?.clearLayer(layerIndex: layerIdx)
      kvCaches[layerIdx]?.reset()
      if snap.seqLen > 0 {
        let elemCount = snap.seqLen * snap.numKVHeads * snap.headDim
        let kFloats: [Float]
        let vFloats: [Float]
        if snap.storageDType == .float16 {
          kFloats = snap.kRawBytes.withUnsafeBytes { raw -> [Float] in
            let ptr = raw.bindMemory(to: UInt16.self)
            var out = [Float](repeating: 0, count: elemCount)
            for i in 0..<elemCount { out[i] = Float16Bits(bitPattern: ptr[i]).floatValue }
            return out
          }
          vFloats = snap.vRawBytes.withUnsafeBytes { raw -> [Float] in
            let ptr = raw.bindMemory(to: UInt16.self)
            var out = [Float](repeating: 0, count: elemCount)
            for i in 0..<elemCount { out[i] = Float16Bits(bitPattern: ptr[i]).floatValue }
            return out
          }
        } else if snap.storageDType == .int8 {
          let headRows = snap.seqLen * snap.numKVHeads
          kFloats = snap.kRawBytes.withUnsafeBytes {
            Q8KVBlockLayout.dequantizeHeadRows($0, headRows: headRows, headDim: snap.headDim)
          }
          vFloats = snap.vRawBytes.withUnsafeBytes {
            Q8KVBlockLayout.dequantizeHeadRows($0, headRows: headRows, headDim: snap.headDim)
          }
        } else {
          kFloats = snap.kRawBytes.withUnsafeBytes {
            Array($0.bindMemory(to: Float.self).prefix(elemCount))
          }
          vFloats = snap.vRawBytes.withUnsafeBytes {
            Array($0.bindMemory(to: Float.self).prefix(elemCount))
          }
        }
        try kvCaches[layerIdx]?.append(keys: kFloats, values: vFloats, tokenCount: snap.seqLen)
      }
      if snap.indexerSeqLen > 0, snap.indexerRowDim > 0,
        snap.indexerRawBytes.count == snap.indexerSeqLen * snap.indexerRowDim * 4
      {
        let idxFloats = snap.indexerRawBytes.withUnsafeBytes {
          Array($0.bindMemory(to: Float.self))
        }
        try kvCaches[layerIdx]?.indexerKeyCache?.append(
          keys: idxFloats, tokenCount: snap.indexerSeqLen)
      }
    }

    self.deltaNetStates = full.stepState.deltaNetStates
    for box in uniqueDeltaNetBoxes {
      if !(try box.restoreAllFromHost(full.stepState.deltaNetStates)) {
        box.clear()
      }
    }
    self.pleStates = full.stepState.pleStates
    for box in uniquePLEBoxes {
      if !(try box.restoreAllFromHost(full.stepState.pleStates)) {
        box.clear()
      }
    }
    self.processedTokens = full.tokenCount
  }

  public var totalKVCacheBytes: Int {
    let hostBytes = kvCaches.values.reduce(0) { $0 + $1.activeStorageBytes }
    let deviceBytes = uniqueAttentionKVBoxes.reduce(0) { $0 + $1.activeBytes }
    return hostBytes + deviceBytes
  }

  public var totalSparseAttentionStats: SparseAttentionStats {
    var total = SparseAttentionStats()
    for kv in kvCaches.values {
      total.merge(kv.sparseStats)
    }
    return total
  }

  public mutating func recordProcessed(tokens: Int) {
    processedTokens += tokens
  }

  public mutating func rollback(
    to newProcessedTokens: Int,
    snapshot: Qwen4StepStateSnapshot,
    snapshotIndex: Int? = nil
  ) throws {
    guard newProcessedTokens >= 0 && newProcessedTokens <= processedTokens else {
      throw ModelError.invalidCacheState(
        "Cannot rollback Qwen4Cache from \(processedTokens) to \(newProcessedTokens)."
      )
    }
    pruneDeferredCheckpoints(after: newProcessedTokens)
    for key in kvCaches.keys {
      if attentionDeviceKVByLayer[key]?.hasLayer(key) == true {
        continue
      }
      try kvCaches[key]?.truncate(to: newProcessedTokens)
    }
    for box in uniqueAttentionKVBoxes { box.truncateAll(to: newProcessedTokens) }
    if let snapshotIndex,
      !uniqueDeltaNetBoxes.isEmpty,
      try uniqueDeltaNetBoxes.allSatisfy({ try $0.restoreAllFromSnapshot(slotIndex: snapshotIndex) }
      )
    {
      // GPU 常駐 GDN 状態は GPU->GPU スナップショットコピーで復元済み（ホスト往復ゼロ）。
    } else {
      self.deltaNetStates = snapshot.deltaNetStates
      for box in uniqueDeltaNetBoxes {
        if !(try box.restoreAllFromHost(snapshot.deltaNetStates)) {
          box.clear()
        }
      }
    }
    self.pleStates = snapshot.pleStates
    if let snapshotIndex,
      !uniquePLEBoxes.isEmpty,
      try uniquePLEBoxes.allSatisfy({ try $0.restoreAllFromSnapshot(slotIndex: snapshotIndex) })
    {
      // GPU 常駐 PLE conv 履歴は GPU->GPU スナップショットコピーで復元済み（ホスト往復ゼロ）。
    } else {
      for box in uniquePLEBoxes {
        if !(try box.restoreAllFromHost(snapshot.pleStates)) {
          box.clear()
        }
      }
    }
    self.processedTokens = newProcessedTokens
  }

  public mutating func reset() {
    discardDeferredCheckpoints()
    for key in kvCaches.keys {
      kvCaches[key]?.reset()
    }
    for box in uniqueAttentionKVBoxes { box.clear() }
    for key in deltaNetStates.keys {
      deltaNetStates[key]?.reset()
    }
    for box in uniqueDeltaNetBoxes { box.clear() }
    for key in pleStates.keys {
      pleStates[key]?.reset()
    }
    for box in uniquePLEBoxes { box.clear() }
    processedTokens = 0
  }
}
