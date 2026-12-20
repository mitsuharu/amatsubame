import AmatsubameBackend
import AmatsubameCore
import Foundation

// GPU バックエンド上で GatedDeltaNet の Conv1D 履歴と再帰状態 S（約 2 MB/層）を
// VRAM 常駐させ、トークン毎の 120 MB PCIe 往復をゼロにする内部ホルダ。
public final class DeltaNetDeviceStateBox: @unchecked Sendable {
  public struct LayerDeviceState {
    public let convHistory: TensorView
    public let recurrentState: TensorView
  }

  private let backend: any ComputeBackend
  private let lock = NSLock()
  private var states: [Int: LayerDeviceState] = [:]

  public init(backend: any ComputeBackend) {
    self.backend = backend
  }

  deinit {
    clear()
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
    let histData =
      initial.convHistoryLength > 0
      ? initial.convHistory
      : [Float](repeating: 0, count: initial.convDim)
    let convHistView = try backend.uploadFloat32(histData, shape: histShape)
    let stateShape = try TensorShape([initial.numVHeads, initial.headKDim, initial.headVDim])
    let stateView: TensorView
    do {
      stateView = try backend.uploadFloat32(initial.recurrentState, shape: stateShape)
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

  public func invalidateLayer(_ layerIndex: Int) {
    lock.lock()
    let removed = states.removeValue(forKey: layerIndex)
    lock.unlock()
    if let removed {
      backend.release(removed.convHistory.buffer)
      backend.release(removed.recurrentState.buffer)
    }
  }

  public func clear() {
    lock.lock()
    let all = Array(states.values)
    states.removeAll()
    lock.unlock()
    for entry in all {
      backend.release(entry.convHistory.buffer)
      backend.release(entry.recurrentState.buffer)
    }
  }
}

// GPU バックエンド上で full_attention 層の KV キャッシュと Indexer Key を VRAM 常駐させ、
// 密アテンション範囲（totalKVLen <= indexerBudget）のトークン毎 PCIe 往復をゼロにするホルダ。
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

    var kvRowDim: Int { numKVHeads * headDim }
  }

  private let backend: any ComputeBackend
  private let lock = NSLock()
  private var layers: [Int: LayerDeviceKV] = [:]

  public init(backend: any ComputeBackend) {
    self.backend = backend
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
      total += entry.seqLen * entry.kvRowDim * 4 * 2
      if entry.indexerKBuffer != nil {
        total += entry.indexerSeqLen * entry.indexerRowDim * 4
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

    if entry == nil {
      let cap = max(512, seqLen)
      let bytes = cap * kvRowDim * 4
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
        indexerRowDim: 0
      )
    }

    var current = entry!
    let needed = current.seqLen + seqLen
    if needed > current.capacity {
      let newCap = max(current.capacity * 2, needed)
      let newBytes = newCap * kvRowDim * 4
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
        let oldKView = try TensorView(buffer: current.kBuffer, shape: oldShape, dtype: .float32)
        let oldVView = try TensorView(buffer: current.vBuffer, shape: oldShape, dtype: .float32)
        try backend.copyTensorSlice(
          srcK: oldKView,
          srcV: oldVView,
          dstK: newK,
          dstV: newV,
          dstElementOffset: 0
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
      dstElementOffset: current.seqLen * kvRowDim
    )
    current.seqLen = needed

    lock.lock()
    layers[layerIndex] = current
    lock.unlock()

    let fullShape = try TensorShape([needed, numKVHeads, headDim])
    let kView = try TensorView(buffer: current.kBuffer, shape: fullShape, dtype: .float32)
    let vView = try TensorView(buffer: current.vBuffer, shape: fullShape, dtype: .float32)
    return (kView, vView, needed)
  }

  public func appendIndexerK(
    layerIndex: Int,
    kNormed: TensorView,
    rowDim: Int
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
    }

    lock.lock()
    layers[layerIndex] = current
    lock.unlock()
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
    }
    if entry.seqLen > 0 {
      let fullShape = try TensorShape([entry.seqLen, entry.numKVHeads, entry.headDim])
      let kView = try TensorView(buffer: entry.kBuffer, shape: fullShape, dtype: .float32)
      let vView = try TensorView(buffer: entry.vBuffer, shape: fullShape, dtype: .float32)
      let kHost = try backend.downloadFloat32(kView)
      let vHost = try backend.downloadFloat32(vView)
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

  public func truncateAll(to newSeqLen: Int) {
    lock.lock()
    defer { lock.unlock() }
    for key in layers.keys {
      if var entry = layers[key] {
        entry.seqLen = min(entry.seqLen, newSeqLen)
        entry.indexerSeqLen = min(entry.indexerSeqLen, newSeqLen)
        layers[key] = entry
      }
    }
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
    }
  }
}

// 投機的デコードの検証バッチ内で各トークン位置の直後に記録する再帰状態スナップショット。
// KV キャッシュは切り詰め（truncate）で巻き戻せるが、GatedDeltaNet SSM と PLE は不可逆なため
// トークン単位のスナップショットから正確に復元する。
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
}

// Qwen4 全体の推論状態キャッシュ（full_attention の KV、linear_attention の SSM、Layer 1 PLE）。
public struct Qwen4Cache: Sendable {
  public var kvCaches: [Int: LayerKVCache]
  public var deltaNetStates: [Int: GatedDeltaNetState]
  public var pleStates: [Int: PLEState]
  public let deltaNetDeviceStates: DeltaNetDeviceStateBox?
  public let attentionDeviceKV: AttentionDeviceKVBox?
  public private(set) var processedTokens: Int

  public init(
    kvCaches: [Int: LayerKVCache],
    deltaNetStates: [Int: GatedDeltaNetState],
    pleStates: [Int: PLEState],
    deltaNetDeviceStates: DeltaNetDeviceStateBox? = nil,
    attentionDeviceKV: AttentionDeviceKVBox? = nil
  ) {
    self.kvCaches = kvCaches
    self.deltaNetStates = deltaNetStates
    self.pleStates = pleStates
    self.deltaNetDeviceStates = deltaNetDeviceStates
    self.attentionDeviceKV = attentionDeviceKV
    self.processedTokens = 0
  }

  public mutating func syncDeviceStatesToHost() throws {
    if let box = deltaNetDeviceStates {
      for key in deltaNetStates.keys {
        if var hostState = deltaNetStates[key] {
          try box.syncLayerToHost(layerIndex: key, into: &hostState)
          deltaNetStates[key] = hostState
        }
      }
    }
  }

  public var totalKVCacheBytes: Int {
    let hostBytes = kvCaches.values.reduce(0) { $0 + $1.activeStorageBytes }
    let deviceBytes = attentionDeviceKV?.activeBytes ?? 0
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
    snapshot: Qwen4StepStateSnapshot
  ) throws {
    guard newProcessedTokens >= 0 && newProcessedTokens <= processedTokens else {
      throw ModelError.invalidCacheState(
        "Cannot rollback Qwen4Cache from \(processedTokens) to \(newProcessedTokens)."
      )
    }
    for key in kvCaches.keys {
      if attentionDeviceKV?.hasLayer(key) == true {
        continue
      }
      try kvCaches[key]?.truncate(to: newProcessedTokens)
    }
    self.attentionDeviceKV?.truncateAll(to: newProcessedTokens)
    self.deltaNetStates = snapshot.deltaNetStates
    self.deltaNetDeviceStates?.clear()
    self.pleStates = snapshot.pleStates
    self.processedTokens = newProcessedTokens
  }

  public mutating func reset() {
    for key in kvCaches.keys {
      kvCaches[key]?.reset()
    }
    attentionDeviceKV?.clear()
    for key in deltaNetStates.keys {
      deltaNetStates[key]?.reset()
    }
    deltaNetDeviceStates?.clear()
    for key in pleStates.keys {
      pleStates[key]?.reset()
    }
    processedTokens = 0
  }
}
