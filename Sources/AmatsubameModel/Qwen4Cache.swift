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
  public private(set) var processedTokens: Int

  public init(
    kvCaches: [Int: LayerKVCache],
    deltaNetStates: [Int: GatedDeltaNetState],
    pleStates: [Int: PLEState],
    deltaNetDeviceStates: DeltaNetDeviceStateBox? = nil
  ) {
    self.kvCaches = kvCaches
    self.deltaNetStates = deltaNetStates
    self.pleStates = pleStates
    self.deltaNetDeviceStates = deltaNetDeviceStates
    self.processedTokens = 0
  }

  public mutating func syncDeviceStatesToHost() throws {
    guard let box = deltaNetDeviceStates else { return }
    for key in deltaNetStates.keys {
      if var hostState = deltaNetStates[key] {
        try box.syncLayerToHost(layerIndex: key, into: &hostState)
        deltaNetStates[key] = hostState
      }
    }
  }

  public var totalKVCacheBytes: Int {
    kvCaches.values.reduce(0) { $0 + $1.activeStorageBytes }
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
      try kvCaches[key]?.truncate(to: newProcessedTokens)
    }
    self.deltaNetStates = snapshot.deltaNetStates
    self.deltaNetDeviceStates?.clear()
    self.pleStates = snapshot.pleStates
    self.processedTokens = newProcessedTokens
  }

  public mutating func reset() {
    for key in kvCaches.keys {
      kvCaches[key]?.reset()
    }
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
