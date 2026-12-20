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
  public private(set) var processedTokens: Int

  public init(
    kvCaches: [Int: LayerKVCache],
    deltaNetStates: [Int: GatedDeltaNetState],
    pleStates: [Int: PLEState]
  ) {
    self.kvCaches = kvCaches
    self.deltaNetStates = deltaNetStates
    self.pleStates = pleStates
    self.processedTokens = 0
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
    for key in pleStates.keys {
      pleStates[key]?.reset()
    }
    processedTokens = 0
  }
}
