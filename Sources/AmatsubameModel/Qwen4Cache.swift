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

  public mutating func recordProcessed(tokens: Int) {
    processedTokens += tokens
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
