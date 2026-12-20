// full_attention 層 1 層分の因果 KV キャッシュ（[seqLen, numKVHeads, headDim] 行優先）。
public struct LayerKVCache: Sendable {
  public let numKVHeads: Int
  public let headDim: Int
  public private(set) var seqLen: Int
  public private(set) var keys: [Float]
  public private(set) var values: [Float]

  public init(numKVHeads: Int, headDim: Int, initialCapacityTokens: Int = 64) {
    self.numKVHeads = numKVHeads
    self.headDim = headDim
    self.seqLen = 0
    let reserveCount = max(0, initialCapacityTokens) * numKVHeads * headDim
    self.keys = []
    self.values = []
    self.keys.reserveCapacity(reserveCount)
    self.values.reserveCapacity(reserveCount)
  }

  public mutating func append(
    keys newKeys: [Float],
    values newValues: [Float],
    tokenCount: Int
  ) throws {
    let expectedCount = tokenCount * numKVHeads * headDim
    guard newKeys.count == expectedCount, newValues.count == expectedCount else {
      throw ModelError.invalidCacheState(
        "KV append element count mismatch: expected \(expectedCount), "
          + "got keys=\(newKeys.count), values=\(newValues.count)."
      )
    }
    self.keys.append(contentsOf: newKeys)
    self.values.append(contentsOf: newValues)
    self.seqLen += tokenCount
  }

  public mutating func truncate(to newSeqLen: Int) throws {
    guard newSeqLen >= 0 && newSeqLen <= seqLen else {
      throw ModelError.invalidCacheState(
        "Cannot truncate LayerKVCache of length \(seqLen) to \(newSeqLen)."
      )
    }
    let keepCount = newSeqLen * numKVHeads * headDim
    if keepCount < keys.count {
      keys.removeSubrange(keepCount..<keys.count)
      values.removeSubrange(keepCount..<values.count)
    }
    seqLen = newSeqLen
  }

  public mutating func reset() {
    keys.removeAll(keepingCapacity: true)
    values.removeAll(keepingCapacity: true)
    seqLen = 0
  }
}
