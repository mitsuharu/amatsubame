// Layer 1 Engram / PLE 層の推論状態（直近 N-1 トークン履歴 + Dilated Causal Conv1D 履歴）。
public struct PLEState: Sendable {
  public let contextLength: Int
  public let eosTokenId: Int
  public let hcWidth: Int
  public let convHistoryLength: Int

  // 直近 ngramSize - 1 トークン（初期値は eosTokenId 埋め）
  public var previousTokens: [Int]
  // 形状: [hcWidth, (convKernelSize - 1) * dilation]
  public var convHistory: [Float]

  public init(
    ngramSize: Int,
    eosTokenId: Int,
    hcWidth: Int,
    convKernelSize: Int
  ) {
    let ctxLen = max(0, ngramSize - 1)
    let dilation = max(1, ngramSize)
    let histLen = max(0, (convKernelSize - 1) * dilation)

    self.contextLength = ctxLen
    self.eosTokenId = eosTokenId
    self.hcWidth = hcWidth
    self.convHistoryLength = histLen
    self.previousTokens = [Int](repeating: eosTokenId, count: ctxLen)
    self.convHistory = [Float](repeating: 0, count: hcWidth * histLen)
  }

  public mutating func reset() {
    for i in 0..<previousTokens.count {
      previousTokens[i] = eosTokenId
    }
    for i in 0..<convHistory.count {
      convHistory[i] = 0
    }
  }
}
