// Layer 1 Engram / PLE 層の推論状態（直近 N-1 トークン履歴 + Dilated Causal Conv1D 履歴）。
public struct PLEState: Sendable {
  public let contextLength: Int
  public let eosTokenId: Int
  public let hcWidth: Int
  public let convHistoryLength: Int

  // 直近 ngramSize - 1 トークン（初期値は eosTokenId 埋め）
  public var previousTokens: [Int]
  private var _convHistory: [Float]?

  public var convHistoryElementCount: Int {
    hcWidth * convHistoryLength
  }

  public var isConvHistoryZero: Bool {
    _convHistory == nil
  }

  // 形状: [hcWidth, (convKernelSize - 1) * dilation]
  public var convHistory: [Float] {
    get {
      if let existing = _convHistory {
        return existing
      }
      let count = hcWidth * convHistoryLength
      return count > 0 ? [Float](repeating: 0, count: count) : []
    }
    set {
      _convHistory = newValue
    }
    _modify {
      if _convHistory == nil {
        let count = hcWidth * convHistoryLength
        _convHistory = count > 0 ? [Float](repeating: 0, count: count) : []
      }
      var tmp = _convHistory!
      _convHistory = nil
      defer { _convHistory = tmp }
      yield &tmp
    }
  }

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
    self._convHistory = nil
  }

  public mutating func reset() {
    for i in 0..<previousTokens.count {
      previousTokens[i] = eosTokenId
    }
    _convHistory = nil
  }
}
