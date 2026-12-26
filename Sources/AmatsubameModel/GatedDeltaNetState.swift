// GatedDeltaNet 1 層分の固定長推論状態（因果 Conv1D 履歴 + FP32 再帰状態行列 S）。
// シーケンス長に依存せず常に一定サイズ（実モデルで 1 層約 2 MB、30 層合計 60 MB）。
// GPU 常駐実行時の新規キャッシュ生成（makeCache）で毎回 65 MiB のホストゼロ配列を確保しないよう、
// 初期ゼロ状態を遅延実体化（nil 保持）とし、ホスト読み出し・変更時のみ実配列を生成する。
public struct GatedDeltaNetState: Sendable {
  public let convDim: Int
  public let convHistoryLength: Int
  public let numVHeads: Int
  public let headKDim: Int
  public let headVDim: Int

  private var _convHistory: [Float]?
  private var _recurrentState: [Float]?

  public var convHistoryElementCount: Int {
    convDim * convHistoryLength
  }

  public var recurrentElementCount: Int {
    numVHeads * headKDim * headVDim
  }

  public var isConvHistoryZero: Bool {
    _convHistory == nil
  }

  public var isRecurrentStateZero: Bool {
    _recurrentState == nil
  }

  // 形状: [convDim, convHistoryLength]（直近 kernelSize - 1 トークンの Conv1D 入力履歴）
  public var convHistory: [Float] {
    get {
      if let existing = _convHistory {
        return existing
      }
      let count = convDim * convHistoryLength
      return count > 0 ? [Float](repeating: 0, count: count) : []
    }
    set {
      _convHistory = newValue
    }
    _modify {
      if _convHistory == nil {
        let count = convDim * convHistoryLength
        _convHistory = count > 0 ? [Float](repeating: 0, count: count) : []
      }
      var tmp = _convHistory!
      _convHistory = nil
      defer { _convHistory = tmp }
      yield &tmp
    }
  }

  // 形状: [numVHeads, headKDim, headVDim]（FP32 保持必須）
  public var recurrentState: [Float] {
    get {
      if let existing = _recurrentState {
        return existing
      }
      let count = numVHeads * headKDim * headVDim
      return count > 0 ? [Float](repeating: 0, count: count) : []
    }
    set {
      _recurrentState = newValue
    }
    _modify {
      if _recurrentState == nil {
        let count = numVHeads * headKDim * headVDim
        _recurrentState = count > 0 ? [Float](repeating: 0, count: count) : []
      }
      var tmp = _recurrentState!
      _recurrentState = nil
      defer { _recurrentState = tmp }
      yield &tmp
    }
  }

  public init(
    convDim: Int,
    convKernelDim: Int,
    numVHeads: Int,
    headKDim: Int,
    headVDim: Int
  ) {
    self.convDim = convDim
    self.convHistoryLength = max(0, convKernelDim - 1)
    self.numVHeads = numVHeads
    self.headKDim = headKDim
    self.headVDim = headVDim
    self._convHistory = nil
    self._recurrentState = nil
  }

  public mutating func reset() {
    _convHistory = nil
    _recurrentState = nil
  }
}
