// GatedDeltaNet 1 層分の固定長推論状態（因果 Conv1D 履歴 + FP32 再帰状態行列 S）。
// シーケンス長に依存せず常に一定サイズ（実モデルで 1 層約 2 MB、30 層合計 60 MB）。
public struct GatedDeltaNetState: Sendable {
  public let convDim: Int
  public let convHistoryLength: Int
  public let numVHeads: Int
  public let headKDim: Int
  public let headVDim: Int

  // 形状: [convDim, convHistoryLength]（直近 kernelSize - 1 トークンの Conv1D 入力履歴）
  public var convHistory: [Float]
  // 形状: [numVHeads, headKDim, headVDim]（FP32 保持必須）
  public var recurrentState: [Float]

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
    self.convHistory = [Float](repeating: 0, count: convDim * self.convHistoryLength)
    self.recurrentState = [Float](repeating: 0, count: numVHeads * headKDim * headVDim)
  }

  public mutating func reset() {
    for i in 0..<convHistory.count {
      convHistory[i] = 0
    }
    for i in 0..<recurrentState.count {
      recurrentState[i] = 0
    }
  }
}
