import AmatsubameCore

import Foundation

// 第 2 層（モデル特化・融合カーネルプロトコル）:
// `CoreComputeBackend`（最小 14 プリミティブ）を継承し、Qwen4 / Vision / Sampling 固有の
// 融合演算を追加する。すべての追加メソッドは `ComputeBackend+Defaults.swift` に
// 参照フォールバック実装を持つため、新規バックエンドは `CoreComputeBackend` のみ実装しても
// 完全動作し、ホットスポットから段階的に GPU カーネル化できる。

// 連続層マルチ GPU で、前段 GPU の実行完了を待つ間に次段 GPU のコマンドバッファを先行記録するための
// 非同期ダウンロード＋遅延ステージングアップロード拡張プロトコル。

// 超長コンテキスト（totalKVLen > indexerBudget）の Lightning Indexer グループ圧縮・Top-K 選択・
// スパース GQA Attention を 100% デバイス完結で実行する任意プロトコル。
public struct TopKRowResult: Sendable, Equatable {
  public let tokenIds: [Int]
  public let logits: [Float]
  public let maxScaled: Float
  public let sumExp: Float

  public init(tokenIds: [Int], logits: [Float], maxScaled: Float, sumExp: Float) {
    self.tokenIds = tokenIds
    self.logits = logits
    self.maxScaled = maxScaled
    self.sumExp = sumExp
  }
}
public struct LogitPenaltyConfig: Sendable, Equatable {
  public let presencePenalty: Float
  public let frequencyPenalty: Float
  public let repetitionPenalty: Float

  public init(
    presencePenalty: Float = 0.0,
    frequencyPenalty: Float = 0.0,
    repetitionPenalty: Float = 1.0
  ) {
    self.presencePenalty = presencePenalty
    self.frequencyPenalty = frequencyPenalty
    self.repetitionPenalty = repetitionPenalty
  }

  public var isActive: Bool {
    presencePenalty != 0.0 || frequencyPenalty != 0.0 || repetitionPenalty != 1.0
  }
}
public protocol ComputeBackend: CoreComputeBackend {
  func elementwiseScale(input: TensorView, scale: Float, output: TensorView) throws
  func elementwiseAddScaled(
    lhs: TensorView,
    rhs: TensorView,
    scale: Float,
    output: TensorView
  ) throws
  func sigmoidMul(
    lhs: TensorView,
    gate: TensorView,
    output: TensorView
  ) throws
  func causalConv1DSiLU(
    input: TensorView,
    weight: TensorView,
    history: TensorView,
    kernelSize: Int,
    updateHistory: Bool,
    output: TensorView
  ) throws
  func causalConv1DSiLUWithSnapshots(
    input: TensorView,
    weight: TensorView,
    history: TensorView,
    snapshotHistories: [TensorView],
    kernelSize: Int,
    updateHistory: Bool,
    output: TensorView
  ) throws
  func splitQGate(
    qGate: TensorView,
    headDim: Int,
    qOut: TensorView,
    gateOut: TensorView
  ) throws
  func copyTensorSlice(
    srcK: TensorView,
    srcV: TensorView?,
    dstK: DeviceBuffer,
    dstV: DeviceBuffer?,
    dstElementOffset: Int,
    dstDType: DType
  ) throws
  func gatherRows(
    src: TensorView,
    rowIndices: [UInt32],
    dst: TensorView
  ) throws
  func scatterAddWeightedRows(
    src: TensorView,
    rowIndices: [UInt32],
    weights: [Float],
    dst: TensorView
  ) throws
  func scaleRows(
    src: TensorView,
    rowWeights: [Float],
    dst: TensorView
  ) throws
  func scaleRows(
    src: TensorView,
    rowWeights: TensorView,
    dst: TensorView
  ) throws
  func sigmoidScaleRows(
    src: TensorView,
    rowLogits: TensorView,
    dst: TensorView
  ) throws
  func rmsNormSiLUMul(
    input: TensorView,
    weight: TensorView,
    gate: TensorView,
    eps: Float,
    weightOffset: Float,
    output: TensorView
  ) throws
  func rmsNormSiLUMul(
    input: TensorView,
    weight: TensorView,
    gate: TensorView,
    gateHeadsPerToken: Int,
    gateTokenStride: Int,
    eps: Float,
    weightOffset: Float,
    output: TensorView
  ) throws
  func rmsNormSigmoidMul(
    input: TensorView,
    weight: TensorView,
    gate: TensorView,
    eps: Float,
    weightOffset: Float,
    output: TensorView
  ) throws
  func rmsNormSigmoidMul(
    input: TensorView,
    weight: TensorView,
    gate: TensorView,
    gateHeadsPerToken: Int,
    gateTokenStride: Int,
    eps: Float,
    weightOffset: Float,
    output: TensorView
  ) throws
  func tryRMSNormSiLUMulLinear(
    input: TensorView,
    weight: TensorView,
    gate: TensorView,
    eps: Float,
    weightOffset: Float,
    useSigmoid: Bool,
    outProj: MatrixWeightView,
    output: TensorView
  ) throws -> Bool
  func tryRMSNormSiLUMulLinear(
    input: TensorView,
    weight: TensorView,
    gate: TensorView,
    gateHeadsPerToken: Int,
    gateTokenStride: Int,
    eps: Float,
    weightOffset: Float,
    useSigmoid: Bool,
    outProj: MatrixWeightView,
    output: TensorView
  ) throws -> Bool
  func moeRouterTopK(
    logits: TensorView,
    topK: Int,
    normalizeWeights: Bool
  ) throws -> (indices: [Int], weights: [Float])
  func moeRouterTopKAndHidden(
    logits: TensorView,
    hiddenStates: TensorView,
    topK: Int,
    normalizeWeights: Bool
  ) throws -> (indices: [Int], weights: [Float], hidden: [Float])
  func concatMTPEmbedHidden(
    normEmbed: TensorView,
    normHidden: TensorView,
    hcCount: Int,
    embedFirst: Bool,
    output: TensorView
  ) throws

  // Qwen4 固有複合カーネル（既定実装は参照 CPU 経路、VulkanBackend は専用 SPIR-V で実行）
  func scaledSilu(input: TensorView, scale: Float, output: TensorView) throws

  func scaledSigmoidScale(
    input: TensorView,
    preScale: Float,
    postScale: Float,
    output: TensorView
  ) throws

  func hyperConnectionSigmoidMulMean(
    logits: TensorView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws

  func hyperConnectionUpSigmoidMulMean(
    downAct: TensorView,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws

  func hyperConnectionUpSigmoidMulMean(
    downInput: TensorView,
    downScale: Float,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws

  func hyperConnectionStreamMean(
    weighted: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws

  func hyperConnectionStreamInject(
    residual: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    output: TensorView
  ) throws

  func hyperConnectionUpSigmoidMulMeanWithQ81(
    downInput: TensorView,
    downScale: Float,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws -> DeviceBuffer?

  func hyperConnectionUpSigmoidMulMeanWithQ81Strided(
    combinedInput: TensorView,
    inFeatures: Int,
    downScale: Float,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws -> DeviceBuffer?

  func tryHyperConnectionUpSigmoidMulMeanStrided(
    combinedInput: TensorView,
    inFeatures: Int,
    downScale: Float,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws -> Bool

  func tryLinearPreQuantized(
    q81Input: DeviceBuffer,
    rows: Int,
    weight: MatrixWeightView,
    output: TensorView
  ) throws -> Bool

  func hyperConnectionStreamInject(
    residual: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    preScale: Float,
    postScale: Float,
    output: TensorView
  ) throws

  func hyperConnectionStreamInject(
    residual: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    injectionWeightRowStride: Int,
    preScale: Float,
    postScale: Float,
    output: TensorView
  ) throws

  func hyperConnectionStreamInjectAndRMSNorm(
    residual: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    preScale: Float,
    postScale: Float,
    normWeight: TensorView,
    eps: Float,
    weightOffset: Float,
    outResidual: TensorView,
    outNormed: TensorView
  ) throws

  func hyperConnectionStreamInjectAndRMSNorm(
    residual: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    injectionWeightRowStride: Int,
    preScale: Float,
    postScale: Float,
    normWeight: TensorView,
    eps: Float,
    weightOffset: Float,
    outResidual: TensorView,
    outNormed: TensorView
  ) throws

  func hyperConnectionExpandStreams(
    embeddings: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws

  func pleGatedValue(
    keyNormed: TensorView,
    queryNormed: TensorView,
    value: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws

  func pleDilatedConv1DSiLUAdd(
    input: TensorView,
    weight: TensorView,
    history: TensorView,
    residual: TensorView,
    kernelSize: Int,
    dilation: Int,
    updateHistory: Bool,
    output: TensorView
  ) throws

  // MoE Wave 4 融合リダクション: 最大 8 個のエキスパート出力を 1 パスで accum へ重み付き加算する。
  func moeReduceWeighted(
    accum: TensorView,
    expertOutputs: [TensorView],
    weights: [Float]
  ) throws

  func causalGQAAttention(
    q: TensorView,
    k: TensorView,
    v: TensorView,
    pastLen: Int,
    scale: Float,
    output: TensorView
  ) throws

  func gatedDeltaNetRecurrence(
    convOut: TensorView,
    rawA: TensorView,
    rawB: TensorView,
    aLog: TensorView,
    dtBias: TensorView,
    numKHeads: Int,
    numVHeads: Int,
    headKDim: Int,
    headVDim: Int,
    tiledKeyHeads: Bool,
    state: TensorView,
    output: TensorView
  ) throws

  func gatedDeltaNetRecurrenceWithSnapshots(
    convOut: TensorView,
    rawA: TensorView,
    rawB: TensorView,
    aLog: TensorView,
    dtBias: TensorView,
    numKHeads: Int,
    numVHeads: Int,
    headKDim: Int,
    headVDim: Int,
    tiledKeyHeads: Bool,
    state: TensorView,
    snapshotStates: [TensorView],
    output: TensorView
  ) throws

  var supportsStridedGatedDeltaNetConvStep: Bool { get }

  func tryGatedDeltaNetConvRecurrence(
    rawQKV: TensorView,
    qkvRowStride: Int,
    convWeight: TensorView,
    histIn: TensorView,
    histOut: TensorView,
    rawA: TensorView,
    rawARowStride: Int,
    rawB: TensorView,
    rawBRowStride: Int,
    aLog: TensorView,
    dtBias: TensorView,
    numKHeads: Int,
    numVHeads: Int,
    headKDim: Int,
    headVDim: Int,
    tiledKeyHeads: Bool,
    state: TensorView,
    output: TensorView
  ) throws -> Bool

  func tryGatedDeltaNetConvRecurrenceWithSnapshots(
    rawQKV: TensorView,
    qkvRowStride: Int,
    convWeight: TensorView,
    histIn: TensorView,
    histOut: TensorView,
    snapshotHistories: [TensorView],
    rawA: TensorView,
    rawARowStride: Int,
    rawB: TensorView,
    rawBRowStride: Int,
    aLog: TensorView,
    dtBias: TensorView,
    numKHeads: Int,
    numVHeads: Int,
    headKDim: Int,
    headVDim: Int,
    tiledKeyHeads: Bool,
    state: TensorView,
    snapshotStates: [TensorView],
    output: TensorView
  ) throws -> Bool

  func argmaxRows(logits: TensorView) throws -> [Int]

  func topKRows(logits: TensorView, k: Int, temperature: Float) throws -> [TopKRowResult]

  // 出現済みトークン（疎ペア配列 (tokenId, baseCount)）と MTP 検証バッチ行ごとの追加トークンに対して
  // repetition_penalty / frequency_penalty / presence_penalty をインプレース適用する。
  func applyLogitPenalties(
    logits: TensorView,
    tokenIds: [UInt32],
    tokenCounts: [UInt32],
    rowAddedTokens: [UInt32],
    config: LogitPenaltyConfig
  ) throws

  // 構造化出力（json_object / json_schema）向けに、許可トークンビットマスク（1 bit/token）で
  // 不許可トークンのロジットを有限最小値（-1.0e30）へインプレース上書きする。
  func applyLogitBitmask(
    logits: TensorView,
    allowedBitmask: [UInt32]
  ) throws

  func splitLastDim(
    input: TensorView,
    firstCols: Int,
    first: TensorView,
    second: TensorView
  ) throws

  func splitLastDim(
    input: TensorView,
    firstCols: Int,
    firstSiluScale: Float,
    first: TensorView,
    second: TensorView
  ) throws

  // 結合線形射影（input @ weight^T）と最終次元の 2 分割（＋任意で first 側 scaledSilu）を
  // 1 ステップで実行する。Vulkan の Split-K CoopMat 経路では reduce_splitk と列分割を融合し、
  // 中間 combined バッファ・追加ディスパッチ・フルバリアを排除する。
  func linearSplitLastDim(
    input: TensorView,
    weight: MatrixWeightView,
    firstCols: Int,
    firstSiluScale: Float,
    first: TensorView,
    second: TensorView
  ) throws

  func splitLastDim4(
    input: TensorView,
    first: TensorView,
    second: TensorView,
    third: TensorView,
    fourth: TensorView
  ) throws

  func quantizedEmbeddingLookup(
    table: MatrixWeightView,
    tokenIds: [Int],
    output: TensorView
  ) throws

  func fusedAttnQKVSplitNormRoPE(
    qkvCombined: TensorView,
    qNormWeight: TensorView,
    kNormWeight: TensorView,
    numHeads: Int,
    numKVHeads: Int,
    headDim: Int,
    rotaryDim: Int,
    posBase: Int,
    ropeTheta: Double,
    eps: Float,
    weightOffset: Float,
    qOut: TensorView,
    kOut: TensorView,
    vOut: TensorView,
    gateOut: TensorView
  ) throws

  // Vision Encoder (ViT) GPU 常駐化プリミティブ 4 種。
  func layerNorm(
    input: TensorView,
    weight: TensorView,
    bias: TensorView,
    eps: Float,
    output: TensorView
  ) throws

  // Linear 出力直後の融合後処理:
  // - residual == nil && !applyGELU: data[r, c] += bias[c]
  // - residual == nil && applyGELU:  data[r, c] = gelu_tanh(data[r, c] + bias[c])
  // - residual != nil:               residual[r, c] += data[r, c] + bias[c]
  func addBiasPostLinear(
    data: TensorView,
    bias: TensorView,
    residual: TensorView?,
    applyGELU: Bool
  ) throws

  func visionRoPE2D(
    qkv: TensorView,
    cosTable: TensorView,
    sinTable: TensorView,
    numHeads: Int,
    headDim: Int
  ) throws

  func visionBidirectionalAttention(
    qkv: TensorView,
    output: TensorView,
    numHeads: Int,
    headDim: Int,
    scale: Float
  ) throws

  // 指定範囲をデバイス上でゼロ初期化する（VulkanBackend は vkCmdFillBuffer で PCIe 転送ゼロ実行）。
  func clearBuffer(_ buffer: DeviceBuffer, offset: Int, byteCount: Int) throws

  // MTP 投機ドラフト用の軽量 Q4_K 重みコピーをデバイス上でオンザフライ生成する。
  // 非対応バックエンド・VRAM 余裕不足・対象外形式では nil を返し、呼び出し側は元の重みをそのまま使う。
  func makeDraftQ4KWeight(
    from weight: MatrixWeightView,
    minFreeVRAMMarginBytes: UInt64
  ) throws -> MatrixWeightView?
}
public protocol AsyncStageHandoffBackend: ComputeBackend {
  func beginAsyncStageDownload(from view: TensorView) throws -> (any Sendable)?
  func recordDeferredStageUpload(
    to view: TensorView,
    fillStaging: @escaping @Sendable (UnsafeMutableRawBufferPointer) throws -> Void
  ) throws -> Bool
  func finishAsyncStageDownload(
    _ token: any Sendable,
    into dest: UnsafeMutableRawBufferPointer
  ) throws
  func cancelAsyncStageDownload(_ token: any Sendable)
  func clearPendingDeferredUpload()
  func submitDeferredStageNonBlocking() throws
}
extension AsyncStageHandoffBackend {
  public func submitDeferredStageNonBlocking() throws {
    try kickPendingWork()
  }
}
public protocol DeviceSparseAttentionBackend: ComputeBackend {
  func poolIndexerKeyGroups(
    rawKeys: DeviceBuffer,
    groupKeys: DeviceBuffer,
    startGroup: Int,
    groupCount: Int,
    compressRatio: Int,
    rowDim: Int
  ) throws

  func sparseCausalGQAAttention(
    q: TensorView,
    k: TensorView,
    v: TensorView,
    indexerQ: TensorView,
    indexerGroupK: TensorView,
    pastLen: Int,
    scale: Float,
    budget: Int,
    compressRatio: Int,
    output: TensorView
  ) throws
}
