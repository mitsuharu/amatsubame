import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights
import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

// Qwen Sparse Attention の Lightning Indexer グループ選択ロジック。
// 長文（totalKVLen > budget）時に上位グループ + 未完の末尾トークンだけを因果的に選択する。
public enum LightningIndexerSelector {
  public static func selectCausalTokenIndices(
    groupScores: [Float],
    queryPosition: Int,
    totalKVLen: Int,
    budget: Int,
    compressRatio: Int
  ) -> [Int] {
    let validTokens = min(queryPosition + 1, totalKVLen)
    guard validTokens > 0 else { return [] }
    if validTokens <= budget || compressRatio <= 0 {
      return Array(0..<validTokens)
    }

    let completeGroups = validTokens / compressRatio
    let groupBudget = max(1, budget / compressRatio)
    let availableGroups = min(completeGroups, groupScores.count)

    // 因果制約を満たす完了済みグループから上位 groupBudget 個を安定ソートで選ぶ。
    let rankedGroups = (0..<availableGroups).sorted { lhs, rhs in
      if groupScores[lhs] != groupScores[rhs] {
        return groupScores[lhs] > groupScores[rhs]
      }
      return lhs < rhs
    }
    let chosenGroups = rankedGroups.prefix(groupBudget).sorted()

    var selected: [Int] = []
    selected.reserveCapacity(chosenGroups.count * compressRatio + compressRatio)
    for group in chosenGroups {
      let base = group * compressRatio
      for offset in 0..<compressRatio {
        selected.append(base + offset)
      }
    }

    // 末尾の未完グループ（最大 compressRatio - 1 トークン）を常に含める。
    let tailStart = completeGroups * compressRatio
    if tailStart < validTokens {
      for pos in tailStart..<validTokens {
        selected.append(pos)
      }
    }
    return selected
  }
}

// Qwen4 の full_attention 層（GQA + Partial RoPE + Per-Head Sigmoid Gate + Indexer）。
public struct Qwen4SparseAttention: Sendable {
  public let hiddenSize: Int
  public let numHeads: Int
  public let numKVHeads: Int
  public let headDim: Int
  public let rotaryDim: Int
  public let ropeTheta: Double
  public let rmsNormEps: Float
  public let indexerBudget: Int
  public let indexerCompressRatio: Int

  public let qProj: MatrixWeightView
  public let kProj: MatrixWeightView
  public let vProj: MatrixWeightView
  public let oProj: MatrixWeightView
  public let qNorm: TensorView
  public let kNorm: TensorView

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws {
    self.hiddenSize = config.hiddenSize
    self.numHeads = config.numAttentionHeads
    self.numKVHeads = config.numKeyValueHeads
    self.headDim = config.headDim
    self.rotaryDim = config.rotaryDim
    self.ropeTheta = config.ropeParameters.ropeTheta
    self.rmsNormEps = Float(config.rmsNormEps)
    self.indexerBudget = config.indexerBudget
    self.indexerCompressRatio = config.indexerCompressRatio

    let prefix = "model.language_model.layers.\(layerIndex).self_attn"
    self.qProj = try WeightLoader.loadMatrix(
      named: "\(prefix).q_proj.weight",
      outFeatures: numHeads * headDim * 2,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.kProj = try WeightLoader.loadMatrix(
      named: "\(prefix).k_proj.weight",
      outFeatures: numKVHeads * headDim,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.vProj = try WeightLoader.loadMatrix(
      named: "\(prefix).v_proj.weight",
      outFeatures: numKVHeads * headDim,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.oProj = try WeightLoader.loadMatrix(
      named: "\(prefix).o_proj.weight",
      outFeatures: hiddenSize,
      inFeatures: numHeads * headDim,
      from: store,
      onto: backend
    )
    self.qNorm = try WeightLoader.loadTensor(
      named: "\(prefix).q_norm.weight",
      expectedShape: [headDim],
      from: store,
      onto: backend
    )
    self.kNorm = try WeightLoader.loadTensor(
      named: "\(prefix).k_norm.weight",
      expectedShape: [headDim],
      from: store,
      onto: backend
    )
  }

  public func forward(
    hiddenStates: TensorView,
    cache: inout LayerKVCache?,
    backend: any ComputeBackend
  ) throws -> TensorView {
    guard hiddenStates.shape.rank == 2, hiddenStates.shape.dimensions[1] == hiddenSize else {
      throw ModelError.invalidInputShape(
        component: "Qwen4SparseAttention.forward",
        expected: "[seqLen, \(hiddenSize)]",
        actual: "\(hiddenStates.shape)"
      )
    }
    let seqLen = hiddenStates.shape.dimensions[0]
    let pastLen = cache?.seqLen ?? 0

    // 1. Q+Gate, K, V 線形射影
    let qGateView = try backend.allocateTensor(
      shape: try TensorShape([seqLen, numHeads * headDim * 2])
    )
    defer { backend.release(qGateView.buffer) }
    try backend.linear(input: hiddenStates, weight: qProj, output: qGateView)

    let kRawView = try backend.allocateTensor(
      shape: try TensorShape([seqLen, numKVHeads * headDim])
    )
    defer { backend.release(kRawView.buffer) }
    try backend.linear(input: hiddenStates, weight: kProj, output: kRawView)

    let vRawView = try backend.allocateTensor(
      shape: try TensorShape([seqLen, numKVHeads * headDim])
    )
    defer { backend.release(vRawView.buffer) }
    try backend.linear(input: hiddenStates, weight: vProj, output: vRawView)

    // 2. q_proj 出力 [seqLen, numHeads, 2 * headDim] をヘッド単位で Q と Gate へ分割する
    let qGateValues = try backend.downloadFloat32(qGateView)
    var qValues = [Float](repeating: 0, count: seqLen * numHeads * headDim)
    var gateValues = [Float](repeating: 0, count: seqLen * numHeads * headDim)
    for t in 0..<seqLen {
      for h in 0..<numHeads {
        let srcBase = (t * numHeads + h) * (headDim * 2)
        let dstBase = (t * numHeads + h) * headDim
        for d in 0..<headDim {
          qValues[dstBase + d] = qGateValues[srcBase + d]
          gateValues[dstBase + d] = qGateValues[srcBase + headDim + d]
        }
      }
    }

    let qShape = try TensorShape([seqLen, numHeads, headDim])
    let kShape = try TensorShape([seqLen, numKVHeads, headDim])
    let qUnnormed = try backend.uploadFloat32(qValues, shape: qShape)
    defer { backend.release(qUnnormed.buffer) }
    let kUnnormed = try TensorView(buffer: kRawView.buffer, shape: kShape, dtype: .float32)

    // 3. QK RMSNorm（1.0 + weight）
    let qNormed = try backend.allocateTensor(shape: qShape)
    defer { backend.release(qNormed.buffer) }
    try backend.rmsNorm(
      input: qUnnormed,
      weight: qNorm,
      eps: rmsNormEps,
      weightOffset: 1.0,
      groupSize: nil,
      output: qNormed
    )

    let kNormed = try backend.allocateTensor(shape: kShape)
    defer { backend.release(kNormed.buffer) }
    try backend.rmsNorm(
      input: kUnnormed,
      weight: kNorm,
      eps: rmsNormEps,
      weightOffset: 1.0,
      groupSize: nil,
      output: kNormed
    )

    // 4. Partial RoPE（先頭 rotaryDim 次元のみ回転）
    let positions = Array(pastLen..<(pastLen + seqLen))
    let qRotated = try backend.allocateTensor(shape: qShape)
    defer { backend.release(qRotated.buffer) }
    try backend.applyPartialRoPE(
      tensor: qNormed,
      positions: positions,
      rotaryDim: rotaryDim,
      ropeTheta: ropeTheta,
      output: qRotated
    )

    let kRotated = try backend.allocateTensor(shape: kShape)
    defer { backend.release(kRotated.buffer) }
    try backend.applyPartialRoPE(
      tensor: kNormed,
      positions: positions,
      rotaryDim: rotaryDim,
      ropeTheta: ropeTheta,
      output: kRotated
    )

    let qFinal = try backend.downloadFloat32(qRotated)
    let kStep = try backend.downloadFloat32(kRotated)
    let vStep = try backend.downloadFloat32(vRawView)

    // 5. KV キャッシュ更新
    let allKeys: [Float]
    let allValues: [Float]
    let totalKVLen: Int
    if cache != nil {
      try cache!.append(keys: kStep, values: vStep, tokenCount: seqLen)
      allKeys = cache!.keys
      allValues = cache!.values
      totalKVLen = cache!.seqLen
    } else {
      allKeys = kStep
      allValues = vStep
      totalKVLen = seqLen
    }

    // 6. 因果 GQA Scaled Dot-Product Attention
    let scale: Float = 1.0 / sqrtf(Float(headDim))
    let gqaGroup = numHeads / numKVHeads
    var attnOut = [Float](repeating: 0, count: seqLen * numHeads * headDim)

    for qIdx in 0..<seqLen {
      let maxKeyPos = pastLen + qIdx
      let validKeyCount = min(maxKeyPos + 1, totalKVLen)
      var scores = [Float](repeating: 0, count: validKeyCount)

      for h in 0..<numHeads {
        let kvHead = h / gqaGroup
        let qBase = (qIdx * numHeads + h) * headDim
        var maxScore = -Float.infinity

        for kIdx in 0..<validKeyCount {
          let kBase = (kIdx * numKVHeads + kvHead) * headDim
          var dot: Float = 0
          for d in 0..<headDim {
            dot += qFinal[qBase + d] * allKeys[kBase + d]
          }
          let scaled = dot * scale
          scores[kIdx] = scaled
          if scaled > maxScore {
            maxScore = scaled
          }
        }

        var sumExp: Float = 0
        for kIdx in 0..<validKeyCount {
          let e = expf(scores[kIdx] - maxScore)
          scores[kIdx] = e
          sumExp += e
        }
        let invSum = 1.0 / sumExp

        let outBase = (qIdx * numHeads + h) * headDim
        for kIdx in 0..<validKeyCount {
          let weight = scores[kIdx] * invSum
          let vBase = (kIdx * numKVHeads + kvHead) * headDim
          for d in 0..<headDim {
            attnOut[outBase + d] += weight * allValues[vBase + d]
          }
        }
      }
    }

    // 7. Sigmoid 出力ゲート乗算 -> o_proj
    let flatShape = try TensorShape([seqLen, numHeads * headDim])
    let attnView = try backend.uploadFloat32(attnOut, shape: flatShape)
    defer { backend.release(attnView.buffer) }

    let gateRawView = try backend.uploadFloat32(gateValues, shape: flatShape)
    defer { backend.release(gateRawView.buffer) }

    let gateSigView = try backend.allocateTensor(shape: flatShape)
    defer { backend.release(gateSigView.buffer) }
    try backend.sigmoid(input: gateRawView, output: gateSigView)

    let gatedView = try backend.allocateTensor(shape: flatShape)
    defer { backend.release(gatedView.buffer) }
    try backend.elementwiseMul(lhs: attnView, rhs: gateSigView, output: gatedView)

    let outputView = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
    try backend.linear(input: gatedView, weight: oProj, output: outputView)
    return outputView
  }
}
