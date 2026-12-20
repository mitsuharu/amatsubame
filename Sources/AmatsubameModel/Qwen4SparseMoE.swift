import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

public struct ExpertSelection: Sendable, Equatable {
  public let expertIndex: Int
  public let weight: Float

  public init(expertIndex: Int, weight: Float) {
    self.expertIndex = expertIndex
    self.weight = weight
  }
}

public enum MoERouter {
  // Softmax 済み確率ベクトルから Top-K エキスパートを選び、必要に応じて重みを正規化する。
  public static func selectTopK(
    probabilities: [Float],
    topK: Int,
    normalizeWeights: Bool = true
  ) -> [ExpertSelection] {
    let k = min(topK, probabilities.count)
    guard k > 0 else { return [] }

    let ranked = probabilities.indices.sorted { lhs, rhs in
      if probabilities[lhs] != probabilities[rhs] {
        return probabilities[lhs] > probabilities[rhs]
      }
      return lhs < rhs
    }

    var selected = ranked.prefix(k).map { index in
      ExpertSelection(expertIndex: index, weight: probabilities[index])
    }

    if normalizeWeights {
      let sum = selected.reduce(Float(0)) { $0 + $1.weight }
      if sum > 0 {
        let invSum = 1.0 / sum
        selected = selected.map {
          ExpertSelection(expertIndex: $0.expertIndex, weight: $0.weight * invSum)
        }
      }
    }
    return selected
  }
}

// Qwen4 の Sparse MoE ブロック（256 Routed Experts Top-8 + Sigmoid ゲート付き Shared Expert）。
public struct Qwen4SparseMoE: Sendable {
  public let hiddenSize: Int
  public let numExperts: Int
  public let numExpertsPerTok: Int
  public let moeIntermediateSize: Int
  public let sharedIntermediateSize: Int
  public let normTopKProb: Bool

  public let routerGate: MatrixWeightView
  // 3D スタック格納された全エキスパート重みへのエキスパート単位ビュー（将来の VRAM スラブ化に対応）
  public let expertGateUpViews: [MatrixWeightView]
  public let expertDownViews: [MatrixWeightView]

  public let sharedGateProj: MatrixWeightView
  public let sharedUpProj: MatrixWeightView
  public let sharedDownProj: MatrixWeightView
  public let sharedExpertGate: MatrixWeightView

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    normTopKProb: Bool = true
  ) throws {
    self.hiddenSize = config.hiddenSize
    self.numExperts = config.numExperts
    self.numExpertsPerTok = config.numExpertsPerTok
    self.moeIntermediateSize = config.moeIntermediateSize
    self.sharedIntermediateSize = config.sharedExpertIntermediateSize
    self.normTopKProb = normTopKProb

    let prefix = "model.language_model.layers.\(layerIndex).mlp"
    self.routerGate = try WeightLoader.loadMatrix(
      named: "\(prefix).gate.weight",
      outFeatures: numExperts,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )

    // 3D テンソル experts.gate_up_proj [E, 2*I, H] を単一バッファに載せ、エキスパート単位にスライスする
    let gateUpKey = "\(prefix).experts.gate_up_proj"
    guard let gateUpMeta = store.metadata(for: gateUpKey) else {
      throw ModelError.missingTensor(gateUpKey)
    }
    let expectedGateUp = [numExperts, 2 * moeIntermediateSize, hiddenSize]
    guard gateUpMeta.shape.dimensions == expectedGateUp else {
      throw ModelError.unexpectedTensorShape(
        tensor: gateUpKey,
        expected: expectedGateUp,
        actual: gateUpMeta.shape.dimensions
      )
    }
    let gateUpBuf = try backend.allocate(bytes: gateUpMeta.byteLength, usage: .weights)
    try store.withTensorBytes(for: gateUpKey) { raw in
      try backend.upload(raw, to: gateUpBuf, offset: 0)
    }
    let gateUpSliceBytes = gateUpMeta.byteLength / numExperts
    var gateUpViews: [MatrixWeightView] = []
    gateUpViews.reserveCapacity(numExperts)
    for e in 0..<numExperts {
      gateUpViews.append(
        try MatrixWeightView(
          buffer: gateUpBuf,
          outFeatures: 2 * moeIntermediateSize,
          inFeatures: hiddenSize,
          quantFormat: gateUpMeta.quantFormat,
          byteOffset: e * gateUpSliceBytes
        )
      )
    }
    self.expertGateUpViews = gateUpViews

    // 3D テンソル experts.down_proj [E, H, I] も同様にエキスパート単位にスライスする
    let downKey = "\(prefix).experts.down_proj"
    guard let downMeta = store.metadata(for: downKey) else {
      throw ModelError.missingTensor(downKey)
    }
    let expectedDown = [numExperts, hiddenSize, moeIntermediateSize]
    guard downMeta.shape.dimensions == expectedDown else {
      throw ModelError.unexpectedTensorShape(
        tensor: downKey,
        expected: expectedDown,
        actual: downMeta.shape.dimensions
      )
    }
    let downBuf = try backend.allocate(bytes: downMeta.byteLength, usage: .weights)
    try store.withTensorBytes(for: downKey) { raw in
      try backend.upload(raw, to: downBuf, offset: 0)
    }
    let downSliceBytes = downMeta.byteLength / numExperts
    var downViews: [MatrixWeightView] = []
    downViews.reserveCapacity(numExperts)
    for e in 0..<numExperts {
      downViews.append(
        try MatrixWeightView(
          buffer: downBuf,
          outFeatures: hiddenSize,
          inFeatures: moeIntermediateSize,
          quantFormat: downMeta.quantFormat,
          byteOffset: e * downSliceBytes
        )
      )
    }
    self.expertDownViews = downViews

    self.sharedGateProj = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert.gate_proj.weight",
      outFeatures: sharedIntermediateSize,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.sharedUpProj = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert.up_proj.weight",
      outFeatures: sharedIntermediateSize,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.sharedDownProj = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert.down_proj.weight",
      outFeatures: hiddenSize,
      inFeatures: sharedIntermediateSize,
      from: store,
      onto: backend
    )
    self.sharedExpertGate = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert_gate.weight",
      outFeatures: 1,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
  }

  public func forward(
    hiddenStates: TensorView,
    backend: any ComputeBackend
  ) throws -> TensorView {
    guard hiddenStates.shape.rank == 2, hiddenStates.shape.dimensions[1] == hiddenSize else {
      throw ModelError.invalidInputShape(
        component: "Qwen4SparseMoE.forward",
        expected: "[seqLen, \(hiddenSize)]",
        actual: "\(hiddenStates.shape)"
      )
    }
    let seqLen = hiddenStates.shape.dimensions[0]

    // 1. Router: logits -> softmax -> Top-K 選択
    let routerShape = try TensorShape([seqLen, numExperts])
    let routerLogits = try backend.allocateTensor(shape: routerShape)
    defer { backend.release(routerLogits.buffer) }
    try backend.linear(input: hiddenStates, weight: routerGate, output: routerLogits)

    let routerProbsView = try backend.allocateTensor(shape: routerShape)
    defer { backend.release(routerProbsView.buffer) }
    try backend.softmax(input: routerLogits, output: routerProbsView)
    let routerProbs = try backend.downloadFloat32(routerProbsView)

    // 2. Routed Experts（各トークンごとに選ばれた Top-K のみ実行）
    let inputValues = try backend.downloadFloat32(hiddenStates)
    var routedOutput = [Float](repeating: 0, count: seqLen * hiddenSize)

    let singleInShape = try TensorShape([1, hiddenSize])
    let gateUpShape = try TensorShape([1, 2 * moeIntermediateSize])
    let interShape = try TensorShape([1, moeIntermediateSize])

    let tokenInView = try backend.allocateTensor(shape: singleInShape)
    defer { backend.release(tokenInView.buffer) }
    let gateUpOut = try backend.allocateTensor(shape: gateUpShape)
    defer { backend.release(gateUpOut.buffer) }
    let gateHalfView = try backend.allocateTensor(shape: interShape)
    defer { backend.release(gateHalfView.buffer) }
    let upHalfView = try backend.allocateTensor(shape: interShape)
    defer { backend.release(upHalfView.buffer) }
    let actView = try backend.allocateTensor(shape: interShape)
    defer { backend.release(actView.buffer) }
    let expertOutView = try backend.allocateTensor(shape: singleInShape)
    defer { backend.release(expertOutView.buffer) }

    for t in 0..<seqLen {
      let probStart = t * numExperts
      let tokenProbs = Array(routerProbs[probStart..<(probStart + numExperts)])
      let selections = MoERouter.selectTopK(
        probabilities: tokenProbs,
        topK: numExpertsPerTok,
        normalizeWeights: normTopKProb
      )

      let inStart = t * hiddenSize
      let tokenRow = Array(inputValues[inStart..<(inStart + hiddenSize)])
      try tokenRow.withUnsafeBytes { raw in
        try backend.upload(raw, to: tokenInView.buffer, offset: 0)
      }

      for selection in selections {
        let e = selection.expertIndex
        try backend.linear(input: tokenInView, weight: expertGateUpViews[e], output: gateUpOut)
        let gu = try backend.downloadFloat32(gateUpOut)
        let gateSlice = Array(gu[0..<moeIntermediateSize])
        let upSlice = Array(gu[moeIntermediateSize..<(2 * moeIntermediateSize)])

        try gateSlice.withUnsafeBytes { try backend.upload($0, to: gateHalfView.buffer, offset: 0) }
        try upSlice.withUnsafeBytes { try backend.upload($0, to: upHalfView.buffer, offset: 0) }
        try backend.siluMul(gate: gateHalfView, up: upHalfView, output: actView)
        try backend.linear(input: actView, weight: expertDownViews[e], output: expertOutView)

        let expertValues = try backend.downloadFloat32(expertOutView)
        let weight = selection.weight
        for d in 0..<hiddenSize {
          routedOutput[inStart + d] += expertValues[d] * weight
        }
      }
    }

    // 3. Shared Expert + Sigmoid Gate
    let sharedInterShape = try TensorShape([seqLen, sharedIntermediateSize])
    let sGate = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sGate.buffer) }
    let sUp = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sUp.buffer) }
    let sAct = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sAct.buffer) }
    let sOut = try backend.allocateTensor(shape: hiddenStates.shape)
    defer { backend.release(sOut.buffer) }

    try backend.linear(input: hiddenStates, weight: sharedGateProj, output: sGate)
    try backend.linear(input: hiddenStates, weight: sharedUpProj, output: sUp)
    try backend.siluMul(gate: sGate, up: sUp, output: sAct)
    try backend.linear(input: sAct, weight: sharedDownProj, output: sOut)

    let sGateScalarShape = try TensorShape([seqLen, 1])
    let sGateRaw = try backend.allocateTensor(shape: sGateScalarShape)
    defer { backend.release(sGateRaw.buffer) }
    let sGateSig = try backend.allocateTensor(shape: sGateScalarShape)
    defer { backend.release(sGateSig.buffer) }
    try backend.linear(input: hiddenStates, weight: sharedExpertGate, output: sGateRaw)
    try backend.sigmoid(input: sGateRaw, output: sGateSig)

    let sharedValues = try backend.downloadFloat32(sOut)
    let sharedGateValues = try backend.downloadFloat32(sGateSig)

    // 4. Routed + Sigmoid-gated Shared 合算
    for t in 0..<seqLen {
      let gateScale = sharedGateValues[t]
      let base = t * hiddenSize
      for d in 0..<hiddenSize {
        routedOutput[base + d] += sharedValues[base + d] * gateScale
      }
    }

    return try backend.uploadFloat32(routedOutput, shape: hiddenStates.shape)
  }
}
