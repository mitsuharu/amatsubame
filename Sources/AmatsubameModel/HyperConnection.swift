import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

public struct HyperConnectionMixResult: Sendable {
  public let mixedInput: TensorView
  public let injectionWeights: TensorView?

  public init(mixedInput: TensorView, injectionWeights: TensorView?) {
    self.mixedInput = mixedInput
    self.injectionWeights = injectionWeights
  }
}

// Qwen4 の 4 ストリーム残差接続（公式 modeling_qwen4_moe.py の Qwen4MoeTextGatedResidual）。
// useCombine = true は各層の attn / mlp 前後、useCombine = false は最終集約 mixer に対応する。
public struct HyperConnection: Sendable {
  public let hcCount: Int
  public let hiddenSize: Int
  public let hcLowrank: Int
  public let rmsNormEps: Float

  public let hcNorm: TensorView
  public let inputMixWeightDown: MatrixWeightView
  public let inputMixWeightUp: MatrixWeightView
  public let blockInjectWeight: MatrixWeightView?

  public var hcWidth: Int {
    hcCount * hiddenSize
  }

  public init(
    config: Qwen4Config,
    prefix: String,
    useCombine: Bool,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws {
    self.hcCount = config.hcCount
    self.hiddenSize = config.hiddenSize
    self.hcLowrank = config.hcLowrank
    self.rmsNormEps = Float(config.rmsNormEps)

    let width = config.hyperConnectionWidth
    self.hcNorm = try WeightLoader.loadTensor(
      named: "\(prefix).hc_norm.weight",
      expectedShape: [width],
      from: store,
      onto: backend
    )
    self.inputMixWeightDown = try WeightLoader.loadMatrix(
      named: "\(prefix).input_mix_weight_down.weight",
      outFeatures: config.hcLowrank,
      inFeatures: width,
      from: store,
      onto: backend
    )
    self.inputMixWeightUp = try WeightLoader.loadMatrix(
      named: "\(prefix).input_mix_weight_up.weight",
      outFeatures: width,
      inFeatures: config.hcLowrank,
      from: store,
      onto: backend
    )
    if useCombine {
      self.blockInjectWeight = try WeightLoader.loadMatrix(
        named: "\(prefix).block_inject_weight.weight",
        outFeatures: config.hcCount,
        inFeatures: width,
        from: store,
        onto: backend
      )
    } else {
      self.blockInjectWeight = nil
    }
  }

  // 埋め込みベクトル [seqLen, hiddenSize] を hcCount 回繰り返して [seqLen, hcCount * hiddenSize] へ展開する。
  public static func expandStreams(
    embeddings: TensorView,
    hcCount: Int,
    backend: any ComputeBackend
  ) throws -> TensorView {
    guard embeddings.shape.rank == 2 else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.expandStreams",
        expected: "[seqLen, hiddenSize]",
        actual: "\(embeddings.shape)"
      )
    }
    let seqLen = embeddings.shape.dimensions[0]
    let hiddenSize = embeddings.shape.dimensions[1]
    let src = try backend.downloadFloat32(embeddings)
    var dst = [Float](repeating: 0, count: seqLen * hcCount * hiddenSize)

    for t in 0..<seqLen {
      let srcBase = t * hiddenSize
      for stream in 0..<hcCount {
        let dstBase = (t * hcCount + stream) * hiddenSize
        for d in 0..<hiddenSize {
          dst[dstBase + d] = src[srcBase + d]
        }
      }
    }
    return try backend.uploadFloat32(
      dst,
      shape: try TensorShape([seqLen, hcCount * hiddenSize])
    )
  }

  // hyperInput: [seqLen, hcCount * hiddenSize] -> mixedInput: [seqLen, hiddenSize]
  public func mix(
    hyperInput: TensorView,
    backend: any ComputeBackend
  ) throws -> HyperConnectionMixResult {
    guard hyperInput.shape.rank == 2, hyperInput.shape.dimensions[1] == hcWidth else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.mix",
        expected: "[seqLen, \(hcWidth)]",
        actual: "\(hyperInput.shape)"
      )
    }
    let seqLen = hyperInput.shape.dimensions[0]
    let invHcCount: Float = 1.0 / Float(hcCount)

    // 1. ストリーム独立のグループ RMSNorm（1.0 + weight）
    let normed = try backend.allocateTensor(shape: hyperInput.shape)
    defer { backend.release(normed.buffer) }
    try backend.rmsNorm(
      input: hyperInput,
      weight: hcNorm,
      eps: rmsNormEps,
      weightOffset: 1.0,
      groupSize: hiddenSize,
      output: normed
    )

    // 2. 低ランク混合重み: sigmoid(up(silu(down(normed) / hcCount)))
    let downRaw = try backend.allocateTensor(shape: try TensorShape([seqLen, hcLowrank]))
    defer { backend.release(downRaw.buffer) }
    try backend.linear(input: normed, weight: inputMixWeightDown, output: downRaw)

    let downScaledValues = try backend.downloadFloat32(downRaw).map { $0 * invHcCount }
    let downScaled = try backend.uploadFloat32(downScaledValues, shape: downRaw.shape)
    defer { backend.release(downScaled.buffer) }

    let downAct = try backend.allocateTensor(shape: downRaw.shape)
    defer { backend.release(downAct.buffer) }
    try backend.silu(input: downScaled, output: downAct)

    let upRaw = try backend.allocateTensor(shape: hyperInput.shape)
    defer { backend.release(upRaw.buffer) }
    try backend.linear(input: downAct, weight: inputMixWeightUp, output: upRaw)

    let mixWeights = try backend.allocateTensor(shape: hyperInput.shape)
    defer { backend.release(mixWeights.buffer) }
    try backend.sigmoid(input: upRaw, output: mixWeights)

    let weighted = try backend.allocateTensor(shape: hyperInput.shape)
    defer { backend.release(weighted.buffer) }
    try backend.elementwiseMul(lhs: mixWeights, rhs: normed, output: weighted)

    // 3. hcCount ストリーム方向の平均で [seqLen, hiddenSize] を得る
    let weightedValues = try backend.downloadFloat32(weighted)
    var mixedValues = [Float](repeating: 0, count: seqLen * hiddenSize)
    for t in 0..<seqLen {
      let outBase = t * hiddenSize
      for stream in 0..<hcCount {
        let inBase = (t * hcCount + stream) * hiddenSize
        for d in 0..<hiddenSize {
          mixedValues[outBase + d] += weightedValues[inBase + d]
        }
      }
      for d in 0..<hiddenSize {
        mixedValues[outBase + d] *= invHcCount
      }
    }
    let mixedInput = try backend.uploadFloat32(
      mixedValues,
      shape: try TensorShape([seqLen, hiddenSize])
    )

    // 4. 残差注入重み: 2 * sigmoid(block_inject_weight(normed) / hcCount)
    guard let injectWeight = blockInjectWeight else {
      return HyperConnectionMixResult(mixedInput: mixedInput, injectionWeights: nil)
    }

    let injectRaw = try backend.allocateTensor(shape: try TensorShape([seqLen, hcCount]))
    defer { backend.release(injectRaw.buffer) }
    try backend.linear(input: normed, weight: injectWeight, output: injectRaw)

    let injectScaledValues = try backend.downloadFloat32(injectRaw).map { $0 * invHcCount }
    let injectScaled = try backend.uploadFloat32(injectScaledValues, shape: injectRaw.shape)
    defer { backend.release(injectScaled.buffer) }

    let injectSig = try backend.allocateTensor(shape: injectRaw.shape)
    defer { backend.release(injectSig.buffer) }
    try backend.sigmoid(input: injectScaled, output: injectSig)

    let doubled = try backend.downloadFloat32(injectSig).map { $0 * 2.0 }
    let injectionWeights = try backend.uploadFloat32(doubled, shape: injectRaw.shape)
    return HyperConnectionMixResult(
      mixedInput: mixedInput,
      injectionWeights: injectionWeights
    )
  }

  // hyperInput + (blockOutput.unsqueeze(-2) * injectionWeights.unsqueeze(-1)).flatten(-2)
  public func combine(
    hyperInput: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    backend: any ComputeBackend
  ) throws -> TensorView {
    guard hyperInput.shape.rank == 2, hyperInput.shape.dimensions[1] == hcWidth else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.combine.hyperInput",
        expected: "[seqLen, \(hcWidth)]",
        actual: "\(hyperInput.shape)"
      )
    }
    let seqLen = hyperInput.shape.dimensions[0]
    guard blockOutput.shape.dimensions == [seqLen, hiddenSize] else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.combine.blockOutput",
        expected: "[\(seqLen), \(hiddenSize)]",
        actual: "\(blockOutput.shape)"
      )
    }
    guard injectionWeights.shape.dimensions == [seqLen, hcCount] else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.combine.injectionWeights",
        expected: "[\(seqLen), \(hcCount)]",
        actual: "\(injectionWeights.shape)"
      )
    }

    let residual = try backend.downloadFloat32(hyperInput)
    let block = try backend.downloadFloat32(blockOutput)
    let weights = try backend.downloadFloat32(injectionWeights)
    var output = residual

    for t in 0..<seqLen {
      let blockBase = t * hiddenSize
      let weightBase = t * hcCount
      for stream in 0..<hcCount {
        let scale = weights[weightBase + stream]
        let outBase = (t * hcCount + stream) * hiddenSize
        for d in 0..<hiddenSize {
          output[outBase + d] += block[blockBase + d] * scale
        }
      }
    }

    return try backend.uploadFloat32(output, shape: hyperInput.shape)
  }
}
