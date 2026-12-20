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

// Qwen4 の linear_attention 層（公式 modeling_qwen4_moe.py の Qwen4MoeTextGatedDeltaNet）。
public struct Qwen4GatedDeltaNet: Sendable {
  public let hiddenSize: Int
  public let numKHeads: Int
  public let numVHeads: Int
  public let headKDim: Int
  public let headVDim: Int
  public let keyDim: Int
  public let valueDim: Int
  public let convDim: Int
  public let convKernelDim: Int
  public let rmsNormEps: Float
  public let outputGateType: String
  public let usesTiledKeyHeads: Bool

  public let inProjQKV: MatrixWeightView
  public let inProjZ: MatrixWeightView
  public let inProjA: MatrixWeightView
  public let inProjB: MatrixWeightView
  public let conv1dWeight: [Float]
  public let dtBias: [Float]
  public let aLog: [Float]
  public let normWeight: TensorView
  public let outProj: MatrixWeightView

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws {
    self.hiddenSize = config.hiddenSize
    self.numKHeads = config.linearNumKeyHeads
    self.numVHeads = config.linearNumValueHeads
    self.headKDim = config.linearKeyHeadDim
    self.headVDim = config.linearValueHeadDim
    self.keyDim = config.linearKeyDim
    self.valueDim = config.linearValueDim
    self.convDim = config.linearQKVDim
    self.convKernelDim = config.linearConvKernelDim
    self.rmsNormEps = Float(config.rmsNormEps)
    self.outputGateType = config.outputGateType
    self.usesTiledKeyHeads = store.usesGGUFFoldedWeights

    let prefix = "model.language_model.layers.\(layerIndex).linear_attn"
    self.inProjQKV = try WeightLoader.loadMatrix(
      named: "\(prefix).in_proj_qkv.weight",
      outFeatures: convDim,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.inProjZ = try WeightLoader.loadMatrix(
      named: "\(prefix).in_proj_z.weight",
      outFeatures: valueDim,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.inProjA = try WeightLoader.loadMatrix(
      named: "\(prefix).in_proj_a.weight",
      outFeatures: numVHeads,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.inProjB = try WeightLoader.loadMatrix(
      named: "\(prefix).in_proj_b.weight",
      outFeatures: numVHeads,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )

    let convKey = "\(prefix).conv1d.weight"
    guard let convMeta = store.metadata(for: convKey) else {
      throw ModelError.missingTensor(convKey)
    }
    guard convMeta.shape.dimensions == [convDim, 1, convKernelDim] else {
      throw ModelError.unexpectedTensorShape(
        tensor: convKey,
        expected: [convDim, 1, convKernelDim],
        actual: convMeta.shape.dimensions
      )
    }
    self.conv1dWeight = try store.loadFloat32(for: convKey)

    let dtKey = "\(prefix).dt_bias"
    let aLogKey = "\(prefix).A_log"
    self.dtBias = try store.loadFloat32(for: dtKey)
    let rawA = try store.loadFloat32(for: aLogKey)
    if store.usesGGUFFoldedWeights {
      // GGUF の ssm_a は変換時に -exp(A_log) が畳み込み済みのため、対数へ復元して統一数式で処理する。
      self.aLog = rawA.map { val in
        val < 0 ? logf(max(-val, 1e-30)) : val
      }
    } else {
      self.aLog = rawA
    }
    guard dtBias.count == numVHeads else {
      throw ModelError.unexpectedTensorShape(
        tensor: dtKey,
        expected: [numVHeads],
        actual: [dtBias.count]
      )
    }
    guard aLog.count == numVHeads else {
      throw ModelError.unexpectedTensorShape(
        tensor: aLogKey,
        expected: [numVHeads],
        actual: [aLog.count]
      )
    }

    self.normWeight = try WeightLoader.loadTensor(
      named: "\(prefix).norm.weight",
      expectedShape: [headVDim],
      from: store,
      onto: backend
    )
    self.outProj = try WeightLoader.loadMatrix(
      named: "\(prefix).out_proj.weight",
      outFeatures: hiddenSize,
      inFeatures: valueDim,
      from: store,
      onto: backend
    )
  }

  public func makeInitialState() -> GatedDeltaNetState {
    GatedDeltaNetState(
      convDim: convDim,
      convKernelDim: convKernelDim,
      numVHeads: numVHeads,
      headKDim: headKDim,
      headVDim: headVDim
    )
  }

  public func forward(
    hiddenStates: TensorView,
    state: inout GatedDeltaNetState?,
    backend: any ComputeBackend
  ) throws -> TensorView {
    var unusedCheckpoints: [GatedDeltaNetState]? = nil
    return try forward(
      hiddenStates: hiddenStates,
      state: &state,
      stepCheckpoints: &unusedCheckpoints,
      backend: backend
    )
  }

  public func forward(
    hiddenStates: TensorView,
    state: inout GatedDeltaNetState?,
    stepCheckpoints: inout [GatedDeltaNetState]?,
    backend: any ComputeBackend
  ) throws -> TensorView {
    guard hiddenStates.shape.rank == 2, hiddenStates.shape.dimensions[1] == hiddenSize else {
      throw ModelError.invalidInputShape(
        component: "Qwen4GatedDeltaNet.forward",
        expected: "[seqLen, \(hiddenSize)]",
        actual: "\(hiddenStates.shape)"
      )
    }
    let seqLen = hiddenStates.shape.dimensions[0]

    // 1. 入力線形射影（QKV, Z, a, b）
    let qkvView = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
    defer { backend.release(qkvView.buffer) }
    try backend.linear(input: hiddenStates, weight: inProjQKV, output: qkvView)

    let zView = try backend.allocateTensor(shape: try TensorShape([seqLen, valueDim]))
    defer { backend.release(zView.buffer) }
    try backend.linear(input: hiddenStates, weight: inProjZ, output: zView)

    let aView = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
    defer { backend.release(aView.buffer) }
    try backend.linear(input: hiddenStates, weight: inProjA, output: aView)

    let bView = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
    defer { backend.release(bView.buffer) }
    try backend.linear(input: hiddenStates, weight: inProjB, output: bView)

    let rawQKV = try backend.downloadFloat32(qkvView)

    var localState = state ?? makeInitialState()
    let initialConvHistory = localState.convHistory

    // 2. Depthwise Causal Conv1D + SiLU（履歴状態を更新）
    let histLen = localState.convHistoryLength
    var convOut = [Float](repeating: 0, count: seqLen * convDim)

    for c in 0..<convDim {
      let wBase = c * convKernelDim
      let hBase = c * histLen
      for t in 0..<seqLen {
        var acc: Float = 0
        for k in 0..<convKernelDim {
          let srcT = t - (convKernelDim - 1 - k)
          let val: Float
          if srcT >= 0 {
            val = rawQKV[srcT * convDim + c]
          } else {
            let histIdx = histLen + srcT
            val = histIdx >= 0 ? initialConvHistory[hBase + histIdx] : 0
          }
          acc += val * conv1dWeight[wBase + k]
        }
        convOut[t * convDim + c] = acc / (1.0 + expf(-acc))
      }
    }
    localState.convHistory = Self.computeUpdatedConvHistory(
      initial: initialConvHistory,
      rawQKV: rawQKV,
      convDim: convDim,
      histLen: histLen,
      tokenCount: seqLen
    )

    // 3. FP32 Recurrent Gated Delta Rule（Vulkan では専用 SPIR-V カーネルでヘッド・列並列実行）
    let aLogView = try backend.uploadFloat32(aLog, shape: try TensorShape([numVHeads]))
    defer { backend.release(aLogView.buffer) }
    let dtBiasView = try backend.uploadFloat32(dtBias, shape: try TensorShape([numVHeads]))
    defer { backend.release(dtBiasView.buffer) }
    let stateView = try backend.uploadFloat32(
      localState.recurrentState,
      shape: try TensorShape([numVHeads, headKDim, headVDim])
    )
    defer { backend.release(stateView.buffer) }

    let normShape = try TensorShape([seqLen * numVHeads, headVDim])
    let coreView: TensorView
    if stepCheckpoints != nil {
      // 投機的検証バッチ時: 重い線形射影はすべてバッチ実行したうえで、
      // 軽量な再帰更新のみトークン単位でスナップショットを採取し、任意位置への正確な巻き戻しを保証する。
      let rawAValues = try backend.downloadFloat32(aView)
      let rawBValues = try backend.downloadFloat32(bView)
      var combinedCore = [Float](repeating: 0, count: seqLen * numVHeads * headVDim)
      var checkpoints: [GatedDeltaNetState] = []
      checkpoints.reserveCapacity(seqLen)

      let singleConvShape = try TensorShape([1, convDim])
      let singleHeadShape = try TensorShape([1, numVHeads])
      let singleCoreShape = try TensorShape([numVHeads, headVDim])

      for t in 0..<seqLen {
        let convSlice = Array(convOut[(t * convDim)..<((t + 1) * convDim)])
        let aSlice = Array(rawAValues[(t * numVHeads)..<((t + 1) * numVHeads)])
        let bSlice = Array(rawBValues[(t * numVHeads)..<((t + 1) * numVHeads)])

        let stepConvView = try backend.uploadFloat32(convSlice, shape: singleConvShape)
        defer { backend.release(stepConvView.buffer) }
        let stepAView = try backend.uploadFloat32(aSlice, shape: singleHeadShape)
        defer { backend.release(stepAView.buffer) }
        let stepBView = try backend.uploadFloat32(bSlice, shape: singleHeadShape)
        defer { backend.release(stepBView.buffer) }
        let stepCoreView = try backend.allocateTensor(shape: singleCoreShape)
        defer { backend.release(stepCoreView.buffer) }

        try backend.gatedDeltaNetRecurrence(
          convOut: stepConvView,
          rawA: stepAView,
          rawB: stepBView,
          aLog: aLogView,
          dtBias: dtBiasView,
          numKHeads: numKHeads,
          numVHeads: numVHeads,
          headKDim: headKDim,
          headVDim: headVDim,
          tiledKeyHeads: usesTiledKeyHeads,
          state: stateView,
          output: stepCoreView
        )

        let stepCore = try backend.downloadFloat32(stepCoreView)
        let dstBase = t * numVHeads * headVDim
        for i in 0..<stepCore.count {
          combinedCore[dstBase + i] = stepCore[i]
        }

        var snap = localState
        snap.convHistory = Self.computeUpdatedConvHistory(
          initial: initialConvHistory,
          rawQKV: rawQKV,
          convDim: convDim,
          histLen: histLen,
          tokenCount: t + 1
        )
        snap.recurrentState = try backend.downloadFloat32(stateView)
        checkpoints.append(snap)
      }

      stepCheckpoints = checkpoints
      coreView = try backend.uploadFloat32(combinedCore, shape: normShape)
    } else {
      let convOutView = try backend.uploadFloat32(
        convOut,
        shape: try TensorShape([seqLen, convDim])
      )
      defer { backend.release(convOutView.buffer) }
      let allocatedCore = try backend.allocateTensor(shape: normShape)
      try backend.gatedDeltaNetRecurrence(
        convOut: convOutView,
        rawA: aView,
        rawB: bView,
        aLog: aLogView,
        dtBias: dtBiasView,
        numKHeads: numKHeads,
        numVHeads: numVHeads,
        headKDim: headKDim,
        headVDim: headVDim,
        tiledKeyHeads: usesTiledKeyHeads,
        state: stateView,
        output: allocatedCore
      )
      coreView = allocatedCore
    }
    defer { backend.release(coreView.buffer) }

    if state != nil {
      localState.recurrentState = try backend.downloadFloat32(stateView)
      state = localState
    }

    // 4. Qwen4RMSNormGated（weightOffset = 0.0）* gate_act(z) -> out_proj
    let normedView = try backend.allocateTensor(shape: normShape)
    defer { backend.release(normedView.buffer) }
    try backend.rmsNorm(
      input: coreView,
      weight: normWeight,
      eps: rmsNormEps,
      weightOffset: 0.0,
      groupSize: nil,
      output: normedView
    )

    let zReshaped = try TensorView(buffer: zView.buffer, shape: normShape, dtype: .float32)
    let zActView = try backend.allocateTensor(shape: normShape)
    defer { backend.release(zActView.buffer) }
    if outputGateType == "sigmoid" {
      try backend.sigmoid(input: zReshaped, output: zActView)
    } else {
      try backend.silu(input: zReshaped, output: zActView)
    }

    let gatedView = try backend.allocateTensor(shape: normShape)
    defer { backend.release(gatedView.buffer) }
    try backend.elementwiseMul(lhs: normedView, rhs: zActView, output: gatedView)

    let flatGated = try TensorView(
      buffer: gatedView.buffer,
      shape: try TensorShape([seqLen, valueDim]),
      dtype: .float32
    )
    let outputView = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
    try backend.linear(input: flatGated, weight: outProj, output: outputView)
    return outputView
  }

  private static func computeUpdatedConvHistory(
    initial: [Float],
    rawQKV: [Float],
    convDim: Int,
    histLen: Int,
    tokenCount: Int
  ) -> [Float] {
    guard histLen > 0 else { return initial }
    var updated = initial
    for c in 0..<convDim {
      let hBase = c * histLen
      if tokenCount >= histLen {
        for i in 0..<histLen {
          updated[hBase + i] = rawQKV[(tokenCount - histLen + i) * convDim + c]
        }
      } else {
        let shift = tokenCount
        for i in 0..<(histLen - shift) {
          updated[hBase + i] = initial[hBase + i + shift]
        }
        for i in 0..<shift {
          updated[hBase + (histLen - shift) + i] = rawQKV[i * convDim + c]
        }
      }
    }
    return updated
  }
}
