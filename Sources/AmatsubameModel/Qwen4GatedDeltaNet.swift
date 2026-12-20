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
    self.aLog = try store.loadFloat32(for: aLogKey)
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
    let rawA = try backend.downloadFloat32(aView)
    let rawB = try backend.downloadFloat32(bView)

    var localState = state ?? makeInitialState()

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
            val = histIdx >= 0 ? localState.convHistory[hBase + histIdx] : 0
          }
          acc += val * conv1dWeight[wBase + k]
        }
        convOut[t * convDim + c] = acc / (1.0 + expf(-acc))
      }

      if histLen > 0 {
        if seqLen >= histLen {
          for i in 0..<histLen {
            localState.convHistory[hBase + i] = rawQKV[(seqLen - histLen + i) * convDim + c]
          }
        } else {
          let shift = seqLen
          for i in 0..<(histLen - shift) {
            localState.convHistory[hBase + i] = localState.convHistory[hBase + i + shift]
          }
          for i in 0..<shift {
            localState.convHistory[hBase + (histLen - shift) + i] = rawQKV[i * convDim + c]
          }
        }
      }
    }

    // 3. FP32 Recurrent Gated Delta Rule（GVA: numVHeads / numKHeads ごとに Q/K を共有）
    let gvaRepeat = numVHeads / numKHeads
    let qScale: Float = 1.0 / sqrtf(Float(headKDim))
    var coreOut = [Float](repeating: 0, count: seqLen * valueDim)
    var qVec = [Float](repeating: 0, count: headKDim)
    var kVec = [Float](repeating: 0, count: headKDim)
    var kvMem = [Float](repeating: 0, count: headVDim)

    for t in 0..<seqLen {
      let convBase = t * convDim
      let abBase = t * numVHeads
      let outTimeBase = t * valueDim

      for hv in 0..<numVHeads {
        let hk = hv / gvaRepeat
        let qStart = convBase + hk * headKDim
        let kStart = convBase + keyDim + hk * headKDim
        let vStart = convBase + keyDim * 2 + hv * headVDim

        // L2 正規化（FLA 準拠: inv = rsqrt(sum(x^2) + 1e-6)）+ Q スケーリング
        var qNormSq: Float = 0
        var kNormSq: Float = 0
        for d in 0..<headKDim {
          let qv = convOut[qStart + d]
          let kv = convOut[kStart + d]
          qNormSq += qv * qv
          kNormSq += kv * kv
        }
        let qInv = (1.0 / sqrtf(qNormSq + 1e-6)) * qScale
        let kInv = 1.0 / sqrtf(kNormSq + 1e-6)
        for d in 0..<headKDim {
          qVec[d] = convOut[qStart + d] * qInv
          kVec[d] = convOut[kStart + d] * kInv
        }

        // 減衰率 decay = exp(-exp(A_log) * softplus(a + dt_bias)) と学習率 beta = sigmoid(b)
        let aPlusBias = rawA[abBase + hv] + dtBias[hv]
        let softplus = aPlusBias > 20.0 ? aPlusBias : log1pf(expf(aPlusBias))
        let g = -expf(aLog[hv]) * softplus
        let decay = expf(g)
        let beta = 1.0 / (1.0 + expf(-rawB[abBase + hv]))

        let stateBase = hv * headKDim * headVDim

        // 減衰 + メモリ読み出し kv_mem = S^T k
        for dv in 0..<headVDim {
          kvMem[dv] = 0
        }
        for dk in 0..<headKDim {
          let rowBase = stateBase + dk * headVDim
          let kt = kVec[dk]
          for dv in 0..<headVDim {
            let decayed = localState.recurrentState[rowBase + dv] * decay
            localState.recurrentState[rowBase + dv] = decayed
            kvMem[dv] += decayed * kt
          }
        }

        // Delta 更新 S += k * (beta * (v - kv_mem))^T と出力読み出し o = S^T q
        let outHeadBase = outTimeBase + hv * headVDim
        for dk in 0..<headKDim {
          let rowBase = stateBase + dk * headVDim
          let kt = kVec[dk]
          let qt = qVec[dk]
          for dv in 0..<headVDim {
            let delta = (convOut[vStart + dv] - kvMem[dv]) * beta
            let updated = localState.recurrentState[rowBase + dv] + kt * delta
            localState.recurrentState[rowBase + dv] = updated
            coreOut[outHeadBase + dv] += updated * qt
          }
        }
      }
    }

    if state != nil {
      state = localState
    }

    // 4. Qwen4RMSNormGated（weightOffset = 0.0）* gate_act(z) -> out_proj
    let normShape = try TensorShape([seqLen * numVHeads, headVDim])
    let coreView = try backend.uploadFloat32(coreOut, shape: normShape)
    defer { backend.release(coreView.buffer) }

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
}
