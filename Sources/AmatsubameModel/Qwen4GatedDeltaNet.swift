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
  public let layerIndex: Int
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
  // GGUF / Safetensors 結合重み（qkvz [convDim+valueDim, H], ba [2*VHeads, H]、および両者が同一形式時の
  // 完全結合 qkvzba [convDim+valueDim+2*VHeads, H]）を追加 VRAM ゼロで共有する。
  private let inProjQKVZBAFused: MatrixWeightView?
  private let inProjQKVZFused: MatrixWeightView?
  private let inProjBAFused: MatrixWeightView?
  public let conv1dWeight: [Float]
  public let conv1dWeightView: TensorView
  public let dtBias: [Float]
  public let dtBiasView: TensorView
  public let aLog: [Float]
  public let aLogView: TensorView
  public let normWeight: TensorView
  public let outProj: MatrixWeightView

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws {
    self.layerIndex = layerIndex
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

    let layerBase = "model.language_model.layers.\(layerIndex)"
    let prefix = "\(layerBase).linear_attn"

    let fusedQKVZKey = "\(layerBase).gguf.attn_qkv_gate.weight"
    let fusedBAKey = "\(layerBase).gguf.ssm_beta_alpha.weight"

    if store.metadata(for: fusedQKVZKey) != nil,
      store.metadata(for: fusedBAKey) != nil,
      let allPacked = try WeightLoader.tryLoadConcatenatedMatrices(
        specs: [
          (fusedQKVZKey, convDim + valueDim),
          (fusedBAKey, numVHeads * 2),
        ],
        inFeatures: hiddenSize,
        from: store,
        onto: backend
      )
    {
      let rowBytes = try allPacked.fused.quantFormat.byteCount(forElementCount: hiddenSize)
      self.inProjQKVZBAFused = allPacked.fused
      self.inProjQKVZFused = allPacked.slices[0]
      self.inProjBAFused = allPacked.slices[1]
      self.inProjQKV = try MatrixWeightView(
        buffer: allPacked.fused.buffer,
        outFeatures: convDim,
        inFeatures: hiddenSize,
        quantFormat: allPacked.fused.quantFormat,
        byteOffset: allPacked.slices[0].byteOffset
      )
      self.inProjZ = try MatrixWeightView(
        buffer: allPacked.fused.buffer,
        outFeatures: valueDim,
        inFeatures: hiddenSize,
        quantFormat: allPacked.fused.quantFormat,
        byteOffset: allPacked.slices[0].byteOffset + convDim * rowBytes
      )
      self.inProjB = try MatrixWeightView(
        buffer: allPacked.fused.buffer,
        outFeatures: numVHeads,
        inFeatures: hiddenSize,
        quantFormat: allPacked.fused.quantFormat,
        byteOffset: allPacked.slices[1].byteOffset
      )
      self.inProjA = try MatrixWeightView(
        buffer: allPacked.fused.buffer,
        outFeatures: numVHeads,
        inFeatures: hiddenSize,
        quantFormat: allPacked.fused.quantFormat,
        byteOffset: allPacked.slices[1].byteOffset + numVHeads * rowBytes
      )
    } else if store.metadata(for: fusedQKVZKey) == nil,
      store.metadata(for: fusedBAKey) == nil,
      let allPacked = try WeightLoader.tryLoadConcatenatedMatrices(
        specs: [
          ("\(prefix).in_proj_qkv.weight", convDim),
          ("\(prefix).in_proj_z.weight", valueDim),
          ("\(prefix).in_proj_b.weight", numVHeads),
          ("\(prefix).in_proj_a.weight", numVHeads),
        ],
        inFeatures: hiddenSize,
        from: store,
        onto: backend
      )
    {
      self.inProjQKVZBAFused = allPacked.fused
      self.inProjQKV = allPacked.slices[0]
      self.inProjZ = allPacked.slices[1]
      self.inProjB = allPacked.slices[2]
      self.inProjA = allPacked.slices[3]
      self.inProjQKVZFused = try MatrixWeightView(
        buffer: allPacked.fused.buffer,
        outFeatures: convDim + valueDim,
        inFeatures: hiddenSize,
        quantFormat: allPacked.fused.quantFormat,
        byteOffset: allPacked.slices[0].byteOffset
      )
      self.inProjBAFused = try MatrixWeightView(
        buffer: allPacked.fused.buffer,
        outFeatures: numVHeads * 2,
        inFeatures: hiddenSize,
        quantFormat: allPacked.fused.quantFormat,
        byteOffset: allPacked.slices[2].byteOffset
      )
    } else {
      self.inProjQKVZBAFused = nil
      if store.metadata(for: fusedQKVZKey) != nil {
        let fused = try WeightLoader.loadMatrix(
          named: fusedQKVZKey,
          outFeatures: convDim + valueDim,
          inFeatures: hiddenSize,
          from: store,
          onto: backend
        )
        let rowBytes = try fused.quantFormat.byteCount(forElementCount: hiddenSize)
        self.inProjQKVZFused = fused
        self.inProjQKV = try MatrixWeightView(
          buffer: fused.buffer,
          outFeatures: convDim,
          inFeatures: hiddenSize,
          quantFormat: fused.quantFormat,
          byteOffset: fused.byteOffset
        )
        self.inProjZ = try MatrixWeightView(
          buffer: fused.buffer,
          outFeatures: valueDim,
          inFeatures: hiddenSize,
          quantFormat: fused.quantFormat,
          byteOffset: fused.byteOffset + convDim * rowBytes
        )
      } else if let packed = try WeightLoader.tryLoadConcatenatedMatrices(
        specs: [
          ("\(prefix).in_proj_qkv.weight", convDim),
          ("\(prefix).in_proj_z.weight", valueDim),
        ],
        inFeatures: hiddenSize,
        from: store,
        onto: backend
      ) {
        self.inProjQKVZFused = packed.fused
        self.inProjQKV = packed.slices[0]
        self.inProjZ = packed.slices[1]
      } else {
        self.inProjQKVZFused = nil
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
      }

      if store.metadata(for: fusedBAKey) != nil {
        let fused = try WeightLoader.loadMatrix(
          named: fusedBAKey,
          outFeatures: numVHeads * 2,
          inFeatures: hiddenSize,
          from: store,
          onto: backend
        )
        let rowBytes = try fused.quantFormat.byteCount(forElementCount: hiddenSize)
        self.inProjBAFused = fused
        self.inProjB = try MatrixWeightView(
          buffer: fused.buffer,
          outFeatures: numVHeads,
          inFeatures: hiddenSize,
          quantFormat: fused.quantFormat,
          byteOffset: fused.byteOffset
        )
        self.inProjA = try MatrixWeightView(
          buffer: fused.buffer,
          outFeatures: numVHeads,
          inFeatures: hiddenSize,
          quantFormat: fused.quantFormat,
          byteOffset: fused.byteOffset + numVHeads * rowBytes
        )
      } else if let packedBA = try WeightLoader.tryLoadConcatenatedMatrices(
        specs: [
          ("\(prefix).in_proj_b.weight", numVHeads),
          ("\(prefix).in_proj_a.weight", numVHeads),
        ],
        inFeatures: hiddenSize,
        from: store,
        onto: backend
      ) {
        self.inProjBAFused = packedBA.fused
        self.inProjB = packedBA.slices[0]
        self.inProjA = packedBA.slices[1]
      } else {
        self.inProjBAFused = nil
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
      }
    }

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
    self.conv1dWeightView = try backend.uploadFloat32(
      self.conv1dWeight,
      shape: try TensorShape([convDim, convKernelDim]),
      usage: .weights
    )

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
    self.dtBiasView = try backend.uploadFloat32(
      self.dtBias,
      shape: try TensorShape([numVHeads]),
      usage: .weights
    )
    self.aLogView = try backend.uploadFloat32(
      self.aLog,
      shape: try TensorShape([numVHeads]),
      usage: .weights
    )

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

  /// Decode/MTP 時に `inProjQKVZ` が K-Quant（dp4a 経路）で事前 Q8_1 量子化を受け取れるか。
  public var acceptsPreQuantizedQ81Input: Bool {
    guard let w = inProjQKVZFused ?? inProjQKVZBAFused else { return false }
    switch w.quantFormat {
    case .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ3K, .ggmlQ2K, .ggmlIQ4XS:
      return true
    default:
      return false
    }
  }

  public func forward(
    hiddenStates: TensorView,
    state: inout GatedDeltaNetState?,
    stepCheckpoints: inout [GatedDeltaNetState]?,
    deviceStateBox: DeltaNetDeviceStateBox? = nil,
    preQuantizedQ81: DeviceBuffer? = nil,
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
    //    結合重み（qkvz [12288x2048] / ba [64x2048]）がある場合は融合 linear を使用する。
    //    ただし qkvz の大規模 Prefill（seqLen > 16）は [seqLen, 12288] の splitLastDim コピー（12.58 MiB/層）が
    //    CoopMat 統合利得を上回るため、seqLen <= 16（Decode / MTP 検証）に限定して融合し、
    //    Prefill はゼロコピーの分離 CoopMat（[8192x2048] + [4096x2048]）で直接書き出す。
    let qkvView: TensorView
    let zView: TensorView
    let aView: TensorView
    let bView: TensorView
    let qkvRowStride: Int
    let zRowStride: Int
    let aRowStride: Int
    let bRowStride: Int
    let fusedAllOut: TensorView?
    let fusedQKVZOut: TensorView?
    let fusedBAOut: TensorView?

    // MTP 検証バッチ（seq = 2..4）かつ GPU 融合 Conv+GDN 経路が有効な場合、
    // 結合射影出力（[seq, 12352] または [seq, 12288]+[seq, 64]）を splitLastDim せず
    // ストライド付きゼロコピーで直接消費し、層あたり 1〜2 回の split 発火・フルバリア・4 バッファ確保を撤廃する。
    let canUseStridedFused: Bool =
      (2...4).contains(seqLen)
      && deviceStateBox != nil
      && state != nil
      && convKernelDim == 4
      && headKDim == 128
      && headVDim.isMultiple(of: 32)
      && numVHeads.isMultiple(of: numKHeads)
      && conv1dWeightView.byteOffset == 0
      && aLogView.byteOffset == 0
      && dtBiasView.byteOffset == 0
      && backend.supportsStridedGatedDeltaNetConvStep

    if (1...4).contains(seqLen), let fusedAll = inProjQKVZBAFused {
      // Decode（seqLen == 1）および MTP 検証バッチ（seqLen = 2..4）で全 4 射影が同一量子化形式の場合は
      // 単一 linear [12352x2048] で一括計算し、極小 1-WG [64x2048] カーネル 30 回/step と
      // splitLastDim4（30 発火・30 フルバリア・120 バッファ確保）を完全に排除する。
      let allStride = convDim + valueDim + numVHeads * 2
      let combined = try backend.allocateTensor(shape: try TensorShape([seqLen, allStride]))
      let usedPreQ: Bool
      if let q81 = preQuantizedQ81 {
        usedPreQ = try backend.tryLinearPreQuantized(
          q81Input: q81, rows: seqLen, weight: fusedAll, output: combined)
      } else {
        usedPreQ = false
      }
      if !usedPreQ {
        try backend.linear(input: hiddenStates, weight: fusedAll, output: combined)
      }
      if seqLen == 1 || canUseStridedFused {
        fusedAllOut = combined
        fusedQKVZOut = nil
        fusedBAOut = nil
        qkvRowStride = (seqLen == 1) ? convDim : allStride
        zRowStride = (seqLen == 1) ? valueDim : allStride
        bRowStride = (seqLen == 1) ? numVHeads : allStride
        aRowStride = (seqLen == 1) ? numVHeads : allStride
        qkvView = try TensorView(
          buffer: combined.buffer,
          shape: try TensorShape([seqLen, convDim]),
          dtype: .float32,
          byteOffset: combined.byteOffset
        )
        zView = try TensorView(
          buffer: combined.buffer,
          shape: try TensorShape([seqLen, valueDim]),
          dtype: .float32,
          byteOffset: combined.byteOffset + convDim * 4
        )
        let baOffset = combined.byteOffset + (convDim + valueDim) * 4
        bView = try TensorView(
          buffer: combined.buffer,
          shape: try TensorShape([seqLen, numVHeads]),
          dtype: .float32,
          byteOffset: baOffset
        )
        aView = try TensorView(
          buffer: combined.buffer,
          shape: try TensorShape([seqLen, numVHeads]),
          dtype: .float32,
          byteOffset: baOffset + numVHeads * 4
        )
      } else {
        defer { backend.release(combined.buffer) }
        fusedAllOut = nil
        fusedQKVZOut = nil
        fusedBAOut = nil
        qkvRowStride = convDim
        zRowStride = valueDim
        bRowStride = numVHeads
        aRowStride = numVHeads
        let qv = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
        do {
          let zv = try backend.allocateTensor(shape: try TensorShape([seqLen, valueDim]))
          do {
            let bv = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
            do {
              let av = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
              do {
                try backend.splitLastDim4(
                  input: combined, first: qv, second: zv, third: bv, fourth: av)
                qkvView = qv
                zView = zv
                bView = bv
                aView = av
              } catch {
                backend.release(av.buffer)
                throw error
              }
            } catch {
              backend.release(bv.buffer)
              throw error
            }
          } catch {
            backend.release(zv.buffer)
            throw error
          }
        } catch {
          backend.release(qv.buffer)
          throw error
        }
      }
    } else {
      fusedAllOut = nil
      if let fusedQKVZ = inProjQKVZFused, seqLen <= 16 {
        let qkvzStride = convDim + valueDim
        let combined = try backend.allocateTensor(shape: try TensorShape([seqLen, qkvzStride]))
        let usedPreQ: Bool
        if let q81 = preQuantizedQ81 {
          usedPreQ = try backend.tryLinearPreQuantized(
            q81Input: q81, rows: seqLen, weight: fusedQKVZ, output: combined)
        } else {
          usedPreQ = false
        }
        if !usedPreQ {
          try backend.linear(input: hiddenStates, weight: fusedQKVZ, output: combined)
        }
        if seqLen == 1 || canUseStridedFused {
          fusedQKVZOut = combined
          qkvRowStride = (seqLen == 1) ? convDim : qkvzStride
          zRowStride = (seqLen == 1) ? valueDim : qkvzStride
          qkvView = try TensorView(
            buffer: combined.buffer,
            shape: try TensorShape([seqLen, convDim]),
            dtype: .float32,
            byteOffset: combined.byteOffset
          )
          zView = try TensorView(
            buffer: combined.buffer,
            shape: try TensorShape([seqLen, valueDim]),
            dtype: .float32,
            byteOffset: combined.byteOffset + convDim * 4
          )
        } else {
          defer { backend.release(combined.buffer) }
          fusedQKVZOut = nil
          qkvRowStride = convDim
          zRowStride = valueDim
          let qv = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
          do {
            let zv = try backend.allocateTensor(shape: try TensorShape([seqLen, valueDim]))
            do {
              try backend.splitLastDim(input: combined, firstCols: convDim, first: qv, second: zv)
              qkvView = qv
              zView = zv
            } catch {
              backend.release(zv.buffer)
              throw error
            }
          } catch {
            backend.release(qv.buffer)
            throw error
          }
        }
      } else {
        fusedQKVZOut = nil
        qkvRowStride = convDim
        zRowStride = valueDim
        qkvView = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
        try backend.linear(input: hiddenStates, weight: inProjQKV, output: qkvView)
        zView = try backend.allocateTensor(shape: try TensorShape([seqLen, valueDim]))
        try backend.linear(input: hiddenStates, weight: inProjZ, output: zView)
      }

      if let fusedBA = inProjBAFused {
        let baStride = numVHeads * 2
        if seqLen == 1 || canUseStridedFused {
          let combined = try backend.allocateTensor(shape: try TensorShape([seqLen, baStride]))
          do {
            try backend.linear(input: hiddenStates, weight: fusedBA, output: combined)
          } catch {
            backend.release(combined.buffer)
            throw error
          }
          fusedBAOut = combined
          bRowStride = (seqLen == 1) ? numVHeads : baStride
          aRowStride = (seqLen == 1) ? numVHeads : baStride
          bView = try TensorView(
            buffer: combined.buffer,
            shape: try TensorShape([seqLen, numVHeads]),
            dtype: .float32,
            byteOffset: combined.byteOffset
          )
          aView = try TensorView(
            buffer: combined.buffer,
            shape: try TensorShape([seqLen, numVHeads]),
            dtype: .float32,
            byteOffset: combined.byteOffset + numVHeads * 4
          )
        } else {
          fusedBAOut = nil
          bRowStride = numVHeads
          aRowStride = numVHeads
          let bv = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
          do {
            let av = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
            do {
              // Prefill の BA 結合射影（[64x2048] Split-K）は集約と列分割を 1 カーネルへ融合し、
              // 毎チャンク 30 回の中間バッファ確保・split_columns 発火・フルバリアを撤廃する。
              try backend.linearSplitLastDim(
                input: hiddenStates,
                weight: fusedBA,
                firstCols: numVHeads,
                firstSiluScale: 0.0,
                first: bv,
                second: av
              )
              bView = bv
              aView = av
            } catch {
              backend.release(av.buffer)
              throw error
            }
          } catch {
            backend.release(bv.buffer)
            throw error
          }
        }
      } else {
        fusedBAOut = nil
        bRowStride = numVHeads
        aRowStride = numVHeads
        aView = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
        try backend.linear(input: hiddenStates, weight: inProjA, output: aView)
        bView = try backend.allocateTensor(shape: try TensorShape([seqLen, numVHeads]))
        try backend.linear(input: hiddenStates, weight: inProjB, output: bView)
      }
    }
    defer {
      if let fusedAllOut {
        backend.release(fusedAllOut.buffer)
      } else {
        if let fusedQKVZOut {
          backend.release(fusedQKVZOut.buffer)
        } else {
          backend.release(qkvView.buffer)
          backend.release(zView.buffer)
        }
        if let fusedBAOut {
          backend.release(fusedBAOut.buffer)
        } else {
          backend.release(aView.buffer)
          backend.release(bView.buffer)
        }
      }
    }

    let normShape = try TensorShape([seqLen * numVHeads, headVDim])
    let coreView: TensorView

    if let deviceStateBox, let hostInitial = state {
      let devState = try deviceStateBox.getOrCreate(layerIndex: layerIndex, initial: hostInitial)
      if stepCheckpoints == nil {
        // GPU 常駐高速経路: Decode（seq=1）および少トークン（seq=1..4）ではダブルバッファ convHistoryAlt
        // を用いて Causal Conv1D + SiLU と再帰状態更新を単一ディスパッチへ融合し、30 層分の
        // convOut 確保・VRAM 往復・ディスパッチ・フルバリアを撤廃する。
        let allocatedCore = try backend.allocateTensor(shape: normShape)
        do {
          let usedFused: Bool
          if (1...4).contains(seqLen), convKernelDim == 4,
            let convHistAlt = try deviceStateBox.getOrCreateConvHistoryAlt(layerIndex: layerIndex)
          {
            if try backend.tryGatedDeltaNetConvRecurrence(
              rawQKV: qkvView,
              qkvRowStride: qkvRowStride,
              convWeight: conv1dWeightView,
              histIn: devState.convHistory,
              histOut: convHistAlt,
              rawA: aView,
              rawARowStride: aRowStride,
              rawB: bView,
              rawBRowStride: bRowStride,
              aLog: aLogView,
              dtBias: dtBiasView,
              numKHeads: numKHeads,
              numVHeads: numVHeads,
              headKDim: headKDim,
              headVDim: headVDim,
              tiledKeyHeads: usesTiledKeyHeads,
              state: devState.recurrentState,
              output: allocatedCore
            ) {
              deviceStateBox.swapConvHistoryWithAlt(layerIndex: layerIndex)
              usedFused = true
            } else {
              usedFused = false
            }
          } else {
            usedFused = false
          }

          if !usedFused {
            let convOutView = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
            defer { backend.release(convOutView.buffer) }
            try backend.causalConv1DSiLU(
              input: qkvView,
              weight: conv1dWeightView,
              history: devState.convHistory,
              kernelSize: convKernelDim,
              updateHistory: true,
              output: convOutView
            )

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
              state: devState.recurrentState,
              output: allocatedCore
            )
          }
        } catch {
          backend.release(allocatedCore.buffer)
          throw error
        }
        coreView = allocatedCore
      } else {
        // 投機的デコード検証バッチ GPU 常駐経路:
        // Conv1D + 再帰状態 S + 両中間スナップショット（snap0..2）を 1 ディスパッチへ完全融合し、
        // 30 層分の convOut 確保・causal_conv1d_silu_snap・フルバリアを撤廃する。
        let allocatedCore = try backend.allocateTensor(shape: normShape)
        do {
          let snapEntries = try deviceStateBox.ensureSnapshotBuffers(
            layerIndex: layerIndex, count: max(0, seqLen - 1)
          )
          let usedFused: Bool
          if (2...4).contains(seqLen), convKernelDim == 4,
            let convHistAlt = try deviceStateBox.getOrCreateConvHistoryAlt(layerIndex: layerIndex)
          {
            if try backend.tryGatedDeltaNetConvRecurrenceWithSnapshots(
              rawQKV: qkvView,
              qkvRowStride: qkvRowStride,
              convWeight: conv1dWeightView,
              histIn: devState.convHistory,
              histOut: convHistAlt,
              snapshotHistories: snapEntries.map(\.convHistory),
              rawA: aView,
              rawARowStride: aRowStride,
              rawB: bView,
              rawBRowStride: bRowStride,
              aLog: aLogView,
              dtBias: dtBiasView,
              numKHeads: numKHeads,
              numVHeads: numVHeads,
              headKDim: headKDim,
              headVDim: headVDim,
              tiledKeyHeads: usesTiledKeyHeads,
              state: devState.recurrentState,
              snapshotStates: snapEntries.map(\.recurrentState),
              output: allocatedCore
            ) {
              deviceStateBox.swapConvHistoryWithAlt(layerIndex: layerIndex)
              usedFused = true
            } else {
              usedFused = false
            }
          } else {
            usedFused = false
          }

          if !usedFused {
            let allConvOut = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
            defer { backend.release(allConvOut.buffer) }
            try backend.causalConv1DSiLUWithSnapshots(
              input: qkvView,
              weight: conv1dWeightView,
              history: devState.convHistory,
              snapshotHistories: snapEntries.map(\.convHistory),
              kernelSize: convKernelDim,
              updateHistory: true,
              output: allConvOut
            )
            try backend.gatedDeltaNetRecurrenceWithSnapshots(
              convOut: allConvOut,
              rawA: aView,
              rawB: bView,
              aLog: aLogView,
              dtBias: dtBiasView,
              numKHeads: numKHeads,
              numVHeads: numVHeads,
              headKDim: headKDim,
              headVDim: headVDim,
              tiledKeyHeads: usesTiledKeyHeads,
              state: devState.recurrentState,
              snapshotStates: snapEntries.map(\.recurrentState),
              output: allocatedCore
            )
          }
        } catch {
          backend.release(allocatedCore.buffer)
          throw error
        }
        coreView = allocatedCore
      }
    } else {
      var localState = state ?? makeInitialState()
      if let deviceStateBox, state != nil {
        try deviceStateBox.syncLayerToHost(layerIndex: layerIndex, into: &localState)
        deviceStateBox.invalidateLayer(layerIndex)
      }
      let rawQKV = try backend.downloadFloat32(qkvView)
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

      // 3. FP32 Recurrent Gated Delta Rule
      let stateView = try backend.uploadFloat32(
        localState.recurrentState,
        shape: try TensorShape([numVHeads, headKDim, headVDim])
      )
      defer { backend.release(stateView.buffer) }

      if stepCheckpoints != nil {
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

      if state != nil {
        localState.recurrentState = try backend.downloadFloat32(stateView)
        state = localState
      }
    }
    defer { backend.release(coreView.buffer) }

    // 4. Qwen4RMSNormGated（weightOffset = 0.0）* gate_act(z) -> out_proj
    let zReshaped = try TensorView(
      buffer: zView.buffer,
      shape: normShape,
      dtype: .float32,
      byteOffset: zView.byteOffset
    )
    let zHeadsPerToken = (zRowStride != valueDim) ? numVHeads : 0
    let outputView = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
    do {
      let useSigmoidGate = (outputGateType == "sigmoid")
      if try backend.tryRMSNormSiLUMulLinear(
        input: coreView,
        weight: normWeight,
        gate: zReshaped,
        gateHeadsPerToken: zHeadsPerToken,
        gateTokenStride: zRowStride,
        eps: rmsNormEps,
        weightOffset: 0.0,
        useSigmoid: useSigmoidGate,
        outProj: outProj,
        output: outputView
      ) {
        return outputView
      }

      let gatedView = try backend.allocateTensor(shape: normShape)
      defer { backend.release(gatedView.buffer) }
      if useSigmoidGate {
        // RMSNorm(core) * Sigmoid(z) を 1 パス融合（層あたり 1 ディスパッチ・1 バリア・中間バッファを削減）
        try backend.rmsNormSigmoidMul(
          input: coreView,
          weight: normWeight,
          gate: zReshaped,
          gateHeadsPerToken: zHeadsPerToken,
          gateTokenStride: zRowStride,
          eps: rmsNormEps,
          weightOffset: 0.0,
          output: gatedView
        )
      } else {
        // RMSNorm(core) * SiLU(z) を 1 パス融合（層あたり 1 ディスパッチ・1 バリア・中間バッファを削減）
        try backend.rmsNormSiLUMul(
          input: coreView,
          weight: normWeight,
          gate: zReshaped,
          gateHeadsPerToken: zHeadsPerToken,
          gateTokenStride: zRowStride,
          eps: rmsNormEps,
          weightOffset: 0.0,
          output: gatedView
        )
      }

      let flatGated = try TensorView(
        buffer: gatedView.buffer,
        shape: try TensorShape([seqLen, valueDim]),
        dtype: .float32
      )
      try backend.linear(input: flatGated, weight: outProj, output: outputView)
      return outputView
    } catch {
      backend.release(outputView.buffer)
      throw error
    }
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
