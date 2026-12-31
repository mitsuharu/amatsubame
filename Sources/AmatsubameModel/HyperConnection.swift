import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

public struct HyperConnectionMixResult: Sendable {
  public let mixedInput: TensorView
  public let mixedInputQ81: DeviceBuffer?
  public let injectionWeights: TensorView?
  // true の場合、injectionWeights は活性化前の生ロジット（combine 側で 2*sigmoid(x/hcCount) を融合計算）
  public let injectionWeightsAreRawLogits: Bool
  // injectionWeights の行ストライド（要素数）。ゼロコピー結合出力時は hcLowrank + hcCount（通常 260）。
  public let injectionWeightRowStride: Int?

  public init(
    mixedInput: TensorView,
    mixedInputQ81: DeviceBuffer? = nil,
    injectionWeights: TensorView?,
    injectionWeightsAreRawLogits: Bool = false,
    injectionWeightRowStride: Int? = nil
  ) {
    self.mixedInput = mixedInput
    self.mixedInputQ81 = mixedInputQ81
    self.injectionWeights = injectionWeights
    self.injectionWeightsAreRawLogits = injectionWeightsAreRawLogits
    self.injectionWeightRowStride = injectionWeightRowStride
  }
}

// Qwen4 の 4 ストリーム残差接続（公式 modeling_qwen4_moe.py の Qwen4MoeTextGatedResidual）。
// useCombine = true は各層の attn / mlp 前後、useCombine = false は最終集約 mixer に対応する。
public struct HyperConnection: Sendable {
  public let hcCount: Int
  public let hiddenSize: Int
  public let hcLowrank: Int
  public let rmsNormEps: Float
  public let normWeightOffset: Float

  public let hcNorm: TensorView
  public let inputMixWeightDown: MatrixWeightView
  public let inputMixWeightUp: MatrixWeightView
  public let blockInjectWeight: MatrixWeightView?
  // GGUF 結合重み（hc_*_down_inject [hcLowrank + hcCount, hcWidth]）がある場合は追加 VRAM ゼロで共有し、
  // Decode 時に 1 回の linear で down と inject を同時計算する。
  private let downInjectFusedWeight: MatrixWeightView?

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
    self.normWeightOffset = store.usesGGUFFoldedWeights ? 0.0 : 1.0

    let width = config.hyperConnectionWidth
    self.hcNorm = try WeightLoader.loadTensor(
      named: "\(prefix).hc_norm.weight",
      expectedShape: [width],
      from: store,
      onto: backend
    )

    // GGUF 結合テンソル（hc_attn_down_inject / hc_ffn_down_inject）が利用可能なら 1 バッファへ読み込みゼロコピースライス共有する。
    let fusedDownInjectKey: String?
    if useCombine, prefix.hasSuffix(".attn_hyper_connection") {
      let base = String(prefix.dropLast(".attn_hyper_connection".count))
      fusedDownInjectKey = "\(base).gguf.hc_attn_down_inject.weight"
    } else if useCombine, prefix.hasSuffix(".mlp_hyper_connection") {
      let base = String(prefix.dropLast(".mlp_hyper_connection".count))
      fusedDownInjectKey = "\(base).gguf.hc_ffn_down_inject.weight"
    } else {
      fusedDownInjectKey = nil
    }

    if let fusedKey = fusedDownInjectKey, store.metadata(for: fusedKey) != nil {
      let fused = try WeightLoader.loadMatrix(
        named: fusedKey,
        outFeatures: config.hcLowrank + config.hcCount,
        inFeatures: width,
        from: store,
        onto: backend
      )
      let rowBytes = try fused.quantFormat.byteCount(forElementCount: width)
      self.downInjectFusedWeight = fused
      self.inputMixWeightDown = try MatrixWeightView(
        buffer: fused.buffer,
        outFeatures: config.hcLowrank,
        inFeatures: width,
        quantFormat: fused.quantFormat,
        byteOffset: fused.byteOffset
      )
      self.blockInjectWeight = try MatrixWeightView(
        buffer: fused.buffer,
        outFeatures: config.hcCount,
        inFeatures: width,
        quantFormat: fused.quantFormat,
        byteOffset: fused.byteOffset + config.hcLowrank * rowBytes
      )
    } else {
      self.downInjectFusedWeight = nil
      self.inputMixWeightDown = try WeightLoader.loadMatrix(
        named: "\(prefix).input_mix_weight_down.weight",
        outFeatures: config.hcLowrank,
        inFeatures: width,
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

    self.inputMixWeightUp = try WeightLoader.loadMatrix(
      named: "\(prefix).input_mix_weight_up.weight",
      outFeatures: width,
      inFeatures: config.hcLowrank,
      from: store,
      onto: backend
    )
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
    let output = try backend.allocateTensor(shape: try TensorShape([seqLen, hcCount * hiddenSize]))
    do {
      try backend.hyperConnectionExpandStreams(
        embeddings: embeddings,
        hcCount: hcCount,
        output: output
      )
      return output
    } catch {
      backend.release(output.buffer)
      throw error
    }
  }

  // hyperInput: [seqLen, hcCount * hiddenSize] -> mixedInput: [seqLen, hiddenSize]
  // precomputedNormed を渡した場合（直前の combineAndNorm で同時計算済み）、RMSNorm をスキップする。
  public func mix(
    hyperInput: TensorView,
    precomputedNormed: TensorView? = nil,
    deferInjectActivation: Bool = false,
    emitQ81: Bool = false,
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

    // 1. ストリーム独立のグループ RMSNorm（直前 combineAndNorm から渡されていれば再利用）
    let normed: TensorView
    let ownsNormed: Bool
    if let precomputedNormed {
      normed = precomputedNormed
      ownsNormed = false
    } else {
      let allocated = try backend.allocateTensor(shape: hyperInput.shape)
      try backend.rmsNorm(
        input: hyperInput,
        weight: hcNorm,
        eps: rmsNormEps,
        weightOffset: normWeightOffset,
        groupSize: hiddenSize,
        output: allocated
      )
      normed = allocated
      ownsNormed = true
    }
    defer {
      if ownsNormed { backend.release(normed.buffer) }
    }

    // 2. 低ランク混合重みと残差注入重みの線形射影
    //    結合重み（[260, 8192]）がある場合は全 seqLen で 1 回の linear に統合し、
    //    4 出力列の極小カーネル（1 WG 低占有率・MTP 検証で ~3.6 ms、Prefill で ~20 ms 滞留）を完全に排除する。
    let downRaw: TensorView
    let injectRaw: TensorView?
    let fusedOutBuf: TensorView?
    let ownsSeparateDown: Bool
    var downAlreadyActivated = false
    if let fusedWeight = downInjectFusedWeight {
      if seqLen == 1 {
        let combined = try backend.allocateTensor(
          shape: try TensorShape([seqLen, hcLowrank + hcCount])
        )
        do {
          try backend.linear(input: normed, weight: fusedWeight, output: combined)
        } catch {
          backend.release(combined.buffer)
          throw error
        }
        fusedOutBuf = combined
        ownsSeparateDown = false
        downRaw = try TensorView(
          buffer: combined.buffer,
          shape: try TensorShape([1, hcLowrank]),
          dtype: .float32,
          byteOffset: combined.byteOffset
        )
        injectRaw = try TensorView(
          buffer: combined.buffer,
          shape: try TensorShape([1, hcCount]),
          dtype: .float32,
          byteOffset: combined.byteOffset + hcLowrank * 4
        )
      } else if (2...4).contains(seqLen), deferInjectActivation {
        let combined = try backend.allocateTensor(
          shape: try TensorShape([seqLen, hcLowrank + hcCount])
        )
        do {
          try backend.linear(input: normed, weight: fusedWeight, output: combined)
        } catch {
          backend.release(combined.buffer)
          throw error
        }
        // MTP 検証バッチ（seqLen = 2..4）では combined[seqLen, 260] を splitLastDim せず、
        // ストライド付き融合 up カーネルで直接読み出すことで毎ステップ 80 回の
        // split_last_dim ディスパッチ・フルバリア・160 バッファ確保を完全撤廃する。
        let mixedInput = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
        var stridedSucceeded = false
        var stridedQ81: DeviceBuffer? = nil
        do {
          if emitQ81,
            let q81 = try backend.hyperConnectionUpSigmoidMulMeanWithQ81Strided(
              combinedInput: combined,
              inFeatures: hcLowrank,
              downScale: invHcCount,
              upWeight: inputMixWeightUp,
              normed: normed,
              hcCount: hcCount,
              output: mixedInput
            )
          {
            stridedQ81 = q81
            stridedSucceeded = true
          } else if try backend.tryHyperConnectionUpSigmoidMulMeanStrided(
            combinedInput: combined,
            inFeatures: hcLowrank,
            downScale: invHcCount,
            upWeight: inputMixWeightUp,
            normed: normed,
            hcCount: hcCount,
            output: mixedInput
          ) {
            stridedSucceeded = true
          }
        } catch {
          backend.release(mixedInput.buffer)
          backend.release(combined.buffer)
          throw error
        }
        if stridedSucceeded {
          let injectView = try TensorView(
            buffer: combined.buffer,
            shape: try TensorShape([seqLen, hcCount]),
            dtype: .float32,
            byteOffset: combined.byteOffset + hcLowrank * 4
          )
          return HyperConnectionMixResult(
            mixedInput: mixedInput,
            mixedInputQ81: stridedQ81,
            injectionWeights: injectView,
            injectionWeightsAreRawLogits: true,
            injectionWeightRowStride: hcLowrank + hcCount
          )
        }
        backend.release(mixedInput.buffer)
        defer { backend.release(combined.buffer) }
        fusedOutBuf = nil
        ownsSeparateDown = true
        let dRaw = try backend.allocateTensor(
          shape: try TensorShape([seqLen, hcLowrank]))
        do {
          let iRaw = try backend.allocateTensor(
            shape: try TensorShape([seqLen, hcCount]))
          do {
            try backend.splitLastDim(
              input: combined,
              firstCols: hcLowrank,
              firstSiluScale: invHcCount,
              first: dRaw,
              second: iRaw
            )
            downRaw = dRaw
            injectRaw = iRaw
            downAlreadyActivated = true
          } catch {
            backend.release(iRaw.buffer)
            throw error
          }
        } catch {
          backend.release(dRaw.buffer)
          throw error
        }
      } else {
        fusedOutBuf = nil
        ownsSeparateDown = true
        let dRaw = try backend.allocateTensor(
          shape: try TensorShape([seqLen, hcLowrank]))
        do {
          let iRaw = try backend.allocateTensor(
            shape: try TensorShape([seqLen, hcCount]))
          do {
            // Prefill（seqLen > 4）では Split-K 集約と列分割＋scaledSilu を単一カーネルへ融合し、
            // 毎チャンク 80 回の中間 combined 確保・split_columns 発火・フルバリアを撤廃する。
            try backend.linearSplitLastDim(
              input: normed,
              weight: fusedWeight,
              firstCols: hcLowrank,
              firstSiluScale: invHcCount,
              first: dRaw,
              second: iRaw
            )
            downRaw = dRaw
            injectRaw = iRaw
            downAlreadyActivated = true
          } catch {
            backend.release(iRaw.buffer)
            throw error
          }
        } catch {
          backend.release(dRaw.buffer)
          throw error
        }
      }
    } else {
      fusedOutBuf = nil
      ownsSeparateDown = true
      let dRaw = try backend.allocateTensor(shape: try TensorShape([seqLen, hcLowrank]))
      try backend.linear(input: normed, weight: inputMixWeightDown, output: dRaw)
      downRaw = dRaw
      if let injectWeight = blockInjectWeight {
        let raw = try backend.allocateTensor(shape: try TensorShape([seqLen, hcCount]))
        try backend.linear(input: normed, weight: injectWeight, output: raw)
        injectRaw = raw
      } else {
        injectRaw = nil
      }
    }
    var transferFusedToResult = false
    var transferInjectToResult = false
    defer {
      if let fusedOutBuf {
        if !transferFusedToResult { backend.release(fusedOutBuf.buffer) }
      } else {
        if ownsSeparateDown { backend.release(downRaw.buffer) }
        if let injectRaw, !transferInjectToResult { backend.release(injectRaw.buffer) }
      }
    }

    // 3. 残差注入重みの活性化（deferInjectActivation == true 時は combine 側へ融合してスキップ）
    let injectionWeights: TensorView?
    let rawLogitsMode: Bool
    if let injectRaw {
      if deferInjectActivation {
        injectionWeights = injectRaw
        rawLogitsMode = true
      } else {
        let weights = try backend.allocateTensor(shape: injectRaw.shape)
        try backend.scaledSigmoidScale(
          input: injectRaw,
          preScale: invHcCount,
          postScale: 2.0,
          output: weights
        )
        injectionWeights = weights
        rawLogitsMode = false
      }
    } else {
      injectionWeights = nil
      rawLogitsMode = false
    }

    // 4. scaledSilu(downRaw / hcCount) + up 射影 + sigmoid * normed ストリーム平均
    //    Decode/MTP の Q8_0 時は 1 カーネル（4 ストリーム並列）へ完全融合し、
    //    81 回の downAct 確保・scaledSilu ディスパッチ・フルバリアを撤廃する。
    do {
      let mixedInput = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
      let mixedQ81: DeviceBuffer?
      do {
        if emitQ81, (1...4).contains(seqLen),
          let q81 = try backend.hyperConnectionUpSigmoidMulMeanWithQ81(
            downInput: downRaw,
            downScale: downAlreadyActivated ? 0.0 : invHcCount,
            upWeight: inputMixWeightUp,
            normed: normed,
            hcCount: hcCount,
            output: mixedInput
          )
        {
          mixedQ81 = q81
        } else {
          try backend.hyperConnectionUpSigmoidMulMean(
            downInput: downRaw,
            downScale: downAlreadyActivated ? 0.0 : invHcCount,
            upWeight: inputMixWeightUp,
            normed: normed,
            hcCount: hcCount,
            output: mixedInput
          )
          mixedQ81 = nil
        }
      } catch {
        backend.release(mixedInput.buffer)
        throw error
      }
      if rawLogitsMode {
        if fusedOutBuf != nil {
          transferFusedToResult = true
        } else {
          transferInjectToResult = true
        }
      }
      return HyperConnectionMixResult(
        mixedInput: mixedInput,
        mixedInputQ81: mixedQ81,
        injectionWeights: injectionWeights,
        injectionWeightsAreRawLogits: rawLogitsMode
      )
    } catch {
      if !rawLogitsMode, let w = injectionWeights {
        backend.release(w.buffer)
      }
      throw error
    }
  }

  // hyperInput + (blockOutput.unsqueeze(-2) * injectionWeights.unsqueeze(-1)).flatten(-2)
  public func combine(
    hyperInput: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    isRawLogits: Bool = false,
    injectionWeightRowStride: Int? = nil,
    inPlace: Bool = false,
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

    let output = inPlace ? hyperInput : try backend.allocateTensor(shape: hyperInput.shape)
    let rowStride = injectionWeightRowStride ?? hcCount
    if isRawLogits {
      try backend.hyperConnectionStreamInject(
        residual: hyperInput,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        injectionWeightRowStride: rowStride,
        preScale: 1.0 / Float(hcCount),
        postScale: 2.0,
        output: output
      )
    } else {
      try backend.hyperConnectionStreamInject(
        residual: hyperInput,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        injectionWeightRowStride: rowStride,
        preScale: 1.0,
        postScale: 0.0,
        output: output
      )
    }
    return output
  }

  // 残差注入と次段 HyperConnection のグループ RMSNorm を 1 カーネルへ融合して同時出力する。
  // inPlace == true のとき hyperInput を直接更新して 8 MiB バッファ確保と L2 キャッシュフットプリントを削減する。
  public func combineAndNorm(
    hyperInput: TensorView,
    blockOutput: TensorView,
    injectionWeights: TensorView,
    isRawLogits: Bool = false,
    injectionWeightRowStride: Int? = nil,
    inPlace: Bool = false,
    nextHyperConnection: HyperConnection,
    backend: any ComputeBackend
  ) throws -> (residual: TensorView, normed: TensorView) {
    guard hyperInput.shape.rank == 2, hyperInput.shape.dimensions[1] == hcWidth else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.combineAndNorm.hyperInput",
        expected: "[seqLen, \(hcWidth)]",
        actual: "\(hyperInput.shape)"
      )
    }
    let seqLen = hyperInput.shape.dimensions[0]
    guard blockOutput.shape.dimensions == [seqLen, hiddenSize] else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.combineAndNorm.blockOutput",
        expected: "[\(seqLen), \(hiddenSize)]",
        actual: "\(blockOutput.shape)"
      )
    }
    guard injectionWeights.shape.dimensions == [seqLen, hcCount] else {
      throw ModelError.invalidInputShape(
        component: "HyperConnection.combineAndNorm.injectionWeights",
        expected: "[\(seqLen), \(hcCount)]",
        actual: "\(injectionWeights.shape)"
      )
    }

    let outResidual = inPlace ? hyperInput : try backend.allocateTensor(shape: hyperInput.shape)
    let outNormed: TensorView
    do {
      outNormed = try backend.allocateTensor(shape: hyperInput.shape)
    } catch {
      if !inPlace { backend.release(outResidual.buffer) }
      throw error
    }
    do {
      try backend.hyperConnectionStreamInjectAndRMSNorm(
        residual: hyperInput,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        injectionWeightRowStride: injectionWeightRowStride ?? hcCount,
        preScale: isRawLogits ? (1.0 / Float(hcCount)) : 1.0,
        postScale: isRawLogits ? 2.0 : 0.0,
        normWeight: nextHyperConnection.hcNorm,
        eps: nextHyperConnection.rmsNormEps,
        weightOffset: nextHyperConnection.normWeightOffset,
        outResidual: outResidual,
        outNormed: outNormed
      )
      return (outResidual, outNormed)
    } catch {
      if !inPlace { backend.release(outResidual.buffer) }
      backend.release(outNormed.buffer)
      throw error
    }
  }
}
