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
  public let layerIndex: Int
  public let hiddenSize: Int
  public let numHeads: Int
  public let numKVHeads: Int
  public let headDim: Int
  public let rotaryDim: Int
  public let ropeTheta: Double
  public let rmsNormEps: Float
  public let normWeightOffset: Float
  public let indexerBudget: Int
  public let indexerCompressRatio: Int

  public let qProj: MatrixWeightView
  public let kProj: MatrixWeightView
  public let vProj: MatrixWeightView
  private let qkvFused: MatrixWeightView?
  public let oProj: MatrixWeightView
  public let qNorm: TensorView
  public let kNorm: TensorView
  public let indexer: Qwen4LightningIndexer?

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    prefix customPrefix: String? = nil,
    ropeThetaOverride: Double? = nil
  ) throws {
    self.layerIndex = layerIndex
    self.hiddenSize = config.hiddenSize
    self.numHeads = config.numAttentionHeads
    self.numKVHeads = config.numKeyValueHeads
    self.headDim = config.headDim
    self.rotaryDim = config.rotaryDim
    self.ropeTheta = ropeThetaOverride ?? config.ropeParameters.ropeTheta
    self.rmsNormEps = Float(config.rmsNormEps)
    self.normWeightOffset = store.usesGGUFFoldedWeights ? 0.0 : 1.0
    self.indexerBudget = config.indexerBudget
    self.indexerCompressRatio = config.indexerCompressRatio

    let prefix = customPrefix ?? "model.language_model.layers.\(layerIndex).self_attn"
    if let packedQKV = try WeightLoader.tryLoadConcatenatedMatrices(
      specs: [
        ("\(prefix).q_proj.weight", numHeads * headDim * 2),
        ("\(prefix).k_proj.weight", numKVHeads * headDim),
        ("\(prefix).v_proj.weight", numKVHeads * headDim),
      ],
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    ) {
      self.qkvFused = packedQKV.fused
      self.qProj = packedQKV.slices[0]
      self.kProj = packedQKV.slices[1]
      self.vProj = packedQKV.slices[2]
    } else {
      self.qkvFused = nil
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
    }
    self.oProj = try WeightLoader.loadMatrix(
      named: "\(prefix).o_proj.weight",
      outFeatures: hiddenSize,
      inFeatures: numHeads * headDim,
      from: store,
      onto: backend
    )
    self.qNorm = try WeightLoader.loadTensorAsFloat32(
      named: "\(prefix).q_norm.weight",
      expectedShape: [headDim],
      from: store,
      onto: backend
    )
    self.kNorm = try WeightLoader.loadTensorAsFloat32(
      named: "\(prefix).k_norm.weight",
      expectedShape: [headDim],
      from: store,
      onto: backend
    )
    if Qwen4LightningIndexer.hasWeights(prefix: prefix, in: store) {
      self.indexer = try Qwen4LightningIndexer(
        config: config,
        prefix: prefix,
        from: store,
        onto: backend
      )
    } else {
      self.indexer = nil
    }
  }

  public func forward(
    hiddenStates: TensorView,
    cache: inout LayerKVCache?,
    deviceKVBox: AttentionDeviceKVBox? = nil,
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
    let devPastLen = deviceKVBox?.seqLen(for: layerIndex)
    let pastLen = devPastLen ?? (cache?.seqLen ?? 0)
    let projectedTotalKVLen = pastLen + seqLen
    let useDeviceDenseKV =
      (cache != nil) && (deviceKVBox != nil) && (cache!.seqLen == 0)
      && (indexer == nil || projectedTotalKVLen <= indexerBudget)
    let groupBudget = max(1, indexerBudget / max(1, indexerCompressRatio))
    let useDeviceSparseKV: Bool =
      !useDeviceDenseKV
      && (cache != nil) && (deviceKVBox != nil) && (cache!.seqLen == 0)
      && (indexer != nil)
      && (backend is any DeviceSparseAttentionBackend)
      && (indexerCompressRatio > 0)
      && (groupBudget <= 1024)
      && ((indexer?.numHeads ?? 0) * (indexer?.headDim ?? 0) <= 1024)

    // 1〜4. Q+Gate / K / V 線形射影 + Q/Gate 分離 + QK RMSNorm + Partial RoPE
    //       結合重み qkvFused がある場合は 1 回の線形射影 + 1 回の融合前処理カーネル（計 2 ディスパッチ）へ統合する。
    let qShape = try TensorShape([seqLen, numHeads, headDim])
    let kShape = try TensorShape([seqLen, numKVHeads, headDim])
    let flatShape = try TensorShape([seqLen, numHeads * headDim])
    let vFlatShape = try TensorShape([seqLen, numKVHeads * headDim])

    let qRotated: TensorView
    let kRotated: TensorView
    let vRawView: TensorView
    let gateRawView: TensorView

    if let fusedQKV = qkvFused {
      let qkvCombined = try backend.allocateTensor(
        shape: try TensorShape([seqLen, fusedQKV.outFeatures])
      )
      defer { backend.release(qkvCombined.buffer) }
      try backend.linear(input: hiddenStates, weight: fusedQKV, output: qkvCombined)

      let qOut = try backend.allocateTensor(shape: qShape)
      let kOut: TensorView
      let vOut: TensorView
      let gOut: TensorView
      do {
        kOut = try backend.allocateTensor(shape: kShape)
        do {
          vOut = try backend.allocateTensor(shape: vFlatShape)
          do {
            gOut = try backend.allocateTensor(shape: flatShape)
            do {
              try backend.fusedAttnQKVSplitNormRoPE(
                qkvCombined: qkvCombined,
                qNormWeight: qNorm,
                kNormWeight: kNorm,
                numHeads: numHeads,
                numKVHeads: numKVHeads,
                headDim: headDim,
                rotaryDim: rotaryDim,
                posBase: pastLen,
                ropeTheta: ropeTheta,
                eps: rmsNormEps,
                weightOffset: normWeightOffset,
                qOut: qOut,
                kOut: kOut,
                vOut: vOut,
                gateOut: gOut
              )
            } catch {
              backend.release(gOut.buffer)
              throw error
            }
          } catch {
            backend.release(vOut.buffer)
            throw error
          }
        } catch {
          backend.release(kOut.buffer)
          throw error
        }
      } catch {
        backend.release(qOut.buffer)
        throw error
      }
      qRotated = qOut
      kRotated = kOut
      vRawView = vOut
      gateRawView = gOut
    } else {
      let qGateView = try backend.allocateTensor(
        shape: try TensorShape([seqLen, numHeads * headDim * 2])
      )
      defer { backend.release(qGateView.buffer) }
      try backend.linear(input: hiddenStates, weight: qProj, output: qGateView)

      let kRawView = try backend.allocateTensor(shape: vFlatShape)
      defer { backend.release(kRawView.buffer) }
      try backend.linear(input: hiddenStates, weight: kProj, output: kRawView)

      let vAlloc = try backend.allocateTensor(shape: vFlatShape)
      do {
        try backend.linear(input: hiddenStates, weight: vProj, output: vAlloc)

        let qUnnormed = try backend.allocateTensor(shape: qShape)
        defer { backend.release(qUnnormed.buffer) }
        let gAlloc = try backend.allocateTensor(shape: flatShape)
        do {
          try backend.splitQGate(
            qGate: qGateView,
            headDim: headDim,
            qOut: qUnnormed,
            gateOut: gAlloc
          )
          let kUnnormed = try TensorView(buffer: kRawView.buffer, shape: kShape, dtype: .float32)

          let qNormed = try backend.allocateTensor(shape: qShape)
          defer { backend.release(qNormed.buffer) }
          try backend.rmsNorm(
            input: qUnnormed,
            weight: qNorm,
            eps: rmsNormEps,
            weightOffset: normWeightOffset,
            groupSize: nil,
            output: qNormed
          )

          let kNormed = try backend.allocateTensor(shape: kShape)
          defer { backend.release(kNormed.buffer) }
          try backend.rmsNorm(
            input: kUnnormed,
            weight: kNorm,
            eps: rmsNormEps,
            weightOffset: normWeightOffset,
            groupSize: nil,
            output: kNormed
          )

          let positions = Array(pastLen..<(pastLen + seqLen))
          let qAlloc = try backend.allocateTensor(shape: qShape)
          do {
            try backend.applyPartialRoPE(
              tensor: qNormed,
              positions: positions,
              rotaryDim: rotaryDim,
              ropeTheta: ropeTheta,
              output: qAlloc
            )
            let kAlloc = try backend.allocateTensor(shape: kShape)
            do {
              try backend.applyPartialRoPE(
                tensor: kNormed,
                positions: positions,
                rotaryDim: rotaryDim,
                ropeTheta: ropeTheta,
                output: kAlloc
              )
              qRotated = qAlloc
              kRotated = kAlloc
              vRawView = vAlloc
              gateRawView = gAlloc
            } catch {
              backend.release(kAlloc.buffer)
              throw error
            }
          } catch {
            backend.release(qAlloc.buffer)
            throw error
          }
        } catch {
          backend.release(gAlloc.buffer)
          throw error
        }
      } catch {
        backend.release(vAlloc.buffer)
        throw error
      }
    }
    defer {
      backend.release(qRotated.buffer)
      backend.release(kRotated.buffer)
      backend.release(vRawView.buffer)
      backend.release(gateRawView.buffer)
    }

    let scale: Float = 1.0 / sqrtf(Float(headDim))
    let attn3DView: TensorView

    if useDeviceDenseKV, let deviceKVBox {
      // GPU 常駐密アテンション高速経路（ホスト往復・GPU フラッシュ完全ゼロ）
      let appended = try deviceKVBox.appendKV(
        layerIndex: layerIndex,
        kStep: kRotated,
        vStep: vRawView,
        numKVHeads: numKVHeads,
        headDim: headDim
      )
      if let indexer {
        let idxK = try indexer.projectKOnlyOnDevice(hiddenStates: hiddenStates, backend: backend)
        defer { backend.release(idxK.buffer) }
        try deviceKVBox.appendIndexerK(
          layerIndex: layerIndex,
          kNormed: idxK,
          rowDim: indexer.numKVHeads * indexer.headDim,
          compressRatio: indexerCompressRatio
        )
      }
      cache!.sparseStats.denseQueries += seqLen
      for t in 0..<seqLen {
        let c = pastLen + t + 1
        cache!.sparseStats.totalCandidateKVTokens += c
        cache!.sparseStats.totalSelectedKVTokens += c
      }
      let outView = try backend.allocateTensor(shape: qShape)
      try backend.causalGQAAttention(
        q: qRotated,
        k: appended.kView,
        v: appended.vView,
        pastLen: pastLen,
        scale: scale,
        output: outView
      )
      attn3DView = outView
    } else if useDeviceSparseKV, let deviceKVBox, let indexer,
      let sparseBackend = backend as? any DeviceSparseAttentionBackend
    {
      // 超長コンテキスト（totalKVLen > indexerBudget）GPU 完結スパース経路:
      // KV・Indexer K・グループプーリング・Top-K 選択・スパース Split-K Attention をすべて VRAM 上で完結する。
      let appended = try deviceKVBox.appendKV(
        layerIndex: layerIndex,
        kStep: kRotated,
        vStep: vRawView,
        numKVHeads: numKVHeads,
        headDim: headDim
      )
      let idxK = try indexer.projectKOnlyOnDevice(hiddenStates: hiddenStates, backend: backend)
      defer { backend.release(idxK.buffer) }
      try deviceKVBox.appendIndexerK(
        layerIndex: layerIndex,
        kNormed: idxK,
        rowDim: indexer.numKVHeads * indexer.headDim,
        compressRatio: indexerCompressRatio
      )
      let idxQ = try indexer.projectQOnlyOnDevice(hiddenStates: hiddenStates, backend: backend)
      defer { backend.release(idxQ.buffer) }

      guard
        let groupKView = try deviceKVBox.indexerGroupKView(
          layerIndex: layerIndex,
          numKVHeads: indexer.numKVHeads,
          headDim: indexer.headDim
        )
      else {
        throw ModelError.invalidCacheState("Missing GPU indexerGroupKView for sparse attention.")
      }

      for t in 0..<seqLen {
        let validTokens = min(pastLen + t + 1, appended.totalLen)
        if validTokens <= indexerBudget {
          cache!.sparseStats.denseQueries += 1
          cache!.sparseStats.totalCandidateKVTokens += validTokens
          cache!.sparseStats.totalSelectedKVTokens += validTokens
        } else {
          let completeGroups = validTokens / indexerCompressRatio
          let selectedTokens =
            min(groupBudget, completeGroups) * indexerCompressRatio
            + (validTokens - completeGroups * indexerCompressRatio)
          cache!.sparseStats.sparseQueries += 1
          cache!.sparseStats.totalCandidateKVTokens += validTokens
          cache!.sparseStats.totalSelectedKVTokens += selectedTokens
        }
      }

      let outView = try backend.allocateTensor(shape: qShape)
      try sparseBackend.sparseCausalGQAAttention(
        q: qRotated,
        k: appended.kView,
        v: appended.vView,
        indexerQ: idxQ,
        indexerGroupK: groupKView,
        pastLen: pastLen,
        scale: scale,
        budget: indexerBudget,
        compressRatio: indexerCompressRatio,
        output: outView
      )
      attn3DView = outView
    } else if cache != nil {
      if let deviceKVBox, deviceKVBox.hasLayer(layerIndex) {
        try deviceKVBox.migrateLayerToHost(layerIndex: layerIndex, into: &cache!)
      }

      // 5. Lightning Indexer のキー圧縮キャッシュ更新（重み搭載時のみ）
      var indexerQueryNormed: [Float]? = nil
      if let indexer {
        if cache!.indexerKeyCache == nil {
          cache!.indexerKeyCache = IndexerKeyCache(
            numKVHeads: indexer.numKVHeads,
            headDim: indexer.headDim,
            compressRatio: indexer.compressRatio
          )
        }
        var keyCache = cache!.indexerKeyCache!
        indexerQueryNormed = try indexer.projectAndUpdateCache(
          hiddenStates: hiddenStates,
          keyCache: &keyCache,
          backend: backend
        )
        cache!.indexerKeyCache = keyCache
      }

      // 6. ページ化 KV キャッシュ更新と因果 GQA Attention（長文時は Lightning Indexer スパース gather）
      let kStep = try backend.downloadFloat32(kRotated)
      let vStep = try backend.downloadFloat32(vRawView)
      try cache!.append(keys: kStep, values: vStep, tokenCount: seqLen)
      let totalKVLen = cache!.seqLen

      if let indexer,
        let idxQNormed = indexerQueryNormed,
        let idxKeyCache = cache!.indexerKeyCache,
        totalKVLen > indexerBudget
      {
        // 長コンテキスト・スパース経路: 上位グループのみを PagedKVCache から直接デクォンタイズ取得する。
        if seqLen == 1 {
          let groupScores = indexer.scoreCausalGroups(
            queryNormedAll: idxQNormed,
            queryIndex: 0,
            queryPosition: pastLen,
            keyCache: idxKeyCache
          )
          let selected = LightningIndexerSelector.selectCausalTokenIndices(
            groupScores: groupScores,
            queryPosition: pastLen,
            totalKVLen: totalKVLen,
            budget: indexerBudget,
            compressRatio: indexerCompressRatio
          )
          cache!.sparseStats.sparseQueries += 1
          cache!.sparseStats.totalCandidateKVTokens += (pastLen + 1)
          cache!.sparseStats.totalSelectedKVTokens += selected.count

          let (sparseK, sparseV) = cache!.gather(indices: selected)
          let sparseShape = try TensorShape([selected.count, numKVHeads, headDim])
          let sparseKView = try backend.uploadFloat32(sparseK, shape: sparseShape)
          defer { backend.release(sparseKView.buffer) }
          let sparseVView = try backend.uploadFloat32(sparseV, shape: sparseShape)
          defer { backend.release(sparseVView.buffer) }

          let outView = try backend.allocateTensor(shape: qShape)
          try backend.causalGQAAttention(
            q: qRotated,
            k: sparseKView,
            v: sparseVView,
            pastLen: selected.count - 1,
            scale: scale,
            output: outView
          )
          attn3DView = outView
        } else {
          let qRotValues = try backend.downloadFloat32(qRotated)
          let qStepElements = numHeads * headDim
          let singleQShape = try TensorShape([1, numHeads, headDim])
          var combinedAttn = [Float](repeating: 0, count: seqLen * qStepElements)

          for t in 0..<seqLen {
            let absPos = pastLen + t
            let validTokens = absPos + 1
            let selected: [Int]
            if validTokens <= indexerBudget {
              selected = Array(0..<validTokens)
              cache!.sparseStats.denseQueries += 1
            } else {
              let groupScores = indexer.scoreCausalGroups(
                queryNormedAll: idxQNormed,
                queryIndex: t,
                queryPosition: absPos,
                keyCache: idxKeyCache
              )
              selected = LightningIndexerSelector.selectCausalTokenIndices(
                groupScores: groupScores,
                queryPosition: absPos,
                totalKVLen: totalKVLen,
                budget: indexerBudget,
                compressRatio: indexerCompressRatio
              )
              cache!.sparseStats.sparseQueries += 1
            }
            cache!.sparseStats.totalCandidateKVTokens += validTokens
            cache!.sparseStats.totalSelectedKVTokens += selected.count

            let (sparseK, sparseV) = cache!.gather(indices: selected)
            let sparseShape = try TensorShape([selected.count, numKVHeads, headDim])
            let qSlice = Array(qRotValues[(t * qStepElements)..<((t + 1) * qStepElements)])

            let qStepView = try backend.uploadFloat32(qSlice, shape: singleQShape)
            defer { backend.release(qStepView.buffer) }
            let kStepView = try backend.uploadFloat32(sparseK, shape: sparseShape)
            defer { backend.release(kStepView.buffer) }
            let vStepView = try backend.uploadFloat32(sparseV, shape: sparseShape)
            defer { backend.release(vStepView.buffer) }
            let stepOutView = try backend.allocateTensor(shape: singleQShape)
            defer { backend.release(stepOutView.buffer) }

            try backend.causalGQAAttention(
              q: qStepView,
              k: kStepView,
              v: vStepView,
              pastLen: selected.count - 1,
              scale: scale,
              output: stepOutView
            )
            let stepOut = try backend.downloadFloat32(stepOutView)
            let dstBase = t * qStepElements
            for i in 0..<qStepElements {
              combinedAttn[dstBase + i] = stepOut[i]
            }
          }
          attn3DView = try backend.uploadFloat32(combinedAttn, shape: qShape)
        }
      } else {
        // 密アテンション経路（コンテキスト長 <= indexerBudget または Indexer 非搭載）
        cache!.sparseStats.denseQueries += seqLen
        for t in 0..<seqLen {
          let c = pastLen + t + 1
          cache!.sparseStats.totalCandidateKVTokens += c
          cache!.sparseStats.totalSelectedKVTokens += c
        }
        let kvCacheShape = try TensorShape([totalKVLen, numKVHeads, headDim])
        let allKeysView = try backend.uploadFloat32(cache!.keys, shape: kvCacheShape)
        defer { backend.release(allKeysView.buffer) }
        let allValuesView = try backend.uploadFloat32(cache!.values, shape: kvCacheShape)
        defer { backend.release(allValuesView.buffer) }

        let outView = try backend.allocateTensor(shape: qShape)
        try backend.causalGQAAttention(
          q: qRotated,
          k: allKeysView,
          v: allValuesView,
          pastLen: pastLen,
          scale: scale,
          output: outView
        )
        attn3DView = outView
      }
    } else {
      let outView = try backend.allocateTensor(shape: qShape)
      try backend.causalGQAAttention(
        q: qRotated,
        k: kRotated,
        v: vRawView,
        pastLen: pastLen,
        scale: scale,
        output: outView
      )
      attn3DView = outView
    }
    defer { backend.release(attn3DView.buffer) }

    // 7. Sigmoid 出力ゲート乗算 -> o_proj（gateRawView は GPU 上に常駐済み）
    let attnView = try TensorView(
      buffer: attn3DView.buffer,
      shape: flatShape,
      dtype: .float32,
      byteOffset: attn3DView.byteOffset
    )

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
