import AmatsubameBackend

import AmatsubameCore

// MTP（Multi-Token Prediction）ドラフター層専用の KV キャッシュ。
// 投機的デコードでドラフトが棄却されたときは truncate(to:) で正確に巻き戻す。
import AmatsubameWeights

// Qwen4 公式 MTP 層（mtp.layers.0.*: full_attention + Sparse MoE + Hyper-Connections）。

// Qwen4 公式 MTP（Multi-Token Prediction）モジュール。
// Safetensors 形式（fc_embedding + fc_hidden 分離）および
// GGUF 形式（blk.40.nextn.eh_proj 融合 [H, 2H]）の双方に対応する。
public struct Qwen4MTPCache: Sendable {
  public var kvCaches: [Int: LayerKVCache]
  public let attentionDeviceKV: AttentionDeviceKVBox?
  public private(set) var processedTokens: Int

  public init(
    kvCaches: [Int: LayerKVCache],
    attentionDeviceKV: AttentionDeviceKVBox? = nil
  ) {
    self.kvCaches = kvCaches
    self.attentionDeviceKV = attentionDeviceKV
    self.processedTokens = 0
  }

  public mutating func recordProcessed(tokens: Int) {
    processedTokens += tokens
  }

  public mutating func truncate(to newLength: Int) throws {
    guard newLength >= 0 && newLength <= processedTokens else {
      throw ModelError.invalidCacheState(
        "Cannot truncate Qwen4MTPCache from \(processedTokens) to \(newLength)."
      )
    }
    for key in kvCaches.keys {
      if attentionDeviceKV?.hasLayer(key) == true {
        continue
      }
      try kvCaches[key]?.truncate(to: newLength)
    }
    attentionDeviceKV?.truncateAll(to: newLength)
    processedTokens = newLength
  }

  public mutating func reset() {
    for key in kvCaches.keys {
      kvCaches[key]?.reset()
    }
    attentionDeviceKV?.clear()
    processedTokens = 0
  }
}
public struct MTPForwardOutput: Sendable {
  public let logits: [Float]
  public let finalHyperHidden: [Float]

  public init(logits: [Float], finalHyperHidden: [Float]) {
    self.logits = logits
    self.finalHyperHidden = finalHyperHidden
  }
}
public struct Qwen4MTPLayer: Sendable {
  public let layerIndex: Int
  public let attnHyperConnection: HyperConnection
  public let selfAttention: Qwen4SparseAttention
  public let mlpHyperConnection: HyperConnection
  public let mlp: Qwen4SparseMoE

  public init(
    config: Qwen4Config,
    mtpConfig: Qwen4MTPConfig,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    moeOffloadContext: MoEOffloadContext? = nil
  ) throws {
    self.layerIndex = layerIndex
    let prefix = "mtp.layers.\(layerIndex)"

    self.attnHyperConnection = try HyperConnection(
      config: config,
      prefix: "\(prefix).attn_hyper_connection",
      useCombine: true,
      from: store,
      onto: backend
    )
    self.selfAttention = try Qwen4SparseAttention(
      config: config,
      layerIndex: layerIndex,
      from: store,
      onto: backend,
      prefix: "\(prefix).self_attn",
      ropeThetaOverride: mtpConfig.ropeTheta
    )
    self.mlpHyperConnection = try HyperConnection(
      config: config,
      prefix: "\(prefix).mlp_hyper_connection",
      useCombine: true,
      from: store,
      onto: backend
    )
    // OffloadManager の ExpertKey が本体層（0..<numHiddenLayers）と衝突しないよう層番号をオフセットする。
    self.mlp = try Qwen4SparseMoE(
      config: config,
      layerIndex: config.numHiddenLayers + layerIndex,
      from: store,
      onto: backend,
      offloadContext: moeOffloadContext,
      prefix: "\(prefix).mlp"
    )
  }
}
public struct Qwen4MTPModule: Sendable {
  public enum InputProjection: Sendable {
    case split(fcEmbedding: MatrixWeightView, fcHidden: MatrixWeightView)
    case fused(ehProj: MatrixWeightView)
  }

  public let config: Qwen4Config
  public let mtpConfig: Qwen4MTPConfig
  public let normWeightOffset: Float
  public let preFcNormEmbedding: TensorView
  public let preFcNormHidden: TensorView
  public let inputProjection: InputProjection
  public let layers: [Qwen4MTPLayer]
  public let finalMixer: HyperConnection

  public static func hasWeights(in store: any WeightStore) -> Bool {
    guard store.metadata(for: "mtp.pre_fc_norm_embedding.weight") != nil,
      store.metadata(for: "mtp.pre_fc_norm_hidden.weight") != nil
    else {
      return false
    }
    if store.metadata(for: "mtp.eh_proj.weight") != nil {
      return true
    }
    return store.metadata(for: "mtp.fc_embedding.weight") != nil
      && store.metadata(for: "mtp.fc_hidden.weight") != nil
  }

  public init(
    config: Qwen4Config,
    mtpConfig: Qwen4MTPConfig,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    moeOffloadContext: MoEOffloadContext? = nil
  ) throws {
    self.config = config
    self.mtpConfig = mtpConfig
    self.normWeightOffset = store.usesGGUFFoldedWeights ? 0.0 : 1.0

    self.preFcNormEmbedding = try WeightLoader.loadTensor(
      named: "mtp.pre_fc_norm_embedding.weight",
      expectedShape: [config.hiddenSize],
      from: store,
      onto: backend
    )
    self.preFcNormHidden = try WeightLoader.loadTensor(
      named: "mtp.pre_fc_norm_hidden.weight",
      expectedShape: [config.hyperConnectionWidth],
      from: store,
      onto: backend
    )
    if store.metadata(for: "mtp.eh_proj.weight") != nil {
      let ehProj = try WeightLoader.loadMatrix(
        named: "mtp.eh_proj.weight",
        outFeatures: config.hiddenSize,
        inFeatures: config.hiddenSize * 2,
        from: store,
        onto: backend
      )
      self.inputProjection = .fused(ehProj: ehProj)
    } else {
      let fcEmbedding = try WeightLoader.loadMatrix(
        named: "mtp.fc_embedding.weight",
        outFeatures: config.hiddenSize,
        inFeatures: config.hiddenSize,
        from: store,
        onto: backend
      )
      let fcHidden = try WeightLoader.loadMatrix(
        named: "mtp.fc_hidden.weight",
        outFeatures: config.hiddenSize,
        inFeatures: config.hiddenSize,
        from: store,
        onto: backend
      )
      self.inputProjection = .split(fcEmbedding: fcEmbedding, fcHidden: fcHidden)
    }

    var mtpLayers: [Qwen4MTPLayer] = []
    mtpLayers.reserveCapacity(mtpConfig.numHiddenLayers)
    for i in 0..<mtpConfig.numHiddenLayers {
      mtpLayers.append(
        try Qwen4MTPLayer(
          config: config,
          mtpConfig: mtpConfig,
          layerIndex: i,
          from: store,
          onto: backend,
          moeOffloadContext: moeOffloadContext
        )
      )
    }
    self.layers = mtpLayers

    self.finalMixer = try HyperConnection(
      config: config,
      prefix: "mtp.hyper_connection_mixer",
      useCombine: false,
      from: store,
      onto: backend
    )
  }

  public func makeCache(
    backend: (any ComputeBackend)? = nil,
    kvPrecision: KVStoragePrecision = .float32
  ) -> Qwen4MTPCache {
    var kvCaches: [Int: LayerKVCache] = [:]
    for layer in layers {
      kvCaches[layer.layerIndex] = LayerKVCache(
        numKVHeads: config.numKeyValueHeads,
        headDim: config.headDim,
        precision: kvPrecision,
        indexerKVHeads: layer.selfAttention.indexer?.numKVHeads,
        indexerHeadDim: layer.selfAttention.indexer?.headDim,
        indexerCompressRatio: layer.selfAttention.indexer?.compressRatio
      )
    }
    let deviceKV: AttentionDeviceKVBox? =
      if let backend, backend.capabilities.vramBytes > 0 {
        AttentionDeviceKVBox(
          backend: backend,
          storageDType: kvPrecision.deviceStorageDType(headDim: config.headDim)
        )
      } else {
        nil
      }
    return Qwen4MTPCache(kvCaches: kvCaches, attentionDeviceKV: deviceKV)
  }

  internal struct DeviceForwardOutput: Sendable {
    let logits: [Float]
    let greedyTokenIds: [Int]
    let topKResults: [TopKRowResult]
    let finalHyperView: TensorView?
  }

  // hyperHiddenStates: [seqLen * hcCount * hiddenSize]（メインモデルまたは前段 MTP の 4 ストリーム隠れ状態）
  // nextTokenIds: [seqLen]（各位置の次トークン ID）
  public func forward(
    hyperHiddenStates: [Float],
    nextTokenIds: [Int],
    embedTokens: TokenEmbeddingTable,
    lmHead: MatrixWeightView,
    cache: inout Qwen4MTPCache?,
    backend: any ComputeBackend,
    embedBackend: (any ComputeBackend)? = nil,
    skipLogits: Bool = false,
    captureFinalHyperHidden: Bool = true
  ) throws -> MTPForwardOutput {
    let seqLen = nextTokenIds.count
    let hcWidth = config.hyperConnectionWidth
    guard seqLen > 0, hyperHiddenStates.count == seqLen * hcWidth else {
      throw ModelError.invalidInputShape(
        component: "Qwen4MTPModule.forward",
        expected: "[\(seqLen), \(hcWidth)]",
        actual: "elements=\(hyperHiddenStates.count), tokens=\(seqLen)"
      )
    }
    let rawHidden = try backend.uploadFloat32(
      hyperHiddenStates,
      shape: try TensorShape([seqLen, hcWidth])
    )
    defer { backend.release(rawHidden.buffer) }

    let devOut = try forwardDevice(
      hyperHiddenView: rawHidden,
      nextTokenIds: nextTokenIds,
      embedTokens: embedTokens,
      lmHead: lmHead,
      cache: &cache,
      backend: backend,
      embedBackend: embedBackend,
      skipLogits: skipLogits,
      greedyArgmax: false,
      captureFinalHyperHidden: captureFinalHyperHidden
    )
    defer {
      if let v = devOut.finalHyperView {
        backend.release(v.buffer)
      }
    }
    let finalHyper =
      if let v = devOut.finalHyperView {
        try backend.downloadFloat32(v)
      } else {
        [Float]()
      }
    return MTPForwardOutput(logits: devOut.logits, finalHyperHidden: finalHyper)
  }

  // GPU 常駐 TensorView（byteOffset スライス対応）を直接受け取り、
  // greedyArgmax 時は GPU argmax（4 バイト/行）、topKRequest 指定時は 2 段階 GPU Top-K（168 バイト/行）
  // のみ返却して PCIe 往復と同期回数を最小化する。
  // captureFinalHyperHidden == true の場合、戻り値 finalHyperView の解放責務は呼び出し側にある。
  internal func forwardDevice(
    hyperHiddenView: TensorView,
    nextTokenIds: [Int],
    embedTokens: TokenEmbeddingTable,
    lmHead: MatrixWeightView,
    cache: inout Qwen4MTPCache?,
    backend: any ComputeBackend,
    embedBackend: (any ComputeBackend)? = nil,
    skipLogits: Bool = false,
    greedyArgmax: Bool = false,
    extractGreedyConfidence: Bool = false,
    topKRequest: SamplingParameters? = nil,
    penaltyConfig: LogitPenaltyConfig? = nil,
    penaltyTokenCounts: [Int: Int] = [:],
    captureFinalHyperHidden: Bool = true
  ) throws -> DeviceForwardOutput {
    let seqLen = nextTokenIds.count
    let hcWidth = config.hyperConnectionWidth
    guard seqLen > 0, hyperHiddenView.shape.dimensions == [seqLen, hcWidth] else {
      throw ModelError.invalidInputShape(
        component: "Qwen4MTPModule.forwardDevice",
        expected: "[\(seqLen), \(hcWidth)]",
        actual: "\(hyperHiddenView.shape)"
      )
    }

    let eps = Float(config.rmsNormEps)

    // 1. 次トークン埋め込みと 4 ストリーム隠れ状態を正規化
    let rawEmbed = try backend.allocateTensor(shape: try TensorShape([seqLen, config.hiddenSize]))
    defer { backend.release(rawEmbed.buffer) }
    try embedTokens.lookup(
      tokenIds: nextTokenIds,
      into: rawEmbed,
      backend: backend,
      sourceBackend: embedBackend
    )

    let normEmbed = try backend.allocateTensor(shape: rawEmbed.shape)
    defer { backend.release(normEmbed.buffer) }
    try backend.rmsNorm(
      input: rawEmbed,
      weight: preFcNormEmbedding,
      eps: eps,
      weightOffset: normWeightOffset,
      groupSize: nil,
      output: normEmbed
    )

    let hyperShape = try TensorShape([seqLen, hcWidth])
    let normHidden = try backend.allocateTensor(shape: hyperShape)
    defer { backend.release(normHidden.buffer) }
    try backend.rmsNorm(
      input: hyperHiddenView,
      weight: preFcNormHidden,
      eps: eps,
      weightOffset: normWeightOffset,
      groupSize: config.hiddenSize,
      output: normHidden
    )

    // 2. 融合入力の生成:
    //    split: fc_hidden(norm_h) + broadcast(fc_embedding(norm_e))
    //    fused: eh_proj([norm_e; norm_h_s]) を全ストリーム一括 GEMM
    var hiddenStates = try backend.allocateTensor(shape: hyperShape)
    var keepHiddenStates = false
    defer {
      if !keepHiddenStates {
        backend.release(hiddenStates.buffer)
      }
    }

    let streamBatchShape = try TensorShape([seqLen * config.hcCount, config.hiddenSize])
    switch inputProjection {
    case .split(let fcEmbedding, let fcHidden):
      let projEmbed = try backend.allocateTensor(shape: rawEmbed.shape)
      defer { backend.release(projEmbed.buffer) }
      try backend.linear(input: normEmbed, weight: fcEmbedding, output: projEmbed)

      let expandedEmbed = try HyperConnection.expandStreams(
        embeddings: projEmbed,
        hcCount: config.hcCount,
        backend: backend
      )
      defer { backend.release(expandedEmbed.buffer) }

      let normHiddenStreams = try TensorView(
        buffer: normHidden.buffer,
        shape: streamBatchShape,
        dtype: .float32
      )
      let projHiddenStreams = try backend.allocateTensor(shape: streamBatchShape)
      defer { backend.release(projHiddenStreams.buffer) }
      try backend.linear(input: normHiddenStreams, weight: fcHidden, output: projHiddenStreams)

      let projHiddenFlat = try TensorView(
        buffer: projHiddenStreams.buffer,
        shape: hyperShape,
        dtype: .float32
      )
      try backend.elementwiseAdd(lhs: projHiddenFlat, rhs: expandedEmbed, output: hiddenStates)

    case .fused(let ehProj):
      let concatShape = try TensorShape([seqLen * config.hcCount, config.hiddenSize * 2])
      let concatView = try backend.allocateTensor(shape: concatShape)
      defer { backend.release(concatView.buffer) }
      try backend.concatMTPEmbedHidden(
        normEmbed: normEmbed,
        normHidden: normHidden,
        hcCount: config.hcCount,
        embedFirst: true,
        output: concatView
      )
      let outStreams = try TensorView(
        buffer: hiddenStates.buffer,
        shape: streamBatchShape,
        dtype: .float32
      )
      try backend.linear(input: concatView, weight: ehProj, output: outStreams)
    }

    // 4. MTP デコーダ層（full_attention + Sparse MoE + Hyper-Connections）
    for layer in layers {
      let attnMix = try layer.attnHyperConnection.mix(
        hyperInput: hiddenStates,
        deferInjectActivation: true,
        backend: backend
      )
      defer {
        backend.release(attnMix.mixedInput.buffer)
        if let w = attnMix.injectionWeights { backend.release(w.buffer) }
      }

      var kvCache = cache?.kvCaches[layer.layerIndex]
      let attnOut = try layer.selfAttention.forward(
        hiddenStates: attnMix.mixedInput,
        cache: &kvCache,
        deviceKVBox: cache?.attentionDeviceKV,
        backend: backend
      )
      defer { backend.release(attnOut.buffer) }
      if let updated = kvCache {
        cache?.kvCaches[layer.layerIndex] = updated
      }

      guard let attnInject = attnMix.injectionWeights else {
        throw ModelError.invalidCacheState("Missing MTP attn injection weights.")
      }
      let afterAttn = try layer.attnHyperConnection.combine(
        hyperInput: hiddenStates,
        blockOutput: attnOut,
        injectionWeights: attnInject,
        isRawLogits: attnMix.injectionWeightsAreRawLogits,
        injectionWeightRowStride: attnMix.injectionWeightRowStride,
        backend: backend
      )
      backend.release(hiddenStates.buffer)
      hiddenStates = afterAttn

      let mlpMix = try layer.mlpHyperConnection.mix(
        hyperInput: hiddenStates,
        deferInjectActivation: true,
        backend: backend
      )
      defer {
        backend.release(mlpMix.mixedInput.buffer)
        if let w = mlpMix.injectionWeights { backend.release(w.buffer) }
      }

      let mlpOut = try layer.mlp.forward(hiddenStates: mlpMix.mixedInput, backend: backend)
      defer { backend.release(mlpOut.buffer) }

      guard let mlpInject = mlpMix.injectionWeights else {
        throw ModelError.invalidCacheState("Missing MTP mlp injection weights.")
      }
      let afterMLP = try layer.mlpHyperConnection.combine(
        hyperInput: hiddenStates,
        blockOutput: mlpOut,
        injectionWeights: mlpInject,
        isRawLogits: mlpMix.injectionWeightsAreRawLogits,
        injectionWeightRowStride: mlpMix.injectionWeightRowStride,
        backend: backend
      )
      backend.release(hiddenStates.buffer)
      hiddenStates = afterMLP
    }

    cache?.recordProcessed(tokens: seqLen)

    if skipLogits {
      if captureFinalHyperHidden {
        keepHiddenStates = true
        return DeviceForwardOutput(
          logits: [], greedyTokenIds: [], topKResults: [], finalHyperView: hiddenStates)
      }
      return DeviceForwardOutput(
        logits: [], greedyTokenIds: [], topKResults: [], finalHyperView: nil)
    }

    let finalMix = try finalMixer.mix(hyperInput: hiddenStates, backend: backend)
    defer { backend.release(finalMix.mixedInput.buffer) }

    let logitsView = try backend.allocateTensor(
      shape: try TensorShape([seqLen, config.vocabSize])
    )
    defer { backend.release(logitsView.buffer) }
    try backend.linear(input: finalMix.mixedInput, weight: lmHead, output: logitsView)

    if let pCfg = penaltyConfig, pCfg.isActive {
      let pairs = TokenSampler.buildPenaltyPairs(
        baseCounts: penaltyTokenCounts,
        vocabSize: config.vocabSize
      )
      if !pairs.tokenIds.isEmpty {
        try backend.applyLogitPenalties(
          logits: logitsView,
          tokenIds: pairs.tokenIds,
          tokenCounts: pairs.tokenCounts,
          rowAddedTokens: [],
          config: pCfg
        )
      }
    }

    if greedyArgmax {
      if extractGreedyConfidence {
        let rows = try backend.topKRows(logits: logitsView, k: 1, temperature: 1.0)
        let tokenIds = rows.map { $0.tokenIds.first ?? 0 }
        if captureFinalHyperHidden {
          keepHiddenStates = true
          return DeviceForwardOutput(
            logits: [], greedyTokenIds: tokenIds, topKResults: rows, finalHyperView: hiddenStates)
        }
        return DeviceForwardOutput(
          logits: [], greedyTokenIds: tokenIds, topKResults: rows, finalHyperView: nil)
      }
      let tokenIds = try backend.argmaxRows(logits: logitsView)
      if captureFinalHyperHidden {
        keepHiddenStates = true
        return DeviceForwardOutput(
          logits: [], greedyTokenIds: tokenIds, topKResults: [], finalHyperView: hiddenStates)
      }
      return DeviceForwardOutput(
        logits: [], greedyTokenIds: tokenIds, topKResults: [], finalHyperView: nil)
    }

    if let req = topKRequest, req.temperature > 0,
      let gpuK = Qwen4Model.gpuTopKExtractCount(for: req, vocabSize: config.vocabSize)
    {
      let rows = try backend.topKRows(logits: logitsView, k: gpuK, temperature: req.temperature)
      let needsFullFallback =
        req.topK == 0
        && rows.contains(where: { !TokenSampler.coversFilterBounds($0, parameters: req) })
      if !needsFullFallback {
        if captureFinalHyperHidden {
          keepHiddenStates = true
          return DeviceForwardOutput(
            logits: [], greedyTokenIds: [], topKResults: rows, finalHyperView: hiddenStates)
        }
        return DeviceForwardOutput(
          logits: [], greedyTokenIds: [], topKResults: rows, finalHyperView: nil)
      }
    }

    let logits = try backend.downloadFloat32(logitsView)
    if captureFinalHyperHidden {
      keepHiddenStates = true
      return DeviceForwardOutput(
        logits: logits, greedyTokenIds: [], topKResults: [], finalHyperView: hiddenStates)
    }
    return DeviceForwardOutput(
      logits: logits, greedyTokenIds: [], topKResults: [], finalHyperView: nil)
  }
}
