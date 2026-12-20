import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

// MTP（Multi-Token Prediction）ドラフター層専用の KV キャッシュ。
// 投機的デコードでドラフトが棄却されたときは truncate(to:) で正確に巻き戻す。
public struct Qwen4MTPCache: Sendable {
  public var kvCaches: [Int: LayerKVCache]
  public private(set) var processedTokens: Int

  public init(kvCaches: [Int: LayerKVCache]) {
    self.kvCaches = kvCaches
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
      try kvCaches[key]?.truncate(to: newLength)
    }
    processedTokens = newLength
  }

  public mutating func reset() {
    for key in kvCaches.keys {
      kvCaches[key]?.reset()
    }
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

// Qwen4 公式 MTP 層（mtp.layers.0.*: full_attention + Sparse MoE + Hyper-Connections）。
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
    self.mlp = try Qwen4SparseMoE(
      config: config,
      layerIndex: layerIndex,
      from: store,
      onto: backend,
      offloadContext: moeOffloadContext,
      prefix: "\(prefix).mlp"
    )
  }
}

// Qwen4 公式 MTP（Multi-Token Prediction）モジュール。
// 実テンソル（Qwen/Qwen4-35B-A3B の mtp.* 全 31 テンソル）に準拠し、
// メインモデルの 4 ストリーム隠れ状態 h_t と次トークン埋め込み e_{t+1} を
// pre_fc_norm_{hidden, embedding} + fc_{hidden, embedding} で融合して先読みロジットを算出する。
public struct Qwen4MTPModule: Sendable {
  public let config: Qwen4Config
  public let mtpConfig: Qwen4MTPConfig
  public let preFcNormEmbedding: TensorView
  public let preFcNormHidden: TensorView
  public let fcEmbedding: MatrixWeightView
  public let fcHidden: MatrixWeightView
  public let layers: [Qwen4MTPLayer]
  public let finalMixer: HyperConnection

  public static func hasWeights(in store: any WeightStore) -> Bool {
    store.metadata(for: "mtp.fc_embedding.weight") != nil
      && store.metadata(for: "mtp.fc_hidden.weight") != nil
      && store.metadata(for: "mtp.pre_fc_norm_embedding.weight") != nil
      && store.metadata(for: "mtp.pre_fc_norm_hidden.weight") != nil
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
    self.fcEmbedding = try WeightLoader.loadMatrix(
      named: "mtp.fc_embedding.weight",
      outFeatures: config.hiddenSize,
      inFeatures: config.hiddenSize,
      from: store,
      onto: backend
    )
    self.fcHidden = try WeightLoader.loadMatrix(
      named: "mtp.fc_hidden.weight",
      outFeatures: config.hiddenSize,
      inFeatures: config.hiddenSize,
      from: store,
      onto: backend
    )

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

  public func makeCache() -> Qwen4MTPCache {
    var kvCaches: [Int: LayerKVCache] = [:]
    for layer in layers {
      kvCaches[layer.layerIndex] = LayerKVCache(
        numKVHeads: config.numKeyValueHeads,
        headDim: config.headDim
      )
    }
    return Qwen4MTPCache(kvCaches: kvCaches)
  }

  // hyperHiddenStates: [seqLen * hcCount * hiddenSize]（メインモデルまたは前段 MTP の 4 ストリーム隠れ状態）
  // nextTokenIds: [seqLen]（各位置の次トークン ID）
  public func forward(
    hyperHiddenStates: [Float],
    nextTokenIds: [Int],
    embedTokens: TokenEmbeddingTable,
    lmHead: MatrixWeightView,
    cache: inout Qwen4MTPCache?,
    backend: any ComputeBackend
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

    let eps = Float(config.rmsNormEps)

    // 1. 次トークン埋め込みを正規化 + fc_embedding 射影 -> 4 ストリームへブロードキャスト展開
    let rawEmbed = try backend.allocateTensor(shape: try TensorShape([seqLen, config.hiddenSize]))
    defer { backend.release(rawEmbed.buffer) }
    try embedTokens.lookup(tokenIds: nextTokenIds, into: rawEmbed, backend: backend)

    let normEmbed = try backend.allocateTensor(shape: rawEmbed.shape)
    defer { backend.release(normEmbed.buffer) }
    try backend.rmsNorm(
      input: rawEmbed,
      weight: preFcNormEmbedding,
      eps: eps,
      weightOffset: 1.0,
      groupSize: nil,
      output: normEmbed
    )

    let projEmbed = try backend.allocateTensor(shape: rawEmbed.shape)
    defer { backend.release(projEmbed.buffer) }
    try backend.linear(input: normEmbed, weight: fcEmbedding, output: projEmbed)

    let expandedEmbed = try HyperConnection.expandStreams(
      embeddings: projEmbed,
      hcCount: config.hcCount,
      backend: backend
    )
    defer { backend.release(expandedEmbed.buffer) }

    // 2. 4 ストリーム隠れ状態をストリーム別に正規化 + fc_hidden 射影
    let hyperShape = try TensorShape([seqLen, hcWidth])
    let rawHidden = try backend.uploadFloat32(hyperHiddenStates, shape: hyperShape)
    defer { backend.release(rawHidden.buffer) }

    let normHidden = try backend.allocateTensor(shape: hyperShape)
    defer { backend.release(normHidden.buffer) }
    try backend.rmsNorm(
      input: rawHidden,
      weight: preFcNormHidden,
      eps: eps,
      weightOffset: 1.0,
      groupSize: config.hiddenSize,
      output: normHidden
    )

    let streamBatchShape = try TensorShape([seqLen * config.hcCount, config.hiddenSize])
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

    // 3. 融合入力: hidden = fc_hidden(norm_h) + broadcast(fc_embedding(norm_e))
    var hiddenStates = try backend.allocateTensor(shape: hyperShape)
    defer { backend.release(hiddenStates.buffer) }
    try backend.elementwiseAdd(lhs: projHiddenFlat, rhs: expandedEmbed, output: hiddenStates)

    // 4. MTP デコーダ層（full_attention + Sparse MoE + Hyper-Connections）
    for layer in layers {
      let attnMix = try layer.attnHyperConnection.mix(hyperInput: hiddenStates, backend: backend)
      defer {
        backend.release(attnMix.mixedInput.buffer)
        if let w = attnMix.injectionWeights { backend.release(w.buffer) }
      }

      var kvCache = cache?.kvCaches[layer.layerIndex]
      let attnOut = try layer.selfAttention.forward(
        hiddenStates: attnMix.mixedInput,
        cache: &kvCache,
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
        backend: backend
      )
      backend.release(hiddenStates.buffer)
      hiddenStates = afterAttn

      let mlpMix = try layer.mlpHyperConnection.mix(hyperInput: hiddenStates, backend: backend)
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
        backend: backend
      )
      backend.release(hiddenStates.buffer)
      hiddenStates = afterMLP
    }

    cache?.recordProcessed(tokens: seqLen)

    // 2 トークン先以降の連続ドラフトのため、mixer 前の 4 ストリーム状態を返す
    let finalHyper = try backend.downloadFloat32(hiddenStates)

    let finalMix = try finalMixer.mix(hyperInput: hiddenStates, backend: backend)
    defer { backend.release(finalMix.mixedInput.buffer) }

    let logitsView = try backend.allocateTensor(
      shape: try TensorShape([seqLen, config.vocabSize])
    )
    defer { backend.release(logitsView.buffer) }
    try backend.linear(input: finalMix.mixedInput, weight: lmHead, output: logitsView)

    let logits = try backend.downloadFloat32(logitsView)
    return MTPForwardOutput(logits: logits, finalHyperHidden: finalHyper)
  }
}
