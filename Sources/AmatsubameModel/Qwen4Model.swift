import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

public enum Qwen4AttentionBlock: Sendable {
  case linear(Qwen4GatedDeltaNet)
  case full(Qwen4SparseAttention)
}

public struct Qwen4DecoderLayer: Sendable {
  public let layerIndex: Int
  public let ple: Qwen4PLELayer?
  public let attnHyperConnection: HyperConnection
  public let attention: Qwen4AttentionBlock
  public let mlpHyperConnection: HyperConnection
  public let mlp: Qwen4SparseMoE

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    moeOffloadContext: MoEOffloadContext? = nil
  ) throws {
    self.layerIndex = layerIndex
    let prefix = "model.language_model.layers.\(layerIndex)"

    if config.zeroBasedPLELayerIndices.contains(layerIndex) {
      self.ple = try Qwen4PLELayer(
        config: config,
        layerIndex: layerIndex,
        from: store,
        onto: backend
      )
    } else {
      self.ple = nil
    }

    self.attnHyperConnection = try HyperConnection(
      config: config,
      prefix: "\(prefix).attn_hyper_connection",
      useCombine: true,
      from: store,
      onto: backend
    )

    switch config.layerTypes[layerIndex] {
    case .linearAttention:
      self.attention = .linear(
        try Qwen4GatedDeltaNet(
          config: config,
          layerIndex: layerIndex,
          from: store,
          onto: backend
        )
      )
    case .fullAttention:
      self.attention = .full(
        try Qwen4SparseAttention(
          config: config,
          layerIndex: layerIndex,
          from: store,
          onto: backend
        )
      )
    }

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
      offloadContext: moeOffloadContext
    )
  }
}

// Qwen4 テキスト推論デコーダ全体（Embed -> N 層 -> HyperConnectionMixer -> LM Head）。
public struct Qwen4Model: Sendable {
  public let config: Qwen4Config
  public let backend: any ComputeBackend
  public let embedTokens: TensorView
  public let layers: [Qwen4DecoderLayer]
  public let finalMixer: HyperConnection
  public let lmHead: MatrixWeightView

  public init(
    config: Qwen4Config,
    from store: any WeightStore,
    backend: any ComputeBackend,
    moeOffloadContext: MoEOffloadContext? = nil
  ) throws {
    try config.validate()
    self.config = config
    self.backend = backend

    self.embedTokens = try WeightLoader.loadTensor(
      named: "model.language_model.embed_tokens.weight",
      expectedShape: [config.vocabSize, config.hiddenSize],
      from: store,
      onto: backend
    )

    var loadedLayers: [Qwen4DecoderLayer] = []
    loadedLayers.reserveCapacity(config.numHiddenLayers)
    for layerIndex in 0..<config.numHiddenLayers {
      loadedLayers.append(
        try Qwen4DecoderLayer(
          config: config,
          layerIndex: layerIndex,
          from: store,
          onto: backend,
          moeOffloadContext: moeOffloadContext
        )
      )
    }
    self.layers = loadedLayers

    self.finalMixer = try HyperConnection(
      config: config,
      prefix: "model.language_model.hyper_connection_mixer",
      useCombine: false,
      from: store,
      onto: backend
    )

    self.lmHead = try WeightLoader.loadMatrix(
      named: "lm_head.weight",
      outFeatures: config.vocabSize,
      inFeatures: config.hiddenSize,
      from: store,
      onto: backend
    )
  }

  public func makeCache() -> Qwen4Cache {
    var kvCaches: [Int: LayerKVCache] = [:]
    var deltaStates: [Int: GatedDeltaNetState] = [:]
    var pleStates: [Int: PLEState] = [:]

    for layer in layers {
      switch layer.attention {
      case .full:
        kvCaches[layer.layerIndex] = LayerKVCache(
          numKVHeads: config.numKeyValueHeads,
          headDim: config.headDim
        )
      case .linear(let deltaNet):
        deltaStates[layer.layerIndex] = deltaNet.makeInitialState()
      }
      if let ple = layer.ple {
        pleStates[layer.layerIndex] = ple.makeInitialState()
      }
    }

    return Qwen4Cache(
      kvCaches: kvCaches,
      deltaNetStates: deltaStates,
      pleStates: pleStates
    )
  }

  // 全トークン位置のロジット [inputIds.count * vocabSize] を返す。
  public func forward(
    inputIds: [Int],
    cache: inout Qwen4Cache?
  ) throws -> [Float] {
    guard !inputIds.isEmpty else {
      throw ModelError.invalidInputShape(
        component: "Qwen4Model.forward",
        expected: "non-empty inputIds",
        actual: "[]"
      )
    }
    let seqLen = inputIds.count

    // 1. Token Embedding + Hyper-Connections 4 ストリーム展開
    let embeds = try backend.allocateTensor(
      shape: try TensorShape([seqLen, config.hiddenSize])
    )
    defer { backend.release(embeds.buffer) }
    try backend.embeddingLookup(table: embedTokens, tokenIds: inputIds, output: embeds)

    var hiddenStates = try HyperConnection.expandStreams(
      embeddings: embeds,
      hcCount: config.hcCount,
      backend: backend
    )
    defer { backend.release(hiddenStates.buffer) }

    // 2. N 層デコーダループ
    for layer in layers {
      if let ple = layer.ple {
        var pleState = cache?.pleStates[layer.layerIndex]
        let pleOut = try ple.forward(
          hiddenStates: hiddenStates,
          inputIds: inputIds,
          state: &pleState,
          backend: backend
        )
        defer { backend.release(pleOut.buffer) }
        if let updated = pleState {
          cache?.pleStates[layer.layerIndex] = updated
        }

        let nextHidden = try backend.allocateTensor(shape: hiddenStates.shape)
        try backend.elementwiseAdd(lhs: hiddenStates, rhs: pleOut, output: nextHidden)
        backend.release(hiddenStates.buffer)
        hiddenStates = nextHidden
      }

      // Attention サブブロック
      let attnMix = try layer.attnHyperConnection.mix(
        hyperInput: hiddenStates,
        backend: backend
      )
      defer {
        backend.release(attnMix.mixedInput.buffer)
        if let w = attnMix.injectionWeights { backend.release(w.buffer) }
      }

      let attnOut: TensorView
      switch layer.attention {
      case .linear(let deltaNet):
        var deltaState = cache?.deltaNetStates[layer.layerIndex]
        attnOut = try deltaNet.forward(
          hiddenStates: attnMix.mixedInput,
          state: &deltaState,
          backend: backend
        )
        if let updated = deltaState {
          cache?.deltaNetStates[layer.layerIndex] = updated
        }
      case .full(let sparseAttn):
        var kvCache = cache?.kvCaches[layer.layerIndex]
        attnOut = try sparseAttn.forward(
          hiddenStates: attnMix.mixedInput,
          cache: &kvCache,
          backend: backend
        )
        if let updated = kvCache {
          cache?.kvCaches[layer.layerIndex] = updated
        }
      }
      defer { backend.release(attnOut.buffer) }

      guard let attnInject = attnMix.injectionWeights else {
        throw ModelError.invalidCacheState("Missing attn injection weights.")
      }
      let afterAttn = try layer.attnHyperConnection.combine(
        hyperInput: hiddenStates,
        blockOutput: attnOut,
        injectionWeights: attnInject,
        backend: backend
      )
      backend.release(hiddenStates.buffer)
      hiddenStates = afterAttn

      // MoE サブブロック
      let mlpMix = try layer.mlpHyperConnection.mix(
        hyperInput: hiddenStates,
        backend: backend
      )
      defer {
        backend.release(mlpMix.mixedInput.buffer)
        if let w = mlpMix.injectionWeights { backend.release(w.buffer) }
      }

      let mlpOut = try layer.mlp.forward(
        hiddenStates: mlpMix.mixedInput,
        backend: backend
      )
      defer { backend.release(mlpOut.buffer) }

      guard let mlpInject = mlpMix.injectionWeights else {
        throw ModelError.invalidCacheState("Missing mlp injection weights.")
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

    // 3. 最終 Hyper-Connection 集約 -> LM Head
    let finalMix = try finalMixer.mix(hyperInput: hiddenStates, backend: backend)
    defer { backend.release(finalMix.mixedInput.buffer) }

    let logitsView = try backend.allocateTensor(
      shape: try TensorShape([seqLen, config.vocabSize])
    )
    defer { backend.release(logitsView.buffer) }
    try backend.linear(input: finalMix.mixedInput, weight: lmHead, output: logitsView)

    return try backend.downloadFloat32(logitsView)
  }

  public func forwardLastTokenLogits(
    inputIds: [Int],
    cache: inout Qwen4Cache?
  ) throws -> [Float] {
    let allLogits = try forward(inputIds: inputIds, cache: &cache)
    let lastStart = (inputIds.count - 1) * config.vocabSize
    return Array(allLogits[lastStart..<(lastStart + config.vocabSize)])
  }

  // Prefill -> Decode の自己回帰生成ループ。生成した新規トークン ID 列を返す。
  public func generate(
    promptTokens: [Int],
    maxNewTokens: Int,
    parameters: SamplingParameters = .greedy,
    stopTokenIds: Set<Int> = [],
    onToken: ((Int) -> Void)? = nil
  ) throws -> [Int] {
    guard maxNewTokens > 0 else { return [] }
    try parameters.validate()

    var cache: Qwen4Cache? = makeCache()
    var generator = SeededGenerator(seed: parameters.seed)
    var generated: [Int] = []
    generated.reserveCapacity(maxNewTokens)

    // Prefill フェーズ
    var logits = try forwardLastTokenLogits(inputIds: promptTokens, cache: &cache)

    // Decode フェーズ
    for step in 0..<maxNewTokens {
      let nextToken = try TokenSampler.sample(
        logits: logits,
        parameters: parameters,
        generator: &generator
      )
      generated.append(nextToken)
      onToken?(nextToken)

      if stopTokenIds.contains(nextToken) || step + 1 == maxNewTokens {
        break
      }
      logits = try forwardLastTokenLogits(inputIds: [nextToken], cache: &cache)
    }

    return generated
  }
}
