import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

// テスト用に Tiny Qwen4 の重みへ公式 mtp.* 全 31 テンソルを合成オーバーレイする WeightStore。
private final class MTPOverlayWeightStore: WeightStore {
  private let base: any WeightStore
  private let extraTensors: [String: (meta: TensorMetadata, data: Data)]
  private let aliases: [String: String]

  let tensorNames: [String]

  init(base: any WeightStore, config: Qwen4Config, useFusedEHProj: Bool = false) throws {
    self.base = base

    // Layer 3（full_attention + SparseMoE）および finalMixer の重みを mtp.layers.0.* として再利用する。
    let layer3 = "model.language_model.layers.3"
    let mtp0 = "mtp.layers.0"
    let suffixPairs: [(String, String)] = [
      (
        "\(mtp0).attn_hyper_connection.hc_norm.weight",
        "\(layer3).attn_hyper_connection.hc_norm.weight"
      ),
      (
        "\(mtp0).attn_hyper_connection.input_mix_weight_down.weight",
        "\(layer3).attn_hyper_connection.input_mix_weight_down.weight"
      ),
      (
        "\(mtp0).attn_hyper_connection.input_mix_weight_up.weight",
        "\(layer3).attn_hyper_connection.input_mix_weight_up.weight"
      ),
      (
        "\(mtp0).attn_hyper_connection.block_inject_weight.weight",
        "\(layer3).attn_hyper_connection.block_inject_weight.weight"
      ),
      ("\(mtp0).self_attn.q_proj.weight", "\(layer3).self_attn.q_proj.weight"),
      ("\(mtp0).self_attn.k_proj.weight", "\(layer3).self_attn.k_proj.weight"),
      ("\(mtp0).self_attn.v_proj.weight", "\(layer3).self_attn.v_proj.weight"),
      ("\(mtp0).self_attn.o_proj.weight", "\(layer3).self_attn.o_proj.weight"),
      ("\(mtp0).self_attn.q_norm.weight", "\(layer3).self_attn.q_norm.weight"),
      ("\(mtp0).self_attn.k_norm.weight", "\(layer3).self_attn.k_norm.weight"),
      (
        "\(mtp0).mlp_hyper_connection.hc_norm.weight",
        "\(layer3).mlp_hyper_connection.hc_norm.weight"
      ),
      (
        "\(mtp0).mlp_hyper_connection.input_mix_weight_down.weight",
        "\(layer3).mlp_hyper_connection.input_mix_weight_down.weight"
      ),
      (
        "\(mtp0).mlp_hyper_connection.input_mix_weight_up.weight",
        "\(layer3).mlp_hyper_connection.input_mix_weight_up.weight"
      ),
      (
        "\(mtp0).mlp_hyper_connection.block_inject_weight.weight",
        "\(layer3).mlp_hyper_connection.block_inject_weight.weight"
      ),
      ("\(mtp0).mlp.gate.weight", "\(layer3).mlp.gate.weight"),
      ("\(mtp0).mlp.experts.gate_up_proj", "\(layer3).mlp.experts.gate_up_proj"),
      ("\(mtp0).mlp.experts.down_proj", "\(layer3).mlp.experts.down_proj"),
      (
        "\(mtp0).mlp.shared_expert.gate_proj.weight", "\(layer3).mlp.shared_expert.gate_proj.weight"
      ),
      ("\(mtp0).mlp.shared_expert.up_proj.weight", "\(layer3).mlp.shared_expert.up_proj.weight"),
      (
        "\(mtp0).mlp.shared_expert.down_proj.weight", "\(layer3).mlp.shared_expert.down_proj.weight"
      ),
      ("\(mtp0).mlp.shared_expert_gate.weight", "\(layer3).mlp.shared_expert_gate.weight"),
      (
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight"
      ),
      (
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
      ),
      (
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
      ),
    ]
    self.aliases = Dictionary(uniqueKeysWithValues: suffixPairs)

    let h = config.hiddenSize
    let hcW = config.hyperConnectionWidth
    func makeFloatTensor(name: String, shape: [Int], values: [Float]) throws -> (
      TensorMetadata, Data
    ) {
      let data = values.withUnsafeBytes { Data($0) }
      let meta = TensorMetadata(
        name: name,
        shape: try TensorShape(shape),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: data.count
      )
      return (meta, data)
    }

    var eye = [Float](repeating: 0, count: h * h)
    for i in 0..<h {
      eye[i * h + i] = 0.5
    }

    var extras: [String: (TensorMetadata, Data)] = [:]
    extras["mtp.pre_fc_norm_embedding.weight"] = try makeFloatTensor(
      name: "mtp.pre_fc_norm_embedding.weight",
      shape: [h],
      values: [Float](repeating: 0, count: h)
    )
    extras["mtp.pre_fc_norm_hidden.weight"] = try makeFloatTensor(
      name: "mtp.pre_fc_norm_hidden.weight",
      shape: [hcW],
      values: [Float](repeating: 0, count: hcW)
    )
    if useFusedEHProj {
      var fused = [Float](repeating: 0, count: h * 2 * h)
      for r in 0..<h {
        fused[r * (2 * h) + r] = 0.5
        fused[r * (2 * h) + h + r] = 0.5
      }
      extras["mtp.eh_proj.weight"] = try makeFloatTensor(
        name: "mtp.eh_proj.weight",
        shape: [h, 2 * h],
        values: fused
      )
    } else {
      extras["mtp.fc_embedding.weight"] = try makeFloatTensor(
        name: "mtp.fc_embedding.weight",
        shape: [h, h],
        values: eye
      )
      extras["mtp.fc_hidden.weight"] = try makeFloatTensor(
        name: "mtp.fc_hidden.weight",
        shape: [h, h],
        values: eye
      )
    }
    self.extraTensors = extras
    self.tensorNames = (base.tensorNames + aliases.keys + extras.keys).sorted()
  }

  func metadata(for name: String) -> TensorMetadata? {
    if let extra = extraTensors[name] {
      return extra.meta
    }
    if let target = aliases[name], let baseMeta = base.metadata(for: target) {
      return TensorMetadata(
        name: name,
        shape: baseMeta.shape,
        quantFormat: baseMeta.quantFormat,
        byteOffset: baseMeta.byteOffset,
        byteLength: baseMeta.byteLength,
        shardName: baseMeta.shardName
      )
    }
    return base.metadata(for: name)
  }

  func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R {
    if let extra = extraTensors[name] {
      return try extra.data.withUnsafeBytes(body)
    }
    if let target = aliases[name] {
      return try base.withTensorBytes(for: target, body)
    }
    return try base.withTensorBytes(for: name, body)
  }
}

// テスト用に事前に指定したドラフト列（0件受理・部分受理・全受理）を順番に提案するドラフター。
private struct ScriptedDrafter: SpeculativeDrafter {
  let name: String = "ScriptedDrafter"
  let rounds: [[Int]]
  private var roundIndex = 0

  init(rounds: [[Int]]) {
    self.rounds = rounds
  }

  mutating func reset() {
    roundIndex = 0
  }

  mutating func warmUp(
    promptTokens: [Int],
    promptHyperHidden: [Float],
    model: Qwen4Model
  ) throws {}

  mutating func propose(
    currentToken: Int,
    currentHyperHidden: [Float],
    historyTokens: [Int],
    count: Int,
    parameters: SamplingParameters,
    generator: inout SeededGenerator,
    model: Qwen4Model
  ) throws -> [DraftStep] {
    guard roundIndex < rounds.count else { return [] }
    let tokens = Array(rounds[roundIndex].prefix(count))
    roundIndex += 1
    return tokens.map { DraftStep(tokenId: $0) }
  }

  mutating func commitAccepted(
    acceptedCount: Int,
    draftedCount: Int,
    finalAcceptedHidden: [Float]?,
    finalAcceptedToken: Int?,
    model: Qwen4Model
  ) throws {}
}

@Suite("Tier 1: MTP 投機的デコード・ハイブリッド状態巻き戻し・棄却サンプリング")
struct SpeculativeDecodingTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  private func loadTinyModel(
    withMTP: Bool,
    useFusedEHProj: Bool = false
  ) throws -> (Qwen4Model, Qwen4Config) {
    let dir = try tinyFixtureDirectory()
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let baseStore = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let store: any WeightStore =
      withMTP
      ? try MTPOverlayWeightStore(base: baseStore, config: config, useFusedEHProj: useFusedEHProj)
      : baseStore
    let model = try Qwen4Model(config: config, from: store, backend: CPUBackend())
    return (model, config)
  }

  @Test("LayerKVCache.truncate が正常切り詰めと範囲外エラーを正しく処理する")
  func kvCacheTruncateBoundaries() throws {
    var kv = LayerKVCache(numKVHeads: 2, headDim: 4)
    try kv.append(
      keys: (0..<24).map(Float.init),
      values: (100..<124).map(Float.init),
      tokenCount: 3
    )
    #expect(kv.seqLen == 3)

    try kv.truncate(to: 1)
    #expect(kv.seqLen == 1)
    #expect(kv.keys == [0, 1, 2, 3, 4, 5, 6, 7])
    #expect(kv.values == [100, 101, 102, 103, 104, 105, 106, 107])

    #expect(throws: ModelError.self) {
      try kv.truncate(to: 2)
    }
    #expect(throws: ModelError.self) {
      try kv.truncate(to: -1)
    }
  }

  @Test("SpeculativeVerifier が Greedy の 0 件・部分・全受理（ボーナストークン含む）を検証できる")
  func verifierGreedyCases() throws {
    let vocab = 4
    // target argmax: pos0 -> 1, pos1 -> 2, pos2 -> 3, pos3(bonus) -> 0
    let targetLogits: [Float] = [
      0, 5, 0, 0,
      0, 0, 5, 0,
      0, 0, 0, 5,
      5, 0, 0, 0,
    ]
    var rng = SeededGenerator(seed: 1)

    // 1. 全 3 件受理 + ボーナス 1 件 = 4 トークン
    let allAccept = try SpeculativeVerifier.verify(
      draftSteps: [DraftStep(tokenId: 1), DraftStep(tokenId: 2), DraftStep(tokenId: 3)],
      targetLogits: targetLogits,
      vocabSize: vocab,
      parameters: .greedy,
      generator: &rng
    )
    #expect(allAccept.acceptedDraftCount == 3)
    #expect(allAccept.emittedTokens == [1, 2, 3, 0])

    // 2. 1 件受理・2 件目で棄却 -> 補正トークン 2 を出力して終了
    let partialAccept = try SpeculativeVerifier.verify(
      draftSteps: [DraftStep(tokenId: 1), DraftStep(tokenId: 0), DraftStep(tokenId: 3)],
      targetLogits: targetLogits,
      vocabSize: vocab,
      parameters: .greedy,
      generator: &rng
    )
    #expect(partialAccept.acceptedDraftCount == 1)
    #expect(partialAccept.emittedTokens == [1, 2])

    // 3. 0 件受理 -> pos0 の補正トークン 1 のみ出力
    let zeroAccept = try SpeculativeVerifier.verify(
      draftSteps: [DraftStep(tokenId: 3), DraftStep(tokenId: 2), DraftStep(tokenId: 3)],
      targetLogits: targetLogits,
      vocabSize: vocab,
      parameters: .greedy,
      generator: &rng
    )
    #expect(zeroAccept.acceptedDraftCount == 0)
    #expect(zeroAccept.emittedTokens == [1])
  }

  @Test("SpeculativeVerifier の Leviathan 棄却サンプリングが p==q 全受理と残差補正を正しく行う")
  func verifierRejectionSampling() throws {
    let vocab = 4
    let params = SamplingParameters(temperature: 1.0, topK: 4, topP: 1.0, minP: 0.0, seed: 7)
    var rng = SeededGenerator(seed: 7)

    // 1. ドラフト分布 q がターゲット分布 p と完全一致 -> acceptProb = min(1, p/q) = 1.0 で必ず受理
    let logits: [Float] = [
      1.0, 2.0, 0.5, -1.0,
      0.0, 0.0, 3.0, 0.0,
    ]
    let p0 = try TokenSampler.filteredDistribution(
      logits: Array(logits[0..<4]),
      parameters: params
    )
    let matched = try SpeculativeVerifier.verify(
      draftSteps: [DraftStep(tokenId: 1, draftProbabilities: p0)],
      targetLogits: logits,
      vocabSize: vocab,
      parameters: params,
      generator: &rng
    )
    #expect(matched.acceptedDraftCount == 1)
    #expect(matched.emittedTokens.count == 2)
    #expect(matched.emittedTokens[0] == 1)

    // 2. ドラフトが p(token) == 0 相当（極めて小さい）の誤トークンを提案 -> 必ず棄却され残差から正トークンを補正
    let sharpTarget: [Float] = [
      -100, 100, -100, -100,
      0, 0, 0, 0,
    ]
    let badDraftProbs: [Float] = [1.0, 0.0, 0.0, 0.0]
    let rejected = try SpeculativeVerifier.verify(
      draftSteps: [DraftStep(tokenId: 0, draftProbabilities: badDraftProbs)],
      targetLogits: sharpTarget,
      vocabSize: vocab,
      parameters: params,
      generator: &rng
    )
    #expect(rejected.acceptedDraftCount == 0)
    #expect(rejected.emittedTokens == [1])
  }

  @Test("ハイブリッド状態巻き戻し（0/部分/全受理混在）で通常生成とトークン列・全キャッシュ状態が完全一致する")
  func hybridRollbackExactStateParity() throws {
    let (model, _) = try loadTinyModel(withMTP: false)
    let prompt = [1, 5, 12, 34]
    let maxNew = 8

    // 基準: 通常の 1 トークンずつ自己回帰生成（+ 最終キャッシュ状態取得）
    let baselineTokens = try model.generate(
      promptTokens: prompt,
      maxNewTokens: maxNew,
      parameters: .greedy
    )
    #expect(baselineTokens.count == maxNew)

    // 同じ系列を 1 トークンずつ進めて基準キャッシュ状態を構築（最後に出力されたトークンの直前まで）
    var baselineCache: Qwen4Cache? = model.makeCache()
    _ = try model.forward(inputIds: prompt, cache: &baselineCache)
    for idx in 0..<(maxNew - 1) {
      _ = try model.forward(inputIds: [baselineTokens[idx]], cache: &baselineCache)
    }

    // 0 件受理・1 件受理・全 2 件受理を意図的に混ぜたドラフトを投入する
    let wrongTok = (baselineTokens[1] + 1) % model.config.vocabSize
    let scripted = ScriptedDrafter(rounds: [
      // Round 1 (after baselineTokens[0]): 0 件受理（先頭から不一致）-> 2 トークン分を巻き戻す
      [wrongTok, wrongTok],
      // Round 2 (after baselineTokens[1]): 1 件受理 + 2 件目棄却 -> 1 トークン分を巻き戻す
      [baselineTokens[2], (baselineTokens[3] + 1) % model.config.vocabSize],
      // Round 3 (after baselineTokens[3]): 全 2 件受理 + ボーナス 1 件
      [baselineTokens[4], baselineTokens[5]],
      // Round 4 (after baselineTokens[6]): 残り 1 トークン
      [],
    ])

    var specCache: Qwen4Cache? = nil
    let result = try model.generateSpeculative(
      promptTokens: prompt,
      maxNewTokens: maxNew,
      parameters: .greedy,
      speculativeConfig: SpeculativeConfig(draftTokens: 2),
      drafter: scripted,
      finalCache: &specCache
    )

    // 1. 生成トークン列の 100% 完全一致
    #expect(result.tokens == baselineTokens)
    #expect(result.metrics.acceptedTokens == 3)
    #expect(result.metrics.draftedTokens == 6)

    // 2. 全ハイブリッドキャッシュ（KV + 3 層の GatedDeltaNet SSM + Layer 1 PLE）の完全一致
    let refCache = try #require(baselineCache)
    let actualCache = try #require(specCache)
    #expect(actualCache.processedTokens == refCache.processedTokens)

    for (layerIdx, refKV) in refCache.kvCaches {
      let actKV = try #require(actualCache.kvCaches[layerIdx])
      #expect(actKV.seqLen == refKV.seqLen)
      #expect(GoldenParity.compare(actKV.keys, refKV.keys).maxAbsError < 1e-4)
      #expect(GoldenParity.compare(actKV.values, refKV.values).maxAbsError < 1e-4)
    }
    for (layerIdx, refDelta) in refCache.deltaNetStates {
      let actDelta = try #require(actualCache.deltaNetStates[layerIdx])
      #expect(GoldenParity.compare(actDelta.convHistory, refDelta.convHistory).maxAbsError < 1e-4)
      #expect(
        GoldenParity.compare(actDelta.recurrentState, refDelta.recurrentState).maxAbsError < 1e-4
      )
    }
    for (layerIdx, refPLE) in refCache.pleStates {
      let actPLE = try #require(actualCache.pleStates[layerIdx])
      #expect(actPLE.previousTokens == refPLE.previousTokens)
      #expect(GoldenParity.compare(actPLE.convHistory, refPLE.convHistory).maxAbsError < 1e-4)
    }
  }

  @Test("Qwen4MTPModule の 31 テンソル読込と投機的デコード（draftTokens=1,2,3）が通常生成と完全一致する")
  func mtpModuleEndToEndParity() throws {
    let (model, _) = try loadTinyModel(withMTP: true)
    #expect(model.mtp != nil)

    let prompt = [1, 5, 12, 34]
    let baseline = try model.generate(
      promptTokens: prompt,
      maxNewTokens: 7,
      parameters: .greedy
    )

    for k in [1, 2, 3] {
      let result = try model.generateSpeculative(
        promptTokens: prompt,
        maxNewTokens: 7,
        parameters: .greedy,
        speculativeConfig: SpeculativeConfig(draftTokens: k)
      )
      #expect(result.tokens == baseline)
      #expect(result.metrics.drafterName == "Qwen4MTP")
      #expect(result.metrics.draftedTokens > 0)
      #expect(result.metrics.totalGeneratedTokens == 7)
    }

    // Temperature > 0 の確率的投機デコードも破綻なく動作する
    let stochastic = try model.generateSpeculative(
      promptTokens: prompt,
      maxNewTokens: 5,
      parameters: SamplingParameters(temperature: 0.8, topK: 16, topP: 0.9, seed: 99),
      speculativeConfig: SpeculativeConfig(draftTokens: 2)
    )
    #expect(stochastic.tokens.count == 5)
    #expect(stochastic.metrics.drafterName == "Qwen4MTP")
  }

  @Test("NGramPromptDrafter フォールバックが MTP 非搭載モデルで動作し Greedy 出力が完全一致する")
  func ngramFallbackParity() throws {
    let (model, _) = try loadTinyModel(withMTP: false)
    #expect(model.mtp == nil)

    // 反復パターンを含むプロンプトで N-gram 先読みが発火するケース
    let prompt = [1, 5, 12, 34, 1, 5, 12]
    let baseline = try model.generate(
      promptTokens: prompt,
      maxNewTokens: 6,
      parameters: .greedy
    )
    let result = try model.generateSpeculative(
      promptTokens: prompt,
      maxNewTokens: 6,
      parameters: .greedy,
      speculativeConfig: SpeculativeConfig(draftTokens: 2)
    )
    #expect(result.tokens == baseline)
    #expect(result.metrics.drafterName == "NGramPromptFallback")
  }

  @Test("GGUF 融合 eh_proj 形式の MTP が分離 fc_embedding + fc_hidden と数値・出力完全一致する")
  func fusedEHProjMatchesSplitProjection() throws {
    let (splitModel, config) = try loadTinyModel(withMTP: true, useFusedEHProj: false)
    let (fusedModel, _) = try loadTinyModel(withMTP: true, useFusedEHProj: true)
    let splitMTP = try #require(splitModel.mtp)
    let fusedMTP = try #require(fusedModel.mtp)

    let prompt = [1, 5, 12, 34]
    var splitCache: Qwen4MTPCache? = splitMTP.makeCache()
    var fusedCache: Qwen4MTPCache? = fusedMTP.makeCache()
    let dummyHidden: [Float] = (0..<(prompt.count * config.hyperConnectionWidth)).map {
      sin(Float($0) * 0.13)
    }

    let splitOut = try splitMTP.forward(
      hyperHiddenStates: dummyHidden,
      nextTokenIds: prompt,
      embedTokens: splitModel.embedTokens,
      lmHead: splitModel.lmHead,
      cache: &splitCache,
      backend: splitModel.backend
    )
    let fusedOut = try fusedMTP.forward(
      hyperHiddenStates: dummyHidden,
      nextTokenIds: prompt,
      embedTokens: fusedModel.embedTokens,
      lmHead: fusedModel.lmHead,
      cache: &fusedCache,
      backend: fusedModel.backend
    )

    #expect(splitOut.logits.count == fusedOut.logits.count)
    var maxDiff: Float = 0
    for i in 0..<splitOut.logits.count {
      maxDiff = max(maxDiff, abs(splitOut.logits[i] - fusedOut.logits[i]))
    }
    #expect(maxDiff < 1e-4)

    let baseline = try fusedModel.generate(
      promptTokens: prompt, maxNewTokens: 6, parameters: .greedy)
    let specResult = try fusedModel.generateSpeculative(
      promptTokens: prompt,
      maxNewTokens: 6,
      parameters: .greedy,
      speculativeConfig: SpeculativeConfig(draftTokens: 2)
    )
    #expect(specResult.tokens == baseline)
    #expect(specResult.metrics.drafterName == "Qwen4MTP")
  }

  @Test("連続層分割した 2 バックエンド構成でも MTP が最終ステージ側で動作し単一バックエンドと一致する")
  func multiStagePipelineMTPParity() throws {
    let dir = try tinyFixtureDirectory()
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let baseStore = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let store = try MTPOverlayWeightStore(base: baseStore, config: config, useFusedEHProj: false)

    let single = try Qwen4Model(config: config, from: store, backend: CPUBackend())
    let stage0 = CPUBackend(deviceName: "Stage0")
    let stage1 = CPUBackend(deviceName: "Stage1")
    let pipeline = try Qwen4Model(
      config: config,
      from: store,
      backend: stage0,
      layerBackends: [2: stage1, 3: stage1]
    )
    let isStage1Output = (pipeline.outputBackend as AnyObject) === (stage1 as AnyObject)
    #expect(isStage1Output)
    #expect(pipeline.mtp != nil)

    let prompt = [1, 5, 12, 34]
    let baseline = try single.generate(
      promptTokens: prompt,
      maxNewTokens: 8,
      parameters: .greedy
    )
    let specResult = try pipeline.generateSpeculative(
      promptTokens: prompt,
      maxNewTokens: 8,
      parameters: .greedy,
      speculativeConfig: SpeculativeConfig(draftTokens: 2)
    )
    #expect(specResult.tokens == baseline)
    #expect(specResult.metrics.drafterName == "Qwen4MTP")
  }
}
