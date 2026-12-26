import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

private final class AdaptiveTestMTPOverlayStore: WeightStore, @unchecked Sendable {
  let base: any WeightStore
  let aliases: [String: String]
  let extras: [String: (TensorMetadata, Data)]
  let tensorNames: [String]

  init(base: any WeightStore, config: Qwen4Config, mismatchMTPWeights: Bool = false) throws {
    self.base = base
    let l3 = "model.language_model.layers.3"
    let m0 = "mtp.layers.0"
    let fm = "model.language_model.hyper_connection_mixer"
    let mfm = "mtp.hyper_connection_mixer"
    let suffixes = [
      "attn_hyper_connection.hc_norm.weight",
      "attn_hyper_connection.input_mix_weight_down.weight",
      "attn_hyper_connection.input_mix_weight_up.weight",
      "attn_hyper_connection.block_inject_weight.weight",
      "self_attn.q_proj.weight",
      "self_attn.k_proj.weight",
      "self_attn.v_proj.weight",
      "self_attn.o_proj.weight",
      "self_attn.q_norm.weight",
      "self_attn.k_norm.weight",
      "mlp_hyper_connection.hc_norm.weight",
      "mlp_hyper_connection.input_mix_weight_down.weight",
      "mlp_hyper_connection.input_mix_weight_up.weight",
      "mlp_hyper_connection.block_inject_weight.weight",
      "mlp.gate.weight",
      "mlp.experts.gate_up_proj",
      "mlp.experts.down_proj",
      "mlp.shared_expert.gate_proj.weight",
      "mlp.shared_expert.up_proj.weight",
      "mlp.shared_expert.down_proj.weight",
      "mlp.shared_expert_gate.weight",
    ]
    var a: [String: String] = [:]
    for s in suffixes { a["\(m0).\(s)"] = "\(l3).\(s)" }
    for s in [
      "hc_norm.weight",
      "input_mix_weight_down.weight",
      "input_mix_weight_up.weight",
    ] {
      a["\(mfm).\(s)"] = "\(fm).\(s)"
    }
    self.aliases = a

    func f32Data(_ vals: [Float]) -> Data { vals.withUnsafeBytes { Data($0) } }
    let h = config.hiddenSize
    let hcW = config.hyperConnectionWidth
    var ex: [String: (TensorMetadata, Data)] = [:]
    ex["mtp.pre_fc_norm_embedding.weight"] = (
      TensorMetadata(
        name: "mtp.pre_fc_norm_embedding.weight",
        shape: try TensorShape([h]),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: h * 4
      ),
      f32Data([Float](repeating: 0, count: h))
    )
    ex["mtp.pre_fc_norm_hidden.weight"] = (
      TensorMetadata(
        name: "mtp.pre_fc_norm_hidden.weight",
        shape: try TensorShape([hcW]),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: hcW * 4
      ),
      f32Data([Float](repeating: 0, count: hcW))
    )
    var eh = [Float](repeating: 0, count: h * h * 2)
    let sign: Float = mismatchMTPWeights ? -2.5 : 0.5
    for r in 0..<h {
      eh[r * (h * 2) + r] = sign
      eh[r * (h * 2) + h + r] = sign
    }
    ex["mtp.eh_proj.weight"] = (
      TensorMetadata(
        name: "mtp.eh_proj.weight",
        shape: try TensorShape([h, h * 2]),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: eh.count * 4
      ),
      f32Data(eh)
    )
    self.extras = ex
    self.tensorNames = Array(Set(base.tensorNames + a.keys + ex.keys)).sorted()
  }

  func metadata(for name: String) -> TensorMetadata? {
    if let e = extras[name] { return e.0 }
    if let src = aliases[name] { return base.metadata(for: src) }
    return base.metadata(for: name)
  }

  func withTensorBytes<R>(for name: String, _ body: (UnsafeRawBufferPointer) throws -> R) throws
    -> R
  {
    if let e = extras[name] { return try e.1.withUnsafeBytes(body) }
    if let src = aliases[name] { return try base.withTensorBytes(for: src, body) }
    return try base.withTensorBytes(for: name, body)
  }
}

@Suite("Phase 16-2: Adaptive MTP Draft Length Controller & Confidence Early-Stopping")
struct Phase16AdaptiveDraftTests {
  private func tinyFixtureDir() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .appendingPathComponent("Fixtures")
      .appendingPathComponent("tiny-qwen4")
  }

  private func loadTinyMTPModel(mismatchMTPWeights: Bool = false) throws -> Qwen4Model {
    let dir = tinyFixtureDir()
    var rawCfg = try String(
      contentsOf: dir.appendingPathComponent("config.json"),
      encoding: .utf8
    )
    rawCfg = rawCfg.replacingOccurrences(
      of: "\"eos_token_id\": 2,",
      with: "\"eos_token_id\": null,"
    )
    let cfg = try Qwen4Config.decode(from: Data(rawCfg.utf8))
    let base = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))
    let store = try AdaptiveTestMTPOverlayStore(
      base: base,
      config: cfg,
      mismatchMTPWeights: mismatchMTPWeights
    )
    return try Qwen4Model(config: cfg, from: store, backend: CPUBackend())
  }

  @Test(
    "AdaptiveDraftController steps down to K=0 on consecutive rejections, probes periodically, ramps up on full accepts, and wakes up on </think>"
  )
  func adaptiveControllerTransitionsAndWakeup() throws {
    #expect(throws: ModelError.self) {
      try SpeculativeConfig(draftTokens: 3, adaptiveDraft: true, minimumContinueConfidence: -0.1)
        .validate()
    }
    #expect(throws: ModelError.self) {
      try SpeculativeConfig(draftTokens: 3, adaptiveDraft: true, minimumContinueConfidence: 1.1)
        .validate()
    }

    let thinkCloseId = 248069
    var ctrl = AdaptiveDraftController(
      smoothingFactor: 0.35,
      probeInterval: 4,
      wakeupTokenIds: [thinkCloseId]
    )

    // 1. 初期状態では楽観的事前値により maxDraftTokens (=3) を選択する
    let initialK = ctrl.selectDraftCount(maxDraftTokens: 3, currentToken: 10)
    #expect(initialK == 3)

    // 2. 連続棄却（高エントロピー思考パート相当）では速やかに K=0（単発 Decode 高速経路）へ降格する
    var currentK = initialK
    for _ in 0..<5 {
      if currentK > 0 {
        ctrl.recordOutcome(requestedCount: currentK, draftedCount: currentK, acceptedCount: 0)
      }
      currentK = ctrl.selectDraftCount(maxDraftTokens: 3, currentToken: 11)
    }
    #expect(currentK == 0)

    // 3. K=0 滞在中も probeInterval (=4) ごとに K=1 の探索プローブが必ず発火する
    var sawProbe = false
    for _ in 0..<4 {
      let k = ctrl.selectDraftCount(maxDraftTokens: 3, currentToken: 12)
      if k == 1 {
        sawProbe = true
        break
      }
    }
    #expect(sawProbe)

    // 4. プローブおよび後続ドラフトが連続全受諾されると K=1 -> 2 -> 3 へ素早く昇格する
    ctrl.recordOutcome(requestedCount: 1, draftedCount: 1, acceptedCount: 1)
    for _ in 0..<4 {
      let k = ctrl.selectDraftCount(maxDraftTokens: 3, currentToken: 13)
      if k > 0 {
        ctrl.recordOutcome(requestedCount: k, draftedCount: k, acceptedCount: k)
      }
    }
    #expect(ctrl.selectDraftCount(maxDraftTokens: 3, currentToken: 14) == 3)

    // 5. 再度 K=0 に落ちた状態から </think> トークン（wakeupTokenIds）が出現すると即座に最大 K=3 へ復帰する
    for _ in 0..<5 {
      ctrl.recordOutcome(requestedCount: 1, draftedCount: 1, acceptedCount: 0)
    }
    #expect(ctrl.selectDraftCount(maxDraftTokens: 3, currentToken: 15) <= 1)
    let wokenK = ctrl.selectDraftCount(maxDraftTokens: 3, currentToken: thinkCloseId)
    #expect(wokenK == 3)
  }

  @Test(
    "Qwen4SpeculativeSession and generateSpeculative with adaptiveDraft preserve exact Greedy parity across K=0 transitions and multi-turn MTP KV reuse"
  )
  func adaptiveSpeculativeSessionAndGenerateExactGreedyParity() throws {
    // MTP 重みを意図的に不一致させて K=0 降格・プローブ・マルチターン live MTP KV 同期の全経路を通す
    let model = try loadTinyMTPModel(mismatchMTPWeights: true)
    let prompt1 = [1, 5, 12, 34, 7, 19]

    let ref1 = try model.generate(
      promptTokens: prompt1,
      maxNewTokens: 12,
      parameters: .greedy,
      kvPrecision: .float16
    )

    let genAdaptive = try model.generateSpeculative(
      promptTokens: prompt1,
      maxNewTokens: 12,
      parameters: .greedy,
      speculativeConfig: SpeculativeConfig(
        draftTokens: 3,
        adaptiveDraft: true,
        minimumContinueConfidence: 0.90
      ),
      kvPrecision: .float16
    )
    #expect(genAdaptive.tokens == ref1)

    let session = try #require(
      Qwen4SpeculativeSession(model: model, kvPrecision: .float16, wakeupTokenIds: [99])
    )
    var cache: Qwen4Cache? = model.makeCache(kvPrecision: .float16)
    var rng = SeededGenerator(seed: 42)
    var draftRng = SeededGenerator(seed: 42 ^ 0xA5A5_5A5A_1234_5678)

    let pre1 = try session.beginRequest(
      promptTokens: prompt1,
      reusedTokens: 0,
      cache: &cache,
      parameters: .greedy,
      generator: &rng
    )
    var turn1Out: [Int] = [pre1.firstToken]
    var history = prompt1
    var sawZeroDraftStep = false
    var sawConfidenceTruncatedStep = false

    while turn1Out.count < 12 {
      let rem = 12 - turn1Out.count
      let m = try session.step(
        cache: &cache,
        draftTokens: 3,
        maxAdditionalTokens: rem,
        parameters: .greedy,
        adaptiveDraft: true,
        minimumContinueConfidence: 0.95,
        generator: &rng,
        draftGenerator: &draftRng,
        onEmittedToken: { tok in
          turn1Out.append(tok)
          return turn1Out.count < 12
        }
      )
      if rem > 1 && m.draftedCount == 0 {
        sawZeroDraftStep = true
      }
      if rem > 2 && m.draftedCount == 1 {
        sawConfidenceTruncatedStep = true
      }
      history.append(contentsOf: m.processedTokensAdded)
      if m.stoppedEarly { break }
    }
    #expect(turn1Out == ref1)
    #expect(sawZeroDraftStep)
    #expect(sawConfidenceTruncatedStep)
    #expect(cache?.processedTokens == history.count)

    // Turn 1 途中で K=0 ステップが発生した後でも、Turn 2 の live MTP KV 引き継ぎと出力完全一致が保たれること
    let turn2Prompt = history + [turn1Out[turn1Out.count - 1], 8, 21]
    let ref2 = try model.generate(
      promptTokens: turn2Prompt,
      maxNewTokens: 8,
      parameters: .greedy,
      kvPrecision: .float16
    )
    let pre2 = try session.beginRequest(
      promptTokens: turn2Prompt,
      reusedTokens: history.count,
      cache: &cache,
      parameters: .greedy,
      generator: &rng
    )
    var turn2Out: [Int] = [pre2.firstToken]
    history = turn2Prompt
    while turn2Out.count < 8 {
      let rem = 8 - turn2Out.count
      let m = try session.step(
        cache: &cache,
        draftTokens: 3,
        maxAdditionalTokens: rem,
        parameters: .greedy,
        adaptiveDraft: true,
        minimumContinueConfidence: 0.50,
        generator: &rng,
        draftGenerator: &draftRng,
        onEmittedToken: { tok in
          turn2Out.append(tok)
          return turn2Out.count < 8
        }
      )
      history.append(contentsOf: m.processedTokensAdded)
      if m.stoppedEarly { break }
    }
    #expect(turn2Out == ref2)
    #expect(cache?.processedTokens == history.count)

    // Stochastic サンプリング + 高閾値確信度打ち切りでも破綻せず指定トークン数を生成できること
    let stochParams = SamplingParameters(temperature: 0.7, topK: 8, topP: 0.9, seed: 777)
    var sCache: Qwen4Cache? = model.makeCache(kvPrecision: .float16)
    var sRng = SeededGenerator(seed: stochParams.seed)
    var sDraftRng = SeededGenerator(seed: stochParams.seed ^ 0xA5A5_5A5A_1234_5678)
    session.invalidate()
    let sPre = try session.beginRequest(
      promptTokens: prompt1,
      reusedTokens: 0,
      cache: &sCache,
      parameters: stochParams,
      generator: &sRng
    )
    var sOut: [Int] = [sPre.firstToken]
    while sOut.count < 8 {
      let rem = 8 - sOut.count
      let m = try session.step(
        cache: &sCache,
        draftTokens: 3,
        maxAdditionalTokens: rem,
        parameters: stochParams,
        adaptiveDraft: true,
        minimumContinueConfidence: 0.99,
        generator: &sRng,
        draftGenerator: &sDraftRng,
        onEmittedToken: { tok in
          sOut.append(tok)
          return sOut.count < 8
        }
      )
      #expect(m.draftedCount <= 1)
      if m.stoppedEarly { break }
    }
    #expect(sOut.count == 8)
  }
}
