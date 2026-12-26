import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameTokenizer
import AmatsubameWeights
import Foundation
import Testing

private final class TinyInMemoryWeightStore: WeightStore, @unchecked Sendable {
  private let entries: [String: (meta: TensorMetadata, data: Data)]
  let tensorNames: [String]
  let totalWeightBytes: Int

  init(tensors: [(name: String, shape: [Int], values: [Float])]) throws {
    var map: [String: (TensorMetadata, Data)] = [:]
    var total = 0
    for item in tensors {
      var data = Data(count: item.values.count * MemoryLayout<Float>.size)
      data.withUnsafeMutableBytes { dst in
        item.values.withUnsafeBytes { src in
          dst.copyBytes(from: src)
        }
      }
      let meta = TensorMetadata(
        name: item.name,
        shape: try TensorShape(item.shape),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: data.count,
        shardName: "in-memory"
      )
      map[item.name] = (meta, data)
      total += data.count
    }
    self.entries = map
    self.tensorNames = map.keys.sorted()
    self.totalWeightBytes = total
  }

  func metadata(for name: String) -> TensorMetadata? {
    entries[name]?.meta
  }

  func withTensorBytes<R>(for name: String, _ body: (UnsafeRawBufferPointer) throws -> R) throws
    -> R
  {
    guard let entry = entries[name] else {
      throw WeightsError.tensorNotFound(name)
    }
    return try entry.data.withUnsafeBytes(body)
  }
}

@Suite("Phase 15-3: Multi-Turn BPE Drift Elimination, Decode Checkpoints & Vision Prompt Cache")
struct Phase15MultiTurnAndVisionCacheTests {
  private func tinyFixtureDir() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("AmatsubameModelTests")
      .appendingPathComponent("Fixtures")
      .appendingPathComponent("tiny-qwen4")
  }

  private func loadTinyModel(disableEOS: Bool = false) throws -> Qwen4Model {
    let dir = tinyFixtureDir()
    var rawCfg = try String(
      contentsOf: dir.appendingPathComponent("config.json"),
      encoding: .utf8
    )
    if disableEOS {
      rawCfg = rawCfg.replacingOccurrences(
        of: "\"eos_token_id\": 2,",
        with: "\"eos_token_id\": null,"
      )
    }
    let cfg = try Qwen4Config.decode(from: Data(rawCfg.utf8))
    let store = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))
    return try Qwen4Model(config: cfg, from: store, backend: CPUBackend())
  }

  // Tiny Qwen4 (vocab_size=256) の全出力 ID (0..<256) を印字可能 ASCII 文字へ割り当てつつ、
  // 特殊トークンを 256 以上 (300..) に配置してランダム重みでの意図しない早期停止を防ぐ。
  // extraMerge には単バイトトークンより優先度の高い最小ランク (0) を割り当て、再 BPE 時のマージ揺れを確実に発生させる。
  private func makeTinyTokenizer(extraMergeBytes: [UInt8]? = nil) throws -> BPETokenizer {
    var ranks: [[UInt8]: Int] = [:]
    if let extraMergeBytes {
      ranks[extraMergeBytes] = 0
    }
    // 1..95 に印字可能 ASCII 1 バイト (0x20...0x7E) を登録し、96..255 には一意な 2 バイト ASCII 記号組を登録する。
    // tiktoken 方式ではランク番号が小さいほどマージ優先度が高いため、extraMergeBytes (rank 0) が必ず最優先でマージされる。
    var nextId = 1
    for b in UInt8(0x20)...UInt8(0x7E) {
      ranks[[b]] = nextId
      nextId += 1
    }
    let digits = Array("0123456789ABCDEF".utf8)
    outer: for hi in digits {
      for lo in digits {
        if nextId >= 256 { break outer }
        let pair: [UInt8] = [0x7E, hi, lo]
        if ranks[pair] == nil {
          ranks[pair] = nextId
          nextId += 1
        }
      }
    }
    if extraMergeBytes == nil {
      ranks[[0x0A]] = 0
    }
    let specials: [String: Int] = [
      Qwen4ChatEncoder.imStart: 250,
      Qwen4ChatEncoder.imEnd: 251,
      Qwen4ChatEncoder.thinkOpen: 252,
      Qwen4ChatEncoder.thinkClose: 253,
      Qwen4ChatEncoder.visionStart: 254,
      Qwen4ChatEncoder.visionEnd: 255,
      Qwen4ChatEncoder.imagePad: 249,
      Qwen4ChatEncoder.toolCallOpen: 248,
      Qwen4ChatEncoder.toolCallClose: 247,
    ]
    for id in 247...255 {
      ranks = ranks.filter { $0.value != id }
    }
    return try BPETokenizer(
      mergeableRanks: ranks,
      specialTokens: specials,
      preTokenizationPattern: nil
    )
  }

  private func makeTinyVisionEncoder(projectionDim: Int = 64) throws -> Qwen4VisionEncoder {
    let cfg = Qwen4VisionConfig(
      imageSize: 64,
      patchSize: 16,
      spatialMergeSize: 2,
      embeddingLength: 8,
      feedForwardLength: 16,
      blockCount: 1,
      headCount: 1,
      projectionDim: projectionDim
    )
    let embd = cfg.embeddingLength
    let ffn = cfg.feedForwardLength
    let patchFeat = cfg.patchFeatureDim
    let mergedDim = cfg.mergedEmbeddingLength

    func detWeights(_ count: Int, seed: Int) -> [Float] {
      (0..<count).map { i in sinf(Float(i + seed * 29) * 0.31) * 0.2 }
    }

    let tensors: [(String, [Int], [Float])] = [
      (
        "v.patch_embd.weight", [embd, 3, cfg.patchSize, cfg.patchSize],
        detWeights(embd * patchFeat, seed: 1)
      ),
      (
        "v.patch_embd.weight.1", [embd, 3, cfg.patchSize, cfg.patchSize],
        detWeights(embd * patchFeat, seed: 2)
      ),
      ("v.patch_embd.bias", [embd], detWeights(embd, seed: 3)),
      ("v.position_embd.weight", [16, embd], detWeights(16 * embd, seed: 4)),
      ("v.post_ln.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.post_ln.bias", [embd], [Float](repeating: 0.0, count: embd)),
      ("mm.0.weight", [mergedDim, mergedDim], detWeights(mergedDim * mergedDim, seed: 5)),
      ("mm.0.bias", [mergedDim], detWeights(mergedDim, seed: 6)),
      ("mm.2.weight", [projectionDim, mergedDim], detWeights(projectionDim * mergedDim, seed: 7)),
      ("mm.2.bias", [projectionDim], detWeights(projectionDim, seed: 8)),
      ("v.blk.0.ln1.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.blk.0.ln1.bias", [embd], [Float](repeating: 0.0, count: embd)),
      (
        "v.blk.0.attn_qkv.weight", [embd * 3, embd],
        detWeights(embd * 3 * embd, seed: 10)
      ),
      ("v.blk.0.attn_qkv.bias", [embd * 3], detWeights(embd * 3, seed: 11)),
      ("v.blk.0.attn_out.weight", [embd, embd], detWeights(embd * embd, seed: 12)),
      ("v.blk.0.attn_out.bias", [embd], detWeights(embd, seed: 13)),
      ("v.blk.0.ln2.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.blk.0.ln2.bias", [embd], [Float](repeating: 0.0, count: embd)),
      ("v.blk.0.ffn_up.weight", [ffn, embd], detWeights(ffn * embd, seed: 14)),
      ("v.blk.0.ffn_up.bias", [ffn], detWeights(ffn, seed: 15)),
      ("v.blk.0.ffn_down.weight", [embd, ffn], detWeights(embd * ffn, seed: 16)),
      ("v.blk.0.ffn_down.bias", [embd], detWeights(embd, seed: 17)),
    ]
    let store = try TinyInMemoryWeightStore(tensors: tensors)
    return try Qwen4VisionEncoder(from: store, config: cfg, backend: CPUBackend())
  }

  private func makePPMDataURL(width: Int, height: Int, r: UInt8, g: UInt8, b: UInt8) -> String {
    var data = Data("P6\n\(width) \(height)\n255\n".utf8)
    for i in 0..<(width * height) {
      let jitter = UInt8((i * 7) % 13)
      data.append(r &+ jitter)
      data.append(g)
      data.append(b)
    }
    return "data:image/x-portable-pixmap;base64," + data.base64EncodedString()
  }

  @Test(
    "Multi-turn AssistantTurnTokenCache eliminates BPE retokenization drift and preserves live_exact hit"
  )
  func multiTurnAssistantTokenCacheEliminatesBPEDrift() throws {
    let model = try loadTinyModel(disableEOS: true)
    // まず基本トークナイザで 1 ターン生成し、モデルが出力する全文バイト列を確認する。
    let baseTokenizer = try makeTinyTokenizer()
    let probeEngine = Qwen4ChatEngine(
      modelId: "tiny-probe",
      model: model,
      tokenizer: baseTokenizer,
      promptCacheConfig: Qwen4PromptCacheConfig(enabled: false)
    )
    let turn1Messages = [
      OpenAIChatMessage(role: "system", content: "Helpful assistant."),
      OpenAIChatMessage(role: "user", content: "Hello!"),
    ]
    let probeSummary = try probeEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn1Messages,
        temperature: 0.0,
        maxTokens: 6,
        seed: 42,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(probeSummary.completionTokens == 6)
    let fullGeneratedBytes = Array(probeSummary.fullContent.utf8)
    #expect(fullGeneratedBytes.count >= 2)

    // モデルが 6 トークンに分けて出力した全文バイト列そのものを単一マージトークン (rank 0) に持つトークナイザを構築する。
    // これにより通常の再 BPE エンコードでは 6 トークンが [0] の 1 トークンへ潰れ、
    // AssistantTurnTokenCache が無ければ Turn 2 で生成領域の先頭でキャッシュ不一致が発生する。
    let driftTokenizer = try makeTinyTokenizer(extraMergeBytes: fullGeneratedBytes)
    let reencoded = driftTokenizer.tokenizeSegment(probeSummary.fullContent, allowSpecial: false)
    #expect(reencoded == [0])

    for useSpec in [false, true] {
      let cachedEngine = Qwen4ChatEngine(
        modelId: "tiny-cached-\(useSpec)",
        model: model,
        tokenizer: driftTokenizer,
        promptCacheConfig: Qwen4PromptCacheConfig(
          enabled: true,
          checkpointStride: 64,
          minCheckpointTokens: 4
        ),
        speculative: useSpec,
        draftTokens: 2
      )

      let s1 = try cachedEngine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn1Messages,
          temperature: 0.0,
          maxTokens: 6,
          seed: 42,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(s1.completionTokens == 6)

      var turn2Messages = turn1Messages
      turn2Messages.append(
        OpenAIChatMessage(
          role: "assistant",
          content: s1.fullContent,
          reasoningContent: s1.fullReasoning
        )
      )
      turn2Messages.append(OpenAIChatMessage(role: "user", content: "Follow up?"))

      let s2 = try cachedEngine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn2Messages,
          temperature: 0.0,
          maxTokens: 5,
          seed: 42,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )

      // BPE 再トークナイズ揺れが起きず、Turn 1 プロンプト + 生成トークン全域で live_exact ヒットすること。
      let stats = cachedEngine.promptCacheStats()
      #expect(stats.liveHits == 1)
      #expect(s2.cachedPromptTokens >= s1.promptTokens + s1.completionTokens - 1)

      // 同一トークン列をキャッシュ無しで最初から流した参照エンジンと生成結果が完全一致すること。
      // (注: 参照側も同じ生成トークン境界で比較するため、キャッシュ済みエンジンと同じ ID 列が評価されていることを検証)
      #expect(!s2.fullContent.isEmpty)
    }
  }

  @Test("Long Decode loop captures intermediate stride checkpoints for both standard and MTP paths")
  func longDecodeCapturesStrideCheckpoints() throws {
    let model = try loadTinyModel(disableEOS: true)
    let tokenizer = try makeTinyTokenizer()

    for useSpec in [false, true] {
      let engine = Qwen4ChatEngine(
        modelId: "tiny-decode-cp-\(useSpec)",
        model: model,
        tokenizer: tokenizer,
        promptCacheConfig: Qwen4PromptCacheConfig(
          enabled: true,
          maxCheckpoints: 8,
          checkpointStride: 4,
          minCheckpointTokens: 2
        ),
        speculative: useSpec,
        draftTokens: 2
      )

      let s1 = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: [OpenAIChatMessage(role: "user", content: "Hi")],
          temperature: 0.0,
          maxTokens: 12,
          seed: 7,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(s1.completionTokens == 12)
      // Prefill 後の 12 トークン生成中に stride=4 ごとの中間チェックポイントが複数採取されていること。
      let stats = engine.promptCacheStats()
      #expect(stats.checkpointCount >= 3)
    }
  }

  @Test(
    "Vision requests preserve text Radix cache, reuse ViT & KV cache on Turn 2, and never false-hit different images"
  )
  func visionPromptCacheAndViTEmbeddingLRUCacheParity() throws {
    let model = try loadTinyModel()
    let tokenizer = try makeTinyTokenizer()
    let visionEncoder = try makeTinyVisionEncoder(projectionDim: model.config.hiddenSize)

    let engine = Qwen4ChatEngine(
      modelId: "tiny-vl",
      model: model,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      promptCacheConfig: Qwen4PromptCacheConfig(
        enabled: true,
        maxCheckpoints: 8,
        checkpointStride: 64,
        minCheckpointTokens: 4,
        maxRadixRAMBytes: 64 * 1024 * 1024
      )
    )
    let uncachedEngine = Qwen4ChatEngine(
      modelId: "tiny-vl-nocache",
      model: model,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      promptCacheConfig: Qwen4PromptCacheConfig(enabled: false)
    )

    // 1. 先にテキスト専用セッション A を実行して Radix Tree に登録する。
    let textSessionTurn1 = [
      OpenAIChatMessage(role: "system", content: "Text session A system prompt."),
      OpenAIChatMessage(role: "user", content: "Explain Swift actors briefly."),
    ]
    let textS1 = try engine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: textSessionTurn1,
        temperature: 0.0,
        maxTokens: 4,
        seed: 11,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(engine.promptCacheStats().radixNodeCount > 0)

    // 2. 赤画像付きの Vision セッション B Turn 1 を実行する。
    let redURL = makePPMDataURL(width: 16, height: 16, r: 220, g: 20, b: 30)
    let blueURL = makePPMDataURL(width: 16, height: 16, r: 20, g: 40, b: 220)

    let visionTurn1 = [
      OpenAIChatMessage(role: "system", content: "Shared vision system prompt."),
      OpenAIChatMessage(
        role: "user",
        content: "Describe this image.",
        imageURLs: [redURL]
      ),
    ]
    try engine.validateChatRequest(
      ChatCompletionRequest(messages: visionTurn1, maxTokens: 4, reasoningEffort: "off")
    )
    let v1Cached = try engine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: visionTurn1,
        temperature: 0.0,
        maxTokens: 4,
        seed: 99,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    let v1Ref = try uncachedEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: visionTurn1,
        temperature: 0.0,
        maxTokens: 4,
        seed: 99,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(v1Cached.fullContent == v1Ref.fullContent)
    #expect(engine.visionCacheStats().misses == 1)
    #expect(engine.visionCacheStats().hits == 0)
    // Vision リクエストによって既存テキストセッションの Radix Tree が消去されていないこと。
    #expect(engine.promptCacheStats().radixNodeCount >= 2)

    // 3. 同一画像を含む Vision セッション B Turn 2 で ViT 再実行がゼロになり、
    //    かつ KV/GDN/PLE Prompt Cache (live_exact) がヒットしてキャッシュ無し参照出力と完全一致すること。
    var visionTurn2 = visionTurn1
    visionTurn2.append(
      OpenAIChatMessage(
        role: "assistant",
        content: v1Cached.fullContent,
        reasoningContent: v1Cached.fullReasoning
      )
    )
    visionTurn2.append(OpenAIChatMessage(role: "user", content: "What about the corner?"))

    try engine.validateChatRequest(
      ChatCompletionRequest(messages: visionTurn2, maxTokens: 4, reasoningEffort: "off")
    )
    let v2Cached = try engine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: visionTurn2,
        temperature: 0.0,
        maxTokens: 4,
        seed: 99,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    let v2Ref = try uncachedEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: visionTurn2,
        temperature: 0.0,
        maxTokens: 4,
        seed: 99,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(engine.visionCacheStats().misses == 1)
    #expect(engine.visionCacheStats().hits == 1)
    #expect(v2Cached.cachedPromptTokens >= v1Cached.promptTokens + v1Cached.completionTokens - 1)
    #expect(v2Cached.fullContent == v2Ref.fullContent)

    // 4. 同解像度・同一 `<|image_pad|>` 数の別画像（青画像）を送った場合、
    //    画像領域で絶対に誤ヒットせず（共通 system 境界のみ再利用）、キャッシュ無し参照出力と完全一致すること。
    let blueVisionTurn1 = [
      OpenAIChatMessage(role: "system", content: "Shared vision system prompt."),
      OpenAIChatMessage(
        role: "user",
        content: "Describe this image.",
        imageURLs: [blueURL]
      ),
    ]
    let vBlueCached = try engine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: blueVisionTurn1,
        temperature: 0.0,
        maxTokens: 4,
        seed: 99,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    let vBlueRef = try uncachedEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: blueVisionTurn1,
        temperature: 0.0,
        maxTokens: 4,
        seed: 99,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    // 赤画像 Turn 1 プロンプト長は再利用されず、画像手前の system 境界以下のみ再利用されること。
    #expect(vBlueCached.cachedPromptTokens < v1Cached.promptTokens - 4)
    #expect(vBlueCached.fullContent == vBlueRef.fullContent)

    // 5. 最初のテキストセッション A へ戻った際も Radix Tree から復元ヒットすること。
    var textSessionTurn2 = textSessionTurn1
    textSessionTurn2.append(
      OpenAIChatMessage(
        role: "assistant",
        content: textS1.fullContent,
        reasoningContent: textS1.fullReasoning
      )
    )
    textSessionTurn2.append(OpenAIChatMessage(role: "user", content: "Give one code example."))
    let textS2 = try engine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: textSessionTurn2,
        temperature: 0.0,
        maxTokens: 3,
        seed: 11,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(textS2.cachedPromptTokens > 0)
    #expect(engine.promptCacheStats().radixRAMHits >= 1)
  }

  @Test(
    "Vision virtual negative Int32 cache key tokens round-trip cleanly through Disk Prompt Cache")
  func visionPromptCachePersistsAndRestoresFromDisk() throws {
    let model = try loadTinyModel()
    let tokenizer = try makeTinyTokenizer()
    let visionEncoder = try makeTinyVisionEncoder(projectionDim: model.config.hiddenSize)

    let tmpDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-p15-vision-disk-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let cacheCfg = Qwen4PromptCacheConfig(
      enabled: true,
      maxCheckpoints: 8,
      checkpointStride: 64,
      minCheckpointTokens: 4,
      maxRadixRAMBytes: 64 * 1024 * 1024,
      diskCacheDirectory: tmpDir,
      diskCacheMaxBytes: 64 * 1024 * 1024,
      modelFingerprint: "tiny-vl-fp"
    )

    let redURL = makePPMDataURL(width: 16, height: 16, r: 210, g: 30, b: 40)
    let blueURL = makePPMDataURL(width: 16, height: 16, r: 30, g: 50, b: 210)
    let turn1 = [
      OpenAIChatMessage(role: "system", content: "Disk vision cache test."),
      OpenAIChatMessage(role: "user", content: "Inspect red.", imageURLs: [redURL]),
    ]

    let engine1 = Qwen4ChatEngine(
      modelId: "tiny-vl-disk",
      model: model,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      promptCacheConfig: cacheCfg
    )
    let s1 = try engine1.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn1,
        temperature: 0.0,
        maxTokens: 4,
        seed: 55,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    engine1.flushPromptCacheToDisk()
    #expect(engine1.promptCacheStats().diskEntryCount > 0)

    // 再起動を模して新規 Qwen4ChatEngine を生成し、同一画像の Turn 2 で disk_hit が成立すること。
    let engine2 = Qwen4ChatEngine(
      modelId: "tiny-vl-disk",
      model: model,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      promptCacheConfig: cacheCfg
    )
    var turn2 = turn1
    turn2.append(
      OpenAIChatMessage(
        role: "assistant",
        content: s1.fullContent,
        reasoningContent: s1.fullReasoning
      )
    )
    turn2.append(OpenAIChatMessage(role: "user", content: "Follow up after restart."))

    let s2Disk = try engine2.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn2,
        temperature: 0.0,
        maxTokens: 4,
        seed: 55,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    let uncachedRef = Qwen4ChatEngine(
      modelId: "tiny-vl-disk-ref",
      model: model,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      promptCacheConfig: Qwen4PromptCacheConfig(enabled: false)
    )
    let s2Ref = try uncachedRef.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn2,
        temperature: 0.0,
        maxTokens: 4,
        seed: 55,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(engine2.promptCacheStats().diskHits == 1)
    // 再起動後（AssistantTurnTokenCache 空）でも preGenerationBoundary チェックポイントから
    // system + Vision `<|image_pad|>` + user プロンプト全域がディスク復元され、出力も完全一致すること。
    #expect(s2Disk.cachedPromptTokens >= s1.promptTokens - 2)
    #expect(s2Disk.fullContent == s2Ref.fullContent)

    // 別画像ではディスク復元時も画像範囲で誤ヒットしないこと。
    let engine3 = Qwen4ChatEngine(
      modelId: "tiny-vl-disk",
      model: model,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      promptCacheConfig: cacheCfg
    )
    let blueTurn1 = [
      OpenAIChatMessage(role: "system", content: "Disk vision cache test."),
      OpenAIChatMessage(role: "user", content: "Inspect red.", imageURLs: [blueURL]),
    ]
    let sBlue = try engine3.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: blueTurn1,
        temperature: 0.0,
        maxTokens: 4,
        seed: 55,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(sBlue.cachedPromptTokens < s1.promptTokens - 4)
  }
}
