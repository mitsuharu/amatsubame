import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameTokenizer
import AmatsubameWeights
import Foundation
import Testing

private final class SimulatedVRAMBackendSpy: ComputeBackend, @unchecked Sendable {
  private let cpu = CPUBackend()
  private let lock = NSLock()
  private var _downloadBatchCount: Int = 0
  private var _downloadBatchSegmentTotal: Int = 0
  private var _activeStateAllocations: Set<UInt64> = []
  private var _peakStateAllocations: Int = 0

  var capabilities: DeviceCapabilities {
    DeviceCapabilities(
      deviceName: "SimulatedVRAM-CPU-Spy",
      vramBytes: 64 * 1024 * 1024,
      maxKernelTier: cpu.capabilities.maxKernelTier
    )
  }

  var downloadBatchCount: Int {
    lock.lock()
    defer { lock.unlock() }
    return _downloadBatchCount
  }

  var downloadBatchSegmentTotal: Int {
    lock.lock()
    defer { lock.unlock() }
    return _downloadBatchSegmentTotal
  }

  var activeStateAllocationCount: Int {
    lock.lock()
    defer { lock.unlock() }
    return _activeStateAllocations.count
  }

  var peakStateAllocationCount: Int {
    lock.lock()
    defer { lock.unlock() }
    return _peakStateAllocations
  }

  func resetStats() {
    lock.lock()
    _downloadBatchCount = 0
    _downloadBatchSegmentTotal = 0
    lock.unlock()
  }

  func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
    let buf = try cpu.allocate(bytes: bytes, usage: usage)
    if usage.contains(.state) {
      lock.lock()
      _activeStateAllocations.insert(buf.id)
      if _activeStateAllocations.count > _peakStateAllocations {
        _peakStateAllocations = _activeStateAllocations.count
      }
      lock.unlock()
    }
    return buf
  }

  func release(_ buffer: DeviceBuffer) {
    if buffer.usage.contains(.state) {
      lock.lock()
      _activeStateAllocations.remove(buffer.id)
      lock.unlock()
    }
    cpu.release(buffer)
  }

  func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws {
    try cpu.upload(data, to: buffer, offset: offset)
  }

  func download(
    from buffer: DeviceBuffer,
    offset: Int,
    into dest: UnsafeMutableRawBufferPointer
  ) throws {
    try cpu.download(from: buffer, offset: offset, into: dest)
  }

  func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data] {
    lock.lock()
    _downloadBatchCount += 1
    _downloadBatchSegmentTotal += segments.count
    lock.unlock()
    return try cpu.downloadBatch(segments)
  }

  func rmsNorm(
    input: TensorView,
    weight: TensorView,
    eps: Float,
    weightOffset: Float,
    groupSize: Int?,
    output: TensorView
  ) throws {
    try cpu.rmsNorm(
      input: input,
      weight: weight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: groupSize,
      output: output
    )
  }

  func linear(input: TensorView, weight: MatrixWeightView, output: TensorView) throws {
    try cpu.linear(input: input, weight: weight, output: output)
  }

  func silu(input: TensorView, output: TensorView) throws {
    try cpu.silu(input: input, output: output)
  }

  func sigmoid(input: TensorView, output: TensorView) throws {
    try cpu.sigmoid(input: input, output: output)
  }

  func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
    try cpu.siluMul(gate: gate, up: up, output: output)
  }

  func softmax(input: TensorView, output: TensorView) throws {
    try cpu.softmax(input: input, output: output)
  }

  func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try cpu.elementwiseAdd(lhs: lhs, rhs: rhs, output: output)
  }

  func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try cpu.elementwiseMul(lhs: lhs, rhs: rhs, output: output)
  }

  func embeddingLookup(table: TensorView, tokenIds: [Int], output: TensorView) throws {
    try cpu.embeddingLookup(table: table, tokenIds: tokenIds, output: output)
  }

  func applyPartialRoPE(
    tensor: TensorView,
    positions: [Int],
    rotaryDim: Int,
    ropeTheta: Double,
    output: TensorView
  ) throws {
    try cpu.applyPartialRoPE(
      tensor: tensor,
      positions: positions,
      rotaryDim: rotaryDim,
      ropeTheta: ropeTheta,
      output: output
    )
  }
}

private final class TinyMemoryStore: WeightStore, @unchecked Sendable {
  private let entries: [String: (meta: TensorMetadata, data: Data)]
  let tensorNames: [String]
  let totalWeightBytes: Int

  init(tensors: [(name: String, shape: [Int], values: [Float])]) throws {
    var map: [String: (TensorMetadata, Data)] = [:]
    var total = 0
    for item in tensors {
      var data = Data(count: item.values.count * MemoryLayout<Float>.size)
      data.withUnsafeMutableBytes { dst in
        item.values.withUnsafeBytes { src in dst.copyBytes(from: src) }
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

  func metadata(for name: String) -> TensorMetadata? { entries[name]?.meta }

  func withTensorBytes<R>(for name: String, _ body: (UnsafeRawBufferPointer) throws -> R) throws
    -> R
  {
    guard let entry = entries[name] else { throw WeightsError.tensorNotFound(name) }
    return try entry.data.withUnsafeBytes(body)
  }
}

private final class TinyMTPOverlayWeightStore: WeightStore, @unchecked Sendable {
  let base: any WeightStore
  let aliases: [String: String]
  let extras: [String: (TensorMetadata, Data)]
  let tensorNames: [String]

  init(base: any WeightStore, config: Qwen4Config) throws {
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
    for r in 0..<h {
      eh[r * (h * 2) + r] = 0.5
      eh[r * (h * 2) + h + r] = 0.5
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

@Suite("Phase 16-1: Deferred Device Checkpoints for Zero-Download TTFT & Vision MTP Live KV")
struct Phase16DeferredCheckpointTTFTTests {
  private func tinyFixtureDir() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("AmatsubameModelTests")
      .appendingPathComponent("Fixtures")
      .appendingPathComponent("tiny-qwen4")
  }

  private func loadTinyConfigAndStore(withMTP: Bool = false) throws -> (
    Qwen4Config, any WeightStore
  ) {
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
    if withMTP {
      return (cfg, try TinyMTPOverlayWeightStore(base: base, config: cfg))
    }
    return (cfg, base)
  }

  private func makeTinyTokenizer() throws -> BPETokenizer {
    var ranks: [[UInt8]: Int] = [[0x0A]: 0]
    var nextId = 1
    for b in UInt8(0x20)...UInt8(0x7E) {
      ranks[[b]] = nextId
      nextId += 1
    }
    let digits = Array("0123456789ABCDEF".utf8)
    outer: for hi in digits {
      for lo in digits {
        if nextId >= 247 { break outer }
        let pair: [UInt8] = [0x7E, hi, lo]
        if ranks[pair] == nil {
          ranks[pair] = nextId
          nextId += 1
        }
      }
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
    func det(_ count: Int, seed: Int) -> [Float] {
      (0..<count).map { i in sinf(Float(i + seed * 29) * 0.31) * 0.2 }
    }
    let store = try TinyMemoryStore(tensors: [
      (
        "v.patch_embd.weight", [embd, 3, cfg.patchSize, cfg.patchSize],
        det(embd * patchFeat, seed: 1)
      ),
      (
        "v.patch_embd.weight.1", [embd, 3, cfg.patchSize, cfg.patchSize],
        det(embd * patchFeat, seed: 2)
      ),
      ("v.patch_embd.bias", [embd], det(embd, seed: 3)),
      ("v.position_embd.weight", [16, embd], det(16 * embd, seed: 4)),
      ("v.post_ln.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.post_ln.bias", [embd], [Float](repeating: 0.0, count: embd)),
      ("mm.0.weight", [mergedDim, mergedDim], det(mergedDim * mergedDim, seed: 5)),
      ("mm.0.bias", [mergedDim], det(mergedDim, seed: 6)),
      ("mm.2.weight", [projectionDim, mergedDim], det(projectionDim * mergedDim, seed: 7)),
      ("mm.2.bias", [projectionDim], det(projectionDim, seed: 8)),
      ("v.blk.0.ln1.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.blk.0.ln1.bias", [embd], [Float](repeating: 0.0, count: embd)),
      ("v.blk.0.attn_qkv.weight", [embd * 3, embd], det(embd * 3 * embd, seed: 10)),
      ("v.blk.0.attn_qkv.bias", [embd * 3], det(embd * 3, seed: 11)),
      ("v.blk.0.attn_out.weight", [embd, embd], det(embd * embd, seed: 12)),
      ("v.blk.0.attn_out.bias", [embd], det(embd, seed: 13)),
      ("v.blk.0.ln2.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.blk.0.ln2.bias", [embd], [Float](repeating: 0.0, count: embd)),
      ("v.blk.0.ffn_up.weight", [ffn, embd], det(ffn * embd, seed: 14)),
      ("v.blk.0.ffn_up.bias", [ffn], det(ffn, seed: 15)),
      ("v.blk.0.ffn_down.weight", [embd, ffn], det(embd * ffn, seed: 16)),
      ("v.blk.0.ffn_down.bias", [embd], det(embd, seed: 17)),
    ])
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
    "Zero downloadBatch occurs during TTFT while preserving 100% parity across live_exact, rollback, Radix RAM, and Disk hits"
  )
  func zeroDownloadBatchDuringTTFTAndFullCacheTierParity() throws {
    let (cfg, store) = try loadTinyConfigAndStore(withMTP: true)
    let tokenizer = try makeTinyTokenizer()
    let tempDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-p16-deferred-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tempDir) }

    let spy = SimulatedVRAMBackendSpy()
    let gpuModel = try Qwen4Model(config: cfg, from: store, backend: spy)
    let refModel = try Qwen4Model(config: cfg, from: store, backend: CPUBackend())

    let cacheCfg = Qwen4PromptCacheConfig(
      enabled: true,
      maxCheckpoints: 6,
      checkpointStride: 8,
      minCheckpointTokens: 4,
      maxRadixRAMBytes: 32 * 1024 * 1024,
      diskCacheDirectory: tempDir,
      diskCacheMaxBytes: 64 * 1024 * 1024,
      modelFingerprint: "tiny-p16-deferred"
    )

    for useSpec in [false, true] {
      let subDir = tempDir.appendingPathComponent(useSpec ? "spec" : "std")
      let subCacheCfg = Qwen4PromptCacheConfig(
        enabled: true,
        maxCheckpoints: 6,
        checkpointStride: 12,
        minCheckpointTokens: 4,
        maxRadixRAMBytes: 32 * 1024 * 1024,
        diskCacheDirectory: subDir,
        diskCacheMaxBytes: 64 * 1024 * 1024,
        modelFingerprint: "tiny-p16-\(useSpec)"
      )
      let engine = Qwen4ChatEngine(
        modelId: "tiny-p16",
        model: gpuModel,
        tokenizer: tokenizer,
        kvPrecision: .float16,
        promptCacheConfig: subCacheCfg,
        speculative: useSpec,
        draftTokens: 2
      )
      let uncachedEngine = Qwen4ChatEngine(
        modelId: "tiny-ref",
        model: refModel,
        tokenizer: tokenizer,
        kvPrecision: .float16,
        promptCacheConfig: Qwen4PromptCacheConfig(enabled: false),
        speculative: false
      )

      let sysA = OpenAIChatMessage(role: "system", content: "Helpful system prompt alpha.")
      let turn1Msgs = [sysA, OpenAIChatMessage(role: "user", content: "First user question!")]
      spy.resetStats()
      var downloadsBeforeFirstToken: Int? = nil
      let s1 = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn1Msgs,
          temperature: 0.0,
          maxTokens: 6,
          seed: 101,
          reasoningEffort: "off"
        )
      ) { ev in
        if downloadsBeforeFirstToken == nil && (ev.contentDelta != nil || ev.reasoningDelta != nil)
        {
          downloadsBeforeFirstToken = spy.downloadBatchCount
        }
        return true
      }
      // TTFT 区間（第 1 トークン送出前）には downloadBatch（PCIe スナップショット転送）が 0 回であること
      #expect(downloadsBeforeFirstToken == 0)
      // ストリーム完了後の commit() で遅延スナップショットとリーフ状態が一括回収されること
      #expect(spy.downloadBatchCount > 0)

      let ref1 = try uncachedEngine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn1Msgs,
          temperature: 0.0,
          maxTokens: 6,
          seed: 101,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(s1.fullContent == ref1.fullContent)

      // Turn 2: live_exact ヒット時も第 1 トークン送出前の downloadBatch が 0 回で出力一致すること
      let turn2Msgs =
        turn1Msgs + [
          OpenAIChatMessage(role: "assistant", content: s1.fullContent),
          OpenAIChatMessage(role: "user", content: "Follow up question two!"),
        ]
      spy.resetStats()
      var downloadsBeforeTurn2FirstToken: Int? = nil
      let s2 = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn2Msgs,
          temperature: 0.0,
          maxTokens: 5,
          seed: 102,
          reasoningEffort: "off"
        )
      ) { ev in
        if downloadsBeforeTurn2FirstToken == nil
          && (ev.contentDelta != nil || ev.reasoningDelta != nil)
        {
          downloadsBeforeTurn2FirstToken = spy.downloadBatchCount
        }
        return true
      }
      #expect(downloadsBeforeTurn2FirstToken == 0)
      #expect(engine.promptCacheStats().liveHits == 1)
      let peakAfterTurn2 = spy.peakStateAllocationCount

      let ref2 = try uncachedEngine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn2Msgs,
          temperature: 0.0,
          maxTokens: 5,
          seed: 102,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(s2.fullContent == ref2.fullContent)

      // Turn 3: 同一 system プロンプトの別質問（systemBoundary チェックポイント巻き戻しヒット）
      let branchMsgs = [sysA, OpenAIChatMessage(role: "user", content: "Different branch query")]
      spy.resetStats()
      var downloadsBeforeBranchFirstToken: Int? = nil
      let sBranch = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: branchMsgs,
          temperature: 0.0,
          maxTokens: 5,
          seed: 103,
          reasoningEffort: "off"
        )
      ) { ev in
        if downloadsBeforeBranchFirstToken == nil
          && (ev.contentDelta != nil || ev.reasoningDelta != nil)
        {
          downloadsBeforeBranchFirstToken = spy.downloadBatchCount
        }
        return true
      }
      #expect(downloadsBeforeBranchFirstToken == 0)
      #expect(sBranch.cachedPromptTokens > 0)
      // プール再利用により .state バッファ確保数がターンごとに増加しないこと
      #expect(spy.peakStateAllocationCount <= peakAfterTurn2)

      let refBranch = try uncachedEngine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: branchMsgs,
          temperature: 0.0,
          maxTokens: 5,
          seed: 103,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(sBranch.fullContent == refBranch.fullContent)

      // Turn 4: 完全同一リクエスト再試行（preGenerationBoundary ヒット）
      let sRetry = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: branchMsgs,
          temperature: 0.0,
          maxTokens: 5,
          seed: 103,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(sRetry.cachedPromptTokens >= sBranch.promptTokens - 2)
      #expect(sRetry.fullContent == refBranch.fullContent)

      // Turn 5: 別 system セッションから Turn 2 続きへ戻る（Radix RAM ヒット）
      let otherSysMsgs = [
        OpenAIChatMessage(role: "system", content: "Completely different agent B persona."),
        OpenAIChatMessage(role: "user", content: "Agent B task."),
      ]
      _ = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: otherSysMsgs,
          temperature: 0.0,
          maxTokens: 4,
          seed: 104,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      let turn2ResumeMsgs =
        turn2Msgs + [
          OpenAIChatMessage(role: "assistant", content: s2.fullContent),
          OpenAIChatMessage(role: "user", content: "Resume session A!"),
        ]
      let sRadix = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn2ResumeMsgs,
          temperature: 0.0,
          maxTokens: 4,
          seed: 105,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(engine.promptCacheStats().radixRAMHits >= 1)
      let refRadix = try uncachedEngine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: turn2ResumeMsgs,
          temperature: 0.0,
          maxTokens: 4,
          seed: 105,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(sRadix.fullContent == refRadix.fullContent)

      // 再起動後のディスク復元（disk_hit）も完全一致すること
      engine.flushPromptCacheToDisk()
      let restartedEngine = Qwen4ChatEngine(
        modelId: "tiny-p16",
        model: gpuModel,
        tokenizer: tokenizer,
        kvPrecision: .float16,
        promptCacheConfig: subCacheCfg,
        speculative: useSpec,
        draftTokens: 2
      )
      let sDisk = try restartedEngine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: branchMsgs,
          temperature: 0.0,
          maxTokens: 5,
          seed: 103,
          reasoningEffort: "off"
        ),
        onEvent: { _ in true }
      )
      #expect(restartedEngine.promptCacheStats().diskHits == 1)
      #expect(sDisk.fullContent == refBranch.fullContent)

      engine.clearPromptCache(clearDisk: true)
      restartedEngine.clearPromptCache(clearDisk: true)
    }
    _ = cacheCfg
    // 全キャッシュ破棄後は .state バッファリークが 0 であること
    #expect(spy.activeStateAllocationCount == 0)
  }

  @Test(
    "Deferred checkpoint pool safely flushes >6 checkpoints in a single turn and preserves PLE previousTokens"
  )
  func deferredCheckpointOverflowFlushAndPLEHistoryExactness() throws {
    let (cfg, store) = try loadTinyConfigAndStore(withMTP: false)
    let spy = SimulatedVRAMBackendSpy()
    let gpuModel = try Qwen4Model(config: cfg, from: store, backend: spy)
    let cpuModel = try Qwen4Model(config: cfg, from: store, backend: CPUBackend())

    let tokens = (0..<33).map { ($0 * 7 + 3) % cfg.vocabSize }
    let targets = [4, 8, 12, 16, 20, 24, 28, 32]

    var gpuCache: Qwen4Cache? = gpuModel.makeCache(kvPrecision: .float32)
    let deferredOut = try gpuModel.forwardPrefillSuffix(
      suffixTokens: tokens,
      cache: &gpuCache,
      checkpointAtAbsoluteTokenCounts: targets,
      pinnedBoundary: 4,
      deferCheckpointMaterialization: true,
      greedyArgmaxOnly: true
    )
    #expect(deferredOut.capturedCheckpoints.isEmpty)
    // 上限 6 を超える 8 境界では Prefill 途中で 1 回自動フラッシュが走ること
    #expect(spy.downloadBatchCount > 0)
    let materialized = try #require(try gpuCache?.materializeDeferredCheckpoints())
    #expect(materialized.map(\.tokenCount) == targets)
    #expect(materialized.first?.isPinned == true)
    #expect(materialized.dropFirst().allSatisfy { !$0.isPinned })

    var cpuCache: Qwen4Cache? = cpuModel.makeCache(kvPrecision: .float32)
    let immediateOut = try cpuModel.forwardPrefillSuffix(
      suffixTokens: tokens,
      cache: &cpuCache,
      checkpointAtAbsoluteTokenCounts: targets,
      greedyArgmaxOnly: true
    )
    #expect(deferredOut.greedyTokenId == immediateOut.greedyTokenId)
    #expect(materialized.count == immediateOut.capturedCheckpoints.count)

    // 降順で各境界位置（上限 6 を超えて自動フラッシュされた境界を含む）へ巻き戻して後続推論した結果が完全一致すること
    for idx in [7, 3, 0] {
      let targetCount = materialized[idx].tokenCount
      try gpuCache?.rollback(to: targetCount, snapshot: materialized[idx].snapshot)
      try cpuCache?.rollback(
        to: targetCount, snapshot: immediateOut.capturedCheckpoints[idx].snapshot)
      let tail = [11, 29, 43]
      let gTok = try gpuModel.forwardLastTokenGreedy(inputIds: tail, cache: &gpuCache)
      let cTok = try cpuModel.forwardLastTokenGreedy(inputIds: tail, cache: &cpuCache)
      #expect(gTok == cTok)
    }

    gpuCache?.reset()
    gpuCache = nil
    #expect(spy.activeStateAllocationCount == 0)
  }

  @Test(
    "Vision Turn 1 followed by Text Turn 2 in MTP speculative mode preserves live_exact and exact target output"
  )
  func visionMultiTurnSpeculativePreservesLiveMTPAndExactOutput() throws {
    let (cfg, store) = try loadTinyConfigAndStore(withMTP: true)
    let spy = SimulatedVRAMBackendSpy()
    let specModel = try Qwen4Model(config: cfg, from: store, backend: spy)
    let refModel = try Qwen4Model(config: cfg, from: store, backend: CPUBackend())
    let visionEncoder = try makeTinyVisionEncoder(projectionDim: cfg.hiddenSize)
    let tokenizer = try makeTinyTokenizer()
    let redURL = makePPMDataURL(width: 64, height: 64, r: 210, g: 30, b: 30)

    let specEngine = Qwen4ChatEngine(
      modelId: "tiny-vl-spec",
      model: specModel,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      kvPrecision: .float16,
      speculative: true,
      draftTokens: 2
    )
    let refEngine = Qwen4ChatEngine(
      modelId: "tiny-vl-ref",
      model: refModel,
      visionEncoder: visionEncoder,
      tokenizer: tokenizer,
      kvPrecision: .float16,
      promptCacheConfig: Qwen4PromptCacheConfig(enabled: false),
      speculative: false
    )

    let turn1 = [
      OpenAIChatMessage(role: "system", content: "Vision speculative assistant."),
      OpenAIChatMessage(role: "user", content: "Describe red square.", imageURLs: [redURL]),
    ]
    let s1 = try specEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn1,
        temperature: 0.0,
        maxTokens: 5,
        seed: 77,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    let r1 = try refEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn1,
        temperature: 0.0,
        maxTokens: 5,
        seed: 77,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(s1.fullContent == r1.fullContent)

    let turn2 =
      turn1 + [
        OpenAIChatMessage(role: "assistant", content: s1.fullContent),
        OpenAIChatMessage(role: "user", content: "What color was it again?"),
      ]
    spy.resetStats()
    var downloadsBeforeFirstToken: Int? = nil
    let s2 = try specEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn2,
        temperature: 0.0,
        maxTokens: 6,
        seed: 78,
        reasoningEffort: "off"
      )
    ) { ev in
      if downloadsBeforeFirstToken == nil && (ev.contentDelta != nil || ev.reasoningDelta != nil) {
        downloadsBeforeFirstToken = spy.downloadBatchCount
      }
      return true
    }
    let r2 = try refEngine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: turn2,
        temperature: 0.0,
        maxTokens: 6,
        seed: 78,
        reasoningEffort: "off"
      ),
      onEvent: { _ in true }
    )
    #expect(downloadsBeforeFirstToken == 0)
    #expect(specEngine.promptCacheStats().liveHits == 1)
    #expect(s2.fullContent == r2.fullContent)
  }
}
