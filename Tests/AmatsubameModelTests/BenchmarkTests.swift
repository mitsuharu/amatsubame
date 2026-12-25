import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("GGUF Config Extraction & ModelBenchmark Tests")
struct BenchmarkTests {
  @Test("GGUFConfigExtractor reconstructs valid Qwen4Config from GGUF metadata")
  func testGGUFConfigExtractor() throws {
    let tmpDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-gguf-cfg-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let ggufURL = tmpDir.appendingPathComponent("qwen4-meta.gguf")
    let embData = Data(repeating: 0, count: 512 * 64 * 4)
    let entry = try GGUFWriteEntry(
      name: "token_embd.weight",
      shape: try TensorShape([512, 64]),
      quantFormat: .none(.float32),
      data: embData
    )
    let metadata: [(String, GGUFMetadataValue)] = [
      ("general.architecture", .string("qwen4moe")),
      ("qwen4moe.embedding_length", .uint32(64)),
      ("qwen4moe.block_count", .uint32(8)),
      ("qwen4moe.full_attention_interval", .uint32(4)),
      ("qwen4moe.attention.head_count", .uint32(4)),
      ("qwen4moe.attention.head_count_kv", .uint32(2)),
      ("qwen4moe.attention.key_length", .uint32(32)),
      ("qwen4moe.rope.dimension_count", .uint32(8)),
      ("qwen4moe.rope.freq_base", .float32(10_000_000.0)),
      ("qwen4moe.hc_count", .uint32(4)),
      ("qwen4moe.hc_lowrank", .uint32(16)),
      ("qwen4moe.expert_count", .uint32(16)),
      ("qwen4moe.expert_used_count", .uint32(2)),
      ("qwen4moe.expert_feed_forward_length", .uint32(32)),
    ]
    try GGUFWriter.write(entries: [entry], metadata: metadata, to: ggufURL)

    let store = try GGUFWeightStore(url: ggufURL)
    let config = try GGUFConfigExtractor.extract(from: store)
    #expect(config.hiddenSize == 64)
    #expect(config.numHiddenLayers == 8)
    #expect(config.vocabSize == 512)
    #expect(config.fullAttentionLayerIndices == [3, 7])
    #expect(config.linearAttentionLayerIndices == [0, 1, 2, 4, 5, 6])
    #expect(config.numExperts == 16)
    #expect(config.numExpertsPerTok == 2)
    #expect(config.hcCount == 4)
    #expect(config.partialRotaryFactor == 0.25)
  }

  @Test("ModelBenchmark measures TTFT, decode tok/s, offload telemetry, and serializes to JSON")
  func testModelBenchmarkResidentAndOffloaded() throws {
    let fixtureURL = try #require(
      Bundle.module.url(forResource: "tiny-qwen4", withExtension: nil, subdirectory: "Fixtures")
    )
    let configData = try Data(contentsOf: fixtureURL.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(
      url: fixtureURL.appendingPathComponent("model.safetensors")
    )

    let cpu = CPUBackend()
    let gateUpMeta = try #require(
      store.metadata(for: "model.language_model.layers.0.mlp.experts.gate_up_proj")
    )
    let downMeta = try #require(
      store.metadata(for: "model.language_model.layers.0.mlp.experts.down_proj")
    )
    let slabBytes =
      (gateUpMeta.byteLength / config.numExperts) + (downMeta.byteLength / config.numExperts)

    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: UInt64(slabBytes * 16),
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 4,
      missStrategy: .dmaWithCPUFallback
    )
    let offloadManager = try OffloadManager(policy: policy, backend: cpu)
    let context = MoEOffloadContext(offloadManager: offloadManager, cpuFallbackBackend: cpu)
    let model = try Qwen4Model(
      config: config,
      from: store,
      backend: cpu,
      moeOffloadContext: context
    )

    let promptTokens = [1, 17, 42, 7, 128, 2, 19, 88]
    let report = try ModelBenchmark.run(
      model: model,
      config: BenchmarkConfig(promptTokens: promptTokens, decodeTokens: 4, warmupRuns: 1),
      loadDurationMs: 12.5,
      offloadManager: offloadManager
    )

    #expect(report.promptTokenCount == 8)
    #expect(report.decodeTokenCount == 4)
    #expect(report.generatedTokens == [45, 169, 47, 135])
    #expect(report.ttftMs > 0)
    #expect(report.prefillTokensPerSec > 0)
    #expect(report.decodeTokensPerSec > 0)
    #expect(report.offload != nil)
    #expect((report.offload?.cacheMisses ?? 0) > 0)
    #expect((report.offload?.evictions ?? 0) > 0)

    let readable = report.formatHumanReadable()
    #expect(readable.contains("Amatsubame Benchmark Report"))
    #expect(readable.contains("subgroup:"))
    #expect(readable.contains("coopmat16:"))
    #expect(readable.contains("dp4a:"))
    #expect(readable.contains("offload:"))

    let jsonData = try JSONEncoder().encode(report)
    let decoded = try JSONDecoder().decode(BenchmarkReport.self, from: jsonData)
    #expect(decoded == report)
  }

  @Test(
    "forwardLastTokenGreedy matches forwardLastTokenLogits + TokenSampler.argmax across Prefill and Decode"
  )
  func testForwardLastTokenGreedyMatchesLogitsArgmax() throws {
    let fixtureURL = try #require(
      Bundle.module.url(forResource: "tiny-qwen4", withExtension: nil, subdirectory: "Fixtures")
    )
    let configData = try Data(contentsOf: fixtureURL.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(
      url: fixtureURL.appendingPathComponent("model.safetensors")
    )
    let cpu = CPUBackend()
    let model = try Qwen4Model(config: config, from: store, backend: cpu)

    let prompt = [1, 17, 42, 7, 128]
    var logitsCache: Qwen4Cache? = model.makeCache()
    var greedyCache: Qwen4Cache? = model.makeCache()

    var expectedTokens: [Int] = []
    var actualTokens: [Int] = []

    var logitsTok = TokenSampler.argmax(
      try model.forwardLastTokenLogits(inputIds: prompt, cache: &logitsCache))
    var greedyTok = try model.forwardLastTokenGreedy(inputIds: prompt, cache: &greedyCache)
    expectedTokens.append(logitsTok)
    actualTokens.append(greedyTok)

    for _ in 0..<4 {
      logitsTok = TokenSampler.argmax(
        try model.forwardLastTokenLogits(inputIds: [logitsTok], cache: &logitsCache))
      greedyTok = try model.forwardLastTokenGreedy(inputIds: [greedyTok], cache: &greedyCache)
      expectedTokens.append(logitsTok)
      actualTokens.append(greedyTok)
    }
    #expect(actualTokens == expectedTokens)
  }

  @Test("Per-layer hybrid offload (front resident + back offloaded) produces exact parity on CPU")
  func testHybridFrontResidentBackOffloadedCPUParity() throws {
    let fixtureURL = try #require(
      Bundle.module.url(forResource: "tiny-qwen4", withExtension: nil, subdirectory: "Fixtures")
    )
    let configData = try Data(contentsOf: fixtureURL.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(
      url: fixtureURL.appendingPathComponent("model.safetensors")
    )
    let cpu = CPUBackend()

    let gateUpMeta = try #require(
      store.metadata(for: "model.language_model.layers.0.mlp.experts.gate_up_proj")
    )
    let downMeta = try #require(
      store.metadata(for: "model.language_model.layers.0.mlp.experts.down_proj")
    )
    let slabBytes =
      (gateUpMeta.byteLength / config.numExperts) + (downMeta.byteLength / config.numExperts)

    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: UInt64(slabBytes * 16),
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 4,
      missStrategy: .hybridWarmupCPU
    )
    let offloadManager = try OffloadManager(policy: policy, backend: cpu)
    let context = MoEOffloadContext(offloadManager: offloadManager, cpuFallbackBackend: cpu)

    let hybridModel = try Qwen4Model(
      config: config,
      from: store,
      backend: cpu,
      moeOffloadContext: context,
      offloadedMoELayers: Set([2, 3])
    )
    #expect(!hybridModel.layers[0].mlp.isOffloaded)
    #expect(!hybridModel.layers[1].mlp.isOffloaded)
    #expect(hybridModel.layers[2].mlp.isOffloaded)
    #expect(hybridModel.layers[3].mlp.isOffloaded)

    let promptTokens = [1, 17, 42, 7, 128, 2, 19, 88]
    let report = try ModelBenchmark.run(
      model: hybridModel,
      config: BenchmarkConfig(promptTokens: promptTokens, decodeTokens: 4, warmupRuns: 0),
      loadDurationMs: 1.0,
      offloadManager: offloadManager
    )
    #expect(report.generatedTokens == [45, 169, 47, 135])
    #expect((report.offload?.cacheMisses ?? 0) > 0)
  }
}
