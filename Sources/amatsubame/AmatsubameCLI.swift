import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameTokenizer
import AmatsubameVulkan
import AmatsubameWeights
import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

@main
struct AmatsubameCLI {
  static func main() {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.isEmpty || args.contains("--help") || args.contains("-h") {
      printUsage()
      return
    }
    if args.contains("--version") || args.contains("-v") {
      print("\(AmatsubameInfo.name) \(AmatsubameInfo.version)")
      return
    }

    switch args[0] {
    case "inspect":
      do {
        try runInspect(arguments: Array(args.dropFirst()))
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "run":
      do {
        try runGenerate(arguments: Array(args.dropFirst()))
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "bench":
      do {
        try runBench(arguments: Array(args.dropFirst()))
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "serve":
      do {
        try runServe(arguments: Array(args.dropFirst()))
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    default:
      FileHandle.standardError.write(Data("error: unknown command '\(args[0])'\n".utf8))
      printUsage()
      exit(1)
    }
  }

  private static func printUsage() {
    print(
      """
      \(AmatsubameInfo.name) \(AmatsubameInfo.version) (target: \(AmatsubameInfo.targetModel))
      Usage:
        amatsubame inspect <model-dir-or-gguf> [--ple <engram.gguf>] [--tensors]
        amatsubame run <model-dir-or-gguf> (--tokens "1,2,3" | --prompt "text") [--backend cpu|vulkan|auto] [--offload-slabs N] [--kv-precision f32|f16|q8] [--speculative] [--draft-tokens K] [--max-tokens N] [--temp T]
        amatsubame bench <model-dir-or-gguf> [--backend cpu|vulkan|auto] [--prompt-tokens N] [--decode-tokens N] [--offload-slabs N] [--kv-precision f32|f16|q8] [--json]
        amatsubame serve <model-dir-or-gguf> [--host 127.0.0.1] [--port 8080] [--backend cpu|vulkan|auto] [--offload-slabs N] [--kv-precision f32|f16|q8]
        amatsubame --version
        amatsubame --help
      """
    )
  }

  private static func runInspect(arguments: [String]) throws {
    var pathArg: String?
    var plePathArg: String?
    var listTensors = false

    var idx = 0
    while idx < arguments.count {
      let arg = arguments[idx]
      if arg == "--tensors" {
        listTensors = true
      } else if arg == "--ple", idx + 1 < arguments.count {
        idx += 1
        plePathArg = arguments[idx]
      } else if pathArg == nil {
        pathArg = arg
      }
      idx += 1
    }

    guard let targetPath = pathArg else {
      throw WeightsError.noWeightsFound(path: "<missing path argument>")
    }

    let url = URL(fileURLWithPath: targetPath)
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
      throw WeightsError.noWeightsFound(path: targetPath)
    }

    if !isDir.boolValue
      && (url.pathExtension == "gguf" || url.pathExtension == "gguf_file")
    {
      let pleURL = plePathArg.map { URL(fileURLWithPath: $0) }
      let store = try GGUFWeightStore(url: url, pleURL: pleURL)
      printGGUFSummary(store, listTensors: listTensors)
      return
    }

    if isDir.boolValue {
      let configURL = url.appendingPathComponent("config.json")
      if FileManager.default.fileExists(atPath: configURL.path) {
        let configData = try Data(contentsOf: configURL)
        let config = try Qwen4Config.decode(from: configData)
        printConfigSummary(config)
      }
    }

    let store = try SafetensorsWeightStore(url: url)
    printWeightSummary(store, listTensors: listTensors)
  }

  private static func runGenerate(arguments: [String]) throws {
    var modelPath: String?
    var plePath: String?
    var configPath: String?
    var tokensArg: String?
    var promptArg: String?
    var backendName = "cpu"
    var offloadSlabs: Int?
    var missStrategyName = "dma-fallback"
    var maxTokens = 16
    var temperature: Float = 0.0
    var topK = 20
    var topP: Float = 0.95
    var minP: Float = 0.0
    var seed: UInt64 = 42
    var useSpeculative = false
    var draftTokens = 3
    var kvPrecision: KVStoragePrecision = .float32
    var kvPageSize = 16

    var idx = 0
    while idx < arguments.count {
      let arg = arguments[idx]
      switch arg {
      case "--backend":
        idx += 1
        if idx < arguments.count { backendName = arguments[idx].lowercased() }
      case "--ple":
        idx += 1
        if idx < arguments.count { plePath = arguments[idx] }
      case "--config":
        idx += 1
        if idx < arguments.count { configPath = arguments[idx] }
      case "--offload-slabs":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { offloadSlabs = v }
      case "--miss-strategy":
        idx += 1
        if idx < arguments.count { missStrategyName = arguments[idx].lowercased() }
      case "--tokens":
        idx += 1
        if idx < arguments.count { tokensArg = arguments[idx] }
      case "--prompt", "-p":
        idx += 1
        if idx < arguments.count { promptArg = arguments[idx] }
      case "--max-tokens":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { maxTokens = v }
      case "--temp":
        idx += 1
        if idx < arguments.count, let v = Float(arguments[idx]) { temperature = v }
      case "--top-k":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { topK = v }
      case "--top-p":
        idx += 1
        if idx < arguments.count, let v = Float(arguments[idx]) { topP = v }
      case "--min-p":
        idx += 1
        if idx < arguments.count, let v = Float(arguments[idx]) { minP = v }
      case "--seed":
        idx += 1
        if idx < arguments.count, let v = UInt64(arguments[idx]) { seed = v }
      case "--speculative":
        useSpeculative = true
      case "--draft-tokens":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { draftTokens = v }
      case "--kv-precision":
        idx += 1
        if idx < arguments.count,
          let parsed = KVStoragePrecision(rawValue: arguments[idx].lowercased())
        {
          kvPrecision = parsed
        }
      case "--kv-page-size":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { kvPageSize = max(1, v) }
      default:
        if modelPath == nil {
          modelPath = arg
        }
      }
      idx += 1
    }

    guard let path = modelPath else {
      throw WeightsError.noWeightsFound(path: "<missing model directory>")
    }

    let loaded = try loadModelAndConfig(
      path: path,
      plePath: plePath,
      configPath: configPath,
      backendName: backendName,
      offloadSlabs: offloadSlabs,
      missStrategyName: missStrategyName
    )
    let config = loaded.config
    let model = loaded.model
    let dirURL = URL(fileURLWithPath: path)

    let params = SamplingParameters(
      temperature: temperature,
      topK: topK,
      topP: topP,
      minP: minP,
      seed: seed
    )
    var stopIds: Set<Int> = []
    if let eos = config.eosTokenId {
      stopIds.insert(eos)
    }

    if let rawTokens = tokensArg {
      let parts = rawTokens.split(separator: ",")
      let promptTokens = parts.compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
      if useSpeculative {
        let result = try model.generateSpeculative(
          promptTokens: promptTokens,
          maxNewTokens: maxTokens,
          parameters: params,
          speculativeConfig: SpeculativeConfig(draftTokens: draftTokens),
          stopTokenIds: stopIds,
          kvPrecision: kvPrecision,
          kvPageSize: kvPageSize
        )
        print("generated_tokens: \(result.tokens)")
        print(
          "speculative: drafter=\(result.metrics.drafterName) "
            + "accepted=\(result.metrics.acceptedTokens)/\(result.metrics.draftedTokens) "
            + "(\(String(format: "%.1f", result.metrics.acceptanceRate * 100))%) "
            + "tok/step=\(String(format: "%.2f", result.metrics.tokensPerVerifyStep))"
        )
      } else {
        let generated = try model.generate(
          promptTokens: promptTokens,
          maxNewTokens: maxTokens,
          parameters: params,
          stopTokenIds: stopIds,
          kvPrecision: kvPrecision,
          kvPageSize: kvPageSize
        )
        print("generated_tokens: \(generated)")
      }
      return
    }

    guard let prompt = promptArg else {
      throw ModelError.invalidSamplingParameter("Specify --tokens or --prompt.")
    }

    let tokenizer = try loadTokenizer(from: dirURL)
    let promptTokens = tokenizer.encode(prompt, allowSpecial: false)
    if useSpeculative {
      let result = try model.generateSpeculative(
        promptTokens: promptTokens,
        maxNewTokens: maxTokens,
        parameters: params,
        speculativeConfig: SpeculativeConfig(draftTokens: draftTokens),
        stopTokenIds: stopIds,
        kvPrecision: kvPrecision,
        kvPageSize: kvPageSize
      )
      print(tokenizer.decode(result.tokens, skipSpecialTokens: true))
    } else {
      let generated = try model.generate(
        promptTokens: promptTokens,
        maxNewTokens: maxTokens,
        parameters: params,
        stopTokenIds: stopIds,
        kvPrecision: kvPrecision,
        kvPageSize: kvPageSize
      )
      print(tokenizer.decode(generated, skipSpecialTokens: true))
    }
  }

  private static func runBench(arguments: [String]) throws {
    var modelPath: String?
    var plePath: String?
    var configPath: String?
    var backendName = "auto"
    var offloadSlabs: Int?
    var missStrategyName = "dma-fallback"
    var promptTokenCount = 8
    var decodeTokenCount = 8
    var warmupRuns = 1
    var jsonOutput = false
    var kvPrecision: KVStoragePrecision = .float32
    var kvPageSize = 16

    var idx = 0
    while idx < arguments.count {
      let arg = arguments[idx]
      switch arg {
      case "--backend":
        idx += 1
        if idx < arguments.count { backendName = arguments[idx].lowercased() }
      case "--ple":
        idx += 1
        if idx < arguments.count { plePath = arguments[idx] }
      case "--config":
        idx += 1
        if idx < arguments.count { configPath = arguments[idx] }
      case "--offload-slabs":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { offloadSlabs = v }
      case "--miss-strategy":
        idx += 1
        if idx < arguments.count { missStrategyName = arguments[idx].lowercased() }
      case "--prompt-tokens":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { promptTokenCount = max(1, v) }
      case "--decode-tokens":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { decodeTokenCount = max(1, v) }
      case "--warmup":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { warmupRuns = max(0, v) }
      case "--kv-precision":
        idx += 1
        if idx < arguments.count,
          let parsed = KVStoragePrecision(rawValue: arguments[idx].lowercased())
        {
          kvPrecision = parsed
        }
      case "--kv-page-size":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { kvPageSize = max(1, v) }
      case "--json":
        jsonOutput = true
      default:
        if modelPath == nil {
          modelPath = arg
        }
      }
      idx += 1
    }

    guard let path = modelPath else {
      throw WeightsError.noWeightsFound(path: "<missing model path>")
    }

    let loadStart = ProcessInfo.processInfo.systemUptime
    let loaded = try loadModelAndConfig(
      path: path,
      plePath: plePath,
      configPath: configPath,
      backendName: backendName,
      offloadSlabs: offloadSlabs,
      missStrategyName: missStrategyName
    )
    let loadMs = max(0, (ProcessInfo.processInfo.systemUptime - loadStart) * 1000.0)

    let vocab = loaded.config.vocabSize
    let promptTokens = (0..<promptTokenCount).map { i in (i * 17 + 1) % vocab }
    let report = try ModelBenchmark.run(
      model: loaded.model,
      config: BenchmarkConfig(
        promptTokens: promptTokens,
        decodeTokens: decodeTokenCount,
        warmupRuns: warmupRuns,
        kvPrecision: kvPrecision,
        kvPageSize: kvPageSize
      ),
      loadDurationMs: loadMs,
      offloadManager: loaded.offloadManager
    )

    if jsonOutput {
      let encoder = JSONEncoder()
      encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
      let data = try encoder.encode(report)
      if let text = String(data: data, encoding: .utf8) {
        print(text)
      }
    } else {
      print(report.formatHumanReadable())
    }
  }

  private static func runServe(arguments: [String]) throws {
    var modelPath: String?
    var plePath: String?
    var configPath: String?
    var host = "127.0.0.1"
    var port: UInt16 = 8080
    var modelName: String?
    var backendName = "auto"
    var offloadSlabs: Int?
    var missStrategyName = "dma-fallback"
    var kvPrecision: KVStoragePrecision = .float32
    var kvPageSize = 16

    var idx = 0
    while idx < arguments.count {
      let arg = arguments[idx]
      switch arg {
      case "--host":
        idx += 1
        if idx < arguments.count { host = arguments[idx] }
      case "--port":
        idx += 1
        if idx < arguments.count, let v = UInt16(arguments[idx]) { port = v }
      case "--model-name":
        idx += 1
        if idx < arguments.count { modelName = arguments[idx] }
      case "--backend":
        idx += 1
        if idx < arguments.count { backendName = arguments[idx].lowercased() }
      case "--ple":
        idx += 1
        if idx < arguments.count { plePath = arguments[idx] }
      case "--config":
        idx += 1
        if idx < arguments.count { configPath = arguments[idx] }
      case "--offload-slabs":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { offloadSlabs = v }
      case "--miss-strategy":
        idx += 1
        if idx < arguments.count { missStrategyName = arguments[idx].lowercased() }
      case "--kv-precision":
        idx += 1
        if idx < arguments.count,
          let parsed = KVStoragePrecision(rawValue: arguments[idx].lowercased())
        {
          kvPrecision = parsed
        }
      case "--kv-page-size":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { kvPageSize = max(1, v) }
      default:
        if modelPath == nil {
          modelPath = arg
        }
      }
      idx += 1
    }

    guard let path = modelPath else {
      throw WeightsError.noWeightsFound(path: "<missing model path>")
    }

    let loaded = try loadModelAndConfig(
      path: path,
      plePath: plePath,
      configPath: configPath,
      backendName: backendName,
      offloadSlabs: offloadSlabs,
      missStrategyName: missStrategyName
    )
    let dirURL = URL(fileURLWithPath: path)
    let tokenizer = try? loadTokenizer(from: dirURL)
    let resolvedId = modelName ?? dirURL.lastPathComponent
    let engine = Qwen4ChatEngine(
      modelId: resolvedId,
      model: loaded.model,
      tokenizer: tokenizer,
      offloadManager: loaded.offloadManager,
      kvPrecision: kvPrecision,
      kvPageSize: kvPageSize
    )
    let router = OpenAIRouter(engine: engine)
    let server = try OpenAIHTTPServer(host: host, port: port, router: router)

    print(
      "amatsubame OpenAI-compatible server listening on http://\(server.host):\(server.actualPort)"
    )
    print("  web gui: http://\(server.host):\(server.actualPort)/")
    print(
      "  model: \(resolvedId) (backend: \(engine.backendDescription), kv: \(kvPrecision.rawValue))"
    )
    print(
      "  endpoints: GET /, GET /api/metrics, GET /health, GET /v1/models, POST /v1/chat/completions"
    )
    server.runLoop()
  }

  private struct LoadedModel {
    let config: Qwen4Config
    let model: Qwen4Model
    let offloadManager: OffloadManager?
  }

  private static func loadModelAndConfig(
    path: String,
    plePath: String?,
    configPath: String?,
    backendName: String,
    offloadSlabs: Int?,
    missStrategyName: String
  ) throws -> LoadedModel {
    let url = URL(fileURLWithPath: path)
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
      throw WeightsError.noWeightsFound(path: path)
    }

    let store: any WeightStore
    let config: Qwen4Config
    if !isDir.boolValue && (url.pathExtension == "gguf" || url.pathExtension == "gguf_file") {
      let pleURL = plePath.map { URL(fileURLWithPath: $0) }
      let ggufStore = try GGUFWeightStore(url: url, pleURL: pleURL)
      store = ggufStore
      if let configPath {
        let cfgData = try Data(contentsOf: URL(fileURLWithPath: configPath))
        config = try Qwen4Config.decode(from: cfgData)
      } else {
        config = try GGUFConfigExtractor.extract(from: ggufStore)
      }
    } else {
      let cfgURL =
        configPath.map { URL(fileURLWithPath: $0) }
        ?? url.appendingPathComponent("config.json")
      config = try Qwen4Config.decode(from: try Data(contentsOf: cfgURL))
      store = try SafetensorsWeightStore(url: url)
    }

    let backend: any ComputeBackend
    switch backendName {
    case "cpu":
      backend = CPUBackend()
    case "vulkan":
      backend = try VulkanBackend()
    case "auto":
      if VulkanDevice.isSupportedPlatform, let vk = try? VulkanBackend() {
        backend = vk
      } else {
        backend = CPUBackend()
      }
    default:
      throw ModelError.invalidSamplingParameter(
        "Unknown --backend '\(backendName)'. Use cpu, vulkan, or auto."
      )
    }

    var offloadManager: OffloadManager?
    var offloadContext: MoEOffloadContext?
    if let slabCount = offloadSlabs,
      let gateUpMeta = store.metadata(
        for: "model.language_model.layers.0.mlp.experts.gate_up_proj"
      ),
      let downMeta = store.metadata(
        for: "model.language_model.layers.0.mlp.experts.down_proj"
      )
    {
      let slabBytes =
        (gateUpMeta.byteLength / config.numExperts) + (downMeta.byteLength / config.numExperts)
      let strategy: ExpertMissStrategy
      switch missStrategyName {
      case "dma": strategy = .dmaToVRAM
      case "hybrid": strategy = .hybridCPUFallback
      case "dma-fallback": strategy = .dmaWithCPUFallback
      default:
        throw ModelError.invalidSamplingParameter(
          "Unknown --miss-strategy '\(missStrategyName)'. Use dma, hybrid, or dma-fallback."
        )
      }
      let policy = try OffloadPolicy(
        totalVRAMBudgetBytes: UInt64(slabBytes) * UInt64(max(slabCount, 1)) * 4,
        residentReserveBytes: 0,
        expertSlabBytes: slabBytes,
        expertSlabCount: slabCount,
        missStrategy: strategy,
        engramStorageTier: .ram
      )
      let manager = try OffloadManager(policy: policy, backend: backend)
      offloadManager = manager
      offloadContext = MoEOffloadContext(offloadManager: manager, cpuFallbackBackend: CPUBackend())
    }

    let model = try Qwen4Model(
      config: config,
      from: store,
      backend: backend,
      moeOffloadContext: offloadContext
    )
    return LoadedModel(config: config, model: model, offloadManager: offloadManager)
  }

  private static func loadTokenizer(from dirURL: URL) throws -> BPETokenizer {
    let tiktokenURL = dirURL.appendingPathComponent("tiktoken.model")
    if FileManager.default.fileExists(atPath: tiktokenURL.path) {
      return try BPETokenizer.loadTiktoken(contentsOf: tiktokenURL)
    }
    let jsonURL = dirURL.appendingPathComponent("tokenizer.json")
    if FileManager.default.fileExists(atPath: jsonURL.path) {
      return try BPETokenizer.loadHuggingFaceJSON(data: try Data(contentsOf: jsonURL))
    }
    throw TokenizerError.invalidTokenizerJSON(
      "Neither tiktoken.model nor tokenizer.json found in '\(dirURL.path)'."
    )
  }

  private static func printConfigSummary(_ config: Qwen4Config) {
    let linearCount = config.linearAttentionLayerIndices.count
    let fullCount = config.fullAttentionLayerIndices.count
    let ssmTotalMB = Double(config.ssmStateBytesPerLayer * linearCount) / (1024 * 1024)
    print("Model Config (\(config.modelType)):")
    print("  hidden_size: \(config.hiddenSize), vocab_size: \(config.vocabSize)")
    print("  layers: \(config.numHiddenLayers) (\(linearCount) linear + \(fullCount) full)")
    print("  hyper_connections: \(config.hcCount) streams (width \(config.hyperConnectionWidth))")
    print("  moe: \(config.numExperts) experts (top-\(config.numExpertsPerTok))")
    print("  ple_layers (0-based): \(config.zeroBasedPLELayerIndices)")
    print("  ssm_state_total: \(formatFixed2(ssmTotalMB)) MiB")
  }

  private static func printGGUFSummary(_ store: GGUFWeightStore, listTensors: Bool) {
    print("GGUF Store (arch: \(store.architecture ?? "unknown")):")
    print("  files: \(store.files.count)")
    printGenericStoreSummary(store, listTensors: listTensors)
  }

  private static func printWeightSummary(_ store: SafetensorsWeightStore, listTensors: Bool) {
    print("Safetensors Store:")
    print("  shards: \(store.shardNames.count)")
    printGenericStoreSummary(store, listTensors: listTensors)
  }

  private static func printGenericStoreSummary(_ store: any WeightStore, listTensors: Bool) {
    var formatCounts: [String: Int] = [:]
    for name in store.tensorNames {
      if let meta = store.metadata(for: name) {
        formatCounts[meta.quantFormat.displayName, default: 0] += 1
      }
    }
    let totalMiB = Double(store.totalWeightBytes) / (1024 * 1024)
    print("  tensors: \(store.tensorNames.count)")
    print("  total_bytes: \(store.totalWeightBytes) (\(formatFixed2(totalMiB)) MiB)")
    let breakdown = formatCounts.keys.sorted().map { "\($0): \(formatCounts[$0] ?? 0)" }
    print("  formats: \(breakdown.joined(separator: ", "))")

    if listTensors {
      for name in store.tensorNames {
        if let meta = store.metadata(for: name) {
          print("  - \(meta.name): \(meta.quantFormat.displayName) \(meta.shape)")
        }
      }
    }
  }

  private static func formatFixed2(_ value: Double) -> String {
    let scaled = Int((value * 100.0).rounded())
    let whole = scaled / 100
    let frac = abs(scaled % 100)
    let fracText = frac < 10 ? "0\(frac)" : "\(frac)"
    return "\(whole).\(fracText)"
  }
}
