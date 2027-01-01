import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameMetal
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
    let rawArgs = Array(CommandLine.arguments.dropFirst())
    // macOS Finder / LaunchServices 起動時に付与される `-psn_*` 引数を無視する。
    let args = rawArgs.filter { !$0.hasPrefix("-psn_") }
    if args.isEmpty {
      #if os(macOS)
        let isAppBundle = Bundle.main.bundleURL.pathExtension.lowercased() == "app"
      #else
        let isAppBundle = false
      #endif
      let isStandaloneWindowsConsole = StudioAutoLaunchPolicy.isStandaloneWindowsConsole()
      if StudioAutoLaunchPolicy.shouldLaunchStudioOnEmptyArguments(
        isMacOSAppBundle: isAppBundle,
        isStandaloneWindowsConsole: isStandaloneWindowsConsole
      ) {
        if isStandaloneWindowsConsole {
          StudioAutoLaunchPolicy.hideWindowsConsoleWindowIfPresent()
        }
        registerVulkanTelemetryProvider()
        do {
          try runServe(
            arguments: [],
            defaultLaunchMode: .window,
            consoleHiddenForStandaloneLaunch: isStandaloneWindowsConsole
          )
        } catch {
          if isStandaloneWindowsConsole {
            StudioAutoLaunchPolicy.showWindowsConsoleWindowIfPresent()
            StudioAutoLaunchPolicy.presentWindowsLaunchError("\(error)")
          }
          FileHandle.standardError.write(Data("error: \(error)\n".utf8))
          exit(1)
        }
        return
      }
      printUsage()
      return
    }
    if args.contains("--help") || args.contains("-h") {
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
      registerVulkanTelemetryProvider()
      do {
        try runGenerate(arguments: Array(args.dropFirst()))
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "bench":
      registerVulkanTelemetryProvider()
      do {
        try runBench(arguments: Array(args.dropFirst()))
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "serve":
      registerVulkanTelemetryProvider()
      do {
        try runServe(arguments: Array(args.dropFirst()), defaultLaunchMode: .headless)
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "app":
      let appArgs = Array(args.dropFirst())
      let isStandaloneWindowsConsole =
        !appArgs.contains("--no-open") && StudioAutoLaunchPolicy.isStandaloneWindowsConsole()
      if isStandaloneWindowsConsole {
        StudioAutoLaunchPolicy.hideWindowsConsoleWindowIfPresent()
      }
      registerVulkanTelemetryProvider()
      do {
        try runServe(
          arguments: appArgs,
          defaultLaunchMode: .window,
          consoleHiddenForStandaloneLaunch: isStandaloneWindowsConsole
        )
      } catch {
        if isStandaloneWindowsConsole {
          StudioAutoLaunchPolicy.showWindowsConsoleWindowIfPresent()
          StudioAutoLaunchPolicy.presentWindowsLaunchError("\(error)")
        }
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "dsh-config":
      runDSHConfig(arguments: Array(args.dropFirst()))
    case "harness-config":
      runHarnessConfig(arguments: Array(args.dropFirst()))
    case "update":
      do {
        try runSelfUpdate(arguments: Array(args.dropFirst()))
      } catch {
        FileHandle.standardError.write(Data("error: \(error)\n".utf8))
        exit(1)
      }
    case "uninstall":
      do {
        try runUninstall(arguments: Array(args.dropFirst()))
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
        amatsubame run <model-dir-or-gguf> (--tokens "1,2,3" | --prompt "text") [--image <img.png>] [--mmproj <mmproj.gguf>] [--backend cpu|vulkan|metal|auto] [--gpus all|<uuid1,uuid2>] [--vram-budget MiB] [--resident-layers N] [--offload-slabs N] [--miss-strategy hybrid-warmup|dma-fallback|hybrid|dma] [--kv-precision f32|f16|q8] [--speculative] [--draft-tokens K] [--adaptive-draft] [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--min-p P] [--presence-penalty P] [--frequency-penalty F] [--repetition-penalty R] [--seed S]
        amatsubame bench <model-dir-or-gguf> [--backend cpu|vulkan|metal|auto] [--gpus all|<uuid1,uuid2>] [--vram-budget MiB] [--resident-layers N] [--prompt-tokens N] [--decode-tokens N] [--offload-slabs N] [--miss-strategy hybrid-warmup|dma-fallback|hybrid|dma] [--kv-precision f32|f16|q8] [--speculative] [--draft-tokens K] [--adaptive-draft] [--json]
        amatsubame serve [model-dir-or-gguf] [--mmproj <mmproj.gguf>] [--models-dir <dir>] [--host 127.0.0.1] [--port 8080] [--open|--window] [--tray] [--tray-hotkey <ctrl+alt+a|none>] [--backend cpu|vulkan|metal|auto] [--gpus all|<uuid1,uuid2>] [--vram-budget MiB] [--resident-layers N] [--offload-slabs N] [--miss-strategy hybrid-warmup|dma-fallback|hybrid|dma] [--kv-precision f32|f16|q8] [--speculative] [--draft-tokens K]
        amatsubame app [model-dir-or-gguf] [--mmproj <mmproj.gguf>] [--models-dir <dir>] [--host 127.0.0.1] [--port 8080] [--window|--browser|--no-open] [--window-width W] [--window-height H] [--keep-alive] [--tray] [--tray-hotkey <ctrl+alt+a|none>] [--gpus all|<uuid1,uuid2>]
        amatsubame dsh-config [--host 127.0.0.1] [--port 8080] [--model Qwen4-35B-A3B-UD-Q4_K_M]
        amatsubame harness-config [dsh|codex|opencode|continue|aider|cline] [--host 127.0.0.1] [--port 8080] [--model Qwen4-35B-A3B-UD-Q4_K_M]
        amatsubame update [--channel stable|nightly] [--ref <vX.Y.Z>] [--prebuilt|--source] [--repo <source-repo-dir>]
        amatsubame uninstall [--repo <source-repo-dir>] [--yes]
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

    let ggufURLs = try discoverGGUFFiles(at: url, isDirectory: isDir.boolValue, plePath: plePathArg)
    if !ggufURLs.isEmpty {
      let store = try GGUFWeightStore(urls: ggufURLs)
      if let extracted = try? GGUFConfigExtractor.extract(from: store) {
        printConfigSummary(extracted)
      }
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
    var mmprojPath: String?
    var imagePaths: [String] = []
    var configPath: String?
    var tokensArg: String?
    var promptArg: String?
    var backendName = "cpu"
    var offloadSlabs: Int?
    var vramBudgetMiB: Int?
    var residentLayers: Int?
    var missStrategyName = "hybrid-warmup"
    var maxTokens = 16
    var temperature: Float = 0.0
    var topK = 20
    var topP: Float = 0.95
    var minP: Float = 0.0
    var presencePenalty: Float = 0.0
    var frequencyPenalty: Float = 0.0
    var repetitionPenalty: Float = 1.0
    var seed: UInt64 = 42
    var useSpeculative = false
    var draftTokens = 3
    var adaptiveDraft = false
    var kvPrecision: KVStoragePrecision = .float32
    var kvPageSize = 16
    var cliGPUPlacement = false
    var cliGPUUUIDs: [String]?

    var idx = 0
    while idx < arguments.count {
      let arg = arguments[idx]
      switch arg {
      case "--backend":
        idx += 1
        if idx < arguments.count { backendName = arguments[idx].lowercased() }
      case "--gpus":
        idx += 1
        if idx < arguments.count {
          cliGPUPlacement = true
          cliGPUUUIDs = try GPUPlacement.parseSelectionFlag(arguments[idx])
        }
      case "--ple":
        idx += 1
        if idx < arguments.count { plePath = arguments[idx] }
      case "--mmproj":
        idx += 1
        if idx < arguments.count { mmprojPath = arguments[idx] }
      case "--image", "-i":
        idx += 1
        if idx < arguments.count { imagePaths.append(arguments[idx]) }
      case "--config":
        idx += 1
        if idx < arguments.count { configPath = arguments[idx] }
      case "--offload-slabs":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { offloadSlabs = v }
      case "--vram-budget":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]), v > 0 { vramBudgetMiB = v }
      case "--resident-layers":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]), v >= 0 { residentLayers = v }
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
      case "--presence-penalty":
        idx += 1
        if idx < arguments.count, let v = Float(arguments[idx]) { presencePenalty = v }
      case "--frequency-penalty":
        idx += 1
        if idx < arguments.count, let v = Float(arguments[idx]) { frequencyPenalty = v }
      case "--repetition-penalty":
        idx += 1
        if idx < arguments.count, let v = Float(arguments[idx]) { repetitionPenalty = v }
      case "--seed":
        idx += 1
        if idx < arguments.count, let v = UInt64(arguments[idx]) { seed = v }
      case "--speculative":
        useSpeculative = true
      case "--adaptive-draft":
        adaptiveDraft = true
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

    // CLI でも `--gpus` 未指定かつ単 GPU 手動制約（`--vram-budget` 等）がない場合は
    // `serve` と同じく全独立 GPU を自動活用する。
    let hasSingleGPUOverride =
      (vramBudgetMiB != nil || residentLayers != nil || offloadSlabs != nil)
    let useAutoPlacement = cliGPUPlacement || (backendName != "cpu" && !hasSingleGPUOverride)
    let cliPlacementSettings: EngineLoadSettings? =
      useAutoPlacement
      ? EngineLoadSettings(backend: backendName, gpuUUIDs: cliGPUUUIDs)
      : nil
    let loaded = try loadModelAndConfig(
      path: path,
      plePath: plePath,
      configPath: configPath,
      backendName: backendName,
      studioSettings: cliPlacementSettings,
      offloadSlabs: offloadSlabs,
      missStrategyName: missStrategyName,
      kvPrecision: kvPrecision,
      vramBudgetMiB: vramBudgetMiB,
      residentLayers: residentLayers,
      reserveVisionMMProjPath: mmprojPath,
      shouldDiscoverVision: !imagePaths.isEmpty
    )
    defer { loaded.model.flushPipelineCachesToDisk() }
    let config = loaded.config
    let model = loaded.model
    let dirURL = URL(fileURLWithPath: path)

    let params = SamplingParameters(
      temperature: temperature,
      topK: topK,
      topP: topP,
      minP: minP,
      presencePenalty: presencePenalty,
      frequencyPenalty: frequencyPenalty,
      repetitionPenalty: repetitionPenalty,
      seed: seed
    )
    try params.validate()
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
          speculativeConfig: SpeculativeConfig(
            draftTokens: draftTokens,
            adaptiveDraft: adaptiveDraft
          ),
          stopTokenIds: stopIds,
          kvPrecision: kvPrecision,
          kvPageSize: kvPageSize
        )
        print("generated_tokens: \(result.tokens)")
        let acceptPct = String(format: "%.1f", result.metrics.acceptanceRate * 100)
        let tokPerStep = String(format: "%.2f", result.metrics.tokensPerVerifyStep)
        print(
          "speculative: drafter=\(result.metrics.drafterName) "
            + "accepted=\(result.metrics.acceptedTokens)/\(result.metrics.draftedTokens) "
            + "(\(acceptPct)%) tok/step=\(tokPerStep)"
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

    let tokenizer = try loadTokenizer(from: dirURL, ggufStore: loaded.ggufStore)
    if !imagePaths.isEmpty {
      guard
        let visionEncoder = try loadVisionEncoderIfAvailable(
          modelPath: path,
          explicitMMProjPath: mmprojPath,
          loaded: loaded
        )
      else {
        throw ModelError.invalidSamplingParameter(
          "Image input requires a vision encoder (mmproj GGUF). Pass --mmproj <mmproj.gguf> or place mmproj-*.gguf near the model."
        )
      }
      var encodedImages: [EncodedVisionImage] = []
      var tokenCounts: [Int] = []
      for imgPath in imagePaths {
        let imgData = try Data(contentsOf: URL(fileURLWithPath: imgPath))
        let decoded = try ImageDecoder.decode(imgData)
        let encoded = try visionEncoder.encode(image: decoded)
        encodedImages.append(encoded)
        tokenCounts.append(encoded.tokenCount)
      }
      let chatEncoder = Qwen4ChatEncoder()
      let rendered = try chatEncoder.renderTokensWithBoundaries(
        messages: [ChatMessage(role: .user, content: prompt, imageTokenCounts: tokenCounts)],
        using: tokenizer,
        addGenerationPrompt: true,
        enableThinking: false
      )
      guard rendered.visionPadRanges.count == encodedImages.count else {
        throw ModelError.invalidSamplingParameter("Vision pad range mismatch.")
      }
      let injections = zip(rendered.visionPadRanges, encodedImages).map { range, enc in
        VisionEmbeddingInjection(
          startIndex: range.lowerBound,
          tokenCount: enc.tokenCount,
          embeddings: enc.embeddings
        )
      }
      if let imEnd = tokenizer.specialTokens[Qwen4ChatEncoder.imEnd] {
        stopIds.insert(imEnd)
      }
      var cache: Qwen4Cache? = model.makeCache(kvPrecision: kvPrecision, kvPageSize: kvPageSize)
      let isGreedy = (params.temperature == 0 || params.topK == 1)
      let penaltyCfg = params.logitPenaltyConfig
      var generatedCounts: [Int: Int] = [:]
      var rng = SeededGenerator(seed: params.seed)
      let prefill = try model.forwardPrefillSuffix(
        suffixTokens: rendered.tokens,
        cache: &cache,
        greedyArgmaxOnly: isGreedy,
        embeddingInjections: injections
      )
      var nextToken: Int
      if isGreedy, let g = prefill.greedyTokenId {
        nextToken = g
      } else {
        nextToken = try TokenSampler.sample(
          logits: prefill.lastTokenLogits, parameters: params, generator: &rng
        )
      }
      var generated: [Int] = []
      for step in 0..<maxTokens {
        if stopIds.contains(nextToken) { break }
        generated.append(nextToken)
        if penaltyCfg.isActive {
          generatedCounts[nextToken, default: 0] += 1
        }
        if step + 1 < maxTokens {
          if isGreedy && !penaltyCfg.isActive {
            nextToken = try model.forwardLastTokenGreedy(inputIds: [nextToken], cache: &cache)
          } else {
            nextToken = try model.forwardLastTokenSampled(
              inputIds: [nextToken],
              cache: &cache,
              parameters: params,
              generator: &rng,
              penaltyTokenCounts: generatedCounts
            )
          }
        }
      }
      print(tokenizer.decode(generated, skipSpecialTokens: true))
      return
    }

    let promptTokens = tokenizer.encode(prompt, allowSpecial: false)
    if useSpeculative {
      let result = try model.generateSpeculative(
        promptTokens: promptTokens,
        maxNewTokens: maxTokens,
        parameters: params,
        speculativeConfig: SpeculativeConfig(
          draftTokens: draftTokens,
          adaptiveDraft: adaptiveDraft
        ),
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
    var vramBudgetMiB: Int?
    var residentLayers: Int?
    var missStrategyName = "hybrid-warmup"
    var promptTokenCount = 8
    var decodeTokenCount = 8
    var warmupRuns = 1
    var jsonOutput = false
    var kvPrecision: KVStoragePrecision = .float32
    var kvPageSize = 16
    var useSpeculative = false
    var draftTokens = 3
    var adaptiveDraft = false
    var cliGPUPlacement = false
    var cliGPUUUIDs: [String]?

    var idx = 0
    while idx < arguments.count {
      let arg = arguments[idx]
      switch arg {
      case "--backend":
        idx += 1
        if idx < arguments.count { backendName = arguments[idx].lowercased() }
      case "--gpus":
        idx += 1
        if idx < arguments.count {
          cliGPUPlacement = true
          cliGPUUUIDs = try GPUPlacement.parseSelectionFlag(arguments[idx])
        }
      case "--ple":
        idx += 1
        if idx < arguments.count { plePath = arguments[idx] }
      case "--config":
        idx += 1
        if idx < arguments.count { configPath = arguments[idx] }
      case "--offload-slabs":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { offloadSlabs = v }
      case "--vram-budget":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]), v > 0 { vramBudgetMiB = v }
      case "--resident-layers":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]), v >= 0 { residentLayers = v }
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
      case "--speculative":
        useSpeculative = true
      case "--adaptive-draft":
        adaptiveDraft = true
      case "--draft-tokens":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { draftTokens = max(1, v) }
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

    let loadStart = BackendProfileCounters.seconds
    let hasSingleGPUOverride =
      (vramBudgetMiB != nil || residentLayers != nil || offloadSlabs != nil)
    let useAutoPlacement = cliGPUPlacement || (backendName != "cpu" && !hasSingleGPUOverride)
    let cliPlacementSettings: EngineLoadSettings? =
      useAutoPlacement
      ? EngineLoadSettings(backend: backendName, gpuUUIDs: cliGPUUUIDs)
      : nil
    let loaded = try loadModelAndConfig(
      path: path,
      plePath: plePath,
      configPath: configPath,
      backendName: backendName,
      studioSettings: cliPlacementSettings,
      offloadSlabs: offloadSlabs,
      missStrategyName: missStrategyName,
      kvPrecision: kvPrecision,
      vramBudgetMiB: vramBudgetMiB,
      residentLayers: residentLayers
    )
    let loadMs = max(0, (BackendProfileCounters.seconds - loadStart) * 1000.0)

    let vocab = loaded.config.vocabSize
    let promptTokens = (0..<promptTokenCount).map { i in (i * 17 + 1) % vocab }
    if let file = ProcessInfo.processInfo.environment["AMATSUBAME_BENCH_LOGITS"] {
      var cache: Qwen4Cache? = loaded.model.makeCache(
        kvPrecision: kvPrecision, kvPageSize: kvPageSize)
      let logits = try loaded.model.forwardLastTokenLogits(inputIds: promptTokens, cache: &cache)
      try logits.withUnsafeBytes {
        try Data($0).write(to: URL(fileURLWithPath: file), options: .withoutOverwriting)
      }
    }
    let report = try ModelBenchmark.run(
      model: loaded.model,
      config: BenchmarkConfig(
        promptTokens: promptTokens,
        decodeTokens: decodeTokenCount,
        warmupRuns: warmupRuns,
        kvPrecision: kvPrecision,
        kvPageSize: kvPageSize,
        speculative: useSpeculative,
        draftTokens: draftTokens,
        adaptiveDraft: adaptiveDraft
      ),
      loadDurationMs: loadMs,
      offloadManager: loaded.offloadManager
    )
    loaded.model.flushPipelineCachesToDisk()

    if jsonOutput {
      let encoder = JSONEncoder()
      encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
      let data = try encoder.encode(report)
      if let text = String(data: data, encoding: .utf8) {
        print(text)
      }
    } else {
      if let summary = loaded.deviceSummary {
        print("gpu_placement: \(summary)")
      }
      print(report.formatHumanReadable())
    }
  }

  private static func runServe(
    arguments: [String],
    defaultLaunchMode: StudioLaunchMode,
    consoleHiddenForStandaloneLaunch: Bool = false
  ) throws {
    var modelPath: String?
    var plePath: String?
    var mmprojPath: String?
    var configPath: String?
    var host = "127.0.0.1"
    var port: UInt16 = 8080
    var modelName: String?
    var extraModelsDirs: [String] = []
    var openWindowFlag = false
    var openBrowserFlag = false
    var noOpenFlag = false
    var windowWidth = 1360
    var windowHeight = 880
    var keepAliveAfterWindowClose = false
    var trayMode = false
    var trayHotkeySpec: TrayHotkeySpec? = .defaultQuickLaunch
    var hasEngineOverride = false
    var backendName = "auto"
    var gpuUUIDs: [String]?
    var offloadSlabs: Int?
    var vramBudgetMiB: Int?
    var residentLayers: Int?
    var missStrategyName = "hybrid-warmup"
    var kvPrecision: KVStoragePrecision = .float32
    var kvPageSize = 16
    var useSpeculative = false
    var draftTokens = 3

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
      case "--models-dir":
        idx += 1
        if idx < arguments.count { extraModelsDirs.append(arguments[idx]) }
      case "--window":
        openWindowFlag = true
        openBrowserFlag = false
        noOpenFlag = false
      case "--open", "--browser":
        openBrowserFlag = true
        openWindowFlag = false
        noOpenFlag = false
      case "--no-open":
        noOpenFlag = true
        openWindowFlag = false
        openBrowserFlag = false
      case "--window-width":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { windowWidth = max(640, v) }
      case "--window-height":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) { windowHeight = max(480, v) }
      case "--keep-alive":
        keepAliveAfterWindowClose = true
      case "--tray":
        trayMode = true
      case "--tray-hotkey":
        idx += 1
        if idx < arguments.count {
          trayHotkeySpec = try TrayHotkeySpec.parse(arguments[idx])
        } else {
          throw TrayHotkeyError.invalidFormat("")
        }
      case "--backend":
        idx += 1
        if idx < arguments.count {
          backendName = arguments[idx].lowercased()
          hasEngineOverride = true
        }
      case "--gpus":
        idx += 1
        if idx < arguments.count {
          gpuUUIDs = try GPUPlacement.parseSelectionFlag(arguments[idx])
          hasEngineOverride = true
        }
      case "--ple":
        idx += 1
        if idx < arguments.count { plePath = arguments[idx] }
      case "--mmproj":
        idx += 1
        if idx < arguments.count { mmprojPath = arguments[idx] }
      case "--config":
        idx += 1
        if idx < arguments.count { configPath = arguments[idx] }
      case "--offload-slabs":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) {
          offloadSlabs = v
          hasEngineOverride = true
        }
      case "--vram-budget":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]), v > 0 { vramBudgetMiB = v }
      case "--resident-layers":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]), v >= 0 { residentLayers = v }
      case "--miss-strategy":
        idx += 1
        if idx < arguments.count {
          missStrategyName = arguments[idx].lowercased()
          hasEngineOverride = true
        }
      case "--kv-precision":
        idx += 1
        if idx < arguments.count,
          let parsed = KVStoragePrecision(rawValue: arguments[idx].lowercased())
        {
          kvPrecision = parsed
          hasEngineOverride = true
        }
      case "--kv-page-size":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) {
          kvPageSize = max(1, v)
          hasEngineOverride = true
        }
      case "--speculative":
        useSpeculative = true
        hasEngineOverride = true
      case "--draft-tokens":
        idx += 1
        if idx < arguments.count, let v = Int(arguments[idx]) {
          draftTokens = max(1, v)
          hasEngineOverride = true
        }
      default:
        if modelPath == nil, !arg.hasPrefix("-") {
          modelPath = arg
        }
      }
      idx += 1
    }

    if let modelPath {
      let parentDir = URL(fileURLWithPath: modelPath).deletingLastPathComponent().path
      if !parentDir.isEmpty {
        extraModelsDirs.append(parentDir)
      }
    }

    let initialEngineOverride: EngineLoadSettings? =
      hasEngineOverride
      ? EngineLoadSettings(
        backend: backendName,
        gpuUUIDs: gpuUUIDs,
        offloadSlabs: offloadSlabs,
        missStrategy: missStrategyName,
        kvPrecision: kvPrecision.rawValue,
        kvPageSize: kvPageSize,
        speculative: useSpeculative,
        draftTokens: draftTokens
      )
      : nil

    let settingsStore = AppSettingsStore(
      extraModelsDirs: extraModelsDirs,
      initialEngineOverrides: initialEngineOverride
    )

    let fixedVRAMBudgetMiB = vramBudgetMiB
    let fixedResidentLayers = residentLayers
    let backendLoader: ModelSessionManager.ProgressBackendLoader = { req, eng, reportProgress in
      let resolvedKV = KVStoragePrecision(rawValue: eng.kvPrecision.lowercased()) ?? .float32
      let loaded = try loadModelAndConfig(
        path: req.path,
        plePath: req.plePath,
        configPath: req.configPath,
        backendName: eng.backend.lowercased(),
        studioSettings: eng,
        offloadSlabs: eng.offloadSlabs,
        missStrategyName: eng.missStrategy.lowercased(),
        kvPrecision: resolvedKV,
        vramBudgetMiB: fixedVRAMBudgetMiB,
        residentLayers: fixedResidentLayers,
        reserveVisionMMProjPath: req.mmprojPath,
        shouldDiscoverVision: true,
        onProgress: { completed, total, detail in
          let frac = total > 0 ? (Double(completed) / Double(total)) * 0.90 : 0.1
          reportProgress(frac, detail)
        }
      )
      reportProgress(0.92, "Loading tokenizer & vision encoder...")
      let dirURL = URL(fileURLWithPath: req.path)
      let tokenizer = try? loadTokenizer(from: dirURL, ggufStore: loaded.ggufStore)
      let visionEncoder = try loadVisionEncoderIfAvailable(
        modelPath: req.path,
        explicitMMProjPath: req.mmprojPath,
        loaded: loaded
      )
      reportProgress(0.99, "Finalizing inference engine...")
      let resolvedId = req.modelName ?? ModelSessionManager.displayModelName(for: req.path)
      let disableDiskCache =
        ProcessInfo.processInfo.environment["AMATSUBAME_DISABLE_DISK_PROMPT_CACHE"] == "1"
      let diskCacheDir: URL?
      if disableDiskCache {
        diskCacheDir = nil
      } else if let custom = ProcessInfo.processInfo.environment["AMATSUBAME_PROMPT_CACHE_DIR"],
        !custom.isEmpty
      {
        diskCacheDir = URL(fileURLWithPath: custom, isDirectory: true)
      } else {
        diskCacheDir = PromptCacheDiskStore.defaultCacheDirectory()
      }
      let promptCacheConfig = Qwen4PromptCacheConfig(
        diskCacheDirectory: diskCacheDir
      )
      return Qwen4ChatEngine(
        modelId: resolvedId,
        model: loaded.model,
        visionEncoder: visionEncoder,
        deviceSummary: loaded.deviceSummary,
        tokenizer: tokenizer,
        offloadManager: loaded.offloadManager,
        kvPrecision: resolvedKV,
        kvPageSize: eng.kvPageSize,
        promptCacheConfig: promptCacheConfig,
        speculative: eng.speculative,
        draftTokens: eng.draftTokens,
        speculativeSettingsProvider: {
          let current = settingsStore.current().engine
          return (current.speculative, current.draftTokens)
        }
      )
    }

    let sessionManager = ModelSessionManager(
      settingsStore: settingsStore,
      serverHost: host,
      serverPort: port,
      progressLoader: backendLoader
    )

    if let path = modelPath {
      let effectiveEngine = initialEngineOverride ?? settingsStore.current().engine
      let state = try sessionManager.loadModel(
        request: ModelLoadRequest(
          path: path,
          modelName: modelName,
          plePath: plePath,
          mmprojPath: mmprojPath,
          configPath: configPath,
          engine: effectiveEngine
        ),
        asyncLoad: false
      )
      if state.status == "error", let err = state.lastError {
        throw ModelError.invalidSamplingParameter(err)
      }
    }

    let router = OpenAIRouter(sessionManager: sessionManager)
    let server = try OpenAIHTTPServer(host: host, port: port, router: router)
    sessionManager.setServerBinding(host: server.host, port: server.actualPort)

    let browserHost = (server.host == "0.0.0.0") ? "127.0.0.1" : server.host
    let studioURL = "http://\(browserHost):\(server.actualPort)/"
    print(
      "amatsubame Studio & OpenAI-compatible server listening on http://\(server.host):\(server.actualPort)"
    )
    print("  Studio Web App: \(studioURL)")
    if sessionManager.hasLoadedModel {
      print(
        "  loaded model: \(sessionManager.modelId) (backend: \(sessionManager.backendDescription))"
      )
    } else {
      print("  mode: standby (no model loaded yet — open Studio UI to load or download a model)")
    }
    print("  models dirs: \(settingsStore.current().modelsDirs.joined(separator: ", "))")
    if server.host == "0.0.0.0" {
      let ips = ModelSessionManager.discoverLANIPv4Addresses()
      if !ips.isEmpty {
        print(
          "  LAN endpoints: \(ips.map { "http://\($0):\(server.actualPort)/v1" }.joined(separator: ", "))"
        )
      }
    }
    print(
      "  OpenAI API: GET /v1/models, POST /v1/chat/completions, POST /v1/responses, GET /health, GET /api/harness/dsh-config"
    )

    let launchMode = StudioLaunchMode.resolve(
      defaultMode: defaultLaunchMode,
      openWindowFlag: openWindowFlag,
      openBrowserFlag: openBrowserFlag,
      noOpenFlag: noOpenFlag
    )

    if trayMode {
      server.startInBackground()
      let apiBaseURL = "http://\(browserHost):\(server.actualPort)/v1"
      let winConfig = DesktopWindowConfig(
        url: studioURL,
        width: windowWidth,
        height: windowHeight,
        keepServerAliveAfterWindowClose: true
      )
      let openAction: @Sendable () -> Void
      if launchMode == .browser {
        openAction = { DesktopWindowLauncher.openInDefaultBrowser(studioURL) }
      } else {
        openAction = SystemTrayHost.defaultOpenStudioAction(config: winConfig)
      }
      let trayConfig = SystemTrayConfig(
        studioURL: studioURL,
        apiBaseURL: apiBaseURL,
        hotkey: trayHotkeySpec,
        openWindowOnStart: launchMode != .headless,
        windowConfig: winConfig
      )
      let trayActions = SystemTrayActions(
        fetchStatus: {
          SystemTrayStatusSnapshot.from(sessionState: sessionManager.sessionState())
        },
        openStudio: openAction,
        unloadModel: {
          guard sessionManager.hasLoadedModel else { return false }
          _ = sessionManager.unloadModel()
          return true
        },
        copyAPIURL: { url in
          SystemClipboard.copyText(url)
        },
        onQuit: {
          server.stop()
        }
      )
      let outcome = SystemTrayHost.run(config: trayConfig, actions: trayActions)
      switch outcome {
      case .exitedByUser:
        print("amatsubame tray exited — shutting down server.")
        server.stop()
      case .fallbackToServerLoop(let reason):
        if consoleHiddenForStandaloneLaunch {
          StudioAutoLaunchPolicy.showWindowsConsoleWindowIfPresent()
        }
        print(
          "  warning: system tray unavailable (\(reason)) — falling back to foreground server loop (press Ctrl+C to stop)."
        )
        if trayConfig.openWindowOnStart {
          openAction()
        }
        while true {
          Thread.sleep(forTimeInterval: 60.0)
        }
      }
      return
    }

    switch launchMode {
    case .window:
      server.startInBackground()
      let winConfig = DesktopWindowConfig(
        url: studioURL,
        width: windowWidth,
        height: windowHeight,
        keepServerAliveAfterWindowClose: keepAliveAfterWindowClose
      )
      let outcome = DesktopWindowLauncher.launch(config: winConfig)
      switch outcome {
      case .windowClosed:
        print("amatsubame Studio window closed — shutting down server.")
        server.stop()
      case .keepServerRunning(let reason):
        if consoleHiddenForStandaloneLaunch {
          StudioAutoLaunchPolicy.showWindowsConsoleWindowIfPresent()
        }
        print("  server staying active (\(reason)) — press Ctrl+C to stop.")
        while true {
          Thread.sleep(forTimeInterval: 60.0)
        }
      }
    case .browser:
      if consoleHiddenForStandaloneLaunch {
        StudioAutoLaunchPolicy.showWindowsConsoleWindowIfPresent()
      }
      DesktopWindowLauncher.openInDefaultBrowser(studioURL)
      server.runLoop()
    case .headless:
      if consoleHiddenForStandaloneLaunch {
        StudioAutoLaunchPolicy.showWindowsConsoleWindowIfPresent()
      }
      server.runLoop()
    }
  }

  private static func runDSHConfig(arguments: [String]) {
    var host = "127.0.0.1"
    var port: UInt16 = 8080
    var model = "Qwen4-35B-A3B-UD-Q4_K_M"
    var providerKey = "amatsubame-local"
    var idx = 0
    while idx < arguments.count {
      switch arguments[idx] {
      case "--host":
        idx += 1
        if idx < arguments.count { host = arguments[idx] }
      case "--port":
        idx += 1
        if idx < arguments.count, let p = UInt16(arguments[idx]) { port = p }
      case "--model":
        idx += 1
        if idx < arguments.count { model = arguments[idx] }
      case "--provider":
        idx += 1
        if idx < arguments.count { providerKey = arguments[idx] }
      default:
        break
      }
      idx += 1
    }
    let cfg = DeepSeekHarnessConfig.generate(
      host: host,
      port: port,
      modelId: model,
      providerKey: providerKey
    )
    print(cfg.yaml)
    print("")
    print("# 環境変数設定（ローカルサーバーのため任意の値で動作）")
    print(cfg.shellExport)
  }

  private static func runHarnessConfig(arguments: [String]) {
    var targetHarness = "opencode"
    var host = "127.0.0.1"
    var port: UInt16 = 8080
    var model = "Qwen4-35B-A3B-UD-Q4_K_M"
    var listAll = false

    var idx = 0
    while idx < arguments.count {
      switch arguments[idx] {
      case "--host":
        idx += 1
        if idx < arguments.count { host = arguments[idx] }
      case "--port":
        idx += 1
        if idx < arguments.count, let p = UInt16(arguments[idx]) { port = p }
      case "--model":
        idx += 1
        if idx < arguments.count { model = arguments[idx] }
      case "--all":
        listAll = true
      default:
        if !arguments[idx].hasPrefix("-") {
          targetHarness = arguments[idx].lowercased()
        }
      }
      idx += 1
    }

    let bundle = HarnessConfigBundle.generate(host: host, port: port, modelId: model)
    if listAll {
      for item in bundle.harnesses {
        print("=== \(item.name) (\(item.configPath)) ===")
        print(item.snippet)
        if let cmd = item.command {
          print("\n# 実行 / 環境変数:")
          print(cmd)
        }
        print("")
      }
      return
    }

    guard let item = bundle.entry(for: targetHarness) else {
      let names = bundle.harnesses.map(\.id).joined(separator: ", ")
      FileHandle.standardError.write(
        Data("error: unknown harness '\(targetHarness)'. Available: \(names)\n".utf8)
      )
      exit(1)
    }
    print("# \(item.name)")
    print("# 設定先: \(item.configPath)")
    print(item.snippet)
    if let cmd = item.command {
      print("")
      print("# 実行 / 環境変数:")
      print(cmd)
    }
  }

  private struct InstallMetadata: Decodable {
    let repoRoot: String
    let prefix: String?
    enum CodingKeys: String, CodingKey {
      case repoRoot = "repo_root"
      case prefix
    }
  }

  private static func loadInstallMetadata() -> InstallMetadata? {
    var home = FileManager.default.homeDirectoryForCurrentUser
    #if os(Windows)
      if let profile = ProcessInfo.processInfo.environment["USERPROFILE"], !profile.isEmpty {
        home = URL(fileURLWithPath: profile)
      }
    #endif
    let metaURL =
      home
      .appendingPathComponent(".amatsubame")
      .appendingPathComponent("install.json")
    guard let data = try? Data(contentsOf: metaURL) else { return nil }
    return try? JSONDecoder().decode(InstallMetadata.self, from: data)
  }

  private static func resolveInstalledRepoRoot(repoOverride: String?) throws -> String {
    if let repoOverride {
      return (repoOverride as NSString).expandingTildeInPath
    }
    if let meta = loadInstallMetadata(), !meta.repoRoot.isEmpty {
      return meta.repoRoot
    }
    let cwd = FileManager.default.currentDirectoryPath
    let cwdURL = URL(fileURLWithPath: cwd)
    #if os(Windows)
      let probe = cwdURL.appendingPathComponent("Scripts").appendingPathComponent("install.ps1")
      let installHint = ".\\Scripts\\install.ps1"
    #else
      let probe = cwdURL.appendingPathComponent("Scripts").appendingPathComponent("install.sh")
      let installHint = "./Scripts/install.sh"
    #endif
    if FileManager.default.fileExists(atPath: probe.path) {
      return cwd
    }
    throw ModelError.invalidSamplingParameter(
      "Install metadata (~/.amatsubame/install.json) not found. Run \(installHint) once or pass --repo <path>."
    )
  }

  private static func runSelfUpdate(arguments: [String]) throws {
    let distChannel = AmatsubameDistribution.currentChannel
    if distChannel.isStoreManaged {
      let msg =
        distChannel.updateGuidance
        ?? "This build is managed by an app store and cannot self-update."
      throw ModelError.invalidSamplingParameter(msg)
    }

    var repoOverride: String?
    var channelOverride: UpdateChannel?
    var targetRef: String?
    var forcePrebuilt = false
    var forceSource = false
    var idx = 0
    while idx < arguments.count {
      switch arguments[idx] {
      case "--prebuilt":
        forcePrebuilt = true
      case "--source":
        forceSource = true
      case "--repo":
        if idx + 1 < arguments.count {
          idx += 1
          repoOverride = arguments[idx]
        }
      case "--channel":
        if idx + 1 < arguments.count {
          idx += 1
          guard let parsed = UpdateChannel(parsing: arguments[idx]) else {
            throw ModelError.invalidSamplingParameter(
              "Invalid --channel '\(arguments[idx])'. Expected 'stable' or 'nightly'."
            )
          }
          channelOverride = parsed
        }
      case "--ref":
        if idx + 1 < arguments.count {
          idx += 1
          guard DefaultAppUpdateTransport.isValidReleaseTag(arguments[idx]) else {
            throw ModelError.invalidSamplingParameter(
              "Invalid --ref '\(arguments[idx])'. Expected a stable SemVer tag like v0.1.0."
            )
          }
          targetRef = arguments[idx]
        }
      default:
        break
      }
      idx += 1
    }

    let resolvedChannel = channelOverride ?? AppSettingsStore().current().updateChannel
    let shouldTryPrebuilt =
      resolvedChannel == .stable
      && !forceSource
      && repoOverride == nil
      && PrebuiltReleasePlatform.current.supportsPrebuiltAsset

    if shouldTryPrebuilt || forcePrebuilt {
      let installDir =
        Bundle.main.executableURL?.deletingLastPathComponent()
        ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
      print("Updating amatsubame via GitHub Releases prebuilt archive (channel: stable)...")
      do {
        let res = try PrebuiltReleaseUpdater.performUpdate(
          tag: targetRef,
          installDirectory: installDir
        )
        print("Updated to \(res.tag) (\(res.assetName))")
        print("Verified SHA-256: \(res.verifiedSHA256)")
        print("Install directory: \(res.installDirectory)")
        return
      } catch {
        if forcePrebuilt {
          throw error
        }
        print("Prebuilt direct update unavailable (\(error)); falling back to source update...")
      }
    }

    let repoRoot = try resolveInstalledRepoRoot(repoOverride: repoOverride)

    print("Updating amatsubame (channel: \(resolvedChannel.rawValue))...")
    let process = Process()
    #if os(Windows)
      let scriptPath = URL(fileURLWithPath: repoRoot)
        .appendingPathComponent("Scripts")
        .appendingPathComponent("install.ps1").path
      process.executableURL = URL(
        fileURLWithPath: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
      var psArgs = [
        "-ExecutionPolicy", "Bypass", "-File", scriptPath, "-Update",
        "-Channel", resolvedChannel.rawValue,
      ]
      if resolvedChannel == .stable, let targetRef {
        psArgs.append(contentsOf: ["-TargetRef", targetRef])
      }
      process.arguments = psArgs
    #else
      let scriptPath = URL(fileURLWithPath: repoRoot)
        .appendingPathComponent("Scripts")
        .appendingPathComponent("install.sh").path
      process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      var shArgs = ["bash", scriptPath, "--update", "--channel", resolvedChannel.rawValue]
      if resolvedChannel == .stable, let targetRef {
        shArgs.append(contentsOf: ["--ref", targetRef])
      }
      process.arguments = shArgs
    #endif
    process.currentDirectoryURL = URL(fileURLWithPath: repoRoot)
    try process.run()
    process.waitUntilExit()
    if process.terminationStatus != 0 {
      throw ModelError.invalidSamplingParameter(
        "Update script exited with status \(process.terminationStatus)."
      )
    }
  }

  private static func runUninstall(arguments: [String]) throws {
    let distChannel = AmatsubameDistribution.currentChannel
    if distChannel.isStoreManaged {
      print(
        distChannel.uninstallGuidance
          ?? "This build is managed by an app store. Please uninstall it through your OS settings."
      )
      return
    }

    var repoOverride: String?
    var assumeYes = false
    var idx = 0
    while idx < arguments.count {
      switch arguments[idx] {
      case "--repo":
        if idx + 1 < arguments.count {
          idx += 1
          repoOverride = arguments[idx]
        }
      case "--yes", "-y":
        assumeYes = true
      default:
        throw ModelError.invalidSamplingParameter(
          "Unknown option '\(arguments[idx])' for 'uninstall'. Expected --repo <dir> or --yes."
        )
      }
      idx += 1
    }

    #if os(Windows)
      if repoOverride == nil {
        var searchDirs: [URL] = []
        if let execURL = Bundle.main.executableURL {
          searchDirs.append(execURL.deletingLastPathComponent())
        }
        if let arg0 = CommandLine.arguments.first, !arg0.isEmpty {
          searchDirs.append(URL(fileURLWithPath: arg0).deletingLastPathComponent())
        }
        if let metaPrefix = loadInstallMetadata()?.prefix, !metaPrefix.isEmpty {
          searchDirs.append(URL(fileURLWithPath: metaPrefix, isDirectory: true))
        }
        if let uninstaller = StudioAutoLaunchPolicy.findWindowsInnoUninstaller(
          searchDirectories: searchDirs
        ) {
          let uninstallProc = Process()
          uninstallProc.executableURL = uninstaller
          uninstallProc.arguments = StudioAutoLaunchPolicy.windowsInnoUninstallerArguments(
            assumeYes: assumeYes
          )
          uninstallProc.currentDirectoryURL = FileManager.default.temporaryDirectory
          try uninstallProc.run()
          if assumeYes {
            print("Windows アンインストーラー（\(uninstaller.lastPathComponent)）をサイレント実行しました。")
          } else {
            print("Windows アンインストーラー（\(uninstaller.lastPathComponent)）を起動しました。")
          }
          print("※ %USERPROFILE%\\.amatsubame 配下の設定・会話履歴・モデルファイルは保持されます。")
          return
        }
      }
    #endif

    let repoRoot = try resolveInstalledRepoRoot(repoOverride: repoOverride)

    if !assumeYes {
      print("amatsubame の実行ファイル・シェーダーリソース・ショートカットを削除します。")
      print("※ ~/.amatsubame 配下の設定・会話履歴・モデルファイルおよび開発依存環境は保持されます。")
      fflush(nil)
      FileHandle.standardOutput.write(Data("アンインストールを続行しますか？ [y/N]: ".utf8))
      let answer = (readLine() ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
      guard answer == "y" || answer == "yes" else {
        print("アンインストールをキャンセルしました。")
        return
      }
    }

    let process = Process()
    #if os(Windows)
      let meta = loadInstallMetadata()
      let scriptPath = URL(fileURLWithPath: repoRoot)
        .appendingPathComponent("Scripts")
        .appendingPathComponent("install.ps1").path
      process.executableURL = URL(
        fileURLWithPath: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
      var psArgs = ["-ExecutionPolicy", "Bypass", "-File", scriptPath, "-Uninstall"]

      // Windows では実行中の amatsubame.exe 自身を同期的に削除できないため、
      // インストール先から起動されている場合のみ自 PID の終了待ち付きで非同期起動する。
      let currentExe = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL.path
        .lowercased()
      let defaultPrefix = ProcessInfo.processInfo.environment["LOCALAPPDATA"].map {
        URL(fileURLWithPath: $0).appendingPathComponent("amatsubame").appendingPathComponent("bin")
          .standardizedFileURL.path.lowercased()
      }
      let installDir =
        (meta?.prefix.map {
          URL(fileURLWithPath: $0).standardizedFileURL.path.lowercased()
        }) ?? defaultPrefix
      let isSelfInstalledExe = installDir.map { currentExe.hasPrefix($0) } ?? false
      if isSelfInstalledExe {
        psArgs.append(contentsOf: [
          "-WaitForPid", String(ProcessInfo.processInfo.processIdentifier),
        ])
      }
      process.arguments = psArgs
      process.currentDirectoryURL = URL(fileURLWithPath: repoRoot)
      try process.run()
      if isSelfInstalledExe {
        print("実行ファイルの解放後にアンインストールを完了します...")
        return
      }
      process.waitUntilExit()
    #else
      let scriptPath = URL(fileURLWithPath: repoRoot)
        .appendingPathComponent("Scripts")
        .appendingPathComponent("install.sh").path
      process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      process.arguments = ["bash", scriptPath, "--uninstall"]
      process.currentDirectoryURL = URL(fileURLWithPath: repoRoot)
      try process.run()
      process.waitUntilExit()
    #endif

    if process.terminationStatus != 0 {
      throw ModelError.invalidSamplingParameter(
        "Uninstall script exited with status \(process.terminationStatus)."
      )
    }
  }

  private struct LoadedModel {
    let deviceSummary: String?
    let config: Qwen4Config
    let model: Qwen4Model
    let offloadManager: OffloadManager?
    let ggufStore: GGUFWeightStore?
    let visionReservedOnGPU: Bool
  }

  private static func discoverGGUFFiles(
    at url: URL,
    isDirectory: Bool,
    plePath: String?
  ) throws -> [URL] {
    try GGUFWeightStore.discoverModelGGUFURLs(at: url, isDirectory: isDirectory, plePath: plePath)
  }

  // mmproj ファイル実サイズ + ViT 活性スクラッチ余裕（256 MiB）を見積もる。
  private static func estimateVisionReserveBytes(
    modelPath: String,
    explicitMMProjPath: String?,
    shouldDiscover: Bool
  ) -> UInt64 {
    let mmURL: URL?
    if let explicit = explicitMMProjPath, !explicit.trimmingCharacters(in: .whitespaces).isEmpty {
      mmURL = URL(fileURLWithPath: explicit)
    } else if shouldDiscover {
      mmURL = Qwen4VisionEncoder.discoverMMProjURL(near: URL(fileURLWithPath: modelPath))
    } else {
      mmURL = nil
    }
    guard let url = mmURL,
      let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
      let size = attrs[.size] as? NSNumber,
      size.uint64Value > 0
    else {
      return 0
    }
    return size.uint64Value &+ (256 * 1024 * 1024)
  }

  private static func loadModelAndConfig(
    path: String,
    plePath: String?,
    configPath: String?,
    backendName: String,
    studioSettings: EngineLoadSettings? = nil,
    offloadSlabs: Int?,
    missStrategyName: String,
    kvPrecision: KVStoragePrecision = .float32,
    vramBudgetMiB: Int? = nil,
    residentLayers: Int? = nil,
    reserveVisionMMProjPath: String? = nil,
    shouldDiscoverVision: Bool = false,
    onProgress: (@Sendable (_ completed: Int, _ total: Int, _ detail: String) -> Void)? = nil
  ) throws -> LoadedModel {
    let url = URL(fileURLWithPath: path)
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
      throw WeightsError.noWeightsFound(path: path)
    }

    let store: any WeightStore
    let ggufStore: GGUFWeightStore?
    let config: Qwen4Config
    let ggufURLs = try discoverGGUFFiles(at: url, isDirectory: isDir.boolValue, plePath: plePath)
    if !ggufURLs.isEmpty {
      let opened = try GGUFWeightStore(urls: ggufURLs)
      store = opened
      ggufStore = opened
      if let configPath {
        let cfgData = try Data(contentsOf: URL(fileURLWithPath: configPath))
        config = try Qwen4Config.decode(from: cfgData)
      } else {
        config = try GGUFConfigExtractor.extract(from: opened)
      }
    } else {
      let cfgURL =
        configPath.map { URL(fileURLWithPath: $0) }
        ?? url.appendingPathComponent("config.json")
      config = try Qwen4Config.decode(from: try Data(contentsOf: cfgURL))
      store = try SafetensorsWeightStore(url: url)
      ggufStore = nil
    }

    let env = ProcessInfo.processInfo.environment
    let effectiveBudgetBytes: UInt64? =
      (vramBudgetMiB ?? env["AMATSUBAME_VRAM_BUDGET_MIB"].flatMap(Int.init))
      .flatMap { $0 > 0 ? UInt64($0) * 1024 * 1024 : nil }
    let effectiveResidentLayers: Int? =
      residentLayers ?? env["AMATSUBAME_RESIDENT_LAYERS"].flatMap(Int.init)

    let memoryProfile = Qwen4MemoryProfile.measure(config: config, store: store)
    let rawVisionReserve = estimateVisionReserveBytes(
      modelPath: path,
      explicitMMProjPath: reserveVisionMMProjPath,
      shouldDiscover: shouldDiscoverVision
    )
    var visionReservedOnGPU = false
    var placement: GPUPlacement?
    let explicit = studioSettings?.gpuUUIDs
    if studioSettings != nil, backendName != "cpu" {
      let devices = SystemTelemetryCollector.shared.sample(minIntervalSec: 0).gpus
      let selectedDevices = GPUPlacement.filterSelectedDevices(devices, selected: explicit)
      let maxSelectedVRAM = selectedDevices.compactMap(\.vramTotalBytes).max() ?? 0
      let primaryVRAM =
        effectiveBudgetBytes.map { min(maxSelectedVRAM, $0) } ?? maxSelectedVRAM
      let canFitVisionOnGPU =
        rawVisionReserve > 0 && primaryVRAM >= (8 * 1024 * 1024 * 1024)
        && primaryVRAM > rawVisionReserve &+ (4 * 1024 * 1024 * 1024)
      let appliedVisionReserve: UInt64 = canFitVisionOnGPU ? rawVisionReserve : 0
      visionReservedOnGPU = canFitVisionOnGPU
      placement = GPUPlacement(
        devices: devices,
        selected: explicit,
        layerCount: config.numHiddenLayers,
        memoryProfile: memoryProfile,
        kvPrecision: kvPrecision,
        vramBudgetBytes: effectiveBudgetBytes,
        explicitResidentLayers: effectiveResidentLayers,
        explicitOffloadSlabs: offloadSlabs,
        extraHeadBytes: appliedVisionReserve
      )
      if explicit != nil && placement == nil {
        throw ModelError.invalidSamplingParameter("選択した GPU が見つかりません。エンジン設定を確認してください。")
      }
    }
    let preference = placement?.primary.uuid.map(VulkanDevicePreference.deviceUUID) ?? .automatic
    let backend: any ComputeBackend
    switch backendName {
    case "cpu":
      backend = CPUBackend()
    case "metal":
      placement = nil
      backend = try MetalBackend()
    case "vulkan":
      backend = try VulkanBackend(preference: preference)
    case "auto":
      if MetalDevice.isSupportedPlatform, let mtl = try? MetalBackend() {
        placement = nil
        backend = mtl
      } else if explicit != nil {
        backend = try VulkanBackend(preference: preference)
      } else if VulkanDevice.isSupportedPlatform,
        let vk = try? VulkanBackend(preference: preference)
      {
        backend = vk
      } else {
        placement = nil
        if case .deviceUUID = preference, let vk = try? VulkanBackend() {
          backend = vk
        } else {
          backend = CPUBackend()
        }
      }
    default:
      throw ModelError.invalidSamplingParameter(
        "Unknown --backend '\(backendName)'. Use cpu, vulkan, metal, or auto."
      )
    }

    var secondary: [Int: any ComputeBackend] = [:]
    var gpuLabels: [String] = []
    var resolvedSlabCount = offloadSlabs
    var offloadedMoELayers: Set<Int>?

    if let placement {
      for (stageIdx, stage) in placement.stages.enumerated() {
        guard let number = stage.gpu.index else { continue }
        let gib = Double(stage.estimatedWeightBytes) / (1024 * 1024 * 1024)
        let weightTag =
          stage.estimatedWeightBytes > 0 ? ", \(formatFixed2(gib)) GiB" : ""
        if stageIdx == 0 {
          if stage.usesOffload {
            let offSet = Set(stage.layers).subtracting(stage.residentMoELayers)
            offloadedMoELayers = offSet
            if resolvedSlabCount == nil {
              resolvedSlabCount = stage.recommendedOffloadSlabs
            }
            let slabsShown = resolvedSlabCount ?? stage.recommendedOffloadSlabs
            if !stage.residentMoELayers.isEmpty {
              gpuLabels.append(
                "GPU \(number) (\(stage.residentMoELayers.lowerBound)..<\(stage.residentMoELayers.upperBound) 層常駐 + \(stage.residentMoELayers.upperBound)..<\(stage.layers.upperBound) 層オフロード, \(slabsShown) slabs\(weightTag))"
              )
            } else {
              gpuLabels.append(
                "GPU \(number) (\(stage.layers.lowerBound)..<\(stage.layers.upperBound) 層オフロード, \(slabsShown) slabs\(weightTag))"
              )
            }
          } else if placement.stages.count > 1 {
            gpuLabels.append(
              "GPU \(number) (\(stage.layers.lowerBound)..<\(stage.layers.upperBound) 層\(weightTag))"
            )
          } else {
            gpuLabels.append("GPU \(number)")
          }
        } else {
          guard let uuid = stage.gpu.uuid else { continue }
          let worker = try VulkanBackend(preference: .deviceUUID(uuid))
          for layer in stage.layers { secondary[layer] = worker }
          gpuLabels.append(
            "GPU \(number) (\(stage.layers.lowerBound)..<\(stage.layers.upperBound) 層\(weightTag))"
          )
        }
      }
    } else if backend.capabilities.vramBytes > 0, memoryProfile.maxExpertSlabBytes > 0 {
      // CLI 単機実行（`--gpus` 未指定）でも Qwen4MemoryProfile を用いた単 GPU ハイブリッド配置を適用する。
      // `capabilities.vramBytes` は総 VRAM 値のため、`--vram-budget` 未指定時は OS/WDDM 予約 512 MiB を差し引く。
      let desktopMargin: UInt64 =
        backend.capabilities.vramBytes > (2 * 1024 * 1024 * 1024) ? (512 * 1024 * 1024) : 0
      let rawAvailable = backend.capabilities.vramBytes - desktopMargin
      let baseAvailable =
        effectiveBudgetBytes.map { min(backend.capabilities.vramBytes, $0) } ?? rawAvailable
      let canFitVisionOnGPU =
        rawVisionReserve > 0 && baseAvailable > rawVisionReserve &+ (4 * 1024 * 1024 * 1024)
      let effectiveAvailable =
        canFitVisionOnGPU ? (baseAvailable - rawVisionReserve) : baseAvailable
      if canFitVisionOnGPU {
        visionReservedOnGPU = true
      }
      let hybrid = memoryProfile.planSingleGPUHybrid(
        availableVRAMBytes: effectiveAvailable,
        layerRange: 0..<config.numHiddenLayers,
        includesHead: true,
        includesTail: true,
        kvPrecision: kvPrecision,
        explicitResidentLayers: effectiveResidentLayers,
        explicitOffloadSlabs: offloadSlabs
      )
      if hybrid.usesOffload {
        offloadedMoELayers = hybrid.offloadedLayerIndices
        resolvedSlabCount = hybrid.offloadSlabCount
        let gib = Double(hybrid.estimatedTotalVRAMBytes) / (1024 * 1024 * 1024)
        if !hybrid.residentLayerRange.isEmpty {
          gpuLabels.append(
            "GPU (\(hybrid.residentLayerRange.lowerBound)..<\(hybrid.residentLayerRange.upperBound) 層常駐 + \(hybrid.residentLayerRange.upperBound)..<\(config.numHiddenLayers) 層オフロード, \(hybrid.offloadSlabCount) slabs, \(formatFixed2(gib)) GiB)"
          )
        } else {
          gpuLabels.append(
            "GPU (0..<\(config.numHiddenLayers) 層オフロード, \(hybrid.offloadSlabCount) slabs, \(formatFixed2(gib)) GiB)"
          )
        }
      }
    }

    var offloadManager: OffloadManager?
    var offloadContext: MoEOffloadContext?
    let needsOffload =
      (offloadedMoELayers.map { !$0.isEmpty } ?? false) || (resolvedSlabCount != nil)
    if needsOffload, memoryProfile.maxExpertSlabBytes > 0 {
      let slabCount = resolvedSlabCount ?? 0
      let slabBytes = memoryProfile.maxExpertSlabBytes
      var strategy: ExpertMissStrategy
      switch missStrategyName {
      case "dma": strategy = .dmaToVRAM
      case "hybrid": strategy = .hybridCPUFallback
      case "dma-fallback": strategy = .dmaWithCPUFallback
      case "hybrid-warmup": strategy = .hybridWarmupCPU
      default:
        throw ModelError.invalidSamplingParameter(
          "Unknown --miss-strategy '\(missStrategyName)'. Use dma, hybrid, dma-fallback, or hybrid-warmup."
        )
      }
      if slabCount == 0 && strategy == .dmaToVRAM {
        strategy = .hybridCPUFallback
      }
      let policy = try OffloadPolicy(
        totalVRAMBudgetBytes: slabCount > 0 ? UInt64(slabBytes) * UInt64(slabCount) * 4 : 0,
        residentReserveBytes: 0,
        expertSlabBytes: slabCount > 0 ? slabBytes : 0,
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
      layerBackends: secondary,
      moeOffloadContext: offloadContext,
      offloadedMoELayers: offloadedMoELayers,
      onProgress: onProgress
    )
    return LoadedModel(
      deviceSummary: gpuLabels.isEmpty ? nil : gpuLabels.joined(separator: " + "),
      config: config,
      model: model,
      offloadManager: offloadManager,
      ggufStore: ggufStore,
      visionReservedOnGPU: visionReservedOnGPU
    )
  }

  private static func loadVisionEncoderIfAvailable(
    modelPath: String,
    explicitMMProjPath: String?,
    loaded: LoadedModel
  ) throws -> Qwen4VisionEncoder? {
    // VRAM 予算に mmproj 分を確保済み（12/16 GB 単 GPU 含む）または全層常駐時は
    // GPU 上で Vision Encoder を実行する。極端な低 VRAM 環境や GPU 確保失敗時のみ CPU へフォールバック。
    let preferGPU = loaded.visionReservedOnGPU || (loaded.offloadManager == nil)
    let primaryVisionBackend: any ComputeBackend = preferGPU ? loaded.model.backend : CPUBackend()

    func loadWithFallback(from url: URL) throws -> Qwen4VisionEncoder {
      do {
        let encoder = try Qwen4VisionEncoder(contentsOf: url, backend: primaryVisionBackend)
        let devName = primaryVisionBackend.capabilities.deviceName
        print(
          "  vision encoder: \(url.lastPathComponent) (\(encoder.config.blockCount) layers, "
            + "\(encoder.config.projectionDim)d on \(devName))"
        )
        return encoder
      } catch {
        guard preferGPU && !(primaryVisionBackend is CPUBackend) else {
          throw error
        }
        let cpu = CPUBackend()
        let encoder = try Qwen4VisionEncoder(contentsOf: url, backend: cpu)
        print(
          "  vision encoder: \(url.lastPathComponent) (\(encoder.config.blockCount) layers, "
            + "\(encoder.config.projectionDim)d on \(cpu.capabilities.deviceName) [GPU fallback])"
        )
        return encoder
      }
    }

    if let explicit = explicitMMProjPath, !explicit.trimmingCharacters(in: .whitespaces).isEmpty {
      return try loadWithFallback(from: URL(fileURLWithPath: explicit))
    }
    guard
      let discovered = Qwen4VisionEncoder.discoverMMProjURL(near: URL(fileURLWithPath: modelPath))
    else {
      return nil
    }
    do {
      return try loadWithFallback(from: discovered)
    } catch {
      // 自動検出した mmproj が別モデル向け・破損等で読み込めない場合でもテキスト推論は継続させる。
      FileHandle.standardError.write(
        Data("warning: failed to load discovered mmproj '\(discovered.path)': \(error)\n".utf8)
      )
      return nil
    }
  }

  private struct TokenizerConfigAddedTokens: Decodable {
    struct Entry: Decodable {
      let content: String
      let special: Bool?
    }
    let addedTokensDecoder: [String: Entry]?

    enum CodingKeys: String, CodingKey {
      case addedTokensDecoder = "added_tokens_decoder"
    }
  }

  private static func loadSpecialTokensFromConfig(in dirURL: URL) -> [String: Int] {
    let cfgURL = dirURL.appendingPathComponent("tokenizer_config.json")
    guard let data = try? Data(contentsOf: cfgURL),
      let decoded = try? JSONDecoder().decode(TokenizerConfigAddedTokens.self, from: data),
      let table = decoded.addedTokensDecoder
    else {
      return [:]
    }
    var specials: [String: Int] = [:]
    for (rawId, entry) in table {
      guard let id = Int(rawId) else { continue }
      let text = entry.content
      let isControlTag =
        text.count >= 3 && text.hasPrefix("<") && text.hasSuffix(">")
        && !text.contains(where: \.isWhitespace)
      if entry.special == true || isControlTag {
        specials[text] = id
      }
    }
    return specials
  }

  private static func loadTokenizer(
    from dirURL: URL,
    ggufStore: GGUFWeightStore? = nil
  ) throws -> BPETokenizer {
    // added_tokens（特殊トークン ID 定義）を内包する tokenizer.json を優先し、
    // tiktoken.model のみ存在する場合は tokenizer_config.json から特殊トークンを補完する。
    let jsonURL = dirURL.appendingPathComponent("tokenizer.json")
    if FileManager.default.fileExists(atPath: jsonURL.path) {
      return try BPETokenizer.loadHuggingFaceJSON(data: try Data(contentsOf: jsonURL))
    }
    let tiktokenURL = dirURL.appendingPathComponent("tiktoken.model")
    if FileManager.default.fileExists(atPath: tiktokenURL.path) {
      let specials = loadSpecialTokensFromConfig(in: dirURL)
      return try BPETokenizer.loadTiktoken(contentsOf: tiktokenURL, specialTokens: specials)
    }
    if let ggufStore,
      let tokens = ggufStore.metadata["tokenizer.ggml.tokens"]?.stringArrayValue,
      !tokens.isEmpty
    {
      let types = ggufStore.metadata["tokenizer.ggml.token_type"]?.int64ArrayValue
      return try BPETokenizer.loadGGUF(tokens: tokens, tokenTypes: types)
    }
    throw TokenizerError.invalidTokenizerJSON(
      "Neither tokenizer.json, tiktoken.model, nor GGUF embedded tokenizer found in '\(dirURL.path)'."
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
    if let mtp = config.mtp {
      print("  mtp: \(mtp.numHiddenLayers) layer(s) (rope_theta: \(mtp.ropeTheta))")
    }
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

  /// `nvidia-smi` 非対応の GPU（macOS Apple Silicon Metal / Linux・Windows の AMD・Intel Vulkan）を
  /// `SystemTelemetryCollector` および `GPUPlacement` から自動認識できるように登録する。
  private static func registerVulkanTelemetryProvider() {
    if MetalDevice.isSupportedPlatform {
      SystemTelemetryCollector.shared.setFallbackGPUProvider {
        MetalTelemetry.enumerateDevices().map { dev in
          GPUHardwareMetrics(
            name: dev.name,
            index: dev.index,
            uuid: dev.uuid,
            utilizationPercent: nil,
            vramUsedBytes: dev.vramUsedBytes,
            vramTotalBytes: dev.vramTotalBytes,
            temperatureC: nil,
            powerWatts: nil,
            powerLimitWatts: nil
          )
        }
      }
      return
    }
    guard VulkanDevice.isSupportedPlatform else { return }
    SystemTelemetryCollector.shared.setFallbackGPUProvider {
      let all = VulkanDevice.enumerateTelemetryDevices()
      let hardware = VulkanPhysicalDeviceTelemetry.selectHardwareDevices(all)
      return hardware.enumerated().map { listIdx, dev in
        GPUHardwareMetrics(
          name: dev.name,
          index: listIdx,
          uuid: dev.uuid,
          utilizationPercent: nil,
          vramUsedBytes: dev.vramUsedBytes,
          vramTotalBytes: dev.vramTotalBytes,
          temperatureC: nil,
          powerWatts: nil,
          powerLimitWatts: nil
        )
      }
    }
  }
}
