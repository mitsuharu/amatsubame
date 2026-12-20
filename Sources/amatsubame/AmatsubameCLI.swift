import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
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
        amatsubame inspect <model-dir-or-safetensors> [--tensors]
        amatsubame run <model-dir> (--tokens "1,2,3" | --prompt "text") [--backend cpu|vulkan|auto] [--max-tokens N] [--temp T]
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
    var tokensArg: String?
    var promptArg: String?
    var backendName = "cpu"
    var maxTokens = 16
    var temperature: Float = 0.0
    var topK = 20
    var topP: Float = 0.95
    var minP: Float = 0.0
    var seed: UInt64 = 42

    var idx = 0
    while idx < arguments.count {
      let arg = arguments[idx]
      switch arg {
      case "--backend":
        idx += 1
        if idx < arguments.count { backendName = arguments[idx].lowercased() }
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

    let dirURL = URL(fileURLWithPath: path)
    let configData = try Data(contentsOf: dirURL.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(url: dirURL)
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
    let model = try Qwen4Model(config: config, from: store, backend: backend)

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
      let generated = try model.generate(
        promptTokens: promptTokens,
        maxNewTokens: maxTokens,
        parameters: params,
        stopTokenIds: stopIds
      )
      print("generated_tokens: \(generated)")
      return
    }

    guard let prompt = promptArg else {
      throw ModelError.invalidSamplingParameter("Specify --tokens or --prompt.")
    }

    let tokenizer = try loadTokenizer(from: dirURL)
    let promptTokens = tokenizer.encode(prompt, allowSpecial: false)
    let generated = try model.generate(
      promptTokens: promptTokens,
      maxNewTokens: maxTokens,
      parameters: params,
      stopTokenIds: stopIds
    )
    print(tokenizer.decode(generated, skipSpecialTokens: true))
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
