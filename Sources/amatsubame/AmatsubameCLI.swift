import AmatsubameCore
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
        amatsubame --version
        amatsubame --help
      """
    )
  }

  private static func runInspect(arguments: [String]) throws {
    var pathArg: String?
    var listTensors = false

    for arg in arguments {
      if arg == "--tensors" {
        listTensors = true
      } else if pathArg == nil {
        pathArg = arg
      }
    }

    guard let targetPath = pathArg else {
      throw WeightsError.noWeightsFound(path: "<missing path argument>")
    }

    let url = URL(fileURLWithPath: targetPath)
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
      throw WeightsError.noWeightsFound(path: targetPath)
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

  private static func printWeightSummary(_ store: SafetensorsWeightStore, listTensors: Bool) {
    var formatCounts: [String: Int] = [:]
    for name in store.tensorNames {
      if let meta = store.metadata(for: name) {
        formatCounts[meta.quantFormat.displayName, default: 0] += 1
      }
    }
    let totalMiB = Double(store.totalWeightBytes) / (1024 * 1024)
    print("Safetensors Store:")
    print("  shards: \(store.shardNames.count)")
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
