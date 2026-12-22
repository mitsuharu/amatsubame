import AmatsubameModel

// Studio の GPU 番号と Vulkan の列挙順は異なるため、保存・照合には UUID を使う。
public struct GPULayerStage: Sendable {
  public let gpu: GPUHardwareMetrics
  public let layers: Range<Int>
  public let usesOffload: Bool
}

public struct GPUPlacement: Sendable {
  public let stages: [GPULayerStage]
  public var fullyResident: Bool { !stages.contains(where: \.usesOffload) }
  public let primary: GPUHardwareMetrics
  public let primaryBudget: UInt64
  public let secondaryLayers: [(gpu: GPUHardwareMetrics, layers: Range<Int>)]

  // CLI の `--gpus` 指定（`all` / `auto` またはカンマ区切り UUID）を正規化する。
  // `nvidia-smi -L` の `GPU-...` 形式をそのまま貼り付けられるよう接頭辞を除去する。
  public static func parseSelectionFlag(_ raw: String) throws -> [String]? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else {
      throw ModelError.invalidSamplingParameter(
        "--gpus には all またはカンマ区切りの GPU UUID を指定してください。"
      )
    }
    let lowered = trimmed.lowercased()
    if lowered == "all" || lowered == "auto" {
      return nil
    }
    var seen: Set<String> = []
    var result: [String] = []
    for part in trimmed.split(separator: ",") {
      var token = part.trimmingCharacters(in: .whitespacesAndNewlines)
      if token.lowercased().hasPrefix("gpu-") {
        token = String(token.dropFirst(4))
      }
      let normalized = token.lowercased()
      guard !normalized.isEmpty else { continue }
      if seen.insert(normalized).inserted {
        result.append(normalized)
      }
    }
    guard !result.isEmpty else {
      throw ModelError.invalidSamplingParameter(
        "--gpus に有効な GPU UUID が指定されていません。"
      )
    }
    return result
  }

  public init?(
    devices: [GPUHardwareMetrics], selected: [String]?, layerCount: Int,
    expertBytes: UInt64, maxLayerBytes: UInt64
  ) {
    let allowed = selected.map { Set($0) }
    func free(_ gpu: GPUHardwareMetrics) -> UInt64 {
      let total = gpu.vramTotalBytes ?? 0
      return total - min(total, gpu.vramUsedBytes ?? 0)
    }
    let candidates = devices.filter { gpu in
      guard let id = gpu.uuid else { return false }
      return allowed?.contains(id) ?? true
    }.sorted { free($0) > free($1) }
    guard let first = candidates.first else { return nil }
    primary = first
    let count = max(0, layerCount)
    let available = free(first)
    primaryBudget = available > 4_500_000_000 ? available - 4_500_000_000 : available / 3
    // 各デバイスに KV・作業領域・最終射影用の余裕を残す。
    let reserve: UInt64 = 3 * 1024 * 1024 * 1024
    let perLayer = maxLayerBytes.addingReportingOverflow(55_000_000)
    func capacity(_ gpu: GPUHardwareMetrics) -> Int {
      let bytes = free(gpu)
      guard bytes > reserve, !perLayer.overflow else { return 0 }
      return Int(min(UInt64(count), (bytes - reserve) / perLayer.partialValue))
    }
    var plan: [GPULayerStage] = []
    if count > 2 && maxLayerBytes > 0 && expertBytes > primaryBudget && candidates.count > 1 {
      var remaining = count
      var budget = candidates.reduce(0) { $0 + capacity($1) }
      for (index, gpu) in candidates.enumerated() where remaining > 0 {
        let slots = capacity(gpu)
        let minimum = index == 0 ? 2 : 0
        let allocation: Int
        if budget < remaining || slots < minimum {
          allocation = max(minimum, remaining - (budget - slots))
        } else {
          allocation = max(
            minimum, min(slots, Int((Double(remaining) * Double(slots) / Double(budget)).rounded()))
          )
        }
        budget -= slots
        if allocation == 0 { continue }
        let start = count - remaining
        plan.append(
          GPULayerStage(
            gpu: gpu, layers: start..<(start + allocation), usesOffload: allocation > slots))
        remaining -= allocation
      }
    }
    if plan.isEmpty {
      plan = [
        GPULayerStage(gpu: first, layers: 0..<count, usesOffload: expertBytes > primaryBudget)
      ]
    }
    stages = plan
    secondaryLayers = plan.dropFirst().map { ($0.gpu, $0.layers) }
  }
}
