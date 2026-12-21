import AmatsubameModel

// Studio の GPU 番号と Vulkan の列挙順は異なるため、保存・照合には UUID を使う。
public struct GPUPlacement: Sendable {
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
    // 既存の主 GPU 用予約量を維持し、副 GPU は共有 Expert と作業領域を除外する。
    let available = free(first)
    primaryBudget = available > 4_500_000_000 ? available - 4_500_000_000 : available / 3
    var remaining = max(0, layerCount)
    var assignments: [(GPUHardwareMetrics, Range<Int>)] = []
    if expertBytes > primaryBudget, maxLayerBytes > 0 {
      let target = Int(min(UInt64(remaining), primaryBudget / maxLayerBytes))
      for gpu in candidates.dropFirst() where remaining > target {
        let bytes = free(gpu)
        guard bytes > 1_500_000_000 else { continue }
        let capacity = (bytes - 1_500_000_000) / maxLayerBytes
        let count = Int(min(UInt64(remaining - target), capacity))
        guard count > 0 else { continue }
        assignments.append((gpu, (remaining - count)..<remaining))
        remaining -= count
      }
    }
    secondaryLayers = assignments
  }
}
