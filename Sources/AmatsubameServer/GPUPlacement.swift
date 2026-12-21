// Studio の GPU 番号と Vulkan の列挙順は異なるため、保存・照合には UUID を使う。
public struct GPUPlacement: Sendable {
  public let primary: GPUHardwareMetrics
  public let primaryBudget: UInt64
  public let secondaryLayers: [(gpu: GPUHardwareMetrics, layers: Range<Int>)]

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
