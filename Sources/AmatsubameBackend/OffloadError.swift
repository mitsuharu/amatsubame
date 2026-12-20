// 階層オフロードおよび MoE エキスパートキャッシュで発生する型安全エラー。
public enum OffloadError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidConfiguration(reason: String)
  case noEvictableSlab(requested: ExpertKey, activePinnedCount: Int, capacity: Int)
  case slabPayloadTooLarge(requestedBytes: Int, slabCapacityBytes: Int)
  case unbalancedRelease(key: ExpertKey)
  case vramBudgetExceeded(requiredBytes: UInt64, budgetBytes: UInt64)

  public var description: String {
    switch self {
    case .invalidConfiguration(let reason):
      return "Invalid offload configuration: \(reason)"
    case .noEvictableSlab(let requested, let activePinnedCount, let capacity):
      return
        "No evictable VRAM slab available for \(requested) "
        + "(\(activePinnedCount)/\(capacity) slabs pinned)."
    case .slabPayloadTooLarge(let requestedBytes, let slabCapacityBytes):
      return
        "Expert payload (\(requestedBytes) bytes) exceeds VRAM slab capacity "
        + "(\(slabCapacityBytes) bytes)."
    case .unbalancedRelease(let key):
      return "Attempted to release unpinned or unknown expert \(key)."
    case .vramBudgetExceeded(let requiredBytes, let budgetBytes):
      return
        "VRAM budget exceeded: required \(requiredBytes) bytes > budget \(budgetBytes) bytes."
    }
  }
}
