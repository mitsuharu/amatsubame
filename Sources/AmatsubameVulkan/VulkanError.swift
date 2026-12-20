// Vulkan バックエンド（初期化・メモリ確保・転送・パイプライン実行）の型安全エラー。
public enum VulkanError: Error, Sendable, Equatable, CustomStringConvertible {
  case unavailableOnPlatform(reason: String)
  case vkCallFailed(function: String, code: Int32)
  case noSuitableDevice
  case noComputeQueue
  case memoryTypeNotFound(requiredProperties: UInt32)
  case invalidBufferHandle(id: UInt64)
  case outOfBoundsAccess(offset: Int, length: Int, capacity: Int)
  case invalidShaderModule(name: String, reason: String)
  case invalidDispatch(reason: String)

  public var description: String {
    switch self {
    case .unavailableOnPlatform(let reason):
      return "Vulkan backend is unavailable on this platform: \(reason)"
    case .vkCallFailed(let function, let code):
      return "Vulkan call \(function) failed with VkResult(\(code))."
    case .noSuitableDevice:
      return "No suitable Vulkan physical device with compute support was found."
    case .noComputeQueue:
      return "Selected Vulkan device exposes no compute-capable queue family."
    case .memoryTypeNotFound(let requiredProperties):
      return
        "No matching Vulkan memory type found for properties mask 0x"
        + String(requiredProperties, radix: 16) + "."
    case .invalidBufferHandle(let id):
      return "Invalid or released Vulkan buffer handle \(id)."
    case .outOfBoundsAccess(let offset, let length, let capacity):
      return
        "Out-of-bounds Vulkan buffer access [\(offset), \(offset + length)) "
        + "for capacity \(capacity)."
    case .invalidShaderModule(let name, let reason):
      return "Failed to load SPIR-V shader '\(name)': \(reason)"
    case .invalidDispatch(let reason):
      return "Invalid Vulkan compute dispatch: \(reason)"
    }
  }
}
