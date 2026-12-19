import AmatsubameCore

public enum WeightsError: Error, Sendable, Equatable, CustomStringConvertible {
  case fileOpenFailed(path: String, reason: String)
  case memoryMapFailed(path: String, reason: String)
  case invalidSafetensorsHeader(path: String, reason: String)
  case invalidTensorBounds(tensor: String, start: Int, end: Int, fileSize: Int)
  case tensorByteLengthMismatch(tensor: String, expected: Int, actual: Int)
  case invalidIndexFile(path: String, reason: String)
  case unsafeShardPath(shard: String)
  case tensorNotFound(String)
  case unsupportedFloatConversion(tensor: String, format: QuantFormat)
  case noWeightsFound(path: String)

  public var description: String {
    switch self {
    case .fileOpenFailed(let path, let reason):
      return "Failed to open file '\(path)': \(reason)"
    case .memoryMapFailed(let path, let reason):
      return "Failed to memory-map '\(path)': \(reason)"
    case .invalidSafetensorsHeader(let path, let reason):
      return "Invalid Safetensors header in '\(path)': \(reason)"
    case .invalidTensorBounds(let tensor, let start, let end, let fileSize):
      return "Invalid byte bounds [\(start), \(end)) for '\(tensor)' (file size \(fileSize))."
    case .tensorByteLengthMismatch(let tensor, let expected, let actual):
      return "Tensor '\(tensor)' byte length mismatch: expected \(expected), got \(actual)."
    case .invalidIndexFile(let path, let reason):
      return "Invalid safetensors index '\(path)': \(reason)"
    case .unsafeShardPath(let shard):
      return "Unsafe shard filename rejected: '\(shard)'."
    case .tensorNotFound(let name):
      return "Tensor not found: '\(name)'."
    case .unsupportedFloatConversion(let tensor, let format):
      return "Cannot convert '\(tensor)' of format \(format.displayName) directly to Float32."
    case .noWeightsFound(let path):
      return "No safetensors weights found at '\(path)'."
    }
  }
}
