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
  case invalidGGUFFile(path: String, reason: String)
  case missingSplitShards(requested: String, missing: [String])
  case unsupportedGGMLType(tensor: String, rawType: UInt32)
  case invalidEngramRow(rowId: Int, totalRows: Int)
  case invalidEngramTableShape(tensor: String, expectedHeadDim: Int, actualShape: [Int])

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
      return "No weights found at '\(path)'."
    case .invalidGGUFFile(let path, let reason):
      return "Invalid GGUF file '\(path)': \(reason)"
    case .missingSplitShards(let requested, let missing):
      let joined = missing.joined(separator: ", ")
      return "Missing split GGUF shard(s) for '\(requested)': \(joined)."
    case .unsupportedGGMLType(let tensor, let rawType):
      return "Unsupported GGML tensor type \(rawType) for '\(tensor)'."
    case .invalidEngramRow(let rowId, let totalRows):
      return "Engram row index \(rowId) out of range 0..<\(totalRows)."
    case .invalidEngramTableShape(let tensor, let expectedHeadDim, let actualShape):
      return
        "Invalid Engram table shape for '\(tensor)': expected [rows, \(expectedHeadDim)], "
        + "got \(actualShape)."
    }
  }
}
