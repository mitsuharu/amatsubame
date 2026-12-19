import AmatsubameCore

public enum BackendError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidBufferHandle(id: UInt64, backend: String)
  case outOfBoundsAccess(offset: Int, length: Int, capacity: Int)
  case shapeMismatch(operation: String, expected: String, actual: String)
  case unsupportedDType(operation: String, dtype: DType)
  case unsupportedQuantFormat(operation: String, format: QuantFormat)
  case invalidGroupSize(lastDim: Int, groupSize: Int)
  case tokenIndexOutOfRange(tokenId: Int, vocabSize: Int)
  case invalidRoPEConfiguration(reason: String)

  public var description: String {
    switch self {
    case .invalidBufferHandle(let id, let backend):
      return "Invalid or released buffer handle \(id) for backend '\(backend)'."
    case .outOfBoundsAccess(let offset, let length, let capacity):
      return "Out-of-bounds buffer access [\(offset), \(offset + length)) for capacity \(capacity)."
    case .shapeMismatch(let op, let expected, let actual):
      return "Shape mismatch in \(op): expected \(expected), got \(actual)."
    case .unsupportedDType(let op, let dtype):
      return "Unsupported DType \(dtype.safetensorsCode) in \(op)."
    case .unsupportedQuantFormat(let op, let format):
      return "Unsupported QuantFormat \(format.displayName) in \(op)."
    case .invalidGroupSize(let lastDim, let groupSize):
      return "Invalid groupSize \(groupSize) for last dimension \(lastDim)."
    case .tokenIndexOutOfRange(let tokenId, let vocabSize):
      return "Token ID \(tokenId) out of range 0..<\(vocabSize)."
    case .invalidRoPEConfiguration(let reason):
      return "Invalid RoPE configuration: \(reason)"
    }
  }
}
