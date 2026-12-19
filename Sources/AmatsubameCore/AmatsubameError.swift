public enum AmatsubameError: Error, Sendable, Equatable, CustomStringConvertible {
  case negativeDimension(axis: Int, size: Int)
  case elementCountOverflow(dimensions: [Int])
  case byteCountOverflow(elementCount: Int, elementBytes: Int)
  case invalidReshape(from: [Int], to: [Int], reason: String)
  case unsupportedDType(String)
  case invalidQuantizedSize(format: String, elementCount: Int, blockSize: Int)
  case invalidConfiguration(String)

  public var description: String {
    switch self {
    case .negativeDimension(let axis, let size):
      return "Axis \(axis) has a negative dimension size: \(size)."
    case .elementCountOverflow(let dimensions):
      return "Element count overflows Int for shape \(dimensions)."
    case .byteCountOverflow(let elementCount, let elementBytes):
      return "Byte count overflows Int for \(elementCount) elements of \(elementBytes) bytes."
    case .invalidReshape(let from, let to, let reason):
      return "Cannot reshape \(from) to \(to): \(reason)"
    case .unsupportedDType(let raw):
      return "Unsupported DType string: \(raw)."
    case .invalidQuantizedSize(let format, let elementCount, let blockSize):
      return "Element count \(elementCount) is invalid for \(format) (block size \(blockSize))."
    case .invalidConfiguration(let message):
      return "Invalid Qwen4 configuration: \(message)"
    }
  }
}
