import AmatsubameCore

public enum ModelError: Error, Sendable, Equatable, CustomStringConvertible {
  case missingTensor(String)
  case unexpectedTensorShape(tensor: String, expected: [Int], actual: [Int])
  case invalidInputShape(component: String, expected: String, actual: String)
  case invalidLayerIndex(Int)
  case invalidCacheState(String)
  case invalidSamplingParameter(String)
  case invalidConfiguration(String)
  case cancelled

  public var description: String {
    switch self {
    case .missingTensor(let name):
      return "Required model tensor not found: '\(name)'."
    case .unexpectedTensorShape(let tensor, let expected, let actual):
      return "Tensor '\(tensor)' shape mismatch: expected \(expected), got \(actual)."
    case .invalidInputShape(let component, let expected, let actual):
      return "Invalid input shape for \(component): expected \(expected), got \(actual)."
    case .invalidLayerIndex(let index):
      return "Invalid decoder layer index: \(index)."
    case .invalidCacheState(let reason):
      return "Invalid inference cache state: \(reason)"
    case .invalidSamplingParameter(let reason):
      return "Invalid sampling parameter: \(reason)"
    case .invalidConfiguration(let reason):
      return "Invalid model configuration: \(reason)"
    case .cancelled:
      return "Inference was cancelled."
    }
  }
}
extension InferenceCancellationToken {
  @inline(__always)
  public func throwIfCancelled() throws {
    if isCancelled {
      throw ModelError.cancelled
    }
  }
}
