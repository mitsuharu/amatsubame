import Foundation

public enum MetalError: Error, Sendable, CustomStringConvertible {
  case unsupportedPlatform
  case noMetalDevice
  case commandQueueCreationFailed
  case bufferAllocationFailed(bytes: Int)
  case invalidBuffer(id: UInt64)
  case shaderSourceMissing(name: String)
  case shaderCompilationFailed(name: String, reason: String)
  case functionNotFound(name: String)
  case pipelineCreationFailed(name: String, reason: String)
  case commandBufferFailed(reason: String)
  case invalidDispatch(reason: String)

  public var description: String {
    switch self {
    case .unsupportedPlatform:
      return "MetalBackend is only supported on macOS with Metal."
    case .noMetalDevice:
      return "No Metal GPU device available on this system."
    case .commandQueueCreationFailed:
      return "Failed to create MTLCommandQueue."
    case .bufferAllocationFailed(let bytes):
      return "Failed to allocate Metal buffer (\(bytes) bytes)."
    case .invalidBuffer(let id):
      return "Invalid or released Metal buffer handle (id=\(id))."
    case .shaderSourceMissing(let name):
      return "Bundled Metal shader source '\(name)' was not found."
    case .shaderCompilationFailed(let name, let reason):
      return "Failed to compile Metal shader '\(name)': \(reason)"
    case .functionNotFound(let name):
      return "Metal compute function '\(name)' was not found in compiled library."
    case .pipelineCreationFailed(let name, let reason):
      return "Failed to create Metal compute pipeline '\(name)': \(reason)"
    case .commandBufferFailed(let reason):
      return "Metal command buffer execution failed: \(reason)"
    case .invalidDispatch(let reason):
      return "Invalid Metal dispatch: \(reason)"
    }
  }
}
