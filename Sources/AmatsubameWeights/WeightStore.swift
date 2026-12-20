import AmatsubameCore

public struct TensorMetadata: Sendable, Hashable {
  public let name: String
  public let shape: TensorShape
  public let quantFormat: QuantFormat
  public let byteOffset: Int
  public let byteLength: Int
  public let shardName: String?

  public init(
    name: String,
    shape: TensorShape,
    quantFormat: QuantFormat,
    byteOffset: Int,
    byteLength: Int,
    shardName: String? = nil
  ) {
    self.name = name
    self.shape = shape
    self.quantFormat = quantFormat
    self.byteOffset = byteOffset
    self.byteLength = byteLength
    self.shardName = shardName
  }
}

// Safetensors と将来の Qwen4 限定 GGUF ローダーを共通インターフェースで扱うプロトコル。
public protocol WeightStore: Sendable {
  var tensorNames: [String] { get }
  func metadata(for name: String) -> TensorMetadata?
  func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R
}

extension WeightStore {
  public var totalWeightBytes: Int {
    tensorNames.reduce(0) { sum, name in
      sum + (metadata(for: name)?.byteLength ?? 0)
    }
  }

  public func loadFloat32(for name: String) throws -> [Float] {
    guard let meta = metadata(for: name) else {
      throw WeightsError.tensorNotFound(name)
    }

    return try withTensorBytes(for: name) { raw in
      do {
        return try GGMLDequantizer.dequantizeRow(
          bytes: raw,
          elementCount: meta.shape.elementCount,
          format: meta.quantFormat
        )
      } catch is AmatsubameError {
        throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
      }
    }
  }
}
