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
    guard case .none(let dtype) = meta.quantFormat else {
      throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
    }

    return try withTensorBytes(for: name) { raw in
      let count = meta.shape.elementCount
      var result = [Float](repeating: 0, count: count)

      switch dtype {
      case .float32:
        for index in 0..<count {
          let offset = index * 4
          let bits = Self.readUInt32LE(raw, at: offset)
          result[index] = Float(bitPattern: bits)
        }
      case .bfloat16:
        for index in 0..<count {
          let offset = index * 2
          let bits = Self.readUInt16LE(raw, at: offset)
          result[index] = BFloat16Bits(bitPattern: bits).floatValue
        }
      case .float16:
        for index in 0..<count {
          let offset = index * 2
          let bits = Self.readUInt16LE(raw, at: offset)
          result[index] = Float16Bits(bitPattern: bits).floatValue
        }
      default:
        throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
      }

      return result
    }
  }

  private static func readUInt16LE(_ buffer: UnsafeRawBufferPointer, at offset: Int) -> UInt16 {
    let b0 = UInt16(buffer[offset])
    let b1 = UInt16(buffer[offset + 1]) << 8
    return b0 | b1
  }

  private static func readUInt32LE(_ buffer: UnsafeRawBufferPointer, at offset: Int) -> UInt32 {
    let b0 = UInt32(buffer[offset])
    let b1 = UInt32(buffer[offset + 1]) << 8
    let b2 = UInt32(buffer[offset + 2]) << 16
    let b3 = UInt32(buffer[offset + 3]) << 24
    return b0 | b1 | b2 | b3
  }
}
