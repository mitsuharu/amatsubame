import AmatsubameCore
import Foundation

public struct GGUFWriteEntry: Sendable {
  public let name: String
  public let shape: TensorShape
  public let quantFormat: QuantFormat
  public let data: Data

  public init(name: String, shape: TensorShape, quantFormat: QuantFormat, data: Data) throws {
    let expected = try shape.byteCount(quantFormat: quantFormat)
    guard data.count == expected else {
      throw WeightsError.tensorByteLengthMismatch(
        tensor: name,
        expected: expected,
        actual: data.count
      )
    }
    self.name = name
    self.shape = shape
    self.quantFormat = quantFormat
    self.data = data
  }
}

// Tier 1 ユニットテスト用の最小 GGUF v3 ライター。
public enum GGUFWriter {
  public static func serialize(
    entries: [GGUFWriteEntry],
    metadata: [(String, GGUFMetadataValue)] = [],
    alignment: Int = GGUFFile.defaultAlignment
  ) throws -> Data {
    var out = Data()
    out.append(contentsOf: GGUFFile.magic)
    appendUInt32(3, to: &out)
    appendUInt64(UInt64(entries.count), to: &out)
    appendUInt64(UInt64(metadata.count), to: &out)

    for (key, value) in metadata {
      appendString(key, to: &out)
      appendMetadataValue(value, to: &out)
    }

    var relOffset = 0
    for entry in entries {
      appendString(entry.name, to: &out)
      // GGUF は内側次元が先頭になるよう反転して書き出す。
      let ggmlDims = entry.shape.dimensions.reversed()
      appendUInt32(UInt32(ggmlDims.count), to: &out)
      for dim in ggmlDims {
        appendUInt64(UInt64(dim), to: &out)
      }
      let typeCode = try GGUFFile.ggmlTypeCode(for: entry.quantFormat)
      appendUInt32(typeCode, to: &out)
      appendUInt64(UInt64(relOffset), to: &out)

      let paddedLen = alignUp(entry.data.count, to: alignment)
      relOffset += paddedLen
    }

    let dataStart = alignUp(out.count, to: alignment)
    if dataStart > out.count {
      out.append(Data(repeating: 0, count: dataStart - out.count))
    }

    for entry in entries {
      out.append(entry.data)
      let pad = alignUp(entry.data.count, to: alignment) - entry.data.count
      if pad > 0 {
        out.append(Data(repeating: 0, count: pad))
      }
    }
    return out
  }

  public static func write(
    entries: [GGUFWriteEntry],
    metadata: [(String, GGUFMetadataValue)] = [],
    alignment: Int = GGUFFile.defaultAlignment,
    to url: URL
  ) throws {
    let data = try serialize(entries: entries, metadata: metadata, alignment: alignment)
    try data.write(to: url, options: .atomic)
  }

  private static func alignUp(_ value: Int, to alignment: Int) -> Int {
    let rem = value % alignment
    return rem == 0 ? value : value + (alignment - rem)
  }

  private static func appendUInt32(_ value: UInt32, to data: inout Data) {
    var le = value.littleEndian
    withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
  }

  private static func appendUInt64(_ value: UInt64, to data: inout Data) {
    var le = value.littleEndian
    withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
  }

  private static func appendString(_ value: String, to data: inout Data) {
    let utf8 = Array(value.utf8)
    appendUInt64(UInt64(utf8.count), to: &data)
    data.append(contentsOf: utf8)
  }

  private static func metadataTypeCode(_ value: GGUFMetadataValue) -> UInt32 {
    switch value {
    case .uint8: return 0
    case .int8: return 1
    case .uint16: return 2
    case .int16: return 3
    case .uint32: return 4
    case .int32: return 5
    case .float32: return 6
    case .bool: return 7
    case .string: return 8
    case .array: return 9
    case .uint64: return 10
    case .int64: return 11
    case .float64: return 12
    }
  }

  private static func appendMetadataPayload(_ value: GGUFMetadataValue, to data: inout Data) {
    switch value {
    case .uint8(let v):
      data.append(v)
    case .int8(let v):
      data.append(UInt8(bitPattern: v))
    case .uint16(let v):
      var le = v.littleEndian
      withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    case .int16(let v):
      var le = v.littleEndian
      withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    case .uint32(let v):
      appendUInt32(v, to: &data)
    case .int32(let v):
      appendUInt32(UInt32(bitPattern: v), to: &data)
    case .float32(let v):
      appendUInt32(v.bitPattern, to: &data)
    case .bool(let v):
      data.append(v ? 1 : 0)
    case .string(let v):
      appendString(v, to: &data)
    case .uint64(let v):
      appendUInt64(v, to: &data)
    case .int64(let v):
      appendUInt64(UInt64(bitPattern: v), to: &data)
    case .float64(let v):
      appendUInt64(v.bitPattern, to: &data)
    case .array(let items):
      let elemType: UInt32 = items.first.map(metadataTypeCode) ?? 4
      appendUInt32(elemType, to: &data)
      appendUInt64(UInt64(items.count), to: &data)
      for item in items {
        appendMetadataPayload(item, to: &data)
      }
    }
  }

  private static func appendMetadataValue(_ value: GGUFMetadataValue, to data: inout Data) {
    appendUInt32(metadataTypeCode(value), to: &data)
    appendMetadataPayload(value, to: &data)
  }
}
