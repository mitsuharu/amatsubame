// 単一 GGUF v2/v3 ファイルのゼロコピー mmap リーダー（Qwen4-35B-A3B 限定サブセット）。

import AmatsubameCore
import Foundation

public enum GGUFMetadataValue: Sendable, Equatable {
  case uint8(UInt8)
  case int8(Int8)
  case uint16(UInt16)
  case int16(Int16)
  case uint32(UInt32)
  case int32(Int32)
  case float32(Float)
  case bool(Bool)
  case string(String)
  case uint64(UInt64)
  case int64(Int64)
  case float64(Double)
  case array([GGUFMetadataValue])

  public var stringValue: String? {
    if case .string(let v) = self { return v }
    return nil
  }

  public var boolValue: Bool? {
    if case .bool(let v) = self { return v }
    return nil
  }

  public var floatValue: Float? {
    switch self {
    case .float32(let v): return v
    case .float64(let v): return Float(v)
    default: return nil
    }
  }

  public var intValue: Int? {
    switch self {
    case .uint8(let v): return Int(v)
    case .int8(let v): return Int(v)
    case .uint16(let v): return Int(v)
    case .int16(let v): return Int(v)
    case .uint32(let v): return Int(v)
    case .int32(let v): return Int(v)
    case .uint64(let v): return Int(exactly: v)
    case .int64(let v): return Int(exactly: v)
    default: return nil
    }
  }

  public var int64Value: Int64? {
    switch self {
    case .uint8(let v): return Int64(v)
    case .int8(let v): return Int64(v)
    case .uint16(let v): return Int64(v)
    case .int16(let v): return Int64(v)
    case .uint32(let v): return Int64(v)
    case .int32(let v): return Int64(v)
    case .uint64(let v): return Int64(bitPattern: v)
    case .int64(let v): return v
    default: return nil
    }
  }

  public var int64ArrayValue: [Int64]? {
    guard case .array(let items) = self else { return nil }
    var out: [Int64] = []
    out.reserveCapacity(items.count)
    for item in items {
      guard let v = item.int64Value else { return nil }
      out.append(v)
    }
    return out
  }

  public var stringArrayValue: [String]? {
    guard case .array(let items) = self else { return nil }
    var out: [String] = []
    out.reserveCapacity(items.count)
    for item in items {
      guard let s = item.stringValue else { return nil }
      out.append(s)
    }
    return out
  }

  public var boolArrayValue: [Bool]? {
    guard case .array(let items) = self else { return nil }
    var out: [Bool] = []
    out.reserveCapacity(items.count)
    for item in items {
      guard case .bool(let b) = item else { return nil }
      out.append(b)
    }
    return out
  }
}
public final class GGUFFile: Sendable {
  public static let magic: [UInt8] = [0x47, 0x47, 0x55, 0x46]  // "GGUF"
  public static let defaultAlignment = 32

  public let url: URL
  public let shardName: String
  public let version: UInt32
  public let alignment: Int
  public let dataSectionOffset: Int
  public let metadata: [String: GGUFMetadataValue]
  public let tensors: [String: TensorMetadata]
  public let tensorNames: [String]

  private let mappedFile: MappedFile

  public init(contentsOf url: URL, shardName: String? = nil) throws {
    self.url = url
    self.shardName = shardName ?? url.lastPathComponent
    let mapped = try MappedFile(contentsOf: url)
    self.mappedFile = mapped

    let fileSize = mapped.byteCount
    guard fileSize >= 24 else {
      throw WeightsError.invalidGGUFFile(
        path: url.path,
        reason: "File smaller than 24-byte GGUF header (\(fileSize) bytes)."
      )
    }

    let parsed = try mapped.withUnsafeBytes { raw -> ParsedGGUF in
      var cursor = BinaryCursor(buffer: raw, path: url.path)
      let magicBytes = try cursor.readBytes(count: 4)
      guard magicBytes == Self.magic else {
        throw WeightsError.invalidGGUFFile(path: url.path, reason: "Invalid GGUF magic bytes.")
      }
      let version = try cursor.readUInt32()
      guard version == 2 || version == 3 else {
        throw WeightsError.invalidGGUFFile(
          path: url.path,
          reason: "Unsupported GGUF version \(version) (expected 2 or 3)."
        )
      }
      let tensorCount = try cursor.readUInt64AsInt(label: "tensor_count")
      let kvCount = try cursor.readUInt64AsInt(label: "metadata_kv_count")

      var kvMap: [String: GGUFMetadataValue] = [:]
      kvMap.reserveCapacity(min(kvCount, 1024))
      for _ in 0..<kvCount {
        let key = try cursor.readString()
        let valueType = try cursor.readUInt32()
        // 248K 語彙などの巨大トークン配列をスキップせずに型安全に読むか、
        // メモリ節約のため tokenizer.ggml.* 配列は件数だけ検証しつつ保持する。
        let value = try cursor.readMetadataValue(type: valueType)
        kvMap[key] = value
      }

      let alignment = kvMap["general.alignment"]?.intValue ?? Self.defaultAlignment
      guard alignment > 0 && (alignment & (alignment - 1)) == 0 else {
        throw WeightsError.invalidGGUFFile(
          path: url.path,
          reason: "Invalid general.alignment \(alignment) (must be a power of 2)."
        )
      }

      struct RawTensorHeader {
        let name: String
        let shape: TensorShape
        let quantFormat: QuantFormat
        let relativeOffset: Int
      }

      var rawHeaders: [RawTensorHeader] = []
      rawHeaders.reserveCapacity(tensorCount)
      for _ in 0..<tensorCount {
        let name = try cursor.readString()
        let ndims = Int(try cursor.readUInt32())
        guard ndims >= 0 && ndims <= 8 else {
          throw WeightsError.invalidGGUFFile(
            path: url.path,
            reason: "Invalid dimension count \(ndims) for '\(name)'."
          )
        }
        var ggmlDims: [Int] = []
        ggmlDims.reserveCapacity(ndims)
        for _ in 0..<ndims {
          ggmlDims.append(try cursor.readUInt64AsInt(label: "dim"))
        }
        // GGUF は内側次元が先頭のため、row-major の正規形状へ反転して格納する。
        let shape = try TensorShape(ggmlDims.reversed())
        let rawType = try cursor.readUInt32()
        let format = try Self.mapGGMLType(rawType, tensorName: name)
        let relOffset = try cursor.readUInt64AsInt(label: "tensor_offset")
        rawHeaders.append(
          RawTensorHeader(
            name: name,
            shape: shape,
            quantFormat: format,
            relativeOffset: relOffset
          )
        )
      }

      let dataStart = Self.alignUp(cursor.offset, to: alignment)
      guard dataStart <= fileSize else {
        throw WeightsError.invalidGGUFFile(
          path: url.path,
          reason: "Data section offset \(dataStart) exceeds file size \(fileSize)."
        )
      }

      var tensorMap: [String: TensorMetadata] = [:]
      tensorMap.reserveCapacity(rawHeaders.count)
      for header in rawHeaders {
        let byteLen = try header.shape.byteCount(quantFormat: header.quantFormat)
        let (absStart, ov1) = dataStart.addingReportingOverflow(header.relativeOffset)
        let (absEnd, ov2) = absStart.addingReportingOverflow(byteLen)
        guard !ov1, !ov2, absStart >= dataStart, absEnd <= fileSize else {
          throw WeightsError.invalidTensorBounds(
            tensor: header.name,
            start: header.relativeOffset,
            end: header.relativeOffset + byteLen,
            fileSize: fileSize
          )
        }
        tensorMap[header.name] = TensorMetadata(
          name: header.name,
          shape: header.shape,
          quantFormat: header.quantFormat,
          byteOffset: absStart,
          byteLength: byteLen,
          shardName: shardName ?? url.lastPathComponent
        )
      }

      return ParsedGGUF(
        version: version,
        alignment: alignment,
        dataSectionOffset: dataStart,
        metadata: kvMap,
        tensors: tensorMap
      )
    }

    self.version = parsed.version
    self.alignment = parsed.alignment
    self.dataSectionOffset = parsed.dataSectionOffset
    self.metadata = parsed.metadata
    self.tensors = parsed.tensors
    self.tensorNames = parsed.tensors.keys.sorted()
  }

  public func advise(_ advice: MemoryAdvice) {
    mappedFile.advise(advice)
  }

  @discardableResult
  public func prefetchRanges(
    _ ranges: [Range<Int>],
    chunkBytes: Int = 16 * 1024 * 1024,
    isCancelled: () -> Bool = { false }
  ) -> Int {
    mappedFile.prefetchRanges(ranges, chunkBytes: chunkBytes, isCancelled: isCancelled)
  }

  public func metadata(for name: String) -> TensorMetadata? {
    tensors[name]
  }

  public func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R {
    guard let meta = tensors[name] else {
      throw WeightsError.tensorNotFound(name)
    }
    return try mappedFile.withUnsafeBytes { raw in
      let slice = UnsafeRawBufferPointer(
        rebasing: raw[meta.byteOffset..<(meta.byteOffset + meta.byteLength)]
      )
      return try body(slice)
    }
  }

  public var supportsDirectTensorRead: Bool {
    MappedFile.supportsDirectRead
  }

  public func readTensorChunkDirect(
    for name: String,
    offset: Int,
    into destination: UnsafeMutableRawPointer,
    count: Int
  ) -> Bool {
    guard let meta = tensors[name], offset >= 0, count >= 0,
      offset + count <= meta.byteLength
    else {
      return false
    }
    return mappedFile.readDirect(offset: meta.byteOffset + offset, into: destination, count: count)
  }

  public func hostMappedSlice(
    for name: String,
    byteSubrange: Range<Int>? = nil
  ) -> HostMappedSlice? {
    guard let meta = tensors[name], let base = mappedFile.readOnlyBasePointer else { return nil }
    let relStart = byteSubrange?.lowerBound ?? 0
    let len = byteSubrange?.count ?? meta.byteLength
    guard relStart >= 0, len > 0, relStart + len <= meta.byteLength else { return nil }
    let absStart = meta.byteOffset + relStart
    guard absStart + len <= mappedFile.byteCount else { return nil }
    return HostMappedSlice(
      fileBase: base,
      fileByteCount: mappedFile.byteCount,
      tensorOffset: absStart,
      tensorByteLength: len,
      owner: mappedFile
    )
  }

  public static func mapGGMLType(_ rawType: UInt32, tensorName: String) throws -> QuantFormat {
    switch rawType {
    case 0: return .none(.float32)
    case 1: return .none(.float16)
    case 8: return .ggmlQ80
    case 10: return .ggmlQ2K
    case 11: return .ggmlQ3K
    case 12: return .ggmlQ4K
    case 13: return .ggmlQ5K
    case 14: return .ggmlQ6K
    case 15: return .ggmlQ8K
    case 16: return .ggmlIQ2XXS
    case 17: return .ggmlIQ2XS
    case 18: return .ggmlIQ3XXS
    case 19: return .ggmlIQ1S
    case 20: return .ggmlIQ4NL
    case 21: return .ggmlIQ3S
    case 22: return .ggmlIQ2S
    case 23: return .ggmlIQ4XS
    case 29: return .ggmlIQ1M
    case 30: return .none(.bfloat16)
    case 34: return .ggmlTQ10
    case 35: return .ggmlTQ20
    case 39: return .ggmlMXFP4
    case 40: return .ggmlNVFP4
    default:
      throw WeightsError.unsupportedGGMLType(tensor: tensorName, rawType: rawType)
    }
  }

  public static func ggmlTypeCode(for format: QuantFormat) throws -> UInt32 {
    switch format {
    case .none(.float32): return 0
    case .none(.float16): return 1
    case .ggmlQ80: return 8
    case .ggmlQ2K: return 10
    case .ggmlQ3K: return 11
    case .ggmlQ4K: return 12
    case .ggmlQ5K: return 13
    case .ggmlQ6K: return 14
    case .ggmlQ8K: return 15
    case .ggmlIQ2XXS: return 16
    case .ggmlIQ2XS: return 17
    case .ggmlIQ3XXS: return 18
    case .ggmlIQ1S: return 19
    case .ggmlIQ4NL: return 20
    case .ggmlIQ3S: return 21
    case .ggmlIQ2S: return 22
    case .ggmlIQ4XS: return 23
    case .ggmlIQ1M: return 29
    case .none(.bfloat16): return 30
    case .ggmlTQ10: return 34
    case .ggmlTQ20: return 35
    case .ggmlMXFP4: return 39
    case .ggmlNVFP4: return 40
    default:
      throw AmatsubameError.unsupportedDType(format.displayName)
    }
  }

  private static func alignUp(_ value: Int, to alignment: Int) -> Int {
    let rem = value % alignment
    return rem == 0 ? value : value + (alignment - rem)
  }

  private struct ParsedGGUF {
    let version: UInt32
    let alignment: Int
    let dataSectionOffset: Int
    let metadata: [String: GGUFMetadataValue]
    let tensors: [String: TensorMetadata]
  }

  private struct BinaryCursor {
    let buffer: UnsafeRawBufferPointer
    let path: String
    var offset: Int = 0

    mutating func require(_ count: Int) throws {
      let (end, overflow) = offset.addingReportingOverflow(count)
      guard count >= 0, !overflow, end <= buffer.count else {
        throw WeightsError.invalidGGUFFile(
          path: path,
          reason: "Unexpected EOF at offset \(offset) (requested \(count) bytes)."
        )
      }
    }

    mutating func readBytes(count: Int) throws -> [UInt8] {
      try require(count)
      let slice = Array(buffer[offset..<(offset + count)])
      offset += count
      return slice
    }

    mutating func readUInt8() throws -> UInt8 {
      try require(1)
      let v = buffer[offset]
      offset += 1
      return v
    }

    mutating func readUInt16() throws -> UInt16 {
      try require(2)
      let v = UInt16(buffer[offset]) | (UInt16(buffer[offset + 1]) << 8)
      offset += 2
      return v
    }

    mutating func readUInt32() throws -> UInt32 {
      try require(4)
      let v =
        UInt32(buffer[offset])
        | (UInt32(buffer[offset + 1]) << 8)
        | (UInt32(buffer[offset + 2]) << 16)
        | (UInt32(buffer[offset + 3]) << 24)
      offset += 4
      return v
    }

    mutating func readUInt64() throws -> UInt64 {
      try require(8)
      var v: UInt64 = 0
      for i in 0..<8 {
        v |= UInt64(buffer[offset + i]) << (i * 8)
      }
      offset += 8
      return v
    }

    mutating func readUInt64AsInt(label: String) throws -> Int {
      let raw = try readUInt64()
      guard let value = Int(exactly: raw) else {
        throw WeightsError.invalidGGUFFile(
          path: path,
          reason: "Integer overflow reading \(label): \(raw)."
        )
      }
      return value
    }

    mutating func readString() throws -> String {
      let len = try readUInt64AsInt(label: "string_length")
      let bytes = try readBytes(count: len)
      return String(decoding: bytes, as: UTF8.self)
    }

    mutating func readMetadataValue(type: UInt32) throws -> GGUFMetadataValue {
      switch type {
      case 0: return .uint8(try readUInt8())
      case 1: return .int8(Int8(bitPattern: try readUInt8()))
      case 2: return .uint16(try readUInt16())
      case 3: return .int16(Int16(bitPattern: try readUInt16()))
      case 4: return .uint32(try readUInt32())
      case 5: return .int32(Int32(bitPattern: try readUInt32()))
      case 6: return .float32(Float(bitPattern: try readUInt32()))
      case 7: return .bool((try readUInt8()) != 0)
      case 8: return .string(try readString())
      case 9:
        let elemType = try readUInt32()
        let count = try readUInt64AsInt(label: "array_length")
        var items: [GGUFMetadataValue] = []
        items.reserveCapacity(min(count, 4096))
        for _ in 0..<count {
          items.append(try readMetadataValue(type: elemType))
        }
        return .array(items)
      case 10: return .uint64(try readUInt64())
      case 11: return .int64(Int64(bitPattern: try readUInt64()))
      case 12: return .float64(Double(bitPattern: try readUInt64()))
      default:
        throw WeightsError.invalidGGUFFile(
          path: path,
          reason: "Unknown GGUF metadata value type \(type)."
        )
      }
    }
  }
}
