import AmatsubameCore
import Foundation

// 単一の .safetensors ファイルをゼロコピー mmap で読み込むリーダー。
public final class SafetensorsFile: Sendable {
  // 破損・悪意ある巨大ヘッダによる OOM を防ぐための上限（100 MB）。
  public static let maxHeaderBytes = 100 * 1024 * 1024

  public let url: URL
  public let shardName: String
  public let metadataHeader: [String: String]
  public let tensors: [String: TensorMetadata]
  public let tensorNames: [String]
  public let dataSectionOffset: Int

  private let mappedFile: MappedFile

  private struct DynamicKey: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }

    init?(stringValue: String) {
      self.stringValue = stringValue
    }

    init?(intValue: Int) {
      nil
    }
  }

  private struct RawTensorEntry: Decodable {
    let dtype: String
    let shape: [Int]
    let dataOffsets: [Int]

    enum CodingKeys: String, CodingKey {
      case dtype
      case shape
      case dataOffsets = "data_offsets"
    }
  }

  private struct ParsedHeader: Decodable {
    let metadata: [String: String]
    let entries: [String: RawTensorEntry]

    init(from decoder: Decoder) throws {
      let container = try decoder.container(keyedBy: DynamicKey.self)
      var meta: [String: String] = [:]
      var parsed: [String: RawTensorEntry] = [:]
      parsed.reserveCapacity(container.allKeys.count)

      for key in container.allKeys {
        if key.stringValue == "__metadata__" {
          meta = (try? container.decode([String: String].self, forKey: key)) ?? [:]
          continue
        }
        parsed[key.stringValue] = try container.decode(RawTensorEntry.self, forKey: key)
      }
      self.metadata = meta
      self.entries = parsed
    }
  }

  public init(contentsOf url: URL, shardName: String? = nil) throws {
    self.url = url
    self.shardName = shardName ?? url.lastPathComponent
    let mapped = try MappedFile(contentsOf: url)
    self.mappedFile = mapped

    let fileSize = mapped.byteCount
    guard fileSize >= 8 else {
      throw WeightsError.invalidSafetensorsHeader(
        path: url.path,
        reason: "File is smaller than the 8-byte header length prefix (\(fileSize) bytes)."
      )
    }

    let (headerSize, headerData) = try mapped.withUnsafeBytes { raw -> (Int, Data) in
      var rawLength: UInt64 = 0
      for byteIndex in 0..<8 {
        rawLength |= UInt64(raw[byteIndex]) << (byteIndex * 8)
      }
      guard rawLength <= UInt64(Self.maxHeaderBytes) else {
        throw WeightsError.invalidSafetensorsHeader(
          path: url.path,
          reason: "Header length \(rawLength) exceeds safety limit \(Self.maxHeaderBytes)."
        )
      }
      let headerInt = Int(rawLength)
      let (headerEnd, overflow) = 8.addingReportingOverflow(headerInt)
      guard !overflow, headerEnd <= fileSize else {
        throw WeightsError.invalidSafetensorsHeader(
          path: url.path,
          reason: "Header length \(headerInt) exceeds file size \(fileSize)."
        )
      }
      let slice = UnsafeRawBufferPointer(rebasing: raw[8..<headerEnd])
      return (headerInt, Data(slice))
    }

    let dataOffset = 8 + headerSize
    self.dataSectionOffset = dataOffset

    let parsedHeader: ParsedHeader
    do {
      parsedHeader = try JSONDecoder().decode(ParsedHeader.self, from: headerData)
    } catch {
      throw WeightsError.invalidSafetensorsHeader(
        path: url.path,
        reason: "Malformed Safetensors JSON header: \(error)"
      )
    }

    var parsedTensors: [String: TensorMetadata] = [:]
    parsedTensors.reserveCapacity(parsedHeader.entries.count)

    for (key, entry) in parsedHeader.entries {
      guard entry.dataOffsets.count == 2 else {
        throw WeightsError.invalidSafetensorsHeader(
          path: url.path,
          reason: "Tensor '\(key)' must have exactly 2 data_offsets."
        )
      }

      let dtype = try DType(safetensorsCode: entry.dtype)
      let shape = try TensorShape(entry.shape)
      let relStart = entry.dataOffsets[0]
      let relEnd = entry.dataOffsets[1]

      guard relStart >= 0, relEnd >= relStart else {
        throw WeightsError.invalidTensorBounds(
          tensor: key,
          start: relStart,
          end: relEnd,
          fileSize: fileSize
        )
      }
      let (absStart, startOverflow) = dataOffset.addingReportingOverflow(relStart)
      let (absEnd, endOverflow) = dataOffset.addingReportingOverflow(relEnd)
      guard !startOverflow, !endOverflow, absEnd <= fileSize else {
        throw WeightsError.invalidTensorBounds(
          tensor: key,
          start: relStart,
          end: relEnd,
          fileSize: fileSize
        )
      }

      let actualLength = relEnd - relStart
      let expectedLength = try shape.byteCount(dtype: dtype)
      guard actualLength == expectedLength else {
        throw WeightsError.tensorByteLengthMismatch(
          tensor: key,
          expected: expectedLength,
          actual: actualLength
        )
      }

      parsedTensors[key] = TensorMetadata(
        name: key,
        shape: shape,
        quantFormat: .none(dtype),
        byteOffset: absStart,
        byteLength: actualLength,
        shardName: self.shardName
      )
    }

    self.metadataHeader = parsedHeader.metadata
    self.tensors = parsedTensors
    self.tensorNames = parsedTensors.keys.sorted()
  }

  public func advise(_ advice: MemoryAdvice) {
    mappedFile.advise(advice)
  }

  @discardableResult
  public func prefetchRanges(
    _ ranges: [Range<Int>],
    chunkBytes: Int = 64 * 1024 * 1024,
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
      let start = meta.byteOffset
      let end = start + meta.byteLength
      let slice = UnsafeRawBufferPointer(rebasing: raw[start..<end])
      return try body(slice)
    }
  }
}
