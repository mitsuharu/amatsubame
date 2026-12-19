import AmatsubameCore
import Foundation

public struct SafetensorsWriteEntry: Sendable {
  public let name: String
  public let dtype: DType
  public let shape: TensorShape
  public let data: Data

  public init(name: String, dtype: DType, shape: TensorShape, data: Data) throws {
    let expected = try shape.byteCount(dtype: dtype)
    guard data.count == expected else {
      throw WeightsError.tensorByteLengthMismatch(
        tensor: name,
        expected: expected,
        actual: data.count
      )
    }
    self.name = name
    self.dtype = dtype
    self.shape = shape
    self.data = data
  }
}

// Tier 1 ユニットテストおよび Tiny モデル出力向けの最小 Safetensors ライター。
public enum SafetensorsWriter {
  private struct DynamicKey: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }

    init(stringValue: String) {
      self.stringValue = stringValue
    }

    init?(intValue: Int) {
      nil
    }
  }

  private struct EncodedTensorEntry: Encodable {
    let dtype: String
    let shape: [Int]
    let dataOffsets: [Int]

    enum CodingKeys: String, CodingKey {
      case dtype
      case shape
      case dataOffsets = "data_offsets"
    }
  }

  private struct EncodedHeader: Encodable {
    let metadata: [String: String]
    let entries: [(String, EncodedTensorEntry)]

    func encode(to encoder: Encoder) throws {
      var container = encoder.container(keyedBy: DynamicKey.self)
      if !metadata.isEmpty {
        try container.encode(metadata, forKey: DynamicKey(stringValue: "__metadata__"))
      }
      for (name, entry) in entries {
        try container.encode(entry, forKey: DynamicKey(stringValue: name))
      }
    }
  }

  public static func serialize(
    entries: [SafetensorsWriteEntry],
    metadata: [String: String] = [:]
  ) throws -> Data {
    let sortedEntries = entries.sorted { $0.name < $1.name }
    var encodedEntries: [(String, EncodedTensorEntry)] = []
    encodedEntries.reserveCapacity(sortedEntries.count)

    var offset = 0
    for entry in sortedEntries {
      let end = offset + entry.data.count
      encodedEntries.append(
        (
          entry.name,
          EncodedTensorEntry(
            dtype: entry.dtype.safetensorsCode,
            shape: entry.shape.dimensions,
            dataOffsets: [offset, end]
          )
        )
      )
      offset = end
    }

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let headerData = try encoder.encode(
      EncodedHeader(metadata: metadata, entries: encodedEntries)
    )

    var output = Data()
    output.reserveCapacity(8 + headerData.count + offset)

    var headerLen = UInt64(headerData.count).littleEndian
    withUnsafeBytes(of: &headerLen) { output.append(contentsOf: $0) }
    output.append(headerData)
    for entry in sortedEntries {
      output.append(entry.data)
    }
    return output
  }

  public static func write(
    entries: [SafetensorsWriteEntry],
    metadata: [String: String] = [:],
    to url: URL
  ) throws {
    let data = try serialize(entries: entries, metadata: metadata)
    try data.write(to: url, options: .atomic)
  }
}
