import AmatsubameCore
import Foundation

// 単一 Safetensors ファイルおよび model.safetensors.index.json による
// 複数シャードモデルを統一的に扱う WeightStore 実装。
public final class SafetensorsWeightStore: WeightStore {
  public let rootURL: URL
  public let shardNames: [String]
  public let tensorNames: [String]

  private let shards: [String: SafetensorsFile]
  private let tensorToShard: [String: String]

  private struct IndexFile: Decodable {
    let weightMap: [String: String]

    enum CodingKeys: String, CodingKey {
      case weightMap = "weight_map"
    }
  }

  public init(url: URL) throws {
    self.rootURL = url
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
      throw WeightsError.noWeightsFound(path: url.path)
    }

    if !isDir.boolValue {
      if url.lastPathComponent.hasSuffix(".index.json") {
        let (loadedShards, mapping) = try Self.loadSharded(indexURL: url)
        self.shards = loadedShards
        self.shardNames = loadedShards.keys.sorted()
        self.tensorToShard = mapping
        self.tensorNames = mapping.keys.sorted()
        return
      }
      let single = try SafetensorsFile(contentsOf: url)
      self.shards = [single.shardName: single]
      self.shardNames = [single.shardName]
      var mapping: [String: String] = [:]
      mapping.reserveCapacity(single.tensorNames.count)
      for name in single.tensorNames {
        mapping[name] = single.shardName
      }
      self.tensorToShard = mapping
      self.tensorNames = single.tensorNames
      return
    }

    let indexURL = url.appendingPathComponent("model.safetensors.index.json")
    if FileManager.default.fileExists(atPath: indexURL.path) {
      let (loadedShards, mapping) = try Self.loadSharded(indexURL: indexURL)
      self.shards = loadedShards
      self.shardNames = loadedShards.keys.sorted()
      self.tensorToShard = mapping
      self.tensorNames = mapping.keys.sorted()
      return
    }

    let singleURL = url.appendingPathComponent("model.safetensors")
    if FileManager.default.fileExists(atPath: singleURL.path) {
      let single = try SafetensorsFile(contentsOf: singleURL)
      self.shards = [single.shardName: single]
      self.shardNames = [single.shardName]
      var mapping: [String: String] = [:]
      mapping.reserveCapacity(single.tensorNames.count)
      for name in single.tensorNames {
        mapping[name] = single.shardName
      }
      self.tensorToShard = mapping
      self.tensorNames = single.tensorNames
      return
    }

    throw WeightsError.noWeightsFound(path: url.path)
  }

  private static func loadSharded(
    indexURL: URL
  ) throws -> ([String: SafetensorsFile], [String: String]) {
    let data: Data
    do {
      data = try Data(contentsOf: indexURL)
    } catch {
      throw WeightsError.invalidIndexFile(
        path: indexURL.path,
        reason: String(describing: error)
      )
    }

    let index: IndexFile
    do {
      index = try JSONDecoder().decode(IndexFile.self, from: data)
    } catch {
      throw WeightsError.invalidIndexFile(
        path: indexURL.path,
        reason: String(describing: error)
      )
    }
    guard !index.weightMap.isEmpty else {
      throw WeightsError.invalidIndexFile(path: indexURL.path, reason: "weight_map is empty.")
    }

    let baseDir = indexURL.deletingLastPathComponent()
    let uniqueShardNames = Set(index.weightMap.values).sorted()
    var loadedShards: [String: SafetensorsFile] = [:]
    loadedShards.reserveCapacity(uniqueShardNames.count)

    for shard in uniqueShardNames {
      // パストラバーサル防止のため、ディレクトリ区切りや .. を含むシャード名を拒否する。
      guard Self.isSafeShardFilename(shard) else {
        throw WeightsError.unsafeShardPath(shard: shard)
      }
      let shardURL = baseDir.appendingPathComponent(shard)
      loadedShards[shard] = try SafetensorsFile(contentsOf: shardURL, shardName: shard)
    }

    for (tensorName, shardName) in index.weightMap {
      guard let shard = loadedShards[shardName], shard.metadata(for: tensorName) != nil else {
        throw WeightsError.invalidIndexFile(
          path: indexURL.path,
          reason: "Tensor '\(tensorName)' listed in index is missing from shard '\(shardName)'."
        )
      }
    }

    return (loadedShards, index.weightMap)
  }

  private static func isSafeShardFilename(_ shard: String) -> Bool {
    guard !shard.isEmpty else { return false }
    if shard.hasPrefix("/") || shard.hasPrefix("\\") { return false }
    if shard.contains("..") || shard.contains("/") || shard.contains("\\") { return false }
    return true
  }

  public func advise(_ advice: MemoryAdvice, forShard shardName: String) {
    shards[shardName]?.advise(advice)
  }

  public func metadata(for name: String) -> TensorMetadata? {
    guard let shardName = tensorToShard[name] else { return nil }
    return shards[shardName]?.metadata(for: name)
  }

  public func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R {
    guard let shardName = tensorToShard[name], let shard = shards[shardName] else {
      throw WeightsError.tensorNotFound(name)
    }
    return try shard.withTensorBytes(for: name, body)
  }

  @discardableResult
  public func prefetchTensors(
    _ names: [String],
    maxBytes: Int? = nil,
    isCancelled: @Sendable () -> Bool = { false }
  ) -> Int {
    let limit = maxBytes ?? Int.max
    guard limit > 0, !names.isEmpty else { return 0 }

    var rangesByShard: [String: [Range<Int>]] = [:]
    var shardOrder: [String] = []
    var accumulated = 0

    for name in names {
      if accumulated >= limit || isCancelled() {
        break
      }
      guard let shardName = tensorToShard[name],
        let shard = shards[shardName],
        let meta = shard.metadata(for: name)
      else {
        continue
      }
      let clampedLen = min(meta.byteLength, limit - accumulated)
      guard clampedLen > 0 else { continue }
      if rangesByShard[shardName] == nil {
        shardOrder.append(shardName)
      }
      rangesByShard[shardName, default: []].append(
        meta.byteOffset..<(meta.byteOffset + clampedLen)
      )
      accumulated += clampedLen
    }

    var total = 0
    for shardName in shardOrder {
      if isCancelled() { break }
      guard let shard = shards[shardName],
        let ranges = rangesByShard[shardName],
        !ranges.isEmpty
      else {
        continue
      }
      total += shard.prefetchRanges(ranges, isCancelled: isCancelled)
    }
    return total
  }
}
