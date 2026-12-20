import AmatsubameCore
import Foundation

// Engram / PLE ホスト側ローダーの統計情報（ゼロ VRAM 不変条件の計測用）。
public struct EngramHostStats: Sendable, Equatable {
  public let rowsGathered: UInt64
  public let bytesReadFromHost: UInt64
  public let totalTableBytes: UInt64
  public let vramBytesAllocated: UInt64
  public let shardCount: Int
  public let totalRows: Int

  public init(
    rowsGathered: UInt64,
    bytesReadFromHost: UInt64,
    totalTableBytes: UInt64,
    vramBytesAllocated: UInt64 = 0,
    shardCount: Int,
    totalRows: Int
  ) {
    self.rowsGathered = rowsGathered
    self.bytesReadFromHost = bytesReadFromHost
    self.totalTableBytes = totalTableBytes
    self.vramBytesAllocated = vramBytesAllocated
    self.shardCount = shardCount
    self.totalRows = totalRows
  }
}

// Layer 1 の巨大 Engram / PLE N-gram 埋め込みテーブル（約 20.5B パラメータ / Q4 で約 11.5 GB）を
// VRAM へ一切載せず、ホスト RAM / mmap から O(1) 行参照＋オンザフライ展開する専用ローダー。
// 公式 Safetensors の 128 シャード形式（F32/BF16/F16）と
// GGUF の単一結合テンソル形式（per_layer_token_embd.weight, IQ4_NL/Q8_0/K-quant 等）の両方に対応する。
public final class EngramHostLoader: @unchecked Sendable {
  public struct ShardDescriptor: Sendable, Equatable {
    public let tensorName: String
    public let startRow: Int
    public let rowCount: Int
    public let quantFormat: QuantFormat
    public let rowByteLength: Int
    public let totalByteLength: Int

    public init(
      tensorName: String,
      startRow: Int,
      rowCount: Int,
      quantFormat: QuantFormat,
      rowByteLength: Int,
      totalByteLength: Int
    ) {
      self.tensorName = tensorName
      self.startRow = startRow
      self.rowCount = rowCount
      self.quantFormat = quantFormat
      self.rowByteLength = rowByteLength
      self.totalByteLength = totalByteLength
    }
  }

  public let headDim: Int
  public let totalRows: Int
  public let totalTableBytes: UInt64
  public let shards: [ShardDescriptor]

  public var shardCount: Int {
    shards.count
  }

  private let weightStore: any WeightStore
  private let statsLock = NSLock()
  private var rowsGathered: UInt64 = 0
  private var bytesReadFromHost: UInt64 = 0

  public init(
    from store: any WeightStore,
    layerIndex: Int,
    headDim: Int,
    splitParts: Int
  ) throws {
    let embPrefix = "model.language_model.layers.\(layerIndex).ple.ple_embedding"
    let unifiedName = "\(embPrefix).ngram_embedding.weight"

    var descriptors: [ShardDescriptor] = []
    var runningRow = 0
    var runningBytes: UInt64 = 0

    // GGUF 由来の単一結合テンソルが存在する場合はそれを優先し、
    // なければ Safetensors の shard_0..<splitParts を連結索引する。
    if let unifiedMeta = store.metadata(for: unifiedName) {
      let descriptor = try Self.makeDescriptor(
        meta: unifiedMeta,
        startRow: 0,
        expectedHeadDim: headDim
      )
      descriptors.append(descriptor)
      runningRow = descriptor.rowCount
      runningBytes = UInt64(descriptor.totalByteLength)
    } else {
      descriptors.reserveCapacity(splitParts)
      for shardIdx in 0..<splitParts {
        let shardName = "\(embPrefix).ngram_embedding.shard_\(shardIdx).weight"
        guard let meta = store.metadata(for: shardName) else {
          throw WeightsError.tensorNotFound(shardName)
        }
        let descriptor = try Self.makeDescriptor(
          meta: meta,
          startRow: runningRow,
          expectedHeadDim: headDim
        )
        descriptors.append(descriptor)
        runningRow += descriptor.rowCount
        runningBytes += UInt64(descriptor.totalByteLength)
      }
    }

    self.weightStore = store
    self.headDim = headDim
    self.shards = descriptors
    self.totalRows = runningRow
    self.totalTableBytes = runningBytes
  }

  // 指定した 1 行だけをホスト RAM / mmap からスライス読み出しして FP32 展開する（ゼロ VRAM）。
  public func gatherRow(rowId: Int, into output: inout [Float], offset: Int) throws {
    guard rowId >= 0, rowId < totalRows else {
      throw WeightsError.invalidEngramRow(rowId: rowId, totalRows: totalRows)
    }
    guard offset >= 0, offset + headDim <= output.count else {
      throw WeightsError.invalidTensorBounds(
        tensor: "engram_output",
        start: offset,
        end: offset + headDim,
        fileSize: output.count
      )
    }

    let shard = findShard(for: rowId)
    let localRow = rowId - shard.startRow
    let rowByteStart = localRow * shard.rowByteLength
    let rowByteEnd = rowByteStart + shard.rowByteLength

    let decoded = try weightStore.withTensorBytes(for: shard.tensorName) { raw -> [Float] in
      guard rowByteEnd <= raw.count else {
        throw WeightsError.invalidTensorBounds(
          tensor: shard.tensorName,
          start: rowByteStart,
          end: rowByteEnd,
          fileSize: raw.count
        )
      }
      let slice = UnsafeRawBufferPointer(rebasing: raw[rowByteStart..<rowByteEnd])
      return try GGMLDequantizer.dequantizeRow(
        bytes: slice,
        elementCount: headDim,
        format: shard.quantFormat
      )
    }

    for d in 0..<headDim {
      output[offset + d] = decoded[d]
    }

    statsLock.lock()
    rowsGathered += 1
    bytesReadFromHost += UInt64(shard.rowByteLength)
    statsLock.unlock()
  }

  // 1 トークン分（例: 16 ヘッド = 16 行）をまとめてホストから収集する。
  public func gatherRows(_ rowIds: [Int]) throws -> [Float] {
    var output = [Float](repeating: 0, count: rowIds.count * headDim)
    for (idx, rowId) in rowIds.enumerated() {
      try gatherRow(rowId: rowId, into: &output, offset: idx * headDim)
    }
    return output
  }

  public func stats() -> EngramHostStats {
    statsLock.lock()
    defer { statsLock.unlock() }
    return EngramHostStats(
      rowsGathered: rowsGathered,
      bytesReadFromHost: bytesReadFromHost,
      totalTableBytes: totalTableBytes,
      vramBytesAllocated: 0,
      shardCount: shards.count,
      totalRows: totalRows
    )
  }

  // MARK: - 内部ヘルパ

  private static func makeDescriptor(
    meta: TensorMetadata,
    startRow: Int,
    expectedHeadDim: Int
  ) throws -> ShardDescriptor {
    guard meta.shape.rank == 2, meta.shape.dimensions[1] == expectedHeadDim else {
      throw WeightsError.invalidEngramTableShape(
        tensor: meta.name,
        expectedHeadDim: expectedHeadDim,
        actualShape: meta.shape.dimensions
      )
    }
    let rowCount = meta.shape.dimensions[0]
    let rowByteLength = try meta.quantFormat.byteCount(forElementCount: expectedHeadDim)
    return ShardDescriptor(
      tensorName: meta.name,
      startRow: startRow,
      rowCount: rowCount,
      quantFormat: meta.quantFormat,
      rowByteLength: rowByteLength,
      totalByteLength: meta.byteLength
    )
  }

  // 128 シャードの昇順 startRow に対して O(log S) 二分探索を行う。
  private func findShard(for rowId: Int) -> ShardDescriptor {
    var lo = 0
    var hi = shards.count - 1
    while lo <= hi {
      let mid = lo + (hi - lo) / 2
      let shard = shards[mid]
      if rowId < shard.startRow {
        hi = mid - 1
      } else if rowId >= shard.startRow + shard.rowCount {
        lo = mid + 1
      } else {
        return shard
      }
    }
    return shards[shards.count - 1]
  }
}
