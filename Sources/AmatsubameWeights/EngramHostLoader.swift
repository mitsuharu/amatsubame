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

  // 指定した 1 行だけをホスト RAM / mmap からスライス読み出しして FP32 展開する（ゼロ VRAM・ヒープ確保ゼロ）。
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
    let dim = headDim

    try output.withUnsafeMutableBufferPointer { dstBuf in
      guard let dstBase = dstBuf.baseAddress else { return }
      try weightStore.withTensorBytes(for: shard.tensorName) { raw in
        guard rowByteEnd <= raw.count else {
          throw WeightsError.invalidTensorBounds(
            tensor: shard.tensorName,
            start: rowByteStart,
            end: rowByteEnd,
            fileSize: raw.count
          )
        }
        let slice = UnsafeRawBufferPointer(rebasing: raw[rowByteStart..<rowByteEnd])
        try GGMLDequantizer.dequantizeRow(
          bytes: slice,
          elementCount: dim,
          format: shard.quantFormat,
          into: dstBase + offset
        )
      }
    }

    statsLock.lock()
    rowsGathered += 1
    bytesReadFromHost += UInt64(shard.rowByteLength)
    statsLock.unlock()
  }

  // 全トークン・全ヘッド分の行 ID 列をヒープ確保ゼロ・単一ロック（単一シャード時は CPUWorkerPool 並列）で一括収集する。
  public func gatherRowsBatch(_ rowIds: [Int], into output: inout [Float]) throws {
    let count = rowIds.count
    if count == 0 { return }
    guard output.count >= count * headDim else {
      throw WeightsError.invalidTensorBounds(
        tensor: "engram_output",
        start: 0,
        end: count * headDim,
        fileSize: output.count
      )
    }
    for rowId in rowIds {
      guard rowId >= 0, rowId < totalRows else {
        throw WeightsError.invalidEngramRow(rowId: rowId, totalRows: totalRows)
      }
    }

    if shards.count == 1 {
      let shard = shards[0]
      let rowBytes = shard.rowByteLength
      let fmt = shard.quantFormat
      let dim = headDim
      let maxNeededEnd = (shard.rowCount) * rowBytes
      try output.withUnsafeMutableBufferPointer { dstBuf in
        guard let dstBase = dstBuf.baseAddress else { return }
        try weightStore.withTensorBytes(for: shard.tensorName) { raw in
          guard maxNeededEnd <= raw.count else {
            throw WeightsError.invalidTensorBounds(
              tensor: shard.tensorName,
              start: 0,
              end: maxNeededEnd,
              fileSize: raw.count
            )
          }
          guard let rawBase = raw.baseAddress else { return }
          let dstAddr = Int(bitPattern: dstBase)
          let srcAddr = Int(bitPattern: rawBase)
          if count >= 8 {
            CPUWorkerPool.shared.parallelForRange(
              count: count, minChunkPerThread: count >= 64 ? 32 : 2
            ) {
              start, end in
              let outPtr = UnsafeMutablePointer<Float>(bitPattern: dstAddr)!
              let inPtr = UnsafeRawPointer(bitPattern: srcAddr)!
              for idx in start..<end {
                let r = rowIds[idx] - shard.startRow
                let slice = UnsafeRawBufferPointer(start: inPtr + r * rowBytes, count: rowBytes)
                try? GGMLDequantizer.dequantizeRow(
                  bytes: slice,
                  elementCount: dim,
                  format: fmt,
                  into: outPtr + idx * dim
                )
              }
            }
          } else {
            for idx in 0..<count {
              let r = rowIds[idx] - shard.startRow
              let slice = UnsafeRawBufferPointer(start: rawBase + r * rowBytes, count: rowBytes)
              try GGMLDequantizer.dequantizeRow(
                bytes: slice,
                elementCount: dim,
                format: fmt,
                into: dstBase + idx * dim
              )
            }
          }
        }
      }
      statsLock.lock()
      rowsGathered += UInt64(count)
      bytesReadFromHost += UInt64(count * rowBytes)
      statsLock.unlock()
      return
    }

    let dim = headDim
    var totalBytesRead: UInt64 = 0
    try output.withUnsafeMutableBufferPointer { dstBuf in
      guard let dstBase = dstBuf.baseAddress else { return }
      for (idx, rowId) in rowIds.enumerated() {
        let shard = findShard(for: rowId)
        let localRow = rowId - shard.startRow
        let rowByteStart = localRow * shard.rowByteLength
        let rowByteEnd = rowByteStart + shard.rowByteLength
        try weightStore.withTensorBytes(for: shard.tensorName) { raw in
          guard rowByteEnd <= raw.count else {
            throw WeightsError.invalidTensorBounds(
              tensor: shard.tensorName,
              start: rowByteStart,
              end: rowByteEnd,
              fileSize: raw.count
            )
          }
          let slice = UnsafeRawBufferPointer(rebasing: raw[rowByteStart..<rowByteEnd])
          try GGMLDequantizer.dequantizeRow(
            bytes: slice,
            elementCount: dim,
            format: shard.quantFormat,
            into: dstBase + idx * dim
          )
        }
        totalBytesRead += UInt64(shard.rowByteLength)
      }
    }
    statsLock.lock()
    rowsGathered += UInt64(count)
    bytesReadFromHost += totalBytesRead
    statsLock.unlock()
  }

  // 1 トークン分（例: 16 ヘッド = 16 行）をまとめてホストから収集する。
  public func gatherRows(_ rowIds: [Int]) throws -> [Float] {
    var output = [Float](repeating: 0, count: rowIds.count * headDim)
    try gatherRowsBatch(rowIds, into: &output)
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
