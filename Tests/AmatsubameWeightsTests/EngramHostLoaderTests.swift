import AmatsubameCore
import AmatsubameWeights
import Foundation
import Testing

@Suite("Engram Host Loader (Zero-VRAM) Tests")
struct EngramHostLoaderTests {
  @Test("EngramHostLoader gathers quantized IQ4_NL rows directly from mmap GGUF with zero VRAM")
  func testQuantizedGGUFUnifiedEngramLoader() throws {
    let headDim = 32
    let totalRows = 6
    var originalRows: [[Float]] = []
    var encodedBytes: [UInt8] = []

    for r in 0..<totalRows {
      let row: [Float] = (0..<headDim).map { d in
        Float(r + 1) * 0.25 * (d % 2 == 0 ? 1.0 : -0.5)
      }
      originalRows.append(row)
      encodedBytes.append(contentsOf: try GGMLDequantizer.quantizeIQ4NL(row))
    }

    let tmpDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-engram-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let ggufURL = tmpDir.appendingPathComponent("engram-iq4nl.gguf")
    let entry = try GGUFWriteEntry(
      name: "per_layer_token_embd.weight",
      shape: try TensorShape([totalRows, headDim]),
      quantFormat: .ggmlIQ4NL,
      data: Data(encodedBytes)
    )
    try GGUFWriter.write(entries: [entry], to: ggufURL)

    let store = try GGUFWeightStore(url: ggufURL, mapQwen4Names: true)
    let loader = try EngramHostLoader(
      from: store,
      layerIndex: 1,
      headDim: headDim,
      splitParts: 128
    )

    #expect(loader.shardCount == 1)
    #expect(loader.totalRows == totalRows)
    #expect(loader.totalTableBytes == UInt64(encodedBytes.count))

    let gathered = try loader.gatherRows([0, 3, 5])
    #expect(gathered.count == 3 * headDim)

    for (outIdx, rowId) in [0, 3, 5].enumerated() {
      let base = outIdx * headDim
      for d in 0..<headDim {
        // IQ4_NL 4-bit 非線形量子化の許容誤差内で元の値と一致すること
        let err = abs(gathered[base + d] - originalRows[rowId][d])
        #expect(err < 0.25)
      }
    }

    let stats = loader.stats()
    #expect(stats.vramBytesAllocated == 0)
    #expect(stats.rowsGathered == 3)
    #expect(stats.bytesReadFromHost == UInt64(3 * 18))
  }

  @Test("EngramHostLoader performs binary search across multiple Safetensors shards")
  func testShardedSafetensorsEngramLoader() throws {
    let headDim = 4
    let shardRows = 3
    let numShards = 4

    let tmpDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-engram-st-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    var entries: [SafetensorsWriteEntry] = []
    for s in 0..<numShards {
      var values: [Float] = []
      for r in 0..<shardRows {
        let globalRow = s * shardRows + r
        for d in 0..<headDim {
          values.append(Float(globalRow * 10 + d))
        }
      }
      let data = values.withUnsafeBytes { Data($0) }
      entries.append(
        try SafetensorsWriteEntry(
          name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_\(s).weight",
          dtype: .float32,
          shape: try TensorShape([shardRows, headDim]),
          data: data
        )
      )
    }

    let stURL = tmpDir.appendingPathComponent("model.safetensors")
    try SafetensorsWriter.write(entries: entries, to: stURL)
    let store = try SafetensorsWeightStore(url: stURL)

    let loader = try EngramHostLoader(
      from: store,
      layerIndex: 1,
      headDim: headDim,
      splitParts: numShards
    )

    #expect(loader.shardCount == numShards)
    #expect(loader.totalRows == numShards * shardRows)

    // 先頭・境界・末尾の各行を正確に引けること
    let probeRows = [0, 2, 3, 5, 6, 11]
    let gathered = try loader.gatherRows(probeRows)
    for (idx, rowId) in probeRows.enumerated() {
      for d in 0..<headDim {
        #expect(gathered[idx * headDim + d] == Float(rowId * 10 + d))
      }
    }

    // 範囲外行は明示的エラーを返すこと
    #expect(throws: WeightsError.invalidEngramRow(rowId: 12, totalRows: 12)) {
      _ = try loader.gatherRows([12])
    }
    #expect(loader.stats().vramBytesAllocated == 0)
  }
}
