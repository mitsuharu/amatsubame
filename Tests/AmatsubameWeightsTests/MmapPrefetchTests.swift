import AmatsubameCore
import AmatsubameWeights
import Foundation
import Testing

@Suite("mmap ページキャッシュ先行ウォームアップ（madvise / PrefetchVirtualMemory）")
struct MmapPrefetchTests {
  @Test("MappedFile.coalesceRanges が重複・近接範囲を正しく結合し、離れた範囲を分離維持する")
  func testCoalesceRanges() {
    let ranges: [Range<Int>] = [
      10_000..<20_000,
      0..<4_096,
      5_000..<9_000,  // gap 904 <= 2048 -> merge with 0..<4096
      15_000..<25_000,  // overlaps 10_000..<20_000
      100_000..<110_000,  // gap 75_000 > 2048 -> separate
      50_000..<50_000,  // empty -> dropped
    ]
    let merged = MappedFile.coalesceRanges(ranges, maxGapBytes: 2_048)
    #expect(merged == [0..<25_000, 100_000..<110_000])
    #expect(MappedFile.coalesceRanges([], maxGapBytes: 4096).isEmpty)
  }

  @Test("MappedFile.advise(offset:length:) と prefetchRanges が境界クランプ・チャンク分割・キャンセルを安全に処理する")
  func testMappedFileRangePrefetchAndCancellation() throws {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-prefetch-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    let fileURL = dir.appendingPathComponent("blob.bin")
    let payload = Data(repeating: 0x5A, count: 128 * 1024)
    try payload.write(to: fileURL)

    let mapped = try MappedFile(contentsOf: fileURL)
    #expect(mapped.byteCount == 128 * 1024)

    // 範囲外・サイズ 0 の安全ガード
    #expect(!mapped.advise(.willNeed, offset: 0, length: 0))
    #expect(!mapped.advise(.willNeed, offset: 200 * 1024, length: 4096))

    // 正常範囲での先読み（チャンク 16 KiB）
    let prefetched = mapped.prefetchRanges(
      [4_096..<36_864, 40_960..<98_304],
      chunkBytes: 16 * 1024,
      maxGapBytes: 4_096
    )
    // ギャップ 4,096 <= maxGapBytes により [4_096, 98_304) に結合される
    #expect(prefetched == 98_304 - 4_096)

    // 即時キャンセル時は 0 バイトで打ち切られる
    let cancelledBytes = mapped.prefetchRanges(
      [0..<(128 * 1024)],
      chunkBytes: 16 * 1024,
      isCancelled: { true }
    )
    #expect(cancelledBytes == 0)
  }

  @Test("SafetensorsWeightStore と MmapPrefetchWarmup がオフロード層のみを非同期先読みし常駐層・Engram を除外する")
  func testSafetensorsWarmupTargetsOnlyOffloadedLayers() throws {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-st-prefetch-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    let fileURL = dir.appendingPathComponent("model.safetensors")
    let rawBytes = Data(repeating: 0x3F, count: 4_096)  // 1024 Float32 = 4 KiB per tensor
    try SafetensorsWriter.write(
      entries: [
        // Layer 0 (GPU 常駐 -> 先読み対象外)
        try SafetensorsWriteEntry(
          name: "model.language_model.layers.0.mlp.experts.gate_up_proj",
          dtype: .float32,
          shape: try TensorShape([2, 16, 32]),
          data: rawBytes
        ),
        try SafetensorsWriteEntry(
          name: "model.language_model.layers.0.mlp.experts.down_proj",
          dtype: .float32,
          shape: try TensorShape([2, 32, 16]),
          data: rawBytes
        ),
        // Layer 1 Engram（巨大ランダム参照 -> 先読み対象外）
        try SafetensorsWriteEntry(
          name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
          dtype: .float32,
          shape: try TensorShape([32, 32]),
          data: rawBytes
        ),
        // Layer 2 (オフロード対象 -> 先読み対象)
        try SafetensorsWriteEntry(
          name: "model.language_model.layers.2.mlp.experts.gate_proj",
          dtype: .float32,
          shape: try TensorShape([2, 16, 32]),
          data: rawBytes
        ),
        try SafetensorsWriteEntry(
          name: "model.language_model.layers.2.mlp.experts.up_proj",
          dtype: .float32,
          shape: try TensorShape([2, 16, 32]),
          data: rawBytes
        ),
        try SafetensorsWriteEntry(
          name: "model.language_model.layers.2.mlp.experts.down_proj",
          dtype: .float32,
          shape: try TensorShape([2, 32, 16]),
          data: rawBytes
        ),
        // MTP Layer 0 (オフロード対象)
        try SafetensorsWriteEntry(
          name: "mtp.layers.0.mlp.experts.gate_up_proj",
          dtype: .float32,
          shape: try TensorShape([2, 16, 32]),
          data: rawBytes
        ),
        try SafetensorsWriteEntry(
          name: "mtp.layers.0.mlp.experts.down_proj",
          dtype: .float32,
          shape: try TensorShape([2, 32, 16]),
          data: rawBytes
        ),
      ],
      to: fileURL
    )

    let store = try SafetensorsWeightStore(url: fileURL)
    let names = MmapPrefetchWarmup.offloadedMoETensorNames(
      offloadedLayers: Set([2]),
      mtpLayerCount: 1,
      store: store
    )
    #expect(
      names == [
        "model.language_model.layers.2.mlp.experts.gate_proj",
        "model.language_model.layers.2.mlp.experts.up_proj",
        "model.language_model.layers.2.mlp.experts.down_proj",
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.down_proj",
      ]
    )

    // maxBytes 上限が尊重されること（5 テンソル × 4096 B = 20480 B を 8192 B へ制限）
    let capped = store.prefetchTensors(names, maxBytes: 8_192)
    #expect(capped == 8_192)

    // 非同期ウォームアップが全 5 テンソル（20480 B）を完了できること
    let handle = try #require(
      MmapPrefetchWarmup.startOffloadedMoEWarmup(
        store: store,
        offloadedLayers: Set([2]),
        mtpLayerCount: 1,
        maxBytes: 1024 * 1024,
        idleGraceSeconds: 0
      )
    )
    handle.waitForCompletion()
    #expect(handle.prefetchedBytes == 5 * 4_096)

    // 推論中一時停止（ネスト対応）と再開後に全バイト先読み完了すること
    let pausedHandle = try #require(
      MmapPrefetchWarmup.startOffloadedMoEWarmup(
        store: store,
        offloadedLayers: Set([2]),
        mtpLayerCount: 1,
        maxBytes: 1024 * 1024,
        idleGraceSeconds: 0,
        initiallyPaused: true
      )
    )
    pausedHandle.beginInference()
    #expect(pausedHandle.isPausedForInference)
    #expect(pausedHandle.prefetchedBytes == 0)
    pausedHandle.endInference()
    #expect(pausedHandle.isPausedForInference)
    #expect(pausedHandle.prefetchedBytes == 0)
    pausedHandle.endInference()
    #expect(!pausedHandle.isPausedForInference)
    pausedHandle.waitForCompletion()
    #expect(pausedHandle.prefetchedBytes == 5 * 4_096)

    // 一時停止中の cancel() がデッドロックせず即時終了し 0 バイトで打ち切られること
    let cancelledWhilePaused = try #require(
      MmapPrefetchWarmup.startOffloadedMoEWarmup(
        store: store,
        offloadedLayers: Set([2]),
        mtpLayerCount: 1,
        maxBytes: 1024 * 1024,
        idleGraceSeconds: 0,
        initiallyPaused: true
      )
    )
    cancelledWhilePaused.cancel()
    cancelledWhilePaused.waitForCompletion()
    #expect(cancelledWhilePaused.isCancelled)
    #expect(cancelledWhilePaused.prefetchedBytes == 0)

    // 長めのアイドル猶予期間（30 s）中でも cancel() が即時起床して 0 バイト終了すること
    let cancelledInGrace = try #require(
      MmapPrefetchWarmup.startOffloadedMoEWarmup(
        store: store,
        offloadedLayers: Set([2]),
        mtpLayerCount: 1,
        maxBytes: 1024 * 1024,
        idleGraceSeconds: 30.0
      )
    )
    cancelledInGrace.beginInference()
    cancelledInGrace.cancel()
    cancelledInGrace.endInference()
    cancelledInGrace.waitForCompletion()
    #expect(cancelledInGrace.isCancelled)
    #expect(cancelledInGrace.prefetchedBytes == 0)

    // endInference() の過剰呼び出しでもカウンタが負にならないこと
    let directHandle = MmapPrefetchHandle(idleGraceSeconds: 0)
    directHandle.endInference()
    #expect(!directHandle.isPausedForInference)
    #expect(directHandle.waitUntilReadyToPrefetch())
    directHandle.beginInference()
    #expect(directHandle.isPausedForInference)
    directHandle.endInference()
    #expect(!directHandle.isPausedForInference)
    directHandle.cancel()
    #expect(!directHandle.waitUntilReadyToPrefetch())

    // 物理 RAM 50% 上限の計算確認
    #expect(
      MmapPrefetchWarmup.recommendedMaxPrefetchBytes(physicalMemoryBytes: 16 * 1024 * 1024 * 1024)
        == 8 * 1024 * 1024 * 1024
    )
  }

  @Test("GGUFWeightStore.prefetchTensors がファイルオフセット解決と上限・キャンセルを正しく処理する")
  func testGGUFWeightStorePrefetch() throws {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-gguf-prefetch-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    let ggufURL = dir.appendingPathComponent("mini.gguf")
    let data = Data(repeating: 0x33, count: 4_096)
    let serialized = try GGUFWriter.serialize(
      entries: [
        try GGUFWriteEntry(
          name: "blk.2.ffn_gate_exps.weight",
          shape: try TensorShape([1024]),
          quantFormat: .none(.float32),
          data: data
        ),
        try GGUFWriteEntry(
          name: "blk.2.ffn_down_exps.weight",
          shape: try TensorShape([1024]),
          quantFormat: .none(.float32),
          data: data
        ),
      ],
      metadata: [
        ("general.architecture", .string("qwen4exp"))
      ]
    )
    try serialized.write(to: ggufURL)

    let store = try GGUFWeightStore(urls: [ggufURL], mapQwen4Names: true)
    let names = MmapPrefetchWarmup.offloadedMoETensorNames(
      offloadedLayers: Set([2]),
      mtpLayerCount: 0,
      store: store
    )
    #expect(
      names == [
        "model.language_model.layers.2.mlp.experts.gate_proj",
        "model.language_model.layers.2.mlp.experts.down_proj",
      ]
    )
    let prefetched = store.prefetchTensors(names, maxBytes: 1024 * 1024)
    #expect(prefetched == 8_192)
    let capped = store.prefetchTensors(names, maxBytes: 4_096)
    #expect(capped == 4_096)
  }
}
