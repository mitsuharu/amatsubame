import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

@Suite("Tiered Offload & Expert LRU Cache Tests")
struct OffloadManagerTests {
  // MARK: - ポリシーと予算検証

  @Test("RTX 4070 preset calculates slab count and enforces zero-VRAM Engram invariant")
  func testRTX4070PresetAndZeroVRAMEngram() throws {
    // Qwen4-35B-A3B Q4 の 1 エキスパート概算: ~2.1 MB
    let slabBytes = 2_100_000
    let policy = try OffloadPolicy.rtx4070Default(expertSlabBytes: slabBytes)

    #expect(policy.placementTier(for: .resident) == .vram)
    #expect(policy.placementTier(for: .inferenceState) == .vram)
    #expect(policy.placementTier(for: .moeExpert) == .vram)
    #expect(policy.placementTier(for: .engramTable) == .ram)
    // (10 GiB - 4.5 GB) / 2.1 MB >= 2500 スラブ
    #expect(policy.expertSlabCount >= 2500)
    #expect(
      policy.residentReserveBytes + policy.expertPoolBudgetBytes <= policy.totalVRAMBudgetBytes
    )
  }

  @Test("Policy rejects placing Engram table in VRAM and detects VRAM budget overflow")
  func testPolicyValidationRejectsInvalidConfigs() {
    #expect(throws: OffloadError.self) {
      _ = try OffloadPolicy(
        totalVRAMBudgetBytes: 1024 * 1024,
        residentReserveBytes: 0,
        expertSlabBytes: 1024,
        expertSlabCount: 4,
        engramStorageTier: .vram
      )
    }

    #expect(throws: OffloadError.self) {
      _ = try OffloadPolicy(
        totalVRAMBudgetBytes: 4096,
        residentReserveBytes: 2048,
        expertSlabBytes: 1024,
        expertSlabCount: 4
      )
    }
  }

  // MARK: - LRU 順序・退避・ピン保護

  @Test("LRU cache evicts least recently used unpinned expert and updates stats accurately")
  func testLRUEvictionOrderAndStats() throws {
    let backend = CPUBackend()
    let slabBytes = 16
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: 1024,
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 3,
      missStrategy: .dmaToVRAM
    )
    let manager = try OffloadManager(policy: policy, backend: backend)

    func makeBytes(_ tag: UInt8) -> [UInt8] {
      Array(repeating: tag, count: slabBytes)
    }

    let k0 = ExpertKey(layerIndex: 0, expertIndex: 0)
    let k1 = ExpertKey(layerIndex: 0, expertIndex: 1)
    let k2 = ExpertKey(layerIndex: 0, expertIndex: 2)
    let k3 = ExpertKey(layerIndex: 0, expertIndex: 3)

    // k0, k1, k2 を順にロード（すべて miss）
    for (idx, key) in [k0, k1, k2].enumerated() {
      let bytes = makeBytes(UInt8(idx + 1))
      try manager.withExpert(
        key: key,
        byteLength: slabBytes,
        provideBytes: { upload in try bytes.withUnsafeBytes(upload) },
        body: { acquired in
          guard case .vramSlab(_, _, _, _, _, let hit) = acquired else {
            Issue.record("Expected VRAM slab")
            return
          }
          #expect(!hit)
        }
      )
    }
    #expect(manager.lruOrderKeys() == [k2, k1, k0])

    // k0 に再アクセスして MRU に引き上げる（hit）
    try manager.withExpert(
      key: k0,
      byteLength: slabBytes,
      provideBytes: { _ in Issue.record("Should not reload on cache hit") },
      body: { acquired in
        guard case .vramSlab(_, _, let buf, let byteOffset, _, let hit) = acquired else {
          Issue.record("Expected VRAM slab")
          return
        }
        #expect(hit)
        var downloaded = [UInt8](repeating: 0, count: slabBytes)
        try downloaded.withUnsafeMutableBytes { dest in
          try backend.download(from: buf, offset: byteOffset, into: dest)
        }
        #expect(downloaded == makeBytes(1))
      }
    )
    #expect(manager.lruOrderKeys() == [k0, k2, k1])

    // k3 をロードすると LRU 末尾の k1 が退避される
    let b3 = makeBytes(4)
    try manager.withExpert(
      key: k3,
      byteLength: slabBytes,
      provideBytes: { upload in try b3.withUnsafeBytes(upload) },
      body: { acquired in
        #expect(acquired.isVRAMResident)
      }
    )
    #expect(manager.lruOrderKeys() == [k3, k0, k2])
    #expect(!manager.isResidentInVRAM(k1))

    let stats = manager.stats()
    #expect(stats.cacheHits == 1)
    #expect(stats.cacheMisses == 4)
    #expect(stats.evictions == 1)
    #expect(stats.cpuFallbacks == 0)
    #expect(stats.bytesTransferredToVRAM == UInt64(4 * slabBytes))
    #expect(stats.currentPinnedSlabs == 0)
    #expect(stats.currentResidentSlabs == 3)
  }

  @Test("Pinned slabs cannot be evicted; strict mode throws and fallback mode uses CPU")
  func testPinProtectionAndFallbackModes() throws {
    let backend = CPUBackend()
    let slabBytes = 16
    let payload = [UInt8](repeating: 0xAB, count: slabBytes)

    // 1. 厳格 dmaToVRAM モード: 全スラブピン留め中は noEvictableSlab を投げる
    let strictPolicy = try OffloadPolicy(
      totalVRAMBudgetBytes: 1024,
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 2,
      missStrategy: .dmaToVRAM
    )
    let strictManager = try OffloadManager(policy: strictPolicy, backend: backend)
    let k0 = ExpertKey(layerIndex: 0, expertIndex: 0)
    let k1 = ExpertKey(layerIndex: 0, expertIndex: 1)
    let k2 = ExpertKey(layerIndex: 0, expertIndex: 2)

    let a0 = try strictManager.acquireExpert(
      key: k0,
      byteLength: slabBytes,
      provideBytes: { upload in try payload.withUnsafeBytes(upload) }
    )
    let a1 = try strictManager.acquireExpert(
      key: k1,
      byteLength: slabBytes,
      provideBytes: { upload in try payload.withUnsafeBytes(upload) }
    )

    #expect(
      throws: OffloadError.noEvictableSlab(requested: k2, activePinnedCount: 2, capacity: 2)
    ) {
      _ = try strictManager.acquireExpert(
        key: k2,
        byteLength: slabBytes,
        provideBytes: { upload in try payload.withUnsafeBytes(upload) }
      )
    }

    // a0 のみピン解除すれば k0（ピン 0）が退避され、ピン留め中の k1 は保護される
    try strictManager.releaseExpert(a0)
    let a2 = try strictManager.acquireExpert(
      key: k2,
      byteLength: slabBytes,
      provideBytes: { upload in try payload.withUnsafeBytes(upload) }
    )
    #expect(strictManager.isResidentInVRAM(k1))
    #expect(strictManager.isResidentInVRAM(k2))
    #expect(!strictManager.isResidentInVRAM(k0))
    try strictManager.releaseExpert(a1)
    try strictManager.releaseExpert(a2)

    // 2. dmaWithCPUFallback モード: 全スラブピン留め中はエラーにせず CPU フォールバックへ逃がす
    let fallbackPolicy = try OffloadPolicy(
      totalVRAMBudgetBytes: 1024,
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 1,
      missStrategy: .dmaWithCPUFallback
    )
    let fallbackManager = try OffloadManager(policy: fallbackPolicy, backend: backend)
    let pinned = try fallbackManager.acquireExpert(
      key: k0,
      byteLength: slabBytes,
      provideBytes: { upload in try payload.withUnsafeBytes(upload) }
    )
    let fb = try fallbackManager.acquireExpert(
      key: k1,
      byteLength: slabBytes,
      provideBytes: { _ in Issue.record("CPU fallback must not invoke DMA upload") }
    )
    #expect(fb == .cpuFallback(key: k1))
    #expect(fallbackManager.stats().cpuFallbacks == 1)
    try fallbackManager.releaseExpert(pinned)
    try fallbackManager.releaseExpert(fb)
  }

  @Test("Hybrid CPU mode serves preloaded hot experts from VRAM and misses directly on CPU")
  func testHybridCPUFallbackWithPreloadedHotExperts() throws {
    let backend = CPUBackend()
    let slabBytes = 32
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: 1024,
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 2,
      missStrategy: .hybridCPUFallback
    )
    let manager = try OffloadManager(policy: policy, backend: backend)

    let hotKey = ExpertKey(layerIndex: 2, expertIndex: 5)
    let coldKey = ExpertKey(layerIndex: 2, expertIndex: 99)
    let hotPayload = [UInt8](repeating: 0x5A, count: slabBytes)

    let preloaded = try manager.preloadExpert(
      key: hotKey,
      byteLength: slabBytes,
      provideBytes: { upload in try hotPayload.withUnsafeBytes(upload) }
    )
    #expect(preloaded)

    // ホットエキスパートは VRAM ヒット
    try manager.withExpert(
      key: hotKey,
      byteLength: slabBytes,
      provideBytes: { _ in Issue.record("Hot expert should hit VRAM") },
      body: { acquired in
        guard case .vramSlab(_, _, _, _, _, let hit) = acquired else {
          Issue.record("Expected VRAM hit")
          return
        }
        #expect(hit)
      }
    )

    // コールドエキスパートは PCIe 転送せず CPU フォールバック
    try manager.withExpert(
      key: coldKey,
      byteLength: slabBytes,
      provideBytes: { _ in Issue.record("Cold expert should not DMA in hybridCPUFallback mode") },
      body: { acquired in
        #expect(acquired == .cpuFallback(key: coldKey))
      }
    )

    let stats = manager.stats()
    #expect(stats.cacheHits == 1)
    #expect(stats.cpuFallbacks == 1)
    #expect(stats.bytesTransferredToVRAM == UInt64(slabBytes))
  }

  @Test("CPU-only preset routes all experts to CPU fallback with zero VRAM allocations")
  func testCPUOnlyPreset() throws {
    let backend = CPUBackend()
    let policy = try OffloadPolicy.cpuOnly(engramStorageTier: .mmapDisk)
    let manager = try OffloadManager(policy: policy, backend: backend)

    #expect(manager.placementTier(for: .resident) == .ram)
    #expect(manager.placementTier(for: .moeExpert) == .ram)
    #expect(manager.placementTier(for: .engramTable) == .mmapDisk)

    let key = ExpertKey(layerIndex: 0, expertIndex: 0)
    try manager.withExpert(
      key: key,
      byteLength: 128,
      provideBytes: { _ in Issue.record("CPU-only preset must not DMA") },
      body: { acquired in
        #expect(acquired == .cpuFallback(key: key))
      }
    )
    #expect(manager.stats().cpuFallbacks == 1)
    #expect(manager.stats().slabCapacity == 0)
  }

  @Test("Failed DMA upload cleanly aborts slab reservation without poisoning cache")
  func testFailedUploadAbortsCleanly() throws {
    struct SimulatedIOError: Error {}

    let backend = CPUBackend()
    let slabBytes = 16
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: 1024,
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 1,
      missStrategy: .dmaToVRAM
    )
    let manager = try OffloadManager(policy: policy, backend: backend)
    let key = ExpertKey(layerIndex: 1, expertIndex: 7)

    #expect(throws: SimulatedIOError.self) {
      _ = try manager.acquireExpert(
        key: key,
        byteLength: slabBytes,
        provideBytes: { _ in throw SimulatedIOError() }
      )
    }

    // 失敗したスラブが解放されていれば直後の再試行が正常に成功する
    let payload = [UInt8](repeating: 0x33, count: slabBytes)
    try manager.withExpert(
      key: key,
      byteLength: slabBytes,
      provideBytes: { upload in try payload.withUnsafeBytes(upload) },
      body: { acquired in
        #expect(acquired.isVRAMResident)
      }
    )
    #expect(manager.stats().currentPinnedSlabs == 0)
    #expect(manager.stats().currentResidentSlabs == 1)
  }

  // MARK: - 並行競合・スラブ実行シミュレーションテスト

  @Test("Concurrent tasks share slabs safely with singleflight coalescing and zero data corruption")
  func testConcurrentOffloadStressAndDataIntegrity() async throws {
    let backend = CPUBackend()
    let outFeatures = 8
    let inFeatures = 8
    let elemCount = outFeatures * inFeatures
    let slabBytes = elemCount * MemoryLayout<Float>.stride
    let numExperts = 12
    let slabCapacity = 4

    // 各エキスパートに固有の行列（全要素 = Float(expertIndex + 1)）を用意する
    let expertMatrices: [[Float]] = (0..<numExperts).map { e in
      [Float](repeating: Float(e + 1), count: elemCount)
    }
    let inputVec = [Float](repeating: 1.0, count: inFeatures)

    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: UInt64(slabCapacity * slabBytes * 2),
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: slabCapacity,
      missStrategy: .dmaWithCPUFallback
    )
    let manager = try OffloadManager(policy: policy, backend: backend)

    // 16 並列タスクが合計 16 * 40 = 640 回ランダムにエキスパートを取得・線形演算・解放する
    try await withThrowingTaskGroup(of: Void.self) { group in
      for taskIdx in 0..<16 {
        group.addTask {
          let inView = try backend.uploadFloat32(
            inputVec,
            shape: try TensorShape([1, inFeatures])
          )
          defer { backend.release(inView.buffer) }
          let outView = try backend.allocateTensor(shape: try TensorShape([1, outFeatures]))
          defer { backend.release(outView.buffer) }

          for step in 0..<40 {
            // ホット集合（0..3）に偏らせつつコールド（4..11）も混ぜて退避・同時ミスを誘発する
            let expertIdx = (step % 3 == 0) ? ((taskIdx + step) % numExperts) : (step % 4)
            let key = ExpertKey(layerIndex: 0, expertIndex: expertIdx)
            let matrix = expertMatrices[expertIdx]
            let expectedVal = Float(expertIdx + 1) * Float(inFeatures)

            try manager.withExpert(
              key: key,
              byteLength: slabBytes,
              provideBytes: { upload in
                try matrix.withUnsafeBytes(upload)
              },
              body: { acquired in
                switch acquired {
                case .vramSlab(_, _, let slabBuffer, let byteOffset, _, _):
                  let weightView = try MatrixWeightView(
                    buffer: slabBuffer,
                    outFeatures: outFeatures,
                    inFeatures: inFeatures,
                    quantFormat: .none(.float32),
                    byteOffset: byteOffset
                  )
                  try backend.linear(input: inView, weight: weightView, output: outView)
                  let result = try backend.downloadFloat32(outView)
                  for v in result {
                    #expect(abs(v - expectedVal) < 1e-5)
                  }

                case .cpuFallback:
                  // フォールバック時もホスト重みで同一の数値結果を計算できることを検証する
                  for row in 0..<outFeatures {
                    var acc: Float = 0
                    for col in 0..<inFeatures {
                      acc += inputVec[col] * matrix[row * inFeatures + col]
                    }
                    #expect(abs(acc - expectedVal) < 1e-5)
                  }
                }
              }
            )
          }
        }
      }
      try await group.waitForAll()
    }

    let stats = manager.stats()
    #expect(stats.totalRequests == 16 * 40)
    #expect(stats.currentPinnedSlabs == 0)
    #expect(stats.currentResidentSlabs <= slabCapacity)
    #expect(stats.cacheHits > 0)
    #expect(stats.bytesTransferredToVRAM == stats.cacheMisses * UInt64(slabBytes))

    let evicted = manager.evictAllUnpinned()
    #expect(evicted == stats.currentResidentSlabs)
    #expect(manager.stats().currentResidentSlabs == 0)
  }

  @Test(
    "Arena multi-slab sub-allocation isolates byte offsets and supports segmented zero-copy upload")
  func arenaMultiSlabAndSegmentedUpload() throws {
    let backend = CPUBackend()
    let slabBytes = 384
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: 16 * 1024,
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 4,
      missStrategy: .dmaToVRAM
    )
    let manager = try OffloadManager(policy: policy, backend: backend)

    // 4 つのエキスパートを 3 セグメント（128B x 3）ずつアップロードし、
    // 同一アリーナ上の異なる byteOffset へ互いに干渉せず格納されることを検証する。
    var seenOffsets: Set<Int> = []
    for e in 0..<4 {
      let key = ExpertKey(layerIndex: 0, expertIndex: e)
      let seg0 = [UInt8](repeating: UInt8(e * 3 + 1), count: 128)
      let seg1 = [UInt8](repeating: UInt8(e * 3 + 2), count: 128)
      let seg2 = [UInt8](repeating: UInt8(e * 3 + 3), count: 128)

      try manager.withExpertSegmented(
        key: key,
        byteLength: slabBytes,
        provideSegments: { uploadSeg in
          try seg0.withUnsafeBytes { try uploadSeg(0, $0) }
          try seg1.withUnsafeBytes { try uploadSeg(128, $0) }
          try seg2.withUnsafeBytes { try uploadSeg(256, $0) }
        },
        body: { acquired in
          guard case .vramSlab(_, _, let buf, let byteOffset, let len, let hit) = acquired else {
            Issue.record("Expected VRAM slab")
            return
          }
          #expect(!hit)
          #expect(len == slabBytes)
          seenOffsets.insert(byteOffset)

          var downloaded = [UInt8](repeating: 0, count: slabBytes)
          try downloaded.withUnsafeMutableBytes { dest in
            try backend.download(from: buf, offset: byteOffset, into: dest)
          }
          #expect(downloaded == seg0 + seg1 + seg2)
        }
      )
    }
    #expect(seenOffsets.count == 4)
  }

  @Test("hybridWarmupCPU fills free slabs then routes misses to CPU without evictions")
  func testHybridWarmupCPUNoEviction() throws {
    let backend = CPUBackend()
    let slabBytes = 128
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: 1024,
      residentReserveBytes: 0,
      expertSlabBytes: slabBytes,
      expertSlabCount: 2,
      missStrategy: .hybridWarmupCPU
    )
    let manager = try OffloadManager(policy: policy, backend: backend)
    let payload = [UInt8](repeating: 0x2A, count: slabBytes)

    // 空きスラブ 2 枚が埋まるまでは VRAM へ DMA 配置される
    for e in 0..<2 {
      let key = ExpertKey(layerIndex: 0, expertIndex: e)
      try manager.withExpert(
        key: key,
        byteLength: slabBytes,
        provideBytes: { upload in try payload.withUnsafeBytes(upload) },
        body: { acquired in
          guard case .vramSlab(_, _, _, _, _, let hit) = acquired else {
            Issue.record("Expected VRAM allocation while free slabs exist")
            return
          }
          #expect(!hit)
        }
      )
    }

    // 満杯後は既存スラブを追い出さず CPU フォールバックへ逃がす
    let overflowKey = ExpertKey(layerIndex: 0, expertIndex: 2)
    try manager.withExpert(
      key: overflowKey,
      byteLength: slabBytes,
      provideBytes: { _ in Issue.record("Overflow miss must not DMA in hybridWarmupCPU") },
      body: { acquired in
        #expect(acquired == .cpuFallback(key: overflowKey))
      }
    )

    // 先に温めたスラブ 0, 1 は追い出されずに VRAM ヒットし続ける
    for e in 0..<2 {
      let key = ExpertKey(layerIndex: 0, expertIndex: e)
      try manager.withExpert(
        key: key,
        byteLength: slabBytes,
        provideBytes: { _ in Issue.record("Warmed slab must remain resident") },
        body: { acquired in
          guard case .vramSlab(_, _, _, _, _, let hit) = acquired else {
            Issue.record("Expected VRAM hit")
            return
          }
          #expect(hit)
        }
      )
    }

    let stats = manager.stats()
    #expect(stats.evictions == 0)
    #expect(stats.cacheHits == 2)
    #expect(stats.cacheMisses == 2)
    #expect(stats.cpuFallbacks == 1)
  }
}
