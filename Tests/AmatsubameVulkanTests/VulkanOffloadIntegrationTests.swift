import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameVulkan
import AmatsubameWeights
import Foundation
import Testing

private func isVulkanOffloadTestEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func offloadFixtureDir() -> URL {
  let thisFile = URL(fileURLWithPath: #filePath)
  let testsDir = thisFile.deletingLastPathComponent().deletingLastPathComponent()
  return
    testsDir
    .appendingPathComponent("AmatsubameModelTests")
    .appendingPathComponent("Fixtures")
    .appendingPathComponent("tiny-qwen4")
}

private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
  guard lhs.count == rhs.count else { return .infinity }
  var best: Float = 0
  for i in 0..<lhs.count {
    let d = abs(lhs[i] - rhs[i])
    if d > best { best = d }
  }
  return best
}

@Suite("Vulkan Async DMA Staging Ring & Hybrid MoE Offload Integration Tests")
struct VulkanOffloadIntegrationTests {
  @Test(
    "VulkanStagingRing pipelines async DMA transfers across ring wrap-around with bit-exact integrity",
    .enabled(if: isVulkanOffloadTestEnabled())
  )
  func testStagingRingAsyncDMAWrapAround() throws {
    let device = try VulkanDevice(enableValidation: true)
    let ring = try VulkanStagingRing(device: device, slotCount: 3, slotBytes: 16 * 1024)

    let transferCount = 8
    let elemCount = 512
    let byteCount = elemCount * MemoryLayout<Float>.stride

    var dstBuffers: [DeviceBuffer] = []
    var payloads: [[Float]] = []
    var tickets: [VulkanTransferTicket] = []
    defer {
      for buf in dstBuffers {
        device.releaseBuffer(buf)
      }
    }

    // 3 スロットリングへ 8 本の非同期転送を連続投入（リング折り返し・フェンス待ちを含む）
    for i in 0..<transferCount {
      let buf = try device.allocateBuffer(bytes: byteCount, usage: .weights)
      dstBuffers.append(buf)
      let data: [Float] = (0..<elemCount).map { Float(i * 1000 + $0) * 0.125 }
      payloads.append(data)
      let ticket = try data.withUnsafeBytes { raw in
        try ring.enqueueUpload(raw, to: buf, dstOffset: 0)
      }
      tickets.append(ticket)
    }

    try ring.waitAll()

    for i in 0..<transferCount {
      var readBack = [Float](repeating: 0, count: elemCount)
      try readBack.withUnsafeMutableBytes { dest in
        try device.download(from: dstBuffers[i], offset: 0, into: dest)
      }
      #expect(readBack == payloads[i])
    }

    let stats = ring.stats()
    #expect(stats.transfersSubmitted == UInt64(transferCount))
    #expect(stats.bytesTransferred == UInt64(transferCount * byteCount))
    if device.capabilities.deviceName.contains("RTX 4070") {
      // RTX 4070 は専用のハードウェア DMA Transfer Queue を備えること
      #expect(stats.usesDedicatedTransferQueue)
    }
  }

  @Test(
    "Tiny Qwen4 runs on Vulkan with offloaded MoE VRAM slab LRU + DMA and matches Golden parity",
    .enabled(if: isVulkanOffloadTestEnabled())
  )
  func testOffloadedVulkanMoEWithDMACacheAndEvictions() throws {
    let fixtureDir = offloadFixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let modelStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let goldenStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("golden.safetensors")
    )

    let inputIds = try WeightLoader.loadInt64Array(named: "input_ids", from: goldenStore).map {
      Int($0)
    }
    let goldenLogits = try goldenStore.loadFloat32(for: "logits")
    let goldenNextToken = Int(
      try WeightLoader.loadInt64Array(named: "next_token_id", from: goldenStore)[0]
    )

    let gpu = try VulkanBackend(enableValidation: true)
    let cpu = CPUBackend()

    // Tiny Qwen4 の 1 エキスパート容量を計算（gate_up [2*I, H] + down [H, I]）
    let gateUpMeta = try #require(
      modelStore.metadata(for: "model.language_model.layers.0.mlp.experts.gate_up_proj")
    )
    let downMeta = try #require(
      modelStore.metadata(for: "model.language_model.layers.0.mlp.experts.down_proj")
    )
    let slabBytes =
      (gateUpMeta.byteLength / config.numExperts) + (downMeta.byteLength / config.numExperts)

    // 全 32 エキスパート（4 層 × 8）に対してわずか 8 スラブのみ VRAM に確保し、
    // キャッシュヒット・ミス・LRU 退避・Staging Ring DMA 転送を高頻度に発生させる。
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: UInt64(slabBytes * 16),
      residentReserveBytes: UInt64(slabBytes * 4),
      expertSlabBytes: slabBytes,
      expertSlabCount: 8,
      missStrategy: .dmaToVRAM,
      engramStorageTier: .ram
    )
    let offloadManager = try OffloadManager(policy: policy, backend: gpu)
    let context = MoEOffloadContext(offloadManager: offloadManager, cpuFallbackBackend: cpu)

    let offloadedModel = try Qwen4Model(
      config: config,
      from: modelStore,
      backend: gpu,
      moeOffloadContext: context
    )
    let cpuModel = try Qwen4Model(config: config, from: modelStore, backend: cpu)

    // 全層のエキスパートは起動時に常駐ロードされていないこと
    for layer in offloadedModel.layers {
      #expect(layer.mlp.expertGateUpViews.isEmpty)
      #expect(layer.mlp.expertDownViews.isEmpty)
    }

    var gpuCache: Qwen4Cache? = offloadedModel.makeCache()
    let gpuLogits = try offloadedModel.forward(inputIds: inputIds, cache: &gpuCache)
    let err = maxAbsDiff(gpuLogits, goldenLogits)
    #expect(err < 1e-4, "Offloaded Vulkan DMA vs PyTorch Golden maxAbsDiff=\(err)")

    let prefillStats = offloadManager.stats()
    #expect(prefillStats.cacheMisses > 0)
    #expect(prefillStats.evictions > 0)
    #expect(prefillStats.currentPinnedSlabs == 0)
    #expect(prefillStats.bytesTransferredToVRAM == prefillStats.cacheMisses * UInt64(slabBytes))

    // 4 ステップ自己回帰生成も常駐 CPU と完全一致し、再利用エキスパートでキャッシュヒットが発生すること
    let cpuTokens = try cpuModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    let gpuTokens = try offloadedModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    #expect(gpuTokens == cpuTokens)

    let finalStats = offloadManager.stats()
    #expect(finalStats.cacheHits > 0)
    #expect(finalStats.evictions > 0)
    #expect(finalStats.currentPinnedSlabs == 0)
    #expect(finalStats.bytesTransferredToVRAM == finalStats.cacheMisses * UInt64(slabBytes))
    #expect(gpuTokens.first == goldenNextToken)
  }

  @Test(
    "Hybrid CPU/GPU MoE runs preloaded hot experts on Vulkan and cold experts on CPU with exact parity",
    .enabled(if: isVulkanOffloadTestEnabled())
  )
  func testHybridCPUGPUMoEExecutionParity() throws {
    let fixtureDir = offloadFixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let modelStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let goldenStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("golden.safetensors")
    )

    let inputIds = try WeightLoader.loadInt64Array(named: "input_ids", from: goldenStore).map {
      Int($0)
    }
    let goldenLogits = try goldenStore.loadFloat32(for: "logits")

    let gpu = try VulkanBackend(enableValidation: true)
    let cpu = CPUBackend()

    let gateUpMeta = try #require(
      modelStore.metadata(for: "model.language_model.layers.0.mlp.experts.gate_up_proj")
    )
    let downMeta = try #require(
      modelStore.metadata(for: "model.language_model.layers.0.mlp.experts.down_proj")
    )
    let slabBytes =
      (gateUpMeta.byteLength / config.numExperts) + (downMeta.byteLength / config.numExperts)

    // 各層 2 エキスパート（計 8 スラブ）だけホット事前ロードし、残りは PCIe 転送せず CPU 実行する。
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: UInt64(slabBytes * 16),
      residentReserveBytes: UInt64(slabBytes * 4),
      expertSlabBytes: slabBytes,
      expertSlabCount: 8,
      missStrategy: .hybridCPUFallback,
      engramStorageTier: .ram
    )
    let offloadManager = try OffloadManager(policy: policy, backend: gpu)
    let context = MoEOffloadContext(offloadManager: offloadManager, cpuFallbackBackend: cpu)

    let hybridModel = try Qwen4Model(
      config: config,
      from: modelStore,
      backend: gpu,
      moeOffloadContext: context
    )

    for layer in hybridModel.layers {
      #expect(try layer.mlp.preloadExpert(expertIndex: 0))
      #expect(try layer.mlp.preloadExpert(expertIndex: 1))
    }

    var cache: Qwen4Cache? = hybridModel.makeCache()
    let hybridLogits = try hybridModel.forward(inputIds: inputIds, cache: &cache)
    let err = maxAbsDiff(hybridLogits, goldenLogits)
    #expect(err < 1e-4, "Hybrid CPU/GPU MoE vs PyTorch Golden maxAbsDiff=\(err)")

    let stats = offloadManager.stats()
    // 事前ロードしたホットエキスパートが VRAM で動き、ミスしたコールドが CPU で動いていること
    #expect(stats.cpuFallbacks > 0)
    #expect(stats.currentPinnedSlabs == 0)
    // 推論中のミスで追加 DMA は一切発生していないこと（事前ロード 8 回分のみ）
    #expect(stats.cacheMisses == 8)

    let cpuModel = try Qwen4Model(config: config, from: modelStore, backend: cpu)
    let cpuTokens = try cpuModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    let hybridTokens = try hybridModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    #expect(hybridTokens == cpuTokens)
  }

  @Test(
    "Single-GPU hybrid front-resident layers + back-offloaded layers match PyTorch Golden and CPU",
    .enabled(if: isVulkanOffloadTestEnabled())
  )
  func testSingleGPUHybridFrontResidentLayersParity() throws {
    let fixtureDir = offloadFixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let modelStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let goldenStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("golden.safetensors")
    )

    let inputIds = try WeightLoader.loadInt64Array(named: "input_ids", from: goldenStore).map {
      Int($0)
    }
    let goldenLogits = try goldenStore.loadFloat32(for: "logits")

    let gpu = try VulkanBackend(enableValidation: true)
    let cpu = CPUBackend()

    let gateUpMeta = try #require(
      modelStore.metadata(for: "model.language_model.layers.0.mlp.experts.gate_up_proj")
    )
    let downMeta = try #require(
      modelStore.metadata(for: "model.language_model.layers.0.mlp.experts.down_proj")
    )
    let slabBytes =
      (gateUpMeta.byteLength / config.numExperts) + (downMeta.byteLength / config.numExperts)

    // 前半 2 層（0, 1）は全エキスパート GPU 常駐、後半 2 層（2, 3）のみスラブ LRU＋CPU フォールバックで実行。
    let policy = try OffloadPolicy(
      totalVRAMBudgetBytes: UInt64(slabBytes * 16),
      residentReserveBytes: UInt64(slabBytes * 4),
      expertSlabBytes: slabBytes,
      expertSlabCount: 4,
      missStrategy: .hybridWarmupCPU,
      engramStorageTier: .ram
    )
    let offloadManager = try OffloadManager(policy: policy, backend: gpu)
    let context = MoEOffloadContext(offloadManager: offloadManager, cpuFallbackBackend: cpu)

    let hybridModel = try Qwen4Model(
      config: config,
      from: modelStore,
      backend: gpu,
      moeOffloadContext: context,
      offloadedMoELayers: Set([2, 3])
    )
    let cpuModel = try Qwen4Model(config: config, from: modelStore, backend: cpu)

    // 前半 2 層は常駐・後半 2 層のみオフロードになっていること
    #expect(!hybridModel.layers[0].mlp.isOffloaded)
    #expect(!hybridModel.layers[1].mlp.isOffloaded)
    #expect(hybridModel.layers[2].mlp.isOffloaded)
    #expect(hybridModel.layers[3].mlp.isOffloaded)

    var cache: Qwen4Cache? = hybridModel.makeCache()
    let logits = try hybridModel.forward(inputIds: inputIds, cache: &cache)
    let err = maxAbsDiff(logits, goldenLogits)
    #expect(err < 1e-4, "Hybrid front-resident layers vs PyTorch Golden maxAbsDiff=\(err)")

    let cpuTokens = try cpuModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    let gpuTokens = try hybridModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    #expect(gpuTokens == cpuTokens)

    let stats = offloadManager.stats()
    #expect(stats.cacheMisses > 0)
    #expect(stats.currentPinnedSlabs == 0)
  }

  #if canImport(CVulkan)
    @Test(
      "Phase 11-2: uploadContiguousSegments packs disjoint host segments in a single copy with bit-exact integrity",
      .enabled(if: isVulkanOffloadTestEnabled())
    )
    func testUploadContiguousSegmentsBitExactIntegrity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let segSizes = [4096, 12288, 8192, 16384, 2048]
      var hostBuffers: [[UInt8]] = []
      var expected: [UInt8] = []
      for (idx, len) in segSizes.enumerated() {
        let bytes = (0..<len).map { UInt8((($0 &* 31) &+ (idx &* 53) &+ 7) & 0xFF) }
        hostBuffers.append(bytes)
        expected += bytes
      }

      let prefixPad = 64
      let dstBuf = try gpu.allocate(bytes: prefixPad + expected.count, usage: .storage)
      defer { gpu.release(dstBuf) }

      try hostBuffers[0].withUnsafeBytes { b0 in
        try hostBuffers[1].withUnsafeBytes { b1 in
          try hostBuffers[2].withUnsafeBytes { b2 in
            try hostBuffers[3].withUnsafeBytes { b3 in
              try hostBuffers[4].withUnsafeBytes { b4 in
                try gpu.uploadContiguousSegments(
                  [b0, b1, b2, b3, b4], to: dstBuf, offset: prefixPad)
              }
            }
          }
        }
      }

      var readBack = [UInt8](repeating: 0, count: expected.count)
      try readBack.withUnsafeMutableBytes { dest in
        try gpu.download(from: dstBuf, offset: prefixPad, into: dest)
      }
      #expect(readBack == expected)
    }
  #endif
}
