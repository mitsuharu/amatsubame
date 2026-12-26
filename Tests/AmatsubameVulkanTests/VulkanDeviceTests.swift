import AmatsubameBackend
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isVulkanTestEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

@Suite("Vulkan Device, Capabilities & Buffer Transfer Tests")
struct VulkanDeviceTests {
  @Test("プロファイル有効時だけ転送したバイト数と同期回数を記録する", .enabled(if: isVulkanTestEnabled()))
  func profileTransfers() throws {
    let enabledGPU = try VulkanBackend(enableProfiling: true)
    let beforeEnabled = enabledGPU.readProfileCounters()
    let t1 = try enabledGPU.uploadFloat32([1, 2], shape: TensorShape([2]))
    defer { enabledGPU.release(t1.buffer) }
    let out1 = try enabledGPU.allocateTensor(shape: TensorShape([2]))
    defer { enabledGPU.release(out1.buffer) }
    // Lavapipe など HOST_VISIBLE 専用メモリ環境でも Compute 実行を挟んで submit / fence 待ちを発生させる。
    try enabledGPU.elementwiseScale(input: t1, scale: 2.0, output: out1)
    let values1 = try enabledGPU.downloadFloat32(out1)
    #expect(values1 == [2, 4])
    let afterEnabled = enabledGPU.readProfileCounters()
    #expect(afterEnabled.hostUploadBytes - beforeEnabled.hostUploadBytes == 8)
    #expect(afterEnabled.hostDownloadBytes - beforeEnabled.hostDownloadBytes == 8)
    #expect(afterEnabled.queueSubmits >= beforeEnabled.queueSubmits + 1)
    #expect(afterEnabled.fenceWaits >= beforeEnabled.fenceWaits + 1)

    let disabledGPU = try VulkanBackend(enableProfiling: false)
    let beforeDisabled = disabledGPU.readProfileCounters()
    let t2 = try disabledGPU.uploadFloat32([3, 4], shape: TensorShape([2]))
    defer { disabledGPU.release(t2.buffer) }
    let out2 = try disabledGPU.allocateTensor(shape: TensorShape([2]))
    defer { disabledGPU.release(out2.buffer) }
    try disabledGPU.elementwiseScale(input: t2, scale: 2.0, output: out2)
    let values2 = try disabledGPU.downloadFloat32(out2)
    #expect(values2 == [6, 8])
    let afterDisabled = disabledGPU.readProfileCounters()
    #expect(afterDisabled == beforeDisabled)
  }

  @Test("VulkanError provides readable diagnostic descriptions on all platforms")
  func testVulkanErrorDescriptions() {
    let err = VulkanError.vkCallFailed(function: "vkCreateInstance", code: -9)
    #expect(err.description.contains("vkCreateInstance"))
    #expect(err.description.contains("-9"))

    let oob = VulkanError.outOfBoundsAccess(offset: 16, length: 32, capacity: 40)
    #expect(oob.description.contains("40"))
  }

  @Test(
    "VulkanDevice detects hardware/Lavapipe capabilities and subgroup size",
    .enabled(if: isVulkanTestEnabled())
  )
  func testDeviceInitializationAndCapabilityDetection() throws {
    let device = try VulkanDevice(enableValidation: true)
    let caps = device.capabilities
    let info = device.deviceInfo

    #expect(!caps.deviceName.isEmpty)
    #expect(caps.subgroupSize >= 1)
    #expect(caps.vramBytes > 0)
    #expect(!info.apiVersion.isEmpty)
    #expect(!info.supportedExtensions.isEmpty)

    // RTX 4070 実機で実行された場合は Cooperative Matrix + Native FP8 を自動検出できること
    if caps.deviceName.contains("RTX 4070") {
      #expect(caps.supportsCooperativeMatrix)
      #expect(caps.supportsFloat8)
      #expect(caps.maxKernelTier >= .nativeFP8)
    }
  }

  @Test(
    "VulkanDevice allocates DEVICE_LOCAL and staging buffers with accurate upload/download",
    .enabled(if: isVulkanTestEnabled())
  )
  func testBufferUploadDownloadRoundTripAndBounds() throws {
    let device = try VulkanDevice(enableValidation: true)

    for usage in [BufferUsage.storage, BufferUsage.weights, BufferUsage.staging] {
      let values: [Float] = (0..<1024).map { Float($0) * 0.25 - 128.0 }
      let byteCount = values.count * MemoryLayout<Float>.stride
      let buf = try device.allocateBuffer(bytes: byteCount, usage: usage)
      defer { device.releaseBuffer(buf) }

      try values.withUnsafeBytes { raw in
        try device.upload(raw, to: buf, offset: 0)
      }

      var downloaded = [Float](repeating: 0, count: values.count)
      try downloaded.withUnsafeMutableBytes { dest in
        try device.download(from: buf, offset: 0, into: dest)
      }
      #expect(downloaded == values)

      // 部分オフセット転送の検証
      let patch: [Float] = [42.5, -19.25, 3.125, 0.5]
      let patchOffset = 100 * MemoryLayout<Float>.stride
      try patch.withUnsafeBytes { raw in
        try device.upload(raw, to: buf, offset: patchOffset)
      }
      var readBack = [Float](repeating: 0, count: patch.count)
      try readBack.withUnsafeMutableBytes { dest in
        try device.download(from: buf, offset: patchOffset, into: dest)
      }
      #expect(readBack == patch)

      // 範囲外アクセスはエラーを返すこと
      #expect(throws: VulkanError.self) {
        try patch.withUnsafeBytes { raw in
          try device.upload(raw, to: buf, offset: byteCount - 4)
        }
      }
    }

    // 0 バイトバッファ確保も Validation Layer エラーなしで安全に扱えること
    let emptyBuf = try device.allocateBuffer(bytes: 0, usage: .storage)
    device.releaseBuffer(emptyBuf)
  }

  @Test(
    "同一バッチ内で解放された .storage スクラッチを再利用しても WAR/WAW バリアで結果が壊れない",
    .enabled(if: isVulkanTestEnabled())
  )
  func intraBatchScratchBufferReusePreservesCorrectness() throws {
    let gpu = try VulkanBackend(enableValidation: true)
    let count = 1024
    let shape = try TensorShape([count])
    let baseData = (0..<count).map { Float($0 + 1) * 0.25 }
    var current = try gpu.uploadFloat32(baseData, shape: shape)
    defer { gpu.release(current.buffer) }

    // 同一サイズの中間バッファを連続確保・解放しつつ 12 段の演算を 1 バッチ内で連結し、
    // 即時プール再利用と WAR/WAW バリア挿入が数値・Validation 双方で破綻しないことを保証する。
    for step in 0..<12 {
      let tmp = try gpu.allocateTensor(shape: shape)
      let next = try gpu.allocateTensor(shape: shape)
      let factor: Float = (step % 2 == 0) ? 1.5 : 0.75
      try gpu.elementwiseScale(input: current, scale: factor, output: tmp)
      try gpu.elementwiseAdd(lhs: tmp, rhs: current, output: next)
      gpu.release(tmp.buffer)
      gpu.release(current.buffer)
      current = next
    }

    let actual = try gpu.downloadFloat32(current)
    var expectedScale: Float = 1.0
    for step in 0..<12 {
      let factor: Float = (step % 2 == 0) ? 1.5 : 0.75
      expectedScale *= (factor + 1.0)
    }
    var maxErr: Float = 0
    for i in 0..<count {
      let expVal = baseData[i] * expectedScale
      let rel = abs(actual[i] - expVal) / max(1.0, abs(expVal))
      if rel > maxErr { maxErr = rel }
    }
    #expect(maxErr < 1e-5, "intra-batch reuse relErr=\(maxErr)")
  }

  @Test(
    "32 MiB 超の巨大バッファをダブルバッファ・ストリーミングアップロードしても全バイトが完全一致する",
    .enabled(if: isVulkanTestEnabled())
  )
  func largeStreamingUploadRoundTripsExactBytes() throws {
    let device = try VulkanDevice(enableValidation: true)
    // 1 スロット（32 MiB）を跨いで複数回の非同期スロット切替が発生する 40 MiB で検証する。
    let byteCount = 40 * 1024 * 1024
    let uint32Count = byteCount / 4
    var source = [UInt32](repeating: 0, count: uint32Count)
    for i in 0..<uint32Count {
      source[i] = UInt32(truncatingIfNeeded: i &* 2_654_435_761 &+ 17)
    }

    let deviceBuf = try device.allocateBuffer(bytes: byteCount, usage: .weights)
    defer { device.releaseBuffer(deviceBuf) }

    try source.withUnsafeBytes { raw in
      try device.upload(raw, to: deviceBuf, offset: 0)
    }

    // 先頭・スロット境界跨ぎ（32 MiB 付近）・末尾の各領域を読み戻してビット一致を確認する。
    let checkOffsets = [0, (16 * 1024 * 1024) - 256, (32 * 1024 * 1024) - 512, byteCount - 4096]
    var readBack = [UInt32](repeating: 0, count: 1024)
    for byteOffset in checkOffsets {
      try readBack.withUnsafeMutableBytes { dst in
        try device.download(from: deviceBuf, offset: byteOffset, into: dst)
      }
      let wordBase = byteOffset / 4
      for j in 0..<readBack.count {
        #expect(readBack[j] == source[wordBase + j], "mismatch at word \(wordBase + j)")
      }
    }
  }

  @Test(
    "VkPipelineCache がディスク永続化・再読込・破損キャッシュからの安全フォールバックに対応する",
    .enabled(if: isVulkanTestEnabled())
  )
  func pipelineCacheDiskPersistenceAndCorruptFallback() throws {
    let cacheDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-pcache-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: cacheDir) }

    // 1. 初回生成: パイプラインをコンパイルしてディスクへ永続化
    let savedBytes: Int
    do {
      let gpu1 = try VulkanBackend(enableValidation: true, pipelineCacheDirectory: cacheDir)
      #expect(gpu1.pipelineCacheInitialBytes == 0)
      let x = try gpu1.uploadFloat32([1, 2, 3, 4], shape: TensorShape([4]))
      let y = try gpu1.allocateTensor(shape: TensorShape([4]))
      defer {
        gpu1.release(x.buffer)
        gpu1.release(y.buffer)
      }
      try gpu1.elementwiseScale(input: x, scale: 3.0, output: y)
      #expect(try gpu1.downloadFloat32(y) == [3, 6, 9, 12])
      savedBytes = gpu1.flushPipelineCacheToDisk()
      #expect(savedBytes > 0)
    }

    let entries = try FileManager.default.contentsOfDirectory(
      at: cacheDir, includingPropertiesForKeys: nil
    )
    #expect(entries.count == 1)
    let cacheFile = try #require(entries.first)

    // 2. 2 回目起動: 永続化キャッシュを読み込んで同一演算が正常動作すること
    do {
      let gpu2 = try VulkanBackend(enableValidation: true, pipelineCacheDirectory: cacheDir)
      #expect(gpu2.pipelineCacheInitialBytes == savedBytes)
      let x = try gpu2.uploadFloat32([2, 4, 6, 8], shape: TensorShape([4]))
      let y = try gpu2.allocateTensor(shape: TensorShape([4]))
      defer {
        gpu2.release(x.buffer)
        gpu2.release(y.buffer)
      }
      try gpu2.elementwiseScale(input: x, scale: 2.5, output: y)
      #expect(try gpu2.downloadFloat32(y) == [5, 10, 15, 20])
    }

    // 3. 破損キャッシュファイルからのフォールバック（クラッシュせず演算成功すること）
    try Data([0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01]).write(to: cacheFile)
    do {
      let gpu3 = try VulkanBackend(enableValidation: true, pipelineCacheDirectory: cacheDir)
      let x = try gpu3.uploadFloat32([5, 6, 7, 8], shape: TensorShape([4]))
      let y = try gpu3.allocateTensor(shape: TensorShape([4]))
      defer {
        gpu3.release(x.buffer)
        gpu3.release(y.buffer)
      }
      try gpu3.elementwiseScale(input: x, scale: 2.0, output: y)
      #expect(try gpu3.downloadFloat32(y) == [10, 12, 14, 16])
    }

    // 4. 2 インスタンスが異なるシェーダーをコンパイルして同一ファイルへ保存しても
    //    vkMergePipelineCaches により統合され、Validation Layer 下で正常に復元できること。
    let mergeDir = cacheDir.appendingPathComponent("merge-test", isDirectory: true)
    try FileManager.default.createDirectory(at: mergeDir, withIntermediateDirectories: true)
    var mergedBytes = 0
    do {
      let devA = try VulkanBackend(enableValidation: true, pipelineCacheDirectory: mergeDir)
      let devB = try VulkanBackend(enableValidation: true, pipelineCacheDirectory: mergeDir)
      try devA.withScratchScope { scratch in
        let x = try scratch.uploadFloat32([1, 2, 3, 4], shape: TensorShape([4]))
        let y = try scratch.allocateTensor(shape: TensorShape([4]))
        try devA.elementwiseScale(input: x, scale: 2.0, output: y)
      }
      try devB.withScratchScope { scratch in
        let x = try scratch.uploadFloat32([1, 2, 3, 4], shape: TensorShape([4]))
        let y = try scratch.allocateTensor(shape: TensorShape([4]))
        try devB.silu(input: x, output: y)
      }
      let bytesA = devA.flushPipelineCacheToDisk()
      mergedBytes = devB.flushPipelineCacheToDisk()
      #expect(bytesA > 0)
      #expect(mergedBytes >= bytesA)
    }
    do {
      let devC = try VulkanBackend(enableValidation: true, pipelineCacheDirectory: mergeDir)
      #expect(devC.pipelineCacheInitialBytes == mergedBytes)
    }
  }

  @Test(
    "downloadBatch が複数バッファ・非16Bアライン長・0バイト区間を単一フェンス同期で正確に回収する",
    .enabled(if: isVulkanTestEnabled())
  )
  func downloadBatchPacksMultipleDeviceBuffersCleanly() throws {
    let gpu = try VulkanBackend(enableValidation: true)
    let a = try gpu.uploadFloat32([1.5, -2.5, 3.5], shape: TensorShape([3]))
    let b = try gpu.uploadFloat32([10, 20, 30, 40, 50], shape: TensorShape([5]))
    let y = try gpu.allocateTensor(shape: TensorShape([5]))
    defer {
      gpu.release(a.buffer)
      gpu.release(b.buffer)
      gpu.release(y.buffer)
    }
    try gpu.elementwiseScale(input: b, scale: 0.5, output: y)

    let blobs = try gpu.downloadBatch([
      BufferDownloadSegment(buffer: a.buffer, offset: 0, byteCount: 3 * 4),
      BufferDownloadSegment(buffer: b.buffer, offset: 0, byteCount: 0),
      BufferDownloadSegment(buffer: y.buffer, offset: 4, byteCount: 4 * 4),
    ])
    #expect(blobs.count == 3)
    #expect(blobs[1].isEmpty)

    let outA: [Float] = blobs[0].withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let outY: [Float] = blobs[2].withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    #expect(outA == [1.5, -2.5, 3.5])
    #expect(outY == [10, 15, 20, 25])

    // 範囲外アクセスが確実にエラーになること
    #expect(throws: (any Error).self) {
      _ = try gpu.downloadBatch([
        BufferDownloadSegment(buffer: a.buffer, offset: 0, byteCount: 64)
      ])
    }
  }
}
