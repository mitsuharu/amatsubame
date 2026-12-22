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
}
