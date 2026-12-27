import AmatsubameVulkan
import Foundation
import Testing

private func isVulkanTelemetryTestEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

@Suite("Phase 18-4: Vulkan Physical Device Telemetry Enumeration Tests")
struct Phase18VulkanTelemetryTests {
  // MARK: - Tier 1 クロスプラットフォーム単体テスト

  @Test("selectHardwareDevices が CPU(Lavapipe) を除外し、単体 GPU 共存時は iGPU を自動除外する")
  func selectHardwareDevicesFiltering() {
    let gib: UInt64 = 1024 * 1024 * 1024
    let uhd730 = VulkanPhysicalDeviceTelemetry(
      index: 0, uuid: "00000000-0000-0000-0000-000000000730",
      name: "Intel(R) UHD Graphics 730", deviceType: "integrated_gpu",
      vendorID: 0x8086, vramTotalBytes: 2 * gib
    )
    let r9700A = VulkanPhysicalDeviceTelemetry(
      index: 1, uuid: "00000000-0000-0000-0000-000000009700",
      name: "AMD Radeon AI PRO R9700", deviceType: "discrete_gpu",
      vendorID: 0x1002, vramTotalBytes: 32 * gib, vramUsedBytes: 128 * 1024 * 1024,
      vramBudgetBytes: 30 * gib, supportsMemoryBudget: true
    )
    let r9700B = VulkanPhysicalDeviceTelemetry(
      index: 2, uuid: "00000000-0000-0000-0000-000000009701",
      name: "AMD Radeon AI PRO R9700", deviceType: "discrete_gpu",
      vendorID: 0x1002, vramTotalBytes: 32 * gib, vramUsedBytes: 64 * 1024 * 1024,
      vramBudgetBytes: 30 * gib, supportsMemoryBudget: true
    )
    let lavapipe = VulkanPhysicalDeviceTelemetry(
      index: 3, uuid: "00000000-0000-0000-0000-0000000000ff",
      name: "llvmpipe", deviceType: "cpu",
      vendorID: 0x10005, vramTotalBytes: 4 * gib
    )

    // 1. 2x R9700 + Intel UHD 730 + Lavapipe -> R9700 2 枚のみ抽出
    let mixed = VulkanPhysicalDeviceTelemetry.selectHardwareDevices([
      uhd730, r9700A, r9700B, lavapipe,
    ])
    #expect(mixed.count == 2)
    #expect(mixed.map(\.uuid) == [r9700A.uuid, r9700B.uuid])

    // 2. iGPU 専用機（APU 等）-> iGPU が返され、Lavapipe は除外
    let igpuOnly = VulkanPhysicalDeviceTelemetry.selectHardwareDevices([uhd730, lavapipe])
    #expect(igpuOnly.count == 1)
    #expect(igpuOnly[0].uuid == uhd730.uuid)

    // 3. Lavapipe のみ（CI CPU 環境等）-> 空配列（仮想 GPU を誤認識しない）
    let cpuOnly = VulkanPhysicalDeviceTelemetry.selectHardwareDevices([lavapipe])
    #expect(cpuOnly.isEmpty)
  }

  // MARK: - Tier 3 実機 / Lavapipe Vulkan 結合テスト

  #if canImport(CVulkan)
    @Test(
      "VulkanDevice.enumerateTelemetryDevices が実物理デバイスの UUID・VRAM を安全に反復列挙できる",
      .enabled(if: isVulkanTelemetryTestEnabled())
    )
    func liveVulkanTelemetryEnumeration() {
      let first = VulkanDevice.enumerateTelemetryDevices()
      #expect(!first.isEmpty)
      for dev in first {
        #expect(!dev.name.isEmpty)
        #expect(dev.uuid.count == 36)
        #expect(dev.uuid == dev.uuid.lowercased())
        #expect(dev.vramTotalBytes > 0)
        if dev.supportsMemoryBudget {
          #expect(dev.vramUsedBytes != nil)
          #expect(dev.vramBudgetBytes != nil)
          if let used = dev.vramUsedBytes {
            #expect(used <= dev.vramTotalBytes)
          }
        }
      }

      // 2 回目以降の呼び出し（キャッシュ済み VkInstance 再利用）でも同一デバイス列を安定返却する
      let second = VulkanDevice.enumerateTelemetryDevices()
      #expect(second.map(\.uuid) == first.map(\.uuid))
    }
  #endif
}
