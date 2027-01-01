import AmatsubameBackend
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

  @Test("selectHardwareDevices が Windows 互換パックの Direct3D12 (Mesa Dozen) および同一 LUID 重複 GPU を除外する")
  func selectHardwareDevicesExcludesDozenAndDeduplicatesLUID() {
    let gib: UInt64 = 1024 * 1024 * 1024
    let rtx5070Ti = VulkanPhysicalDeviceTelemetry(
      index: 0,
      uuid: "11111111-2222-3333-4444-555555555070",
      name: "NVIDIA GeForce RTX 5070 Ti",
      deviceType: "discrete_gpu",
      vendorID: 0x10DE,
      vramTotalBytes: 16 * gib,
      luid: "0102030405060708",
      driverID: 4,
      driverName: "NVIDIA"
    )
    let dozenWrapper = VulkanPhysicalDeviceTelemetry(
      index: 1,
      uuid: "aaaaaaaa-bbbb-cccc-dddd-eeeeeeee5070",
      name: "Microsoft Direct3D12 (NVIDIA GeForce RTX 5070 Ti)",
      deviceType: "discrete_gpu",
      vendorID: 0x10DE,
      vramTotalBytes: 15 * gib,
      luid: "0102030405060708",
      driverID: VulkanPhysicalDeviceTelemetry.mesaDozenDriverID,
      driverName: "Dozen"
    )
    let dozenByNameOnly = VulkanPhysicalDeviceTelemetry(
      index: 2,
      uuid: "bbbbbbbb-cccc-dddd-eeee-ffffffff5070",
      name: "Microsoft Direct3D12 (NVIDIA GeForce RTX 5070 Ti)",
      deviceType: "discrete_gpu",
      vendorID: 0x10DE,
      vramTotalBytes: 15 * gib
    )
    let secondRealGPU = VulkanPhysicalDeviceTelemetry(
      index: 3,
      uuid: "22222222-3333-4444-5555-666666665070",
      name: "NVIDIA GeForce RTX 5070 Ti",
      deviceType: "discrete_gpu",
      vendorID: 0x10DE,
      vramTotalBytes: 16 * gib,
      luid: "1112131415161718",
      driverID: 4,
      driverName: "NVIDIA"
    )
    // 同一 LUID を持つ別 ICD（名前だけでは Dozen 判定されない重複登録ケース）
    let duplicateNativeSameLUID = VulkanPhysicalDeviceTelemetry(
      index: 4,
      uuid: "99999999-8888-7777-6666-555555555070",
      name: "NVIDIA GeForce RTX 5070 Ti (Secondary ICD)",
      deviceType: "virtual_gpu",
      vendorID: 0x10DE,
      vramTotalBytes: 12 * gib,
      luid: "0102030405060708"
    )

    // 1. 単一 RTX 5070 Ti + Microsoft Direct3D12 (Dozen) -> 実機 1 枚のみ
    let single = VulkanPhysicalDeviceTelemetry.selectHardwareDevices([
      rtx5070Ti, dozenWrapper, dozenByNameOnly,
    ])
    #expect(single.count == 1)
    #expect(single[0].uuid == rtx5070Ti.uuid)

    // 2. 実機 2 枚（別 LUID）+ Dozen + 同一 LUID 重複 -> 実機 2 枚のみ維持
    let dual = VulkanPhysicalDeviceTelemetry.selectHardwareDevices([
      duplicateNativeSameLUID, rtx5070Ti, dozenWrapper, secondRealGPU,
    ])
    #expect(dual.count == 2)
    #expect(dual.map(\.uuid) == [rtx5070Ti.uuid, secondRealGPU.uuid])

    // 3. Dozen のみ（ネイティブ Vulkan ドライバ不在）-> 空配列（異常推論を回避）
    let dozenOnly = VulkanPhysicalDeviceTelemetry.selectHardwareDevices([
      dozenWrapper, dozenByNameOnly,
    ])
    #expect(dozenOnly.isEmpty)
  }

  @Test(
    "VulkanPhysicalDeviceInfo.selectAutomaticIndex が Direct3D12 (Dozen) を除外し Lavapipe は維持する"
  )
  func automaticDeviceSelectionExcludesDozen() {
    let gib: UInt64 = 1024 * 1024 * 1024
    func makeInfo(
      index: Int,
      name: String,
      deviceType: String,
      vramBytes: UInt64,
      driverID: UInt32? = nil,
      driverName: String? = nil
    ) -> VulkanPhysicalDeviceInfo {
      VulkanPhysicalDeviceInfo(
        index: index,
        uuid: "00000000-0000-0000-0000-00000000000\(index)",
        deviceName: name,
        deviceType: deviceType,
        apiVersion: "1.3.0",
        vendorID: 0x10DE,
        deviceID: 0x2C05,
        capabilities: DeviceCapabilities(
          deviceName: name,
          vramBytes: vramBytes,
          maxKernelTier: .baselineCompute
        ),
        supportedExtensions: [],
        computeQueueFamilyIndex: 0,
        transferQueueFamilyIndex: nil,
        driverID: driverID,
        driverName: driverName
      )
    }

    let dozen = makeInfo(
      index: 0,
      name: "Microsoft Direct3D12 (NVIDIA GeForce RTX 5070 Ti)",
      deviceType: "discrete_gpu",
      vramBytes: 24 * gib,
      driverID: VulkanPhysicalDeviceTelemetry.mesaDozenDriverID,
      driverName: "Dozen"
    )
    let nativeGPU = makeInfo(
      index: 1,
      name: "NVIDIA GeForce RTX 5070 Ti",
      deviceType: "discrete_gpu",
      vramBytes: 16 * gib,
      driverID: 4,
      driverName: "NVIDIA"
    )
    let lavapipe = makeInfo(
      index: 2,
      name: "llvmpipe (LLVM 18.1.3, 256 bits)",
      deviceType: "cpu",
      vramBytes: 4 * gib,
      driverID: 13,
      driverName: "llvmpipe"
    )

    // 1. Dozen の方が見かけの VRAM が大きくてもネイティブ GPU を選ぶ
    #expect(VulkanPhysicalDeviceInfo.selectAutomaticIndex(from: [dozen, nativeGPU]) == 1)

    // 2. Dozen のみでは自動選択対象なし（CPU フォールバックへ誘導）
    #expect(VulkanPhysicalDeviceInfo.selectAutomaticIndex(from: [dozen]) == nil)

    // 3. Lavapipe（CI 用ソフトウェア Vulkan）は引き続き自動選択できる
    #expect(VulkanPhysicalDeviceInfo.selectAutomaticIndex(from: [dozen, lavapipe]) == 1)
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
