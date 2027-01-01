import AmatsubameModel
import AmatsubameServer
import Foundation
import Testing

@Suite("Phase 18-4: Multi-Vendor GPU Telemetry & Placement Tests")
struct Phase18MultiVendorTelemetryTests {
  @Test("mergeGPUDevices が NVIDIA の詳細メトリクスを維持しつつ非 NVIDIA GPU を重複なく統合する")
  func mergeGPUDevicesDeduplicationAndAppend() {
    let gib: UInt64 = 1024 * 1024 * 1024
    let nv0 = GPUHardwareMetrics(
      name: "NVIDIA GeForce RTX 5060 Ti",
      index: 0,
      uuid: "11111111-2222-3333-4444-555555555555",
      utilizationPercent: 42.0,
      vramUsedBytes: 2 * gib,
      vramTotalBytes: 16 * gib,
      temperatureC: 55.0,
      powerWatts: 95.0,
      powerLimitWatts: 180.0
    )
    // Vulkan 列挙側にも同一 UUID（大文字・GPU- プレフィックス違い）＋別ベンダー AMD GPU がある想定
    let vkDup = GPUHardwareMetrics(
      name: "NVIDIA GeForce RTX 5060 Ti",
      index: 0,
      uuid: "GPU-11111111-2222-3333-4444-555555555555",
      vramUsedBytes: 1 * gib,
      vramTotalBytes: 16 * gib
    )
    let vkAMD = GPUHardwareMetrics(
      name: "AMD Radeon AI PRO R9700",
      index: 1,
      uuid: "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
      vramUsedBytes: 512 * 1024 * 1024,
      vramTotalBytes: 32 * gib
    )

    let merged = SystemTelemetryCollector.mergeGPUDevices(
      nvidia: [nv0],
      fallback: [vkDup, vkAMD]
    )
    #expect(merged.count == 2)
    // NVIDIA GPU は nvidia-smi の温度・電力付きエントリが優先保持され重複しない
    #expect(merged[0].name == "NVIDIA GeForce RTX 5060 Ti")
    #expect(merged[0].temperatureC == 55.0)
    #expect(merged[0].index == 0)
    // AMD GPU はインデックス 1 として追加される
    #expect(merged[1].name == "AMD Radeon AI PRO R9700")
    #expect(merged[1].uuid == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
    #expect(merged[1].index == 1)
    #expect(merged[1].vramTotalBytes == 32 * gib)
  }

  @Test("nvidia-smi 不在の 2x AMD Radeon AI PRO R9700 環境でフォールバック列挙とマルチ GPU 配置が動作する")
  func amdDualR9700FallbackTelemetryAndPlacement() throws {
    let gib: UInt64 = 1024 * 1024 * 1024
    let r9700A = GPUHardwareMetrics(
      name: "AMD Radeon AI PRO R9700",
      index: 0,
      uuid: "00000000-0000-0000-0000-00000000000a",
      vramUsedBytes: 512 * 1024 * 1024,
      vramTotalBytes: 32 * gib
    )
    let r9700B = GPUHardwareMetrics(
      name: "AMD Radeon AI PRO R9700",
      index: 1,
      uuid: "00000000-0000-0000-0000-00000000000b",
      vramUsedBytes: 512 * 1024 * 1024,
      vramTotalBytes: 32 * gib
    )

    // 1. nvidia-smi が空でも fallback がそのまま返される
    let gpus = SystemTelemetryCollector.mergeGPUDevices(nvidia: [], fallback: [r9700A, r9700B])
    #expect(gpus.count == 2)
    #expect(gpus[0].index == 0)
    #expect(gpus[1].index == 1)

    // 2. 21.7 GiB モデル（Q4_K_M 相当）は 1 枚の R9700 32 GB に全層常駐（単 GPU 配置）
    let layerBytesQ4 = Array(repeating: UInt64(500 * 1024 * 1024), count: 40)  // 20 GiB
    let optPlacementQ4 = GPUPlacement(
      devices: gpus,
      selected: nil,
      layerCount: 40,
      expertBytes: 18 * gib,
      maxLayerBytes: 500 * 1024 * 1024,
      layerBytes: layerBytesQ4,
      headBytes: 512 * 1024 * 1024,
      tailBytes: 1024 * 1024 * 1024
    )
    let placementQ4 = try #require(optPlacementQ4)
    #expect(placementQ4.stages.count == 1)
    #expect(placementQ4.fullyResident)

    // 3. 42 GiB モデル（Q8_0 相当）は 2 枚の R9700 32 GB へ自動連続層分割される
    let layerBytesQ8 = Array(repeating: UInt64(1024 * 1024 * 1024), count: 40)  // 40 GiB
    let optPlacementQ8 = GPUPlacement(
      devices: gpus,
      selected: nil,
      layerCount: 40,
      expertBytes: 36 * gib,
      maxLayerBytes: 1024 * 1024 * 1024,
      layerBytes: layerBytesQ8,
      headBytes: 1024 * 1024 * 1024,
      tailBytes: 2 * gib
    )
    let placementQ8 = try #require(optPlacementQ8)
    #expect(placementQ8.stages.count == 2)
    #expect(placementQ8.fullyResident)
    #expect(placementQ8.stages[0].layers.lowerBound == 0)
    #expect(placementQ8.stages[1].layers.upperBound == 40)
    #expect(placementQ8.stages[0].layers.upperBound == placementQ8.stages[1].layers.lowerBound)

    // 4. --gpus 1 指定で 2 枚目の R9700 を正確に選択できる
    let parsedIdx1 = try GPUPlacement.parseSelectionFlag("1")
    let onlyB = GPUPlacement.filterSelectedDevices(gpus, selected: parsedIdx1)
    #expect(onlyB.count == 1)
    #expect(onlyB[0].uuid == r9700B.uuid)
  }

  @Test("SystemTelemetryCollector.setFallbackGPUProvider がキャッシュを無効化してフォールバック GPU を返す")
  func collectorFallbackProviderIntegration() {
    let collector = SystemTelemetryCollector()
    let syntheticUUID = "feedface-dead-beef-0000-123456789abc"
    collector.setFallbackGPUProvider {
      [
        GPUHardwareMetrics(
          name: "Synthetic Vulkan Test GPU",
          index: 99,
          uuid: syntheticUUID,
          vramUsedBytes: 128 * 1024 * 1024,
          vramTotalBytes: 24 * 1024 * 1024 * 1024
        )
      ]
    }
    let snapshot = collector.sample(minIntervalSec: 0)
    #expect(snapshot.gpus.contains(where: { $0.uuid == syntheticUUID }))
  }

  @Test("mergeGPUDevices が別 UUID を持つ Microsoft Direct3D12 互換レイヤー重複 GPU を除外する")
  func mergeGPUDevicesSkipsDirect3D12Wrapper() {
    let gib: UInt64 = 1024 * 1024 * 1024
    let rtx5070Ti = GPUHardwareMetrics(
      name: "NVIDIA GeForce RTX 5070 Ti",
      index: 0,
      uuid: "11111111-2222-3333-4444-555555555070",
      vramUsedBytes: 1 * gib,
      vramTotalBytes: 16 * gib
    )
    let dozenDup = GPUHardwareMetrics(
      name: "Microsoft Direct3D12 (NVIDIA GeForce RTX 5070 Ti)",
      index: 1,
      uuid: "aaaaaaaa-bbbb-cccc-dddd-eeeeeeee5070",
      vramUsedBytes: 0,
      vramTotalBytes: 15 * gib
    )
    let warp = GPUHardwareMetrics(
      name: "Microsoft Basic Render Driver",
      index: 2,
      uuid: "ffffffff-eeee-dddd-cccc-bbbbbbbbbbbb",
      vramUsedBytes: 0,
      vramTotalBytes: 8 * gib
    )

    let merged = SystemTelemetryCollector.mergeGPUDevices(
      nvidia: [rtx5070Ti],
      fallback: [dozenDup, warp]
    )
    #expect(merged.count == 1)
    #expect(merged[0].name == "NVIDIA GeForce RTX 5070 Ti")
    #expect(merged[0].uuid == rtx5070Ti.uuid)
  }
}
