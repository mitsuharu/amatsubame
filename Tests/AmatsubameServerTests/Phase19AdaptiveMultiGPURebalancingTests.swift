import AmatsubameModel
import AmatsubameServer
import Foundation
import Testing

@Suite("Phase 19-5 Adaptive Multi-GPU Clock/Thermal Telemetry & Rebalancing Tests")
struct Phase19AdaptiveMultiGPURebalancingTests {
  @Test("nvidia-smi CSV パーサが旧 7/8/9 列と新 12 列（SM クロック・最大クロック・スロットル理由）を後方互換で解析する")
  func parseLegacyAndExtendedNvidiaCSV() throws {
    // 1. 12 列（RTX 5060 Ti 実機アイドル + WDDM 1,530 MHz 張り付き稼働中 + サーマルスロットル）
    let csv12 = """
      0, NVIDIA GeForce RTX 5060 Ti, 0, 0, 16311, 24.24, 4.05, 180.00, GPU-d616351d-f36c-f3c1-0642-d564f5c4a2c2, 180, 3090, 0x0000000000000400
      1, NVIDIA GeForce RTX 5060 Ti, 96, 12000, 16311, 68.0, 140.0, 180.00, GPU-8c08a80d-cb59-134a-4c19-bd7f539808c7, 1530, 3090, 0x0000000000000000
      2, NVIDIA GeForce RTX 5060 Ti, 98, 12000, 16311, 86.0, 165.0, 180.00, GPU-11111111-2222-3333-4444-555555555555, 2400, 3090, 0x0000000000000040
      """
    let gpus12 = SystemTelemetryCollector.parseNvidiaDevices(csv12)
    #expect(gpus12.count == 3)

    // GPU 0: アイドル P8 (180/3090 MHz, 0x400 DisplayClockSetting) -> スロットルなし、性能スコア 1.0 を維持
    #expect(gpus12[0].smClockMHz == 180)
    #expect(gpus12[0].maxSmClockMHz == 3090)
    #expect(gpus12[0].throttleReasons == "0x0000000000000400")
    #expect(!gpus12[0].hasActiveThrottling)
    #expect(gpus12[0].effectivePerformanceScore == 1.0)

    // GPU 1: 稼働率 96% で 1,530 / 3,090 MHz -> WDDM クロック低下を検知（約 0.495）
    #expect(!gpus12[1].hasActiveThrottling)
    let ratio1 = try #require(gpus12[1].clockRatio)
    #expect(abs(ratio1 - (1530.0 / 3090.0)) < 1e-4)
    #expect(abs(gpus12[1].effectivePerformanceScore - ratio1) < 1e-4)

    // GPU 2: HwThermalSlowdown (0x40) + 86°C -> スロットル検知＋高温ペナルティ
    #expect(gpus12[2].hasActiveThrottling)
    #expect(gpus12[2].effectivePerformanceScore < 0.70)

    // 2. 旧 9 列 / 8 列 / 7 列の後方互換性確認
    let csvLegacy = """
      0, RTX 4070, 50, 4096, 12288, 60, 120, 200, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee
      """
    let gpus9 = SystemTelemetryCollector.parseNvidiaDevices(csvLegacy)
    #expect(gpus9.count == 1)
    #expect(gpus9[0].smClockMHz == nil)
    #expect(gpus9[0].maxSmClockMHz == nil)
    #expect(gpus9[0].throttleReasons == nil)
    #expect(!gpus9[0].hasActiveThrottling)
    #expect(gpus9[0].effectivePerformanceScore == 1.0)
  }

  @Test("WDDM クロック非対称（2,850 MHz vs 1,530 MHz）時に GPUPlacement が健全側 GPU へ層をシフトし VRAM 上限を厳守する")
  func clockAsymmetryPlacementRebalancing() throws {
    let layerCount = 40
    let perLayerBytes: UInt64 = 450 * 1024 * 1024  // 40 層 = 18.0 GiB
    let layerBytes = [UInt64](repeating: perLayerBytes, count: layerCount)
    let headBytes: UInt64 = 512 * 1024 * 1024
    let tailBytes: UInt64 = 1024 * 1024 * 1024
    let vram16G: UInt64 = 16 * 1024 * 1024 * 1024

    // アイドル P8 の 2 枚（180/3090 MHz, util=0%）は均等寄りの VRAM 比率配置を維持
    let idleGPU0 = GPUHardwareMetrics(
      name: "RTX 5060 Ti", index: 0, uuid: "gpu-0", utilizationPercent: 0,
      vramUsedBytes: 0, vramTotalBytes: vram16G, temperatureC: 30,
      smClockMHz: 180, maxSmClockMHz: 3090, throttleReasons: "0x0000000000000400"
    )
    let idleGPU1 = GPUHardwareMetrics(
      name: "RTX 5060 Ti", index: 1, uuid: "gpu-1", utilizationPercent: 0,
      vramUsedBytes: 0, vramTotalBytes: vram16G, temperatureC: 32,
      smClockMHz: 180, maxSmClockMHz: 3090, throttleReasons: "0x0000000000000400"
    )
    let idlePlan = try #require(
      GPUPlacement(
        devices: [idleGPU0, idleGPU1], selected: nil, layerCount: layerCount,
        expertBytes: 0, maxLayerBytes: perLayerBytes, layerBytes: layerBytes,
        headBytes: headBytes, tailBytes: tailBytes
      )
    )
    #expect(idlePlan.stages.count == 2)
    #expect(idlePlan.fullyResident)

    // 稼働中 WDDM 非対称（GPU 0: 2,850 MHz 健全 vs GPU 1: 1,530 MHz 張り付き）
    let healthyGPU0 = GPUHardwareMetrics(
      name: "RTX 5060 Ti", index: 0, uuid: "gpu-0", utilizationPercent: 95,
      vramUsedBytes: 0, vramTotalBytes: vram16G, temperatureC: 58,
      smClockMHz: 2850, maxSmClockMHz: 3090, throttleReasons: "0x0000000000000000"
    )
    let stuckGPU1 = GPUHardwareMetrics(
      name: "RTX 5060 Ti", index: 1, uuid: "gpu-1", utilizationPercent: 98,
      vramUsedBytes: 0, vramTotalBytes: vram16G, temperatureC: 66,
      smClockMHz: 1530, maxSmClockMHz: 3090, throttleReasons: "0x0000000000000000"
    )
    let asymPlan = try #require(
      GPUPlacement(
        devices: [healthyGPU0, stuckGPU1], selected: nil, layerCount: layerCount,
        expertBytes: 0, maxLayerBytes: perLayerBytes, layerBytes: layerBytes,
        headBytes: headBytes, tailBytes: tailBytes
      )
    )
    #expect(asymPlan.stages.count == 2)
    #expect(asymPlan.fullyResident)
    // 健全側 GPU 0 へ層が多く配分され、かつ両 GPU の VRAM 上限（14 GiB usable）を厳守すること
    #expect(asymPlan.stages[0].layers.count > idlePlan.stages[0].layers.count)
    #expect(asymPlan.stages[0].estimatedWeightBytes <= (vram16G - 2 * 1024 * 1024 * 1024))
    #expect(asymPlan.stages[1].estimatedWeightBytes <= (vram16G - 2 * 1024 * 1024 * 1024))
  }

  @Test("Minimax DP による実測ステージ時間フィードバック再配分がボトルネック短縮・VRAM 厳守・3 枚構成・閾値未満維持を保証する")
  func minimaxMeasuredTimingRebalancing() throws {
    let layerCount = 40
    let perLayerBytes: UInt64 = 420 * 1024 * 1024
    let layerBytes = [UInt64](repeating: perLayerBytes, count: layerCount)
    let headBytes: UInt64 = 512 * 1024 * 1024
    let tailBytes: UInt64 = 1024 * 1024 * 1024
    let vram16G: UInt64 = 16 * 1024 * 1024 * 1024

    let gpu0 = GPUHardwareMetrics(
      name: "GPU 0", index: 0, uuid: "g0", vramUsedBytes: 0, vramTotalBytes: vram16G)
    let gpu1 = GPUHardwareMetrics(
      name: "GPU 1", index: 1, uuid: "g1", vramUsedBytes: 0, vramTotalBytes: vram16G)

    let initialStages = [
      GPULayerStage(
        gpu: gpu0, layers: 0..<20, usesOffload: false,
        estimatedWeightBytes: 20 * perLayerBytes + headBytes),
      GPULayerStage(
        gpu: gpu1, layers: 20..<40, usesOffload: false,
        estimatedWeightBytes: 20 * perLayerBytes + tailBytes),
    ]

    // 1. 閾値未満の微小な差（6.0 ms vs 6.4 ms = 6.25% < 12%）は再配分せず維持
    let noopRes = try #require(
      GPUPlacement.rebalanceForMeasuredTimings(
        currentStages: initialStages,
        measuredMsByStage: [6.0, 6.4],
        layerBytes: layerBytes,
        headBytes: headBytes,
        tailBytes: tailBytes
      )
    )
    #expect(noopRes.shiftedLayers == 0)
    #expect(noopRes.stages[0].layers == 0..<20)

    // 2. 大きな非対称（GPU 0 = 6.0 ms [0.30 ms/layer] vs GPU 1 = 11.0 ms [0.55 ms/layer]）
    //    理想比は 26:14 だが、GPU 0 の VRAM 上限 (14 GiB - 0.5 GiB = 13.5 GiB = 32 層) 内で最適化される。
    let rebRes = try #require(
      GPUPlacement.rebalanceForMeasuredTimings(
        currentStages: initialStages,
        measuredMsByStage: [6.0, 11.0],
        layerBytes: layerBytes,
        headBytes: headBytes,
        tailBytes: tailBytes
      )
    )
    #expect(rebRes.shiftedLayers >= 5)
    #expect(rebRes.stages[0].layers.count == 26)
    #expect(rebRes.stages[1].layers.count == 14)
    #expect(rebRes.estimatedImbalanceAfter < 0.05)
    #expect(rebRes.stages[0].estimatedWeightBytes <= (vram16G - 2 * 1024 * 1024 * 1024))
    #expect(rebRes.stages[1].estimatedWeightBytes <= (vram16G - 2 * 1024 * 1024 * 1024))

    // 3. 厳しい VRAM 上限（12 GiB 制限: usable=10 GiB, head=0.5 -> GPU 0 は最大 23 層）でも VRAM を絶対超過しない
    let cappedRes = try #require(
      GPUPlacement.rebalanceForMeasuredTimings(
        currentStages: initialStages,
        measuredMsByStage: [5.0, 12.0],
        layerBytes: layerBytes,
        headBytes: headBytes,
        tailBytes: tailBytes,
        vramBudgetBytes: 12 * 1024 * 1024 * 1024
      )
    )
    let cap12G: UInt64 = 10 * 1024 * 1024 * 1024
    #expect(cappedRes.stages[0].estimatedWeightBytes <= cap12G)
    #expect(cappedRes.stages[1].estimatedWeightBytes <= cap12G)
    #expect(cappedRes.stages[0].layers.count <= 23)
    #expect(cappedRes.stages[0].layers.count > 20)

    // 4. 3 GPU 構成でも全連続範囲が欠損・重複なく Minimax 最適化される
    let gpu2 = GPUHardwareMetrics(
      name: "GPU 2", index: 2, uuid: "g2", vramUsedBytes: 0, vramTotalBytes: vram16G)
    let stages3 = [
      GPULayerStage(gpu: gpu0, layers: 0..<14, usesOffload: false),
      GPULayerStage(gpu: gpu1, layers: 14..<27, usesOffload: false),
      GPULayerStage(gpu: gpu2, layers: 27..<40, usesOffload: false),
    ]
    let res3 = try #require(
      GPUPlacement.rebalanceForMeasuredTimings(
        currentStages: stages3,
        measuredMsByStage: [4.2, 9.1, 3.9],  // GPU 1 だけ 0.70 ms/layer、GPU 0/2 は 0.30 ms/layer
        layerBytes: layerBytes,
        headBytes: headBytes,
        tailBytes: tailBytes
      )
    )
    #expect(res3.stages.count == 3)
    #expect(res3.stages[0].layers.lowerBound == 0)
    #expect(res3.stages[0].layers.upperBound == res3.stages[1].layers.lowerBound)
    #expect(res3.stages[1].layers.upperBound == res3.stages[2].layers.lowerBound)
    #expect(res3.stages[2].layers.upperBound == layerCount)
    // 遅い中央 GPU 1 から両隣へ層が移動し不均衡が大幅改善される
    #expect(res3.stages[1].layers.count < 13)
    #expect(res3.estimatedImbalanceAfter < res3.estimatedImbalanceBefore)
  }

  @Test("実機 SystemTelemetryCollector が例外なく最新ハードウェアメトリクスを収集できる")
  func liveTelemetrySampleSmoke() {
    let snap = SystemTelemetryCollector().sample(minIntervalSec: 0)
    #expect(snap.cpuCoreCount >= 1)
    #expect(snap.ramTotalBytes > 0)
    for gpu in snap.gpus {
      #expect(gpu.effectivePerformanceScore >= 0.25 && gpu.effectivePerformanceScore <= 1.0)
    }
  }
}
