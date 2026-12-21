import Foundation
import Testing

@testable import AmatsubameServer

@Suite("Studio の GPU 選択と MoE 層配置")
struct GPUPlacementTests {
  private let devices = [
    GPUHardwareMetrics(
      name: "RTX", index: 0, uuid: "a", vramUsedBytes: 4_000_000_000,
      vramTotalBytes: 16_000_000_000),
    GPUHardwareMetrics(
      name: "RTX", index: 1, uuid: "b", vramUsedBytes: 0, vramTotalBytes: 16_000_000_000),
  ]

  @Test("UUID の保存と復元、設定項目がない場合の全台選択")
  func settings() throws {
    let old = try JSONDecoder().decode(
      EngineLoadSettings.self, from: JSONEncoder().encode(EngineLoadSettings()))
    #expect(old.gpuUUIDs == nil)
    let one = EngineLoadSettings(gpuUUIDs: ["a"])
    let saved = try JSONEncoder().encode(one)
    let restored = try JSONDecoder().decode(EngineLoadSettings.self, from: saved)
    #expect(restored.gpuUUIDs == ["a"])
    #expect(throws: (any Error).self) {
      try EngineLoadSettings(gpuUUIDs: []).validateGPUSelection()
    }
    try EngineLoadSettings(backend: "cpu", gpuUUIDs: []).validateGPUSelection()
    let csv = "0, RTX, 0, 0, 16311, 30, 5, 180, GPU-ABCDEF"
    #expect(SystemTelemetryCollector.parseNvidiaDevices(csv).first?.uuid == "abcdef")
  }

  @Test("主 GPU の予算境界、選択外デバイス、存在しない UUID")
  func placement() throws {
    func plan(_ bytes: UInt64, _ allowed: [String]? = nil) -> GPUPlacement? {
      GPUPlacement(
        devices: devices, selected: allowed, layerCount: 20, expertBytes: bytes,
        maxLayerBytes: 1_000_000_000)
    }
    let single = try #require(plan(11_500_000_000))
    #expect(single.primary.index == 1)
    #expect(single.secondaryLayers.isEmpty)
    let both = try #require(plan(20_000_000_000))
    #expect(both.secondaryLayers.count == 1)
    #expect(both.secondaryLayers.first?.gpu.index == 0)
    #expect(both.secondaryLayers.first?.layers == 12..<20)
    #expect(both.fullyResident)
    #expect(both.stages.flatMap(\.layers) == Array(0..<20))
    #expect(both.stages.first?.layers == 0..<12)
    let spill = try #require(
      GPUPlacement(
        devices: devices, selected: nil, layerCount: 24, expertBytes: 24_000_000_000,
        maxLayerBytes: 1_000_000_000))
    #expect(spill.stages.map(\.usesOffload) == [true, false])
    #expect(spill.stages.map(\.layers) == [0..<16, 16..<24])
    let selected = try #require(plan(20_000_000_000, ["a"]))
    #expect(selected.primary.index == 0)
    #expect(selected.secondaryLayers.isEmpty)
    #expect(plan(1, []) == nil)
    #expect(plan(1, ["other"]) == nil)
  }

  @Test("CLI の --gpus 指定を正規化・検証できる")
  func parseSelectionFlag() throws {
    #expect(try GPUPlacement.parseSelectionFlag("all") == nil)
    #expect(try GPUPlacement.parseSelectionFlag("AUTO") == nil)
    #expect(
      try GPUPlacement.parseSelectionFlag("GPU-AAA, bbb, gpu-aaa")
        == ["aaa", "bbb"]
    )
    #expect(throws: (any Error).self) {
      _ = try GPUPlacement.parseSelectionFlag("   ")
    }
    #expect(throws: (any Error).self) {
      _ = try GPUPlacement.parseSelectionFlag(" , GPU- ")
    }
  }
}
