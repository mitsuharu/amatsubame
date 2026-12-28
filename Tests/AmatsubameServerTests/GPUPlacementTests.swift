import AmatsubameCore

import AmatsubameModel

import AmatsubameWeights

import Foundation

import Testing

@testable import AmatsubameServer

private struct StubWeightStore: WeightStore {
  let metas: [String: TensorMetadata]

  var tensorNames: [String] { Array(metas.keys).sorted() }
  var totalWeightBytes: Int { metas.values.reduce(0) { $0 + $1.byteLength } }
  func contains(_ name: String) -> Bool { metas[name] != nil }
  func metadata(for name: String) -> TensorMetadata? { metas[name] }
  func withTensorBytes<R>(
    for name: String, _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R {
    throw WeightsError.tensorNotFound(name)
  }
}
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

  @Test("動的バイト重み・末尾 lm_head/MTP 考慮のマルチ GPU 均衡分割（同一 2 枚 / デスクトップ負荷 / 異種 / 3 枚 / iGPU 除外 / スピル）")
  func dynamicWeightedPlacement() throws {
    let mib: UInt64 = 1024 * 1024
    let gib: UInt64 = 1024 * mib
    // Qwen4-35B-A3B UD-Q4_K_M 相当の非均等 40 層（前半 IQ4_XS 525 MiB / 中間 Q4_K 542 MiB / 後半 Q6_K 644 MiB）
    // + 末尾 tailBytes（lm_head 515 MiB + finalMixer 5 MiB + MTP 580 MiB = 1100 MiB）
    let qwen4Layers: [UInt64] = (0..<40).map { i in
      if i < 8 { return 525 * mib }
      if i < 32 { return 542 * mib }
      return 644 * mib
    }
    let tailBytes: UInt64 = 1100 * mib
    let totalLayerBytes = qwen4Layers.reduce(0, +)

    // 1. 同一クラスの 2x 16 GiB GPU: 末尾 tailBytes は Prefill で 1 tok のみ実行されるため、
    //    両 GPU の VRAM 予備（2 GiB + tailBytes）を厳守しつつパイプライン計算量均等の 20/20 へ配置される。
    let equalDual = [
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 0, uuid: "g0", vramUsedBytes: 400 * mib,
        vramTotalBytes: 16 * gib),
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 1, uuid: "g1", vramUsedBytes: 400 * mib,
        vramTotalBytes: 16 * gib),
    ]
    let eqPlan = try #require(
      GPUPlacement(
        devices: equalDual, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, headBytes: 0, tailBytes: tailBytes))
    #expect(eqPlan.fullyResident)
    #expect(eqPlan.stages.count == 2)
    #expect(eqPlan.stages[0].layers == 0..<20)
    #expect(eqPlan.stages[1].layers == 20..<40)
    #expect(eqPlan.stages[0].estimatedWeightBytes <= (16 * gib - 400 * mib - 2 * gib))
    #expect(eqPlan.stages[1].estimatedWeightBytes <= (16 * gib - 400 * mib - 2 * gib))

    // 2. GPU 1 がデスクトップ表示で 1.4 GiB 多く消費している場合: 20/20 は GPU 1 の VRAM 上限を超えるため、
    //    VRAM 制約により自動的に 21/19 へ安全クランプされる。
    let desktopDual = [
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 0, uuid: "g0", vramUsedBytes: 400 * mib,
        vramTotalBytes: 16 * gib),
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 1, uuid: "g1", vramUsedBytes: 1800 * mib,
        vramTotalBytes: 16 * gib),
    ]
    let deskPlan = try #require(
      GPUPlacement(
        devices: desktopDual, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, headBytes: 0, tailBytes: tailBytes))
    #expect(deskPlan.fullyResident)
    #expect(deskPlan.stages[0].layers == 0..<21)
    #expect(deskPlan.stages[1].layers == 21..<40)
    #expect(deskPlan.stages[1].estimatedWeightBytes <= (16 * gib - 1800 * mib - 2 * gib))

    // 3. 異種 GPU（24 GiB + 12 GiB）: 残り VRAM 比率に従って 30/10 付近へ安全に全層常駐分割される。
    let hetero = [
      GPUHardwareMetrics(
        name: "RTX 4090", index: 0, uuid: "big", vramUsedBytes: 512 * mib,
        vramTotalBytes: 24 * gib),
      GPUHardwareMetrics(
        name: "RTX 4070", index: 1, uuid: "small", vramUsedBytes: 512 * mib,
        vramTotalBytes: 12 * gib),
    ]
    let heteroPlan = try #require(
      GPUPlacement(
        devices: hetero, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, headBytes: 0, tailBytes: tailBytes))
    #expect(heteroPlan.fullyResident)
    #expect(heteroPlan.stages.count == 2)
    #expect(heteroPlan.stages[0].gpu.uuid == "big")
    #expect(heteroPlan.stages[1].gpu.uuid == "small")
    #expect(heteroPlan.stages[0].layers.count >= 28 && heteroPlan.stages[0].layers.count <= 31)
    #expect(heteroPlan.stages[1].estimatedWeightBytes <= (12 * gib - 512 * mib - 2 * gib))

    // 4. 3 GPU 構成（16 GiB x 3）: 全 3 枚へ計算量均等（13/14/13 付近）に連続配置され、合計が 0..<40 に完全一致する。
    let triple = [
      GPUHardwareMetrics(
        name: "G0", index: 0, uuid: "t0", vramUsedBytes: 0, vramTotalBytes: 16 * gib),
      GPUHardwareMetrics(
        name: "G1", index: 1, uuid: "t1", vramUsedBytes: 0, vramTotalBytes: 16 * gib),
      GPUHardwareMetrics(
        name: "G2", index: 2, uuid: "t2", vramUsedBytes: 0, vramTotalBytes: 16 * gib),
    ]
    let triplePlan = try #require(
      GPUPlacement(
        devices: triple, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, headBytes: 0, tailBytes: tailBytes))
    #expect(triplePlan.fullyResident)
    #expect(triplePlan.stages.count == 3)
    #expect(triplePlan.stages.flatMap(\.layers) == Array(0..<40))
    let counts = triplePlan.stages.map(\.layers.count)
    #expect((counts.max() ?? 0) - (counts.min() ?? 0) <= 1)

    // 5. 極小 iGPU（512 MiB）が混在しても末尾ステージから自動除外され安全に 2 枚分割される。
    let withIGPU =
      equalDual + [
        GPUHardwareMetrics(
          name: "iGPU", index: 2, uuid: "igpu", vramUsedBytes: 128 * mib, vramTotalBytes: 512 * mib)
      ]
    let igpuPlan = try #require(
      GPUPlacement(
        devices: withIGPU, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, headBytes: 0, tailBytes: tailBytes))
    #expect(igpuPlan.fullyResident)
    #expect(igpuPlan.stages.count == 2)
    #expect(!igpuPlan.stages.contains(where: { $0.gpu.uuid == "igpu" }))

    // 6. 総 VRAM 不足（12 GiB x 2 で 23.5 GiB モデル）: 副 GPU は上限内で常駐パック、主 GPU のみオフロード。
    let tightDual = [
      GPUHardwareMetrics(
        name: "RTX 4070", index: 0, uuid: "s0", vramUsedBytes: 512 * mib,
        vramTotalBytes: 12 * gib),
      GPUHardwareMetrics(
        name: "RTX 4070", index: 1, uuid: "s1", vramUsedBytes: 512 * mib,
        vramTotalBytes: 12 * gib),
    ]
    let spillPlan = try #require(
      GPUPlacement(
        devices: tightDual, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, headBytes: 0, tailBytes: tailBytes))
    #expect(!spillPlan.fullyResident)
    #expect(spillPlan.stages.map(\.usesOffload) == [true, false])
    #expect(spillPlan.stages.flatMap(\.layers) == Array(0..<40))
    #expect(spillPlan.stages[1].estimatedWeightBytes <= (12 * gib - 512 * mib - 2 * gib))
  }

  @Test("Qwen4MemoryProfile が Engram・GGUF 仮想エイリアスを除外し層別・先頭・末尾バイト数を正確に集計する")
  func memoryProfileMeasurement() throws {
    func meta(_ name: String, bytes: Int, format: QuantFormat = .ggmlQ80) throws -> TensorMetadata {
      TensorMetadata(
        name: name,
        shape: try TensorShape([bytes]),
        quantFormat: format,
        byteOffset: 0,
        byteLength: bytes
      )
    }
    let store = StubWeightStore(metas: [
      // 量子化埋め込み -> CPU 常駐のため headResidentBytes = 0
      "model.language_model.embed_tokens.weight": try meta(
        "model.language_model.embed_tokens.weight", bytes: 500_000, format: .ggmlQ80),
      // Layer 0: dense + experts + 除外対象の GGUF 結合エイリアス
      "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": try meta(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", bytes: 100_000),
      "model.language_model.layers.0.gguf.attn_qkv_gate.weight": try meta(
        "model.language_model.layers.0.gguf.attn_qkv_gate.weight", bytes: 150_000),
      "model.language_model.layers.0.mlp.experts.gate_proj": try meta(
        "model.language_model.layers.0.mlp.experts.gate_proj", bytes: 400_000, format: .ggmlQ4K),
      "model.language_model.layers.0.mlp.experts.up_proj": try meta(
        "model.language_model.layers.0.mlp.experts.up_proj", bytes: 400_000, format: .ggmlQ4K),
      "model.language_model.layers.0.mlp.experts.down_proj": try meta(
        "model.language_model.layers.0.mlp.experts.down_proj", bytes: 480_000, format: .ggmlQ5K),
      // Layer 1: Engram テーブル（除外）+ experts
      "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight": try meta(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
        bytes: 10_000_000_000, format: .ggmlIQ4NL),
      "model.language_model.layers.1.mlp.experts.gate_up_proj": try meta(
        "model.language_model.layers.1.mlp.experts.gate_up_proj", bytes: 900_000, format: .ggmlQ5K),
      "model.language_model.layers.1.mlp.experts.down_proj": try meta(
        "model.language_model.layers.1.mlp.experts.down_proj", bytes: 600_000, format: .ggmlQ6K),
      // Layer 2: dense のみ
      "model.language_model.layers.2.self_attn.q_proj.weight": try meta(
        "model.language_model.layers.2.self_attn.q_proj.weight", bytes: 200_000),
      // 末尾常駐（lm_head + finalMixer + MTP）
      "lm_head.weight": try meta("lm_head.weight", bytes: 500_000_000),
      "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": try meta(
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", bytes: 5_000_000),
      "mtp.layers.0.mlp.experts.down_proj": try meta(
        "mtp.layers.0.mlp.experts.down_proj", bytes: 200_000, format: .ggmlQ5K),
      "mtp.layers.0.mlp.experts.gate_up_proj": try meta(
        "mtp.layers.0.mlp.experts.gate_up_proj", bytes: 400_000, format: .ggmlQ5K),
    ])

    let profile = Qwen4MemoryProfile.measure(
      layerCount: 3, numExperts: 4, mtpLayerCount: 1, store: store)
    #expect(profile.headResidentBytes == 0)
    #expect(profile.layerResidentBytes == [1_380_000, 1_500_000, 200_000])
    #expect(profile.layerExpertBytes == [1_280_000, 1_500_000, 0])
    #expect(profile.layerNonExpertBytes == [100_000, 0, 200_000])
    #expect(profile.tailResidentBytes == 505_600_000)
    #expect(profile.tailExpertBytes == 600_000)
    #expect(profile.tailNonExpertBytes == 505_000_000)
    #expect(profile.alwaysResidentBytes == 505_300_000)
    #expect(profile.maxExpertSlabBytes == (900_000 + 600_000) / 4)
    #expect(profile.totalExpertBytes == 1_280_000 + 1_500_000 + 600_000)
    #expect(profile.numExperts == 4)

    // 非量子化埋め込み（BF16）の場合は headResidentBytes へ計上される。
    let bf16Store = StubWeightStore(metas: [
      "model.language_model.embed_tokens.weight": try meta(
        "model.language_model.embed_tokens.weight", bytes: 800_000, format: .none(.bfloat16))
    ])
    let bf16Profile = Qwen4MemoryProfile.measure(
      layerCount: 3, numExperts: 4, mtpLayerCount: 0, store: bf16Store)
    #expect(bf16Profile.headResidentBytes == 800_000)
  }

  @Test("単 GPU 8〜16 GB ハイブリッド配置が KV 精度と実 VRAM に応じて前方常駐層とスラブ数を最適配分する")
  func singleGPUHybridPlanning() throws {
    let mib: UInt64 = 1024 * 1024
    let gib: UInt64 = 1024 * mib
    // 実モデル Qwen4-35B-A3B UD-Q4_K_M 相当（40 層、非 Expert ~50 MiB/層、Expert ~460〜560 MiB/層、
    // 末尾 lm_head+finalMixer ~500 MiB + MTP 非 Expert ~60 MiB + MTP Expert ~480 MiB）
    let nonExpPerLayer: UInt64 = 50 * mib
    let layerExperts: [UInt64] = (0..<40).map { i in
      (i < 24 ? 460 : 540) * mib
    }
    let layerTotals = layerExperts.map { $0 + nonExpPerLayer }
    let mtpExpertBytes: UInt64 = 480 * mib
    let tailTotalBytes: UInt64 = 560 * mib + mtpExpertBytes
    let maxSlabBytes = Int((540 * mib) / 256)
    let profile = Qwen4MemoryProfile(
      layerResidentBytes: layerTotals,
      layerExpertBytes: layerExperts,
      headResidentBytes: 0,
      tailResidentBytes: tailTotalBytes,
      tailExpertBytes: mtpExpertBytes,
      maxExpertSlabBytes: maxSlabBytes,
      totalExpertBytes: layerExperts.reduce(0, +) + mtpExpertBytes,
      numExperts: 256
    )

    // 1. 16 GB 単機（f16 KV vs f32 KV）: 前方 N 層が GPU 常駐し、f16 KV は f32 KV より多く載る。
    let p16f16 = profile.planSingleGPUHybrid(
      availableVRAMBytes: 15_500 * mib,
      kvPrecision: .float16
    )
    let p16f32 = profile.planSingleGPUHybrid(
      availableVRAMBytes: 15_500 * mib,
      kvPrecision: .float32
    )
    #expect(p16f16.usesOffload)
    #expect(p16f16.residentLayerRange.count >= 12)
    #expect(p16f16.offloadSlabCount >= 1000)
    #expect(p16f16.estimatedTotalVRAMBytes + p16f16.workspaceReserveBytes <= 15_500 * mib)
    #expect(p16f32.estimatedTotalVRAMBytes + p16f32.workspaceReserveBytes <= 15_500 * mib)
    #expect(
      p16f16.residentLayerRange.count > p16f32.residentLayerRange.count
        || p16f16.offloadSlabCount > p16f32.offloadSlabCount
    )

    // 2. 12 GB 単機（RTX 4070 相当、空き ~11.2 GiB）: 前方 N 層常駐＋後方層スラブで安全予算内に収まる。
    let p12 = profile.planSingleGPUHybrid(
      availableVRAMBytes: 11_500 * mib,
      kvPrecision: .float16
    )
    #expect(p12.usesOffload)
    #expect(p12.residentLayerRange.count >= 4)
    #expect(p12.offloadSlabCount >= 500)
    #expect(p12.estimatedTotalVRAMBytes + p12.workspaceReserveBytes <= 11_500 * mib)
    #expect(
      Set(p12.residentLayerRange).union(p12.offloadedLayerIndices) == Set(0..<40)
    )
    #expect(Set(p12.residentLayerRange).isDisjoint(with: p12.offloadedLayerIndices))

    // 3. 8 GB 単機（タイト VRAM）: アンダーフローせず安全に計画でき、前方常駐層とスラブの双方を確保する。
    let p8 = profile.planSingleGPUHybrid(
      availableVRAMBytes: 7_500 * mib,
      kvPrecision: .float16
    )
    #expect(p8.usesOffload)
    #expect(p8.residentLayerRange.count >= 2)
    #expect(p8.offloadSlabCount >= 500)
    #expect(p8.estimatedTotalVRAMBytes + p8.workspaceReserveBytes <= 7_500 * mib)

    // 4. 32 GB 単機（モデル全体が収容可能）: オフロード無効・全 40 層常駐。
    let p32 = profile.planSingleGPUHybrid(
      availableVRAMBytes: 30 * gib,
      kvPrecision: .float16
    )
    #expect(!p32.usesOffload)
    #expect(p32.residentLayerRange == 0..<40)
    #expect(p32.offloadedLayerIndices.isEmpty)
    #expect(p32.offloadSlabCount == 0)

    // 5. 明示オーバーライド: `--resident-layers 40` は予算内へ安全クランプ、`--offload-slabs` 単独は R=0 互換。
    let clamped = profile.planSingleGPUHybrid(
      availableVRAMBytes: 11_500 * mib,
      kvPrecision: .float16,
      explicitResidentLayers: 40
    )
    #expect(clamped.residentLayerRange.count < 40)
    #expect(clamped.estimatedTotalVRAMBytes + clamped.workspaceReserveBytes <= 11_500 * mib)

    let legacySlabs = profile.planSingleGPUHybrid(
      availableVRAMBytes: 11_500 * mib,
      kvPrecision: .float16,
      explicitOffloadSlabs: 2000
    )
    #expect(legacySlabs.residentLayerRange.isEmpty)
    #expect(legacySlabs.offloadSlabCount == 2000)

    // 6. GPUPlacement 単 GPU 統合 & `--vram-budget` 上限適用
    let single16 = [
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 0, uuid: "g0", vramUsedBytes: 256 * mib,
        vramTotalBytes: 16 * gib)
    ]
    let placement12Cap = try #require(
      GPUPlacement(
        devices: single16,
        selected: ["g0"],
        layerCount: 40,
        memoryProfile: profile,
        kvPrecision: .float16,
        vramBudgetBytes: 11_500 * mib
      ))
    #expect(!placement12Cap.fullyResident)
    #expect(placement12Cap.stages.count == 1)
    #expect(placement12Cap.stages[0].residentMoELayers == p12.residentLayerRange)
    #expect(placement12Cap.stages[0].recommendedOffloadSlabs == p12.offloadSlabCount)

    // 7. Vision Encoder（mmproj + スクラッチ ~1.1 GiB）用の extraHeadBytes 控除
    let visionReserve = 1_100 * mib
    let placementWithVision = try #require(
      GPUPlacement(
        devices: single16,
        selected: ["g0"],
        layerCount: 40,
        memoryProfile: profile,
        kvPrecision: .float16,
        vramBudgetBytes: 15 * gib,
        extraHeadBytes: visionReserve
      ))
    let placementWithoutVision = try #require(
      GPUPlacement(
        devices: single16,
        selected: ["g0"],
        layerCount: 40,
        memoryProfile: profile,
        kvPrecision: .float16,
        vramBudgetBytes: 15 * gib
      ))
    #expect(placementWithVision.stages.count == 1)
    let withoutCap =
      placementWithoutVision.stages[0].residentMoELayers.count * 256
      + placementWithoutVision.stages[0].recommendedOffloadSlabs
    let withCap =
      placementWithVision.stages[0].residentMoELayers.count * 256
      + placementWithVision.stages[0].recommendedOffloadSlabs
    #expect(withCap < withoutCap)
  }

  @Test("量子化形式別 Prefill コスト重みにより異量子化混在モデルで 2x GPU 層境界が 19/21 へ自動均衡し、VRAM 上限も厳守される")
  func quantAwarePrefillLayerBalance() throws {
    let mib: UInt64 = 1024 * 1024
    let gib: UInt64 = 1024 * mib
    let qwen4Layers: [UInt64] = (0..<40).map { i in
      if i < 8 { return 525 * mib }
      if i < 32 { return 542 * mib }
      return 644 * mib
    }
    let tailBytes: UInt64 = 1100 * mib
    let totalLayerBytes = qwen4Layers.reduce(0, +)

    // 1. Qwen4MemoryProfile.measure が量子化形式（IQ4_XS > Q6_K > Q4_K/Q5_K）に応じたコスト重みを算出する。
    func meta(_ name: String, bytes: Int, format: QuantFormat) throws -> TensorMetadata {
      TensorMetadata(
        name: name,
        shape: try TensorShape([bytes]),
        quantFormat: format,
        byteOffset: 0,
        byteLength: bytes
      )
    }
    let mixedStore = StubWeightStore(metas: [
      "model.language_model.layers.0.mlp.experts.gate_proj": try meta(
        "model.language_model.layers.0.mlp.experts.gate_proj", bytes: 400_000, format: .ggmlIQ4XS),
      "model.language_model.layers.0.mlp.experts.up_proj": try meta(
        "model.language_model.layers.0.mlp.experts.up_proj", bytes: 400_000, format: .ggmlIQ4XS),
      "model.language_model.layers.0.mlp.experts.down_proj": try meta(
        "model.language_model.layers.0.mlp.experts.down_proj", bytes: 480_000, format: .ggmlQ5K),
      "model.language_model.layers.1.mlp.experts.gate_proj": try meta(
        "model.language_model.layers.1.mlp.experts.gate_proj", bytes: 420_000, format: .ggmlQ4K),
      "model.language_model.layers.1.mlp.experts.up_proj": try meta(
        "model.language_model.layers.1.mlp.experts.up_proj", bytes: 420_000, format: .ggmlQ4K),
      "model.language_model.layers.1.mlp.experts.down_proj": try meta(
        "model.language_model.layers.1.mlp.experts.down_proj", bytes: 480_000, format: .ggmlQ5K),
      "model.language_model.layers.2.mlp.experts.gate_proj": try meta(
        "model.language_model.layers.2.mlp.experts.gate_proj", bytes: 480_000, format: .ggmlQ5K),
      "model.language_model.layers.2.mlp.experts.up_proj": try meta(
        "model.language_model.layers.2.mlp.experts.up_proj", bytes: 480_000, format: .ggmlQ5K),
      "model.language_model.layers.2.mlp.experts.down_proj": try meta(
        "model.language_model.layers.2.mlp.experts.down_proj", bytes: 560_000, format: .ggmlQ6K),
    ])
    let measured = Qwen4MemoryProfile.measure(
      layerCount: 3, numExperts: 4, mtpLayerCount: 0, store: mixedStore)
    #expect(measured.layerPrefillCosts.count == 3)
    #expect(measured.layerPrefillCosts[0] > measured.layerPrefillCosts[2])
    #expect(measured.layerPrefillCosts[2] > measured.layerPrefillCosts[1])
    #expect(measured.layerPrefillCosts[1] == 1.0)

    // 2. UD-Q4_K_M 相当のコスト重み（0..<8 IQ4_XS=1.18 / 8..<32 Q4_K=1.00 / 32..<40 Q5_K+Q6_K=1.04）では
    //    同一 2x 16 GiB GPU で 20/20 -> 19/21 へ自動調整され、GPU 0 の重負荷を緩和する。
    let udCosts: [Double] = (0..<40).map { i in
      if i < 8 { return 1.18 }
      if i < 32 { return 1.00 }
      return 1.04
    }
    let equalDual = [
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 0, uuid: "g0", vramUsedBytes: 400 * mib,
        vramTotalBytes: 16 * gib),
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 1, uuid: "g1", vramUsedBytes: 400 * mib,
        vramTotalBytes: 16 * gib),
    ]
    let balanced = try #require(
      GPUPlacement(
        devices: equalDual, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, layerPrefillCosts: udCosts,
        headBytes: 0, tailBytes: tailBytes))
    #expect(balanced.fullyResident)
    #expect(balanced.stages.count == 2)
    #expect(balanced.stages[0].layers == 0..<19)
    #expect(balanced.stages[1].layers == 19..<40)
    #expect(balanced.stages[1].estimatedWeightBytes <= (16 * gib - 400 * mib - 2 * gib))

    // 3. GPU 1 の空き VRAM が少ない場合はコスト目標より VRAM 上限を優先して安全クランプされる。
    let tightDesktop = [
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 0, uuid: "g0", vramUsedBytes: 400 * mib,
        vramTotalBytes: 16 * gib),
      GPUHardwareMetrics(
        name: "RTX 5060 Ti", index: 1, uuid: "g1", vramUsedBytes: 1800 * mib,
        vramTotalBytes: 16 * gib),
    ]
    let clamped = try #require(
      GPUPlacement(
        devices: tightDesktop, selected: nil, layerCount: 40,
        expertBytes: totalLayerBytes, maxLayerBytes: 644 * mib,
        layerBytes: qwen4Layers, layerPrefillCosts: udCosts,
        headBytes: 0, tailBytes: tailBytes))
    #expect(clamped.fullyResident)
    #expect(clamped.stages[0].layers == 0..<21)
    #expect(clamped.stages[1].layers == 21..<40)
    #expect(clamped.stages[1].estimatedWeightBytes <= (16 * gib - 1800 * mib - 2 * gib))
  }
}
