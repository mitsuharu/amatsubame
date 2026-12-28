import AmatsubameCore
import AmatsubameWeights

/// 単一 GPU（またはマルチ GPU のオフロード主ステージ）における層単位ハイブリッド配置計画。
///
/// 先頭 `residentLayerRange` の層は全エキスパートを GPU VRAM に常駐させて同期ゼロの
/// CoopMat / 4 ウェーブ融合 MoE 経路を有効化し、残りの `offloadedLayerIndices` 層（および MTP）を
/// VRAM スラブ LRU キャッシュ＋CPU フォールバックで実行する。
public struct SingleGPUHybridPlan: Sendable, Equatable {
  /// 全エキスパートを GPU 常駐とする連続層範囲。
  public let residentLayerRange: Range<Int>
  /// オフロード対象とする層インデックス集合（空の場合は全層常駐）。
  public let offloadedLayerIndices: Set<Int>
  /// オフロード対象層（＋MTP）向けに確保する VRAM スラブ数。
  public let offloadSlabCount: Int
  /// GPU 常駐重み（非 Expert 全層 + `residentLayerRange` の Expert + head/tail 非 Expert）の見積りバイト数。
  public let residentWeightBytes: UInt64
  /// VRAM スラブプール見積りバイト数（256 B アライン済み）。
  public let slabPoolBytes: UInt64
  /// KV キャッシュ・スクラッチ・ドライバ余裕として控除した予備バイト数。
  public let workspaceReserveBytes: UInt64

  public var usesOffload: Bool {
    !offloadedLayerIndices.isEmpty
  }

  public var estimatedTotalVRAMBytes: UInt64 {
    residentWeightBytes &+ slabPoolBytes
  }

  public init(
    residentLayerRange: Range<Int>,
    offloadedLayerIndices: Set<Int>,
    offloadSlabCount: Int,
    residentWeightBytes: UInt64,
    slabPoolBytes: UInt64,
    workspaceReserveBytes: UInt64
  ) {
    self.residentLayerRange = residentLayerRange
    self.offloadedLayerIndices = offloadedLayerIndices
    self.offloadSlabCount = offloadSlabCount
    self.residentWeightBytes = residentWeightBytes
    self.slabPoolBytes = slabPoolBytes
    self.workspaceReserveBytes = workspaceReserveBytes
  }
}

/// モデル読み込み前に WeightStore のメタデータのみから算出する VRAM 常駐バイト見積り。
///
/// 層ごとに量子化ビット幅が異なる動的量子化（例: UD-Q4_K_M で前半 `IQ4_XS` / 後半 `Q6_K`）や、
/// 最終ステージ GPU に集中する末尾重み（`lm_head` + `finalMixer` + `MTP`）を正確に把握し、
/// マルチ GPU の層境界決定と単一 GPU ハイブリッド常駐層・スラブ数計算に利用する。
public struct Qwen4MemoryProfile: Sendable, Equatable {
  /// 各デコーダ層（`0 ..< numHiddenLayers`）がオーナー GPU の VRAM に常駐する総重みバイト数（非 Expert + Expert）。
  public let layerResidentBytes: [UInt64]
  /// 各デコーダ層（`0 ..< numHiddenLayers`）の Routed MoE Expert 重みバイト数。
  public let layerExpertBytes: [UInt64]
  /// 各デコーダ層（`0 ..< numHiddenLayers`）の相対 Prefill 計算コスト重み（量子化形式の展開負荷を反映、基準 1.0）。
  public let layerPrefillCosts: [Double]
  /// 先頭 GPU（stage 0）に常駐する埋め込み重みバイト数（量子化埋め込みは CPU 常駐のため 0）。
  public let headResidentBytes: UInt64
  /// 最終 GPU（outputBackend）に常駐する末尾重みバイト数（`lm_head` + `finalMixer` + `MTP`）。
  public let tailResidentBytes: UInt64
  /// 末尾重みのうち MTP の Routed MoE Expert 重みバイト数（オフロード時は VRAM から除外可能）。
  public let tailExpertBytes: UInt64
  /// 1 Expert スラブの最大バイト数（オフロード時のスラブサイズ決定用）。
  public let maxExpertSlabBytes: Int
  /// 全層（MTP 含む）の Expert 重み総バイト数。
  public let totalExpertBytes: UInt64
  /// 1 層あたりの Routed Expert 数（例: Qwen4-35B-A3B では 256）。
  public let numExperts: Int

  public var maxLayerResidentBytes: UInt64 {
    layerResidentBytes.max() ?? 0
  }

  public var totalResidentBytes: UInt64 {
    headResidentBytes &+ layerResidentBytes.reduce(0, &+) &+ tailResidentBytes
  }

  /// 各層の非 Expert（Attention / GDN / HC / Router / Shared Expert）常駐バイト数。
  public var layerNonExpertBytes: [UInt64] {
    layerResidentBytes.indices.map { i in
      let total = layerResidentBytes[i]
      let exp = i < layerExpertBytes.count ? layerExpertBytes[i] : 0
      return total >= exp ? total - exp : 0
    }
  }

  /// 末尾常駐のうちオフロード不可の非 Expert 重み（`lm_head` + `finalMixer` + MTP 非 Expert）バイト数。
  public var tailNonExpertBytes: UInt64 {
    tailResidentBytes >= tailExpertBytes ? tailResidentBytes - tailExpertBytes : 0
  }

  /// オフロード時でも GPU 常駐が必須な全重みバイト数（head + 全層非 Expert + tail 非 Expert）。
  public var alwaysResidentBytes: UInt64 {
    headResidentBytes &+ layerNonExpertBytes.reduce(0, &+) &+ tailNonExpertBytes
  }

  public init(
    layerResidentBytes: [UInt64],
    layerExpertBytes: [UInt64]? = nil,
    layerPrefillCosts: [Double]? = nil,
    headResidentBytes: UInt64,
    tailResidentBytes: UInt64,
    tailExpertBytes: UInt64 = 0,
    maxExpertSlabBytes: Int,
    totalExpertBytes: UInt64,
    numExperts: Int = 0
  ) {
    self.layerResidentBytes = layerResidentBytes
    self.layerExpertBytes =
      layerExpertBytes ?? [UInt64](repeating: 0, count: layerResidentBytes.count)
    self.layerPrefillCosts =
      layerPrefillCosts ?? [Double](repeating: 1.0, count: layerResidentBytes.count)
    self.headResidentBytes = headResidentBytes
    self.tailResidentBytes = tailResidentBytes
    self.tailExpertBytes = tailExpertBytes
    self.maxExpertSlabBytes = maxExpertSlabBytes
    self.totalExpertBytes = totalExpertBytes
    self.numExperts = numExperts
  }

  public static func measure(config: Qwen4Config, store: any WeightStore) -> Qwen4MemoryProfile {
    measure(
      layerCount: config.numHiddenLayers,
      numExperts: config.numExperts,
      mtpLayerCount: config.mtp?.numHiddenLayers ?? 0,
      store: store
    )
  }

  public static func measure(
    layerCount rawLayerCount: Int,
    numExperts rawNumExperts: Int,
    mtpLayerCount: Int = 0,
    store: any WeightStore
  ) -> Qwen4MemoryProfile {
    let layerCount = max(0, rawLayerCount)
    var layerBytes = [UInt64](repeating: 0, count: layerCount)
    var layerExperts = [UInt64](repeating: 0, count: layerCount)
    var layerPrefillCosts = [Double](repeating: 1.0, count: layerCount)
    var headBytes: UInt64 = 0
    var tailBytes: UInt64 = 0
    var tailExperts: UInt64 = 0

    let layerPrefix = "model.language_model.layers."
    for name in store.tensorNames {
      // Engram (PLE 埋め込みテーブル) は常にホスト RAM mmap のみで VRAM に載らない。
      // `.gguf.` は既存分割テンソルと同一データを指す結合仮想エイリアスのため二重計上を避ける。
      if name.contains(".ple.ple_embedding.") || name.contains(".gguf.") {
        continue
      }
      guard let meta = store.metadata(for: name), meta.byteLength > 0 else { continue }
      let bytes = UInt64(meta.byteLength)

      if name == "model.language_model.embed_tokens.weight" {
        // 量子化済み埋め込みは Qwen4Model.init で `.hostQuantized`（CPU 常駐）になる。
        if case .none = meta.quantFormat {
          headBytes &+= bytes
        }
      } else if name == "lm_head.weight"
        || name.hasPrefix("model.language_model.hyper_connection_mixer.")
        || name.hasPrefix("mtp.")
      {
        tailBytes &+= bytes
      } else if name.hasPrefix(layerPrefix) {
        let rest = name.dropFirst(layerPrefix.count)
        if let dot = rest.firstIndex(of: "."),
          let idx = Int(rest[..<dot]),
          idx >= 0, idx < layerCount
        {
          layerBytes[idx] &+= bytes
        }
      }
    }

    var maxSlab = 0
    var totalExperts: UInt64 = 0
    let numExperts = max(1, rawNumExperts)
    func measureExpertGroup(prefix: String) -> UInt64 {
      guard let downMeta = store.metadata(for: "\(prefix).down_proj") else { return 0 }
      let downSlice = downMeta.byteLength / numExperts
      if let guMeta = store.metadata(for: "\(prefix).gate_up_proj") {
        let guSlice = guMeta.byteLength / numExperts
        maxSlab = max(maxSlab, guSlice + downSlice)
        let groupBytes = UInt64(guMeta.byteLength + downMeta.byteLength)
        totalExperts &+= groupBytes
        return groupBytes
      } else if let gMeta = store.metadata(for: "\(prefix).gate_proj"),
        let uMeta = store.metadata(for: "\(prefix).up_proj")
      {
        let gSlice = gMeta.byteLength / numExperts
        let uSlice = uMeta.byteLength / numExperts
        maxSlab = max(maxSlab, gSlice + uSlice + downSlice)
        let groupBytes = UInt64(gMeta.byteLength + uMeta.byteLength + downMeta.byteLength)
        totalExperts &+= groupBytes
        return groupBytes
      }
      return 0
    }

    func prefillCostBonus(for format: QuantFormat, isDown: Bool) -> Double {
      switch format {
      case .ggmlIQ4XS:
        return isDown ? 0.08 : 0.18
      case .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S:
        return isDown ? 0.12 : 0.22
      case .ggmlQ6K:
        return isDown ? 0.04 : 0.06
      default:
        return 0.0
      }
    }

    for i in 0..<layerCount {
      let prefix = "model.language_model.layers.\(i).mlp.experts"
      layerExperts[i] = measureExpertGroup(prefix: prefix)
      var cost = 1.0
      if let guMeta = store.metadata(for: "\(prefix).gate_up_proj") {
        cost += prefillCostBonus(for: guMeta.quantFormat, isDown: false)
      } else if let gMeta = store.metadata(for: "\(prefix).gate_proj") {
        cost += prefillCostBonus(for: gMeta.quantFormat, isDown: false)
      }
      if let downMeta = store.metadata(for: "\(prefix).down_proj") {
        cost += prefillCostBonus(for: downMeta.quantFormat, isDown: true)
      }
      layerPrefillCosts[i] = cost
    }
    if mtpLayerCount > 0 {
      for i in 0..<mtpLayerCount {
        tailExperts &+= measureExpertGroup(prefix: "mtp.layers.\(i).mlp.experts")
      }
    }

    return Qwen4MemoryProfile(
      layerResidentBytes: layerBytes,
      layerExpertBytes: layerExperts,
      layerPrefillCosts: layerPrefillCosts,
      headResidentBytes: headBytes,
      tailResidentBytes: tailBytes,
      tailExpertBytes: tailExperts,
      maxExpertSlabBytes: maxSlab,
      totalExpertBytes: totalExperts,
      numExperts: numExperts
    )
  }

  /// KV 精度と利用可能 VRAM 容量に応じたワークスペース・KV・ドライバ予備バイト数を算出する。
  /// `f16`/`q8` KV 時は `f32` KV 比で 512 MiB 少なく済む分を常駐層・スラブ予算へ還元する。
  public static func recommendedWorkspaceReserve(
    availableVRAMBytes: UInt64,
    kvPrecision: KVStoragePrecision
  ) -> UInt64 {
    let mib: UInt64 = 1024 * 1024
    let baseReserve: UInt64
    switch kvPrecision {
    case .float16, .int8Block32:
      baseReserve = 1_536 * mib
    case .float32:
      baseReserve = 2_048 * mib
    }
    if availableVRAMBytes < 6 * 1024 * mib {
      return min(baseReserve, availableVRAMBytes / 4)
    }
    return baseReserve
  }

  /// 単一 GPU（またはマルチ GPU のオフロード主ステージ）における層単位ハイブリッド配置を計画する。
  ///
  /// - 空き VRAM から `workspaceReserve` と必須常駐重み（全層の非 Expert + head + tail 非 Expert）を差し引き、
  ///   残りの `expertBudget` を「前方 N 層の全エキスパート常駐」と「残り層向け VRAM スラブ」へ配分する。
  /// - `explicitOffloadSlabs` のみ指定時は従来のスラブ数明示セマンティクスを保ち `residentLayerCount = 0` とする。
  public func planSingleGPUHybrid(
    availableVRAMBytes: UInt64,
    layerRange: Range<Int>? = nil,
    includesHead: Bool = true,
    includesTail: Bool = true,
    kvPrecision: KVStoragePrecision = .float16,
    explicitResidentLayers: Int? = nil,
    explicitOffloadSlabs: Int? = nil,
    targetSlabCoverageRatio: Double = 0.31
  ) -> SingleGPUHybridPlan {
    let range = layerRange ?? (0..<layerResidentBytes.count)
    let clampedLower = max(0, min(range.lowerBound, layerResidentBytes.count))
    let clampedUpper = max(clampedLower, min(range.upperBound, layerResidentBytes.count))
    let effectiveRange = clampedLower..<clampedUpper
    let count = effectiveRange.count

    let workspaceReserve = Self.recommendedWorkspaceReserve(
      availableVRAMBytes: availableVRAMBytes,
      kvPrecision: kvPrecision
    )
    let usableVRAM =
      availableVRAMBytes > workspaceReserve ? (availableVRAMBytes - workspaceReserve) : 0

    let nonExperts = layerNonExpertBytes
    var nonExpertSum: UInt64 = includesHead ? headResidentBytes : 0
    if includesTail {
      nonExpertSum &+= tailNonExpertBytes
    }
    var stageAllExpertBytes: UInt64 = includesTail ? tailExpertBytes : 0
    for idx in effectiveRange {
      nonExpertSum &+= nonExperts[idx]
      let exp = idx < layerExpertBytes.count ? layerExpertBytes[idx] : 0
      stageAllExpertBytes &+= exp
    }

    let expertBudget = usableVRAM > nonExpertSum ? (usableVRAM - nonExpertSum) : 0

    // 全エキスパート（MTP 含む）が VRAM に収まる場合（明示オフロード指定なし）は全層常駐。
    if explicitResidentLayers == nil && explicitOffloadSlabs == nil
      && stageAllExpertBytes <= expertBudget
    {
      return SingleGPUHybridPlan(
        residentLayerRange: effectiveRange,
        offloadedLayerIndices: [],
        offloadSlabCount: 0,
        residentWeightBytes: nonExpertSum &+ stageAllExpertBytes,
        slabPoolBytes: 0,
        workspaceReserveBytes: workspaceReserve
      )
    }

    let alignedSlabStride = UInt64(max(256, (maxExpertSlabBytes + 255) & ~255))
    let expertsPerLayer = max(1, numExperts)
    let mtpExtraLayer = (includesTail && tailExpertBytes > 0) ? 1 : 0

    // 累積和 expertPrefix[k] = effectiveRange の先頭 k 層の Expert 総バイト数。
    var expertPrefix = [UInt64](repeating: 0, count: count + 1)
    for k in 0..<count {
      let idx = effectiveRange.lowerBound + k
      let exp = idx < layerExpertBytes.count ? layerExpertBytes[idx] : 0
      expertPrefix[k + 1] = expertPrefix[k] &+ exp
    }

    func maxSlabsFor(residentCount: Int) -> Int {
      guard maxExpertSlabBytes > 0 else { return 0 }
      let offCount = count - residentCount
      guard offCount > 0 || mtpExtraLayer > 0 else { return 0 }
      let resExp = expertPrefix[residentCount]
      let rem = expertBudget > resExp ? (expertBudget - resExp) : 0
      let fit = Int(rem / alignedSlabStride)
      let maxUnique = max(64, (offCount + mtpExtraLayer) * expertsPerLayer)
      return min(maxUnique, max(0, fit))
    }

    let chosenResident: Int
    let chosenSlabs: Int

    if let forcedResident = explicitResidentLayers {
      // 明示指定時は安全のため expertBudget 内に収まる範囲へクランプする。
      var r = max(0, min(count, forcedResident))
      while r > 0 && expertPrefix[r] > expertBudget {
        r -= 1
      }
      chosenResident = r
      if let forcedSlabs = explicitOffloadSlabs {
        chosenSlabs = max(0, forcedSlabs)
      } else if r == count && mtpExtraLayer == 0 {
        chosenSlabs = 0
      } else {
        chosenSlabs = maxSlabsFor(residentCount: r)
      }
    } else if let forcedSlabs = explicitOffloadSlabs {
      // 既存の `--offload-slabs N` 単独指定は従来通り全層オフロード＋指定スラブ数とする。
      chosenResident = 0
      chosenSlabs = max(0, forcedSlabs)
    } else if maxExpertSlabBytes <= 0 || !layerExpertBytes.contains(where: { $0 > 0 }) {
      chosenResident = 0
      chosenSlabs = 0
    } else {
      // 自動モード: オフロード対象層へ Zipf ホット集合分のスラブカバレッジを残しつつ、
      // 残余 VRAM へ前方 N 層を最大限 GPU 常駐パックする。
      // 高 VRAM（16 GB 等）では上限 targetSlabCoverageRatio（既定 31% ≒ ~80 slabs/層）を境に
      // 超過分をすべて常駐層へ振り向け、低 VRAM（8〜12 GB）では baselineCoverage * 0.62 に比例させて
      // 常駐層とスラブのどちらかが枯渇するのを防ぐ。
      let clampedRatio = max(0.0, min(0.95, targetSlabCoverageRatio))
      let baselineCoverage =
        count > 0
        ? min(1.0, Double(maxSlabsFor(residentCount: 0)) / Double(count * expertsPerLayer))
        : 0.0
      let effectiveCoverage = min(clampedRatio, baselineCoverage * 0.62)
      var bestR = 0
      for r in 0..<count {
        guard expertPrefix[r] <= expertBudget else { break }
        let offCount = count - r
        let slabs = maxSlabsFor(residentCount: r)
        let requiredSlabs = Int(
          (Double(offCount * expertsPerLayer) * effectiveCoverage).rounded(.up)
        )
        let minSafeSlabs = min(64, offCount * expertsPerLayer)
        if slabs >= max(requiredSlabs, minSafeSlabs) {
          bestR = r
        } else if r == 0 {
          bestR = 0
          break
        } else {
          break
        }
      }
      chosenResident = bestR
      chosenSlabs = maxSlabsFor(residentCount: bestR)
    }

    let resRange = effectiveRange.lowerBound..<(effectiveRange.lowerBound + chosenResident)
    let offRange = (effectiveRange.lowerBound + chosenResident)..<effectiveRange.upperBound
    let offSet = Set(offRange)
    let residentWeightBytes = nonExpertSum &+ expertPrefix[chosenResident]
    let slabPoolBytes =
      (maxExpertSlabBytes > 0 && chosenSlabs > 0)
      ? UInt64(chosenSlabs) &* alignedSlabStride : 0

    return SingleGPUHybridPlan(
      residentLayerRange: resRange,
      offloadedLayerIndices: offSet,
      offloadSlabCount: chosenSlabs,
      residentWeightBytes: residentWeightBytes,
      slabPoolBytes: slabPoolBytes,
      workspaceReserveBytes: workspaceReserve
    )
  }
}
