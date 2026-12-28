// Studio の GPU 番号と Vulkan の列挙順は異なるため、保存・照合には UUID を使う。

import AmatsubameModel

public struct GPULayerStage: Sendable {
  public let gpu: GPUHardwareMetrics
  public let layers: Range<Int>
  public let usesOffload: Bool
  /// このステージ内で全エキスパートを GPU 常駐とする連続層範囲（`usesOffload == false` 時は `layers` と一致）。
  public let residentMoELayers: Range<Int>
  /// このステージのオフロード層向けに確保する推奨 VRAM スラブ数（`usesOffload == false` 時は 0）。
  public let recommendedOffloadSlabs: Int
  /// このステージ GPU に常駐する重みバイト見積り（先頭は `headBytes`、末尾は `tailBytes` を含む）。
  public let estimatedWeightBytes: UInt64

  public init(
    gpu: GPUHardwareMetrics,
    layers: Range<Int>,
    usesOffload: Bool,
    residentMoELayers: Range<Int>? = nil,
    recommendedOffloadSlabs: Int = 0,
    estimatedWeightBytes: UInt64 = 0
  ) {
    self.gpu = gpu
    self.layers = layers
    self.usesOffload = usesOffload
    self.residentMoELayers =
      residentMoELayers ?? (usesOffload ? (layers.lowerBound..<layers.lowerBound) : layers)
    self.recommendedOffloadSlabs = recommendedOffloadSlabs
    self.estimatedWeightBytes = estimatedWeightBytes
  }
}
public struct StageRebalanceResult: Sendable {
  public let stages: [GPULayerStage]
  public let performanceWeights: [Double]
  public let estimatedImbalanceBefore: Double
  public let estimatedImbalanceAfter: Double
  public let shiftedLayers: Int
  public let reason: String

  public init(
    stages: [GPULayerStage],
    performanceWeights: [Double],
    estimatedImbalanceBefore: Double,
    estimatedImbalanceAfter: Double,
    shiftedLayers: Int,
    reason: String
  ) {
    self.stages = stages
    self.performanceWeights = performanceWeights
    self.estimatedImbalanceBefore = estimatedImbalanceBefore
    self.estimatedImbalanceAfter = estimatedImbalanceAfter
    self.shiftedLayers = shiftedLayers
    self.reason = reason
  }
}
public struct GPUPlacement: Sendable {
  public let stages: [GPULayerStage]
  public var fullyResident: Bool { !stages.contains(where: \.usesOffload) }
  public let primary: GPUHardwareMetrics
  public let primaryBudget: UInt64
  public let secondaryLayers: [(gpu: GPUHardwareMetrics, layers: Range<Int>)]

  // CLI の `--gpus` 指定（`all` / `auto` またはカンマ区切り UUID・0 始まり GPU インデックス）を正規化する。
  // `nvidia-smi -L` の `GPU-...` 形式および `--gpus 0` / `--gpus 0,1` の両方を受け付ける。
  public static func parseSelectionFlag(_ raw: String) throws -> [String]? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else {
      throw ModelError.invalidSamplingParameter(
        "--gpus には all またはカンマ区切りの GPU UUID を指定してください。"
      )
    }
    let lowered = trimmed.lowercased()
    if lowered == "all" || lowered == "auto" {
      return nil
    }
    var seen: Set<String> = []
    var result: [String] = []
    for part in trimmed.split(separator: ",") {
      var token = part.trimmingCharacters(in: .whitespacesAndNewlines)
      if token.lowercased().hasPrefix("gpu-") {
        token = String(token.dropFirst(4))
      }
      let normalized = token.lowercased()
      guard !normalized.isEmpty else { continue }
      if seen.insert(normalized).inserted {
        result.append(normalized)
      }
    }
    guard !result.isEmpty else {
      throw ModelError.invalidSamplingParameter(
        "--gpus に有効な GPU UUID が指定されていません。"
      )
    }
    return result
  }

  /// `--gpus` 指定（UUID または 0 始まり GPU 番号）に一致するデバイスを抽出する。
  public static func filterSelectedDevices(
    _ devices: [GPUHardwareMetrics],
    selected: [String]?
  ) -> [GPUHardwareMetrics] {
    guard let selected else {
      return devices.filter { $0.uuid != nil }
    }
    let allowed = Set(
      selected.map { token -> String in
        let low = token.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return low.hasPrefix("gpu-") ? String(low.dropFirst(4)) : low
      }
    )
    return devices.enumerated().compactMap { listIdx, gpu in
      guard let rawUUID = gpu.uuid else { return nil }
      let cleanUUID =
        rawUUID.lowercased().hasPrefix("gpu-")
        ? String(rawUUID.dropFirst(4)).lowercased()
        : rawUUID.lowercased()
      if allowed.contains(cleanUUID) || allowed.contains(rawUUID.lowercased()) {
        return gpu
      }
      if allowed.contains(String(listIdx)) {
        return gpu
      }
      if let hwIdx = gpu.index, allowed.contains(String(hwIdx)) {
        return gpu
      }
      return nil
    }
  }

  public init?(
    devices: [GPUHardwareMetrics],
    selected: [String]?,
    layerCount: Int,
    memoryProfile: Qwen4MemoryProfile,
    kvPrecision: KVStoragePrecision = .float16,
    vramBudgetBytes: UInt64? = nil,
    explicitResidentLayers: Int? = nil,
    explicitOffloadSlabs: Int? = nil,
    extraHeadBytes: UInt64 = 0,
    useTelemetryPerformanceWeights: Bool = true
  ) {
    self.init(
      devices: devices,
      selected: selected,
      layerCount: layerCount,
      expertBytes: memoryProfile.totalExpertBytes,
      maxLayerBytes: memoryProfile.maxLayerResidentBytes,
      layerBytes: memoryProfile.layerResidentBytes,
      layerPrefillCosts: memoryProfile.layerPrefillCosts,
      headBytes: memoryProfile.headResidentBytes &+ extraHeadBytes,
      tailBytes: memoryProfile.tailResidentBytes,
      memoryProfile: memoryProfile,
      kvPrecision: kvPrecision,
      vramBudgetBytes: vramBudgetBytes,
      explicitResidentLayers: explicitResidentLayers,
      explicitOffloadSlabs: explicitOffloadSlabs,
      extraHeadBytes: extraHeadBytes,
      useTelemetryPerformanceWeights: useTelemetryPerformanceWeights
    )
  }

  public init?(
    devices: [GPUHardwareMetrics],
    selected: [String]?,
    layerCount: Int,
    expertBytes: UInt64,
    maxLayerBytes: UInt64,
    layerBytes: [UInt64]? = nil,
    layerPrefillCosts: [Double]? = nil,
    headBytes: UInt64 = 0,
    tailBytes: UInt64 = 0,
    memoryProfile: Qwen4MemoryProfile? = nil,
    kvPrecision: KVStoragePrecision = .float16,
    vramBudgetBytes: UInt64? = nil,
    explicitResidentLayers: Int? = nil,
    explicitOffloadSlabs: Int? = nil,
    extraHeadBytes: UInt64 = 0,
    useTelemetryPerformanceWeights: Bool = true
  ) {
    func freeVRAM(_ gpu: GPUHardwareMetrics) -> UInt64 {
      let total = gpu.vramTotalBytes ?? 0
      let rawFree = total - min(total, gpu.vramUsedBytes ?? 0)
      if let cap = vramBudgetBytes {
        return min(rawFree, cap)
      }
      return rawFree
    }
    let candidates = Self.filterSelectedDevices(devices, selected: selected).sorted {
      freeVRAM($0) > freeVRAM($1)
    }
    guard let first = candidates.first else { return nil }
    primary = first
    let count = max(0, layerCount)
    let available = freeVRAM(first)
    primaryBudget = available > 4_500_000_000 ? available - 4_500_000_000 : available / 3

    // 正確な層別バイト見積り（および末尾 lm_head/finalMixer/MTP バイト数）が渡された場合は、
    // 均等割ではなく「実常駐バイト数 + 末尾オーバーヘッド」に基づき各 GPU の空き VRAM 比率へ均衡配置する。
    if let exactLayers = layerBytes, exactLayers.count == count, count > 0,
      exactLayers.contains(where: { $0 > 0 })
    {
      // `tailBytes`（lm_head + finalMixer + MTP）を末尾ステージ予算から明示控除するため、
      // 各 GPU 共通のワークスペース予備は KV + Prefill/Decode スクラッチ + ドライバ余裕の 2 GiB とする。
      // （末尾 GPU は実質 `2 GiB + tailBytes` ≒ 3.1 GiB を確保する安全側設計。）
      let workspaceReserve: UInt64 =
        tailBytes > 0 ? (2 * 1024 * 1024 * 1024) : (3 * 1024 * 1024 * 1024)
      let totalLayerBytes = exactLayers.reduce(0, +)
      let totalModelBytes = headBytes &+ totalLayerBytes &+ tailBytes
      let primaryUsable =
        available > workspaceReserve ? available - workspaceReserve : 0

      var plan: [GPULayerStage] = []
      if count > 2 && candidates.count > 1 && totalModelBytes > primaryUsable {
        plan = Self.planWeightedStages(
          candidates: candidates,
          layerBytes: exactLayers,
          layerPrefillCosts: layerPrefillCosts,
          headBytes: headBytes,
          tailBytes: tailBytes,
          workspaceReserve: workspaceReserve,
          freeVRAM: freeVRAM,
          useTelemetryPerformanceWeights: useTelemetryPerformanceWeights
        )
      }
      if plan.isEmpty {
        if let profile = memoryProfile,
          profile.layerExpertBytes.contains(where: { $0 > 0 })
        {
          let effectiveSingleAvailable =
            available > extraHeadBytes ? available - extraHeadBytes : 0
          let hybrid = profile.planSingleGPUHybrid(
            availableVRAMBytes: effectiveSingleAvailable,
            layerRange: 0..<count,
            includesHead: true,
            includesTail: true,
            kvPrecision: kvPrecision,
            explicitResidentLayers: explicitResidentLayers,
            explicitOffloadSlabs: explicitOffloadSlabs
          )
          plan = [
            GPULayerStage(
              gpu: first,
              layers: 0..<count,
              usesOffload: hybrid.usesOffload,
              residentMoELayers: hybrid.residentLayerRange,
              recommendedOffloadSlabs: hybrid.offloadSlabCount,
              estimatedWeightBytes: hybrid.estimatedTotalVRAMBytes &+ extraHeadBytes
            )
          ]
        } else {
          plan = [
            GPULayerStage(
              gpu: first,
              layers: 0..<count,
              usesOffload: totalModelBytes > primaryUsable,
              estimatedWeightBytes: totalModelBytes
            )
          ]
        }
      } else if let firstStage = plan.first, firstStage.usesOffload,
        let profile = memoryProfile,
        profile.layerExpertBytes.contains(where: { $0 > 0 })
      {
        // マルチ GPU スピル時の主 GPU ステージでも、前方 N 層を全エキスパート常駐化して同期を減らす。
        let effectiveSingleAvailable =
          available > extraHeadBytes ? available - extraHeadBytes : 0
        let hybrid = profile.planSingleGPUHybrid(
          availableVRAMBytes: effectiveSingleAvailable,
          layerRange: firstStage.layers,
          includesHead: true,
          includesTail: plan.count == 1,
          kvPrecision: kvPrecision,
          explicitResidentLayers: explicitResidentLayers,
          explicitOffloadSlabs: explicitOffloadSlabs
        )
        plan[0] = GPULayerStage(
          gpu: firstStage.gpu,
          layers: firstStage.layers,
          usesOffload: hybrid.usesOffload,
          residentMoELayers: hybrid.residentLayerRange,
          recommendedOffloadSlabs: hybrid.offloadSlabCount,
          estimatedWeightBytes: hybrid.estimatedTotalVRAMBytes &+ extraHeadBytes
        )
      }
      stages = plan
      secondaryLayers = plan.dropFirst().map { ($0.gpu, $0.layers) }
      return
    }

    // レガシー経路（層別バイト見積りなし: 均等な最大層サイズ近似で従来互換の分割を維持）。
    let reserve: UInt64 = 3 * 1024 * 1024 * 1024
    let perLayer = maxLayerBytes.addingReportingOverflow(55_000_000)
    func capacity(_ gpu: GPUHardwareMetrics) -> Int {
      let bytes = freeVRAM(gpu)
      guard bytes > reserve, !perLayer.overflow else { return 0 }
      return Int(min(UInt64(count), (bytes - reserve) / perLayer.partialValue))
    }
    var plan: [GPULayerStage] = []
    if count > 2 && maxLayerBytes > 0 && expertBytes > primaryBudget && candidates.count > 1 {
      var remaining = count
      var budget = candidates.reduce(0) { $0 + capacity($1) }
      for (index, gpu) in candidates.enumerated() where remaining > 0 {
        let slots = capacity(gpu)
        let minimum = index == 0 ? 2 : 0
        let allocation: Int
        if budget < remaining || slots < minimum {
          allocation = max(minimum, remaining - (budget - slots))
        } else {
          allocation = max(
            minimum,
            min(slots, Int((Double(remaining) * Double(slots) / Double(budget)).rounded()))
          )
        }
        budget -= slots
        if allocation == 0 { continue }
        let start = count - remaining
        let estBytes: UInt64
        if perLayer.overflow {
          estBytes = 0
        } else {
          estBytes =
            perLayer.partialValue.multipliedReportingOverflow(by: UInt64(allocation)).partialValue
        }
        plan.append(
          GPULayerStage(
            gpu: gpu,
            layers: start..<(start + allocation),
            usesOffload: allocation > slots,
            estimatedWeightBytes: estBytes
          )
        )
        remaining -= allocation
      }
    }
    if plan.isEmpty {
      plan = [
        GPULayerStage(
          gpu: first,
          layers: 0..<count,
          usesOffload: expertBytes > primaryBudget,
          estimatedWeightBytes: expertBytes
        )
      ]
    }
    stages = plan
    secondaryLayers = plan.dropFirst().map { ($0.gpu, $0.layers) }
  }

  /// 層別常駐バイト数と先頭/末尾オーバーヘッドを用いて、連続層ステージを全 GPU 間で均衡分割する。
  ///
  /// - 全層が選択 GPU 群に収まる場合: 各 GPU の利用可能 VRAM（`free - workspaceReserve`）比に比例する
  ///   総常駐バイト目標（末尾 GPU は `tailBytes` 込み）へ最も近づく連続境界を探索する。
  /// - 総 VRAM を超える場合: 副 GPU 群（末尾から前方へ）を溢れない範囲で最大限常駐パックし、
  ///   残りの先頭層を主 GPU（オフロード担当）へ割り当てる。
  private static func planWeightedStages(
    candidates: [GPUHardwareMetrics],
    layerBytes: [UInt64],
    layerPrefillCosts: [Double]? = nil,
    headBytes: UInt64,
    tailBytes: UInt64,
    workspaceReserve: UInt64,
    freeVRAM: (GPUHardwareMetrics) -> UInt64,
    useTelemetryPerformanceWeights: Bool = true
  ) -> [GPULayerStage] {
    let count = layerBytes.count
    // 末尾 GPU が `tailBytes + 最終層` すら収容できない極小デバイス（iGPU 等）は分割対象から除外する。
    let lastLayerBytes = layerBytes[count - 1]
    var active: [GPUHardwareMetrics] = candidates
    while active.count > 1 {
      let tailFree = freeVRAM(active[active.count - 1])
      let tailUsable = tailFree > workspaceReserve ? tailFree - workspaceReserve : 0
      if tailUsable >= tailBytes &+ lastLayerBytes {
        break
      }
      active.removeLast()
    }
    let stageCount = active.count
    guard stageCount > 1 else { return [] }

    // 累積和 prefix[i] = sum(layerBytes[0..<i])
    var prefix = [UInt64](repeating: 0, count: count + 1)
    for i in 0..<count {
      prefix[i + 1] = prefix[i] &+ layerBytes[i]
    }
    let totalLayerBytes = prefix[count]
    let totalModelBytes = headBytes &+ totalLayerBytes &+ tailBytes

    let rawUsable: [UInt64] = active.map { gpu in
      let f = freeVRAM(gpu)
      return f > workspaceReserve ? f - workspaceReserve : 0
    }
    var layerCap = rawUsable
    layerCap[0] = rawUsable[0] > headBytes ? rawUsable[0] - headBytes : 0
    layerCap[stageCount - 1] =
      rawUsable[stageCount - 1] > tailBytes ? rawUsable[stageCount - 1] - tailBytes : 0

    let totalLayerCap = layerCap.reduce(0, +)
    let sumRawUsable = rawUsable.reduce(0, +)

    // 1. 全層常駐が可能な場合:
    //    - 同クラス VRAM のマルチ GPU（例: 2× 16 GB / 2× 32 GB / 3× 16 GB）では、
    //      末尾 `tailBytes`（lm_head + MTP）が Prefill チャンクでは 1 トークン分しか実行されない一方、
    //      各デコーダ層は全チャンクで実行されパイプライン律速 `max_k T_k` を決める。
    //      そのため、各 GPU の `layerCap[k]`（head/tail + workspaceReserve 控除済み）を厳守したうえで、
    //      実効性能スコア `perfScores[k]` に比例する「計算量（層数）均等配置」（例: 2× 16 GB で 20/20）を選ぶ。
    //      （※ Decode はステージ直列 `sum_k T_k` のため層移動による劣化は 0。）
    //    - 異種 VRAM 構成（例: 24 GB + 12 GB、容量比 < 75%）では大型 GPU の演算性能優位と容量差を反映し、
    //      従来どおり `rawUsable * perfScores` の総常駐バイト比率で均衡分割する。
    if totalLayerBytes <= totalLayerCap, sumRawUsable > 0 {
      let perfScores: [Double] = active.map { gpu in
        useTelemetryPerformanceWeights ? gpu.effectivePerformanceScore : 1.0
      }
      let totalVRAMs: [UInt64] = active.map { $0.vramTotalBytes ?? freeVRAM($0) }
      let minTotalVRAM = totalVRAMs.min() ?? 0
      let maxTotalVRAM = totalVRAMs.max() ?? 0
      let sameHardwareClass =
        maxTotalVRAM > 0 && Double(minTotalVRAM) >= Double(maxTotalVRAM) * 0.75
      let sumPerfScores = perfScores.reduce(0.0, +)

      let weightedCapacity: [Double] = zip(rawUsable, perfScores).map { usable, score in
        Double(usable) * score
      }
      let sumWeightedCap = weightedCapacity.reduce(0.0, +)

      // 層別 Prefill コスト累積和（未指定時は各層 1.0 で従来の層数均等と一致）。
      var costPrefix = [Double](repeating: 0.0, count: count + 1)
      for i in 0..<count {
        let c: Double
        if let costs = layerPrefillCosts, costs.count == count, costs[i].isFinite, costs[i] > 0 {
          c = costs[i]
        } else {
          c = 1.0
        }
        costPrefix[i + 1] = costPrefix[i] + c
      }
      let totalCost = costPrefix[count]

      var targetLayerBytes = [Double](repeating: 0, count: stageCount)
      var cumTargetCosts = [Double](repeating: 0, count: stageCount)
      var runningCost = 0.0
      for k in 0..<stageCount {
        let perfRatio =
          sumPerfScores > 0
          ? (perfScores[k] / sumPerfScores)
          : (1.0 / Double(stageCount))
        runningCost += totalCost * perfRatio
        cumTargetCosts[k] = runningCost

        let ratio =
          sumWeightedCap > 0
          ? (weightedCapacity[k] / sumWeightedCap)
          : (Double(rawUsable[k]) / Double(sumRawUsable))
        let targetTotal = Double(totalModelBytes) * ratio
        let headExtra = k == 0 ? Double(headBytes) : 0.0
        let tailExtra = k == stageCount - 1 ? Double(tailBytes) : 0.0
        let extra = headExtra + tailExtra
        targetLayerBytes[k] = min(Double(layerCap[k]), max(0.0, targetTotal - extra))
      }

      var suffixCap = [UInt64](repeating: 0, count: stageCount + 1)
      for k in stride(from: stageCount - 1, through: 0, by: -1) {
        suffixCap[k] = suffixCap[k + 1] &+ layerCap[k]
      }

      var result: [GPULayerStage] = []
      var start = 0
      var residentOK = true
      for k in 0..<(stageCount - 1) {
        let remainingStages = stageCount - 1 - k
        let minStep = (k == 0) ? min(2, count - remainingStages) : 1
        let lowerBound = start + minStep
        let upperBound = count - remainingStages
        guard lowerBound <= upperBound else {
          residentOK = false
          break
        }

        var bestEnd: Int?
        var bestErr = Double.infinity
        for end in lowerBound...upperBound {
          let segBytes = prefix[end] - prefix[start]
          if segBytes > layerCap[k] {
            break
          }
          let remBytes = totalLayerBytes - prefix[end]
          if remBytes > suffixCap[k + 1] {
            continue
          }
          let err: Double
          if sameHardwareClass {
            err = abs(costPrefix[end] - cumTargetCosts[k])
          } else {
            err = abs(Double(segBytes) - targetLayerBytes[k])
          }
          if err < bestErr {
            bestErr = err
            bestEnd = end
          }
        }
        guard let chosenEnd = bestEnd else {
          residentOK = false
          break
        }
        let segBytes = prefix[chosenEnd] - prefix[start]
        let extra = (k == 0) ? headBytes : 0
        result.append(
          GPULayerStage(
            gpu: active[k],
            layers: start..<chosenEnd,
            usesOffload: false,
            estimatedWeightBytes: segBytes &+ extra
          )
        )
        start = chosenEnd
      }
      if residentOK && start < count {
        let lastSegBytes = totalLayerBytes - prefix[start]
        if lastSegBytes <= layerCap[stageCount - 1] {
          result.append(
            GPULayerStage(
              gpu: active[stageCount - 1],
              layers: start..<count,
              usesOffload: false,
              estimatedWeightBytes: lastSegBytes &+ tailBytes
            )
          )
          return result
        }
      }
    }

    // 2. 総 VRAM 超過（または離散層粒度の都合で完全常駐不可）の場合:
    //    副 GPU 群（末尾から前方へ）を常駐上限内で最大パックし、残余の先頭層を主 GPU（オフロード）へ回す。
    var secondaryReversed: [GPULayerStage] = []
    var cursor = count
    for k in stride(from: stageCount - 1, through: 1, by: -1) {
      let cap = layerCap[k]
      var acc: UInt64 = 0
      let stageEnd = cursor
      while cursor > 2 {
        let nextBytes = layerBytes[cursor - 1]
        if acc &+ nextBytes > cap {
          break
        }
        acc &+= nextBytes
        cursor -= 1
      }
      if cursor < stageEnd {
        let extra = (k == stageCount - 1) ? tailBytes : 0
        secondaryReversed.append(
          GPULayerStage(
            gpu: active[k],
            layers: cursor..<stageEnd,
            usesOffload: false,
            estimatedWeightBytes: acc &+ extra
          )
        )
      }
    }
    guard !secondaryReversed.isEmpty else { return [] }
    let primaryLayerBytes = prefix[cursor]
    let primaryStage = GPULayerStage(
      gpu: active[0],
      layers: 0..<cursor,
      usesOffload: primaryLayerBytes > layerCap[0],
      estimatedWeightBytes: primaryLayerBytes &+ headBytes
    )
    return [primaryStage] + secondaryReversed.reversed()
  }

  /// 実測ステージ別ステップ時間（`measuredMsByStage`）に基づき、VRAM 制約を厳守しつつ
  /// ボトルネックステージのレイテンシ（`max_k (layers[k] * msPerLayer[k])`）を最小化する
  /// 大域最適な連続層境界を厳密動的計画法（Minimax DP）で再計算する。
  public static func rebalanceForMeasuredTimings(
    currentStages: [GPULayerStage],
    measuredMsByStage: [Double],
    layerBytes: [UInt64],
    headBytes: UInt64 = 0,
    tailBytes: UInt64 = 0,
    workspaceReserve: UInt64 = 2 * 1024 * 1024 * 1024,
    vramBudgetBytes: UInt64? = nil,
    imbalanceThreshold: Double = 0.12
  ) -> StageRebalanceResult? {
    let stageCount = currentStages.count
    let layerCount = layerBytes.count
    guard stageCount >= 2,
      measuredMsByStage.count == stageCount,
      layerCount >= stageCount + 1
    else {
      return nil
    }
    for (stage, ms) in zip(currentStages, measuredMsByStage) {
      guard !stage.layers.isEmpty, ms.isFinite, ms > 0 else { return nil }
    }

    let msPerLayer: [Double] = zip(currentStages, measuredMsByStage).map { stage, ms in
      ms / Double(stage.layers.count)
    }
    let rates: [Double] = msPerLayer.map { 1.0 / $0 }
    let maxRate = rates.max() ?? 1.0
    let normalizedWeights = rates.map { maxRate > 0 ? ($0 / maxRate) : 1.0 }

    let maxBefore = measuredMsByStage.max() ?? 0
    let minBefore = measuredMsByStage.min() ?? 0
    let imbalanceBefore = maxBefore > 0 ? (maxBefore - minBefore) / maxBefore : 0

    if imbalanceBefore < imbalanceThreshold {
      return StageRebalanceResult(
        stages: currentStages,
        performanceWeights: normalizedWeights,
        estimatedImbalanceBefore: imbalanceBefore,
        estimatedImbalanceAfter: imbalanceBefore,
        shiftedLayers: 0,
        reason: "ステージ間の時間差が閾値未満のため現行配置を維持しました。"
      )
    }

    func freeVRAM(_ gpu: GPUHardwareMetrics) -> UInt64 {
      let total = gpu.vramTotalBytes ?? 0
      let rawFree = total - min(total, gpu.vramUsedBytes ?? 0)
      if let cap = vramBudgetBytes {
        return min(rawFree, cap)
      }
      return rawFree
    }

    var layerCap: [UInt64] = currentStages.map { st in
      let f = freeVRAM(st.gpu)
      return f > workspaceReserve ? f - workspaceReserve : 0
    }
    layerCap[0] = layerCap[0] > headBytes ? layerCap[0] - headBytes : 0
    layerCap[stageCount - 1] =
      layerCap[stageCount - 1] > tailBytes ? layerCap[stageCount - 1] - tailBytes : 0

    var prefix = [UInt64](repeating: 0, count: layerCount + 1)
    for i in 0..<layerCount {
      prefix[i + 1] = prefix[i] &+ layerBytes[i]
    }

    // Minimax DP: dp[k][i] = ステージ 0..k で先頭 i 層を VRAM 上限内で担当する最小ボトルネック時間 (ms)
    let inf = Double.infinity
    var dp = Array(repeating: Array(repeating: inf, count: layerCount + 1), count: stageCount)
    var prevCut = Array(repeating: Array(repeating: -1, count: layerCount + 1), count: stageCount)

    let minFirst = min(2, layerCount - (stageCount - 1))
    for i in minFirst...(layerCount - (stageCount - 1)) {
      if prefix[i] <= layerCap[0] {
        dp[0][i] = Double(i) * msPerLayer[0]
        prevCut[0][i] = 0
      }
    }

    for k in 1..<stageCount {
      let remainingAfter = stageCount - 1 - k
      let iMin = minFirst + k
      let iMax = layerCount - remainingAfter
      if iMin > iMax { break }
      for i in iMin...iMax {
        var bestVal = inf
        var bestP = -1
        for p in (minFirst + k - 1)..<i {
          let prevVal = dp[k - 1][p]
          if !prevVal.isFinite { continue }
          let segBytes = prefix[i] - prefix[p]
          if segBytes > layerCap[k] { continue }
          let stageMs = Double(i - p) * msPerLayer[k]
          let cand = max(prevVal, stageMs)
          if cand < bestVal - 1e-9 {
            bestVal = cand
            bestP = p
          }
        }
        dp[k][i] = bestVal
        prevCut[k][i] = bestP
      }
    }

    guard dp[stageCount - 1][layerCount].isFinite else {
      return StageRebalanceResult(
        stages: currentStages,
        performanceWeights: normalizedWeights,
        estimatedImbalanceBefore: imbalanceBefore,
        estimatedImbalanceAfter: imbalanceBefore,
        shiftedLayers: 0,
        reason: "VRAM 制約により再配分可能な境界が存在しないため現行配置を維持しました。"
      )
    }

    var boundaries = Array(repeating: 0, count: stageCount + 1)
    boundaries[stageCount] = layerCount
    var cur = layerCount
    for k in stride(from: stageCount - 1, through: 1, by: -1) {
      let p = prevCut[k][cur]
      guard p >= 0 else { return nil }
      boundaries[k] = p
      cur = p
    }
    boundaries[0] = 0

    var newStages: [GPULayerStage] = []
    var estStageMs: [Double] = []
    var diffSum = 0
    for k in 0..<stageCount {
      let range = boundaries[k]..<boundaries[k + 1]
      let segBytes = prefix[range.upperBound] - prefix[range.lowerBound]
      let extra: UInt64 = (k == 0 ? headBytes : 0) &+ (k == stageCount - 1 ? tailBytes : 0)
      newStages.append(
        GPULayerStage(
          gpu: currentStages[k].gpu,
          layers: range,
          usesOffload: false,
          estimatedWeightBytes: segBytes &+ extra
        )
      )
      estStageMs.append(Double(range.count) * msPerLayer[k])
      diffSum += abs(range.count - currentStages[k].layers.count)
    }

    let maxAfter = estStageMs.max() ?? 0
    let minAfter = estStageMs.min() ?? 0
    let imbalanceAfter = maxAfter > 0 ? (maxAfter - minAfter) / maxAfter : 0
    let shifted = diffSum / 2

    return StageRebalanceResult(
      stages: newStages,
      performanceWeights: normalizedWeights,
      estimatedImbalanceBefore: imbalanceBefore,
      estimatedImbalanceAfter: imbalanceAfter,
      shiftedLayers: shifted,
      reason: shifted > 0
        ? "実測ステージ時間差（\(Int((imbalanceBefore * 100).rounded()))% → \(Int((imbalanceAfter * 100).rounded()))%）を改善するため \(shifted) 層を再配分しました。"
        : "VRAM 制約下で現行配置が既に最適です。"
    )
  }
}
