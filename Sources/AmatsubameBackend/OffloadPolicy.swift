// 3 階層メモリ（GPU VRAM / System RAM / NVMe mmap）を表す配置ティア。
public enum MemoryTier: String, Sendable, Hashable, CaseIterable {
  case vram = "vram"
  case ram = "ram"
  case mmapDisk = "mmap_disk"
}

// モデルの重み・状態の種別。配置ポリシーの判定キーとして使用する。
public enum WeightCategory: String, Sendable, Hashable, CaseIterable {
  case resident = "resident"
  case inferenceState = "inference_state"
  case moeExpert = "moe_expert"
  case engramTable = "engram_table"
  case workspace = "workspace"
}

// MoE エキスパートの VRAM キャッシュミス時の振る舞い。
public enum ExpertMissStrategy: String, Sendable, Hashable, CaseIterable {
  // ミス時に必ず VRAM スラブへ DMA 転送して GPU 実行する（全スラブピン留め時はエラー）。
  case dmaToVRAM = "dma_to_vram"
  // ミス時は PCIe 転送待ちを避け、ホスト CPU で直接実行する（常駐ホットエキスパートのみ VRAM）。
  case hybridCPUFallback = "hybrid_cpu_fallback"
  // 通常は VRAM スラブへ DMA 転送するが、全スラブピン留め時のみ安全に CPU 実行へ逃がす。
  case dmaWithCPUFallback = "dma_with_cpu_fallback"
  // 空きスラブがある間は VRAM へ配置してホット領域を温め、満杯後は退避・PCIe 転送を行わず
  // 並列 SIMD CPU でミスエキスパートを直接実行する高速ハイブリッド戦略（12 GB VRAM 推奨）。
  case hybridWarmupCPU = "hybrid_warmup_cpu"
}

// (layerIndex, expertIndex) で一意に識別される MoE エキスパートのキャッシュキー。
public struct ExpertKey: Sendable, Hashable, Comparable, CustomStringConvertible {
  public let layerIndex: Int
  public let expertIndex: Int

  public init(layerIndex: Int, expertIndex: Int) {
    self.layerIndex = layerIndex
    self.expertIndex = expertIndex
  }

  public static func < (lhs: ExpertKey, rhs: ExpertKey) -> Bool {
    if lhs.layerIndex != rhs.layerIndex {
      return lhs.layerIndex < rhs.layerIndex
    }
    return lhs.expertIndex < rhs.expertIndex
  }

  public var description: String {
    "L\(layerIndex):E\(expertIndex)"
  }
}

// RTX 4070 (12 GB VRAM) + 64 GB RAM + NVMe を前提とした階層オフロード予算・配置ポリシー。
public struct OffloadPolicy: Sendable, Hashable {
  public let totalVRAMBudgetBytes: UInt64
  public let residentReserveBytes: UInt64
  public let expertSlabBytes: Int
  public let expertSlabCount: Int
  public let missStrategy: ExpertMissStrategy
  public let engramStorageTier: MemoryTier

  public init(
    totalVRAMBudgetBytes: UInt64,
    residentReserveBytes: UInt64,
    expertSlabBytes: Int,
    expertSlabCount: Int,
    missStrategy: ExpertMissStrategy = .dmaWithCPUFallback,
    engramStorageTier: MemoryTier = .ram
  ) throws {
    // Engram / PLE テーブル（約 11.5 GB @ Q4）はゼロ VRAM 戦略の要であり、VRAM 配置を禁止する。
    guard engramStorageTier != .vram else {
      throw OffloadError.invalidConfiguration(
        reason: "Engram/PLE table must stay in host RAM or mmapDisk (zero-VRAM invariant)."
      )
    }
    guard expertSlabCount >= 0 else {
      throw OffloadError.invalidConfiguration(reason: "expertSlabCount must be >= 0.")
    }
    if expertSlabCount > 0 {
      guard expertSlabBytes > 0 else {
        throw OffloadError.invalidConfiguration(
          reason: "expertSlabBytes must be > 0 when expertSlabCount > 0."
        )
      }
      let (slabPoolBytes, mulOverflow) = UInt64(expertSlabBytes).multipliedReportingOverflow(
        by: UInt64(expertSlabCount)
      )
      guard !mulOverflow else {
        throw OffloadError.invalidConfiguration(reason: "expert slab pool byte size overflowed.")
      }
      let (totalRequired, addOverflow) = residentReserveBytes.addingReportingOverflow(slabPoolBytes)
      guard !addOverflow else {
        throw OffloadError.invalidConfiguration(reason: "VRAM requirement overflowed.")
      }
      if totalVRAMBudgetBytes > 0 && totalRequired > totalVRAMBudgetBytes {
        throw OffloadError.vramBudgetExceeded(
          requiredBytes: totalRequired,
          budgetBytes: totalVRAMBudgetBytes
        )
      }
    } else if totalVRAMBudgetBytes > 0 && residentReserveBytes > totalVRAMBudgetBytes {
      throw OffloadError.vramBudgetExceeded(
        requiredBytes: residentReserveBytes,
        budgetBytes: totalVRAMBudgetBytes
      )
    }

    self.totalVRAMBudgetBytes = totalVRAMBudgetBytes
    self.residentReserveBytes = residentReserveBytes
    self.expertSlabBytes = expertSlabBytes
    self.expertSlabCount = expertSlabCount
    self.missStrategy = missStrategy
    self.engramStorageTier = engramStorageTier
  }

  public var expertPoolBudgetBytes: UInt64 {
    UInt64(expertSlabBytes) * UInt64(expertSlabCount)
  }

  public func placementTier(for category: WeightCategory) -> MemoryTier {
    switch category {
    case .engramTable:
      return engramStorageTier
    case .resident, .inferenceState, .workspace:
      return totalVRAMBudgetBytes > 0 ? .vram : .ram
    case .moeExpert:
      return expertSlabCount > 0 ? .vram : .ram
    }
  }

  // RTX 4070（12 GB VRAM / 安全上限 10.0 GB）向けの標準プリセット。
  // 常駐重み + 推論状態 + ワークスペース予約（約 4.5 GB）を差し引いた残りを MoE スラブに割り当てる。
  public static func rtx4070Default(
    expertSlabBytes: Int,
    totalVRAMBudgetBytes: UInt64 = 10 * 1024 * 1024 * 1024,
    residentReserveBytes: UInt64 = 4_500_000_000,
    missStrategy: ExpertMissStrategy = .dmaWithCPUFallback,
    engramStorageTier: MemoryTier = .ram
  ) throws -> OffloadPolicy {
    guard expertSlabBytes > 0 else {
      throw OffloadError.invalidConfiguration(reason: "expertSlabBytes must be > 0.")
    }
    guard totalVRAMBudgetBytes >= residentReserveBytes else {
      throw OffloadError.vramBudgetExceeded(
        requiredBytes: residentReserveBytes,
        budgetBytes: totalVRAMBudgetBytes
      )
    }
    let remaining = totalVRAMBudgetBytes - residentReserveBytes
    let slabCount = Int(remaining / UInt64(expertSlabBytes))
    return try OffloadPolicy(
      totalVRAMBudgetBytes: totalVRAMBudgetBytes,
      residentReserveBytes: residentReserveBytes,
      expertSlabBytes: expertSlabBytes,
      expertSlabCount: slabCount,
      missStrategy: missStrategy,
      engramStorageTier: engramStorageTier
    )
  }

  // GPU VRAM を一切使わない CPU 専用プリセット。
  public static func cpuOnly(engramStorageTier: MemoryTier = .ram) throws -> OffloadPolicy {
    try OffloadPolicy(
      totalVRAMBudgetBytes: 0,
      residentReserveBytes: 0,
      expertSlabBytes: 0,
      expertSlabCount: 0,
      missStrategy: .hybridCPUFallback,
      engramStorageTier: engramStorageTier
    )
  }
}

// オフロードキャッシュのリアルタイム統計スナップショット。
public struct OffloadStats: Sendable, Equatable {
  public let cacheHits: UInt64
  public let cacheMisses: UInt64
  public let evictions: UInt64
  public let cpuFallbacks: UInt64
  public let bytesTransferredToVRAM: UInt64
  public let currentResidentSlabs: Int
  public let currentPinnedSlabs: Int
  public let slabCapacity: Int

  public init(
    cacheHits: UInt64,
    cacheMisses: UInt64,
    evictions: UInt64,
    cpuFallbacks: UInt64,
    bytesTransferredToVRAM: UInt64,
    currentResidentSlabs: Int,
    currentPinnedSlabs: Int,
    slabCapacity: Int
  ) {
    self.cacheHits = cacheHits
    self.cacheMisses = cacheMisses
    self.evictions = evictions
    self.cpuFallbacks = cpuFallbacks
    self.bytesTransferredToVRAM = bytesTransferredToVRAM
    self.currentResidentSlabs = currentResidentSlabs
    self.currentPinnedSlabs = currentPinnedSlabs
    self.slabCapacity = slabCapacity
  }

  public var totalRequests: UInt64 {
    cacheHits + cacheMisses + cpuFallbacks
  }

  public var hitRate: Double {
    let total = totalRequests
    guard total > 0 else { return 0 }
    return Double(cacheHits) / Double(total)
  }
}
