import AmatsubameBackend
import AmatsubameCore
import AmatsubameModel
import Foundation

// Web GUI や運用監視クライアント向けに GET /api/metrics・GET /api/monitor で返す
// リアルタイム推論メトリクスと時系列履歴スキーマ。
public struct ServerOffloadMetrics: Sendable, Codable, Equatable {
  public let slabCapacity: Int
  public let cacheHits: UInt64
  public let cacheMisses: UInt64
  public let evictions: UInt64
  public let cpuFallbacks: UInt64
  public let hitRate: Double
  public let bytesTransferredToVRAM: UInt64

  enum CodingKeys: String, CodingKey {
    case slabCapacity = "slab_capacity"
    case cacheHits = "cache_hits"
    case cacheMisses = "cache_misses"
    case evictions
    case cpuFallbacks = "cpu_fallbacks"
    case hitRate = "hit_rate"
    case bytesTransferredToVRAM = "bytes_transferred_to_vram"
  }

  public init(from stats: OffloadStats) {
    self.slabCapacity = stats.slabCapacity
    self.cacheHits = stats.cacheHits
    self.cacheMisses = stats.cacheMisses
    self.evictions = stats.evictions
    self.cpuFallbacks = stats.cpuFallbacks
    self.hitRate = stats.hitRate
    self.bytesTransferredToVRAM = stats.bytesTransferredToVRAM
  }
}

public struct ServerSparseMetrics: Sendable, Codable, Equatable {
  public let denseQueries: Int
  public let sparseQueries: Int
  public let kvReadRatio: Double

  enum CodingKeys: String, CodingKey {
    case denseQueries = "dense_queries"
    case sparseQueries = "sparse_queries"
    case kvReadRatio = "kv_read_ratio"
  }

  public init(from stats: SparseAttentionStats) {
    self.denseQueries = stats.denseQueries
    self.sparseQueries = stats.sparseQueries
    self.kvReadRatio = stats.kvReadRatio
  }
}

public struct ServerPromptCacheMetrics: Sendable, Codable, Equatable {
  public let hits: UInt64
  public let misses: UInt64
  public let liveHits: UInt64
  public let checkpointHits: UInt64
  public let radixRAMHits: UInt64
  public let diskHits: UInt64
  public let totalReusedTokens: UInt64
  public let hitRate: Double
  public let tokenReuseRate: Double
  public let cachedTokens: Int
  public let checkpointCount: Int
  public let checkpointBytes: UInt64
  public let radixNodeCount: Int
  public let radixRAMBytes: UInt64
  public let diskEntryCount: Int
  public let diskBytes: UInt64

  enum CodingKeys: String, CodingKey {
    case hits
    case misses
    case liveHits = "live_hits"
    case checkpointHits = "checkpoint_hits"
    case radixRAMHits = "radix_ram_hits"
    case diskHits = "disk_hits"
    case totalReusedTokens = "total_reused_tokens"
    case hitRate = "hit_rate"
    case tokenReuseRate = "token_reuse_rate"
    case cachedTokens = "cached_tokens"
    case checkpointCount = "checkpoint_count"
    case checkpointBytes = "checkpoint_bytes"
    case radixNodeCount = "radix_node_count"
    case radixRAMBytes = "radix_ram_bytes"
    case diskEntryCount = "disk_entry_count"
    case diskBytes = "disk_bytes"
  }

  public init(from stats: PromptCacheStats) {
    self.hits = stats.hits
    self.misses = stats.misses
    self.liveHits = stats.liveHits
    self.checkpointHits = stats.checkpointHits
    self.radixRAMHits = stats.radixRAMHits
    self.diskHits = stats.diskHits
    self.totalReusedTokens = stats.totalReusedTokens
    self.hitRate = stats.hitRate
    self.tokenReuseRate = stats.tokenReuseRate
    self.cachedTokens = stats.cachedTokenCount
    self.checkpointCount = stats.checkpointCount
    self.checkpointBytes = stats.checkpointBytes
    self.radixNodeCount = stats.radixNodeCount
    self.radixRAMBytes = stats.radixRAMBytes
    self.diskEntryCount = stats.diskEntryCount
    self.diskBytes = stats.diskBytes
  }
}

public struct RequestTelemetryRecord: Sendable, Codable, Equatable {
  public let timestampEpochSec: Int
  public let model: String
  public let promptTokens: Int
  public let cachedPromptTokens: Int
  public let completionTokens: Int
  public let ttftMs: Double
  public let prefillTokensPerSec: Double
  public let decodeTokensPerSec: Double
  public let finishReason: String

  enum CodingKeys: String, CodingKey {
    case timestampEpochSec = "timestamp_epoch_sec"
    case model
    case promptTokens = "prompt_tokens"
    case cachedPromptTokens = "cached_prompt_tokens"
    case completionTokens = "completion_tokens"
    case ttftMs = "ttft_ms"
    case prefillTokensPerSec = "prefill_tokens_per_sec"
    case decodeTokensPerSec = "decode_tokens_per_sec"
    case finishReason = "finish_reason"
  }

  public init(
    timestampEpochSec: Int = Int(Date().timeIntervalSince1970),
    model: String,
    promptTokens: Int,
    cachedPromptTokens: Int = 0,
    completionTokens: Int,
    ttftMs: Double,
    prefillTokensPerSec: Double,
    decodeTokensPerSec: Double,
    finishReason: String
  ) {
    self.timestampEpochSec = timestampEpochSec
    self.model = model
    self.promptTokens = promptTokens
    self.cachedPromptTokens = cachedPromptTokens
    self.completionTokens = completionTokens
    self.ttftMs = ttftMs
    self.prefillTokensPerSec = prefillTokensPerSec
    self.decodeTokensPerSec = decodeTokensPerSec
    self.finishReason = finishReason
  }

  public init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    self.timestampEpochSec = try c.decode(Int.self, forKey: .timestampEpochSec)
    self.model = try c.decode(String.self, forKey: .model)
    self.promptTokens = try c.decode(Int.self, forKey: .promptTokens)
    self.cachedPromptTokens = try c.decodeIfPresent(Int.self, forKey: .cachedPromptTokens) ?? 0
    self.completionTokens = try c.decode(Int.self, forKey: .completionTokens)
    self.ttftMs = try c.decode(Double.self, forKey: .ttftMs)
    self.prefillTokensPerSec = try c.decode(Double.self, forKey: .prefillTokensPerSec)
    self.decodeTokensPerSec = try c.decode(Double.self, forKey: .decodeTokensPerSec)
    self.finishReason = try c.decode(String.self, forKey: .finishReason)
  }
}

public struct ServerMetricsSnapshot: Sendable, Codable, Equatable {
  public let model: String
  public let backend: String
  public let kernelTier: String
  public let vramBytes: UInt64
  public let hostRSSBytes: UInt64?
  public let kvPrecision: String
  public let lastKVCacheBytes: UInt64
  public let totalRequests: Int
  public let totalPromptTokens: Int
  public let totalCompletionTokens: Int
  public let lastTTFTMs: Double
  public let lastPrefillTokensPerSec: Double
  public let lastDecodeTokensPerSec: Double
  public let isGenerating: Bool
  public let currentPhase: String
  public let liveDecodeTokensPerSec: Double
  public let activePromptTokens: Int
  public let activeGeneratedTokens: Int
  public let peakDecodeTokensPerSec: Double
  public let offload: ServerOffloadMetrics?
  public let sparse: ServerSparseMetrics?
  public let promptCache: ServerPromptCacheMetrics?
  public let recentRequests: [RequestTelemetryRecord]

  enum CodingKeys: String, CodingKey {
    case model
    case backend
    case kernelTier = "kernel_tier"
    case vramBytes = "vram_bytes"
    case hostRSSBytes = "host_rss_bytes"
    case kvPrecision = "kv_precision"
    case lastKVCacheBytes = "last_kv_cache_bytes"
    case totalRequests = "total_requests"
    case totalPromptTokens = "total_prompt_tokens"
    case totalCompletionTokens = "total_completion_tokens"
    case lastTTFTMs = "last_ttft_ms"
    case lastPrefillTokensPerSec = "last_prefill_tokens_per_sec"
    case lastDecodeTokensPerSec = "last_decode_tokens_per_sec"
    case isGenerating = "is_generating"
    case currentPhase = "current_phase"
    case liveDecodeTokensPerSec = "live_decode_tokens_per_sec"
    case activePromptTokens = "active_prompt_tokens"
    case activeGeneratedTokens = "active_generated_tokens"
    case peakDecodeTokensPerSec = "peak_decode_tokens_per_sec"
    case offload
    case sparse
    case promptCache = "prompt_cache"
    case recentRequests = "recent_requests"
  }

  public init(
    model: String,
    backend: String,
    kernelTier: String = "baseline_compute",
    vramBytes: UInt64 = 0,
    hostRSSBytes: UInt64? = nil,
    kvPrecision: String = "f32",
    lastKVCacheBytes: UInt64 = 0,
    totalRequests: Int = 0,
    totalPromptTokens: Int = 0,
    totalCompletionTokens: Int = 0,
    lastTTFTMs: Double = 0,
    lastPrefillTokensPerSec: Double = 0,
    lastDecodeTokensPerSec: Double = 0,
    isGenerating: Bool = false,
    currentPhase: String = "idle",
    liveDecodeTokensPerSec: Double = 0,
    activePromptTokens: Int = 0,
    activeGeneratedTokens: Int = 0,
    peakDecodeTokensPerSec: Double = 0,
    offload: ServerOffloadMetrics? = nil,
    sparse: ServerSparseMetrics? = nil,
    promptCache: ServerPromptCacheMetrics? = nil,
    recentRequests: [RequestTelemetryRecord] = []
  ) {
    self.model = model
    self.backend = backend
    self.kernelTier = kernelTier
    self.vramBytes = vramBytes
    self.hostRSSBytes = hostRSSBytes
    self.kvPrecision = kvPrecision
    self.lastKVCacheBytes = lastKVCacheBytes
    self.totalRequests = totalRequests
    self.totalPromptTokens = totalPromptTokens
    self.totalCompletionTokens = totalCompletionTokens
    self.lastTTFTMs = lastTTFTMs
    self.lastPrefillTokensPerSec = lastPrefillTokensPerSec
    self.lastDecodeTokensPerSec = lastDecodeTokensPerSec
    self.isGenerating = isGenerating
    self.currentPhase = currentPhase
    self.liveDecodeTokensPerSec = liveDecodeTokensPerSec
    self.activePromptTokens = activePromptTokens
    self.activeGeneratedTokens = activeGeneratedTokens
    self.peakDecodeTokensPerSec = peakDecodeTokensPerSec
    self.offload = offload
    self.sparse = sparse
    self.promptCache = promptCache
    self.recentRequests = recentRequests
  }
}

// MARK: - リアルタイムモニター時系列ポイント & スナップショット

public struct MonitorSamplePoint: Sendable, Codable, Equatable {
  public let gpus: [GPUHardwareMetrics]
  public let cpuFallbacksPerSecond: Double?
  public let timestampEpochSec: Int
  public let phase: String
  public let decodeTokensPerSec: Double
  public let prefillTokensPerSec: Double
  public let gpuUtilPercent: Double?
  public let gpuTempC: Double?
  public let gpuPowerWatts: Double?
  public let vramUsedMiB: Double?
  public let cpuUsagePercent: Double?
  public let ramUsedGiB: Double?
  public let rssGiB: Double?
  public let cacheHitRatePercent: Double?
  public let dmaMBPerSec: Double

  enum CodingKeys: String, CodingKey {
    case timestampEpochSec = "t"
    case phase
    case decodeTokensPerSec = "decode_tps"
    case prefillTokensPerSec = "prefill_tps"
    case gpuUtilPercent = "gpu_util"
    case gpus
    case cpuFallbacksPerSecond = "cpu_fallbacks_per_sec"
    case gpuTempC = "gpu_temp"
    case gpuPowerWatts = "gpu_power"
    case vramUsedMiB = "vram_used_mib"
    case cpuUsagePercent = "cpu_util"
    case ramUsedGiB = "ram_used_gib"
    case rssGiB = "rss_gib"
    case cacheHitRatePercent = "cache_hit_pct"
    case dmaMBPerSec = "dma_mb_s"
  }

  public init(
    timestampEpochSec: Int,
    phase: String,
    decodeTokensPerSec: Double,
    prefillTokensPerSec: Double,
    gpuUtilPercent: Double?,
    gpuTempC: Double?,
    gpuPowerWatts: Double?,
    vramUsedMiB: Double?,
    cpuUsagePercent: Double?,
    ramUsedGiB: Double?,
    rssGiB: Double?,
    cacheHitRatePercent: Double?,
    dmaMBPerSec: Double,
    gpus: [GPUHardwareMetrics] = [],
    cpuFallbacksPerSecond: Double? = nil
  ) {
    self.gpus = gpus
    self.cpuFallbacksPerSecond = cpuFallbacksPerSecond
    self.timestampEpochSec = timestampEpochSec
    self.phase = phase
    self.decodeTokensPerSec = decodeTokensPerSec
    self.prefillTokensPerSec = prefillTokensPerSec
    self.gpuUtilPercent = gpuUtilPercent
    self.gpuTempC = gpuTempC
    self.gpuPowerWatts = gpuPowerWatts
    self.vramUsedMiB = vramUsedMiB
    self.cpuUsagePercent = cpuUsagePercent
    self.ramUsedGiB = ramUsedGiB
    self.rssGiB = rssGiB
    self.cacheHitRatePercent = cacheHitRatePercent
    self.dmaMBPerSec = dmaMBPerSec
  }
}

public struct MonitorDashboardSnapshot: Sendable, Codable, Equatable {
  public let metrics: ServerMetricsSnapshot
  public let hardware: SystemHardwareSnapshot
  public let dmaMBPerSec: Double
  public let history: [MonitorSamplePoint]

  enum CodingKeys: String, CodingKey {
    case metrics
    case hardware
    case dmaMBPerSec = "dma_mb_per_sec"
    case history
  }

  public init(
    metrics: ServerMetricsSnapshot,
    hardware: SystemHardwareSnapshot,
    dmaMBPerSec: Double,
    history: [MonitorSamplePoint]
  ) {
    self.metrics = metrics
    self.hardware = hardware
    self.dmaMBPerSec = dmaMBPerSec
    self.history = history
  }
}

// 直近 120 サンプル（約 2 分間）の時系列履歴と PCIe DMA 瞬時帯域を保持するスレッドセーフリングバッファ。
public final class MonitorHistoryRecorder: Sendable {
  private struct State: Sendable {
    var points: [MonitorSamplePoint] = []
    var lastUptime: TimeInterval = 0
    var lastDMABytes: UInt64 = 0
    var lastDMAMBPerSec: Double = 0
    var lastFallbacks: UInt64?
    var lastModel: String?
  }

  public let maxPoints: Int
  private let state = LockedBox(State())

  static func fallbackRate(previous: UInt64?, current: UInt64?, elapsed: Double) -> Double? {
    guard let previous, let current, current >= previous, elapsed > 0 else { return nil }
    return Double(current - previous) / elapsed
  }

  public init(maxPoints: Int = 120) {
    self.maxPoints = max(10, maxPoints)
  }

  public func clear() {
    state.withLock { s in
      s.points.removeAll(keepingCapacity: true)
      s.lastFallbacks = nil
      s.lastDMAMBPerSec = 0
    }
  }

  public func record(
    metrics: ServerMetricsSnapshot,
    hardware: SystemHardwareSnapshot
  ) -> MonitorDashboardSnapshot {
    let now = ProcessInfo.processInfo.systemUptime
    let epoch = Int(Date().timeIntervalSince1970)
    let currDMABytes = metrics.offload?.bytesTransferredToVRAM ?? 0

    let (dmaMBs, snapshotHistory): (Double, [MonitorSamplePoint]) = state.withLock { s in
      let dt = s.lastUptime > 0 ? (now - s.lastUptime) : 0
      var dmaMBs = s.lastDMAMBPerSec
      if dt >= 0.2 {
        if currDMABytes >= s.lastDMABytes {
          let deltaMB = Double(currDMABytes - s.lastDMABytes) / (1024.0 * 1024.0)
          dmaMBs = deltaMB / dt
        } else {
          dmaMBs = 0
        }
        s.lastDMAMBPerSec = dmaMBs
        s.lastDMABytes = currDMABytes
      } else if s.lastUptime == 0 {
        s.lastDMABytes = currDMABytes
        dmaMBs = 0
      }

      let shouldAppend = s.points.isEmpty || dt >= 0.75
      if shouldAppend {
        let count = metrics.offload?.cpuFallbacks
        let rate = Self.fallbackRate(
          previous: s.lastModel == metrics.model ? s.lastFallbacks : nil,
          current: count,
          elapsed: dt
        )
        s.lastFallbacks = count
        s.lastModel = metrics.model
        s.lastUptime = now
        let activeDecodeTPS =
          metrics.isGenerating
          ? metrics.liveDecodeTokensPerSec
          : metrics.lastDecodeTokensPerSec
        let point = MonitorSamplePoint(
          timestampEpochSec: epoch,
          phase: metrics.currentPhase,
          decodeTokensPerSec: activeDecodeTPS,
          prefillTokensPerSec: metrics.lastPrefillTokensPerSec,
          gpuUtilPercent: hardware.gpu?.utilizationPercent,
          gpuTempC: hardware.gpu?.temperatureC,
          gpuPowerWatts: hardware.gpu?.powerWatts,
          vramUsedMiB: hardware.gpu?.vramUsedBytes.map {
            Double($0) / (1024.0 * 1024.0)
          },
          cpuUsagePercent: hardware.cpuUsagePercent,
          ramUsedGiB: hardware.ramUsedBytes.map {
            Double($0) / (1024.0 * 1024.0 * 1024.0)
          },
          rssGiB: hardware.processRSSBytes.map {
            Double($0) / (1024.0 * 1024.0 * 1024.0)
          },
          cacheHitRatePercent: metrics.offload.map { $0.hitRate * 100.0 },
          dmaMBPerSec: dmaMBs,
          gpus: hardware.gpus,
          cpuFallbacksPerSecond: rate
        )
        s.points.append(point)
        if s.points.count > maxPoints {
          s.points.removeFirst(s.points.count - maxPoints)
        }
      }
      return (dmaMBs, s.points)
    }

    return MonitorDashboardSnapshot(
      metrics: metrics,
      hardware: hardware,
      dmaMBPerSec: dmaMBs,
      history: snapshotHistory
    )
  }
}
