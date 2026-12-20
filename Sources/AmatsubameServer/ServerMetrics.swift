import AmatsubameBackend
import AmatsubameModel
import Foundation

// Web GUI や運用監視クライアント向けに GET /api/metrics で返すリアルタイム推論メトリクス。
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
  public let lastDecodeTokensPerSec: Double
  public let offload: ServerOffloadMetrics?
  public let sparse: ServerSparseMetrics?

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
    case lastDecodeTokensPerSec = "last_decode_tokens_per_sec"
    case offload
    case sparse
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
    lastDecodeTokensPerSec: Double = 0,
    offload: ServerOffloadMetrics? = nil,
    sparse: ServerSparseMetrics? = nil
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
    self.lastDecodeTokensPerSec = lastDecodeTokensPerSec
    self.offload = offload
    self.sparse = sparse
  }
}
