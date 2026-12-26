import AmatsubameBackend

import AmatsubameCore

import Foundation

// amatsubame bench で計測する推論ベンチマーク設定。
#if os(Windows)
  import WinSDK
#endif

// TTFT・Prefill/Decode tok/s・RSS・オフロード統計を単調クロック（systemUptime）で計測する。
public struct BenchmarkConfig: Sendable, Equatable {
  public let promptTokens: [Int]
  public let decodeTokens: Int
  public let warmupRuns: Int
  public let kvPrecision: KVStoragePrecision
  public let kvPageSize: Int
  public let speculative: Bool
  public let draftTokens: Int
  public let adaptiveDraft: Bool

  public init(
    promptTokens: [Int],
    decodeTokens: Int = 16,
    warmupRuns: Int = 1,
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16,
    speculative: Bool = false,
    draftTokens: Int = 3,
    adaptiveDraft: Bool = false
  ) {
    self.promptTokens = promptTokens
    self.decodeTokens = max(1, decodeTokens)
    self.warmupRuns = max(0, warmupRuns)
    self.kvPrecision = kvPrecision
    self.kvPageSize = max(1, kvPageSize)
    self.speculative = speculative
    self.draftTokens = max(1, draftTokens)
    self.adaptiveDraft = adaptiveDraft
  }
}
public struct BenchmarkSpeculativeSummary: Sendable, Codable, Equatable {
  public let drafterName: String
  public let verifySteps: Int
  public let draftedTokens: Int
  public let acceptedTokens: Int
  public let acceptanceRate: Double
  public let tokensPerVerifyStep: Double

  public init(from metrics: SpeculativeMetrics) {
    self.drafterName = metrics.drafterName
    self.verifySteps = metrics.verifySteps
    self.draftedTokens = metrics.draftedTokens
    self.acceptedTokens = metrics.acceptedTokens
    self.acceptanceRate = metrics.acceptanceRate
    self.tokensPerVerifyStep = metrics.tokensPerVerifyStep
  }
}
public struct BenchmarkOffloadSummary: Sendable, Codable, Equatable {
  public let cacheHits: UInt64
  public let cacheMisses: UInt64
  public let evictions: UInt64
  public let cpuFallbacks: UInt64
  public let hitRate: Double
  public let bytesTransferredToVRAM: UInt64
  public let slabCapacity: Int

  public init(from stats: OffloadStats) {
    self.cacheHits = stats.cacheHits
    self.cacheMisses = stats.cacheMisses
    self.evictions = stats.evictions
    self.cpuFallbacks = stats.cpuFallbacks
    self.hitRate = stats.hitRate
    self.bytesTransferredToVRAM = stats.bytesTransferredToVRAM
    self.slabCapacity = stats.slabCapacity
  }
}
public struct BenchmarkReport: Sendable, Codable, Equatable {
  public let deviceName: String
  public let maxKernelTier: String
  public let vramBytes: UInt64
  public let subgroupSize: UInt32
  public let cooperativeMatrix16Enabled: Bool
  public let cooperativeMatrixTiles: [String]
  public let supportsIntDotProduct: Bool
  public let promptTokenCount: Int
  public let decodeTokenCount: Int
  public let loadDurationMs: Double
  public let ttftMs: Double
  public let prefillTokensPerSec: Double
  public let decodeDurationMs: Double
  public let decodeTokensPerSec: Double
  public let msPerDecodeToken: Double
  public let hostRSSBytes: UInt64?
  public let kvPrecision: String
  public let kvCacheBytes: UInt64
  public let offload: BenchmarkOffloadSummary?
  public let speculative: BenchmarkSpeculativeSummary?
  public let generatedTokens: [Int]

  public func formatHumanReadable() -> String {
    var lines: [String] = []
    lines.append("Amatsubame Benchmark Report:")
    let coopState = cooperativeMatrix16Enabled ? "on" : "off"
    let tilesDesc =
      cooperativeMatrixTiles.isEmpty
      ? "" : " [\(cooperativeMatrixTiles.joined(separator: ","))]"
    let dp4aState = supportsIntDotProduct ? "on" : "off"
    lines.append(
      "  device: \(deviceName) (tier: \(maxKernelTier), vram: \(formatMiB(vramBytes)) MiB, "
        + "subgroup: \(subgroupSize), coopmat16: \(coopState)\(tilesDesc), dp4a: \(dp4aState))"
    )
    lines.append("  prompt_tokens: \(promptTokenCount), decode_tokens: \(decodeTokenCount)")
    lines.append("  load_ms: \(formatFixed2(loadDurationMs))")
    lines.append(
      "  ttft_ms (prefill): \(formatFixed2(ttftMs)) "
        + "(\(formatFixed2(prefillTokensPerSec)) tok/s)"
    )
    lines.append(
      "  decode: \(formatFixed2(decodeDurationMs)) ms "
        + "(\(formatFixed2(decodeTokensPerSec)) tok/s, \(formatFixed2(msPerDecodeToken)) ms/tok)"
    )
    if let rss = hostRSSBytes {
      lines.append("  host_rss: \(formatMiB(rss)) MiB")
    }
    lines.append("  kv_cache: precision=\(kvPrecision), active=\(formatMiB(kvCacheBytes)) MiB")
    if let offload {
      let pct = formatFixed2(offload.hitRate * 100.0)
      let xferMiB = formatMiB(offload.bytesTransferredToVRAM)
      lines.append(
        "  offload: slabs=\(offload.slabCapacity), hits=\(offload.cacheHits), "
          + "misses=\(offload.cacheMisses), evictions=\(offload.evictions), "
          + "cpu_fallbacks=\(offload.cpuFallbacks), hit_rate=\(pct)%, dma=\(xferMiB) MiB"
      )
    }
    if let speculative {
      let accPct = formatFixed2(speculative.acceptanceRate * 100.0)
      lines.append(
        "  speculative: drafter=\(speculative.drafterName), "
          + "accepted=\(speculative.acceptedTokens)/\(speculative.draftedTokens) (\(accPct)%), "
          + "verify_steps=\(speculative.verifySteps), "
          + "tok/step=\(formatFixed2(speculative.tokensPerVerifyStep))"
      )
    }
    lines.append("  generated_tokens: \(generatedTokens)")
    return lines.joined(separator: "\n")
  }

  private func formatFixed2(_ value: Double) -> String {
    let scaled = Int((value * 100.0).rounded())
    let whole = scaled / 100
    let frac = abs(scaled % 100)
    let fracText = frac < 10 ? "0\(frac)" : "\(frac)"
    return "\(whole).\(fracText)"
  }

  private func formatMiB(_ bytes: UInt64) -> String {
    formatFixed2(Double(bytes) / (1024.0 * 1024.0))
  }
}
public enum ModelBenchmark {
  public static func run(
    model: Qwen4Model,
    config: BenchmarkConfig,
    loadDurationMs: Double = 0,
    offloadManager: OffloadManager? = nil
  ) throws -> BenchmarkReport {
    guard !config.promptTokens.isEmpty else {
      throw ModelError.invalidSamplingParameter("Benchmark promptTokens must not be empty.")
    }

    // ウォームアップ（Prefill + Decode 双方の SPIR-V パイプライン生成・キャッシュ初期化を本計測から分離）
    for _ in 0..<config.warmupRuns {
      var warmupCache: Qwen4Cache? = model.makeCache(
        kvPrecision: config.kvPrecision,
        kvPageSize: config.kvPageSize
      )
      _ = try model.forwardLastTokenGreedy(inputIds: config.promptTokens, cache: &warmupCache)
      _ = try model.forwardLastTokenGreedy(inputIds: [config.promptTokens[0]], cache: &warmupCache)
    }

    var cache: Qwen4Cache?
    var generated: [Int] = []
    var speculativeSummary: BenchmarkSpeculativeSummary?
    let ttftMs: Double
    let decodeMs: Double
    let remainingDecode = max(0, config.decodeTokens - 1)

    if config.speculative {
      let prefillStart = BackendProfileCounters.seconds
      var firstTokenTime: Double?
      let result = try model.generateSpeculative(
        promptTokens: config.promptTokens,
        maxNewTokens: config.decodeTokens,
        parameters: .greedy,
        speculativeConfig: SpeculativeConfig(
          draftTokens: config.draftTokens,
          adaptiveDraft: config.adaptiveDraft
        ),
        kvPrecision: config.kvPrecision,
        kvPageSize: config.kvPageSize,
        finalCache: &cache,
        onToken: { _ in
          if firstTokenTime == nil {
            firstTokenTime = BackendProfileCounters.seconds
          }
        }
      )
      let endTime = BackendProfileCounters.seconds
      let pivot = firstTokenTime ?? endTime
      ttftMs = max(0, (pivot - prefillStart) * 1000.0)
      decodeMs = max(0, (endTime - pivot) * 1000.0)
      generated = result.tokens
      speculativeSummary = BenchmarkSpeculativeSummary(from: result.metrics)
    } else {
      cache = model.makeCache(
        kvPrecision: config.kvPrecision,
        kvPageSize: config.kvPageSize
      )
      generated.reserveCapacity(config.decodeTokens)

      // 1. Prefill（TTFT）計測（最終トークン位置の Greedy argmax を GPU 上で完結させる）
      let prefillStart = BackendProfileCounters.seconds
      var currentToken = try model.forwardLastTokenGreedy(
        inputIds: config.promptTokens,
        cache: &cache
      )
      ttftMs = max(0, (BackendProfileCounters.seconds - prefillStart) * 1000.0)
      generated.append(currentToken)

      // 2. Decode ループ計測（残りの decodeTokens - 1 トークン）
      let decodeStart = BackendProfileCounters.seconds
      for _ in 0..<remainingDecode {
        currentToken = try model.forwardLastTokenGreedy(inputIds: [currentToken], cache: &cache)
        generated.append(currentToken)
      }
      decodeMs = max(0, (BackendProfileCounters.seconds - decodeStart) * 1000.0)
    }

    let prefillTPS = ttftMs > 0 ? (Double(config.promptTokens.count) / (ttftMs / 1000.0)) : 0
    let decodeTPS =
      (remainingDecode > 0 && decodeMs > 0)
      ? (Double(remainingDecode) / (decodeMs / 1000.0))
      : 0
    let msPerTok = remainingDecode > 0 ? (decodeMs / Double(remainingDecode)) : 0

    let caps = model.backend.capabilities
    let tierString: String
    switch caps.maxKernelTier {
    case .baselineCompute: tierString = "baseline_compute"
    case .cooperativeMatrix: tierString = "cooperative_matrix"
    case .nativeFP8: tierString = "native_fp8"
    case .nativeFP4: tierString = "native_fp4"
    }

    return BenchmarkReport(
      deviceName: caps.deviceName,
      maxKernelTier: tierString,
      vramBytes: caps.vramBytes,
      subgroupSize: caps.subgroupSize,
      cooperativeMatrix16Enabled: caps.cooperativeMatrixTile16Enabled,
      cooperativeMatrixTiles: caps.cooperativeMatrixTiles,
      supportsIntDotProduct: caps.supportsIntDotProduct,
      promptTokenCount: config.promptTokens.count,
      decodeTokenCount: config.decodeTokens,
      loadDurationMs: loadDurationMs,
      ttftMs: ttftMs,
      prefillTokensPerSec: prefillTPS,
      decodeDurationMs: decodeMs,
      decodeTokensPerSec: decodeTPS,
      msPerDecodeToken: msPerTok,
      hostRSSBytes: readHostRSSBytes(),
      kvPrecision: config.kvPrecision.rawValue,
      kvCacheBytes: UInt64(cache?.totalKVCacheBytes ?? 0),
      offload: offloadManager.map { BenchmarkOffloadSummary(from: $0.stats()) },
      speculative: speculativeSummary,
      generatedTokens: generated
    )
  }

  // 現在プロセスの常駐メモリ（Linux: /proc/self/status VmRSS、Windows: K32GetProcessMemoryInfo WorkingSetSize）を取得する。
  public static func readHostRSSBytes() -> UInt64? {
    #if os(Linux)
      guard let status = try? String(contentsOfFile: "/proc/self/status", encoding: .utf8) else {
        return nil
      }
      for line in status.split(separator: "\n") where line.hasPrefix("VmRSS:") {
        let parts = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
        if parts.count >= 2, let kb = UInt64(parts[1]) {
          return kb * 1024
        }
      }
      return nil
    #elseif os(Windows)
      var counters = PROCESS_MEMORY_COUNTERS()
      counters.cb = DWORD(MemoryLayout<PROCESS_MEMORY_COUNTERS>.size)
      guard
        K32GetProcessMemoryInfo(
          GetCurrentProcess(),
          &counters,
          counters.cb
        )
      else {
        return nil
      }
      return UInt64(counters.WorkingSetSize)
    #else
      return nil
    #endif
  }
}
