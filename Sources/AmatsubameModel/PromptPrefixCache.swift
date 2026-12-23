import AmatsubameBackend
import AmatsubameCore
import Foundation

// プレフィックス再利用（Prompt Caching）の検索結果。
public struct PromptCacheLookupResult: Sendable, Equatable {
  public enum Mode: String, Sendable, Equatable, Codable {
    case miss
    case liveExact = "live_exact"
    case checkpointRollback = "checkpoint_rollback"
  }

  public let mode: Mode
  public let reusedTokens: Int
  public let totalPromptTokens: Int
  public let restoreMs: Double

  public init(
    mode: Mode,
    reusedTokens: Int,
    totalPromptTokens: Int,
    restoreMs: Double = 0
  ) {
    self.mode = mode
    self.reusedTokens = reusedTokens
    self.totalPromptTokens = totalPromptTokens
    self.restoreMs = restoreMs
  }
}

// Prompt Caching の累計ヒット統計とメモリ占有量。
public struct PromptCacheStats: Sendable, Codable, Equatable {
  public var hits: UInt64
  public var misses: UInt64
  public var liveHits: UInt64
  public var checkpointHits: UInt64
  public var totalReusedTokens: UInt64
  public var totalPromptTokens: UInt64
  public var cachedTokenCount: Int
  public var checkpointCount: Int
  public var checkpointBytes: UInt64

  public init(
    hits: UInt64 = 0,
    misses: UInt64 = 0,
    liveHits: UInt64 = 0,
    checkpointHits: UInt64 = 0,
    totalReusedTokens: UInt64 = 0,
    totalPromptTokens: UInt64 = 0,
    cachedTokenCount: Int = 0,
    checkpointCount: Int = 0,
    checkpointBytes: UInt64 = 0
  ) {
    self.hits = hits
    self.misses = misses
    self.liveHits = liveHits
    self.checkpointHits = checkpointHits
    self.totalReusedTokens = totalReusedTokens
    self.totalPromptTokens = totalPromptTokens
    self.cachedTokenCount = cachedTokenCount
    self.checkpointCount = checkpointCount
    self.checkpointBytes = checkpointBytes
  }

  public var hitRate: Double {
    let total = hits + misses
    guard total > 0 else { return 0 }
    return Double(hits) / Double(total)
  }

  public var tokenReuseRate: Double {
    guard totalPromptTokens > 0 else { return 0 }
    return Double(totalReusedTokens) / Double(totalPromptTokens)
  }
}

public struct PromptPrefixCheckpoint: Sendable {
  public let tokenCount: Int
  public let snapshot: Qwen4StepStateSnapshot
  public let isPinned: Bool

  public init(tokenCount: Int, snapshot: Qwen4StepStateSnapshot, isPinned: Bool = false) {
    self.tokenCount = tokenCount
    self.snapshot = snapshot
    self.isPinned = isPinned
  }
}

public struct Qwen4PromptCacheConfig: Sendable, Equatable {
  public let enabled: Bool
  public let maxCheckpoints: Int
  public let checkpointStride: Int
  public let minCheckpointTokens: Int

  public init(
    enabled: Bool = true,
    maxCheckpoints: Int = 8,
    checkpointStride: Int = 512,
    minCheckpointTokens: Int = 16
  ) {
    self.enabled = enabled
    self.maxCheckpoints = max(0, maxCheckpoints)
    self.checkpointStride = max(0, checkpointStride)
    self.minCheckpointTokens = max(1, minCheckpointTokens)
  }
}

// Qwen4 ハイブリッドモデル（Full Attention KV + 30 層 GatedDeltaNet SSM + Layer 1 PLE）向けの
// プレフィックスキャッシュマネージャ。
//
// 設計上の核心:
// - Full Attention の KV キャッシュは任意位置へ O(1) で切り詰め（truncate）可能だが、
//   GatedDeltaNet の再帰状態 S と PLE の Conv1D/N-gram 履歴は不可逆で巻き戻せない。
// - そこで単一のライブ `Qwen4Cache` を VRAM 上に保持しつつ（追加 VRAM ゼロ）、
//   system+tools 終端・生成プロンプト直前・一定間隔（既定 512 tok）のチェックポイントだけを
//   ホスト RAM（35B 実モデルで 1 点あたり約 63 MiB）へスナップショット保存する。
// - 同一会話の追記ターンではライブキャッシュが 0 ms でそのままヒットし、
//   `<think>` 省略や別セッションの同一 system+tools でもチェックポイント復元（数 ms）+
//   KV O(1) 切り詰めで共通プレフィックスをビット一致レベルで再利用できる。
public final class Qwen4PromptCache: @unchecked Sendable {
  public let config: Qwen4PromptCacheConfig

  private let lock = NSLock()
  private var activeCache: Qwen4Cache?
  private var activeTokens: [Int] = []
  private var checkpoints: [PromptPrefixCheckpoint] = []
  private var cachedKVPrecision: KVStoragePrecision?
  private var cachedKVPageSize: Int?
  private var statistics = PromptCacheStats()

  public init(config: Qwen4PromptCacheConfig = Qwen4PromptCacheConfig()) {
    self.config = config
  }

  public func stats() -> PromptCacheStats {
    lock.lock()
    defer { lock.unlock() }
    return statistics
  }

  public func invalidate() {
    lock.lock()
    activeCache = nil
    activeTokens.removeAll(keepingCapacity: false)
    checkpoints.removeAll(keepingCapacity: false)
    cachedKVPrecision = nil
    cachedKVPageSize = nil
    statistics.cachedTokenCount = 0
    statistics.checkpointCount = 0
    statistics.checkpointBytes = 0
    lock.unlock()
  }

  // 次リクエストの promptTokens に対して最適なプレフィックス状態を用意して所有権を貸し出す。
  // 推論途中で例外が発生しても壊れたキャッシュが残らないよう、取得時点で内部保持を nil にする。
  public func prepare(
    promptTokens: [Int],
    model: Qwen4Model,
    kvPrecision: KVStoragePrecision,
    kvPageSize: Int
  ) throws -> (
    cache: Qwen4Cache,
    lookup: PromptCacheLookupResult,
    retainedCheckpoints: [PromptPrefixCheckpoint]
  ) {
    guard config.enabled, !promptTokens.isEmpty else {
      let fresh = model.makeCache(kvPrecision: kvPrecision, kvPageSize: kvPageSize)
      lock.lock()
      statistics.misses += 1
      statistics.totalPromptTokens += UInt64(promptTokens.count)
      lock.unlock()
      return (
        fresh,
        PromptCacheLookupResult(
          mode: .miss,
          reusedTokens: 0,
          totalPromptTokens: promptTokens.count
        ),
        []
      )
    }

    lock.lock()
    let takenCache = activeCache
    let takenTokens = activeTokens
    let takenCheckpoints = checkpoints
    let precMatches = (cachedKVPrecision == kvPrecision && cachedKVPageSize == kvPageSize)
    // 貸出中は未確定状態のためクリアし、正常完了時の commit() でのみ復帰させる。
    activeCache = nil
    activeTokens = []
    checkpoints = []
    statistics.cachedTokenCount = 0
    statistics.checkpointCount = 0
    statistics.checkpointBytes = 0
    lock.unlock()

    // 次トークンロジットを得るため最低 1 トークンは必ずフォワードへ残す。
    let maxReusable = max(0, promptTokens.count - 1)
    if var reusable = takenCache, precMatches, maxReusable > 0, !takenTokens.isEmpty {
      let commonLen = Self.commonPrefixLength(takenTokens, promptTokens, limit: maxReusable)

      if commonLen == takenTokens.count && reusable.processedTokens == takenTokens.count {
        lock.lock()
        statistics.hits += 1
        statistics.liveHits += 1
        statistics.totalReusedTokens += UInt64(commonLen)
        statistics.totalPromptTokens += UInt64(promptTokens.count)
        lock.unlock()
        return (
          reusable,
          PromptCacheLookupResult(
            mode: .liveExact,
            reusedTokens: commonLen,
            totalPromptTokens: promptTokens.count,
            restoreMs: 0
          ),
          takenCheckpoints
        )
      }

      if commonLen > 0,
        let best = takenCheckpoints.last(where: { $0.tokenCount <= commonLen })
      {
        let restoreStart = ProcessInfo.processInfo.systemUptime
        try reusable.rollback(to: best.tokenCount, snapshot: best.snapshot)
        let restoreMs = max(0, (ProcessInfo.processInfo.systemUptime - restoreStart) * 1000.0)
        let kept = takenCheckpoints.filter { $0.tokenCount <= best.tokenCount }

        lock.lock()
        statistics.hits += 1
        statistics.checkpointHits += 1
        statistics.totalReusedTokens += UInt64(best.tokenCount)
        statistics.totalPromptTokens += UInt64(promptTokens.count)
        lock.unlock()
        return (
          reusable,
          PromptCacheLookupResult(
            mode: .checkpointRollback,
            reusedTokens: best.tokenCount,
            totalPromptTokens: promptTokens.count,
            restoreMs: restoreMs
          ),
          kept
        )
      }
    }

    let fresh = model.makeCache(kvPrecision: kvPrecision, kvPageSize: kvPageSize)
    lock.lock()
    statistics.misses += 1
    statistics.totalPromptTokens += UInt64(promptTokens.count)
    lock.unlock()
    return (
      fresh,
      PromptCacheLookupResult(
        mode: .miss,
        reusedTokens: 0,
        totalPromptTokens: promptTokens.count,
        restoreMs: 0
      ),
      []
    )
  }

  // Prefill 区間 (reusedTokens ..< totalPromptTokens) で採取すべきチェックポイント位置を決定する。
  public func planCheckpointTargets(
    reusedTokens: Int,
    totalPromptTokens: Int,
    pinnedBoundary: Int? = nil,
    explicitBoundaries: [Int] = []
  ) -> [Int] {
    guard config.enabled, config.maxCheckpoints > 0, totalPromptTokens > reusedTokens + 1 else {
      return []
    }

    let minPos = max(reusedTokens + 1, config.minCheckpointTokens)
    let maxPos = totalPromptTokens - 1
    guard minPos <= maxPos else { return [] }

    var targets: [Int] = []
    if let pinned = pinnedBoundary, pinned >= minPos, pinned <= maxPos {
      targets.append(pinned)
    }
    for boundary in explicitBoundaries where boundary >= minPos && boundary <= maxPos {
      if !targets.contains(boundary) {
        targets.append(boundary)
      }
    }

    if config.checkpointStride > 0 {
      let halfStride = max(1, config.checkpointStride / 2)
      var pos =
        ((minPos + config.checkpointStride - 1) / config.checkpointStride)
        * config.checkpointStride
      while pos <= maxPos {
        let tooClose = targets.contains { abs($0 - pos) < halfStride }
        if !tooClose {
          targets.append(pos)
        }
        pos += config.checkpointStride
      }
    }

    targets.sort()
    if targets.count > config.maxCheckpoints {
      // 上限超過時は pinned と最新寄りのチェックポイントを優先して残す。
      var reduced: [Int] = []
      if let pinned = pinnedBoundary, targets.contains(pinned) {
        reduced.append(pinned)
      }
      let remainingSlots = config.maxCheckpoints - reduced.count
      let tailCandidates = targets.filter { !reduced.contains($0) }.suffix(remainingSlots)
      reduced.append(contentsOf: tailCandidates)
      reduced.sort()
      targets = reduced
    }
    return targets
  }

  // 推論が正常完了したキャッシュ・処理済みトークン列・採取済みチェックポイントを保存する。
  public func commit(
    cache: Qwen4Cache,
    processedTokens: [Int],
    checkpoints newCheckpoints: [PromptPrefixCheckpoint],
    kvPrecision: KVStoragePrecision,
    kvPageSize: Int
  ) {
    guard config.enabled, cache.processedTokens == processedTokens.count else {
      return
    }

    var merged: [Int: PromptPrefixCheckpoint] = [:]
    for cp in newCheckpoints where cp.tokenCount > 0 && cp.tokenCount <= processedTokens.count {
      if let existing = merged[cp.tokenCount] {
        merged[cp.tokenCount] = PromptPrefixCheckpoint(
          tokenCount: cp.tokenCount,
          snapshot: cp.snapshot,
          isPinned: existing.isPinned || cp.isPinned
        )
      } else {
        merged[cp.tokenCount] = cp
      }
    }

    var ordered = merged.values.sorted { $0.tokenCount < $1.tokenCount }
    if config.maxCheckpoints == 0 {
      ordered.removeAll()
    } else {
      while ordered.count > config.maxCheckpoints {
        // 先頭 system+tools の pinned チェックポイントと最新チェックポイントを残し、
        // 中間の古い未ピン留めチェックポイントから優先的に追い出す。
        if let victimIdx = ordered.firstIndex(where: { !$0.isPinned }) {
          ordered.remove(at: victimIdx)
        } else {
          ordered.removeFirst()
        }
      }
    }

    let totalBytes = ordered.reduce(UInt64(0)) { $0 + UInt64($1.snapshot.estimatedBytes) }

    lock.lock()
    activeCache = cache
    activeTokens = processedTokens
    checkpoints = ordered
    cachedKVPrecision = kvPrecision
    cachedKVPageSize = kvPageSize
    statistics.cachedTokenCount = processedTokens.count
    statistics.checkpointCount = ordered.count
    statistics.checkpointBytes = totalBytes
    lock.unlock()
  }

  private static func commonPrefixLength(_ lhs: [Int], _ rhs: [Int], limit: Int) -> Int {
    let bound = min(min(lhs.count, rhs.count), limit)
    var i = 0
    while i < bound && lhs[i] == rhs[i] {
      i += 1
    }
    return i
  }
}
