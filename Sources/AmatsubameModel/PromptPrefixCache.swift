import AmatsubameBackend

import AmatsubameCore

// プレフィックス再利用（Prompt Caching）の検索結果。
import Foundation

// Prompt Caching の累計ヒット統計とメモリ・ディスク占有量。

// 複数セッション・複数ブランチの共通トークン列を圧縮保持する Radix Tree ノード。

// Qwen4 ハイブリッドモデル（Full Attention KV + 30 層 GatedDeltaNet SSM + Layer 1 PLE）向けの
// マルチセッション Radix Tree + ディスク永続プレフィックスキャッシュマネージャ。
//
// 4 階層ルックアップ設計:
// 1. live_exact (0 ms): 同一セッション追記ターンで VRAM 上のライブキャッシュをそのまま再利用。
// 2. checkpoint_rollback (~2 ms): 同一ブランチ内の軽量 GDN+PLE スナップショット＋KV O(1) 切り詰め。
// 3. radix_ram_hit (~8–15 ms): 別セッション・別ブランチへ切り替わっても Radix Tree の RAM フルスナップショット
//    （10 層 KV + IndexerK + 30 層 GDN + PLE）から既存 VRAM バッファへ復元して再利用。
// 4. disk_hit (~30–60 ms): サーバー再起動後や RAM 退避後も `~/.amatsubame/prompt-cache/` の
//    バイナリスナップショット（FNV-1a チェックサム検証付き）から遅延復元して再利用。
public struct PromptCacheLookupResult: Sendable, Equatable {
  public enum Mode: String, Sendable, Equatable, Codable {
    case miss
    case liveExact = "live_exact"
    case checkpointRollback = "checkpoint_rollback"
    case radixRAMHit = "radix_ram_hit"
    case diskHit = "disk_hit"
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
public struct PromptCacheStats: Sendable, Codable, Equatable {
  public var hits: UInt64
  public var misses: UInt64
  public var liveHits: UInt64
  public var checkpointHits: UInt64
  public var radixRAMHits: UInt64
  public var diskHits: UInt64
  public var totalReusedTokens: UInt64
  public var totalPromptTokens: UInt64
  public var cachedTokenCount: Int
  public var checkpointCount: Int
  public var checkpointBytes: UInt64
  public var radixNodeCount: Int
  public var radixRAMBytes: UInt64
  public var diskEntryCount: Int
  public var diskBytes: UInt64

  public init(
    hits: UInt64 = 0,
    misses: UInt64 = 0,
    liveHits: UInt64 = 0,
    checkpointHits: UInt64 = 0,
    radixRAMHits: UInt64 = 0,
    diskHits: UInt64 = 0,
    totalReusedTokens: UInt64 = 0,
    totalPromptTokens: UInt64 = 0,
    cachedTokenCount: Int = 0,
    checkpointCount: Int = 0,
    checkpointBytes: UInt64 = 0,
    radixNodeCount: Int = 0,
    radixRAMBytes: UInt64 = 0,
    diskEntryCount: Int = 0,
    diskBytes: UInt64 = 0
  ) {
    self.hits = hits
    self.misses = misses
    self.liveHits = liveHits
    self.checkpointHits = checkpointHits
    self.radixRAMHits = radixRAMHits
    self.diskHits = diskHits
    self.totalReusedTokens = totalReusedTokens
    self.totalPromptTokens = totalPromptTokens
    self.cachedTokenCount = cachedTokenCount
    self.checkpointCount = checkpointCount
    self.checkpointBytes = checkpointBytes
    self.radixNodeCount = radixNodeCount
    self.radixRAMBytes = radixRAMBytes
    self.diskEntryCount = diskEntryCount
    self.diskBytes = diskBytes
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
  // マルチセッション Radix Tree のホスト RAM 上限（0 で Radix フルスナップショット保持を無効化）。
  public let maxRadixRAMBytes: UInt64
  // ディスク永続キャッシュの保存ディレクトリ（nil でディスク永続化を無効化）。
  public let diskCacheDirectory: URL?
  // ディスク永続キャッシュの最大容量（既定 4 GiB）。
  public let diskCacheMaxBytes: UInt64
  // モデル構成・量子化・KV 精度を識別するフィンガープリント（空なら自動生成またはデフォルト）。
  public let modelFingerprint: String

  public init(
    enabled: Bool = true,
    maxCheckpoints: Int = 8,
    checkpointStride: Int = 512,
    minCheckpointTokens: Int = 16,
    maxRadixRAMBytes: UInt64 = 1024 * 1024 * 1024,
    diskCacheDirectory: URL? = nil,
    diskCacheMaxBytes: UInt64 = 4 * 1024 * 1024 * 1024,
    modelFingerprint: String = ""
  ) {
    self.enabled = enabled
    self.maxCheckpoints = max(0, maxCheckpoints)
    self.checkpointStride = max(0, checkpointStride)
    self.minCheckpointTokens = max(1, minCheckpointTokens)
    self.maxRadixRAMBytes = maxRadixRAMBytes
    self.diskCacheDirectory = diskCacheDirectory
    self.diskCacheMaxBytes = diskCacheMaxBytes
    self.modelFingerprint = modelFingerprint
  }

  public func withModelFingerprint(_ fingerprint: String) -> Qwen4PromptCacheConfig {
    Qwen4PromptCacheConfig(
      enabled: enabled,
      maxCheckpoints: maxCheckpoints,
      checkpointStride: checkpointStride,
      minCheckpointTokens: minCheckpointTokens,
      maxRadixRAMBytes: maxRadixRAMBytes,
      diskCacheDirectory: diskCacheDirectory,
      diskCacheMaxBytes: diskCacheMaxBytes,
      modelFingerprint: fingerprint
    )
  }
}
private final class RadixPrefixNode {
  var edgeTokens: [Int]
  var children: [Int: RadixPrefixNode] = [:]
  weak var parent: RadixPrefixNode?
  var tokenDepth: Int
  var fullSnapshot: Qwen4FullPrefixSnapshot?
  var diskKey: String?
  var isPinned: Bool = false
  var lastAccessSeq: UInt64 = 0

  init(edgeTokens: [Int], tokenDepth: Int, parent: RadixPrefixNode? = nil) {
    self.edgeTokens = edgeTokens
    self.tokenDepth = tokenDepth
    self.parent = parent
  }

  var hasStoredState: Bool {
    fullSnapshot != nil || diskKey != nil
  }

  var ramBytes: UInt64 {
    UInt64(fullSnapshot?.estimatedBytes ?? 0)
  }
}
public final class Qwen4PromptCache: @unchecked Sendable {
  public let config: Qwen4PromptCacheConfig

  private let lock = NSLock()
  private var activeCache: Qwen4Cache?
  private var activeTokens: [Int] = []
  private var checkpoints: [PromptPrefixCheckpoint] = []
  private var cachedKVPrecision: KVStoragePrecision?
  private var cachedKVPageSize: Int?
  private var statistics = PromptCacheStats()

  // マルチセッション Radix Tree 状態（すべて lock 保護下）
  private let radixRoot = RadixPrefixNode(edgeTokens: [], tokenDepth: 0)
  private var accessClock: UInt64 = 0
  private var radixRAMBytes: UInt64 = 0
  private let diskStore: PromptCacheDiskStore?
  private let effectiveModelFingerprint: String

  public init(config: Qwen4PromptCacheConfig = Qwen4PromptCacheConfig()) {
    self.config = config
    self.effectiveModelFingerprint =
      config.modelFingerprint.isEmpty ? "default" : config.modelFingerprint
    if config.enabled, let dir = config.diskCacheDirectory, config.diskCacheMaxBytes > 0 {
      self.diskStore = try? PromptCacheDiskStore(
        directoryURL: dir, maxBytes: config.diskCacheMaxBytes)
    } else {
      self.diskStore = nil
    }
    if let diskStore {
      // 起動時は軽量 `index.json` からのみ Radix Tree 骨格を復元（重い `.kvsnap` はヒット時に遅延ロード）。
      let entries = diskStore.entries(for: effectiveModelFingerprint)
      lock.lock()
      for entry in entries where !entry.tokenIds.isEmpty {
        let node = insertPathLocked(tokens: entry.tokenIds)
        node.diskKey = entry.diskKey
        node.isPinned = node.isPinned || entry.isPinned
        accessClock &+= 1
        node.lastAccessSeq = accessClock
      }
      refreshRadixStatsLocked()
      lock.unlock()
    }
  }

  public func stats() -> PromptCacheStats {
    lock.lock()
    defer { lock.unlock() }
    refreshRadixStatsLocked()
    return statistics
  }

  public func flushDiskWrites() {
    diskStore?.flushPendingWrites()
  }

  public func invalidate(clearDisk: Bool = false) {
    lock.lock()
    activeCache = nil
    activeTokens.removeAll(keepingCapacity: false)
    checkpoints.removeAll(keepingCapacity: false)
    cachedKVPrecision = nil
    cachedKVPageSize = nil
    radixRoot.children.removeAll(keepingCapacity: false)
    radixRAMBytes = 0
    statistics.cachedTokenCount = 0
    statistics.checkpointCount = 0
    statistics.checkpointBytes = 0
    statistics.radixNodeCount = 0
    statistics.radixRAMBytes = 0
    if clearDisk {
      statistics.diskEntryCount = 0
      statistics.diskBytes = 0
    }
    lock.unlock()
    if clearDisk {
      diskStore?.clear(modelFingerprint: effectiveModelFingerprint)
    }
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

    // 次トークンロジットを得るため最低 1 トークンは必ずフォワードへ残す。
    let maxReusable = max(0, promptTokens.count - 1)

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

    // Radix Tree からも最長一致する RAM / Disk ノード候補を事前探索する。
    let radixCandidate:
      (node: RadixPrefixNode, ramSnapshot: Qwen4FullPrefixSnapshot?, diskKey: String?)?
    if maxReusable > 0, let matched = longestMatchLocked(tokens: promptTokens, limit: maxReusable) {
      accessClock &+= 1
      matched.lastAccessSeq = accessClock
      radixCandidate = (matched, matched.fullSnapshot, matched.diskKey)
    } else {
      radixCandidate = nil
    }
    lock.unlock()

    // 1. 最優先: 同一セッションの VRAM ライブ完全一致（0 ms）
    var bestActiveCP: PromptPrefixCheckpoint? = nil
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

      if commonLen > 0 {
        bestActiveCP = takenCheckpoints.last(where: { $0.tokenCount <= commonLen })
      }

      // 2. 同一ブランチ内チェックポイント復元と Radix Tree ヒットの最長一致を比較し、
      //    より長いプレフィックスを再利用できる方を選択する（同長なら高速な同一ブランチを優先）。
      let activeCPLen = bestActiveCP?.tokenCount ?? 0
      let radixLen = radixCandidate?.node.tokenDepth ?? 0
      if let best = bestActiveCP, activeCPLen >= radixLen {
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

    // 3. マルチセッション Radix Tree RAM ヒット / ディスク永続キャッシュヒット
    if let candidate = radixCandidate, candidate.node.tokenDepth > 0 {
      let restoreStart = ProcessInfo.processInfo.systemUptime
      var loadedSnapshot: Qwen4FullPrefixSnapshot? = candidate.ramSnapshot
      var wasDiskHit = false

      if let ramSnap = loadedSnapshot, ramSnap.kvPrecision != kvPrecision {
        loadedSnapshot = nil
      }
      if loadedSnapshot == nil, let key = candidate.diskKey, let diskStore {
        if let fromDisk = diskStore.load(diskKey: key), fromDisk.kvPrecision == kvPrecision {
          loadedSnapshot = fromDisk
          wasDiskHit = true
          // ディスクから復元したスナップショットを RAM 予算内へ昇格させる。
          lock.lock()
          promoteSnapshotToRAMLocked(node: candidate.node, snapshot: fromDisk)
          lock.unlock()
        } else {
          // 破損・不整合エントリを Radix ノードから切り離す。
          lock.lock()
          if candidate.node.diskKey == key {
            candidate.node.diskKey = nil
            pruneDeadAncestorsLocked(from: candidate.node)
          }
          refreshRadixStatsLocked()
          lock.unlock()
        }
      }

      if let fullSnap = loadedSnapshot {
        // 既存 VRAM バッファがあれば再利用し、なければ新規確保してフル復元する。
        var targetCache: Qwen4Cache
        if let reusable = takenCache, precMatches {
          targetCache = reusable
        } else {
          targetCache = model.makeCache(kvPrecision: kvPrecision, kvPageSize: kvPageSize)
        }
        try targetCache.restoreFromFullSnapshot(fullSnap)
        let restoreMs = max(0, (ProcessInfo.processInfo.systemUptime - restoreStart) * 1000.0)
        let restoredCP = PromptPrefixCheckpoint(
          tokenCount: fullSnap.tokenCount,
          snapshot: fullSnap.stepState,
          isPinned: candidate.node.isPinned
        )

        lock.lock()
        statistics.hits += 1
        if wasDiskHit {
          statistics.diskHits += 1
        } else {
          statistics.radixRAMHits += 1
        }
        statistics.totalReusedTokens += UInt64(fullSnap.tokenCount)
        statistics.totalPromptTokens += UInt64(promptTokens.count)
        refreshRadixStatsLocked()
        lock.unlock()
        return (
          targetCache,
          PromptCacheLookupResult(
            mode: wasDiskHit ? .diskHit : .radixRAMHit,
            reusedTokens: fullSnap.tokenCount,
            totalPromptTokens: promptTokens.count,
            restoreMs: restoreMs
          ),
          [restoredCP]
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

  // 推論が正常完了したキャッシュ・処理済みトークン列・採取済みチェックポイントを保存し、
  // マルチセッション Radix Tree（RAM LRU + 非同期ディスク永続化）へ登録する。
  public func commit(
    cache: Qwen4Cache,
    processedTokens: [Int],
    checkpoints newCheckpoints: [PromptPrefixCheckpoint],
    kvPrecision: KVStoragePrecision,
    kvPageSize: Int
  ) {
    guard config.enabled, cache.processedTokens == processedTokens.count else {
      var discarded = cache
      discarded.discardDeferredCheckpoints()
      return
    }

    var mutableCache = cache
    let shouldPersistRadix =
      (config.maxRadixRAMBytes > 0 || diskStore != nil)
      && processedTokens.count >= config.minCheckpointTokens

    var capturedLeafFull: Qwen4FullPrefixSnapshot? = nil
    var deferredMaterialized:
      [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot, isPinned: Bool)] =
        []
    if shouldPersistRadix {
      if let combined = try? mutableCache.captureFullSnapshotAndDeferredCheckpoints(
        kvPrecision: kvPrecision)
      {
        capturedLeafFull = combined.fullSnapshot
        deferredMaterialized = combined.deferredCheckpoints
      } else {
        deferredMaterialized = (try? mutableCache.materializeDeferredCheckpoints()) ?? []
      }
    } else if mutableCache.hasDeferredCheckpoints {
      deferredMaterialized = (try? mutableCache.materializeDeferredCheckpoints()) ?? []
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
    for item in deferredMaterialized
    where item.tokenCount > 0 && item.tokenCount <= processedTokens.count {
      if let existing = merged[item.tokenCount] {
        merged[item.tokenCount] = PromptPrefixCheckpoint(
          tokenCount: item.tokenCount,
          snapshot: item.snapshot,
          isPinned: existing.isPinned || item.isPinned
        )
      } else {
        merged[item.tokenCount] = PromptPrefixCheckpoint(
          tokenCount: item.tokenCount,
          snapshot: item.snapshot,
          isPinned: item.isPinned
        )
      }
    }

    var ordered = merged.values.sorted { $0.tokenCount < $1.tokenCount }
    if config.maxCheckpoints == 0 {
      ordered.removeAll()
    } else {
      while ordered.count > config.maxCheckpoints {
        if let victimIdx = ordered.firstIndex(where: { !$0.isPinned }) {
          ordered.remove(at: victimIdx)
        } else {
          ordered.removeFirst()
        }
      }
    }

    let totalBytes = ordered.reduce(UInt64(0)) { $0 + UInt64($1.snapshot.estimatedBytes) }

    // マルチセッション Radix Tree / ディスクキャッシュが有効な場合は、
    // 一括回収済みの末尾フルスナップショットから pinned / 最新チェックポイントを
    // O(1) KV スライスで分岐ノードとして登録する（追加 GPU ダウンロードなし）。
    var radixEntriesToInsert: [(tokens: [Int], snapshot: Qwen4FullPrefixSnapshot, isPinned: Bool)] =
      []
    if let leafFull = capturedLeafFull {
      // 1. ピン留め（system+tools 終端）ノードを登録（異セッション共有プレフィックスの核）
      for cp in ordered where cp.isPinned && cp.tokenCount < processedTokens.count {
        let prefixTokens = Array(processedTokens[0..<cp.tokenCount])
        let sliced = leafFull.sliced(to: cp.tokenCount, stepState: cp.snapshot)
        radixEntriesToInsert.append((prefixTokens, sliced, true))
      }
      // 2. 生成直前境界（最新未ピン留めチェックポイント）を登録（<think> 省略や途中編集時の再利用用）
      if let lastCP = ordered.last(where: { !$0.isPinned && $0.tokenCount < processedTokens.count })
      {
        let prefixTokens = Array(processedTokens[0..<lastCP.tokenCount])
        let sliced = leafFull.sliced(to: lastCP.tokenCount, stepState: lastCP.snapshot)
        radixEntriesToInsert.append((prefixTokens, sliced, false))
      }
      // 3. ターン完了時点のリーフ状態を登録（別セッションからの復帰でそのまま再開可能）
      radixEntriesToInsert.append((processedTokens, leafFull, false))
    }

    lock.lock()
    activeCache = mutableCache
    activeTokens = processedTokens
    checkpoints = ordered
    cachedKVPrecision = kvPrecision
    cachedKVPageSize = kvPageSize
    statistics.cachedTokenCount = processedTokens.count
    statistics.checkpointCount = ordered.count
    statistics.checkpointBytes = totalBytes

    for item in radixEntriesToInsert {
      let node = insertPathLocked(tokens: item.tokens)
      node.isPinned = node.isPinned || item.isPinned
      accessClock &+= 1
      node.lastAccessSeq = accessClock

      if config.maxRadixRAMBytes > 0 {
        promoteSnapshotToRAMLocked(node: node, snapshot: item.snapshot)
      }
      if let diskStore {
        let key = PromptCacheDiskStore.makeDiskKey(
          modelFingerprint: effectiveModelFingerprint, tokenIds: item.tokens)
        let alreadyOnDisk = (node.diskKey == key && diskStore.contains(diskKey: key))
        node.diskKey = key
        if !alreadyOnDisk {
          diskStore.saveAsync(
            diskKey: key,
            modelFingerprint: effectiveModelFingerprint,
            tokenIds: item.tokens,
            snapshot: item.snapshot,
            isPinned: node.isPinned
          )
        }
      }
    }
    refreshRadixStatsLocked()
    lock.unlock()
  }

  // MARK: - 圧縮 Radix Tree 内部操作（呼び出し時は常に lock 保持）

  private func insertPathLocked(tokens: [Int]) -> RadixPrefixNode {
    var current = radixRoot
    var idx = 0
    while idx < tokens.count {
      let firstTok = tokens[idx]
      guard let child = current.children[firstTok] else {
        let created = RadixPrefixNode(
          edgeTokens: Array(tokens[idx...]),
          tokenDepth: tokens.count,
          parent: current
        )
        current.children[firstTok] = created
        return created
      }

      let edge = child.edgeTokens
      let maxCmp = min(edge.count, tokens.count - idx)
      var matched = 0
      while matched < maxCmp && edge[matched] == tokens[idx + matched] {
        matched += 1
      }

      if matched == edge.count {
        current = child
        idx += matched
        continue
      }

      // エッジ途中で分岐するため中間ノードを挿入して圧縮木を維持する。
      let splitNode = RadixPrefixNode(
        edgeTokens: Array(edge[0..<matched]),
        tokenDepth: current.tokenDepth + matched,
        parent: current
      )
      child.edgeTokens = Array(edge[matched...])
      child.parent = splitNode
      splitNode.children[child.edgeTokens[0]] = child
      current.children[firstTok] = splitNode

      if idx + matched == tokens.count {
        return splitNode
      }
      let leaf = RadixPrefixNode(
        edgeTokens: Array(tokens[(idx + matched)...]),
        tokenDepth: tokens.count,
        parent: splitNode
      )
      splitNode.children[leaf.edgeTokens[0]] = leaf
      return leaf
    }
    return current
  }

  private func longestMatchLocked(tokens: [Int], limit: Int) -> RadixPrefixNode? {
    var current = radixRoot
    var idx = 0
    var best: RadixPrefixNode? = nil

    while idx < limit {
      guard let child = current.children[tokens[idx]] else { break }
      let edge = child.edgeTokens
      if idx + edge.count > limit {
        // このエッジの終端は limit を超えるため、ノードに到達できない。
        break
      }
      var allMatch = true
      for j in 0..<edge.count {
        if edge[j] != tokens[idx + j] {
          allMatch = false
          break
        }
      }
      guard allMatch else { break }
      current = child
      idx += edge.count
      if current.hasStoredState {
        best = current
      }
    }
    return best
  }

  private func promoteSnapshotToRAMLocked(
    node: RadixPrefixNode,
    snapshot: Qwen4FullPrefixSnapshot
  ) {
    let newBytes = UInt64(snapshot.estimatedBytes)
    guard config.maxRadixRAMBytes > 0, newBytes <= config.maxRadixRAMBytes else { return }

    let oldBytes = node.ramBytes
    radixRAMBytes = radixRAMBytes >= oldBytes ? radixRAMBytes - oldBytes : 0
    node.fullSnapshot = snapshot
    radixRAMBytes += newBytes

    if radixRAMBytes > config.maxRadixRAMBytes {
      var ramNodes: [RadixPrefixNode] = []
      collectStoredNodesLocked(from: radixRoot, into: &ramNodes)
      let candidates =
        ramNodes
        .filter { $0 !== node && $0.fullSnapshot != nil }
        .sorted { lhs, rhs in
          if lhs.isPinned != rhs.isPinned { return !lhs.isPinned }
          return lhs.lastAccessSeq < rhs.lastAccessSeq
        }
      for victim in candidates {
        guard radixRAMBytes > config.maxRadixRAMBytes else { break }
        let freed = victim.ramBytes
        victim.fullSnapshot = nil
        radixRAMBytes = radixRAMBytes >= freed ? radixRAMBytes - freed : 0
        // diskKey が残っていればディスク参照ノードとして木に残留させ、無ければ剪定する。
        if !victim.hasStoredState {
          pruneDeadAncestorsLocked(from: victim)
        }
      }
    }
  }

  private func pruneDeadAncestorsLocked(from start: RadixPrefixNode) {
    var node: RadixPrefixNode? = start
    while let cur = node, let parent = cur.parent {
      if cur.hasStoredState { break }
      if cur.children.isEmpty {
        if let firstTok = cur.edgeTokens.first {
          parent.children.removeValue(forKey: firstTok)
        }
        cur.parent = nil
        node = parent
      } else if cur.children.count == 1, let onlyChild = cur.children.values.first {
        // 子が 1 つだけの空の中間ノードを再圧縮する。
        onlyChild.edgeTokens = cur.edgeTokens + onlyChild.edgeTokens
        onlyChild.parent = parent
        if let firstTok = cur.edgeTokens.first {
          parent.children[firstTok] = onlyChild
        }
        cur.parent = nil
        break
      } else {
        break
      }
    }
  }

  private func collectStoredNodesLocked(
    from node: RadixPrefixNode,
    into out: inout [RadixPrefixNode]
  ) {
    if node.hasStoredState {
      out.append(node)
    }
    for child in node.children.values {
      collectStoredNodesLocked(from: child, into: &out)
    }
  }

  private func refreshRadixStatsLocked() {
    var storedNodes: [RadixPrefixNode] = []
    collectStoredNodesLocked(from: radixRoot, into: &storedNodes)
    statistics.radixNodeCount = storedNodes.count
    statistics.radixRAMBytes = radixRAMBytes
    if let diskStore {
      let s = diskStore.summary(for: effectiveModelFingerprint)
      statistics.diskEntryCount = s.count
      statistics.diskBytes = s.bytes
    } else {
      statistics.diskEntryCount = 0
      statistics.diskBytes = 0
    }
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
