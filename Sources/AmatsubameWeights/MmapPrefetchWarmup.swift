import Dispatch
import Foundation

/// モデルロード後にバックグラウンドで実行される mmap ページキャッシュ先行ウォームアップの制御ハンドル。
///
/// - 推論実行中（`beginInference()` 〜 `endInference()`）は `NSCondition` で先読みを一時停止し、
///   完全コールド環境で `madvise(MADV_WILLNEED)` / `PrefetchVirtualMemory` が推論のディスクフォルトと
///   NVMe I/O 競合を起こすのを防ぐ。
/// - ロード直後および推論終了後は `idleGraceSeconds`（既定 250 ms）の連続アイドルを確認してから
///   先読みを開始／再開するため、`bench` / `run` や連続デコードループ中のトークン間隙間でも誤発火しない。
/// - モデル破棄（`deinit`）時に自動キャンセルされ、進行中チャンク完了まで安全に `WeightStore` を保持する。
public final class MmapPrefetchHandle: @unchecked Sendable {
  private let cond = NSCondition()
  private var cancelled = false
  private var activeInferenceCount = 0
  private var lastIdleStart: TimeInterval
  private var completedBytes = 0
  private let idleGraceSeconds: TimeInterval
  private let group = DispatchGroup()

  public init(idleGraceSeconds: TimeInterval = 0.25) {
    self.idleGraceSeconds = max(0, idleGraceSeconds)
    self.lastIdleStart = ProcessInfo.processInfo.systemUptime
  }

  public var isCancelled: Bool {
    cond.lock()
    defer { cond.unlock() }
    return cancelled
  }

  public var isPausedForInference: Bool {
    cond.lock()
    defer { cond.unlock() }
    return activeInferenceCount > 0
  }

  public var prefetchedBytes: Int {
    cond.lock()
    defer { cond.unlock() }
    return completedBytes
  }

  /// 推論フェーズ開始を通知し、バックグラウンド先読みの次チャンク発行を一時停止する（ネスト対応）。
  public func beginInference() {
    cond.lock()
    activeInferenceCount += 1
    cond.unlock()
  }

  /// 推論フェーズ終了を通知する。すべてのネストが終了したらアイドル開始時刻を更新して待機スレッドへ通知する。
  public func endInference() {
    cond.lock()
    if activeInferenceCount > 0 {
      activeInferenceCount -= 1
    }
    if activeInferenceCount == 0 {
      lastIdleStart = ProcessInfo.processInfo.systemUptime
      cond.broadcast()
    }
    cond.unlock()
  }

  /// バックグラウンド先読みを永久キャンセルし、待機中のスレッドを即座に起床させる。
  public func cancel() {
    cond.lock()
    cancelled = true
    cond.broadcast()
    cond.unlock()
  }

  /// 先読みワーカーが次の 16 MiB チャンクを発行する前に呼び出すゲート。
  /// 推論中またはアイドル猶予期間内は `NSCondition` でスリープし、キャンセル時は `false` を返す。
  public func waitUntilReadyToPrefetch() -> Bool {
    cond.lock()
    defer { cond.unlock() }

    while true {
      if cancelled {
        return false
      }
      if activeInferenceCount > 0 {
        cond.wait()
        continue
      }
      if idleGraceSeconds > 0 {
        let elapsed = ProcessInfo.processInfo.systemUptime - lastIdleStart
        let remaining = idleGraceSeconds - elapsed
        if remaining > 0 {
          _ = cond.wait(until: Date(timeIntervalSinceNow: remaining))
          continue
        }
      }
      return true
    }
  }

  public func waitForCompletion() {
    group.wait()
  }

  fileprivate func enter() {
    group.enter()
  }

  fileprivate func finish(bytes: Int) {
    cond.lock()
    completedBytes = bytes
    cond.unlock()
    group.leave()
  }

  deinit {
    cancel()
  }
}

/// 単 GPU ハイブリッドオフロード時の初回コールド実行（ソフト／ハードページフォルト遅延）を抑えるため、
/// ロード直後のアイドル時間にオフロード対象層の MoE Expert テンソルのみを OS ページキャッシュへ非同期先読みする。
public enum MmapPrefetchWarmup {
  /// ホスト物理 RAM の最大 50% を上限とし、小容量 RAM 環境でのスワップ誘発を防ぐ。
  public static func recommendedMaxPrefetchBytes(
    physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
  ) -> Int {
    let half = physicalMemoryBytes / 2
    guard half > 0 else { return 0 }
    return Int(min(half, UInt64(Int.max)))
  }

  /// オフロード対象層（および末尾 MTP）の MoE Expert テンソル名だけを層順に列挙する。
  /// VRAM 常駐済みの前方層や、ランダム参照される 11 GiB の Engram テーブルは対象外とする。
  public static func offloadedMoETensorNames(
    offloadedLayers: Set<Int>,
    mtpLayerCount: Int = 0,
    store: any WeightStore
  ) -> [String] {
    var names: [String] = []
    names.reserveCapacity((offloadedLayers.count + max(0, mtpLayerCount)) * 3)

    func appendExpertGroup(prefix: String) {
      let fused = "\(prefix).gate_up_proj"
      if store.metadata(for: fused) != nil {
        names.append(fused)
      } else {
        let gate = "\(prefix).gate_proj"
        let up = "\(prefix).up_proj"
        if store.metadata(for: gate) != nil { names.append(gate) }
        if store.metadata(for: up) != nil { names.append(up) }
      }
      let down = "\(prefix).down_proj"
      if store.metadata(for: down) != nil {
        names.append(down)
      }
    }

    for layerIdx in offloadedLayers.sorted() {
      appendExpertGroup(prefix: "model.language_model.layers.\(layerIdx).mlp.experts")
    }
    if mtpLayerCount > 0 {
      for mtpIdx in 0..<mtpLayerCount {
        appendExpertGroup(prefix: "mtp.layers.\(mtpIdx).mlp.experts")
      }
    }
    return names
  }

  /// オフロード対象層の MoE Expert 重みを低優先度バックグラウンドキューで先行ウォームアップする。
  /// `AMATSUBAME_DISABLE_MMAP_PREFETCH=1` 設定時は無効化する。
  public static func startOffloadedMoEWarmup(
    store: any WeightStore,
    offloadedLayers: Set<Int>,
    mtpLayerCount: Int = 0,
    maxBytes: Int? = nil,
    idleGraceSeconds: TimeInterval = 0.25,
    initiallyPaused: Bool = false
  ) -> MmapPrefetchHandle? {
    if ProcessInfo.processInfo.environment["AMATSUBAME_DISABLE_MMAP_PREFETCH"] == "1" {
      return nil
    }
    let names = offloadedMoETensorNames(
      offloadedLayers: offloadedLayers,
      mtpLayerCount: mtpLayerCount,
      store: store
    )
    guard !names.isEmpty else { return nil }

    let ramCap = recommendedMaxPrefetchBytes()
    let effectiveCap = maxBytes.map { min($0, ramCap) } ?? ramCap
    guard effectiveCap > 0 else { return nil }

    let handle = MmapPrefetchHandle(idleGraceSeconds: idleGraceSeconds)
    if initiallyPaused {
      handle.beginInference()
    }
    handle.enter()
    // クロージャ内で store を強参照保持することで、先読み中に MappedFile が解放されるのを防ぐ。
    DispatchQueue.global(qos: .utility).async {
      guard handle.waitUntilReadyToPrefetch() else {
        handle.finish(bytes: 0)
        return
      }
      let bytes = store.prefetchTensors(names, maxBytes: effectiveCap) {
        !handle.waitUntilReadyToPrefetch()
      }
      handle.finish(bytes: bytes)
    }
    return handle
  }
}
