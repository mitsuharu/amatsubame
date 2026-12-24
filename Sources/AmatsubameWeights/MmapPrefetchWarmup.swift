import Dispatch
import Foundation

/// モデルロード後にバックグラウンドで実行される mmap ページキャッシュ先行ウォームアップの制御ハンドル。
/// モデル破棄（アンロード）時に `deinit` から自動キャンセルされ、進行中チャンク完了まで安全に `WeightStore` を保持する。
public final class MmapPrefetchHandle: @unchecked Sendable {
  private let lock = NSLock()
  private var cancelled = false
  private var completedBytes = 0
  private let group = DispatchGroup()

  public init() {}

  public var isCancelled: Bool {
    lock.lock()
    defer { lock.unlock() }
    return cancelled
  }

  public var prefetchedBytes: Int {
    lock.lock()
    defer { lock.unlock() }
    return completedBytes
  }

  public func cancel() {
    lock.lock()
    cancelled = true
    lock.unlock()
  }

  public func waitForCompletion() {
    group.wait()
  }

  fileprivate func enter() {
    group.enter()
  }

  fileprivate func finish(bytes: Int) {
    lock.lock()
    completedBytes = bytes
    lock.unlock()
    group.leave()
  }

  deinit {
    cancel()
  }
}

/// 単 GPU ハイブリッドオフロード時の初回コールド実行（ソフト／ハードページフォルト遅延）を抑えるため、
/// ロード直後にオフロード対象層の MoE Expert テンソルのみを OS ページキャッシュへ非同期先読みする。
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
    maxBytes: Int? = nil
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

    let handle = MmapPrefetchHandle()
    handle.enter()
    // クロージャ内で store を強参照保持することで、先読み中に MappedFile が解放されるのを防ぐ。
    DispatchQueue.global(qos: .utility).async {
      let bytes = store.prefetchTensors(names, maxBytes: effectiveCap) {
        handle.isCancelled
      }
      handle.finish(bytes: bytes)
    }
    return handle
  }
}
