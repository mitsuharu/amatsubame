import Foundation

// MoE エキスパート向け VRAM スラブの O(1) スレッドセーフ LRU キャッシュ。
// 実行中・DMA 転送中のスラブにはピン参照カウントを付与して退避を防ぎ、
// 同一エキスパートへの同時ミスは singleflight（NSCondition 待機）で 1 回の転送に合流させる。
public final class ExpertLRUCache: @unchecked Sendable {
  public enum AcquireDecision: Sendable, Equatable {
    // すでに VRAM スラブ上に常駐しておりピン留め済み。呼び出し側は使用後に unpin が必須。
    case hit(slabIndex: Int)
    // 新規スラブを確保して loading 状態でピン留め済み。
    // 呼び出し側はデータ転送後に finishLoad（失敗時は abortLoad）を呼び、使用後に unpin する。
    case missNeedsLoad(slabIndex: Int, evictedKey: ExpertKey?)
    // VRAM スラブを消費せずホスト CPU で実行するフォールバック判定（unpin 不要）。
    case cpuFallback
  }

  private enum SlotState {
    case empty
    case loading
    case ready
  }

  private struct Slot {
    var key: ExpertKey?
    var state: SlotState = .empty
    var pinCount: Int = 0
    var prev: Int = -1
    var next: Int = -1
    var inList: Bool = false
  }

  public let capacity: Int

  private let condition = NSCondition()
  private var slots: [Slot]
  private var freeSlots: [Int]
  private var keyToSlot: [ExpertKey: Int] = [:]
  private var mruHead: Int = -1
  private var lruTail: Int = -1

  private var cacheHits: UInt64 = 0
  private var cacheMisses: UInt64 = 0
  private var evictions: UInt64 = 0
  private var cpuFallbacks: UInt64 = 0
  private var bytesTransferredToVRAM: UInt64 = 0

  public init(capacity: Int) throws {
    guard capacity >= 0 else {
      throw OffloadError.invalidConfiguration(reason: "ExpertLRUCache capacity must be >= 0.")
    }
    self.capacity = capacity
    self.slots = Array(repeating: Slot(), count: capacity)
    self.freeSlots = Array((0..<capacity).reversed())
  }

  // エキスパートの VRAM スラブを要求する。
  // 同一キーが他スレッドで DMA ロード中の場合は完了まで待機し、重複転送を防ぐ。
  public func acquire(
    key: ExpertKey,
    allocateOnMiss: Bool = true,
    allowCPUFallback: Bool = false,
    allowEviction: Bool = true
  ) throws -> AcquireDecision {
    condition.lock()
    defer { condition.unlock() }

    while true {
      if capacity == 0 {
        if allowCPUFallback {
          cpuFallbacks += 1
          return .cpuFallback
        }
        throw OffloadError.noEvictableSlab(requested: key, activePinnedCount: 0, capacity: 0)
      }

      if let existingIdx = keyToSlot[key] {
        switch slots[existingIdx].state {
        case .loading:
          // 他スレッドが同一エキスパートを転送中。転送完了（または中断）の通知を待つ。
          condition.wait()
          continue
        case .ready:
          slots[existingIdx].pinCount += 1
          moveToMRUHead(existingIdx)
          cacheHits += 1
          return .hit(slabIndex: existingIdx)
        case .empty:
          keyToSlot.removeValue(forKey: key)
        }
      }

      if !allocateOnMiss {
        if allowCPUFallback {
          cpuFallbacks += 1
          return .cpuFallback
        }
        throw OffloadError.noEvictableSlab(
          requested: key,
          activePinnedCount: countPinnedSlabsLocked(),
          capacity: capacity
        )
      }

      let targetIdx: Int
      let evictedKey: ExpertKey?
      if let freeIdx = freeSlots.popLast() {
        targetIdx = freeIdx
        evictedKey = nil
      } else if allowEviction, let victim = evictLeastRecentlyUsedLocked() {
        targetIdx = victim.slotIndex
        evictedKey = victim.key
      } else {
        if allowCPUFallback {
          cpuFallbacks += 1
          return .cpuFallback
        }
        throw OffloadError.noEvictableSlab(
          requested: key,
          activePinnedCount: countPinnedSlabsLocked(),
          capacity: capacity
        )
      }

      slots[targetIdx].key = key
      slots[targetIdx].state = .loading
      slots[targetIdx].pinCount = 1
      keyToSlot[key] = targetIdx
      insertAtMRUHead(targetIdx)
      cacheMisses += 1
      return .missNeedsLoad(slabIndex: targetIdx, evictedKey: evictedKey)
    }
  }

  // DMA 転送完了を通知し、待機中の同一キー要求者を一斉に起床させる。
  public func finishLoad(key: ExpertKey, slabIndex: Int, bytesTransferred: UInt64) {
    condition.lock()
    defer { condition.unlock() }

    guard slabIndex >= 0, slabIndex < capacity,
      slots[slabIndex].key == key,
      slots[slabIndex].state == .loading
    else {
      return
    }
    slots[slabIndex].state = .ready
    bytesTransferredToVRAM += bytesTransferred
    condition.broadcast()
  }

  // DMA 転送に失敗したスラブを安全に解放し、待機スレッドが再試行できるようにする。
  public func abortLoad(key: ExpertKey, slabIndex: Int) {
    condition.lock()
    defer { condition.unlock() }

    guard slabIndex >= 0, slabIndex < capacity,
      slots[slabIndex].key == key,
      slots[slabIndex].state == .loading
    else {
      return
    }
    keyToSlot.removeValue(forKey: key)
    removeFromList(slabIndex)
    slots[slabIndex] = Slot()
    freeSlots.append(slabIndex)
    condition.broadcast()
  }

  // 演算が完了したエキスパートのピン参照カウントを減らす。
  public func unpin(key: ExpertKey) throws {
    condition.lock()
    defer { condition.unlock() }

    guard let idx = keyToSlot[key], slots[idx].pinCount > 0 else {
      throw OffloadError.unbalancedRelease(key: key)
    }
    slots[idx].pinCount -= 1
  }

  // ピン留めされていない全スラブを退避し、解放したスラブ数を返す。
  public func evictAllUnpinned() -> Int {
    condition.lock()
    defer { condition.unlock() }

    var evictedCount = 0
    for idx in 0..<capacity {
      if slots[idx].state == .ready, slots[idx].pinCount == 0, let key = slots[idx].key {
        keyToSlot.removeValue(forKey: key)
        removeFromList(idx)
        slots[idx] = Slot()
        freeSlots.append(idx)
        evictedCount += 1
        evictions += 1
      }
    }
    return evictedCount
  }

  public func contains(_ key: ExpertKey) -> Bool {
    condition.lock()
    defer { condition.unlock() }
    guard let idx = keyToSlot[key] else { return false }
    return slots[idx].state == .ready
  }

  // テスト・デバッグ用: MRU（先頭）から LRU（末尾）の順で現在のキー一覧を返す。
  public func lruOrderKeys() -> [ExpertKey] {
    condition.lock()
    defer { condition.unlock() }

    var result: [ExpertKey] = []
    result.reserveCapacity(keyToSlot.count)
    var cur = mruHead
    while cur != -1 {
      if let key = slots[cur].key {
        result.append(key)
      }
      cur = slots[cur].next
    }
    return result
  }

  public func stats() -> OffloadStats {
    condition.lock()
    defer { condition.unlock() }

    return OffloadStats(
      cacheHits: cacheHits,
      cacheMisses: cacheMisses,
      evictions: evictions,
      cpuFallbacks: cpuFallbacks,
      bytesTransferredToVRAM: bytesTransferredToVRAM,
      currentResidentSlabs: keyToSlot.count,
      currentPinnedSlabs: countPinnedSlabsLocked(),
      slabCapacity: capacity
    )
  }

  // MARK: - 内部双方向リンクリスト操作（ロック保持下で呼び出すこと）

  private func countPinnedSlabsLocked() -> Int {
    var count = 0
    for idx in 0..<capacity where slots[idx].pinCount > 0 {
      count += 1
    }
    return count
  }

  private func evictLeastRecentlyUsedLocked() -> (slotIndex: Int, key: ExpertKey)? {
    var cur = lruTail
    while cur != -1 {
      if slots[cur].state == .ready, slots[cur].pinCount == 0, let victimKey = slots[cur].key {
        keyToSlot.removeValue(forKey: victimKey)
        removeFromList(cur)
        slots[cur] = Slot()
        evictions += 1
        return (cur, victimKey)
      }
      cur = slots[cur].prev
    }
    return nil
  }

  private func removeFromList(_ idx: Int) {
    guard slots[idx].inList else { return }
    let prev = slots[idx].prev
    let next = slots[idx].next
    if prev != -1 {
      slots[prev].next = next
    } else {
      mruHead = next
    }
    if next != -1 {
      slots[next].prev = prev
    } else {
      lruTail = prev
    }
    slots[idx].prev = -1
    slots[idx].next = -1
    slots[idx].inList = false
  }

  private func insertAtMRUHead(_ idx: Int) {
    slots[idx].prev = -1
    slots[idx].next = mruHead
    if mruHead != -1 {
      slots[mruHead].prev = idx
    } else {
      lruTail = idx
    }
    mruHead = idx
    slots[idx].inList = true
  }

  private func moveToMRUHead(_ idx: Int) {
    if idx == mruHead && slots[idx].inList {
      return
    }
    removeFromList(idx)
    insertAtMRUHead(idx)
  }
}
