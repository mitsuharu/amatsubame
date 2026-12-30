import Foundation

#if os(Windows)
  import WinSDK
#elseif os(Linux)
  import Glibc
#elseif canImport(os)
  import os
#endif

// 高頻度推論クリティカルパス（queueLock / bufferLock / パイプライン辞書）向けのネイティブ軽量ロック。
// Windows 環境の Foundation.NSLock に比べて無競合時の取得・解放オーバーヘッドを大幅に削減する。
internal final class VulkanFastLock: @unchecked Sendable {
  #if os(Windows)
    private var storage: UnsafeMutablePointer<SRWLOCK>
  #elseif os(Linux)
    private var storage: UnsafeMutablePointer<pthread_mutex_t>
  #elseif canImport(os)
    private var storage: UnsafeMutablePointer<os_unfair_lock>
  #else
    private let fallback = NSLock()
  #endif

  init() {
    #if os(Windows)
      storage = .allocate(capacity: 1)
      storage.initialize(to: SRWLOCK())
      InitializeSRWLock(storage)
    #elseif os(Linux)
      storage = .allocate(capacity: 1)
      storage.initialize(to: pthread_mutex_t())
      pthread_mutex_init(storage, nil)
    #elseif canImport(os)
      storage = .allocate(capacity: 1)
      storage.initialize(to: os_unfair_lock())
    #endif
  }

  deinit {
    #if os(Windows)
      storage.deinitialize(count: 1)
      storage.deallocate()
    #elseif os(Linux)
      pthread_mutex_destroy(storage)
      storage.deinitialize(count: 1)
      storage.deallocate()
    #elseif canImport(os)
      storage.deinitialize(count: 1)
      storage.deallocate()
    #endif
  }

  @inline(__always)
  func lock() {
    #if os(Windows)
      AcquireSRWLockExclusive(storage)
    #elseif os(Linux)
      pthread_mutex_lock(storage)
    #elseif canImport(os)
      os_unfair_lock_lock(storage)
    #else
      fallback.lock()
    #endif
  }

  @inline(__always)
  func unlock() {
    #if os(Windows)
      ReleaseSRWLockExclusive(storage)
    #elseif os(Linux)
      pthread_mutex_unlock(storage)
    #elseif canImport(os)
      os_unfair_lock_unlock(storage)
    #else
      fallback.unlock()
    #endif
  }

  @inline(__always)
  func withLock<T>(_ body: () throws -> T) rethrows -> T {
    lock()
    defer { unlock() }
    return try body()
  }
}

// 非ゼロ UInt（VkBuffer ハンドル）専用のオープンアドレス高速ハッシュ集合。
// 毎ディスパッチ数千回発生する Set<UInt> の SipHash 計算を 1 回のフィボナッチ乗算ハッシュへ置き換える。
internal struct FastUIntSet {
  private var table: [UInt]
  private var mask: Int
  private var shift: Int
  private(set) var count: Int = 0

  init(initialCapacity: Int = 256) {
    var cap = 16
    while cap < initialCapacity {
      cap <<= 1
    }
    self.table = [UInt](repeating: 0, count: cap)
    self.mask = cap - 1
    self.shift = UInt.bitWidth - cap.trailingZeroBitCount
  }

  @inline(__always)
  private func slotIndex(for key: UInt) -> Int {
    #if arch(x86_64) || arch(arm64)
      let mixed = key &* 0x9E37_79B9_7F4A_7C15
    #else
      let mixed = key &* 0x9E37_79B9
    #endif
    return Int(truncatingIfNeeded: mixed >> shift) & mask
  }

  @inline(__always)
  func contains(_ key: UInt) -> Bool {
    guard key != 0, count > 0 else { return false }
    var idx = slotIndex(for: key)
    while true {
      let entry = table[idx]
      if entry == key { return true }
      if entry == 0 { return false }
      idx = (idx + 1) & mask
    }
  }

  @inline(__always)
  mutating func insert(_ key: UInt) {
    guard key != 0 else { return }
    if (count + 1) * 2 > table.count {
      grow()
    }
    var idx = slotIndex(for: key)
    while true {
      let entry = table[idx]
      if entry == key { return }
      if entry == 0 {
        table[idx] = key
        count += 1
        return
      }
      idx = (idx + 1) & mask
    }
  }

  mutating func removeAll(keepingCapacity: Bool = true) {
    guard count > 0 else { return }
    table.withUnsafeMutableBufferPointer { buf in
      buf.initialize(repeating: 0)
    }
    count = 0
  }

  private mutating func grow() {
    let oldTable = table
    let newCap = oldTable.count << 1
    table = [UInt](repeating: 0, count: newCap)
    mask = newCap - 1
    shift = UInt.bitWidth - newCap.trailingZeroBitCount
    count = 0
    for key in oldTable where key != 0 {
      var idx = slotIndex(for: key)
      while table[idx] != 0 {
        idx = (idx + 1) & mask
      }
      table[idx] = key
      count += 1
    }
  }
}

// 世代番号付きスロット配列による O(1) バッファハンドル解決テーブル。
// Dictionary<UInt64, BufferAllocation> の SipHash・バケット探索を配列添字 1 回へ置き換えつつ、
// 解放済み・不正ハンドルを世代番号不一致で確実に検出する。
internal struct AllocationSlotTable<Value> {
  private struct Slot {
    var generation: UInt32
    var value: Value?
  }

  private var slots: [Slot] = []
  private var freeIndices: [Int] = []

  init(initialCapacity: Int = 256) {
    slots.reserveCapacity(initialCapacity)
    freeIndices.reserveCapacity(initialCapacity)
  }

  @inline(__always)
  mutating func insert(_ value: Value) -> UInt64 {
    if let idx = freeIndices.popLast() {
      let gen = slots[idx].generation
      slots[idx].value = value
      return (UInt64(gen) << 32) | UInt64(UInt32(idx))
    }
    let idx = slots.count
    slots.append(Slot(generation: 1, value: value))
    return (UInt64(1) << 32) | UInt64(UInt32(idx))
  }

  @inline(__always)
  func lookup(_ id: UInt64) -> Value? {
    let idx = Int(id & 0xFFFF_FFFF)
    let gen = UInt32(id >> 32)
    guard idx < slots.count, slots[idx].generation == gen else {
      return nil
    }
    return slots[idx].value
  }

  @inline(__always)
  mutating func remove(_ id: UInt64) -> Value? {
    let idx = Int(id & 0xFFFF_FFFF)
    let gen = UInt32(id >> 32)
    guard idx < slots.count, slots[idx].generation == gen, let value = slots[idx].value else {
      return nil
    }
    slots[idx].value = nil
    let nextGen = gen &+ 1
    slots[idx].generation = (nextGen == 0) ? 1 : nextGen
    freeIndices.append(idx)
    return value
  }

  var allValues: [Value] {
    var result: [Value] = []
    result.reserveCapacity(slots.count - freeIndices.count)
    for slot in slots {
      if let v = slot.value {
        result.append(v)
      }
    }
    return result
  }

  mutating func removeAll() {
    slots.removeAll()
    freeIndices.removeAll()
  }
}
