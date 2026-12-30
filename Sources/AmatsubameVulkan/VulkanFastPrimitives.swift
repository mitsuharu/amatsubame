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

// パイプライン名（ASCII/UTF-8 識別子）向けのオープンアドレス高速ハッシュマップ。
// 毎ディスパッチ 1,000 回以上発生する Dictionary<String, ...> の Unicode 正規化＋SipHash を
// 連続 UTF-8 バイト列の 64-bit FNV-1a ハッシュ＋memcmp 比較へ置き換え、全パイプライン参照を高速化する。
internal struct FastASCIIStringMap<Value> {
  private struct Slot {
    var hash: UInt64
    var keyOffset: Int32
    var keyLength: Int32
    var value: Value?
  }

  private var slots: [Slot]
  private var keyArena: ContiguousArray<UInt8> = []
  private var mask: Int
  private(set) var count: Int = 0

  init(initialCapacity: Int = 256) {
    var cap = 16
    while cap < initialCapacity {
      cap <<= 1
    }
    self.slots = [Slot](
      repeating: Slot(hash: 0, keyOffset: 0, keyLength: -1, value: nil), count: cap)
    self.mask = cap - 1
    self.keyArena.reserveCapacity(cap * 28)
  }

  @inline(__always)
  private static func fnv1aHash(_ buf: UnsafeBufferPointer<UInt8>) -> UInt64 {
    var h: UInt64 = 0xCBF2_9CE4_8422_2325
    for byte in buf {
      h ^= UInt64(byte)
      h &*= 0x0000_0100_0000_01B3
    }
    return h
  }

  @inline(__always)
  private func keysEqual(offset: Int, length: Int, _ query: UnsafeBufferPointer<UInt8>) -> Bool {
    keyArena.withUnsafeBufferPointer { arena in
      guard let aBase = arena.baseAddress, let qBase = query.baseAddress else {
        return length == 0
      }
      return memcmp(aBase + offset, qBase, length) == 0
    }
  }

  @inline(__always)
  func lookup(_ key: String) -> Value? {
    guard count > 0 else { return nil }
    if let result = key.utf8.withContiguousStorageIfAvailable({ buf -> Value? in
      lookupBytes(buf)
    }) {
      return result
    }
    let bytes = Array(key.utf8)
    return bytes.withUnsafeBufferPointer { lookupBytes($0) }
  }

  @inline(__always)
  private func lookupBytes(_ buf: UnsafeBufferPointer<UInt8>) -> Value? {
    let h = Self.fnv1aHash(buf)
    let len = Int32(buf.count)
    var idx = Int(truncatingIfNeeded: h) & mask
    while true {
      let slot = slots[idx]
      if slot.keyLength < 0 {
        return nil
      }
      if slot.hash == h && slot.keyLength == len
        && keysEqual(offset: Int(slot.keyOffset), length: buf.count, buf)
      {
        return slot.value
      }
      idx = (idx + 1) & mask
    }
  }

  mutating func insert(_ value: Value, forKey key: String) {
    if (count + 1) * 2 > slots.count {
      grow()
    }
    let inserted = key.utf8.withContiguousStorageIfAvailable { buf -> Bool in
      insertBytes(value, buf)
      return true
    }
    if inserted == nil {
      let bytes = Array(key.utf8)
      bytes.withUnsafeBufferPointer { insertBytes(value, $0) }
    }
  }

  private mutating func insertBytes(_ value: Value, _ buf: UnsafeBufferPointer<UInt8>) {
    let h = Self.fnv1aHash(buf)
    let len = Int32(buf.count)
    var idx = Int(truncatingIfNeeded: h) & mask
    while true {
      let existingLen = slots[idx].keyLength
      if existingLen < 0 {
        let offset = Int32(keyArena.count)
        keyArena.append(contentsOf: buf)
        slots[idx] = Slot(hash: h, keyOffset: offset, keyLength: len, value: value)
        count += 1
        return
      }
      if slots[idx].hash == h && existingLen == len
        && keysEqual(offset: Int(slots[idx].keyOffset), length: buf.count, buf)
      {
        slots[idx].value = value
        return
      }
      idx = (idx + 1) & mask
    }
  }

  mutating func removeAll() {
    for i in 0..<slots.count {
      slots[i] = Slot(hash: 0, keyOffset: 0, keyLength: -1, value: nil)
    }
    keyArena.removeAll(keepingCapacity: true)
    count = 0
  }

  private mutating func grow() {
    let oldSlots = slots
    let newCap = oldSlots.count << 1
    slots = [Slot](
      repeating: Slot(hash: 0, keyOffset: 0, keyLength: -1, value: nil), count: newCap)
    mask = newCap - 1
    for slot in oldSlots where slot.keyLength >= 0 {
      var idx = Int(truncatingIfNeeded: slot.hash) & mask
      while slots[idx].keyLength >= 0 {
        idx = (idx + 1) & mask
      }
      slots[idx] = slot
    }
  }
}
