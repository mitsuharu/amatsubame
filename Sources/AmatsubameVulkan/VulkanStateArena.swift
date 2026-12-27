import AmatsubameBackend
import AmatsubameCore
import Foundation

#if canImport(CVulkan)
  import CVulkan
#endif

/// `.state` バッファ（GDN 再帰状態・KV キャッシュ・Indexer K・PLE 等）向け VRAM サブアロケータの統計情報。
public struct VulkanStateArenaStats: Sendable, Equatable {
  /// 現在保持している `VkDeviceMemory` スラブ数（再利用待機中の空スラブを含む）。
  public let slabCount: Int
  /// 全スラブの合計確保バイト数。
  public let totalSlabBytes: Int
  /// 現在アクティブ（および状態バッファプールに滞留中）なサブアロケーション数。
  public let liveSuballocations: Int
  /// 現在確保中（サブアロケーション済み）の合計バイト数。
  public let liveBytes: Int
  /// デバイス初期化以降の累計 `vkAllocateMemory` 実行回数（状態アリーナ分）。
  public let vkAllocateMemoryCount: Int
  /// デバイス初期化以降の累計サブアロケーション回数。
  public let totalSuballocationCount: Int
  /// 状態バッファプールからの直接ヒット回数（`vkCreateBuffer` / `vkBindBufferMemory` も省略）。
  public let poolHitCount: Int
  /// 状態バッファプール内に保持中のバイト数。
  public let pooledBufferBytes: Int

  public init(
    slabCount: Int = 0,
    totalSlabBytes: Int = 0,
    liveSuballocations: Int = 0,
    liveBytes: Int = 0,
    vkAllocateMemoryCount: Int = 0,
    totalSuballocationCount: Int = 0,
    poolHitCount: Int = 0,
    pooledBufferBytes: Int = 0
  ) {
    self.slabCount = slabCount
    self.totalSlabBytes = totalSlabBytes
    self.liveSuballocations = liveSuballocations
    self.liveBytes = liveBytes
    self.vkAllocateMemoryCount = vkAllocateMemoryCount
    self.totalSuballocationCount = totalSuballocationCount
    self.poolHitCount = poolHitCount
    self.pooledBufferBytes = pooledBufferBytes
  }
}

/// 単一 VRAM スラブ内の空き区間を管理する、ソート済み・隣接結合（Coalescing）付き Best-Fit フリーリスト。
/// Vulkan API に依存しない純 Swift 実装として切り出し、macOS を含む全プラットフォームで単体検証できる。
public struct StateArenaFreeList: Sendable, Equatable {
  public struct FreeRange: Sendable, Equatable {
    public var offset: UInt64
    public var size: UInt64

    public init(offset: UInt64, size: UInt64) {
      self.offset = offset
      self.size = size
    }
  }

  public let capacity: UInt64
  public private(set) var freeRanges: [FreeRange]
  public private(set) var liveCount: Int = 0
  public private(set) var liveBytes: UInt64 = 0

  public init(capacity: UInt64) {
    self.capacity = capacity
    self.freeRanges = capacity > 0 ? [FreeRange(offset: 0, size: capacity)] : []
  }

  public var isEmpty: Bool { liveCount == 0 }

  public static func alignUp(_ value: UInt64, alignment: UInt64) -> UInt64 {
    let a = max(alignment, 1)
    let rem = value % a
    return rem == 0 ? value : value &+ (a &- rem)
  }

  /// 指定サイズ・アライメントを満たす最小空き区間（Best-Fit）から切り出してオフセットを返す。
  /// 見つからない場合は `nil` を返す。
  public mutating func allocate(size: UInt64, alignment: UInt64) -> UInt64? {
    guard size > 0 else { return nil }
    let effAlign = max(alignment, 1)

    var bestIndex: Int? = nil
    var bestAlignedOffset: UInt64 = 0
    var bestWaste: UInt64 = .max

    for i in 0..<freeRanges.count {
      let range = freeRanges[i]
      let rangeEnd = range.offset &+ range.size
      let aligned = Self.alignUp(range.offset, alignment: effAlign)
      if aligned < range.offset { continue }
      let (allocEnd, overflow) = aligned.addingReportingOverflow(size)
      if overflow || allocEnd > rangeEnd { continue }
      let waste = range.size - size
      if waste < bestWaste {
        bestWaste = waste
        bestIndex = i
        bestAlignedOffset = aligned
        if waste == 0 { break }
      }
    }

    guard let idx = bestIndex else { return nil }
    let range = freeRanges[idx]
    let rangeEnd = range.offset &+ range.size
    let allocEnd = bestAlignedOffset &+ size

    let hasPrefix = bestAlignedOffset > range.offset
    let hasSuffix = allocEnd < rangeEnd

    if hasPrefix && hasSuffix {
      freeRanges[idx] = FreeRange(offset: range.offset, size: bestAlignedOffset - range.offset)
      freeRanges.insert(FreeRange(offset: allocEnd, size: rangeEnd - allocEnd), at: idx + 1)
    } else if hasPrefix {
      freeRanges[idx] = FreeRange(offset: range.offset, size: bestAlignedOffset - range.offset)
    } else if hasSuffix {
      freeRanges[idx] = FreeRange(offset: allocEnd, size: rangeEnd - allocEnd)
    } else {
      freeRanges.remove(at: idx)
    }

    liveCount += 1
    liveBytes &+= size
    return bestAlignedOffset
  }

  /// 切り出した区間 `[offset, offset + size)` を返却し、前後の空き区間と結合する。
  public mutating func free(offset: UInt64, size: UInt64) {
    guard size > 0 else { return }
    let end = offset &+ size

    // ソート順を保つ挿入位置を二分探索で見つける。
    var lo = 0
    var hi = freeRanges.count
    while lo < hi {
      let mid = (lo + hi) >> 1
      if freeRanges[mid].offset < offset {
        lo = mid + 1
      } else {
        hi = mid
      }
    }

    let mergePrev = lo > 0 && (freeRanges[lo - 1].offset &+ freeRanges[lo - 1].size) == offset
    let mergeNext = lo < freeRanges.count && end == freeRanges[lo].offset

    if mergePrev && mergeNext {
      freeRanges[lo - 1].size &+= size &+ freeRanges[lo].size
      freeRanges.remove(at: lo)
    } else if mergePrev {
      freeRanges[lo - 1].size &+= size
    } else if mergeNext {
      freeRanges[lo].offset = offset
      freeRanges[lo].size &+= size
    } else {
      freeRanges.insert(FreeRange(offset: offset, size: size), at: lo)
    }

    if liveCount > 0 { liveCount -= 1 }
    liveBytes = liveBytes >= size ? (liveBytes - size) : 0
  }
}

#if canImport(CVulkan)
  extension VulkanDevice {
    internal struct StateArenaSuballocation {
      let slabID: UInt64
      let offset: UInt64
      let size: UInt64
    }

    internal struct PooledStateBuffer {
      let buffer: VkBuffer
      let memory: VkDeviceMemory
      let allocatedByteCount: Int
      let suballoc: StateArenaSuballocation
    }

    internal struct PooledStateBufferBucket {
      var items: [PooledStateBuffer] = []
      var head: Int = 0
      var isEmpty: Bool { head >= items.count }

      mutating func append(_ item: PooledStateBuffer) {
        items.append(item)
      }

      mutating func popFirst() -> PooledStateBuffer? {
        guard head < items.count else { return nil }
        let item = items[head]
        head += 1
        if head >= items.count {
          items.removeAll(keepingCapacity: true)
          head = 0
        } else if head >= 16 && head * 2 >= items.count {
          items.removeFirst(head)
          head = 0
        }
        return item
      }
    }

    internal final class StateArenaSlab {
      let id: UInt64
      let memory: VkDeviceMemory
      let memoryTypeIndex: UInt32
      var freeList: StateArenaFreeList

      init(id: UInt64, memory: VkDeviceMemory, memoryTypeIndex: UInt32, capacity: UInt64) {
        self.id = id
        self.memory = memory
        self.memoryTypeIndex = memoryTypeIndex
        self.freeList = StateArenaFreeList(capacity: capacity)
      }
    }

    /// 状態バッファサブアロケータの現在の統計情報を返す。
    public func stateArenaStats() -> VulkanStateArenaStats {
      bufferLock.lock()
      defer { bufferLock.unlock() }
      let totalSlabBytes = stateArenaSlabs.reduce(0) { $0 + Int($1.freeList.capacity) }
      let liveSuballocs = stateArenaSlabs.reduce(0) { $0 + $1.freeList.liveCount }
      let liveBytes = stateArenaSlabs.reduce(0) { $0 + Int($1.freeList.liveBytes) }
      return VulkanStateArenaStats(
        slabCount: stateArenaSlabs.count,
        totalSlabBytes: totalSlabBytes,
        liveSuballocations: liveSuballocs,
        liveBytes: liveBytes,
        vkAllocateMemoryCount: stateArenaVkAllocateCount,
        totalSuballocationCount: stateArenaSuballocCount,
        poolHitCount: stateArenaPoolHitCount,
        pooledBufferBytes: statePooledByteCount
      )
    }

    internal var stateSlabSizeBytes: UInt64 {
      // 8 GiB 以上 VRAM GPU では 64 MiB スラブを採用し、2x GPU の片側全初期状態（~35-45 MiB）を
      // 1 回の vkAllocateMemory で、1x 32 GB GPU の全 40 層初期状態（~75 MiB）を 2 回で収める。
      // Lavapipe や小 VRAM 環境では 16 MiB スラブでメモリ消費を抑える。
      capabilities.vramBytes >= 8 * 1024 * 1024 * 1024
        ? 64 * 1024 * 1024
        : 16 * 1024 * 1024
    }

    internal var stateArenaMaxSuballocBytes: Int {
      capabilities.vramBytes >= 8 * 1024 * 1024 * 1024
        ? 16 * 1024 * 1024
        : 8 * 1024 * 1024
    }

    internal var maxStateBufferPoolBytes: Int {
      capabilities.vramBytes >= 8 * 1024 * 1024 * 1024
        ? 128 * 1024 * 1024
        : 32 * 1024 * 1024
    }

    internal func isStateSuballocatable(usage: BufferUsage, allocatedBytes: Int) -> Bool {
      usage.contains(.state)
        && !usage.contains(.staging)
        && !usage.contains(.weights)
        && allocatedBytes <= stateArenaMaxSuballocBytes
    }

    // bufferLock 保持下で呼び出す。
    internal func trySuballocateFromExistingStateSlabsLocked(
      memoryTypeBits: UInt32,
      preferredMemoryTypeIndex: UInt32,
      size: UInt64,
      alignment: UInt64
    ) -> (memory: VkDeviceMemory, suballoc: StateArenaSuballocation)? {
      for slab in stateArenaSlabs {
        guard slab.memoryTypeIndex == preferredMemoryTypeIndex,
          (memoryTypeBits & (1 << slab.memoryTypeIndex)) != 0
        else { continue }
        if let offset = slab.freeList.allocate(size: size, alignment: alignment) {
          stateArenaSuballocCount += 1
          return (
            slab.memory,
            StateArenaSuballocation(slabID: slab.id, offset: offset, size: size)
          )
        }
      }
      return nil
    }

    // bufferLock 保持下で呼び出す。プール内の未使用 .state VkBuffer を全解放し、
    // それぞれのサブアロケーション区間をスラブへ返却・結合して大きな連続領域を取り戻す。
    internal func flushStateBufferPoolLocked() -> (
      buffersToDestroy: [VkBuffer],
      memoriesToFree: [VkDeviceMemory]
    ) {
      var buffersToDestroy: [VkBuffer] = []
      var memoriesToFree: [VkDeviceMemory] = []
      for (_, bucket) in stateFreeBufferPool where bucket.head < bucket.items.count {
        for idx in bucket.head..<bucket.items.count {
          let pooled = bucket.items[idx]
          buffersToDestroy.append(pooled.buffer)
          if let freedMem = releaseStateSuballocationLocked(pooled.suballoc) {
            memoriesToFree.append(freedMem)
          }
        }
      }
      stateFreeBufferPool.removeAll(keepingCapacity: true)
      statePooledByteCount = 0
      return (buffersToDestroy, memoriesToFree)
    }

    // bufferLock 保持下で呼び出す。
    internal func tryPoolStateBufferLocked(_ alloc: BufferAllocation) -> Bool {
      guard let suballoc = alloc.stateArenaSuballoc else { return false }
      guard statePooledByteCount + alloc.allocatedByteCount <= maxStateBufferPoolBytes else {
        return false
      }
      statePooledByteCount += alloc.allocatedByteCount
      let pooled = PooledStateBuffer(
        buffer: alloc.buffer,
        memory: alloc.memory,
        allocatedByteCount: alloc.allocatedByteCount,
        suballoc: suballoc
      )
      stateFreeBufferPool[alloc.allocatedByteCount, default: PooledStateBufferBucket()].append(
        pooled)
      return true
    }

    // bufferLock 保持下で呼び出す。空になったスラブが温存上限（1 枚）を超えた場合は
    // 解放対象の VkDeviceMemory を返す（実際の vkFreeMemory はロック外で実行する）。
    internal func releaseStateSuballocationLocked(
      _ suballoc: StateArenaSuballocation
    ) -> VkDeviceMemory? {
      guard let slabIdx = stateArenaSlabs.firstIndex(where: { $0.id == suballoc.slabID }) else {
        return nil
      }
      let slab = stateArenaSlabs[slabIdx]
      slab.freeList.free(offset: suballoc.offset, size: suballoc.size)
      if slab.freeList.isEmpty {
        let emptyCount = stateArenaSlabs.reduce(0) { $0 + ($1.freeList.isEmpty ? 1 : 0) }
        if emptyCount > maxWarmEmptyStateSlabs {
          stateArenaSlabs.remove(at: slabIdx)
          return slab.memory
        }
      }
      return nil
    }

    // `.state` バッファをサブアロケーション（＋完全一致プール再利用）で確保する。
    // 共有 VkDeviceMemory の二重 vkMapMemory 違反を防ぐため、確保したバッファは常に
    // `isHostVisible = false` 扱いとし、GPU 側 vkCmdFillBuffer / ステージング経由でアクセスする。
    internal func allocateSuballocatedStateBuffer(
      logicalBytes: Int,
      allocBytes: Int,
      usage: BufferUsage
    ) throws -> DeviceBuffer {
      // 1. 状態バッファプールからの O(1) 完全一致再利用（vkCreateBuffer / vkBindBufferMemory も省略）
      bufferLock.lock()
      if let reused = stateFreeBufferPool[allocBytes]?.popFirst() {
        statePooledByteCount -= reused.allocatedByteCount
        stateArenaPoolHitCount += 1
        let id = nextBufferId
        nextBufferId &+= 1
        allocations[id] = BufferAllocation(
          buffer: reused.buffer,
          memory: reused.memory,
          logicalByteCount: logicalBytes,
          allocatedByteCount: reused.allocatedByteCount,
          isHostVisible: false,
          usage: usage,
          stateArenaSuballoc: reused.suballoc
        )
        bufferLock.unlock()
        return DeviceBuffer(
          id: id,
          byteCount: logicalBytes,
          usage: usage,
          backendTag: Self.backendTag
        )
      }
      bufferLock.unlock()

      // 2. VkBuffer 作成およびメモリ要件取得
      let vkUsage = VkBufferUsageFlags(
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT.rawValue
          | VK_BUFFER_USAGE_TRANSFER_SRC_BIT.rawValue
          | VK_BUFFER_USAGE_TRANSFER_DST_BIT.rawValue
      )
      let familyIndices: [UInt32] =
        hasDedicatedTransferQueue ? [computeQueueFamilyIndex, transferQueueFamilyIndex] : []
      var rawBuffer: VkBuffer?
      let bufRes: VkResult = familyIndices.withUnsafeBufferPointer { idxBuf in
        var bufferInfo = VkBufferCreateInfo()
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
        bufferInfo.size = VkDeviceSize(allocBytes)
        bufferInfo.usage = vkUsage
        if hasDedicatedTransferQueue {
          bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT
          bufferInfo.queueFamilyIndexCount = UInt32(idxBuf.count)
          bufferInfo.pQueueFamilyIndices = idxBuf.baseAddress
        } else {
          bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE
        }
        return vkCreateBuffer(device, &bufferInfo, nil, &rawBuffer)
      }
      guard bufRes == VK_SUCCESS, let vkBuffer = rawBuffer else {
        throw VulkanError.vkCallFailed(function: "vkCreateBuffer(state)", code: bufRes.rawValue)
      }

      var memReqs = VkMemoryRequirements()
      vkGetBufferMemoryRequirements(device, vkBuffer, &memReqs)

      let preferredProps = UInt32(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT.rawValue)
      let fallbackProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let selectedMem: (index: UInt32, flags: UInt32)
      if let preferred = findMemoryType(
        typeFilter: memReqs.memoryTypeBits, requiredProperties: preferredProps)
      {
        selectedMem = preferred
      } else if let fallback = findMemoryType(
        typeFilter: memReqs.memoryTypeBits, requiredProperties: fallbackProps)
      {
        selectedMem = fallback
      } else {
        vkDestroyBuffer(device, vkBuffer, nil)
        throw VulkanError.memoryTypeNotFound(requiredProperties: preferredProps)
      }

      let reqSize = UInt64(memReqs.size)
      let reqAlign = max(UInt64(memReqs.alignment), 256)

      // 3. 既存スラブからのサブアロケーションを試行（空き不足時はプールをフラッシュして結合後に再試行）
      var deferredBuffers: [VkBuffer] = []
      var deferredMemories: [VkDeviceMemory] = []
      var boundResult: (memory: VkDeviceMemory, suballoc: StateArenaSuballocation)? = nil

      bufferLock.lock()
      if let hit = trySuballocateFromExistingStateSlabsLocked(
        memoryTypeBits: memReqs.memoryTypeBits,
        preferredMemoryTypeIndex: selectedMem.index,
        size: reqSize,
        alignment: reqAlign
      ) {
        boundResult = hit
      } else if statePooledByteCount > 0 {
        let flushed = flushStateBufferPoolLocked()
        deferredBuffers = flushed.buffersToDestroy
        deferredMemories = flushed.memoriesToFree
        boundResult = trySuballocateFromExistingStateSlabsLocked(
          memoryTypeBits: memReqs.memoryTypeBits,
          preferredMemoryTypeIndex: selectedMem.index,
          size: reqSize,
          alignment: reqAlign
        )
      }
      bufferLock.unlock()

      for b in deferredBuffers { vkDestroyBuffer(device, b, nil) }
      for m in deferredMemories { vkFreeMemory(device, m, nil) }

      // 4. 既存スラブに収まらなかった場合のみ新規スラブ（16〜64 MiB）を 1 回 vkAllocateMemory で確保
      let targetMemory: VkDeviceMemory
      let targetSuballoc: StateArenaSuballocation
      if let existing = boundResult {
        targetMemory = existing.memory
        targetSuballoc = existing.suballoc
      } else {
        let slabCapacity = max(
          stateSlabSizeBytes, StateArenaFreeList.alignUp(reqSize, alignment: 4096))
        var allocInfo = VkMemoryAllocateInfo()
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
        allocInfo.allocationSize = VkDeviceSize(slabCapacity)
        allocInfo.memoryTypeIndex = selectedMem.index

        var rawMem: VkDeviceMemory?
        let memRes = vkAllocateMemory(device, &allocInfo, nil, &rawMem)
        guard memRes == VK_SUCCESS, let newSlabMemory = rawMem else {
          vkDestroyBuffer(device, vkBuffer, nil)
          throw VulkanError.vkCallFailed(
            function: "vkAllocateMemory(stateArenaSlab)", code: memRes.rawValue)
        }

        bufferLock.lock()
        let slabID = nextStateSlabId
        nextStateSlabId &+= 1
        let slab = StateArenaSlab(
          id: slabID,
          memory: newSlabMemory,
          memoryTypeIndex: selectedMem.index,
          capacity: slabCapacity
        )
        guard let offset = slab.freeList.allocate(size: reqSize, alignment: reqAlign) else {
          bufferLock.unlock()
          vkFreeMemory(device, newSlabMemory, nil)
          vkDestroyBuffer(device, vkBuffer, nil)
          throw VulkanError.vkCallFailed(
            function: "StateArenaSlab.allocate", code: VK_ERROR_OUT_OF_DEVICE_MEMORY.rawValue)
        }
        stateArenaSlabs.append(slab)
        stateArenaVkAllocateCount += 1
        stateArenaSuballocCount += 1
        bufferLock.unlock()

        targetMemory = newSlabMemory
        targetSuballoc = StateArenaSuballocation(slabID: slabID, offset: offset, size: reqSize)
      }

      // 5. サブアロケーション領域へ VkBuffer をバインド
      let bindRes = vkBindBufferMemory(
        device, vkBuffer, targetMemory, VkDeviceSize(targetSuballoc.offset))
      guard bindRes == VK_SUCCESS else {
        bufferLock.lock()
        let freedMem = releaseStateSuballocationLocked(targetSuballoc)
        bufferLock.unlock()
        vkDestroyBuffer(device, vkBuffer, nil)
        if let m = freedMem { vkFreeMemory(device, m, nil) }
        throw VulkanError.vkCallFailed(
          function: "vkBindBufferMemory(stateArena)", code: bindRes.rawValue)
      }

      bufferLock.lock()
      let id = nextBufferId
      nextBufferId &+= 1
      allocations[id] = BufferAllocation(
        buffer: vkBuffer,
        memory: targetMemory,
        logicalByteCount: logicalBytes,
        allocatedByteCount: allocBytes,
        isHostVisible: false,
        usage: usage,
        stateArenaSuballoc: targetSuballoc
      )
      bufferLock.unlock()

      return DeviceBuffer(
        id: id,
        byteCount: logicalBytes,
        usage: usage,
        backendTag: Self.backendTag
      )
    }

    // bufferLock 保持下で呼び出す。返却されたバッファ・メモリはロック外で破棄する。
    internal func recycleOrCollectDestroyLocked(_ alloc: BufferAllocation) -> (
      bufferToDestroy: VkBuffer?,
      memoryToFree: VkDeviceMemory?
    ) {
      if let suballoc = alloc.stateArenaSuballoc {
        if tryPoolStateBufferLocked(alloc) {
          return (nil, nil)
        }
        let freedMem = releaseStateSuballocationLocked(suballoc)
        return (alloc.buffer, freedMem)
      }
      if tryPoolBufferLocked(alloc) {
        return (nil, nil)
      }
      return (alloc.buffer, alloc.memory)
    }
  }
#endif
