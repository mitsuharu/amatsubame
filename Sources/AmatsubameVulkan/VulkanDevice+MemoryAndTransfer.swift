import AmatsubameBackend

import AmatsubameCore

import Dispatch

import Foundation

#if canImport(CVulkan)
  import CVulkan

  // VulkanDevice のバッファ確保・パワー2プール・ステージング転送・ハンドル解決。
  extension VulkanDevice {
    // MARK: - バッファ確保・解放・転送

    internal static func nextPowerOfTwo(_ n: Int) -> Int {
      var v = max(n, 4096) - 1
      v |= v >> 1
      v |= v >> 2
      v |= v >> 4
      v |= v >> 8
      v |= v >> 16
      v |= v >> 32
      return v + 1
    }

    internal func isPoolable(usage: BufferUsage, allocatedBytes: Int) -> Bool {
      // .state（KV キャッシュ・Indexer K・GDN 再帰状態）は倍増リサイズ時に旧サイズを再利用しない。
      // プールへ入れると 4〜8 MiB の旧 KV バッファが 64 MiB 上限を占有し、Decode 時の
      // 極小 .storage スクラッチが毎回 vkAllocateMemory / vkFreeMemory へ陥るため除外する。
      !usage.contains(.staging) && !usage.contains(.weights) && !usage.contains(.state)
        && allocatedBytes <= maxPoolableBufferBytes
    }

    public func allocateBuffer(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
      guard bytes >= 0 else {
        throw VulkanError.outOfBoundsAccess(offset: 0, length: bytes, capacity: 0)
      }
      // Vulkan 仕様では size > 0 が必須であり、シェーダーの uint32 パック読み出しを
      // 常にバッファ境界内へ収めるため 4 バイト境界に切り上げて確保する。
      let minAllocBytes = (max(bytes, 4) + 3) & ~3
      if isStateSuballocatable(usage: usage, allocatedBytes: minAllocBytes) {
        return try allocateSuballocatedStateBuffer(
          logicalBytes: bytes,
          allocBytes: minAllocBytes,
          usage: usage
        )
      }
      let wantStaging = usage.contains(.staging)
      let usePool = isPoolable(usage: usage, allocatedBytes: minAllocBytes)
      let allocBytes = usePool ? Self.nextPowerOfTwo(minAllocBytes) : minAllocBytes

      if usePool, let bucketIdx = Self.freePoolBucketIndex(forPowerOfTwoBytes: allocBytes) {
        bufferLock.lock()
        // FIFO 順で最も古く解放されたバッファを O(1) で優先再利用することで、
        // 直前のディスパッチが参照中のバッファでの不要な WAR/WAW パイプラインバリアを回避する。
        if let reused = freeBufferPoolBuckets[bucketIdx].popFirst() {
          if reused.allocatedByteCount <= tinyPoolThresholdBytes {
            tinyPooledByteCount -= reused.allocatedByteCount
          } else if reused.allocatedByteCount <= mediumPoolThresholdBytes {
            mediumPooledByteCount -= reused.allocatedByteCount
          } else {
            largePooledByteCount -= reused.allocatedByteCount
          }
          let id = allocations.insert(
            BufferAllocation(
              buffer: reused.buffer,
              memory: reused.memory,
              logicalByteCount: bytes,
              allocatedByteCount: reused.allocatedByteCount,
              isHostVisible: reused.isHostVisible,
              usage: usage,
              stateArenaSuballoc: nil
            ))
          bufferLock.unlock()
          return DeviceBuffer(
            id: id,
            byteCount: bytes,
            usage: usage,
            backendTag: Self.backendTag
          )
        }
        bufferLock.unlock()
      }

      let vkUsage = VkBufferUsageFlags(
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT.rawValue
          | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT.rawValue
          | VK_BUFFER_USAGE_TRANSFER_SRC_BIT.rawValue
          | VK_BUFFER_USAGE_TRANSFER_DST_BIT.rawValue
      )

      let preferredProps: UInt32
      let fallbackProps: UInt32
      if wantStaging {
        preferredProps =
          UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
          | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
        fallbackProps = preferredProps
      } else {
        preferredProps = UInt32(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT.rawValue)
        fallbackProps =
          UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
          | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      }

      let rawAlloc = try createRawBuffer(
        byteCount: allocBytes,
        vkUsage: vkUsage,
        preferredMemoryProps: preferredProps,
        fallbackMemoryProps: fallbackProps
      )

      let entry = BufferAllocation(
        buffer: rawAlloc.buffer,
        memory: rawAlloc.memory,
        logicalByteCount: bytes,
        allocatedByteCount: allocBytes,
        isHostVisible: rawAlloc.isHostVisible,
        usage: usage,
        stateArenaSuballoc: nil
      )

      bufferLock.lock()
      let id = allocations.insert(entry)
      bufferLock.unlock()

      return DeviceBuffer(
        id: id,
        byteCount: bytes,
        usage: usage,
        backendTag: Self.backendTag
      )
    }

    // bufferLock を保持した状態で呼び出す。
    // 極小（<= 256 KiB）・中（<= 1 MiB）・大（> 1 MiB）で上限枠を分離しているため、
    // O(1) で判定でき、Prefill バッファが Decode スクラッチを追い出して vkAllocateMemory へ陥る現象を防ぐ。
    internal func tryPoolBufferLocked(_ alloc: BufferAllocation) -> Bool {
      guard isPoolable(usage: alloc.usage, allocatedBytes: alloc.allocatedByteCount) else {
        return false
      }
      guard
        let bucketIdx = Self.freePoolBucketIndex(forPowerOfTwoBytes: alloc.allocatedByteCount)
      else {
        return false
      }
      if alloc.allocatedByteCount <= tinyPoolThresholdBytes {
        guard tinyPooledByteCount + alloc.allocatedByteCount <= maxTinyPoolBytes else {
          return false
        }
        tinyPooledByteCount += alloc.allocatedByteCount
      } else if alloc.allocatedByteCount <= mediumPoolThresholdBytes {
        guard mediumPooledByteCount + alloc.allocatedByteCount <= maxMediumPoolBytes else {
          return false
        }
        mediumPooledByteCount += alloc.allocatedByteCount
      } else {
        guard largePooledByteCount + alloc.allocatedByteCount <= maxLargePoolBytes else {
          return false
        }
        largePooledByteCount += alloc.allocatedByteCount
      }
      let pooled = PooledRawBuffer(
        buffer: alloc.buffer,
        memory: alloc.memory,
        allocatedByteCount: alloc.allocatedByteCount,
        isHostVisible: alloc.isHostVisible
      )
      freeBufferPoolBuckets[bucketIdx].append(pooled)
      return true
    }

    // queueLock 保持下（waitSlotLocked）から呼び出す。
    internal func recycleOrDestroyAllocation(_ alloc: BufferAllocation) {
      bufferLock.lock()
      let (bufToDestroy, memToFree) = recycleOrCollectDestroyLocked(alloc)
      bufferLock.unlock()
      if let b = bufToDestroy {
        vkDestroyBuffer(device, b, nil)
      }
      if let m = memToFree {
        vkFreeMemory(device, m, nil)
      }
    }

    public func releaseBuffer(_ buffer: DeviceBuffer) {
      guard buffer.backendTag == Self.backendTag else { return }
      // ロック順序を常に queueLock -> bufferLock で統一し、releaseBuffer あたりのロック獲得を最小化する。
      queueLock.lock()
      bufferLock.lock()
      guard let alloc = allocations.remove(buffer.id) else {
        bufferLock.unlock()
        queueLock.unlock()
        return
      }
      if batchActive {
        let otherSlot = 1 - activeBatchSlot
        let key = UInt(bitPattern: alloc.buffer)
        let usedByOtherInFlight =
          slotInFlight[otherSlot] && slotTouchedBuffers[otherSlot].contains(key)
        // 同一コマンドバッファ内でのみ使われた .storage スクラッチは、次回利用時に
        // dirtyReadBuffers / dirtyWriteBuffers による WAR/WAW バリアが自動挿入されるため
        // 即座にプールへ返却し、20 層バッチ実行時のピーク VRAM 膨張を防ぐ。
        if alloc.usage == .storage, !usedByOtherInFlight, tryPoolBufferLocked(alloc) {
          bufferLock.unlock()
          queueLock.unlock()
          return
        }
        bufferLock.unlock()
        // プール上限超過や他スロット飛行中の場合は、フラッシュ完了後に返却・破棄する。
        slotPendingReleases[activeBatchSlot].append(alloc)
        queueLock.unlock()
      } else if slotInFlight[1 - activeBatchSlot] {
        bufferLock.unlock()
        slotPendingReleases[1 - activeBatchSlot].append(alloc)
        queueLock.unlock()
      } else if slotInFlight[activeBatchSlot] {
        bufferLock.unlock()
        slotPendingReleases[activeBatchSlot].append(alloc)
        queueLock.unlock()
      } else {
        let (bufToDestroy, memToFree) = recycleOrCollectDestroyLocked(alloc)
        bufferLock.unlock()
        queueLock.unlock()
        if let b = bufToDestroy {
          vkDestroyBuffer(device, b, nil)
        }
        if let m = memToFree {
          vkFreeMemory(device, m, nil)
        }
      }
    }

    internal func ensureUploadStagingLocked(minCapacity: Int) throws {
      let target = max(32 * 1024 * 1024, minCapacity)
      if uploadStagingBuffer != nil && uploadStagingCapacity >= target {
        return
      }
      if batchActive || hasAnyInFlight {
        try flushBatchLocked()
      }
      if let oldMem = uploadStagingMemory, let oldBuf = uploadStagingBuffer {
        vkUnmapMemory(device, oldMem)
        vkDestroyBuffer(device, oldBuf, nil)
        vkFreeMemory(device, oldMem, nil)
        uploadStagingBuffer = nil
        uploadStagingMemory = nil
        uploadStagingPtr = nil
        uploadStagingCapacity = 0
        uploadStagingCursor = 0
      }
      let preferredHostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_CACHED_BIT.rawValue)
      let fallbackHostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let raw = try createRawBuffer(
        byteCount: target,
        vkUsage: VkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_SRC_BIT.rawValue),
        preferredMemoryProps: preferredHostProps,
        fallbackMemoryProps: fallbackHostProps
      )
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(device, raw.memory, 0, VkDeviceSize(target), 0, &mapped)
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        vkDestroyBuffer(device, raw.buffer, nil)
        vkFreeMemory(device, raw.memory, nil)
        throw VulkanError.vkCallFailed(
          function: "vkMapMemory(uploadStaging)", code: mapRes.rawValue)
      }
      uploadStagingBuffer = raw.buffer
      uploadStagingMemory = raw.memory
      uploadStagingPtr = ptr
      uploadStagingCapacity = target
      uploadStagingCursor = 0
    }

    internal func ensureDownloadStagingLocked(minCapacity: Int) throws {
      let target = max(8 * 1024 * 1024, (minCapacity + 4095) & ~4095)
      if downloadStagingBuffer != nil && downloadStagingCapacity >= target {
        return
      }
      if batchActive || hasAnyInFlight {
        try flushBatchLocked()
      }
      if let oldMem = downloadStagingMemory, let oldBuf = downloadStagingBuffer {
        vkUnmapMemory(device, oldMem)
        vkDestroyBuffer(device, oldBuf, nil)
        vkFreeMemory(device, oldMem, nil)
        downloadStagingBuffer = nil
        downloadStagingMemory = nil
        downloadStagingPtr = nil
        downloadStagingCapacity = 0
      }
      let preferredHostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_CACHED_BIT.rawValue)
      let fallbackHostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let raw = try createRawBuffer(
        byteCount: target,
        vkUsage: VkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_DST_BIT.rawValue),
        preferredMemoryProps: preferredHostProps,
        fallbackMemoryProps: fallbackHostProps
      )
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(device, raw.memory, 0, VkDeviceSize(target), 0, &mapped)
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        vkDestroyBuffer(device, raw.buffer, nil)
        vkFreeMemory(device, raw.memory, nil)
        throw VulkanError.vkCallFailed(
          function: "vkMapMemory(downloadStaging)",
          code: mapRes.rawValue
        )
      }
      downloadStagingBuffer = raw.buffer
      downloadStagingMemory = raw.memory
      downloadStagingPtr = ptr
      downloadStagingCapacity = target
    }

    // ステージングバッファや PCIe 転送を介さず、デバイス上で指定バイト範囲をゼロ初期化する。
    // 新規 Qwen4Cache（30 層 GDN 再帰状態 62.8 MiB 等）の初回 Prefill で 32 MiB ステージング溢れと
    // 中間フェンス停止（flushBatchLocked）が発生するのを完全に防ぐ。
    public func clearBuffer(
      _ buffer: DeviceBuffer,
      offset: Int,
      byteCount: Int
    ) throws {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(byteCount)
      guard offset >= 0, byteCount >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: byteCount,
          capacity: alloc.logicalByteCount
        )
      }
      if byteCount == 0 { return }

      if alloc.isHostVisible {
        queueLock.lock()
        defer { queueLock.unlock() }
        if batchActive || hasAnyInFlight {
          try flushBatchLocked()
        }
        try mapAndZero(memory: alloc.memory, offset: offset, byteCount: byteCount)
        return
      }

      // vkCmdFillBuffer は dstOffset・size とも 4 バイト境界必須（VUID-00025 / VUID-00028）のため、
      // 非アライン端数（最大前後 1〜3 バイト）のみ通常 upload で埋め、本体を vkCmdFillBuffer で一括ゼロ化する。
      let alignedStart = min(end, (offset + 3) & ~3)
      let alignedEnd = max(alignedStart, end & ~3)
      let prefixCount = alignedStart - offset
      let alignedCount = alignedEnd - alignedStart
      let suffixCount = end - alignedEnd

      if prefixCount > 0 {
        let zeroPrefix = [UInt8](repeating: 0, count: prefixCount)
        try zeroPrefix.withUnsafeBytes { try upload($0, to: buffer, offset: offset) }
      }

      if alignedCount > 0 {
        queueLock.lock()
        do {
          if batchCommandCount >= maxBatchCommands {
            try flushBatchLocked()
          }
          try ensureBatchOpenLocked()
          let dstKey = UInt(bitPattern: alloc.buffer)
          if dirtyWriteBuffers.contains(dstKey) || dirtyReadBuffers.contains(dstKey)
            || slotTouchedBuffers[activeBatchSlot].contains(dstKey)
          {
            insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
            dirtyReadBuffers.removeAll(keepingCapacity: true)
            dirtyWriteBuffers.removeAll(keepingCapacity: true)
            hasPendingTransferWrite = false
          }
          vkCmdFillBuffer(
            batchCommandBuffer,
            alloc.buffer,
            VkDeviceSize(alignedStart),
            VkDeviceSize(alignedCount),
            0
          )
          if !dirtyWriteBuffers.contains(dstKey) {
            dirtyWriteBuffers.append(dstKey)
          }
          hasPendingTransferWrite = true
          slotTouchedBuffers[activeBatchSlot].insert(dstKey)
          batchCommandCount += 1
          queueLock.unlock()
        } catch {
          queueLock.unlock()
          throw error
        }
      }

      if suffixCount > 0 {
        let zeroSuffix = [UInt8](repeating: 0, count: suffixCount)
        try zeroSuffix.withUnsafeBytes { try upload($0, to: buffer, offset: alignedEnd) }
      }
    }

    public func upload(
      _ data: UnsafeRawBufferPointer,
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(data.count)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: data.count,
          capacity: alloc.logicalByteCount
        )
      }
      if data.isEmpty { return }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer { if profiling { recordTransfer(transferStart, upload: data.count) } }

      if alloc.isHostVisible {
        queueLock.lock()
        defer { queueLock.unlock() }
        if batchActive || hasAnyInFlight {
          try flushBatchLocked()
        }
        try mapAndWrite(memory: alloc.memory, offset: offset, data: data)
      } else {
        queueLock.lock()
        defer { queueLock.unlock() }
        // 大容量テンソル（MoE 170〜370 MiB / lm_head 等）は 64 MiB（2×32 MiB）永続マップ済み
        // ダブルバッファリング・ステージング経由でストリーミング転送し、テンソル毎の
        // vkAllocateMemory と同期待ちによる PCIe バブルを排除する。
        let desiredStagingCapacity =
          data.count > 16 * 1024 * 1024 ? 64 * 1024 * 1024 : 32 * 1024 * 1024
        try ensureUploadStagingLocked(minCapacity: desiredStagingCapacity)
        let slotStagingCapacity = uploadStagingCapacity / 2
        guard let srcBase = data.baseAddress else { return }
        let dstKey = UInt(bitPattern: alloc.buffer)

        var copied = 0
        while copied < data.count {
          let remaining = data.count - copied
          let alignedCursor = (uploadStagingCursor + 15) & ~15
          let spaceInCurrentSlot = slotStagingCapacity - alignedCursor
          let needsSlotSwap =
            spaceInCurrentSlot <= 0
            || (remaining <= slotStagingCapacity && remaining > spaceInCurrentSlot)
            || batchCommandCount >= maxBatchCommands
          if needsSlotSwap {
            if batchActive && pendingPreSubmitHook == nil {
              try submitActiveBatchNonBlockingLocked()
              activeBatchSlot = 1 - activeBatchSlot
              slotEpochs[activeBatchSlot] &+= 1
            } else {
              try flushBatchLocked()
            }
          }
          // 次スロットが飛行中の場合は前段 DMA の完了だけを待ち、直前に投入した反対スロットの
          // PCIe DMA 転送と CPU 側の次チャンク memcpy を並列重複させる。
          try ensureBatchOpenLocked()
          let curAligned = (uploadStagingCursor + 15) & ~15
          let chunkBytes = min(remaining, slotStagingCapacity - curAligned)
          let slotBaseOffset = activeBatchSlot * slotStagingCapacity
          let startOffset = slotBaseOffset + curAligned
          guard let dstPtr = uploadStagingPtr, let stagingBuf = uploadStagingBuffer else {
            throw VulkanError.invalidDispatch(reason: "Upload staging buffer unavailable.")
          }
          // 大容量チャンク（>= 4 MiB: モデル重みロード時の 32 MiB 転送等）は複数 CPU スレッドで
          // 並列 memcpy し、Windows MapViewOfFile のソフトページフォルトとホスト帯域を同時に飽和させる。
          let dstAddr = UInt(bitPattern: dstPtr.advanced(by: startOffset))
          let srcAddr = UInt(bitPattern: srcBase.advanced(by: copied))
          if chunkBytes >= 4 * 1024 * 1024 {
            let workerCount = min(4, max(2, chunkBytes / (2 * 1024 * 1024)))
            let sliceBytes = ((chunkBytes + workerCount - 1) / workerCount + 63) & ~63
            DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
              let sliceStart = worker * sliceBytes
              guard sliceStart < chunkBytes else { return }
              let sliceLen = min(sliceBytes, chunkBytes - sliceStart)
              guard let d = UnsafeMutableRawPointer(bitPattern: dstAddr &+ UInt(sliceStart)),
                let s = UnsafeRawPointer(bitPattern: srcAddr &+ UInt(sliceStart))
              else { return }
              UnsafeMutableRawBufferPointer(start: d, count: sliceLen)
                .copyMemory(from: UnsafeRawBufferPointer(start: s, count: sliceLen))
            }
          } else {
            let dstBuf = UnsafeMutableRawBufferPointer(
              start: dstPtr.advanced(by: startOffset),
              count: chunkBytes
            )
            let srcBuf = UnsafeRawBufferPointer(
              start: srcBase.advanced(by: copied),
              count: chunkBytes
            )
            dstBuf.copyMemory(from: srcBuf)
          }
          // 同一バッチ内で直前バリア以前に Compute が参照・書込した再利用バッファへ
          // Copy Engine（vkCmdCopyBuffer）が先行書込する競合を防ぐため slotTouchedBuffers も確認する。
          if dirtyWriteBuffers.contains(dstKey) || dirtyReadBuffers.contains(dstKey)
            || slotTouchedBuffers[activeBatchSlot].contains(dstKey)
          {
            insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
            dirtyReadBuffers.removeAll(keepingCapacity: true)
            dirtyWriteBuffers.removeAll(keepingCapacity: true)
            hasPendingTransferWrite = false
          }
          var region = VkBufferCopy(
            srcOffset: VkDeviceSize(startOffset),
            dstOffset: VkDeviceSize(offset + copied),
            size: VkDeviceSize(chunkBytes)
          )
          vkCmdCopyBuffer(batchCommandBuffer, stagingBuf, alloc.buffer, 1, &region)
          if !dirtyWriteBuffers.contains(dstKey) {
            dirtyWriteBuffers.append(dstKey)
          }
          hasPendingTransferWrite = true
          slotTouchedBuffers[activeBatchSlot].insert(dstKey)
          uploadStagingCursor = curAligned + chunkBytes
          batchCommandCount += 1
          copied += chunkBytes
        }
      }
    }

    /// 永続マップ済みダブルバッファリング・ステージング領域へ直接読み込む（Windows ReadFile 等）。
    /// MapViewOfFile の 4 KiB ソフトページフォルトを迂回して 10+ GB/s で VRAM へストリーミング転送する。
    public func uploadFromDirectReader(
      byteCount: Int,
      to buffer: DeviceBuffer,
      offset: Int,
      readChunk: (_ dst: UnsafeMutableRawPointer, _ srcOffset: Int, _ count: Int) throws -> Bool
    ) throws -> Bool {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(byteCount)
      guard offset >= 0, byteCount >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: byteCount,
          capacity: alloc.logicalByteCount
        )
      }
      if byteCount == 0 { return true }
      if alloc.isHostVisible { return false }

      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      queueLock.lock()
      defer { queueLock.unlock() }

      let desiredStagingCapacity =
        byteCount > 16 * 1024 * 1024 ? 64 * 1024 * 1024 : 32 * 1024 * 1024
      try ensureUploadStagingLocked(minCapacity: desiredStagingCapacity)
      let slotStagingCapacity = uploadStagingCapacity / 2
      let dstKey = UInt(bitPattern: alloc.buffer)

      var copied = 0
      while copied < byteCount {
        let remaining = byteCount - copied
        let alignedCursor = (uploadStagingCursor + 15) & ~15
        let spaceInCurrentSlot = slotStagingCapacity - alignedCursor
        let needsSlotSwap =
          spaceInCurrentSlot <= 0
          || (remaining <= slotStagingCapacity && remaining > spaceInCurrentSlot)
          || batchCommandCount >= maxBatchCommands
        if needsSlotSwap {
          if batchActive && pendingPreSubmitHook == nil {
            try submitActiveBatchNonBlockingLocked()
            activeBatchSlot = 1 - activeBatchSlot
            slotEpochs[activeBatchSlot] &+= 1
          } else {
            try flushBatchLocked()
          }
        }
        try ensureBatchOpenLocked()
        let curAligned = (uploadStagingCursor + 15) & ~15
        let chunkBytes = min(remaining, slotStagingCapacity - curAligned)
        let slotBaseOffset = activeBatchSlot * slotStagingCapacity
        let startOffset = slotBaseOffset + curAligned
        guard let dstPtr = uploadStagingPtr, let stagingBuf = uploadStagingBuffer else {
          throw VulkanError.invalidDispatch(reason: "Upload staging buffer unavailable.")
        }
        let ok = try readChunk(dstPtr.advanced(by: startOffset), copied, chunkBytes)
        if !ok {
          return false
        }
        if dirtyWriteBuffers.contains(dstKey) || dirtyReadBuffers.contains(dstKey)
          || slotTouchedBuffers[activeBatchSlot].contains(dstKey)
        {
          insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
          dirtyReadBuffers.removeAll(keepingCapacity: true)
          dirtyWriteBuffers.removeAll(keepingCapacity: true)
          hasPendingTransferWrite = false
        }
        var region = VkBufferCopy(
          srcOffset: VkDeviceSize(startOffset),
          dstOffset: VkDeviceSize(offset + copied),
          size: VkDeviceSize(chunkBytes)
        )
        vkCmdCopyBuffer(batchCommandBuffer, stagingBuf, alloc.buffer, 1, &region)
        if !dirtyWriteBuffers.contains(dstKey) {
          dirtyWriteBuffers.append(dstKey)
        }
        hasPendingTransferWrite = true
        slotTouchedBuffers[activeBatchSlot].insert(dstKey)
        uploadStagingCursor = curAligned + chunkBytes
        batchCommandCount += 1
        copied += chunkBytes
      }
      if profiling { recordTransfer(transferStart, upload: byteCount) }
      return true
    }

    // 複数の連続セグメント（例: MoE ミニバッチの B 個の gate/up/down スライス）を
    // 永続マップ済みピン留めステージングスロットへ連続パックし、スライス間バリアゼロの
    // 単一 vkCmdCopyBuffer で転送する。
    public func uploadContiguousSegments(
      _ segments: [UnsafeRawBufferPointer],
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      var totalBytes = 0
      for seg in segments {
        totalBytes += seg.count
      }
      if totalBytes == 0 { return }

      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(totalBytes)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: totalBytes,
          capacity: alloc.logicalByteCount
        )
      }

      if alloc.isHostVisible {
        var cursor = offset
        for seg in segments where !seg.isEmpty {
          try upload(seg, to: buffer, offset: cursor)
          cursor += seg.count
        }
        return
      }

      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer { if profiling { recordTransfer(transferStart, upload: totalBytes) } }

      queueLock.lock()
      defer { queueLock.unlock() }
      let desiredStagingCapacity =
        totalBytes > 16 * 1024 * 1024 ? 64 * 1024 * 1024 : 32 * 1024 * 1024
      try ensureUploadStagingLocked(minCapacity: desiredStagingCapacity)
      let slotStagingCapacity = uploadStagingCapacity / 2
      guard totalBytes <= slotStagingCapacity else {
        // 1 スロット上限（32 MiB）を超える場合は通常の分割アップロードへフォールバックする。
        queueLock.unlock()
        var cursor = offset
        do {
          for seg in segments where !seg.isEmpty {
            try upload(seg, to: buffer, offset: cursor)
            cursor += seg.count
          }
        } catch {
          queueLock.lock()
          throw error
        }
        queueLock.lock()
        return
      }

      let dstKey = UInt(bitPattern: alloc.buffer)
      let alignedCursor = (uploadStagingCursor + 15) & ~15
      let spaceInCurrentSlot = slotStagingCapacity - alignedCursor
      let needsSlotSwap =
        totalBytes > spaceInCurrentSlot || batchCommandCount >= maxBatchCommands
      if needsSlotSwap {
        if batchActive && pendingPreSubmitHook == nil {
          try submitActiveBatchNonBlockingLocked()
          activeBatchSlot = 1 - activeBatchSlot
          slotEpochs[activeBatchSlot] &+= 1
        } else {
          try flushBatchLocked()
        }
      }
      try ensureBatchOpenLocked()
      let curAligned = (uploadStagingCursor + 15) & ~15
      let slotBaseOffset = activeBatchSlot * slotStagingCapacity
      let startOffset = slotBaseOffset + curAligned
      guard let dstPtr = uploadStagingPtr, let stagingBuf = uploadStagingBuffer else {
        throw VulkanError.invalidDispatch(reason: "Upload staging buffer unavailable.")
      }

      var writeCursor = 0
      for seg in segments where !seg.isEmpty {
        guard let srcBase = seg.baseAddress else { continue }
        UnsafeMutableRawBufferPointer(
          start: dstPtr.advanced(by: startOffset + writeCursor), count: seg.count
        )
        .copyMemory(from: UnsafeRawBufferPointer(start: srcBase, count: seg.count))
        writeCursor += seg.count
      }

      if dirtyWriteBuffers.contains(dstKey) || dirtyReadBuffers.contains(dstKey)
        || slotTouchedBuffers[activeBatchSlot].contains(dstKey)
      {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }
      var region = VkBufferCopy(
        srcOffset: VkDeviceSize(startOffset),
        dstOffset: VkDeviceSize(offset),
        size: VkDeviceSize(totalBytes)
      )
      vkCmdCopyBuffer(batchCommandBuffer, stagingBuf, alloc.buffer, 1, &region)
      if !dirtyWriteBuffers.contains(dstKey) {
        dirtyWriteBuffers.append(dstKey)
      }
      hasPendingTransferWrite = true
      slotTouchedBuffers[activeBatchSlot].insert(dstKey)
      uploadStagingCursor = curAligned + totalBytes
      batchCommandCount += 1
    }

    public func download(
      from buffer: DeviceBuffer,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(dest.count)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: dest.count,
          capacity: alloc.logicalByteCount
        )
      }
      if dest.isEmpty { return }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer { if profiling { recordTransfer(transferStart, download: dest.count) } }

      if alloc.isHostVisible {
        queueLock.lock()
        defer { queueLock.unlock() }
        if batchActive || hasAnyInFlight {
          try flushBatchLocked()
        }
        try mapAndRead(memory: alloc.memory, offset: offset, into: dest)
      } else {
        queueLock.lock()
        defer { queueLock.unlock() }
        try ensureDownloadStagingLocked(minCapacity: dest.count)
        guard let dstBuf = downloadStagingBuffer, let mappedPtr = downloadStagingPtr else {
          throw VulkanError.invalidDispatch(reason: "Download staging buffer unavailable.")
        }
        try ensureBatchOpenLocked()
        // Compute Shader 書き込み後に別 Compute が参照して dirtyWriteBuffers から消えていた場合でも、
        // Copy Engine 転送（vkCmdCopyBuffer）へのメモリ可視性を確実に保証するためバリアを挿入する。
        if batchCommandCount > 0 {
          insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
          dirtyReadBuffers.removeAll(keepingCapacity: true)
          dirtyWriteBuffers.removeAll(keepingCapacity: true)
          hasPendingTransferWrite = false
        }
        var region = VkBufferCopy(
          srcOffset: VkDeviceSize(offset),
          dstOffset: 0,
          size: VkDeviceSize(dest.count)
        )
        vkCmdCopyBuffer(batchCommandBuffer, alloc.buffer, dstBuf, 1, &region)
        batchCommandCount += 1
        try flushBatchLocked()
        dest.copyMemory(from: UnsafeRawBufferPointer(start: mappedPtr, count: dest.count))
      }
    }

    // 記録済みバッチの末尾へ download コピーを追加して非ブロッキング投入し、
    // 呼び出し側が次段 GPU のコマンド記録を並列実行した後に finishAsyncDownload で完了待ちできるようにする。
    public func beginAsyncDownload(
      from buffer: DeviceBuffer,
      offset: Int,
      byteCount: Int
    ) throws -> AsyncDownloadState? {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(byteCount)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: byteCount,
          capacity: alloc.logicalByteCount
        )
      }
      if byteCount == 0 || alloc.isHostVisible { return nil }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0

      queueLock.lock()
      defer { queueLock.unlock() }
      try ensureDownloadStagingLocked(minCapacity: byteCount)
      guard let dstBuf = downloadStagingBuffer else {
        return nil
      }
      try ensureBatchOpenLocked()
      let srcKey = UInt(bitPattern: alloc.buffer)
      // Compute -> Transfer(Copy Engine) 間の可視性を取りこぼさないよう常にバリアを挿入する。
      if batchCommandCount > 0 {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }
      var region = VkBufferCopy(
        srcOffset: VkDeviceSize(offset),
        dstOffset: 0,
        size: VkDeviceSize(byteCount)
      )
      vkCmdCopyBuffer(batchCommandBuffer, alloc.buffer, dstBuf, 1, &region)
      slotTouchedBuffers[activeBatchSlot].insert(srcKey)
      batchCommandCount += 1
      let submittedSlot = activeBatchSlot
      try submitActiveBatchNonBlockingLocked()
      activeBatchSlot = 1 - activeBatchSlot
      slotEpochs[activeBatchSlot] &+= 1
      return AsyncDownloadState(
        submittedSlot: submittedSlot,
        otherSlot: 1 - submittedSlot,
        byteCount: byteCount,
        transferStart: transferStart
      )
    }

    public func finishAsyncDownload(
      _ state: AsyncDownloadState,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      guard !state.completed else { return }
      state.completed = true
      try waitSlotsLocked(state.submittedSlot, state.otherSlot)
      guard let mappedPtr = downloadStagingPtr else {
        throw VulkanError.invalidDispatch(reason: "Download staging buffer unavailable.")
      }
      let copyCount = min(state.byteCount, dest.count)
      if copyCount > 0 {
        dest.copyMemory(from: UnsafeRawBufferPointer(start: mappedPtr, count: copyCount))
      }
      if profiling {
        recordTransfer(state.transferStart, download: copyCount)
      }
    }

    public func cancelAsyncDownload(_ state: AsyncDownloadState) {
      queueLock.lock()
      defer { queueLock.unlock() }
      guard !state.completed else { return }
      state.completed = true
      try? waitSlotsLocked(state.submittedSlot, state.otherSlot)
    }

    // ステージング領域を予約して vkCmdCopyBuffer のみをコマンドバッファへ先行記録し、
    // 実際のホスト書込（fill）は vkQueueSubmit 直前まで遅延する。
    // Vulkan 仕様の HOST_COHERENT ドメイン保証により、vkQueueSubmit 前に完了したホスト書込は
    // 提出バッチ内の全コマンドから可視となる。
    public func recordDeferredUpload(
      to buffer: DeviceBuffer,
      offset: Int,
      byteCount: Int,
      fill: @escaping @Sendable (UnsafeMutableRawBufferPointer) throws -> Void
    ) throws -> Bool {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(byteCount)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: byteCount,
          capacity: alloc.logicalByteCount
        )
      }
      guard !alloc.isHostVisible, byteCount > 0, byteCount <= 32 * 1024 * 1024 else {
        return false
      }

      queueLock.lock()
      defer { queueLock.unlock() }
      guard pendingPreSubmitHook == nil else { return false }
      // アクティブスロットに未投入コマンドがある場合のみ先にフラッシュし、
      // 反対スロットが飛行中（前チャンク実行中）の場合は完了待ちせず空きスロットへ先行記録して
      // マルチ GPU チャンク間のパイプライン並列重複を維持する。
      if batchActive {
        try flushBatchLocked()
      }
      try ensureUploadStagingLocked(minCapacity: max(32 * 1024 * 1024, byteCount * 2))
      try ensureBatchOpenLocked()
      let slotStagingCapacity = uploadStagingCapacity / 2
      let startOffset = activeBatchSlot * slotStagingCapacity
      guard let dstPtr = uploadStagingPtr, let stagingBuf = uploadStagingBuffer else {
        return false
      }
      let dstKey = UInt(bitPattern: alloc.buffer)
      var region = VkBufferCopy(
        srcOffset: VkDeviceSize(startOffset),
        dstOffset: VkDeviceSize(offset),
        size: VkDeviceSize(byteCount)
      )
      vkCmdCopyBuffer(batchCommandBuffer, stagingBuf, alloc.buffer, 1, &region)
      if !dirtyWriteBuffers.contains(dstKey) {
        dirtyWriteBuffers.append(dstKey)
      }
      hasPendingTransferWrite = true
      slotTouchedBuffers[activeBatchSlot].insert(dstKey)
      uploadStagingCursor = byteCount
      batchCommandCount += 1

      let stagingSlice = UnsafeMutableRawBufferPointer(
        start: dstPtr.advanced(by: startOffset),
        count: byteCount
      )
      let isProfiling = self.profiling
      pendingPreSubmitHook = { [weak self] in
        let start = isProfiling ? BackendProfileCounters.seconds : 0
        try fill(stagingSlice)
        if isProfiling {
          self?.recordTransfer(start, upload: byteCount)
        }
      }
      return true
    }

    public func clearPendingDeferredUpload() {
      queueLock.lock()
      pendingPreSubmitHook = nil
      queueLock.unlock()
    }

    // 2 つの DEVICE_LOCAL バッファを 1 回のコマンドバッチフラッシュ＋フェンス待ちでまとめて取得する。
    // MoE ハイブリッド実行時に Top-K 結果（64 B）と hiddenStates（8 KB）を 1 ラウンドトリップで取得するために使用する。
    public func downloadPair(
      firstBuffer: DeviceBuffer,
      firstOffset: Int,
      firstDest: UnsafeMutableRawBufferPointer,
      secondBuffer: DeviceBuffer,
      secondOffset: Int,
      secondDest: UnsafeMutableRawBufferPointer
    ) throws {
      let alloc1 = try lookupAllocation(for: firstBuffer)
      let alloc2 = try lookupAllocation(for: secondBuffer)
      if alloc1.isHostVisible || alloc2.isHostVisible {
        try download(from: firstBuffer, offset: firstOffset, into: firstDest)
        try download(from: secondBuffer, offset: secondOffset, into: secondDest)
        return
      }
      let alignedFirst = (firstDest.count + 15) & ~15
      let totalNeeded = alignedFirst + secondDest.count
      if totalNeeded == 0 { return }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer {
        if profiling { recordTransfer(transferStart, download: firstDest.count + secondDest.count) }
      }

      queueLock.lock()
      defer { queueLock.unlock() }
      try ensureDownloadStagingLocked(minCapacity: totalNeeded)
      guard let dstBuf = downloadStagingBuffer, let mappedPtr = downloadStagingPtr else {
        throw VulkanError.invalidDispatch(reason: "Download staging buffer unavailable.")
      }
      try ensureBatchOpenLocked()
      if batchCommandCount > 0 {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }
      if firstDest.count > 0 {
        var r1 = VkBufferCopy(
          srcOffset: VkDeviceSize(firstOffset),
          dstOffset: 0,
          size: VkDeviceSize(firstDest.count)
        )
        vkCmdCopyBuffer(batchCommandBuffer, alloc1.buffer, dstBuf, 1, &r1)
        batchCommandCount += 1
      }
      if secondDest.count > 0 {
        var r2 = VkBufferCopy(
          srcOffset: VkDeviceSize(secondOffset),
          dstOffset: VkDeviceSize(alignedFirst),
          size: VkDeviceSize(secondDest.count)
        )
        vkCmdCopyBuffer(batchCommandBuffer, alloc2.buffer, dstBuf, 1, &r2)
        batchCommandCount += 1
      }
      try flushBatchLocked()
      if firstDest.count > 0 {
        firstDest.copyMemory(from: UnsafeRawBufferPointer(start: mappedPtr, count: firstDest.count))
      }
      if secondDest.count > 0 {
        secondDest.copyMemory(
          from: UnsafeRawBufferPointer(
            start: mappedPtr.advanced(by: alignedFirst),
            count: secondDest.count
          )
        )
      }
    }

    // 複数の DEVICE_LOCAL バッファ区間を最大 64 MiB チャンク単位で単一ステージングバッファへパックし、
    // 1 チャンクあたり 1 回の vkQueueSubmit + vkWaitForFences でまとめてホスト Data へ回収する。
    // Prompt Cache スナップショット採取時の 60〜90 回の個別 WDDM フェンス往復を 1〜2 回へ集約する。
    public func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data] {
      if segments.isEmpty { return [] }

      struct ResolvedSegment {
        let index: Int
        let alloc: BufferAllocation
        let offset: Int
        let byteCount: Int
      }

      var resolved: [ResolvedSegment] = []
      resolved.reserveCapacity(segments.count)
      for (idx, seg) in segments.enumerated() {
        let alloc = try lookupAllocation(for: seg.buffer)
        let (end, overflow) = seg.offset.addingReportingOverflow(seg.byteCount)
        guard seg.offset >= 0, seg.byteCount >= 0, !overflow, end <= alloc.logicalByteCount else {
          throw VulkanError.outOfBoundsAccess(
            offset: seg.offset,
            length: seg.byteCount,
            capacity: alloc.logicalByteCount
          )
        }
        resolved.append(
          ResolvedSegment(
            index: idx,
            alloc: alloc,
            offset: seg.offset,
            byteCount: seg.byteCount
          )
        )
      }

      var outputs = segments.map { Data(count: max(0, $0.byteCount)) }
      let maxChunkBytes = 64 * 1024 * 1024
      var deviceItems: [ResolvedSegment] = []
      deviceItems.reserveCapacity(resolved.count)

      for item in resolved where item.byteCount > 0 {
        if item.alloc.isHostVisible {
          try outputs[item.index].withUnsafeMutableBytes { raw in
            try download(from: segments[item.index].buffer, offset: item.offset, into: raw)
          }
        } else {
          deviceItems.append(item)
        }
      }

      var cursor = 0
      while cursor < deviceItems.count {
        var chunkEnd = cursor
        var chunkStagingBytes = 0
        var chunkRawBytes = 0
        while chunkEnd < deviceItems.count {
          let nextItem = deviceItems[chunkEnd]
          let aligned = (nextItem.byteCount + 15) & ~15
          if chunkEnd > cursor && chunkStagingBytes + aligned > maxChunkBytes {
            break
          }
          chunkStagingBytes += aligned
          chunkRawBytes += nextItem.byteCount
          chunkEnd += 1
        }

        let transferStart = profiling ? BackendProfileCounters.seconds : 0
        queueLock.lock()
        do {
          try ensureDownloadStagingLocked(minCapacity: chunkStagingBytes)
          guard let dstBuf = downloadStagingBuffer, let mappedPtr = downloadStagingPtr else {
            throw VulkanError.invalidDispatch(reason: "Download staging buffer unavailable.")
          }
          try ensureBatchOpenLocked()
          if batchCommandCount > 0 {
            insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
            dirtyReadBuffers.removeAll(keepingCapacity: true)
            dirtyWriteBuffers.removeAll(keepingCapacity: true)
            hasPendingTransferWrite = false
          }

          var dstOffsets: [Int] = []
          dstOffsets.reserveCapacity(chunkEnd - cursor)
          var runningOffset = 0
          for i in cursor..<chunkEnd {
            let item = deviceItems[i]
            dstOffsets.append(runningOffset)
            var region = VkBufferCopy(
              srcOffset: VkDeviceSize(item.offset),
              dstOffset: VkDeviceSize(runningOffset),
              size: VkDeviceSize(item.byteCount)
            )
            vkCmdCopyBuffer(batchCommandBuffer, item.alloc.buffer, dstBuf, 1, &region)
            batchCommandCount += 1
            runningOffset += (item.byteCount + 15) & ~15
          }

          try flushBatchLocked()

          for (localIdx, i) in (cursor..<chunkEnd).enumerated() {
            let item = deviceItems[i]
            let srcStart = mappedPtr.advanced(by: dstOffsets[localIdx])
            outputs[item.index].withUnsafeMutableBytes { dst in
              dst.copyMemory(from: UnsafeRawBufferPointer(start: srcStart, count: item.byteCount))
            }
          }
          queueLock.unlock()
        } catch {
          queueLock.unlock()
          throw error
        }
        if profiling {
          recordTransfer(transferStart, download: chunkRawBytes)
        }
        cursor = chunkEnd
      }

      return outputs
    }

    // MARK: - 内部ヘルパ（PR #16 以降の Compute パイプラインでも共有）

    internal func lookupAllocation(for buffer: DeviceBuffer) throws -> BufferAllocation {
      guard buffer.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: buffer.id)
      }
      bufferLock.lock()
      let alloc = allocations.lookup(buffer.id)
      bufferLock.unlock()
      guard let alloc else {
        throw VulkanError.invalidBufferHandle(id: buffer.id)
      }
      return alloc
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      return (a0.buffer, a1.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      let a2 = allocations.lookup(b2.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      return (a0.buffer, a1.buffer, a2.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      guard b3.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b3.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      let a2 = allocations.lookup(b2.id)
      let a3 = allocations.lookup(b3.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      return (a0.buffer, a1.buffer, a2.buffer, a3.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer,
      _ b4: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      guard b3.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b3.id)
      }
      guard b4.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b4.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      let a2 = allocations.lookup(b2.id)
      let a3 = allocations.lookup(b3.id)
      let a4 = allocations.lookup(b4.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      guard let a4 else { throw VulkanError.invalidBufferHandle(id: b4.id) }
      return (a0.buffer, a1.buffer, a2.buffer, a3.buffer, a4.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer,
      _ b4: DeviceBuffer,
      _ b5: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      guard b3.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b3.id)
      }
      guard b4.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b4.id)
      }
      guard b5.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b5.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      let a2 = allocations.lookup(b2.id)
      let a3 = allocations.lookup(b3.id)
      let a4 = allocations.lookup(b4.id)
      let a5 = allocations.lookup(b5.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      guard let a4 else { throw VulkanError.invalidBufferHandle(id: b4.id) }
      guard let a5 else { throw VulkanError.invalidBufferHandle(id: b5.id) }
      return (a0.buffer, a1.buffer, a2.buffer, a3.buffer, a4.buffer, a5.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer,
      _ b4: DeviceBuffer,
      _ b5: DeviceBuffer,
      _ b6: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer) {
      let bufs = (b0, b1, b2, b3, b4, b5, b6)
      guard
        bufs.0.backendTag == Self.backendTag,
        bufs.1.backendTag == Self.backendTag,
        bufs.2.backendTag == Self.backendTag,
        bufs.3.backendTag == Self.backendTag,
        bufs.4.backendTag == Self.backendTag,
        bufs.5.backendTag == Self.backendTag,
        bufs.6.backendTag == Self.backendTag
      else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      let a2 = allocations.lookup(b2.id)
      let a3 = allocations.lookup(b3.id)
      let a4 = allocations.lookup(b4.id)
      let a5 = allocations.lookup(b5.id)
      let a6 = allocations.lookup(b6.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      guard let a4 else { throw VulkanError.invalidBufferHandle(id: b4.id) }
      guard let a5 else { throw VulkanError.invalidBufferHandle(id: b5.id) }
      guard let a6 else { throw VulkanError.invalidBufferHandle(id: b6.id) }
      return (a0.buffer, a1.buffer, a2.buffer, a3.buffer, a4.buffer, a5.buffer, a6.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer,
      _ b4: DeviceBuffer,
      _ b5: DeviceBuffer,
      _ b6: DeviceBuffer,
      _ b7: DeviceBuffer,
      _ b8: DeviceBuffer,
      _ b9: DeviceBuffer
    ) throws -> (
      VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer,
      VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer
    ) {
      guard
        b0.backendTag == Self.backendTag,
        b1.backendTag == Self.backendTag,
        b2.backendTag == Self.backendTag,
        b3.backendTag == Self.backendTag,
        b4.backendTag == Self.backendTag,
        b5.backendTag == Self.backendTag,
        b6.backendTag == Self.backendTag,
        b7.backendTag == Self.backendTag,
        b8.backendTag == Self.backendTag,
        b9.backendTag == Self.backendTag
      else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      let a2 = allocations.lookup(b2.id)
      let a3 = allocations.lookup(b3.id)
      let a4 = allocations.lookup(b4.id)
      let a5 = allocations.lookup(b5.id)
      let a6 = allocations.lookup(b6.id)
      let a7 = allocations.lookup(b7.id)
      let a8 = allocations.lookup(b8.id)
      let a9 = allocations.lookup(b9.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      guard let a4 else { throw VulkanError.invalidBufferHandle(id: b4.id) }
      guard let a5 else { throw VulkanError.invalidBufferHandle(id: b5.id) }
      guard let a6 else { throw VulkanError.invalidBufferHandle(id: b6.id) }
      guard let a7 else { throw VulkanError.invalidBufferHandle(id: b7.id) }
      guard let a8 else { throw VulkanError.invalidBufferHandle(id: b8.id) }
      guard let a9 else { throw VulkanError.invalidBufferHandle(id: b9.id) }
      return (
        a0.buffer, a1.buffer, a2.buffer, a3.buffer, a4.buffer,
        a5.buffer, a6.buffer, a7.buffer, a8.buffer, a9.buffer
      )
    }

    internal func lookupBuffers16(
      _ b0: DeviceBuffer, _ b1: DeviceBuffer, _ b2: DeviceBuffer, _ b3: DeviceBuffer,
      _ b4: DeviceBuffer, _ b5: DeviceBuffer, _ b6: DeviceBuffer, _ b7: DeviceBuffer,
      _ b8: DeviceBuffer, _ b9: DeviceBuffer, _ b10: DeviceBuffer, _ b11: DeviceBuffer,
      _ b12: DeviceBuffer, _ b13: DeviceBuffer, _ b14: DeviceBuffer, _ b15: DeviceBuffer
    ) throws -> (
      VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer,
      VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer
    ) {
      guard
        b0.backendTag == Self.backendTag, b1.backendTag == Self.backendTag,
        b2.backendTag == Self.backendTag, b3.backendTag == Self.backendTag,
        b4.backendTag == Self.backendTag, b5.backendTag == Self.backendTag,
        b6.backendTag == Self.backendTag, b7.backendTag == Self.backendTag,
        b8.backendTag == Self.backendTag, b9.backendTag == Self.backendTag,
        b10.backendTag == Self.backendTag, b11.backendTag == Self.backendTag,
        b12.backendTag == Self.backendTag, b13.backendTag == Self.backendTag,
        b14.backendTag == Self.backendTag, b15.backendTag == Self.backendTag
      else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      bufferLock.lock()
      let a0 = allocations.lookup(b0.id)
      let a1 = allocations.lookup(b1.id)
      let a2 = allocations.lookup(b2.id)
      let a3 = allocations.lookup(b3.id)
      let a4 = allocations.lookup(b4.id)
      let a5 = allocations.lookup(b5.id)
      let a6 = allocations.lookup(b6.id)
      let a7 = allocations.lookup(b7.id)
      let a8 = allocations.lookup(b8.id)
      let a9 = allocations.lookup(b9.id)
      let a10 = allocations.lookup(b10.id)
      let a11 = allocations.lookup(b11.id)
      let a12 = allocations.lookup(b12.id)
      let a13 = allocations.lookup(b13.id)
      let a14 = allocations.lookup(b14.id)
      let a15 = allocations.lookup(b15.id)
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      guard let a4 else { throw VulkanError.invalidBufferHandle(id: b4.id) }
      guard let a5 else { throw VulkanError.invalidBufferHandle(id: b5.id) }
      guard let a6 else { throw VulkanError.invalidBufferHandle(id: b6.id) }
      guard let a7 else { throw VulkanError.invalidBufferHandle(id: b7.id) }
      guard let a8 else { throw VulkanError.invalidBufferHandle(id: b8.id) }
      guard let a9 else { throw VulkanError.invalidBufferHandle(id: b9.id) }
      guard let a10 else { throw VulkanError.invalidBufferHandle(id: b10.id) }
      guard let a11 else { throw VulkanError.invalidBufferHandle(id: b11.id) }
      guard let a12 else { throw VulkanError.invalidBufferHandle(id: b12.id) }
      guard let a13 else { throw VulkanError.invalidBufferHandle(id: b13.id) }
      guard let a14 else { throw VulkanError.invalidBufferHandle(id: b14.id) }
      guard let a15 else { throw VulkanError.invalidBufferHandle(id: b15.id) }
      return (
        a0.buffer, a1.buffer, a2.buffer, a3.buffer, a4.buffer, a5.buffer, a6.buffer, a7.buffer,
        a8.buffer, a9.buffer, a10.buffer, a11.buffer, a12.buffer, a13.buffer, a14.buffer, a15.buffer
      )
    }

    // MARK: - プライベート低レベル操作

    internal func createRawBuffer(
      byteCount: Int,
      vkUsage: VkBufferUsageFlags,
      preferredMemoryProps: UInt32,
      fallbackMemoryProps: UInt32
    ) throws -> (buffer: VkBuffer, memory: VkDeviceMemory, isHostVisible: Bool) {
      let familyIndices: [UInt32] =
        hasDedicatedTransferQueue ? [computeQueueFamilyIndex, transferQueueFamilyIndex] : []

      var rawBuffer: VkBuffer?
      let bufRes: VkResult = familyIndices.withUnsafeBufferPointer { idxBuf in
        var bufferInfo = VkBufferCreateInfo()
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
        bufferInfo.size = VkDeviceSize(byteCount)
        bufferInfo.usage = vkUsage
        if hasDedicatedTransferQueue {
          // Compute キューと専用 Transfer キューの両方から所有権移行バリアなしで
          // 安全に DMA コピーできるよう CONCURRENT 共有モードで作成する。
          bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT
          bufferInfo.queueFamilyIndexCount = UInt32(idxBuf.count)
          bufferInfo.pQueueFamilyIndices = idxBuf.baseAddress
        } else {
          bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE
        }
        return vkCreateBuffer(device, &bufferInfo, nil, &rawBuffer)
      }
      guard bufRes == VK_SUCCESS, let vkBuffer = rawBuffer else {
        throw VulkanError.vkCallFailed(function: "vkCreateBuffer", code: bufRes.rawValue)
      }

      var memReqs = VkMemoryRequirements()
      vkGetBufferMemoryRequirements(device, vkBuffer, &memReqs)

      let selectedMem: (index: UInt32, flags: UInt32)
      do {
        if let preferred = findMemoryType(
          typeFilter: memReqs.memoryTypeBits,
          requiredProperties: preferredMemoryProps
        ) {
          selectedMem = preferred
        } else if let fallback = findMemoryType(
          typeFilter: memReqs.memoryTypeBits,
          requiredProperties: fallbackMemoryProps
        ) {
          selectedMem = fallback
        } else {
          throw VulkanError.memoryTypeNotFound(requiredProperties: preferredMemoryProps)
        }
      } catch {
        vkDestroyBuffer(device, vkBuffer, nil)
        throw error
      }

      var allocInfo = VkMemoryAllocateInfo()
      allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
      allocInfo.allocationSize = memReqs.size
      allocInfo.memoryTypeIndex = selectedMem.index

      var rawMem: VkDeviceMemory?
      let memRes = vkAllocateMemory(device, &allocInfo, nil, &rawMem)
      guard memRes == VK_SUCCESS, let vkMemory = rawMem else {
        vkDestroyBuffer(device, vkBuffer, nil)
        throw VulkanError.vkCallFailed(function: "vkAllocateMemory", code: memRes.rawValue)
      }

      let bindRes = vkBindBufferMemory(device, vkBuffer, vkMemory, 0)
      guard bindRes == VK_SUCCESS else {
        vkFreeMemory(device, vkMemory, nil)
        vkDestroyBuffer(device, vkBuffer, nil)
        throw VulkanError.vkCallFailed(function: "vkBindBufferMemory", code: bindRes.rawValue)
      }

      let hostVisibleMask =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let isHostVisible = (selectedMem.flags & hostVisibleMask) == hostVisibleMask
      return (vkBuffer, vkMemory, isHostVisible)
    }

    internal func findMemoryType(
      typeFilter: UInt32,
      requiredProperties: UInt32
    ) -> (index: UInt32, flags: UInt32)? {
      var memProps = VkPhysicalDeviceMemoryProperties()
      vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps)

      return withUnsafeBytes(of: memProps.memoryTypes) { raw in
        let types = raw.bindMemory(to: VkMemoryType.self)
        for i in 0..<Int(memProps.memoryTypeCount) {
          let bitSupported = (typeFilter & (1 << UInt32(i))) != 0
          let flags = types[i].propertyFlags
          if bitSupported && (flags & requiredProperties) == requiredProperties {
            return (UInt32(i), flags)
          }
        }
        return nil
      }
    }

    internal func mapAndWrite(
      memory: VkDeviceMemory,
      offset: Int,
      data: UnsafeRawBufferPointer
    ) throws {
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(
        device,
        memory,
        VkDeviceSize(offset),
        VkDeviceSize(data.count),
        0,
        &mapped
      )
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        throw VulkanError.vkCallFailed(function: "vkMapMemory", code: mapRes.rawValue)
      }
      if let srcBase = data.baseAddress {
        UnsafeMutableRawBufferPointer(start: ptr, count: data.count)
          .copyMemory(from: UnsafeRawBufferPointer(start: srcBase, count: data.count))
      }
      vkUnmapMemory(device, memory)
    }

    internal func mapAndZero(
      memory: VkDeviceMemory,
      offset: Int,
      byteCount: Int
    ) throws {
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(
        device,
        memory,
        VkDeviceSize(offset),
        VkDeviceSize(byteCount),
        0,
        &mapped
      )
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        throw VulkanError.vkCallFailed(function: "vkMapMemory", code: mapRes.rawValue)
      }
      memset(ptr, 0, byteCount)
      vkUnmapMemory(device, memory)
    }

    internal func mapAndRead(
      memory: VkDeviceMemory,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(
        device,
        memory,
        VkDeviceSize(offset),
        VkDeviceSize(dest.count),
        0,
        &mapped
      )
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        throw VulkanError.vkCallFailed(function: "vkMapMemory", code: mapRes.rawValue)
      }
      dest.copyMemory(from: UnsafeRawBufferPointer(start: ptr, count: dest.count))
      vkUnmapMemory(device, memory)
    }

    internal func copyRawBuffer(
      src: VkBuffer,
      srcOffset: UInt64,
      dst: VkBuffer,
      dstOffset: UInt64,
      size: UInt64
    ) throws {
      try submitSingleTimeCommands { cmd in
        var region = VkBufferCopy(
          srcOffset: VkDeviceSize(srcOffset),
          dstOffset: VkDeviceSize(dstOffset),
          size: VkDeviceSize(size)
        )
        vkCmdCopyBuffer(cmd, src, dst, 1, &region)
      }
    }

  }
#endif
