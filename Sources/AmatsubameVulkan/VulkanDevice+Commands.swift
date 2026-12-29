import AmatsubameBackend

import AmatsubameCore

import Foundation

#if canImport(CVulkan)
  import CVulkan

  // VulkanDevice のバッチコマンド記録・ハザードバリア・フラッシュ・GPU タイムスタンプ計測。
  extension VulkanDevice {
    // MARK: - バッチコマンド記録・フラッシュ（queueLock 保護）

    internal func insertFullPipelineBarrier(
      cmd: VkCommandBuffer,
      includeTransfer: Bool = false,
      includeIndirect: Bool = false
    ) {
      var barrier = VkMemoryBarrier()
      barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER
      let srcStage: VkPipelineStageFlags
      let dstStage: VkPipelineStageFlags
      if includeTransfer {
        // vkCmdCopyBuffer（Transfer/Copy Engine）と Compute Shader 間のメモリ可視性を
        // Blackwell 等の実機ドライバでも取りこぼさないよう ALL_COMMANDS + MEMORY バリアで確実に同期する。
        barrier.srcAccessMask = VkAccessFlags(VK_ACCESS_MEMORY_WRITE_BIT.rawValue)
        barrier.dstAccessMask = VkAccessFlags(
          VK_ACCESS_MEMORY_READ_BIT.rawValue | VK_ACCESS_MEMORY_WRITE_BIT.rawValue
        )
        srcStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.rawValue)
        dstStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.rawValue)
      } else if includeIndirect {
        // vkCmdDispatchIndirect の引数バッファ（前段 Compute Shader 書出）を DRAW_INDIRECT ステージへ可視化する。
        barrier.srcAccessMask = VkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT.rawValue)
        barrier.dstAccessMask = VkAccessFlags(
          VK_ACCESS_SHADER_READ_BIT.rawValue
            | VK_ACCESS_SHADER_WRITE_BIT.rawValue
            | VK_ACCESS_INDIRECT_COMMAND_READ_BIT.rawValue
        )
        srcStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT.rawValue)
        dstStage = VkPipelineStageFlags(
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT.rawValue
            | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT.rawValue
        )
      } else {
        barrier.srcAccessMask = VkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT.rawValue)
        barrier.dstAccessMask = VkAccessFlags(
          VK_ACCESS_SHADER_READ_BIT.rawValue | VK_ACCESS_SHADER_WRITE_BIT.rawValue
        )
        srcStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT.rawValue)
        dstStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT.rawValue)
      }
      vkCmdPipelineBarrier(
        cmd,
        srcStage,
        dstStage,
        0,
        1,
        &barrier,
        0,
        nil,
        0,
        nil
      )
    }

    private func finalizeCompletedSlotLocked(_ slot: Int, collectTiming: Bool) {
      slotInFlight[slot] = false
      if collectTiming, let qp = timestampQueryPool, !slotTimingEntries[slot].isEmpty {
        let entries = slotTimingEntries[slot]
        slotTimingEntries[slot].removeAll(keepingCapacity: true)
        let firstQ = UInt32(slot * Self.queriesPerSlot)
        let queryCount = UInt32(entries.count * 2)
        var results = [UInt64](repeating: 0, count: Int(queryCount))
        let qRes = results.withUnsafeMutableBytes { raw in
          vkGetQueryPoolResults(
            device, qp, firstQ, queryCount, raw.count, raw.baseAddress,
            VkDeviceSize(MemoryLayout<UInt64>.stride),
            VkQueryResultFlags(VK_QUERY_RESULT_64_BIT.rawValue | VK_QUERY_RESULT_WAIT_BIT.rawValue)
          )
        }
        if qRes == VK_SUCCESS {
          let nsToMs = timestampPeriodNs * 1e-6
          profileLock.withLock {
            for (idx, entry) in entries.enumerated() {
              let t0 = results[idx * 2]
              let t1 = results[idx * 2 + 1]
              let ms = t1 >= t0 ? Double(t1 - t0) * nsToMs : 0
              let prev = gpuTimingTotals[entry.name] ?? (0, 0)
              gpuTimingTotals[entry.name] = (prev.calls + 1, prev.ms + ms)
            }
          }
        }
      } else {
        slotTimingEntries[slot].removeAll(keepingCapacity: true)
      }
      let toRelease = slotPendingReleases[slot]
      slotPendingReleases[slot].removeAll(keepingCapacity: true)
      slotTouchedBuffers[slot].removeAll(keepingCapacity: true)
      for alloc in toRelease {
        recycleOrDestroyAllocation(alloc)
      }
    }

    internal func waitSlotLocked(_ slot: Int) throws {
      guard slotInFlight[slot] else { return }
      var fenceOpt: VkFence? = submitFences[slot]
      let waitStart = profiling ? BackendProfileCounters.seconds : 0
      let waitRes = vkWaitForFences(device, 1, &fenceOpt, VkBool32(VK_TRUE), UInt64.max)
      if profiling {
        let elapsed = (BackendProfileCounters.seconds - waitStart) * 1000
        profileLock.withLock {
          counters.fenceWaits += 1
          counters.fenceWaitMs += elapsed
        }
      }
      finalizeCompletedSlotLocked(slot, collectTiming: waitRes == VK_SUCCESS)
      guard waitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkWaitForFences", code: waitRes.rawValue)
      }
    }

    // 2 スロット同時飛行時（例: GPU 0 の kickAfterLayer 先行投入＋末尾提出）の完了待ちを
    // 単一の vkWaitForFences(fenceCount=2, waitAll=VK_TRUE) へ統合し、毎トークンのフェンス待機往復を 1 回へ削減する。
    internal func waitSlotsLocked(_ primary: Int, _ secondary: Int) throws {
      let pInFlight = slotInFlight[primary]
      let sInFlight = primary != secondary && slotInFlight[secondary]
      if pInFlight && sInFlight {
        var fences: (VkFence?, VkFence?) = (submitFences[primary], submitFences[secondary])
        let waitStart = profiling ? BackendProfileCounters.seconds : 0
        let waitRes = withUnsafePointer(to: &fences) { ptr in
          ptr.withMemoryRebound(to: VkFence?.self, capacity: 2) { fencePtr in
            vkWaitForFences(device, 2, fencePtr, VkBool32(VK_TRUE), UInt64.max)
          }
        }
        if profiling {
          let elapsed = (BackendProfileCounters.seconds - waitStart) * 1000
          profileLock.withLock {
            counters.fenceWaits += 1
            counters.fenceWaitMs += elapsed
          }
        }
        let ok = waitRes == VK_SUCCESS
        finalizeCompletedSlotLocked(secondary, collectTiming: ok)
        finalizeCompletedSlotLocked(primary, collectTiming: ok)
        guard ok else {
          throw VulkanError.vkCallFailed(function: "vkWaitForFences", code: waitRes.rawValue)
        }
      } else if pInFlight {
        try waitSlotLocked(primary)
      } else if sInFlight {
        try waitSlotLocked(secondary)
      }
    }

    internal func ensureBatchOpenLocked() throws {
      if batchActive { return }
      if slotInFlight[activeBatchSlot] {
        try waitSlotLocked(activeBatchSlot)
      }
      let cmd = batchCommandBuffer
      let resetRes = vkResetCommandBuffer(cmd, 0)
      guard resetRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkResetCommandBuffer", code: resetRes.rawValue)
      }
      var beginInfo = VkCommandBufferBeginInfo()
      beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
      beginInfo.flags = VkCommandBufferUsageFlags(
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT.rawValue
      )
      let beginRes = vkBeginCommandBuffer(cmd, &beginInfo)
      guard beginRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkBeginCommandBuffer", code: beginRes.rawValue)
      }
      batchActive = true
      batchCommandCount = 0
      uploadStagingCursor = 0
      dirtyReadBuffers.removeAll(keepingCapacity: true)
      dirtyWriteBuffers.removeAll(keepingCapacity: true)
      hasPendingTransferWrite = false
      if let qp = timestampQueryPool {
        slotTimingEntries[activeBatchSlot].removeAll(keepingCapacity: true)
        vkCmdResetQueryPool(
          cmd, qp, UInt32(activeBatchSlot * Self.queriesPerSlot), UInt32(Self.queriesPerSlot))
      }
      // 前スロットが GPU で飛行中の場合、先頭にバリアを置いてサブミッション間 RAW/WAW 整合性（間接ディスパッチ含む）を保証する。
      if slotInFlight[1 - activeBatchSlot] {
        insertFullPipelineBarrier(cmd: cmd, includeTransfer: true, includeIndirect: true)
      }
    }

    internal func submitActiveBatchNonBlockingLocked() throws {
      guard batchActive else { return }
      let slot = activeBatchSlot
      let cmd = batchCommandBuffers[slot]
      let endRes = vkEndCommandBuffer(cmd)
      batchActive = false
      batchCommandCount = 0
      uploadStagingCursor = 0
      dirtyReadBuffers.removeAll(keepingCapacity: true)
      dirtyWriteBuffers.removeAll(keepingCapacity: true)
      hasPendingTransferWrite = false
      guard endRes == VK_SUCCESS else {
        pendingPreSubmitHook = nil
        throw VulkanError.vkCallFailed(function: "vkEndCommandBuffer", code: endRes.rawValue)
      }

      // 遅延ステージングアップロードが設定されている場合、vkQueueSubmit 直前で前段 GPU 完了待ちと
      // HOST_COHERENT ステージング書込を完結させる。
      if let hook = pendingPreSubmitHook {
        pendingPreSubmitHook = nil
        try hook()
      }

      var fenceOpt: VkFence? = submitFences[slot]
      let resetRes = vkResetFences(device, 1, &fenceOpt)
      guard resetRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkResetFences", code: resetRes.rawValue)
      }

      var cmdOpt: VkCommandBuffer? = cmd
      let submitRes: VkResult = withUnsafePointer(to: &cmdOpt) { cmdPtr in
        var submitInfo = VkSubmitInfo()
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO
        submitInfo.commandBufferCount = 1
        submitInfo.pCommandBuffers = cmdPtr
        return vkQueueSubmit(computeQueue, 1, &submitInfo, submitFences[slot])
      }
      if profiling && submitRes == VK_SUCCESS {
        profileLock.withLock { counters.queueSubmits += 1 }
      }
      guard submitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkQueueSubmit", code: submitRes.rawValue)
      }
      slotInFlight[slot] = true
    }

    // 記録済み GPU バッチをフェンス待ちせず即座に投入し、次スロットへ切り替える（CPU 並列処理との重複実行用）。
    public func kickPendingWork() throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      // 遅延ステージングアップロード待ちのバッチは全コマンドを 1 バッチへまとめて記録し、
      // 最終フラッシュ直前に前段 GPU から受け取って 1 回の vkQueueSubmit で即投入する。
      guard batchActive, pendingPreSubmitHook == nil else { return }
      try submitActiveBatchNonBlockingLocked()
      activeBatchSlot = 1 - activeBatchSlot
      slotEpochs[activeBatchSlot] &+= 1
    }

    // 遅延ステージングアップロード付きバッチを、前段 GPU からのコピーを完了させた直後に
    // 非ブロッキング投入して次スロットへ切り替える（マルチ GPU チャンク Prefill 並列重複用）。
    public func submitDeferredBatchNonBlocking() throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      guard batchActive else { return }
      try submitActiveBatchNonBlockingLocked()
      activeBatchSlot = 1 - activeBatchSlot
      slotEpochs[activeBatchSlot] &+= 1
    }

    internal func flushBatchLocked() throws {
      let submittedSlot = activeBatchSlot
      if batchActive {
        try submitActiveBatchNonBlockingLocked()
      }
      let otherSlot = 1 - submittedSlot
      try waitSlotsLocked(submittedSlot, otherSlot)
      slotEpochs[activeBatchSlot] &+= 1
    }

    public func flushPendingCommands() throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      try flushBatchLocked()
    }

    // VK_KHR_push_descriptor 利用時のゼロヒープ確保バッチディスパッチ高速経路。
    // [VkBuffer] 配列やクロージャのヒープ確保を完全に排除し、毎トークン約 800 回の CPU 記録時間を短縮する。
    internal func recordBatchedPushDispatch(
      label: String,
      pipeline: VkPipeline,
      pipelineLayout: VkPipelineLayout,
      buffers: UnsafeBufferPointer<VkBuffer>,
      writeMask: UInt32,
      pushConstants: UnsafeRawPointer?,
      pushConstantSize: Int,
      groupCountX: UInt32,
      groupCountY: UInt32,
      groupCountZ: UInt32,
      indirectBuffer: VkBuffer? = nil,
      indirectOffset: UInt64 = 0
    ) throws {
      guard let pushDescFn = cmdPushDescriptorSetKHR else {
        throw VulkanError.invalidDispatch(reason: "VK_KHR_push_descriptor is unavailable.")
      }
      queueLock.lock()
      defer { queueLock.unlock() }

      if batchCommandCount >= maxBatchCommands {
        try flushBatchLocked()
      }
      try ensureBatchOpenLocked()

      let count = buffers.count
      var needsBarrier = false
      if !dirtyWriteBuffers.isEmpty || !dirtyReadBuffers.isEmpty {
        for idx in 0..<count {
          let key = UInt(bitPattern: buffers[idx])
          let isWrite = (writeMask & (1 << UInt32(idx))) != 0
          if isWrite {
            if dirtyWriteBuffers.contains(key) || dirtyReadBuffers.contains(key) {
              needsBarrier = true
              break
            }
          } else {
            if dirtyWriteBuffers.contains(key) {
              needsBarrier = true
              break
            }
          }
        }
      }
      let needsIndirectBarrier: Bool
      if let indBuf = indirectBuffer {
        needsIndirectBarrier =
          dirtyWriteBuffers.contains(UInt(bitPattern: indBuf)) || hasPendingTransferWrite
      } else {
        needsIndirectBarrier = false
      }
      if !needsBarrier && needsIndirectBarrier {
        needsBarrier = true
      }
      if needsBarrier {
        insertFullPipelineBarrier(
          cmd: batchCommandBuffer,
          includeTransfer: hasPendingTransferWrite,
          includeIndirect: needsIndirectBarrier
        )
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }

      let cmd = batchCommandBuffer
      var timingQueryEnd: UInt32? = nil
      if let qp = timestampQueryPool, !label.isEmpty,
        slotTimingEntries[activeBatchSlot].count * 2 + 2 <= Self.queriesPerSlot
      {
        insertFullPipelineBarrier(cmd: cmd, includeTransfer: true)
        let qStart = UInt32(
          activeBatchSlot * Self.queriesPerSlot + slotTimingEntries[activeBatchSlot].count * 2)
        let qEnd = qStart + 1
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, qStart)
        slotTimingEntries[activeBatchSlot].append((label, qStart, qEnd))
        timingQueryEnd = qEnd
      }

      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
      withUnsafeTemporaryAllocation(of: VkDescriptorBufferInfo.self, capacity: count) { infoBuf in
        withUnsafeTemporaryAllocation(of: VkWriteDescriptorSet.self, capacity: count) { writeBuf in
          for idx in 0..<count {
            infoBuf[idx] = VkDescriptorBufferInfo(
              buffer: buffers[idx],
              offset: 0,
              range: UInt64.max
            )
            var w = VkWriteDescriptorSet()
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
            w.dstBinding = UInt32(idx)
            w.descriptorCount = 1
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
            w.pBufferInfo = UnsafePointer(infoBuf.baseAddress!.advanced(by: idx))
            writeBuf[idx] = w
          }
          pushDescFn(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout,
            0,
            UInt32(count),
            writeBuf.baseAddress
          )
        }
      }
      if pushConstantSize > 0, let pcPtr = pushConstants {
        vkCmdPushConstants(
          cmd,
          pipelineLayout,
          VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT.rawValue),
          0,
          UInt32(pushConstantSize),
          pcPtr
        )
      }
      if let indBuf = indirectBuffer {
        vkCmdDispatchIndirect(cmd, indBuf, indirectOffset)
      } else {
        vkCmdDispatch(cmd, groupCountX, groupCountY, groupCountZ)
      }

      if let qp = timestampQueryPool, let qEnd = timingQueryEnd {
        insertFullPipelineBarrier(cmd: cmd, includeTransfer: true)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qEnd)
      }

      for idx in 0..<count {
        let key = UInt(bitPattern: buffers[idx])
        slotTouchedBuffers[activeBatchSlot].insert(key)
        let isWrite = (writeMask & (1 << UInt32(idx))) != 0
        if isWrite {
          if !dirtyWriteBuffers.contains(key) { dirtyWriteBuffers.append(key) }
        } else {
          if !dirtyReadBuffers.contains(key) { dirtyReadBuffers.append(key) }
        }
      }
      if let indBuf = indirectBuffer {
        let key = UInt(bitPattern: indBuf)
        slotTouchedBuffers[activeBatchSlot].insert(key)
        if !dirtyReadBuffers.contains(key) { dirtyReadBuffers.append(key) }
      }
      batchCommandCount += 1
    }

    // パイプラインのディスクリプタリングとコマンド記録を単一の queueLock 下で原子的かつバッチ実行する。
    internal func recordBatchedCompute(
      label: String = "",
      buffers: [VkBuffer],
      writeMask: UInt32,
      indirectBuffer: VkBuffer? = nil,
      _ record: (VkCommandBuffer, Int, UInt64, () throws -> (Int, UInt64)) throws -> Void
    ) throws {
      queueLock.lock()
      defer { queueLock.unlock() }

      if batchCommandCount >= maxBatchCommands {
        try flushBatchLocked()
      }
      let flushCallback: () throws -> (Int, UInt64) = {
        try self.flushBatchLocked()
        try self.ensureBatchOpenLocked()
        return (self.activeBatchSlot, self.slotEpochs[self.activeBatchSlot])
      }
      try ensureBatchOpenLocked()

      var needsBarrier = false
      if !dirtyWriteBuffers.isEmpty || !dirtyReadBuffers.isEmpty {
        for (idx, buf) in buffers.enumerated() {
          let key = UInt(bitPattern: buf)
          let isWrite = (writeMask & (1 << UInt32(idx))) != 0
          if isWrite {
            if dirtyWriteBuffers.contains(key) || dirtyReadBuffers.contains(key) {
              needsBarrier = true
              break
            }
          } else {
            if dirtyWriteBuffers.contains(key) {
              needsBarrier = true
              break
            }
          }
        }
      }
      let needsIndirectBarrier: Bool
      if let indBuf = indirectBuffer {
        needsIndirectBarrier =
          dirtyWriteBuffers.contains(UInt(bitPattern: indBuf)) || hasPendingTransferWrite
      } else {
        needsIndirectBarrier = false
      }
      if !needsBarrier && needsIndirectBarrier {
        needsBarrier = true
      }
      if needsBarrier {
        insertFullPipelineBarrier(
          cmd: batchCommandBuffer,
          includeTransfer: hasPendingTransferWrite,
          includeIndirect: needsIndirectBarrier
        )
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }

      var timingQueryEnd: UInt32? = nil
      if let qp = timestampQueryPool, !label.isEmpty,
        slotTimingEntries[activeBatchSlot].count * 2 + 2 <= Self.queriesPerSlot
      {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        let qStart = UInt32(
          activeBatchSlot * Self.queriesPerSlot + slotTimingEntries[activeBatchSlot].count * 2)
        let qEnd = qStart + 1
        vkCmdWriteTimestamp(batchCommandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, qStart)
        slotTimingEntries[activeBatchSlot].append((label, qStart, qEnd))
        timingQueryEnd = qEnd
      }

      try record(batchCommandBuffer, activeBatchSlot, slotEpochs[activeBatchSlot], flushCallback)

      if let qp = timestampQueryPool, let qEnd = timingQueryEnd {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        vkCmdWriteTimestamp(batchCommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qEnd)
      }

      for (idx, buf) in buffers.enumerated() {
        let key = UInt(bitPattern: buf)
        slotTouchedBuffers[activeBatchSlot].insert(key)
        let isWrite = (writeMask & (1 << UInt32(idx))) != 0
        if isWrite {
          if !dirtyWriteBuffers.contains(key) { dirtyWriteBuffers.append(key) }
        } else {
          if !dirtyReadBuffers.contains(key) { dirtyReadBuffers.append(key) }
        }
      }
      if let indBuf = indirectBuffer {
        let key = UInt(bitPattern: indBuf)
        slotTouchedBuffers[activeBatchSlot].insert(key)
        if !dirtyReadBuffers.contains(key) { dirtyReadBuffers.append(key) }
      }
      batchCommandCount += 1
    }

    internal func submitSingleTimeCommands(
      _ record: (VkCommandBuffer) throws -> Void
    ) throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      if batchActive || hasAnyInFlight {
        try flushBatchLocked()
      }

      var allocInfo = VkCommandBufferAllocateInfo()
      allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
      allocInfo.commandPool = commandPool
      allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY
      allocInfo.commandBufferCount = 1

      var rawCmd: VkCommandBuffer?
      let allocRes = vkAllocateCommandBuffers(device, &allocInfo, &rawCmd)
      guard allocRes == VK_SUCCESS, let cmd = rawCmd else {
        throw VulkanError.vkCallFailed(
          function: "vkAllocateCommandBuffers",
          code: allocRes.rawValue
        )
      }
      defer {
        var mutableCmd: VkCommandBuffer? = cmd
        vkFreeCommandBuffers(device, commandPool, 1, &mutableCmd)
      }

      var beginInfo = VkCommandBufferBeginInfo()
      beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
      beginInfo.flags = VkCommandBufferUsageFlags(
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT.rawValue
      )
      let beginRes = vkBeginCommandBuffer(cmd, &beginInfo)
      guard beginRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkBeginCommandBuffer", code: beginRes.rawValue)
      }

      try record(cmd)

      let endRes = vkEndCommandBuffer(cmd)
      guard endRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkEndCommandBuffer", code: endRes.rawValue)
      }

      var fenceOpt: VkFence? = submitFences[0]
      let resetRes = vkResetFences(device, 1, &fenceOpt)
      guard resetRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkResetFences", code: resetRes.rawValue)
      }

      var cmdOpt: VkCommandBuffer? = cmd
      let submitRes: VkResult = withUnsafePointer(to: &cmdOpt) { cmdPtr in
        var submitInfo = VkSubmitInfo()
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO
        submitInfo.commandBufferCount = 1
        submitInfo.pCommandBuffers = cmdPtr
        return vkQueueSubmit(computeQueue, 1, &submitInfo, submitFences[0])
      }
      if profiling && submitRes == VK_SUCCESS {
        profileLock.withLock { counters.queueSubmits += 1 }
      }
      guard submitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkQueueSubmit", code: submitRes.rawValue)
      }

      let waitStart = profiling ? BackendProfileCounters.seconds : 0
      let waitRes = vkWaitForFences(device, 1, &fenceOpt, VkBool32(VK_TRUE), UInt64.max)
      if profiling {
        let elapsed = (BackendProfileCounters.seconds - waitStart) * 1000
        profileLock.withLock {
          counters.fenceWaits += 1
          counters.fenceWaitMs += elapsed
        }
      }
      guard waitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkWaitForFences", code: waitRes.rawValue)
      }
    }

  }
#endif
