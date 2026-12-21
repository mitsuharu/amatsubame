import AmatsubameBackend
import Foundation

#if canImport(CVulkan)
  import CVulkan
#endif

// 非同期 DMA 転送の完了待ちに使うチケットハンドル。
public struct VulkanTransferTicket: Sendable, Hashable {
  public let slotIndex: Int
  public let byteCount: Int

  public init(slotIndex: Int, byteCount: Int) {
    self.slotIndex = slotIndex
    self.byteCount = byteCount
  }
}

// Pinned Staging Ring の転送統計。
public struct VulkanStagingStats: Sendable, Equatable {
  public let transfersSubmitted: UInt64
  public let bytesTransferred: UInt64
  public let slotCount: Int
  public let slotBytes: Int
  public let usesDedicatedTransferQueue: Bool

  public init(
    transfersSubmitted: UInt64,
    bytesTransferred: UInt64,
    slotCount: Int,
    slotBytes: Int,
    usesDedicatedTransferQueue: Bool
  ) {
    self.transfersSubmitted = transfersSubmitted
    self.bytesTransferred = bytesTransferred
    self.slotCount = slotCount
    self.slotBytes = slotBytes
    self.usesDedicatedTransferQueue = usesDedicatedTransferQueue
  }
}

#if canImport(CVulkan)

  // 永続マップ済み（Persistently Mapped）HOST_VISIBLE | HOST_COHERENT バッファ群で構成する
  // 非同期 PCIe DMA 転送用ステージングリング。
  // 専用 Transfer Queue がある GPU（RTX 4070 等）では Compute と並行して重みスラブを転送できる。
  public final class VulkanStagingRing: @unchecked Sendable {
    private struct RingSlot {
      let buffer: VkBuffer
      let memory: VkDeviceMemory
      let mappedPtr: UnsafeMutableRawPointer
      let commandBuffer: VkCommandBuffer
      let fence: VkFence
    }

    public let slotCount: Int
    public let slotBytes: Int

    private let device: VulkanDevice
    private let slots: [RingSlot]
    private let ringLock = NSLock()
    private var nextSlotIndex: Int = 0
    private var transfersSubmitted: UInt64 = 0
    private var bytesTransferred: UInt64 = 0

    public init(
      device: VulkanDevice,
      slotCount: Int = 4,
      slotBytes: Int = 4 * 1024 * 1024
    ) throws {
      guard slotCount > 0, slotBytes >= 4 else {
        throw VulkanError.invalidDispatch(
          reason: "VulkanStagingRing requires slotCount > 0 and slotBytes >= 4."
        )
      }
      self.device = device
      self.slotCount = slotCount
      self.slotBytes = (slotBytes + 3) & ~3

      let vkDev = device.device
      let hostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let usage = VkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_SRC_BIT.rawValue)

      var createdSlots: [RingSlot] = []
      createdSlots.reserveCapacity(slotCount)

      do {
        for _ in 0..<slotCount {
          let raw = try device.createRawBuffer(
            byteCount: self.slotBytes,
            vkUsage: usage,
            preferredMemoryProps: hostProps,
            fallbackMemoryProps: hostProps
          )

          var mapped: UnsafeMutableRawPointer?
          let mapRes = vkMapMemory(vkDev, raw.memory, 0, VkDeviceSize(self.slotBytes), 0, &mapped)
          guard mapRes == VK_SUCCESS, let ptr = mapped else {
            vkDestroyBuffer(vkDev, raw.buffer, nil)
            vkFreeMemory(vkDev, raw.memory, nil)
            throw VulkanError.vkCallFailed(
              function: "vkMapMemory(stagingRing)",
              code: mapRes.rawValue
            )
          }

          var allocInfo = VkCommandBufferAllocateInfo()
          allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
          allocInfo.commandPool = device.transferCommandPool
          allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY
          allocInfo.commandBufferCount = 1

          var rawCmd: VkCommandBuffer?
          let cmdRes = vkAllocateCommandBuffers(vkDev, &allocInfo, &rawCmd)
          guard cmdRes == VK_SUCCESS, let cmd = rawCmd else {
            vkUnmapMemory(vkDev, raw.memory)
            vkDestroyBuffer(vkDev, raw.buffer, nil)
            vkFreeMemory(vkDev, raw.memory, nil)
            throw VulkanError.vkCallFailed(
              function: "vkAllocateCommandBuffers(stagingRing)",
              code: cmdRes.rawValue
            )
          }

          var fenceInfo = VkFenceCreateInfo()
          fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
          fenceInfo.flags = VkFenceCreateFlags(VK_FENCE_CREATE_SIGNALED_BIT.rawValue)
          var rawFence: VkFence?
          let fenceRes = vkCreateFence(vkDev, &fenceInfo, nil, &rawFence)
          guard fenceRes == VK_SUCCESS, let fence = rawFence else {
            var cmdOpt: VkCommandBuffer? = cmd
            vkFreeCommandBuffers(vkDev, device.transferCommandPool, 1, &cmdOpt)
            vkUnmapMemory(vkDev, raw.memory)
            vkDestroyBuffer(vkDev, raw.buffer, nil)
            vkFreeMemory(vkDev, raw.memory, nil)
            throw VulkanError.vkCallFailed(
              function: "vkCreateFence(stagingRing)",
              code: fenceRes.rawValue
            )
          }

          createdSlots.append(
            RingSlot(
              buffer: raw.buffer,
              memory: raw.memory,
              mappedPtr: ptr,
              commandBuffer: cmd,
              fence: fence
            )
          )
        }
      } catch {
        for slot in createdSlots {
          var cmdOpt: VkCommandBuffer? = slot.commandBuffer
          vkDestroyFence(vkDev, slot.fence, nil)
          vkFreeCommandBuffers(vkDev, device.transferCommandPool, 1, &cmdOpt)
          vkUnmapMemory(vkDev, slot.memory)
          vkDestroyBuffer(vkDev, slot.buffer, nil)
          vkFreeMemory(vkDev, slot.memory, nil)
        }
        throw error
      }

      self.slots = createdSlots
    }

    deinit {
      let vkDev = device.device
      vkDeviceWaitIdle(vkDev)
      for slot in slots {
        var cmdOpt: VkCommandBuffer? = slot.commandBuffer
        vkDestroyFence(vkDev, slot.fence, nil)
        vkFreeCommandBuffers(vkDev, device.transferCommandPool, 1, &cmdOpt)
        vkUnmapMemory(vkDev, slot.memory)
        vkDestroyBuffer(vkDev, slot.buffer, nil)
        vkFreeMemory(vkDev, slot.memory, nil)
      }
    }

    // 非同期 DMA コピーを Transfer Queue へ投入し、完了待ちチケットを即座に返す。
    public func enqueueUpload(
      _ data: UnsafeRawBufferPointer,
      to destination: DeviceBuffer,
      dstOffset: Int = 0
    ) throws -> VulkanTransferTicket {
      let dstAlloc = try device.lookupAllocation(for: destination)
      let (end, overflow) = dstOffset.addingReportingOverflow(data.count)
      guard dstOffset >= 0, !overflow, end <= dstAlloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: dstOffset,
          length: data.count,
          capacity: dstAlloc.logicalByteCount
        )
      }
      guard data.count <= slotBytes else {
        throw VulkanError.outOfBoundsAccess(
          offset: 0,
          length: data.count,
          capacity: slotBytes
        )
      }
      if data.isEmpty {
        return VulkanTransferTicket(slotIndex: 0, byteCount: 0)
      }

      // 退避スラブへ Transfer Queue から上書きする前に、未完了の Compute バッチを確定させて競合を防ぐ。
      try device.flushPendingCommands()

      ringLock.lock()
      defer { ringLock.unlock() }

      let slotIdx = nextSlotIndex
      nextSlotIndex = (nextSlotIndex + 1) % slotCount
      let slot = slots[slotIdx]
      let vkDev = device.device

      // このスロットの前回転送がまだ完了していなければ待機して上書き競合を防ぐ。
      var fenceOpt: VkFence? = slot.fence
      let waitRes = vkWaitForFences(vkDev, 1, &fenceOpt, VkBool32(VK_TRUE), UInt64.max)
      guard waitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkWaitForFences(stagingRing)",
          code: waitRes.rawValue
        )
      }

      // 永続マップ領域へコピー（vkMapMemory/vkUnmapMemory のシステムコール不要）
      if let srcBase = data.baseAddress {
        UnsafeMutableRawBufferPointer(start: slot.mappedPtr, count: data.count)
          .copyMemory(from: UnsafeRawBufferPointer(start: srcBase, count: data.count))
      }

      let resetFenceRes = vkResetFences(vkDev, 1, &fenceOpt)
      guard resetFenceRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkResetFences(stagingRing)",
          code: resetFenceRes.rawValue
        )
      }

      let resetCmdRes = vkResetCommandBuffer(slot.commandBuffer, 0)
      guard resetCmdRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkResetCommandBuffer(stagingRing)",
          code: resetCmdRes.rawValue
        )
      }

      var beginInfo = VkCommandBufferBeginInfo()
      beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
      beginInfo.flags = VkCommandBufferUsageFlags(
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT.rawValue
      )
      let beginRes = vkBeginCommandBuffer(slot.commandBuffer, &beginInfo)
      guard beginRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkBeginCommandBuffer(stagingRing)",
          code: beginRes.rawValue
        )
      }

      var region = VkBufferCopy(
        srcOffset: 0,
        dstOffset: VkDeviceSize(dstOffset),
        size: VkDeviceSize(data.count)
      )
      vkCmdCopyBuffer(slot.commandBuffer, slot.buffer, dstAlloc.buffer, 1, &region)

      let endRes = vkEndCommandBuffer(slot.commandBuffer)
      guard endRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkEndCommandBuffer(stagingRing)",
          code: endRes.rawValue
        )
      }

      device.transferQueueLock.lock()
      var cmdOpt: VkCommandBuffer? = slot.commandBuffer
      let submitRes: VkResult = withUnsafePointer(to: &cmdOpt) { cmdPtr in
        var submitInfo = VkSubmitInfo()
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO
        submitInfo.commandBufferCount = 1
        submitInfo.pCommandBuffers = cmdPtr
        return vkQueueSubmit(device.transferQueue, 1, &submitInfo, slot.fence)
      }
      device.transferQueueLock.unlock()

      guard submitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkQueueSubmit(transfer)",
          code: submitRes.rawValue
        )
      }

      transfersSubmitted += 1
      bytesTransferred += UInt64(data.count)
      return VulkanTransferTicket(slotIndex: slotIdx, byteCount: data.count)
    }

    public func wait(_ ticket: VulkanTransferTicket) throws {
      guard ticket.byteCount > 0 else { return }
      guard ticket.slotIndex >= 0, ticket.slotIndex < slotCount else {
        throw VulkanError.invalidDispatch(
          reason: "Invalid transfer ticket slot \(ticket.slotIndex)."
        )
      }
      var fenceOpt: VkFence? = slots[ticket.slotIndex].fence
      let res = vkWaitForFences(device.device, 1, &fenceOpt, VkBool32(VK_TRUE), UInt64.max)
      guard res == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkWaitForFences(ticket)", code: res.rawValue)
      }
    }

    public func waitAll() throws {
      var fences: [VkFence?] = slots.map { $0.fence }
      let res = vkWaitForFences(
        device.device,
        UInt32(fences.count),
        &fences,
        VkBool32(VK_TRUE),
        UInt64.max
      )
      guard res == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkWaitForFences(waitAll)", code: res.rawValue)
      }
    }

    public func uploadSync(
      _ data: UnsafeRawBufferPointer,
      to destination: DeviceBuffer,
      dstOffset: Int = 0
    ) throws {
      let ticket = try enqueueUpload(data, to: destination, dstOffset: dstOffset)
      try wait(ticket)
    }

    public func stats() -> VulkanStagingStats {
      ringLock.lock()
      defer { ringLock.unlock() }
      return VulkanStagingStats(
        transfersSubmitted: transfersSubmitted,
        bytesTransferred: bytesTransferred,
        slotCount: slotCount,
        slotBytes: slotBytes,
        usesDedicatedTransferQueue: device.hasDedicatedTransferQueue
      )
    }
  }

#else

  public final class VulkanStagingRing: @unchecked Sendable {
    public let slotCount: Int
    public let slotBytes: Int

    public init(
      device: VulkanDevice,
      slotCount: Int = 4,
      slotBytes: Int = 4 * 1024 * 1024
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func enqueueUpload(
      _ data: UnsafeRawBufferPointer,
      to destination: DeviceBuffer,
      dstOffset: Int = 0
    ) throws -> VulkanTransferTicket {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func wait(_ ticket: VulkanTransferTicket) throws {}
    public func waitAll() throws {}

    public func uploadSync(
      _ data: UnsafeRawBufferPointer,
      to destination: DeviceBuffer,
      dstOffset: Int = 0
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func stats() -> VulkanStagingStats {
      VulkanStagingStats(
        transfersSubmitted: 0,
        bytesTransferred: 0,
        slotCount: slotCount,
        slotBytes: slotBytes,
        usesDedicatedTransferQueue: false
      )
    }
  }

#endif
