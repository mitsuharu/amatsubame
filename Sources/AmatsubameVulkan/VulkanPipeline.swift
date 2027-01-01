import AmatsubameCore
import Foundation

#if canImport(CVulkan)
  import CVulkan

  // 単一の SPIR-V Compute Shader に対応する Vulkan パイプラインとディスクリプタ一式。
  // 同期ディスパッチ単位でロックを保持して VkDescriptorSet を再利用するため、
  // 大量の推論ステップでもディスクリプタプールが枯渇せず Validation Layer も通過する。
  internal final class VulkanComputePipeline: @unchecked Sendable {
    let name: String
    let bindingCount: Int
    let pushConstantSize: Int

    private let device: VulkanDevice
    private let descriptorSetLayout: VkDescriptorSetLayout
    private let pipelineLayout: VkPipelineLayout
    private let pipeline: VkPipeline
    private let usesPushDescriptors: Bool
    private let descriptorPool: VkDescriptorPool?
    private let descriptorSets: [VkDescriptorSet]
    private var lastSlotEpochs: [UInt64] = [0, 0]
    private var nextSlotDescIndices: [Int] = [0, 0]
    private static let descriptorRingPerSlot: Int = 1024
    private static let descriptorSlotCount: Int = 2

    init(
      device: VulkanDevice,
      name: String,
      spirvBytes: Data,
      bindingCount: Int,
      pushConstantSize: Int,
      pipelineCache: VkPipelineCache? = nil,
      requiredSubgroupSize: UInt32? = nil
    ) throws {
      guard !spirvBytes.isEmpty, spirvBytes.count % 4 == 0 else {
        throw VulkanError.invalidShaderModule(
          name: name,
          reason: "SPIR-V byte size (\(spirvBytes.count)) must be a non-zero multiple of 4."
        )
      }

      self.name = name
      self.device = device
      self.bindingCount = bindingCount
      self.pushConstantSize = pushConstantSize

      let vkDev = device.device

      // 1. VkShaderModule
      var rawModule: VkShaderModule?
      let modRes: VkResult = spirvBytes.withUnsafeBytes { raw in
        let u32Ptr = raw.bindMemory(to: UInt32.self).baseAddress
        var createInfo = VkShaderModuleCreateInfo()
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
        createInfo.codeSize = spirvBytes.count
        createInfo.pCode = u32Ptr
        return vkCreateShaderModule(vkDev, &createInfo, nil, &rawModule)
      }
      guard modRes == VK_SUCCESS, let module = rawModule else {
        throw VulkanError.vkCallFailed(
          function: "vkCreateShaderModule(\(name))",
          code: modRes.rawValue
        )
      }

      // 2. VkDescriptorSetLayout（binding 0..<bindingCount をすべて STORAGE_BUFFER に設定）
      //    VK_KHR_push_descriptor 利用可能時はプッシュディスクリプタを有効化し、
      //    毎ディスパッチの vkUpdateDescriptorSets 呼び出しとディスクリプタプール確保をゼロにする。
      let usePushDesc = device.cmdPushDescriptorSetKHR != nil && bindingCount <= 32
      var bindings: [VkDescriptorSetLayoutBinding] = []
      bindings.reserveCapacity(bindingCount)
      for idx in 0..<bindingCount {
        var b = VkDescriptorSetLayoutBinding()
        b.binding = UInt32(idx)
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        b.descriptorCount = 1
        b.stageFlags = VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT.rawValue)
        bindings.append(b)
      }

      var rawSetLayout: VkDescriptorSetLayout?
      let layoutRes: VkResult = bindings.withUnsafeBufferPointer { bBuf in
        var info = VkDescriptorSetLayoutCreateInfo()
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
        if usePushDesc {
          info.flags = VkDescriptorSetLayoutCreateFlags(
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR.rawValue
          )
        }
        info.bindingCount = UInt32(bBuf.count)
        info.pBindings = bBuf.baseAddress
        return vkCreateDescriptorSetLayout(vkDev, &info, nil, &rawSetLayout)
      }
      guard layoutRes == VK_SUCCESS, let setLayout = rawSetLayout else {
        vkDestroyShaderModule(vkDev, module, nil)
        throw VulkanError.vkCallFailed(
          function: "vkCreateDescriptorSetLayout",
          code: layoutRes.rawValue
        )
      }

      // 3. VkPipelineLayout（Push Constants 対応）
      var pushRange = VkPushConstantRange(
        stageFlags: VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT.rawValue),
        offset: 0,
        size: UInt32(pushConstantSize)
      )
      var setLayoutOpt: VkDescriptorSetLayout? = setLayout
      var rawPipeLayout: VkPipelineLayout?
      let pipeLayoutRes: VkResult = withUnsafePointer(to: &setLayoutOpt) { slPtr in
        withUnsafePointer(to: &pushRange) { pcPtr in
          var info = VkPipelineLayoutCreateInfo()
          info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
          info.setLayoutCount = 1
          info.pSetLayouts = slPtr
          if pushConstantSize > 0 {
            info.pushConstantRangeCount = 1
            info.pPushConstantRanges = pcPtr
          }
          return vkCreatePipelineLayout(vkDev, &info, nil, &rawPipeLayout)
        }
      }
      guard pipeLayoutRes == VK_SUCCESS, let pipeLayout = rawPipeLayout else {
        vkDestroyDescriptorSetLayout(vkDev, setLayout, nil)
        vkDestroyShaderModule(vkDev, module, nil)
        throw VulkanError.vkCallFailed(
          function: "vkCreatePipelineLayout",
          code: pipeLayoutRes.rawValue
        )
      }

      // 4. VkPipeline（Compute）
      //    Vulkan 仕様上 VkShaderModule は vkCreateComputePipelines 完了直後に即時破棄できるため、
      //    defer で確実に解放してドライバ内 SPIR-V メモリ常駐を防ぐ。
      let entryName = Array("main".utf8CString)
      let applyReqSubgroup32 =
        (requiredSubgroupSize == 32) && device.supportsRequiredSubgroupSize32
      var reqSubgroupInfo = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo()
      reqSubgroupInfo.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
      reqSubgroupInfo.requiredSubgroupSize = 32
      var rawPipeline: VkPipeline?
      let pipeRes: VkResult = entryName.withUnsafeBufferPointer { namePtr in
        withUnsafeMutablePointer(to: &reqSubgroupInfo) { reqPtr in
          var stage = VkPipelineShaderStageCreateInfo()
          stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
          stage.stage = VK_SHADER_STAGE_COMPUTE_BIT
          stage.module = module
          stage.pName = namePtr.baseAddress
          if applyReqSubgroup32 {
            stage.pNext = UnsafeRawPointer(reqPtr)
          }

          var info = VkComputePipelineCreateInfo()
          info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
          info.stage = stage
          info.layout = pipeLayout
          return vkCreateComputePipelines(vkDev, pipelineCache, 1, &info, nil, &rawPipeline)
        }
      }
      vkDestroyShaderModule(vkDev, module, nil)
      guard pipeRes == VK_SUCCESS, let computePipe = rawPipeline else {
        vkDestroyPipelineLayout(vkDev, pipeLayout, nil)
        vkDestroyDescriptorSetLayout(vkDev, setLayout, nil)
        throw VulkanError.vkCallFailed(
          function: "vkCreateComputePipelines(\(name))",
          code: pipeRes.rawValue
        )
      }

      // 5. フォールバック時のみ VkDescriptorPool & 2 スロット非同期バッチ用 VkDescriptorSet リングを確保
      let pool: VkDescriptorPool?
      let allocatedSets: [VkDescriptorSet]
      if usePushDesc {
        pool = nil
        allocatedSets = []
      } else {
        let ringSize = Self.descriptorRingPerSlot * Self.descriptorSlotCount
        var poolSize = VkDescriptorPoolSize(
          type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          descriptorCount: UInt32(max(bindingCount, 1) * ringSize)
        )
        var rawPool: VkDescriptorPool?
        let poolRes: VkResult = withUnsafePointer(to: &poolSize) { psPtr in
          var info = VkDescriptorPoolCreateInfo()
          info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
          info.maxSets = UInt32(ringSize)
          info.poolSizeCount = 1
          info.pPoolSizes = psPtr
          return vkCreateDescriptorPool(vkDev, &info, nil, &rawPool)
        }
        guard poolRes == VK_SUCCESS, let createdPool = rawPool else {
          vkDestroyPipeline(vkDev, computePipe, nil)
          vkDestroyPipelineLayout(vkDev, pipeLayout, nil)
          vkDestroyDescriptorSetLayout(vkDev, setLayout, nil)
          throw VulkanError.vkCallFailed(function: "vkCreateDescriptorPool", code: poolRes.rawValue)
        }

        let layouts = Array(repeating: Optional(setLayout), count: ringSize)
        var rawSets = [VkDescriptorSet?](repeating: nil, count: ringSize)
        let setAllocRes: VkResult = layouts.withUnsafeBufferPointer { slBuf in
          rawSets.withUnsafeMutableBufferPointer { dstBuf in
            var info = VkDescriptorSetAllocateInfo()
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
            info.descriptorPool = createdPool
            info.descriptorSetCount = UInt32(ringSize)
            info.pSetLayouts = slBuf.baseAddress
            return vkAllocateDescriptorSets(vkDev, &info, dstBuf.baseAddress)
          }
        }
        let sets = rawSets.compactMap { $0 }
        guard setAllocRes == VK_SUCCESS, sets.count == ringSize else {
          vkDestroyDescriptorPool(vkDev, createdPool, nil)
          vkDestroyPipeline(vkDev, computePipe, nil)
          vkDestroyPipelineLayout(vkDev, pipeLayout, nil)
          vkDestroyDescriptorSetLayout(vkDev, setLayout, nil)
          throw VulkanError.vkCallFailed(
            function: "vkAllocateDescriptorSets",
            code: setAllocRes.rawValue
          )
        }
        pool = createdPool
        allocatedSets = sets
      }

      self.descriptorSetLayout = setLayout
      self.pipelineLayout = pipeLayout
      self.pipeline = computePipe
      self.usesPushDescriptors = usePushDesc
      self.descriptorPool = pool
      self.descriptorSets = allocatedSets
    }

    deinit {
      try? device.flushPendingCommands()
      let vkDev = device.device
      vkDeviceWaitIdle(vkDev)
      if let pool = descriptorPool {
        vkDestroyDescriptorPool(vkDev, pool, nil)
      }
      vkDestroyPipeline(vkDev, pipeline, nil)
      vkDestroyPipelineLayout(vkDev, pipelineLayout, nil)
      vkDestroyDescriptorSetLayout(vkDev, descriptorSetLayout, nil)
    }

    func dispatch<PC>(
      buffers: [VkBuffer],
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      guard buffers.count == bindingCount else {
        throw VulkanError.invalidDispatch(
          reason:
            "Pipeline '\(name)' expects \(bindingCount) buffers, got \(buffers.count)."
        )
      }
      guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else {
        return
      }

      let effectiveWriteMask =
        writeBindingMask ?? (bindingCount > 0 ? (1 << UInt32(bindingCount - 1)) : 0)

      var pcCopy = pushConstants
      if usesPushDescriptors {
        try buffers.withUnsafeBufferPointer { bufPtr in
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: bufPtr,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try device.recordBatchedCompute(
        label: timingLabel ?? name, buffers: buffers, writeMask: effectiveWriteMask
      ) {
        cmd,
        slotIndex,
        epoch,
        flushAndReopen in
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)

        if usesPushDescriptors, let pushDescFn = device.cmdPushDescriptorSetKHR {
          withUnsafeTemporaryAllocation(of: VkDescriptorBufferInfo.self, capacity: bindingCount) {
            infoBuf in
            withUnsafeTemporaryAllocation(of: VkWriteDescriptorSet.self, capacity: bindingCount) {
              writeBuf in
              for idx in 0..<bindingCount {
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
                UInt32(bindingCount),
                writeBuf.baseAddress
              )
            }
          }
        } else {
          var curSlot = slotIndex
          var curEpoch = epoch
          if curEpoch != lastSlotEpochs[curSlot] {
            lastSlotEpochs[curSlot] = curEpoch
            nextSlotDescIndices[curSlot] = 0
          }
          if nextSlotDescIndices[curSlot] >= Self.descriptorRingPerSlot {
            let reopened = try flushAndReopen()
            curSlot = reopened.0
            curEpoch = reopened.1
            lastSlotEpochs[curSlot] = curEpoch
            nextSlotDescIndices[curSlot] = 0
          }
          let descSet =
            descriptorSets[curSlot * Self.descriptorRingPerSlot + nextSlotDescIndices[curSlot]]
          nextSlotDescIndices[curSlot] += 1

          withUnsafeTemporaryAllocation(of: VkDescriptorBufferInfo.self, capacity: bindingCount) {
            infoBuf in
            withUnsafeTemporaryAllocation(of: VkWriteDescriptorSet.self, capacity: bindingCount) {
              writeBuf in
              for idx in 0..<bindingCount {
                infoBuf[idx] = VkDescriptorBufferInfo(
                  buffer: buffers[idx],
                  offset: 0,
                  range: UInt64.max
                )
                var w = VkWriteDescriptorSet()
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
                w.dstSet = descSet
                w.dstBinding = UInt32(idx)
                w.descriptorCount = 1
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                w.pBufferInfo = UnsafePointer(infoBuf.baseAddress!.advanced(by: idx))
                writeBuf[idx] = w
              }
              vkUpdateDescriptorSets(
                device.device,
                UInt32(bindingCount),
                writeBuf.baseAddress,
                0,
                nil
              )
            }
          }

          var setOpt: VkDescriptorSet? = descSet
          vkCmdBindDescriptorSets(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout,
            0,
            1,
            &setOpt,
            0,
            nil
          )
        }
        if pushConstantSize > 0 {
          withUnsafeBytes(of: &pcCopy) { rawPC in
            vkCmdPushConstants(
              cmd,
              pipelineLayout,
              VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT.rawValue),
              0,
              UInt32(pushConstantSize),
              rawPC.baseAddress
            )
          }
        }
        vkCmdDispatch(cmd, groupCountX, groupCountY, groupCountZ)
      }
    }

    // GPU 上の VkDispatchIndirectCommand バッファ（[groupCountX, groupCountY, groupCountZ]）から
    // 実ワークグループ数を直接読み込んで実行する間接ディスパッチ（空タイル起動をゼロ化する）。
    func dispatchIndirect<PC>(
      buffers: [VkBuffer],
      pushConstants: PC,
      indirectBuffer: VkBuffer,
      indirectOffset: UInt64,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      guard buffers.count == bindingCount else {
        throw VulkanError.invalidDispatch(
          reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got \(buffers.count)."
        )
      }
      let effectiveWriteMask: UInt32 =
        writeBindingMask ?? (bindingCount > 0 ? (1 << UInt32(bindingCount - 1)) : 0)
      var pcCopy = pushConstants
      if usesPushDescriptors {
        try buffers.withUnsafeBufferPointer { rawBufs in
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: 0,
              groupCountY: 0,
              groupCountZ: 0,
              indirectBuffer: indirectBuffer,
              indirectOffset: indirectOffset
            )
          }
        }
        return
      }
      try device.recordBatchedCompute(
        label: timingLabel ?? name,
        buffers: buffers,
        writeMask: effectiveWriteMask,
        indirectBuffer: indirectBuffer
      ) { cmd, slotIndex, epoch, flushAndReopen in
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
        var curSlot = slotIndex
        var curEpoch = epoch
        if curEpoch != lastSlotEpochs[curSlot] {
          lastSlotEpochs[curSlot] = curEpoch
          nextSlotDescIndices[curSlot] = 0
        }
        if nextSlotDescIndices[curSlot] >= Self.descriptorRingPerSlot {
          let reopened = try flushAndReopen()
          curSlot = reopened.0
          curEpoch = reopened.1
          lastSlotEpochs[curSlot] = curEpoch
          nextSlotDescIndices[curSlot] = 0
        }
        let descSet =
          descriptorSets[curSlot * Self.descriptorRingPerSlot + nextSlotDescIndices[curSlot]]
        nextSlotDescIndices[curSlot] += 1

        withUnsafeTemporaryAllocation(of: VkDescriptorBufferInfo.self, capacity: bindingCount) {
          infoBuf in
          withUnsafeTemporaryAllocation(of: VkWriteDescriptorSet.self, capacity: bindingCount) {
            writeBuf in
            for idx in 0..<bindingCount {
              infoBuf[idx] = VkDescriptorBufferInfo(
                buffer: buffers[idx],
                offset: 0,
                range: UInt64.max
              )
              var w = VkWriteDescriptorSet()
              w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
              w.dstSet = descSet
              w.dstBinding = UInt32(idx)
              w.descriptorCount = 1
              w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
              w.pBufferInfo = UnsafePointer(infoBuf.baseAddress!.advanced(by: idx))
              writeBuf[idx] = w
            }
            vkUpdateDescriptorSets(
              device.device,
              UInt32(bindingCount),
              writeBuf.baseAddress,
              0,
              nil
            )
          }
        }
        var setOpt: VkDescriptorSet? = descSet
        vkCmdBindDescriptorSets(
          cmd,
          VK_PIPELINE_BIND_POINT_COMPUTE,
          pipelineLayout,
          0,
          1,
          &setOpt,
          0,
          nil
        )
        if pushConstantSize > 0 {
          withUnsafeBytes(of: &pcCopy) { rawPC in
            vkCmdPushConstants(
              cmd,
              pipelineLayout,
              VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT.rawValue),
              0,
              UInt32(pushConstantSize),
              rawPC.baseAddress
            )
          }
        }
        vkCmdDispatchIndirect(cmd, indirectBuffer, indirectOffset)
      }
    }

    func dispatch2<PC>(
      _ b0: VkBuffer,
      _ b1: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 2 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 2.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 1)
        var pair = (b0, b1)
        var pcCopy = pushConstants
        try withUnsafePointer(to: &pair) { pairPtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(pairPtr).assumingMemoryBound(to: VkBuffer.self), count: 2)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }

    func dispatch3<PC>(
      _ b0: VkBuffer,
      _ b1: VkBuffer,
      _ b2: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 3 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 3.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 2)
        var triple = (b0, b1, b2)
        var pcCopy = pushConstants
        try withUnsafePointer(to: &triple) { triplePtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(triplePtr).assumingMemoryBound(to: VkBuffer.self), count: 3)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1, b2],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }

    func dispatch4<PC>(
      _ b0: VkBuffer,
      _ b1: VkBuffer,
      _ b2: VkBuffer,
      _ b3: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 4 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 4.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 3)
        var quad = (b0, b1, b2, b3)
        var pcCopy = pushConstants
        try withUnsafePointer(to: &quad) { quadPtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(quadPtr).assumingMemoryBound(to: VkBuffer.self), count: 4)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1, b2, b3],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }

    func dispatch5<PC>(
      _ b0: VkBuffer,
      _ b1: VkBuffer,
      _ b2: VkBuffer,
      _ b3: VkBuffer,
      _ b4: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 5 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 5.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 4)
        var quint = (b0, b1, b2, b3, b4)
        var pcCopy = pushConstants
        try withUnsafePointer(to: &quint) { quintPtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(quintPtr).assumingMemoryBound(to: VkBuffer.self), count: 5)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1, b2, b3, b4],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }

    func dispatch6<PC>(
      _ b0: VkBuffer,
      _ b1: VkBuffer,
      _ b2: VkBuffer,
      _ b3: VkBuffer,
      _ b4: VkBuffer,
      _ b5: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 6 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 6.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 5)
        var sext = (b0, b1, b2, b3, b4, b5)
        var pcCopy = pushConstants
        try withUnsafePointer(to: &sext) { sextPtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(sextPtr).assumingMemoryBound(to: VkBuffer.self), count: 6)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1, b2, b3, b4, b5],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }

    func dispatch7<PC>(
      _ b0: VkBuffer,
      _ b1: VkBuffer,
      _ b2: VkBuffer,
      _ b3: VkBuffer,
      _ b4: VkBuffer,
      _ b5: VkBuffer,
      _ b6: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 7 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 7.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 6)
        var sept = (b0, b1, b2, b3, b4, b5, b6)
        var pcCopy = pushConstants
        try withUnsafePointer(to: &sept) { septPtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(septPtr).assumingMemoryBound(to: VkBuffer.self), count: 7)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1, b2, b3, b4, b5, b6],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }

    func dispatch10<PC>(
      _ b0: VkBuffer, _ b1: VkBuffer, _ b2: VkBuffer, _ b3: VkBuffer, _ b4: VkBuffer,
      _ b5: VkBuffer, _ b6: VkBuffer, _ b7: VkBuffer, _ b8: VkBuffer, _ b9: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 10 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 10.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 9)
        var dec = (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9)
        var pcCopy = pushConstants
        try withUnsafePointer(to: &dec) { decPtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(decPtr).assumingMemoryBound(to: VkBuffer.self), count: 10)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }

    func dispatch16<PC>(
      _ b0: VkBuffer, _ b1: VkBuffer, _ b2: VkBuffer, _ b3: VkBuffer,
      _ b4: VkBuffer, _ b5: VkBuffer, _ b6: VkBuffer, _ b7: VkBuffer,
      _ b8: VkBuffer, _ b9: VkBuffer, _ b10: VkBuffer, _ b11: VkBuffer,
      _ b12: VkBuffer, _ b13: VkBuffer, _ b14: VkBuffer, _ b15: VkBuffer,
      pushConstants: PC,
      groupCountX: UInt32,
      groupCountY: UInt32 = 1,
      groupCountZ: UInt32 = 1,
      writeBindingMask: UInt32? = nil,
      timingLabel: String? = nil
    ) throws {
      if usesPushDescriptors {
        guard bindingCount == 16 else {
          throw VulkanError.invalidDispatch(
            reason: "Pipeline '\(name)' expects \(bindingCount) buffers, got 16.")
        }
        guard groupCountX > 0, groupCountY > 0, groupCountZ > 0 else { return }
        let effectiveWriteMask = writeBindingMask ?? (1 << 15)
        var hex = (
          b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15
        )
        var pcCopy = pushConstants
        try withUnsafePointer(to: &hex) { hexPtr in
          let rawBufs = UnsafeBufferPointer(
            start: UnsafeRawPointer(hexPtr).assumingMemoryBound(to: VkBuffer.self), count: 16)
          try withUnsafeBytes(of: &pcCopy) { rawPC in
            try device.recordBatchedPushDispatch(
              label: device.isGPUTimingEnabled ? (timingLabel ?? name) : nil,
              pipeline: pipeline,
              pipelineLayout: pipelineLayout,
              buffers: rawBufs,
              writeMask: effectiveWriteMask,
              pushConstants: rawPC.baseAddress,
              pushConstantSize: pushConstantSize,
              groupCountX: groupCountX,
              groupCountY: groupCountY,
              groupCountZ: groupCountZ
            )
          }
        }
        return
      }
      try dispatch(
        buffers: [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15],
        pushConstants: pushConstants,
        groupCountX: groupCountX,
        groupCountY: groupCountY,
        groupCountZ: groupCountZ,
        writeBindingMask: writeBindingMask,
        timingLabel: timingLabel
      )
    }
  }

  // SPIR-V バイナリ（Bundle.module/Shaders/*.spv）からパイプラインを遅延生成・キャッシュする。
  // GPU / ドライバごとの VkPipelineCache を ~/.amatsubame/pipeline-cache/ へディスク永続化し、
  // 2 回目以降の起動・設定切替時のシェーダー JIT コンパイル遅延を大幅に削減する。
  internal final class VulkanPipelineCache: @unchecked Sendable {
    private static let diskWriteLock = NSLock()
    private let device: VulkanDevice
    private let lock = VulkanFastLock()
    private var cache = FastASCIIStringMap<VulkanComputePipeline>(initialCapacity: 256)
    private let vkPipelineCache: VkPipelineCache?
    private let cacheFileURL: URL?
    private var dirty: Bool = false
    private var dirtyGeneration: UInt64 = 0
    internal let loadedInitialBytes: Int

    // Wave32（gl_SubgroupSize == 32）を前提または高速経路とするシェーダーへ Vulkan 1.3
    // requiredSubgroupSize=32 を指定し、Intel Arc 等の可変 Subgroup ドライバでの SIMD16 誤選択や
    // AMD RDNA（既定 Wave64・Wave32 対応）でのフォールバックを防ぐ（全対象が local_size % 32 == 0）。
    internal static func requiresSubgroupSize32(named name: String) -> Bool {
      if name.contains("_coopmat")
        || name.contains("_moe_gate_up_q81_dp4a")
        || name.contains("_moe_down_reduce_dp4a")
      {
        return true
      }
      return name.hasPrefix("gqa_attention")
        || name.hasPrefix("attn_qkv_split_norm_rope")
        || name.hasPrefix("gated_deltanet_step")
        || name.hasPrefix("gated_deltanet_conv_step")
        || name.hasPrefix("gdn_rmsnorm_silu_mul")
        || name.hasPrefix("hc_stream_inject_rmsnorm")
        || name.hasPrefix("hc_up_sigmoid_mul_mean_")
        || name.hasPrefix("indexer_score_groups_vec4")
        || name.hasPrefix("indexer_select_groups")
        || name.hasPrefix("rmsnorm")
        || name.hasPrefix("quantize_q8_")
        || name.hasPrefix("moe_topk_warp")
        || name.hasPrefix("moe_topk_dedup")
        || name.hasPrefix("topk_rows_stage")
        || name.hasPrefix("vision_bidirectional_attn")
        || name.hasPrefix("linear_q8_0")
        || name.hasPrefix("linear_q8_k")
        || name.hasPrefix("linear_q2_k")
        || name.hasPrefix("linear_q3_k")
        || name.hasPrefix("linear_q4_k")
        || name.hasPrefix("linear_q5_k")
        || name.hasPrefix("linear_q6_k")
        || name.hasPrefix("linear_iq4_xs")
        || name.hasPrefix("linear_iq1_")
        || name.hasPrefix("linear_iq2_")
        || name.hasPrefix("linear_iq3_")
        || name.hasPrefix("linear_tq1_")
        || name.hasPrefix("linear_tq2_")
        || name.hasPrefix("linear_mxfp4")
        || name.hasPrefix("linear_nvfp4")
        || name.hasPrefix("linear_f32")
        || name == "linear_bf16_f16_vec4"
    }

    init(device: VulkanDevice, cacheDirectory: URL? = nil) {
      self.device = device

      let env = ProcessInfo.processInfo.environment
      let persistenceEnabled = (cacheDirectory != nil) || (env["AMATSUBAME_PIPELINE_CACHE"] != "0")
      let resolvedURL: URL? =
        persistenceEnabled
        ? Self.resolveCacheFileURL(
          deviceInfo: device.deviceInfo,
          overrideDirectory: cacheDirectory,
          environment: env
        )
        : nil
      self.cacheFileURL = resolvedURL

      let initialData: Data
      if let url = resolvedURL, let loaded = try? Data(contentsOf: url), !loaded.isEmpty {
        initialData = loaded
      } else {
        initialData = Data()
      }

      var rawCache: VkPipelineCache?
      var createdRes: VkResult = VK_ERROR_INITIALIZATION_FAILED
      if !initialData.isEmpty {
        createdRes = initialData.withUnsafeBytes { raw in
          var info = VkPipelineCacheCreateInfo()
          info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO
          info.initialDataSize = raw.count
          info.pInitialData = raw.baseAddress
          return vkCreatePipelineCache(device.device, &info, nil, &rawCache)
        }
      }
      if createdRes != VK_SUCCESS || rawCache == nil {
        // 破損・非互換キャッシュの場合は空の VkPipelineCache で安全にフォールバックする。
        var info = VkPipelineCacheCreateInfo()
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO
        let emptyRes = vkCreatePipelineCache(device.device, &info, nil, &rawCache)
        self.vkPipelineCache = (emptyRes == VK_SUCCESS) ? rawCache : nil
        self.loadedInitialBytes = 0
      } else {
        self.vkPipelineCache = rawCache
        self.loadedInitialBytes = initialData.count
      }
    }

    deinit {
      saveToDisk()
      lock.lock()
      cache.removeAll()
      lock.unlock()
      if let vkCache = vkPipelineCache {
        vkDestroyPipelineCache(device.device, vkCache, nil)
      }
    }

    internal static func resolveCacheFileURL(
      deviceInfo: VulkanPhysicalDeviceInfo,
      overrideDirectory: URL? = nil,
      environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL? {
      let baseDir: URL
      if let overrideDirectory {
        baseDir = overrideDirectory
      } else if let customDir = environment["AMATSUBAME_PIPELINE_CACHE_DIR"], !customDir.isEmpty {
        baseDir = URL(fileURLWithPath: customDir, isDirectory: true)
      } else {
        baseDir =
          AmatsubameDistribution.defaultDataDirectoryURL(environment: environment)
          .appendingPathComponent("pipeline-cache", isDirectory: true)
      }
      let vHex = String(format: "%04x", deviceInfo.vendorID)
      let dHex = String(format: "%04x", deviceInfo.deviceID)
      let drvHex = String(format: "%08x", deviceInfo.driverVersion)
      let uuidPart =
        deviceInfo.pipelineCacheUUID.isEmpty ? "default" : deviceInfo.pipelineCacheUUID
      let fileName = "v1-\(vHex)-\(dHex)-\(drvHex)-\(uuidPart).bin"
      return baseDir.appendingPathComponent(fileName, isDirectory: false)
    }

    @discardableResult
    internal func saveToDisk() -> Int {
      guard let vkCache = vkPipelineCache, let url = cacheFileURL else {
        return 0
      }
      lock.lock()
      let shouldWrite = dirty || !FileManager.default.fileExists(atPath: url.path)
      let savedGeneration = dirtyGeneration
      lock.unlock()
      guard shouldWrite else { return 0 }

      Self.diskWriteLock.lock()
      defer { Self.diskWriteLock.unlock() }

      // 同一モデル・同一ドライバのマルチ GPU 環境（例: 2× RTX 5060 Ti）では
      // GPU 0（Embed/PLE/Vision）と GPU 1（LMHead/TopK/MTP）が異なるシェーダーをコンパイルするため、
      // 上書き前にディスク上の既存キャッシュを vkMergePipelineCaches で統合する。
      if let existing = try? Data(contentsOf: url), !existing.isEmpty {
        var rawDiskCache: VkPipelineCache?
        let createRes: VkResult = existing.withUnsafeBytes { raw in
          var info = VkPipelineCacheCreateInfo()
          info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO
          info.initialDataSize = raw.count
          info.pInitialData = raw.baseAddress
          return vkCreatePipelineCache(device.device, &info, nil, &rawDiskCache)
        }
        if createRes == VK_SUCCESS, let diskCache = rawDiskCache {
          var srcOpt: VkPipelineCache? = diskCache
          _ = withUnsafePointer(to: &srcOpt) { ptr in
            vkMergePipelineCaches(device.device, vkCache, 1, ptr)
          }
          vkDestroyPipelineCache(device.device, diskCache, nil)
        }
      }

      var dataSize: Int = 0
      guard vkGetPipelineCacheData(device.device, vkCache, &dataSize, nil) == VK_SUCCESS,
        dataSize > 0
      else {
        return 0
      }
      var blob = Data(count: dataSize)
      let getRes: VkResult = blob.withUnsafeMutableBytes { dst in
        vkGetPipelineCacheData(device.device, vkCache, &dataSize, dst.baseAddress)
      }
      guard getRes == VK_SUCCESS, dataSize > 0 else {
        return 0
      }
      if dataSize < blob.count {
        blob.removeSubrange(dataSize..<blob.count)
      }

      let fm = FileManager.default
      let dir = url.deletingLastPathComponent()
      do {
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        try blob.write(to: url, options: .atomic)
        lock.lock()
        if dirtyGeneration == savedGeneration {
          dirty = false
        }
        lock.unlock()
        Self.cleanupStaleTempFiles(in: dir)
        return blob.count
      } catch {
        // 一時ロック等でアトミック置換に失敗した場合は dirty を維持して次回フラッシュで再試行する。
        return 0
      }
    }

    // 強制終了等で残った古い一時ファイル（.v1-*.tmp）を掃除する。
    private static func cleanupStaleTempFiles(in dir: URL) {
      let fm = FileManager.default
      guard
        let entries = try? fm.contentsOfDirectory(
          at: dir,
          includingPropertiesForKeys: [.contentModificationDateKey],
          options: []
        )
      else { return }
      let cutoff = Date().addingTimeInterval(-3600)
      for item in entries {
        let name = item.lastPathComponent
        guard name.hasPrefix(".v1-") && name.hasSuffix(".tmp") else { continue }
        let modDate =
          (try? item.resourceValues(forKeys: [.contentModificationDateKey])
            .contentModificationDate) ?? .distantPast
        if modDate < cutoff {
          try? fm.removeItem(at: item)
        }
      }
    }

    func pipeline(
      named name: String,
      bindingCount: Int,
      pushConstantSize: Int
    ) throws -> VulkanComputePipeline {
      lock.lock()
      if let existing = cache.lookup(name) {
        lock.unlock()
        return existing
      }
      lock.unlock()

      guard let url = VulkanShaderBundleLocator.shaderFileURL(named: name) else {
        throw VulkanError.invalidShaderModule(
          name: name,
          reason: "Bundled SPIR-V resource 'Shaders/\(name).spv' not found."
        )
      }

      let data: Data
      do {
        data = try Data(contentsOf: url)
      } catch {
        throw VulkanError.invalidShaderModule(
          name: name,
          reason: "Failed to read '\(url.path)': \(error)"
        )
      }

      let reqSubgroup: UInt32? = Self.requiresSubgroupSize32(named: name) ? 32 : nil
      let created = try VulkanComputePipeline(
        device: device,
        name: name,
        spirvBytes: data,
        bindingCount: bindingCount,
        pushConstantSize: pushConstantSize,
        pipelineCache: vkPipelineCache,
        requiredSubgroupSize: reqSubgroup
      )

      lock.lock()
      if let existing = cache.lookup(name) {
        lock.unlock()
        return existing
      }
      cache.insert(created, forKey: name)
      dirty = true
      dirtyGeneration &+= 1
      lock.unlock()
      return created
    }
  }
#endif

// 実行形態（Windows ZIP / インストーラー / Ubuntu .deb シンボリックリンク / Homebrew / swift test）
// に応じて SPIR-V シェーダーディレクトリを安全に解決する。
// SwiftPM 自動生成の `Bundle.module` は環境によって未配置のビルド時絶対パスしか見つけられず
// `fatalError` で終了する場合があるため、実行ファイル実体隣接のバンドルを優先探索する。
public enum VulkanShaderBundleLocator {
  private static let resourceBundleNames: [String] = [
    "amatsubame_AmatsubameVulkan.bundle",
    "amatsubame_AmatsubameVulkan.resources",
  ]

  private static let cachedShaderDirectoryURL: URL? = resolveShaderDirectoryURL()

  public static func shaderFileURL(
    named name: String,
    searchRoots: [URL]? = nil,
    allowModuleBundleFallback: Bool = true
  ) -> URL? {
    let dir: URL?
    if searchRoots == nil && allowModuleBundleFallback {
      dir = cachedShaderDirectoryURL ?? resolveShaderDirectoryURL()
    } else {
      dir = resolveShaderDirectoryURL(
        searchRoots: searchRoots,
        allowModuleBundleFallback: allowModuleBundleFallback
      )
    }
    if let dir {
      let candidate = dir.appendingPathComponent("\(name).spv")
      if FileManager.default.fileExists(atPath: candidate.path) {
        return candidate
      }
    }
    #if canImport(CVulkan)
      if allowModuleBundleFallback {
        return Bundle.module.url(
          forResource: name,
          withExtension: "spv",
          subdirectory: "Shaders"
        )
      }
    #endif
    return nil
  }

  public static func resolveShaderDirectoryURL(
    searchRoots: [URL]? = nil,
    allowModuleBundleFallback: Bool = true
  ) -> URL? {
    let fm = FileManager.default
    let roots = searchRoots ?? defaultShaderSearchRoots()

    for root in roots {
      for bundleName in resourceBundleNames {
        let bundleDir = root.appendingPathComponent(bundleName, isDirectory: true)
        let candidates = [
          bundleDir.appendingPathComponent("Shaders", isDirectory: true),
          bundleDir
            .appendingPathComponent("Contents", isDirectory: true)
            .appendingPathComponent("Resources", isDirectory: true)
            .appendingPathComponent("Shaders", isDirectory: true),
        ]
        for shadersDir in candidates where containsSPIRVShader(at: shadersDir, fm: fm) {
          return shadersDir
        }
      }
      let directShaders = root.appendingPathComponent("Shaders", isDirectory: true)
      if containsSPIRVShader(at: directShaders, fm: fm) {
        return directShaders
      }
    }

    #if canImport(CVulkan)
      if allowModuleBundleFallback {
        return Bundle.module.url(forResource: "Shaders", withExtension: nil)
      }
    #endif
    return nil
  }

  private static func defaultShaderSearchRoots() -> [URL] {
    var candidates: [URL] = []
    var seen: Set<String> = []
    func appendUnique(_ url: URL) {
      let standardized = url.standardizedFileURL
      if seen.insert(standardized.path).inserted {
        candidates.append(standardized)
      }
    }

    if let execURL = Bundle.main.executableURL {
      let resolvedExec = execURL.resolvingSymlinksInPath()
      if resolvedExec != execURL {
        appendUnique(resolvedExec.deletingLastPathComponent())
      }
      appendUnique(execURL.deletingLastPathComponent())
    }
    if let resourceURL = Bundle.main.resourceURL {
      appendUnique(resourceURL)
    }
    appendUnique(Bundle.main.bundleURL)
    return candidates
  }

  private static func containsSPIRVShader(at shadersDir: URL, fm: FileManager) -> Bool {
    var isDir: ObjCBool = false
    guard fm.fileExists(atPath: shadersDir.path, isDirectory: &isDir), isDir.boolValue else {
      return false
    }
    if fm.fileExists(atPath: shadersDir.appendingPathComponent("rmsnorm.spv").path) {
      return true
    }
    guard let entries = try? fm.contentsOfDirectory(atPath: shadersDir.path) else {
      return false
    }
    return entries.contains { $0.hasSuffix(".spv") }
  }
}
