import AmatsubameBackend
import AmatsubameCore

#if canImport(CVulkan)
  import CVulkan

  extension VulkanBackend: IndirectMoEBackend {
    public func moeRouterTopKDevice(
      logits: TensorView, topK k: Int, normalizeWeights: Bool, outPacked outBuf: DeviceBuffer
    ) throws {
      guard let numExperts = logits.shape.dimensions.last, numExperts > 0,
        logits.dtype == .float32, (1...16).contains(k), k <= numExperts
      else {
        throw VulkanError.invalidDispatch(reason: "Top-K の形状が不正です")
      }
      let seqLen = logits.shape.elementCount / numExperts
      guard seqLen > 0, seqLen <= outBuf.byteCount / (8 * k) else {
        throw VulkanError.invalidDispatch(reason: "Top-K の出力領域が不足しています")
      }
      let lAlloc = try device.lookupAllocation(for: logits.buffer)
      let oAlloc = try device.lookupAllocation(for: outBuf)

      struct MoETopKPC {
        let seqLen: UInt32
        let numExperts: UInt32
        let topK: UInt32
        let normalizeWeights: UInt32
        let logitsOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "moe_topk",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<MoETopKPC>.size
      )
      let pc = MoETopKPC(
        seqLen: UInt32(seqLen),
        numExperts: UInt32(numExperts),
        topK: UInt32(k),
        normalizeWeights: normalizeWeights ? 1 : 0,
        logitsOffset: UInt32(logits.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [lAlloc.buffer, oAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32(seqLen),
        writeBindingMask: (1 << 1)
      )
    }

    public func linearIndirectExperts(
      input: TensorView, perSlotInput: Bool, matrix: ExpertMatrix, topkPacked: DeviceBuffer,
      topK: Int, output: TensorView
    ) throws {
      let w = matrix.first
      guard (1...16).contains(topK), topK <= matrix.count, topkPacked.byteCount >= 8 * topK,
        input.dtype == .float32, output.dtype == .float32,
        input.shape.dimensions == [perSlotInput ? topK : 1, w.inFeatures],
        output.shape.dimensions == [topK, w.outFeatures]
      else {
        throw VulkanError.invalidDispatch(reason: "間接 GEMV の形状が不正です")
      }
      let kernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: w.outFeatures, inFeatures: w.inFeatures, format: w.quantFormat,
        byteOffset: w.byteOffset)
      let unit = kernel == .baselineF32 ? 4 : 1
      let tile = kernel == .baselineF32 || kernel == .baselineIQ4NL ? 1 : 4
      let groups = (w.outFeatures + tile - 1) / tile
      let width = min(groups, 32768)
      struct PC {
        let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
      }
      let pc = PC(
        rows: 1, outFeatures: UInt32(w.outFeatures), inFeatures: UInt32(w.inFeatures),
        x: UInt32(input.byteOffset / 4), weight: UInt32(w.byteOffset / unit),
        y: UInt32(output.byteOffset / 4),
        width: UInt32(width), stride: UInt32(matrix.stride / unit),
        inputStride: perSlotInput ? UInt32(w.inFeatures) : 0)
      let pipe = try pipelines.pipeline(
        named: kernel.rawValue + "_id", bindingCount: 4, pushConstantSize: MemoryLayout<PC>.size)
      let buffers = try [input.buffer, w.buffer, output.buffer, topkPacked].map {
        try device.lookupAllocation(for: $0).buffer
      }
      try pipe.dispatch(
        buffers: buffers, pushConstants: pc, groupCountX: UInt32(width),
        groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(topK),
        writeBindingMask: 4)
      dispatcher.recordDispatch(kernel)
    }

    public func moeReduceWeightedDevice(
      accum: TensorView, expertOutputs: TensorView, topkPacked: DeviceBuffer, topK: Int
    ) throws {
      let width = accum.shape.elementCount
      guard (1...16).contains(topK), topkPacked.byteCount >= 8 * topK, accum.dtype == .float32,
        expertOutputs.dtype == .float32, expertOutputs.byteOffset == 0,
        expertOutputs.shape.dimensions == [topK, width]
      else {
        throw VulkanError.invalidDispatch(reason: "Expert 合算の形状が不正です")
      }
      struct PC { let k, width, offset: UInt32 }
      let pipe = try pipelines.pipeline(
        named: "moe_reduce_weighted_id", bindingCount: 3, pushConstantSize: MemoryLayout<PC>.size)
      let buffers = try [accum.buffer, expertOutputs.buffer, topkPacked].map {
        try device.lookupAllocation(for: $0).buffer
      }
      try pipe.dispatch(
        buffers: buffers,
        pushConstants: PC(
          k: UInt32(topK), width: UInt32(width), offset: UInt32(accum.byteOffset / 4)),
        groupCountX: UInt32((width + 255) / 256), writeBindingMask: 1)
    }
  }
#endif
