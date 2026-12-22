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

    internal func dp4aLinearKernelName(
      for kernel: SelectedLinearKernel,
      rows: Int,
      outFeatures: Int,
      inFeatures: Int,
      byteOffset: Int,
      expertStride: Int = 0,
      isIndirect: Bool = false
    ) -> String? {
      guard device.integerDotProduct4x8Enabled, inFeatures >= 256 else { return nil }
      // 非間接経路では 1〜3 行の極小バッチで毎回 quantize_q8_1 + フルバリアを挟むと
      // オーバーヘッドが上回るため、Prefill/Verify の rows >= 4 と間接 MoE に限定して dp4a を使う。
      guard isIndirect || rows >= 4 else { return nil }
      let minOut = isIndirect ? 512 : 64
      guard outFeatures >= minOut else { return nil }
      switch kernel {
      case .baselineQ80:
        guard inFeatures % 64 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_q8_0_dp4a"
      case .baselineQ4K:
        guard inFeatures % 256 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_q4_k_dp4a"
      case .baselineQ5K:
        guard inFeatures % 256 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_q5_k_dp4a"
      case .baselineQ6K:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_q6_k_dp4a"
      case .baselineIQ4XS:
        guard inFeatures % 256 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_iq4_xs_dp4a"
      default:
        return nil
      }
    }

    internal func quantizeInputQ81(
      input: TensorView,
      rows: Int,
      inDim: Int
    ) throws -> DeviceBuffer {
      let numBlocks = inDim / 32
      let qBytes = rows * numBlocks * 40
      let qBuf = try device.allocateBuffer(bytes: qBytes, usage: .storage)
      do {
        let xAlloc = try device.lookupAllocation(for: input.buffer)
        let qAlloc = try device.lookupAllocation(for: qBuf)
        struct QuantQ81PC {
          let rows: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
        }
        let qPipe = try pipelines.pipeline(
          named: "quantize_q8_1",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<QuantQ81PC>.size
        )
        try qPipe.dispatch(
          buffers: [xAlloc.buffer, qAlloc.buffer],
          pushConstants: QuantQ81PC(
            rows: UInt32(rows),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4)
          ),
          groupCountX: UInt32(numBlocks),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1)
        )
        return qBuf
      } catch {
        device.releaseBuffer(qBuf)
        throw error
      }
    }

    private func coopMatMoEKQuantBaseName(
      for format: QuantFormat,
      inFeatures: Int,
      byteOffset: Int,
      expertStride: Int
    ) -> String? {
      guard device.cooperativeMatrixF16F32Tile16Enabled,
        device.capabilities.subgroupSize == 32,
        inFeatures >= 256, inFeatures.isMultiple(of: 256)
      else { return nil }
      switch format {
      case .ggmlQ4K:
        guard byteOffset.isMultiple(of: 4), expertStride.isMultiple(of: 4) else { return nil }
        return "linear_q4_k_moe"
      case .ggmlQ5K:
        guard byteOffset.isMultiple(of: 4), expertStride.isMultiple(of: 4) else { return nil }
        return "linear_q5_k_moe"
      case .ggmlQ6K:
        return "linear_q6_k_moe"
      case .ggmlIQ4XS:
        guard byteOffset.isMultiple(of: 4), expertStride.isMultiple(of: 4) else { return nil }
        return "linear_iq4_xs_moe"
      default:
        return nil
      }
    }

    private func groupMoETiles16(
      topkPacked: DeviceBuffer,
      seqLen: Int,
      topK: Int,
      numExperts: Int
    ) throws -> (tilesBuf: DeviceBuffer, maxTiles: Int) {
      let totalSlots = seqLen * topK
      // 各アクティブ Expert が最大 1 回の端数タイル（+15/16）しか生まないため、
      // 総タイル数は数学的に min(totalSlots, floor((totalSlots + 15 * numExperts) / 16)) を超えない。
      let maxTiles = min(totalSlots, (totalSlots + 15 * numExperts) / 16)
      let tilesBuf = try device.allocateBuffer(bytes: (maxTiles + 1) * 80, usage: .storage)
      do {
        let packedAlloc = try device.lookupAllocation(for: topkPacked)
        let tilesAlloc = try device.lookupAllocation(for: tilesBuf)
        struct GroupPC {
          let seqLen: UInt32
          let topK: UInt32
          let numExperts: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "moe_group_tiles_16",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<GroupPC>.size
        )
        try pipe.dispatch(
          buffers: [packedAlloc.buffer, tilesAlloc.buffer],
          pushConstants: GroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts)
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1)
        )
        return (tilesBuf, maxTiles)
      } catch {
        device.releaseBuffer(tilesBuf)
        throw error
      }
    }

    private func groupMoETiles(
      topkPacked: DeviceBuffer,
      seqLen: Int,
      topK: Int,
      numExperts: Int
    ) throws -> (tilesBuf: DeviceBuffer, maxTiles: Int) {
      let totalSlots = seqLen * topK
      // 各アクティブ Expert が最大 1 回の端数タイル（+3/4）しか生まないため、
      // 総タイル数は数学的に min(totalSlots, floor((totalSlots + 3 * numExperts) / 4)) を超えない。
      let maxTiles = min(totalSlots, (totalSlots + 3 * numExperts) / 4)
      let tilesBuf = try device.allocateBuffer(bytes: (maxTiles + 1) * 32, usage: .storage)
      do {
        let packedAlloc = try device.lookupAllocation(for: topkPacked)
        let tilesAlloc = try device.lookupAllocation(for: tilesBuf)
        struct GroupPC {
          let seqLen: UInt32
          let topK: UInt32
          let numExperts: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "moe_group_tiles",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<GroupPC>.size
        )
        try pipe.dispatch(
          buffers: [packedAlloc.buffer, tilesAlloc.buffer],
          pushConstants: GroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts)
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1)
        )
        return (tilesBuf, maxTiles)
      } catch {
        device.releaseBuffer(tilesBuf)
        throw error
      }
    }

    public func linearIndirectExperts(
      input: TensorView, perSlotInput: Bool, matrix: ExpertMatrix, topkPacked: DeviceBuffer,
      topK: Int, output: TensorView
    ) throws {
      let w = matrix.first
      guard (1...16).contains(topK), topK <= matrix.count,
        input.dtype == .float32, output.dtype == .float32,
        input.shape.rank == 2, output.shape.rank == 2,
        input.shape.dimensions[1] == w.inFeatures,
        output.shape.dimensions[1] == w.outFeatures,
        output.shape.dimensions[0].isMultiple(of: topK)
      else {
        throw VulkanError.invalidDispatch(reason: "間接 GEMV の形状が不正です")
      }
      let totalSlots = output.shape.dimensions[0]
      let seqLen = totalSlots / topK
      let expectedInputRows = perSlotInput ? totalSlots : seqLen
      guard seqLen > 0, totalSlots <= 65535,
        input.shape.dimensions[0] == expectedInputRows,
        topkPacked.byteCount >= seqLen * 8 * topK
      else {
        throw VulkanError.invalidDispatch(reason: "間接 GEMV のバッチ形状または Top-K バッファが不正です")
      }
      let kernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: w.outFeatures, inFeatures: w.inFeatures, format: w.quantFormat,
        byteOffset: w.byteOffset)
      // Prefill（seqLen >= 16）では最大 16 行/Expert の CoopMat 16x64x32 K-Quant カーネルで
      // 重み展開を最大 16 行共有し、quantize_q8_1 ディスパッチ・バリアも排除する。
      if seqLen >= 16, matrix.count <= 256, totalSlots <= 2048,
        let coopBase = coopMatMoEKQuantBaseName(
          for: w.quantFormat, inFeatures: w.inFeatures,
          byteOffset: w.byteOffset, expertStride: matrix.stride)
      {
        let (tilesBuf, maxTiles) = try groupMoETiles16(
          topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: matrix.count)
        defer { device.releaseBuffer(tilesBuf) }
        struct CoopPC {
          let outFeatures, inFeatures, xOffset, wByteOffset: UInt32
          let yOffset, expertStride, inputFlags: UInt32
        }
        let flags: UInt32 = UInt32(topK) | (perSlotInput ? 0x8000_0000 : 0)
        let pc = CoopPC(
          outFeatures: UInt32(w.outFeatures), inFeatures: UInt32(w.inFeatures),
          xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(w.byteOffset),
          yOffset: UInt32(output.byteOffset / 4), expertStride: UInt32(matrix.stride),
          inputFlags: flags)
        let pipe = try pipelines.pipeline(
          named: coopBase + "_coopmat", bindingCount: 4,
          pushConstantSize: MemoryLayout<CoopPC>.size)
        let buffers = try [input.buffer, w.buffer, output.buffer, tilesBuf].map {
          try device.lookupAllocation(for: $0).buffer
        }
        try pipe.dispatch(
          buffers: buffers, pushConstants: pc,
          groupCountX: UInt32((w.outFeatures + 63) / 64),
          groupCountY: 1,
          groupCountZ: UInt32(maxTiles),
          writeBindingMask: 4)
        dispatcher.recordDispatch(kernel)
        return
      }
      if let dp4aBase = dp4aLinearKernelName(
        for: kernel, rows: 1, outFeatures: w.outFeatures, inFeatures: w.inFeatures,
        byteOffset: w.byteOffset, expertStride: matrix.stride, isIndirect: true)
      {
        let qBuf = try quantizeInputQ81(input: input, rows: expectedInputRows, inDim: w.inFeatures)
        defer { device.releaseBuffer(qBuf) }
        let groups = (w.outFeatures + 3) / 4
        let width = min(groups, 32768)
        let qRowWords = (w.inFeatures / 32) * 10
        let packedStride: UInt32
        if seqLen == 1 {
          packedStride = perSlotInput ? UInt32(qRowWords) : 0
        } else {
          packedStride =
            UInt32(qRowWords) | (UInt32(topK) << 24) | (perSlotInput ? 0x8000_0000 : 0)
        }
        struct PC {
          let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
        }
        let pc = PC(
          rows: 1, outFeatures: UInt32(w.outFeatures), inFeatures: UInt32(w.inFeatures),
          x: 0, weight: UInt32(w.byteOffset), y: UInt32(output.byteOffset / 4),
          width: UInt32(width), stride: UInt32(matrix.stride),
          inputStride: packedStride)
        let useGrouped = seqLen >= 2 && matrix.count <= 256 && totalSlots <= 2048
        if useGrouped {
          let (tilesBuf, maxTiles) = try groupMoETiles(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: matrix.count)
          defer { device.releaseBuffer(tilesBuf) }
          let pipe = try pipelines.pipeline(
            named: dp4aBase + "_grouped_id", bindingCount: 4,
            pushConstantSize: MemoryLayout<PC>.size)
          let buffers = try [qBuf, w.buffer, output.buffer, tilesBuf].map {
            try device.lookupAllocation(for: $0).buffer
          }
          try pipe.dispatch(
            buffers: buffers, pushConstants: pc, groupCountX: UInt32(width),
            groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(maxTiles),
            writeBindingMask: 4)
        } else {
          let pipe = try pipelines.pipeline(
            named: dp4aBase + "_id", bindingCount: 4, pushConstantSize: MemoryLayout<PC>.size)
          let buffers = try [qBuf, w.buffer, output.buffer, topkPacked].map {
            try device.lookupAllocation(for: $0).buffer
          }
          try pipe.dispatch(
            buffers: buffers, pushConstants: pc, groupCountX: UInt32(width),
            groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
            writeBindingMask: 4)
        }
        dispatcher.recordDispatch(kernel)
        return
      }
      let unit = kernel == .baselineF32 ? 4 : 1
      let tile = kernel == .baselineF32 || kernel == .baselineIQ4NL ? 1 : 4
      let groups = (w.outFeatures + tile - 1) / tile
      let width = min(groups, 32768)
      let packedStride: UInt32
      if seqLen == 1 {
        packedStride = perSlotInput ? UInt32(w.inFeatures) : 0
      } else {
        packedStride =
          UInt32(w.inFeatures) | (UInt32(topK) << 24) | (perSlotInput ? 0x8000_0000 : 0)
      }
      struct PC {
        let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
      }
      let pc = PC(
        rows: 1, outFeatures: UInt32(w.outFeatures), inFeatures: UInt32(w.inFeatures),
        x: UInt32(input.byteOffset / 4), weight: UInt32(w.byteOffset / unit),
        y: UInt32(output.byteOffset / 4),
        width: UInt32(width), stride: UInt32(matrix.stride / unit),
        inputStride: packedStride)
      let pipe = try pipelines.pipeline(
        named: kernel.rawValue + "_id", bindingCount: 4, pushConstantSize: MemoryLayout<PC>.size)
      let buffers = try [input.buffer, w.buffer, output.buffer, topkPacked].map {
        try device.lookupAllocation(for: $0).buffer
      }
      try pipe.dispatch(
        buffers: buffers, pushConstants: pc, groupCountX: UInt32(width),
        groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
        writeBindingMask: 4)
      dispatcher.recordDispatch(kernel)
    }

    public func linearIndirectGateUpSiLU(
      input: TensorView, gate: ExpertMatrix, up: ExpertMatrix, topkPacked: DeviceBuffer,
      topK: Int, output: TensorView
    ) throws {
      let gw = gate.first
      let uw = up.first
      guard (1...16).contains(topK), topK <= gate.count, topK <= up.count,
        input.dtype == .float32, output.dtype == .float32,
        input.shape.rank == 2, output.shape.rank == 2,
        gw.inFeatures == uw.inFeatures, gw.outFeatures == uw.outFeatures,
        input.shape.dimensions[1] == gw.inFeatures,
        output.shape.dimensions[1] == gw.outFeatures
      else {
        throw VulkanError.invalidDispatch(reason: "融合間接 Gate/Up の形状が不正です")
      }
      let seqLen = input.shape.dimensions[0]
      let totalSlots = seqLen * topK
      guard seqLen > 0, totalSlots <= 65535,
        output.shape.dimensions[0] == totalSlots,
        topkPacked.byteCount >= seqLen * 8 * topK
      else {
        throw VulkanError.invalidDispatch(reason: "融合間接 Gate/Up のバッチ形状が不正です")
      }
      let gKernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures, format: gw.quantFormat,
        byteOffset: gw.byteOffset)
      if seqLen >= 16, gate.count <= 256, totalSlots <= 2048,
        gw.quantFormat == uw.quantFormat,
        let coopBase = coopMatMoEKQuantBaseName(
          for: gw.quantFormat, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride),
        coopMatMoEKQuantBaseName(
          for: uw.quantFormat, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride) != nil
      {
        let (tilesBuf, maxTiles) = try groupMoETiles16(
          topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count)
        defer { device.releaseBuffer(tilesBuf) }
        struct CoopFusedPC {
          let outFeatures, inFeatures, xOffset, wByteOffset: UInt32
          let yOffset, expertStride, inputFlags: UInt32
          let upByteOffset, upExpertStride: UInt32
        }
        let pc = CoopFusedPC(
          outFeatures: UInt32(gw.outFeatures), inFeatures: UInt32(gw.inFeatures),
          xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(gw.byteOffset),
          yOffset: UInt32(output.byteOffset / 4), expertStride: UInt32(gate.stride),
          inputFlags: UInt32(topK),
          upByteOffset: UInt32(uw.byteOffset), upExpertStride: UInt32(up.stride))
        let pipe = try pipelines.pipeline(
          named: coopBase + "_gate_up_coopmat", bindingCount: 5,
          pushConstantSize: MemoryLayout<CoopFusedPC>.size)
        let buffers = try [input.buffer, gw.buffer, output.buffer, tilesBuf, uw.buffer].map {
          try device.lookupAllocation(for: $0).buffer
        }
        try pipe.dispatch(
          buffers: buffers, pushConstants: pc,
          groupCountX: UInt32((gw.outFeatures + 63) / 64),
          groupCountY: 1,
          groupCountZ: UInt32(maxTiles),
          writeBindingMask: 4)
        dispatcher.recordDispatch(gKernel)
        return
      }
      if gw.quantFormat == uw.quantFormat,
        let dp4aBase = dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride, isIndirect: true),
        dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride, isIndirect: true) != nil
      {
        let qBuf = try quantizeInputQ81(input: input, rows: seqLen, inDim: gw.inFeatures)
        defer { device.releaseBuffer(qBuf) }
        let groups = (gw.outFeatures + 3) / 4
        let width = min(groups, 32768)
        let qRowWords = (gw.inFeatures / 32) * 10
        let packedStride: UInt32 = seqLen == 1 ? 0 : (UInt32(qRowWords) | (UInt32(topK) << 24))
        struct FusedPC {
          let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
          let upWeight, upStride: UInt32
        }
        let pc = FusedPC(
          rows: 1, outFeatures: UInt32(gw.outFeatures), inFeatures: UInt32(gw.inFeatures),
          x: 0, weight: UInt32(gw.byteOffset), y: UInt32(output.byteOffset / 4),
          width: UInt32(width), stride: UInt32(gate.stride), inputStride: packedStride,
          upWeight: UInt32(uw.byteOffset), upStride: UInt32(up.stride))
        let useGrouped = seqLen >= 2 && gate.count <= 256 && totalSlots <= 2048
        if useGrouped {
          let (tilesBuf, maxTiles) = try groupMoETiles(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count)
          defer { device.releaseBuffer(tilesBuf) }
          let pipe = try pipelines.pipeline(
            named: dp4aBase + "_gate_up_grouped_id", bindingCount: 5,
            pushConstantSize: MemoryLayout<FusedPC>.size)
          let buffers = try [qBuf, gw.buffer, output.buffer, tilesBuf, uw.buffer].map {
            try device.lookupAllocation(for: $0).buffer
          }
          try pipe.dispatch(
            buffers: buffers, pushConstants: pc, groupCountX: UInt32(width),
            groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(maxTiles),
            writeBindingMask: 4)
        } else {
          let pipe = try pipelines.pipeline(
            named: dp4aBase + "_gate_up_id", bindingCount: 5,
            pushConstantSize: MemoryLayout<FusedPC>.size)
          let buffers = try [qBuf, gw.buffer, output.buffer, topkPacked, uw.buffer].map {
            try device.lookupAllocation(for: $0).buffer
          }
          try pipe.dispatch(
            buffers: buffers, pushConstants: pc, groupCountX: UInt32(width),
            groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
            writeBindingMask: 4)
        }
        dispatcher.recordDispatch(gKernel)
        return
      }
      let gBuf = try allocateTensor(shape: output.shape)
      defer { release(gBuf.buffer) }
      let uBuf = try allocateTensor(shape: output.shape)
      defer { release(uBuf.buffer) }
      try linearIndirectExperts(
        input: input, perSlotInput: false, matrix: gate, topkPacked: topkPacked,
        topK: topK, output: gBuf)
      try linearIndirectExperts(
        input: input, perSlotInput: false, matrix: up, topkPacked: topkPacked,
        topK: topK, output: uBuf)
      try siluMul(gate: gBuf, up: uBuf, output: output)
    }

    public func moeReduceWeightedDevice(
      accum: TensorView, expertOutputs: TensorView, topkPacked: DeviceBuffer, topK: Int
    ) throws {
      guard (1...16).contains(topK), accum.dtype == .float32,
        expertOutputs.dtype == .float32, expertOutputs.byteOffset == 0,
        expertOutputs.shape.rank == 2,
        expertOutputs.shape.dimensions[0].isMultiple(of: topK)
      else {
        throw VulkanError.invalidDispatch(reason: "Expert 合算の形状が不正です")
      }
      let width = expertOutputs.shape.dimensions[1]
      let seqLen = expertOutputs.shape.dimensions[0] / topK
      guard seqLen > 0, width > 0,
        accum.shape.elementCount == seqLen * width,
        topkPacked.byteCount >= seqLen * 8 * topK
      else {
        throw VulkanError.invalidDispatch(reason: "Expert 合算のバッチ形状が不正です")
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
        groupCountX: UInt32((width + 255) / 256),
        groupCountY: UInt32(seqLen),
        writeBindingMask: 1)
    }
  }
#endif
