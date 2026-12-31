import AmatsubameBackend
import AmatsubameCore
import Foundation

#if os(macOS) && canImport(Metal)
  import Metal

  extension MetalBackend: IndirectMoEBackend {
    public func moeRouterTopKDevice(
      logits: TensorView,
      topK: Int,
      normalizeWeights: Bool,
      outPacked: DeviceBuffer
    ) throws {
      try requireFloat32(logits, operation: "moeRouterTopKDevice.logits")
      guard logits.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "moeRouterTopKDevice", expected: "rank 2", actual: "\(logits.shape)"
        )
      }
      let seqLen = logits.shape.dimensions[0]
      let numExperts = logits.shape.dimensions[1]
      if seqLen == 0 || numExperts == 0 || topK <= 0 { return }

      let lA = try device.lookupAllocation(logits.buffer)
      let oA = try device.lookupAllocation(outPacked)
      struct MoERouterParams {
        var seqLen: UInt32
        var numExperts: UInt32
        var topK: UInt32
        var normalizeWeights: UInt32
        var logitsOffset: UInt32
      }
      var pc = MoERouterParams(
        seqLen: UInt32(seqLen),
        numExperts: UInt32(numExperts),
        topK: UInt32(topK),
        normalizeWeights: normalizeWeights ? 1 : 0,
        logitsOffset: UInt32(logits.byteOffset / 4)
      )
      let useFast32 = numExperts <= 256 && topK <= 16
      let pso = try pipelines.pipeline(
        named: useFast32 ? "moe_router_topk_32_f32" : "moe_router_topk_f32")
      try device.encodeCompute(
        label: "moe_router_topk",
        pipeline: pso,
        gridGroups: MTLSize(width: seqLen, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: useFast32 ? 32 : 256, height: 1, depth: 1),
        touchedIDs: [logits.buffer.id, outPacked.id],
        readIDs: [logits.buffer.id],
        writeIDs: [outPacked.id]
      ) { enc in
        enc.setBuffer(lA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(oA.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<MoERouterParams>.stride, index: 2)
      }
    }

    public func moeRouterTopK(
      logits: TensorView,
      topK: Int,
      normalizeWeights: Bool
    ) throws -> (indices: [Int], weights: [Float]) {
      guard logits.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "moeRouterTopK", expected: "rank 2", actual: "\(logits.shape)"
        )
      }
      let seqLen = logits.shape.dimensions[0]
      if seqLen == 0 || topK <= 0 { return ([], []) }
      let packedBuf = try allocate(bytes: seqLen * 2 * topK * 4, usage: .storage)
      defer { release(packedBuf) }
      try moeRouterTopKDevice(
        logits: logits, topK: topK, normalizeWeights: normalizeWeights, outPacked: packedBuf
      )
      var raw = [UInt32](repeating: 0, count: seqLen * 2 * topK)
      try raw.withUnsafeMutableBytes { dst in
        try download(from: packedBuf, offset: 0, into: dst)
      }
      var indices: [Int] = []
      var weights: [Float] = []
      indices.reserveCapacity(seqLen * topK)
      weights.reserveCapacity(seqLen * topK)
      for t in 0..<seqLen {
        let base = t * 2 * topK
        for k in 0..<topK {
          indices.append(Int(raw[base + k]))
          weights.append(Float(bitPattern: raw[base + topK + k]))
        }
      }
      return (indices, weights)
    }

    public func moeRouterTopKAndHidden(
      logits: TensorView,
      hiddenStates: TensorView,
      topK: Int,
      normalizeWeights: Bool
    ) throws -> (indices: [Int], weights: [Float], hidden: [Float]) {
      let seqLen = logits.shape.dimensions[0]
      let packedBytes = max(4, seqLen * 2 * topK * 4)
      let packedBuf = try allocate(bytes: packedBytes, usage: .storage)
      defer { release(packedBuf) }
      try moeRouterTopKDevice(
        logits: logits, topK: topK, normalizeWeights: normalizeWeights, outPacked: packedBuf
      )
      let hiddenBytes = hiddenStates.shape.elementCount * 4
      let downloaded = try downloadBatch([
        BufferDownloadSegment(buffer: packedBuf, offset: 0, byteCount: seqLen * 2 * topK * 4),
        BufferDownloadSegment(
          buffer: hiddenStates.buffer, offset: hiddenStates.byteOffset, byteCount: hiddenBytes
        ),
      ])
      var indices: [Int] = []
      var weights: [Float] = []
      indices.reserveCapacity(seqLen * topK)
      weights.reserveCapacity(seqLen * topK)
      downloaded[0].withUnsafeBytes { raw in
        let u32 = raw.bindMemory(to: UInt32.self)
        for t in 0..<seqLen {
          let base = t * 2 * topK
          for k in 0..<topK {
            indices.append(Int(u32[base + k]))
            weights.append(Float(bitPattern: u32[base + topK + k]))
          }
        }
      }
      var hidden = [Float](repeating: 0, count: hiddenStates.shape.elementCount)
      downloaded[1].withUnsafeBytes { raw in
        hidden.withUnsafeMutableBytes { dst in
          if let s = raw.baseAddress, let d = dst.baseAddress, hiddenBytes > 0 {
            memcpy(d, s, hiddenBytes)
          }
        }
      }
      return (indices, weights, hidden)
    }

    public func linearIndirectExperts(
      input: TensorView,
      perSlotInput: Bool,
      matrix: ExpertMatrix,
      topkPacked: DeviceBuffer,
      topK: Int,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "linearIndirectExperts.input")
      try requireFloat32(output, operation: "linearIndirectExperts.output")
      guard let fmtCode = Self.formatCode(for: matrix.first.quantFormat) else {
        throw BackendError.unsupportedQuantFormat(
          operation: "linearIndirectExperts", format: matrix.first.quantFormat
        )
      }
      let totalSlots = output.shape.dimensions[0]
      let seqLen = totalSlots / max(1, topK)
      let outF = matrix.first.outFeatures
      let inF = matrix.first.inFeatures
      if totalSlots == 0 || outF == 0 { return }

      let rowBytes = try matrix.first.quantFormat.byteCount(forElementCount: inF)
      let xA = try device.lookupAllocation(input.buffer)
      let wA = try device.lookupAllocation(matrix.first.buffer)
      let tkA = try device.lookupAllocation(topkPacked)
      let yA = try device.lookupAllocation(output.buffer)

      struct IndirectLinearParams {
        var seqLen: UInt32
        var topK: UInt32
        var outFeatures: UInt32
        var inFeatures: UInt32
        var rowByteSize: UInt32
        var expertStrideBytes: UInt32
        var formatCode: UInt32
        var perSlotInput: UInt32
        var xOffset: UInt32
        var wByteOffset: UInt32
        var yOffset: UInt32
      }
      var pc = IndirectLinearParams(
        seqLen: UInt32(seqLen),
        topK: UInt32(topK),
        outFeatures: UInt32(outF),
        inFeatures: UInt32(inF),
        rowByteSize: UInt32(rowBytes),
        expertStrideBytes: UInt32(matrix.stride),
        formatCode: fmtCode,
        perSlotInput: perSlotInput ? 1 : 0,
        xOffset: UInt32(input.byteOffset / 4),
        wByteOffset: UInt32(matrix.first.byteOffset),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "linear_indirect_experts_f32")
      try device.encodeCompute(
        label: "moe_indirect_\(matrix.first.quantFormat.displayName)",
        pipeline: pso,
        gridGroups: MTLSize(width: (outF + 3) / 4, height: totalSlots, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [input.buffer.id, matrix.first.buffer.id, topkPacked.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(xA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(wA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(tkA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(yA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(device.iqGridBuffer, offset: 0, index: 4)
        enc.setBytes(&pc, length: MemoryLayout<IndirectLinearParams>.stride, index: 5)
      }
    }

    public func linearIndirectGateUpSiLU(
      input: TensorView,
      gate: ExpertMatrix,
      up: ExpertMatrix,
      topkPacked: DeviceBuffer,
      topK: Int,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "linearIndirectGateUpSiLU.input")
      try requireFloat32(output, operation: "linearIndirectGateUpSiLU.output")
      guard let gFmt = Self.formatCode(for: gate.first.quantFormat),
        let uFmt = Self.formatCode(for: up.first.quantFormat)
      else {
        throw BackendError.unsupportedQuantFormat(
          operation: "linearIndirectGateUpSiLU", format: gate.first.quantFormat
        )
      }
      let totalSlots = output.shape.dimensions[0]
      let seqLen = totalSlots / max(1, topK)
      let outF = gate.first.outFeatures
      let inF = gate.first.inFeatures
      if totalSlots == 0 || outF == 0 { return }

      let gRowBytes = try gate.first.quantFormat.byteCount(forElementCount: inF)
      let uRowBytes = try up.first.quantFormat.byteCount(forElementCount: inF)
      let xA = try device.lookupAllocation(input.buffer)
      let gA = try device.lookupAllocation(gate.first.buffer)
      let uA = try device.lookupAllocation(up.first.buffer)
      let tkA = try device.lookupAllocation(topkPacked)
      let yA = try device.lookupAllocation(output.buffer)

      struct IndirectGateUpParams {
        var seqLen: UInt32
        var topK: UInt32
        var outFeatures: UInt32
        var inFeatures: UInt32
        var gateRowByteSize: UInt32
        var upRowByteSize: UInt32
        var gateExpertStride: UInt32
        var upExpertStride: UInt32
        var gateFormatCode: UInt32
        var upFormatCode: UInt32
        var xOffset: UInt32
        var gateByteOffset: UInt32
        var upByteOffset: UInt32
        var yOffset: UInt32
      }
      var pc = IndirectGateUpParams(
        seqLen: UInt32(seqLen),
        topK: UInt32(topK),
        outFeatures: UInt32(outF),
        inFeatures: UInt32(inF),
        gateRowByteSize: UInt32(gRowBytes),
        upRowByteSize: UInt32(uRowBytes),
        gateExpertStride: UInt32(gate.stride),
        upExpertStride: UInt32(up.stride),
        gateFormatCode: gFmt,
        upFormatCode: uFmt,
        xOffset: UInt32(input.byteOffset / 4),
        gateByteOffset: UInt32(gate.first.byteOffset),
        upByteOffset: UInt32(up.first.byteOffset),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let guKernelName: String
      if gFmt == uFmt, let spec = Self.moeDecodeKernelNames(for: gFmt) {
        guKernelName = spec.gu
      } else {
        guKernelName = "linear_indirect_gate_up_silu_f32"
      }
      let pso = try pipelines.pipeline(named: guKernelName)
      try device.encodeCompute(
        label: "moe_gate_up_silu_\(gate.first.quantFormat.displayName)",
        pipeline: pso,
        gridGroups: MTLSize(width: (outF + 3) / 4, height: totalSlots, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [
          input.buffer.id, gate.first.buffer.id, up.first.buffer.id, topkPacked.id,
          output.buffer.id,
        ]
      ) { enc in
        enc.setBuffer(xA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(gA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(uA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(tkA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(yA.mtlBuffer, offset: 0, index: 4)
        enc.setBuffer(device.iqGridBuffer, offset: 0, index: 5)
        enc.setBytes(&pc, length: MemoryLayout<IndirectGateUpParams>.stride, index: 6)
      }
    }

    public func moeReduceWeightedDevice(
      accum: TensorView,
      expertOutputs: TensorView,
      topkPacked: DeviceBuffer,
      topK: Int
    ) throws {
      try requireFloat32(accum, operation: "moeReduceWeightedDevice.accum")
      try requireFloat32(expertOutputs, operation: "moeReduceWeightedDevice.expertOutputs")
      let seqLen = accum.shape.dimensions[0]
      let hiddenSize = accum.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || topK <= 0 { return }
      let aA = try device.lookupAllocation(accum.buffer)
      let eA = try device.lookupAllocation(expertOutputs.buffer)
      let tkA = try device.lookupAllocation(topkPacked)
      struct MoEReduceIdParams {
        var seqLen: UInt32
        var topK: UInt32
        var hiddenSize: UInt32
        var accumOffset: UInt32
        var expOutOffset: UInt32
      }
      var pc = MoEReduceIdParams(
        seqLen: UInt32(seqLen),
        topK: UInt32(topK),
        hiddenSize: UInt32(hiddenSize),
        accumOffset: UInt32(accum.byteOffset / 4),
        expOutOffset: UInt32(expertOutputs.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "moe_reduce_weighted_id_f32")
      try device.encodeCompute(
        label: "moe_reduce_weighted_id",
        pipeline: pso,
        gridGroups: MTLSize(width: (hiddenSize + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [accum.buffer.id, expertOutputs.buffer.id, topkPacked.id]
      ) { enc in
        enc.setBuffer(aA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(eA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(tkA.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<MoEReduceIdParams>.stride, index: 3)
      }
    }

    private static func moeDecodeKernelNames(for fmtCode: UInt32) -> (gu: String, dn: String)? {
      switch fmtCode {
      case 4: return ("moe_gu_dec_q4_k", "moe_dn_dec_q4_k")
      case 5: return ("moe_gu_dec_q5_k", "moe_dn_dec_q5_k")
      case 6: return ("moe_gu_dec_q6_k", "moe_dn_dec_q6_k")
      case 10: return ("moe_gu_dec_iq4_xs", "moe_dn_dec_iq4_xs")
      case 13: return ("moe_gu_dec_iq2_s", "moe_dn_dec_iq2_s")
      case 14: return ("moe_gu_dec_iq3_xxs", "moe_dn_dec_iq3_xxs")
      case 15: return ("moe_gu_dec_iq3_s", "moe_dn_dec_iq3_s")
      default: return nil
      }
    }

    public func forwardIndirectMoERoutedPrefill(
      input: TensorView,
      gate: ExpertMatrix,
      up: ExpertMatrix,
      down: ExpertMatrix,
      topkPacked: DeviceBuffer,
      topK: Int,
      accum: TensorView
    ) throws {
      let seqLen = input.shape.dimensions[0]
      let inF = gate.first.inFeatures
      let interF = gate.first.outFeatures
      let hiddenF = down.first.outFeatures
      let totalSlots = seqLen * topK
      guard seqLen >= 4, gate.count <= 256,
        inF.isMultiple(of: 32), interF.isMultiple(of: 32),
        let gFmt = Self.formatCode(for: gate.first.quantFormat),
        let uFmt = Self.formatCode(for: up.first.quantFormat),
        let dFmt = Self.formatCode(for: down.first.quantFormat),
        gFmt == uFmt,
        let guNames = Self.moeGemmKernelNames(for: gFmt),
        let dnNames = Self.moeGemmKernelNames(for: dFmt)
      else {
        // 小バッチまたは非対応フォーマットは標準間接経路へフォールバック
        let act = try allocateTensor(shape: try TensorShape([totalSlots, interF]))
        defer { release(act.buffer) }
        let out = try allocateTensor(shape: try TensorShape([totalSlots, hiddenF]))
        defer { release(out.buffer) }
        try linearIndirectGateUpSiLU(
          input: input, gate: gate, up: up, topkPacked: topkPacked, topK: topK, output: act)
        try linearIndirectExperts(
          input: act, perSlotInput: true, matrix: down, topkPacked: topkPacked, topK: topK,
          output: out)
        try moeReduceWeightedDevice(
          accum: accum, expertOutputs: out, topkPacked: topkPacked, topK: topK)
        return
      }

      let useM4 =
        pipelines.hasMetal4TensorKernels && inF.isMultiple(of: 32) && interF.isMultiple(of: 32)
      let m4BM: Int = (seqLen >= 512) ? 32 : 16
      let m4GUNames = useM4 ? Self.moeGemmM4KernelNames(for: gFmt, bm: m4BM) : nil
      let m4DnNames = useM4 ? Self.moeGemmM4KernelNames(for: dFmt, bm: m4BM) : nil
      let runM4MoE = (m4GUNames != nil && m4DnNames != nil)
      let guKernelName = runM4MoE ? m4GUNames!.gu : guNames.gu
      let dnKernelName = runM4MoE ? m4DnNames!.dn : dnNames.dn
      let effectiveBM = runM4MoE ? m4BM : 16
      let tileStructBytes = (2 + effectiveBM * 2) * 4
      let buildKernelName =
        (effectiveBM == 32) ? "moe_build_expert_tiles32_f32" : "moe_build_expert_tiles_f32"

      // タイル配列: BM=16 は 136 bytes/tile、BM=32 は 264 bytes/tile
      let maxTiles = max(1, totalSlots)
      let tilesBuf = try persistentScratch(
        "moe_prefill_tiles", minBytes: maxTiles * tileStructBytes)
      let indirectGUBuf = try persistentScratch("moe_prefill_ind_gu", minBytes: 16)
      let indirectDownBuf = try persistentScratch("moe_prefill_ind_dn", minBytes: 16)
      let actElemBytes = runM4MoE ? 2 : 4
      let actBuf = try persistentScratch(
        "moe_prefill_act", minBytes: totalSlots * interF * actElemBytes)

      let tkA = try device.lookupAllocation(topkPacked)
      let tilesA = try device.lookupAllocation(tilesBuf)
      let indGUA = try device.lookupAllocation(indirectGUBuf)
      let indDnA = try device.lookupAllocation(indirectDownBuf)

      // 1. GPU Expert タイル構築 + 間接ディスパッチ引数生成
      struct MoETileBuildParams {
        var seqLen: UInt32
        var topK: UInt32
        var numExperts: UInt32
        var gateUpGridX: UInt32
        var downGridX: UInt32
      }
      var buildPC = MoETileBuildParams(
        seqLen: UInt32(seqLen),
        topK: UInt32(topK),
        numExperts: UInt32(gate.count),
        gateUpGridX: UInt32((interF + 63) / 64),
        downGridX: UInt32((hiddenF + 63) / 64)
      )
      let buildPSO = try pipelines.pipeline(named: buildKernelName)
      try device.encodeCompute(
        label: "moe_build_tiles",
        pipeline: buildPSO,
        gridGroups: MTLSize(width: 1, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [topkPacked.id, tilesBuf.id, indirectGUBuf.id, indirectDownBuf.id],
        readIDs: [topkPacked.id],
        writeIDs: [tilesBuf.id, indirectGUBuf.id, indirectDownBuf.id]
      ) { enc in
        enc.setBuffer(tkA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(tilesA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(indGUA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(indDnA.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&buildPC, length: MemoryLayout<MoETileBuildParams>.stride, index: 4)
      }

      // 2. Grouped Gate + Up + SiLU (Metal 4: FP16 xHalf/actBuf + hoisted superblock, Metal 3: FP32)
      let gA = try device.lookupAllocation(gate.first.buffer)
      let uA = try device.lookupAllocation(up.first.buffer)
      let actA = try device.lookupAllocation(actBuf)
      let gRowBytes = try gate.first.quantFormat.byteCount(forElementCount: inF)
      let uRowBytes = try up.first.quantFormat.byteCount(forElementCount: inF)
      struct MoEGroupedGateUpParams {
        var outFeatures: UInt32
        var inFeatures: UInt32
        var gateRowByteSize: UInt32
        var upRowByteSize: UInt32
        var gateExpertStride: UInt32
        var upExpertStride: UInt32
        var gateFormatCode: UInt32
        var upFormatCode: UInt32
        var xOffset: UInt32
        var gateByteOffset: UInt32
        var upByteOffset: UInt32
        var yOffset: UInt32
      }
      if runM4MoE {
        let xHalfBuf = try ensureHalfInputBuffer(for: input, elemCount: seqLen * inF)
        let xHalfA = try device.lookupAllocation(xHalfBuf)
        var guPC = MoEGroupedGateUpParams(
          outFeatures: UInt32(interF),
          inFeatures: UInt32(inF),
          gateRowByteSize: UInt32(gRowBytes),
          upRowByteSize: UInt32(uRowBytes),
          gateExpertStride: UInt32(gate.stride),
          upExpertStride: UInt32(up.stride),
          gateFormatCode: gFmt,
          upFormatCode: uFmt,
          xOffset: 0,
          gateByteOffset: UInt32(gate.first.byteOffset),
          upByteOffset: UInt32(up.first.byteOffset),
          yOffset: 0
        )
        let guPSO = try pipelines.pipeline(named: guKernelName)
        try device.encodeComputeIndirect(
          label: "moe_grouped_gu_m4_\(gate.first.quantFormat.displayName)",
          pipeline: guPSO,
          indirectBuffer: indGUA.mtlBuffer,
          indirectBufferOffset: 0,
          threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
          touchedIDs: [
            xHalfBuf.id, gate.first.buffer.id, up.first.buffer.id, tilesBuf.id, actBuf.id,
          ]
        ) { enc in
          enc.setBuffer(xHalfA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(gA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(uA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(tilesA.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(actA.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(device.iqGridBuffer, offset: 0, index: 5)
          enc.setBytes(&guPC, length: MemoryLayout<MoEGroupedGateUpParams>.stride, index: 6)
        }

        // 3. Grouped Down + Fused Hardware atomic_float Weighted Reduce directly into accum
        //    (expOutBuf [640 MB @ pp256 / 5.1 GB @ pp2048] と moe_reduce_weighted_id を完全排除)
        let dA = try device.lookupAllocation(down.first.buffer)
        let accA = try device.lookupAllocation(accum.buffer)
        let dRowBytes = try down.first.quantFormat.byteCount(forElementCount: interF)
        struct MoEGroupedDownM4Params {
          var outFeatures: UInt32
          var inFeatures: UInt32
          var rowByteSize: UInt32
          var expertStride: UInt32
          var formatCode: UInt32
          var topK: UInt32
          var xOffset: UInt32
          var wByteOffset: UInt32
          var yOffset: UInt32
        }
        var dnPC = MoEGroupedDownM4Params(
          outFeatures: UInt32(hiddenF),
          inFeatures: UInt32(interF),
          rowByteSize: UInt32(dRowBytes),
          expertStride: UInt32(down.stride),
          formatCode: dFmt,
          topK: UInt32(topK),
          xOffset: 0,
          wByteOffset: UInt32(down.first.byteOffset),
          yOffset: UInt32(accum.byteOffset / 4)
        )
        let dnPSO = try pipelines.pipeline(named: dnKernelName)
        try device.encodeComputeIndirect(
          label: "moe_grouped_dn_m4_\(down.first.quantFormat.displayName)",
          pipeline: dnPSO,
          indirectBuffer: indDnA.mtlBuffer,
          indirectBufferOffset: 0,
          threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
          touchedIDs: [
            actBuf.id, down.first.buffer.id, tilesBuf.id, topkPacked.id, accum.buffer.id,
          ]
        ) { enc in
          enc.setBuffer(actA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(dA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(tilesA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(tkA.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(accA.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(device.iqGridBuffer, offset: 0, index: 5)
          enc.setBytes(&dnPC, length: MemoryLayout<MoEGroupedDownM4Params>.stride, index: 6)
        }
        return
      }

      // Metal 3 フォールバック経路（FP32 actBuf / expOutBuf + moeReduceWeightedDevice）
      let expOutBuf = try persistentScratch("moe_prefill_out", minBytes: totalSlots * hiddenF * 4)
      let actView = try TensorView(
        buffer: actBuf, shape: TensorShape([totalSlots, interF]), dtype: .float32)
      let expOutView = try TensorView(
        buffer: expOutBuf, shape: TensorShape([totalSlots, hiddenF]), dtype: .float32)
      let xA = try device.lookupAllocation(input.buffer)
      var guPC = MoEGroupedGateUpParams(
        outFeatures: UInt32(interF),
        inFeatures: UInt32(inF),
        gateRowByteSize: UInt32(gRowBytes),
        upRowByteSize: UInt32(uRowBytes),
        gateExpertStride: UInt32(gate.stride),
        upExpertStride: UInt32(up.stride),
        gateFormatCode: gFmt,
        upFormatCode: uFmt,
        xOffset: UInt32(input.byteOffset / 4),
        gateByteOffset: UInt32(gate.first.byteOffset),
        upByteOffset: UInt32(up.first.byteOffset),
        yOffset: 0
      )
      let guPSO = try pipelines.pipeline(named: guKernelName)
      try device.encodeComputeIndirect(
        label: "moe_grouped_gu_sg_\(gate.first.quantFormat.displayName)",
        pipeline: guPSO,
        indirectBuffer: indGUA.mtlBuffer,
        indirectBufferOffset: 0,
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [
          input.buffer.id, gate.first.buffer.id, up.first.buffer.id, tilesBuf.id, actBuf.id,
        ]
      ) { enc in
        enc.setBuffer(xA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(gA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(uA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(tilesA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(actA.mtlBuffer, offset: 0, index: 4)
        enc.setBuffer(device.iqGridBuffer, offset: 0, index: 5)
        enc.setBytes(&guPC, length: MemoryLayout<MoEGroupedGateUpParams>.stride, index: 6)
      }

      // 3. Grouped Down Projection (Metal 3 simdgroup_half8x8)
      let dA = try device.lookupAllocation(down.first.buffer)
      let outA = try device.lookupAllocation(expOutBuf)
      let dRowBytes = try down.first.quantFormat.byteCount(forElementCount: interF)
      struct MoEGroupedDownParams {
        var outFeatures: UInt32
        var inFeatures: UInt32
        var rowByteSize: UInt32
        var expertStride: UInt32
        var formatCode: UInt32
        var xOffset: UInt32
        var wByteOffset: UInt32
        var yOffset: UInt32
      }
      var dnPC = MoEGroupedDownParams(
        outFeatures: UInt32(hiddenF),
        inFeatures: UInt32(interF),
        rowByteSize: UInt32(dRowBytes),
        expertStride: UInt32(down.stride),
        formatCode: dFmt,
        xOffset: 0,
        wByteOffset: UInt32(down.first.byteOffset),
        yOffset: 0
      )
      let dnPSO = try pipelines.pipeline(named: dnKernelName)
      try device.encodeComputeIndirect(
        label: "moe_grouped_dn_sg_\(down.first.quantFormat.displayName)",
        pipeline: dnPSO,
        indirectBuffer: indDnA.mtlBuffer,
        indirectBufferOffset: 0,
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [actView.buffer.id, down.first.buffer.id, tilesBuf.id, expOutView.buffer.id]
      ) { enc in
        enc.setBuffer(actA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(dA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(tilesA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(outA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(device.iqGridBuffer, offset: 0, index: 4)
        enc.setBytes(&dnPC, length: MemoryLayout<MoEGroupedDownParams>.stride, index: 5)
      }

      // 4. Weighted Reduce into accum
      try moeReduceWeightedDevice(
        accum: accum, expertOutputs: expOutView, topkPacked: topkPacked, topK: topK)
    }

    public func forwardIndirectMoEDecode(
      hiddenStates: TensorView,
      routerGate: MatrixWeightView,
      sharedGateProj: MatrixWeightView,
      sharedUpProj: MatrixWeightView,
      sharedDownProj: MatrixWeightView,
      sharedExpertGate: MatrixWeightView,
      routedGate: ExpertMatrix,
      routedUp: ExpertMatrix,
      routedDown: ExpertMatrix,
      topK: Int,
      normalizeWeights: Bool,
      preQuantizedInputQ81: DeviceBuffer?
    ) throws -> TensorView? {
      try forwardIndirectMoEFusedSmallBatch(
        hiddenStates: hiddenStates,
        routerGate: routerGate,
        sharedGateProj: sharedGateProj,
        sharedUpProj: sharedUpProj,
        sharedDownProj: sharedDownProj,
        sharedExpertGate: sharedExpertGate,
        routedGate: routedGate,
        routedUp: routedUp,
        routedDown: routedDown,
        topK: topK,
        normalizeWeights: normalizeWeights
      )
    }

    public func forwardIndirectMoEBatch4(
      hiddenStates: TensorView,
      routerGate: MatrixWeightView,
      sharedGateProj: MatrixWeightView,
      sharedUpProj: MatrixWeightView,
      sharedDownProj: MatrixWeightView,
      sharedExpertGate: MatrixWeightView,
      routedGate: ExpertMatrix,
      routedUp: ExpertMatrix,
      routedDown: ExpertMatrix,
      topK: Int,
      normalizeWeights: Bool,
      preQuantizedInputQ81: DeviceBuffer?
    ) throws -> TensorView? {
      try forwardIndirectMoEFusedSmallBatch(
        hiddenStates: hiddenStates,
        routerGate: routerGate,
        sharedGateProj: sharedGateProj,
        sharedUpProj: sharedUpProj,
        sharedDownProj: sharedDownProj,
        sharedExpertGate: sharedExpertGate,
        routedGate: routedGate,
        routedUp: routedUp,
        routedDown: routedDown,
        topK: topK,
        normalizeWeights: normalizeWeights
      )
    }

    private func forwardIndirectMoEFusedSmallBatch(
      hiddenStates: TensorView,
      routerGate: MatrixWeightView,
      sharedGateProj: MatrixWeightView,
      sharedUpProj: MatrixWeightView,
      sharedDownProj: MatrixWeightView,
      sharedExpertGate: MatrixWeightView,
      routedGate: ExpertMatrix,
      routedUp: ExpertMatrix,
      routedDown: ExpertMatrix,
      topK: Int,
      normalizeWeights: Bool
    ) throws -> TensorView? {
      guard hiddenStates.shape.rank == 2 else { return nil }
      let seqLen = hiddenStates.shape.dimensions[0]
      let hiddenSize = hiddenStates.shape.dimensions[1]
      guard (1...4).contains(seqLen),
        let rDownFmt = Self.formatCode(for: routedDown.first.quantFormat),
        let sDownFmt = Self.formatCode(for: sharedDownProj.quantFormat)
      else {
        return nil
      }

      let numExperts = routerGate.outFeatures
      let routedInter = routedGate.first.outFeatures
      let sharedInter = sharedGateProj.outFeatures

      // 永続スクラッチバッファを再利用して Decode/MTP 毎層の中間バッファ確保・解放コストを削減
      let routerLogitsBuf = try persistentScratch(
        "moe_router_logits", minBytes: seqLen * numExperts * 4)
      let routerLogits = try TensorView(
        buffer: routerLogitsBuf, shape: TensorShape([seqLen, numExperts]), dtype: .float32)
      let topkPackedBuf = try persistentScratch(
        "moe_topk_packed", minBytes: seqLen * 2 * topK * 4)
      let sharedGateBuf = try persistentScratch("moe_shared_gate", minBytes: seqLen * 4)
      let sharedGateLogits = try TensorView(
        buffer: sharedGateBuf, shape: TensorShape([seqLen, 1]), dtype: .float32)
      let sharedActBuf = try persistentScratch(
        "moe_shared_act", minBytes: seqLen * sharedInter * 4)
      let sharedAct = try TensorView(
        buffer: sharedActBuf, shape: TensorShape([seqLen, sharedInter]), dtype: .float32)
      let routedActBuf = try persistentScratch(
        "moe_routed_act", minBytes: seqLen * topK * routedInter * 4)
      let routedAct = try TensorView(
        buffer: routedActBuf, shape: TensorShape([seqLen * topK, routedInter]), dtype: .float32)

      // 1. Router + Shared Gate (seqLen == 1 かつ双方 F32 のときは単一カーネルで 40 回の 1-TG ディスパッチを排除) + Shared Gate+Up+SiLU
      if seqLen == 1,
        Self.formatCode(for: routerGate.quantFormat) == 0,
        Self.formatCode(for: sharedExpertGate.quantFormat) == 0,
        sharedExpertGate.outFeatures == 1,
        hiddenSize.isMultiple(of: 4)
      {
        let xA = try device.lookupAllocation(hiddenStates.buffer)
        let rA = try device.lookupAllocation(routerGate.buffer)
        let sA = try device.lookupAllocation(sharedExpertGate.buffer)
        let rlA = try device.lookupAllocation(routerLogitsBuf)
        let sgA = try device.lookupAllocation(sharedGateBuf)
        let routerGridX = (numExperts + 3) / 4
        struct LinearF32DualParams {
          var outFeatures: UInt32
          var inFeatures: UInt32
          var routerGridX: UInt32
          var xOffset: UInt32
          var w0ByteOffset: UInt32
          var w1ByteOffset: UInt32
          var y0Offset: UInt32
          var y1Offset: UInt32
        }
        var dualPC = LinearF32DualParams(
          outFeatures: UInt32(numExperts),
          inFeatures: UInt32(hiddenSize),
          routerGridX: UInt32(routerGridX),
          xOffset: UInt32(hiddenStates.byteOffset / 4),
          w0ByteOffset: UInt32(routerGate.byteOffset),
          w1ByteOffset: UInt32(sharedExpertGate.byteOffset),
          y0Offset: 0,
          y1Offset: 0
        )
        let dualPSO = try pipelines.pipeline(named: "linear_f32_decode_router_sgate_f32")
        try device.encodeCompute(
          label: "linear_F32_router_sgate",
          pipeline: dualPSO,
          gridGroups: MTLSize(width: routerGridX + 1, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
          touchedIDs: [
            hiddenStates.buffer.id, routerGate.buffer.id, sharedExpertGate.buffer.id,
            routerLogitsBuf.id, sharedGateBuf.id,
          ],
          readIDs: [hiddenStates.buffer.id, routerGate.buffer.id, sharedExpertGate.buffer.id],
          writeIDs: [routerLogitsBuf.id, sharedGateBuf.id]
        ) { enc in
          enc.setBuffer(xA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(rA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(sA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(rlA.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(sgA.mtlBuffer, offset: 0, index: 4)
          enc.setBytes(&dualPC, length: MemoryLayout<LinearF32DualParams>.stride, index: 5)
        }
      } else {
        try linear(input: hiddenStates, weight: routerGate, output: routerLogits)
        try linear(input: hiddenStates, weight: sharedExpertGate, output: sharedGateLogits)
      }
      try linearGateUpSiLU(
        input: hiddenStates, gateWeight: sharedGateProj, upWeight: sharedUpProj, output: sharedAct)
      // 2. Router Top-K
      try moeRouterTopKDevice(
        logits: routerLogits, topK: topK, normalizeWeights: normalizeWeights,
        outPacked: topkPackedBuf)
      // 3. Routed Gate + Up + SiLU
      try linearIndirectGateUpSiLU(
        input: hiddenStates, gate: routedGate, up: routedUp, topkPacked: topkPackedBuf,
        topK: topK, output: routedAct)

      // 4. 融合 Routed Down + Weighted Reduce + Shared Down + Sigmoid Gate Add -> output
      let output = try allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
      do {
        let rRowBytes = try routedDown.first.quantFormat.byteCount(forElementCount: routedInter)
        let sRowBytes = try sharedDownProj.quantFormat.byteCount(forElementCount: sharedInter)
        let rActA = try device.lookupAllocation(routedAct.buffer)
        let rWA = try device.lookupAllocation(routedDown.first.buffer)
        let tkA = try device.lookupAllocation(topkPackedBuf)
        let sActA = try device.lookupAllocation(sharedAct.buffer)
        let sWA = try device.lookupAllocation(sharedDownProj.buffer)
        let sgA = try device.lookupAllocation(sharedGateLogits.buffer)
        let oA = try device.lookupAllocation(output.buffer)
        struct MoEDownReduceSharedParams {
          var seqLen: UInt32
          var topK: UInt32
          var hiddenSize: UInt32
          var routedInterDim: UInt32
          var sharedInterDim: UInt32
          var routedRowByteSize: UInt32
          var routedExpertStride: UInt32
          var routedFormatCode: UInt32
          var sharedRowByteSize: UInt32
          var sharedFormatCode: UInt32
          var routedActOffset: UInt32
          var routedWByteOffset: UInt32
          var sharedActOffset: UInt32
          var sharedWByteOffset: UInt32
          var sharedGateLogitOffset: UInt32
          var outOffset: UInt32
        }
        var pc = MoEDownReduceSharedParams(
          seqLen: UInt32(seqLen),
          topK: UInt32(topK),
          hiddenSize: UInt32(hiddenSize),
          routedInterDim: UInt32(routedInter),
          sharedInterDim: UInt32(sharedInter),
          routedRowByteSize: UInt32(rRowBytes),
          routedExpertStride: UInt32(routedDown.stride),
          routedFormatCode: rDownFmt,
          sharedRowByteSize: UInt32(sRowBytes),
          sharedFormatCode: sDownFmt,
          routedActOffset: UInt32(routedAct.byteOffset / 4),
          routedWByteOffset: UInt32(routedDown.first.byteOffset),
          sharedActOffset: UInt32(sharedAct.byteOffset / 4),
          sharedWByteOffset: UInt32(sharedDownProj.byteOffset),
          sharedGateLogitOffset: UInt32(sharedGateLogits.byteOffset / 4),
          outOffset: UInt32(output.byteOffset / 4)
        )
        let dnSpec = Self.moeDecodeKernelNames(for: rDownFmt)?.dn
        let dnKernelName = dnSpec ?? "moe_down_reduce_shared_f32"
        // IQ2_S (13) は 4-col/SG (16 列/TG)、K-Quant/IQ4_XS/IQ3_XXS/IQ3_S (4, 5, 6, 10, 14, 15) は
        // 2-col/SG (8 列/TG) + 並列 Expert 経路でヘッダ復号とレジスタスピルを削減する。
        let colsPerTG: Int =
          if dnSpec == nil {
            4
          } else if rDownFmt == 13 {
            16
          } else {
            8
          }
        let dnGridX = (hiddenSize + colsPerTG - 1) / colsPerTG
        let pso = try pipelines.pipeline(named: dnKernelName)
        try device.encodeCompute(
          label: "moe_down_reduce_shared_\(routedDown.first.quantFormat.displayName)",
          pipeline: pso,
          gridGroups: MTLSize(width: dnGridX, height: seqLen, depth: 1),
          threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
          touchedIDs: [
            routedAct.buffer.id, routedDown.first.buffer.id, topkPackedBuf.id,
            sharedAct.buffer.id, sharedDownProj.buffer.id, sharedGateLogits.buffer.id,
            output.buffer.id,
          ]
        ) { enc in
          enc.setBuffer(rActA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(rWA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(tkA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(sActA.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(sWA.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(sgA.mtlBuffer, offset: 0, index: 5)
          enc.setBuffer(oA.mtlBuffer, offset: 0, index: 6)
          enc.setBuffer(device.iqGridBuffer, offset: 0, index: 7)
          enc.setBytes(&pc, length: MemoryLayout<MoEDownReduceSharedParams>.stride, index: 8)
        }
        return output
      } catch {
        release(output.buffer)
        throw error
      }
    }
  }
#endif
