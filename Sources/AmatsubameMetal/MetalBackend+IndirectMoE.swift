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
      let pso = try pipelines.pipeline(named: "moe_router_topk_f32")
      try device.encodeCompute(
        label: "moe_router_topk",
        pipeline: pso,
        gridGroups: MTLSize(width: seqLen, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [logits.buffer.id, outPacked.id]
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
      let pso = try pipelines.pipeline(named: "linear_indirect_gate_up_silu_f32")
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
  }
#endif
