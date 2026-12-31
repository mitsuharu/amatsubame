import AmatsubameBackend
import AmatsubameCore
import Foundation

#if os(macOS) && canImport(Metal)
  import Darwin
  import Metal

  extension MetalBackend: DeviceSparseAttentionBackend {
    public func fusedAttnQKVSplitNormRoPE(
      qkvCombined: TensorView,
      qNormWeight: TensorView,
      kNormWeight: TensorView,
      numHeads: Int,
      numKVHeads: Int,
      headDim: Int,
      rotaryDim: Int,
      posBase: Int,
      ropeTheta: Double,
      eps: Float,
      weightOffset: Float,
      qOut: TensorView,
      kOut: TensorView,
      vOut: TensorView,
      gateOut: TensorView
    ) throws {
      try requireFloat32(qkvCombined, operation: "fusedAttnQKV.qkv")
      try requireFloat32(qNormWeight, operation: "fusedAttnQKV.qNorm")
      try requireFloat32(kNormWeight, operation: "fusedAttnQKV.kNorm")
      try requireFloat32(qOut, operation: "fusedAttnQKV.qOut")
      try requireFloat32(kOut, operation: "fusedAttnQKV.kOut")
      try requireFloat32(vOut, operation: "fusedAttnQKV.vOut")
      try requireFloat32(gateOut, operation: "fusedAttnQKV.gateOut")
      let seqLen = qkvCombined.shape.dimensions[0]
      if seqLen == 0 { return }

      let qkvA = try device.lookupAllocation(qkvCombined.buffer)
      let qnA = try device.lookupAllocation(qNormWeight.buffer)
      let knA = try device.lookupAllocation(kNormWeight.buffer)
      let qA = try device.lookupAllocation(qOut.buffer)
      let kA = try device.lookupAllocation(kOut.buffer)
      let vA = try device.lookupAllocation(vOut.buffer)
      let gA = try device.lookupAllocation(gateOut.buffer)

      struct AttnQKVPrepParams {
        var seqLen: UInt32
        var numHeads: UInt32
        var numKVHeads: UInt32
        var headDim: UInt32
        var rotaryDim: UInt32
        var posBase: Int32
        var logRopeTheta: Float
        var eps: Float
        var weightOffset: Float
        var qkvOffset: UInt32
        var qNormOffset: UInt32
        var kNormOffset: UInt32
        var qOutOffset: UInt32
        var kOutOffset: UInt32
        var vOutOffset: UInt32
        var gateOutOffset: UInt32
      }
      var pc = AttnQKVPrepParams(
        seqLen: UInt32(seqLen),
        numHeads: UInt32(numHeads),
        numKVHeads: UInt32(numKVHeads),
        headDim: UInt32(headDim),
        rotaryDim: UInt32(rotaryDim),
        posBase: Int32(posBase),
        logRopeTheta: Float(log(ropeTheta)),
        eps: eps,
        weightOffset: weightOffset,
        qkvOffset: UInt32(qkvCombined.byteOffset / 4),
        qNormOffset: UInt32(qNormWeight.byteOffset / 4),
        kNormOffset: UInt32(kNormWeight.byteOffset / 4),
        qOutOffset: UInt32(qOut.byteOffset / 4),
        kOutOffset: UInt32(kOut.byteOffset / 4),
        vOutOffset: UInt32(vOut.byteOffset / 4),
        gateOutOffset: UInt32(gateOut.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "attn_qkv_split_norm_rope_f32")
      try device.encodeCompute(
        label: "attn_qkv_split_norm_rope",
        pipeline: pso,
        gridGroups: MTLSize(width: numHeads + 2 * numKVHeads, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [
          qkvCombined.buffer.id, qNormWeight.buffer.id, kNormWeight.buffer.id,
          qOut.buffer.id, kOut.buffer.id, vOut.buffer.id, gateOut.buffer.id,
        ]
      ) { enc in
        enc.setBuffer(qkvA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(qnA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(knA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(qA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(kA.mtlBuffer, offset: 0, index: 4)
        enc.setBuffer(vA.mtlBuffer, offset: 0, index: 5)
        enc.setBuffer(gA.mtlBuffer, offset: 0, index: 6)
        enc.setBytes(&pc, length: MemoryLayout<AttnQKVPrepParams>.stride, index: 7)
      }
    }

    private struct GQAParams {
      var seqLen: UInt32
      var numQHeads: UInt32
      var numKVHeads: UInt32
      var headDim: UInt32
      var totalKVLen: UInt32
      var pastLen: UInt32
      var scale: Float
      var kvMode: UInt32
      var qOffset: UInt32
      var kByteOffset: UInt32
      var vByteOffset: UInt32
      var outOffset: UInt32
      var numSplits: UInt32
      var budgetGroups: UInt32
      var compressRatio: UInt32
      var selectedStride: UInt32
    }

    private func kvMode(for dtype: DType) throws -> UInt32 {
      switch dtype {
      case .float32: return 0
      case .float16: return 1
      case .int8: return 2
      default:
        throw BackendError.unsupportedDType(operation: "causalGQAAttention.kv", dtype: dtype)
      }
    }

    public func causalGQAAttention(
      q: TensorView,
      k: TensorView,
      v: TensorView,
      pastLen: Int,
      scale: Float,
      output: TensorView
    ) throws {
      try requireFloat32(q, operation: "causalGQAAttention.q")
      try requireFloat32(output, operation: "causalGQAAttention.output")
      guard k.dtype == v.dtype else {
        throw BackendError.unsupportedDType(operation: "causalGQAAttention.v", dtype: v.dtype)
      }
      let mode = try kvMode(for: k.dtype)
      let seqLen = q.shape.dimensions[0]
      let numQHeads = q.shape.dimensions[1]
      let headDim = q.shape.dimensions[2]
      let totalKVLen = k.shape.dimensions[0]
      let numKVHeads = k.shape.dimensions[1]
      if seqLen == 0 || numQHeads == 0 || totalKVLen == 0 { return }
      guard headDim <= 256 else {
        throw MetalError.invalidDispatch(
          reason: "causalGQAAttention headDim \(headDim) exceeds 256."
        )
      }

      let qA = try device.lookupAllocation(q.buffer)
      let kA = try device.lookupAllocation(k.buffer)
      let vA = try device.lookupAllocation(v.buffer)
      let oA = try device.lookupAllocation(output.buffer)
      let validKV = min(pastLen + seqLen, totalKVLen)

      if seqLen <= 4 && validKV >= 64 && headDim.isMultiple(of: 4) {
        let numSplits = min(16, max(4, validKV / 32))
        let partialOutBytes = seqLen * numQHeads * numSplits * headDim * 4
        let partialLSEBytes = seqLen * numQHeads * numSplits * 2 * 4
        let pOutBuf = try persistentScratch("gqa_splitk_out", minBytes: partialOutBytes)
        let pLSEBuf = try persistentScratch("gqa_splitk_lse", minBytes: partialLSEBytes)
        let pOutA = try device.lookupAllocation(pOutBuf)
        let pLSEA = try device.lookupAllocation(pLSEBuf)

        var pc = GQAParams(
          seqLen: UInt32(seqLen),
          numQHeads: UInt32(numQHeads),
          numKVHeads: UInt32(numKVHeads),
          headDim: UInt32(headDim),
          totalKVLen: UInt32(totalKVLen),
          pastLen: UInt32(pastLen),
          scale: scale,
          kvMode: mode,
          qOffset: UInt32(q.byteOffset / 4),
          kByteOffset: UInt32(k.byteOffset),
          vByteOffset: UInt32(v.byteOffset),
          outOffset: UInt32(output.byteOffset / 4),
          numSplits: UInt32(numSplits),
          budgetGroups: 0,
          compressRatio: 1,
          selectedStride: 0
        )
        let pso1 = try pipelines.pipeline(named: "gqa_attention_splitk_stage1_f32")
        try device.encodeCompute(
          label: "gqa_splitk_stage1",
          pipeline: pso1,
          gridGroups: MTLSize(width: numQHeads, height: numSplits, depth: seqLen),
          threadgroupSize: MTLSize(width: 32, height: 1, depth: 1),
          touchedIDs: [q.buffer.id, k.buffer.id, v.buffer.id, pOutBuf.id, pLSEBuf.id]
        ) { enc in
          enc.setBuffer(qA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(kA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(vA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(pOutA.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(pLSEA.mtlBuffer, offset: 0, index: 4)
          enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 5)
        }

        let pso2 = try pipelines.pipeline(named: "gqa_attention_splitk_stage2_f32")
        try device.encodeCompute(
          label: "gqa_splitk_stage2",
          pipeline: pso2,
          gridGroups: MTLSize(width: numQHeads, height: seqLen, depth: 1),
          threadgroupSize: MTLSize(width: 32, height: 1, depth: 1),
          touchedIDs: [pOutBuf.id, pLSEBuf.id, output.buffer.id]
        ) { enc in
          enc.setBuffer(pOutA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(pLSEA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(oA.mtlBuffer, offset: 0, index: 2)
          enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 3)
        }
        return
      }

      var pc = GQAParams(
        seqLen: UInt32(seqLen),
        numQHeads: UInt32(numQHeads),
        numKVHeads: UInt32(numKVHeads),
        headDim: UInt32(headDim),
        totalKVLen: UInt32(totalKVLen),
        pastLen: UInt32(pastLen),
        scale: scale,
        kvMode: mode,
        qOffset: UInt32(q.byteOffset / 4),
        kByteOffset: UInt32(k.byteOffset),
        vByteOffset: UInt32(v.byteOffset),
        outOffset: UInt32(output.byteOffset / 4),
        numSplits: 1,
        budgetGroups: 0,
        compressRatio: 1,
        selectedStride: 0
      )
      let gqaGroup = numQHeads / max(1, numKVHeads)
      if pipelines.hasMetal4TensorKernels,
        mode == 1,
        headDim == 256,
        seqLen >= 8,
        gqaGroup > 0,
        gqaGroup <= 16,
        (16 % gqaGroup) == 0
      {
        let bq = 16 / gqaGroup
        let pso = try pipelines.pipeline(named: "gqa_attention_m4_f16kv_f32")
        try device.encodeCompute(
          label: "gqa_attention_m4",
          pipeline: pso,
          gridGroups: MTLSize(width: numKVHeads, height: (seqLen + bq - 1) / bq, depth: 1),
          threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
          touchedIDs: [q.buffer.id, k.buffer.id, v.buffer.id, output.buffer.id],
          readIDs: [q.buffer.id, k.buffer.id, v.buffer.id],
          writeIDs: [output.buffer.id]
        ) { enc in
          enc.setBuffer(qA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(kA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(vA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(oA.mtlBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 4)
        }
        return
      }

      if seqLen == 1 {
        let pso = try pipelines.pipeline(named: "gqa_attention_decode_1sg_f32")
        try device.encodeCompute(
          label: "gqa_attention",
          pipeline: pso,
          gridGroups: MTLSize(width: numQHeads, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 32, height: 1, depth: 1),
          touchedIDs: [q.buffer.id, k.buffer.id, v.buffer.id, output.buffer.id]
        ) { enc in
          enc.setBuffer(qA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(kA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(vA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(oA.mtlBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 4)
        }
        return
      }
      let pso = try pipelines.pipeline(named: "gqa_attention_f32")
      try device.encodeCompute(
        label: "gqa_attention",
        pipeline: pso,
        gridGroups: MTLSize(width: (numQHeads + 3) / 4, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [q.buffer.id, k.buffer.id, v.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(qA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(kA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(vA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(oA.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 4)
      }
    }

    // MARK: - DeviceSparseAttentionBackend (Lightning Indexer)

    public func poolIndexerKeyGroups(
      rawKeys: DeviceBuffer,
      groupKeys: DeviceBuffer,
      startGroup: Int,
      groupCount: Int,
      compressRatio: Int,
      rowDim: Int
    ) throws {
      if groupCount <= 0 || rowDim <= 0 || compressRatio <= 0 { return }
      let rawA = try device.lookupAllocation(rawKeys)
      let grpA = try device.lookupAllocation(groupKeys)
      struct IndexerPoolParams {
        var startGroup: UInt32
        var groupCount: UInt32
        var compressRatio: UInt32
        var rowDim: UInt32
      }
      var pc = IndexerPoolParams(
        startGroup: UInt32(startGroup),
        groupCount: UInt32(groupCount),
        compressRatio: UInt32(compressRatio),
        rowDim: UInt32(rowDim)
      )
      let pso = try pipelines.pipeline(named: "indexer_pool_groups_f32")
      try device.encodeCompute(
        label: "indexer_pool_groups",
        pipeline: pso,
        gridGroups: MTLSize(width: (rowDim + 127) / 128, height: groupCount, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [rawKeys.id, groupKeys.id]
      ) { enc in
        enc.setBuffer(rawA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(grpA.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<IndexerPoolParams>.stride, index: 2)
      }
    }

    public func sparseCausalGQAAttention(
      q: TensorView,
      k: TensorView,
      v: TensorView,
      indexerQ: TensorView,
      indexerGroupK: TensorView,
      pastLen: Int,
      scale: Float,
      budget: Int,
      compressRatio: Int,
      output: TensorView
    ) throws {
      try requireFloat32(q, operation: "sparseGQA.q")
      try requireFloat32(indexerQ, operation: "sparseGQA.indexerQ")
      try requireFloat32(indexerGroupK, operation: "sparseGQA.indexerGroupK")
      try requireFloat32(output, operation: "sparseGQA.output")
      let mode = try kvMode(for: k.dtype)
      let seqLen = q.shape.dimensions[0]
      let numQHeads = q.shape.dimensions[1]
      let headDim = q.shape.dimensions[2]
      let totalKVLen = k.shape.dimensions[0]
      let numKVHeads = k.shape.dimensions[1]
      let numGroups = indexerGroupK.shape.dimensions[0]
      let idxQHeads = indexerQ.shape.dimensions[1]
      let idxKVHeads = indexerGroupK.shape.dimensions[1]
      let idxHeadDim = indexerQ.shape.dimensions[2]
      if seqLen == 0 || numQHeads == 0 || totalKVLen == 0 { return }

      let budgetGroups = max(1, budget / max(1, compressRatio))
      if numGroups <= budgetGroups {
        try causalGQAAttention(q: q, k: k, v: v, pastLen: pastLen, scale: scale, output: output)
        return
      }

      let scoresBytes = seqLen * numGroups * 4
      let selectedStride = budgetGroups + 1
      let selectedBytes = seqLen * selectedStride * 4
      let scoresBuf = try persistentScratch("indexer_scores", minBytes: scoresBytes)
      let selectedBuf = try persistentScratch("indexer_selected", minBytes: selectedBytes)

      let iqA = try device.lookupAllocation(indexerQ.buffer)
      let ikA = try device.lookupAllocation(indexerGroupK.buffer)
      let scA = try device.lookupAllocation(scoresBuf)
      let selA = try device.lookupAllocation(selectedBuf)

      struct IndexerScoreParams {
        var seqLen: UInt32
        var numGroups: UInt32
        var numQHeads: UInt32
        var numKVHeads: UInt32
        var headDim: UInt32
        var pastLen: UInt32
        var compressRatio: UInt32
        var scale: Float
        var qOffset: UInt32
        var kOffset: UInt32
      }
      var scorePC = IndexerScoreParams(
        seqLen: UInt32(seqLen),
        numGroups: UInt32(numGroups),
        numQHeads: UInt32(idxQHeads),
        numKVHeads: UInt32(idxKVHeads),
        headDim: UInt32(idxHeadDim),
        pastLen: UInt32(pastLen),
        compressRatio: UInt32(compressRatio),
        scale: 1.0 / (Float(idxQHeads) * sqrtf(Float(idxHeadDim))),
        qOffset: UInt32(indexerQ.byteOffset / 4),
        kOffset: UInt32(indexerGroupK.byteOffset / 4)
      )
      let scorePSO = try pipelines.pipeline(named: "indexer_score_groups_f32")
      try device.encodeCompute(
        label: "indexer_score_groups",
        pipeline: scorePSO,
        gridGroups: MTLSize(width: (numGroups + 127) / 128, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [indexerQ.buffer.id, indexerGroupK.buffer.id, scoresBuf.id]
      ) { enc in
        enc.setBuffer(iqA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(ikA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(scA.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&scorePC, length: MemoryLayout<IndexerScoreParams>.stride, index: 3)
      }

      struct IndexerSelectParams {
        var seqLen: UInt32
        var numGroups: UInt32
        var topKGroups: UInt32
        var pastLen: UInt32
        var compressRatio: UInt32
      }
      var selPC = IndexerSelectParams(
        seqLen: UInt32(seqLen),
        numGroups: UInt32(numGroups),
        topKGroups: UInt32(budgetGroups),
        pastLen: UInt32(pastLen),
        compressRatio: UInt32(compressRatio)
      )
      let selPSO = try pipelines.pipeline(named: "indexer_select_groups_f32")
      try device.encodeCompute(
        label: "indexer_select_groups",
        pipeline: selPSO,
        gridGroups: MTLSize(width: seqLen, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [scoresBuf.id, selectedBuf.id]
      ) { enc in
        enc.setBuffer(scA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(selA.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&selPC, length: MemoryLayout<IndexerSelectParams>.stride, index: 2)
      }

      let qA = try device.lookupAllocation(q.buffer)
      let kA = try device.lookupAllocation(k.buffer)
      let vA = try device.lookupAllocation(v.buffer)
      let oA = try device.lookupAllocation(output.buffer)

      if seqLen <= 4 {
        let numSplits = 8
        let partialOutBytes = seqLen * numQHeads * numSplits * headDim * 4
        let partialLSEBytes = seqLen * numQHeads * numSplits * 2 * 4
        let pOutBuf = try persistentScratch("gqa_splitk_out", minBytes: partialOutBytes)
        let pLSEBuf = try persistentScratch("gqa_splitk_lse", minBytes: partialLSEBytes)
        let pOutA = try device.lookupAllocation(pOutBuf)
        let pLSEA = try device.lookupAllocation(pLSEBuf)
        var pc = GQAParams(
          seqLen: UInt32(seqLen),
          numQHeads: UInt32(numQHeads),
          numKVHeads: UInt32(numKVHeads),
          headDim: UInt32(headDim),
          totalKVLen: UInt32(totalKVLen),
          pastLen: UInt32(pastLen),
          scale: scale,
          kvMode: mode,
          qOffset: UInt32(q.byteOffset / 4),
          kByteOffset: UInt32(k.byteOffset),
          vByteOffset: UInt32(v.byteOffset),
          outOffset: UInt32(output.byteOffset / 4),
          numSplits: UInt32(numSplits),
          budgetGroups: UInt32(budgetGroups),
          compressRatio: UInt32(compressRatio),
          selectedStride: UInt32(selectedStride)
        )
        let pso1 = try pipelines.pipeline(named: "gqa_attention_sparse_splitk_stage1_f32")
        try device.encodeCompute(
          label: "gqa_sparse_splitk_stage1",
          pipeline: pso1,
          gridGroups: MTLSize(width: numQHeads, height: numSplits, depth: seqLen),
          threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
          touchedIDs: [
            q.buffer.id, k.buffer.id, v.buffer.id, selectedBuf.id, pOutBuf.id, pLSEBuf.id,
          ]
        ) { enc in
          enc.setBuffer(qA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(kA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(vA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(selA.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(pOutA.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(pLSEA.mtlBuffer, offset: 0, index: 5)
          enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 6)
        }
        let pso2 = try pipelines.pipeline(named: "gqa_attention_splitk_stage2_f32")
        try device.encodeCompute(
          label: "gqa_splitk_stage2",
          pipeline: pso2,
          gridGroups: MTLSize(width: numQHeads, height: seqLen, depth: 1),
          threadgroupSize: MTLSize(width: 32, height: 1, depth: 1),
          touchedIDs: [pOutBuf.id, pLSEBuf.id, output.buffer.id]
        ) { enc in
          enc.setBuffer(pOutA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(pLSEA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(oA.mtlBuffer, offset: 0, index: 2)
          enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 3)
        }
        return
      }

      var pc = GQAParams(
        seqLen: UInt32(seqLen),
        numQHeads: UInt32(numQHeads),
        numKVHeads: UInt32(numKVHeads),
        headDim: UInt32(headDim),
        totalKVLen: UInt32(totalKVLen),
        pastLen: UInt32(pastLen),
        scale: scale,
        kvMode: mode,
        qOffset: UInt32(q.byteOffset / 4),
        kByteOffset: UInt32(k.byteOffset),
        vByteOffset: UInt32(v.byteOffset),
        outOffset: UInt32(output.byteOffset / 4),
        numSplits: 1,
        budgetGroups: UInt32(budgetGroups),
        compressRatio: UInt32(compressRatio),
        selectedStride: UInt32(selectedStride)
      )
      let pso = try pipelines.pipeline(named: "gqa_attention_sparse_f32")
      try device.encodeCompute(
        label: "gqa_attention_sparse",
        pipeline: pso,
        gridGroups: MTLSize(width: numQHeads, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [q.buffer.id, k.buffer.id, v.buffer.id, selectedBuf.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(qA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(kA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(vA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(selA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(oA.mtlBuffer, offset: 0, index: 4)
        enc.setBytes(&pc, length: MemoryLayout<GQAParams>.stride, index: 5)
      }
    }
  }
#endif
