import AmatsubameBackend
import AmatsubameCore
import Foundation

#if os(macOS) && canImport(Metal)
  import Metal

  extension MetalBackend {
    // MARK: - GPU Sampling (Argmax / Top-K / Logit Penalties / Bitmask)

    public func argmaxRows(logits: TensorView) throws -> [Int] {
      try requireFloat32(logits, operation: "argmaxRows.logits")
      guard let vocabSize = logits.shape.dimensions.last, vocabSize > 0 else { return [] }
      let rows = logits.shape.elementCount / vocabSize
      if rows == 0 { return [] }

      let numChunks = min(256, max(1, (vocabSize + 1023) / 1024))
      let pValBuf = try persistentScratch("argmax_pval", minBytes: rows * numChunks * 4)
      let pIdxBuf = try persistentScratch("argmax_pidx", minBytes: rows * numChunks * 4)
      let outBuf = try allocate(bytes: rows * 4, usage: .storage)
      defer { release(outBuf) }

      let lA = try device.lookupAllocation(logits.buffer)
      let pvA = try device.lookupAllocation(pValBuf)
      let piA = try device.lookupAllocation(pIdxBuf)
      let oA = try device.lookupAllocation(outBuf)

      struct ArgmaxParams {
        var rows: UInt32
        var vocabSize: UInt32
        var numChunks: UInt32
        var logitsOffset: UInt32
      }
      var pc = ArgmaxParams(
        rows: UInt32(rows),
        vocabSize: UInt32(vocabSize),
        numChunks: UInt32(numChunks),
        logitsOffset: UInt32(logits.byteOffset / 4)
      )
      let pso1 = try pipelines.pipeline(named: "argmax_rows_stage1_f32")
      try device.encodeCompute(
        label: "argmax_stage1",
        pipeline: pso1,
        gridGroups: MTLSize(width: numChunks, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [logits.buffer.id, pValBuf.id, pIdxBuf.id]
      ) { enc in
        enc.setBuffer(lA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(pvA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(piA.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<ArgmaxParams>.stride, index: 3)
      }
      let pso2 = try pipelines.pipeline(named: "argmax_rows_stage2_f32")
      try device.encodeCompute(
        label: "argmax_stage2",
        pipeline: pso2,
        gridGroups: MTLSize(width: rows, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [pValBuf.id, pIdxBuf.id, outBuf.id]
      ) { enc in
        enc.setBuffer(pvA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(piA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(oA.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<ArgmaxParams>.stride, index: 3)
      }

      var raw = [UInt32](repeating: 0, count: rows)
      try raw.withUnsafeMutableBytes { dst in
        try download(from: outBuf, offset: 0, into: dst)
      }
      return raw.map { Int($0) }
    }

    public func topKRows(logits: TensorView, k: Int, temperature: Float) throws -> [TopKRowResult] {
      try requireFloat32(logits, operation: "topKRows.logits")
      guard let vocabSize = logits.shape.dimensions.last, vocabSize > 0 else { return [] }
      let rows = logits.shape.elementCount / vocabSize
      let effK = min(max(1, k), min(vocabSize, 64))
      guard k <= 64, temperature > 0 else {
        // k > 64 はホスト参照経路へ安全にフォールバック。
        let host = try downloadFloat32(logits)
        let invTemp = temperature > 0 ? (1.0 / temperature) : 1.0
        var results: [TopKRowResult] = []
        results.reserveCapacity(rows)
        for r in 0..<rows {
          let base = r * vocabSize
          var maxScaled = -Float.infinity
          for i in 0..<vocabSize {
            let v = host[base + i]
            if !v.isNaN { maxScaled = max(maxScaled, v * invTemp) }
          }
          var sumExp: Float = 0
          if maxScaled.isFinite {
            for i in 0..<vocabSize {
              let v = host[base + i]
              if !v.isNaN { sumExp += expf(v * invTemp - maxScaled) }
            }
          }
          let sorted = (0..<vocabSize).sorted { a, b in
            let va = host[base + a]
            let vb = host[base + b]
            if va != vb { return va > vb }
            return a < b
          }.prefix(min(k, vocabSize))
          results.append(
            TopKRowResult(
              tokenIds: Array(sorted),
              logits: sorted.map { host[base + $0] },
              maxScaled: maxScaled,
              sumExp: sumExp
            )
          )
        }
        return results
      }

      let numChunks = min(128, max(1, (vocabSize + 2047) / 2048))
      let pIdsBuf = try persistentScratch("topk_pids", minBytes: rows * numChunks * effK * 4)
      let pValsBuf = try persistentScratch("topk_pvals", minBytes: rows * numChunks * effK * 4)
      let pStatsBuf = try persistentScratch("topk_pstats", minBytes: rows * numChunks * 2 * 4)
      let oIdsBuf = try allocate(bytes: rows * effK * 4, usage: .storage)
      let oValsBuf = try allocate(bytes: rows * effK * 4, usage: .storage)
      let oStatsBuf = try allocate(bytes: rows * 2 * 4, usage: .storage)
      defer {
        release(oIdsBuf)
        release(oValsBuf)
        release(oStatsBuf)
      }

      let lA = try device.lookupAllocation(logits.buffer)
      let pIA = try device.lookupAllocation(pIdsBuf)
      let pVA = try device.lookupAllocation(pValsBuf)
      let pSA = try device.lookupAllocation(pStatsBuf)
      let oIA = try device.lookupAllocation(oIdsBuf)
      let oVA = try device.lookupAllocation(oValsBuf)
      let oSA = try device.lookupAllocation(oStatsBuf)

      struct TopKParams {
        var rows: UInt32
        var vocabSize: UInt32
        var k: UInt32
        var numChunks: UInt32
        var invTemp: Float
        var logitsOffset: UInt32
      }
      var pc = TopKParams(
        rows: UInt32(rows),
        vocabSize: UInt32(vocabSize),
        k: UInt32(effK),
        numChunks: UInt32(numChunks),
        invTemp: 1.0 / temperature,
        logitsOffset: UInt32(logits.byteOffset / 4)
      )
      let pso1 = try pipelines.pipeline(named: "topk_rows_stage1_f32")
      try device.encodeCompute(
        label: "topk_stage1",
        pipeline: pso1,
        gridGroups: MTLSize(width: numChunks, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [logits.buffer.id, pIdsBuf.id, pValsBuf.id, pStatsBuf.id]
      ) { enc in
        enc.setBuffer(lA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(pIA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(pVA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(pSA.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<TopKParams>.stride, index: 4)
      }
      let pso2 = try pipelines.pipeline(named: "topk_rows_stage2_f32")
      try device.encodeCompute(
        label: "topk_stage2",
        pipeline: pso2,
        gridGroups: MTLSize(width: rows, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [
          pIdsBuf.id, pValsBuf.id, pStatsBuf.id, oIdsBuf.id, oValsBuf.id, oStatsBuf.id,
        ]
      ) { enc in
        enc.setBuffer(pIA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(pVA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(pSA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(oIA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(oVA.mtlBuffer, offset: 0, index: 4)
        enc.setBuffer(oSA.mtlBuffer, offset: 0, index: 5)
        enc.setBytes(&pc, length: MemoryLayout<TopKParams>.stride, index: 6)
      }

      let downloaded = try downloadBatch([
        BufferDownloadSegment(buffer: oIdsBuf, offset: 0, byteCount: rows * effK * 4),
        BufferDownloadSegment(buffer: oValsBuf, offset: 0, byteCount: rows * effK * 4),
        BufferDownloadSegment(buffer: oStatsBuf, offset: 0, byteCount: rows * 2 * 4),
      ])
      var results: [TopKRowResult] = []
      results.reserveCapacity(rows)
      downloaded[0].withUnsafeBytes { idRaw in
        downloaded[1].withUnsafeBytes { valRaw in
          downloaded[2].withUnsafeBytes { stRaw in
            let ids = idRaw.bindMemory(to: UInt32.self)
            let vals = valRaw.bindMemory(to: Float.self)
            let stats = stRaw.bindMemory(to: Float.self)
            for r in 0..<rows {
              var rowIds: [Int] = []
              var rowVals: [Float] = []
              rowIds.reserveCapacity(effK)
              rowVals.reserveCapacity(effK)
              for j in 0..<effK {
                let tok = ids[r * effK + j]
                if tok != UInt32.max {
                  rowIds.append(Int(tok))
                  rowVals.append(vals[r * effK + j])
                }
              }
              results.append(
                TopKRowResult(
                  tokenIds: rowIds,
                  logits: rowVals,
                  maxScaled: stats[r * 2],
                  sumExp: stats[r * 2 + 1]
                )
              )
            }
          }
        }
      }
      return results
    }

    public func applyLogitPenalties(
      logits: TensorView,
      tokenIds: [UInt32],
      tokenCounts: [UInt32],
      rowAddedTokens: [UInt32],
      config: LogitPenaltyConfig
    ) throws {
      guard config.isActive, !tokenIds.isEmpty else { return }
      try requireFloat32(logits, operation: "applyLogitPenalties.logits")
      guard let vocabSize = logits.shape.dimensions.last, vocabSize > 0 else { return }
      let rows = logits.shape.elementCount / vocabSize
      let pairCount = min(tokenIds.count, tokenCounts.count)
      if rows == 0 || pairCount == 0 { return }

      let idBuf = try allocate(bytes: pairCount * 4, usage: .storage)
      let cntBuf = try allocate(bytes: pairCount * 4, usage: .storage)
      let addBuf = try allocate(bytes: max(4, rowAddedTokens.count * 4), usage: .storage)
      defer {
        release(idBuf)
        release(cntBuf)
        release(addBuf)
      }
      try tokenIds.prefix(pairCount).withUnsafeBytes { try upload($0, to: idBuf, offset: 0) }
      try tokenCounts.prefix(pairCount).withUnsafeBytes { try upload($0, to: cntBuf, offset: 0) }
      if !rowAddedTokens.isEmpty {
        try rowAddedTokens.withUnsafeBytes { try upload($0, to: addBuf, offset: 0) }
      }

      let lA = try device.lookupAllocation(logits.buffer)
      let idA = try device.lookupAllocation(idBuf)
      let cntA = try device.lookupAllocation(cntBuf)
      let addA = try device.lookupAllocation(addBuf)
      struct PenaltyParams {
        var rows: UInt32
        var vocabSize: UInt32
        var pairCount: UInt32
        var rowAddedCount: UInt32
        var presencePenalty: Float
        var frequencyPenalty: Float
        var repetitionPenalty: Float
        var logitsOffset: UInt32
      }
      var pc = PenaltyParams(
        rows: UInt32(rows),
        vocabSize: UInt32(vocabSize),
        pairCount: UInt32(pairCount),
        rowAddedCount: UInt32(rowAddedTokens.count),
        presencePenalty: config.presencePenalty,
        frequencyPenalty: config.frequencyPenalty,
        repetitionPenalty: config.repetitionPenalty,
        logitsOffset: UInt32(logits.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "apply_logit_penalties_f32")
      try device.encodeCompute(
        label: "apply_logit_penalties",
        pipeline: pso,
        gridGroups: MTLSize(width: (pairCount + 255) / 256, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [logits.buffer.id, idBuf.id, cntBuf.id, addBuf.id]
      ) { enc in
        enc.setBuffer(lA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(idA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(cntA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(addA.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<PenaltyParams>.stride, index: 4)
      }
    }

    public func applyLogitBitmask(
      logits: TensorView,
      allowedBitmask: [UInt32]
    ) throws {
      guard !allowedBitmask.isEmpty else { return }
      try requireFloat32(logits, operation: "applyLogitBitmask.logits")
      guard let vocabSize = logits.shape.dimensions.last, vocabSize > 0 else { return }
      let rows = logits.shape.elementCount / vocabSize
      if rows == 0 { return }

      let maskBuf = try allocate(bytes: allowedBitmask.count * 4, usage: .storage)
      defer { release(maskBuf) }
      try allowedBitmask.withUnsafeBytes { try upload($0, to: maskBuf, offset: 0) }
      let lA = try device.lookupAllocation(logits.buffer)
      let mA = try device.lookupAllocation(maskBuf)
      struct BitmaskParams {
        var rows: UInt32
        var vocabSize: UInt32
        var logitsOffset: UInt32
      }
      var pc = BitmaskParams(
        rows: UInt32(rows),
        vocabSize: UInt32(vocabSize),
        logitsOffset: UInt32(logits.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "apply_logit_bitmask_f32")
      try device.encodeCompute(
        label: "apply_logit_bitmask",
        pipeline: pso,
        gridGroups: MTLSize(width: (vocabSize + 255) / 256, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [logits.buffer.id, maskBuf.id]
      ) { enc in
        enc.setBuffer(lA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(mA.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<BitmaskParams>.stride, index: 2)
      }
    }

    // MARK: - Vision Encoder (ViT)

    public func layerNorm(
      input: TensorView,
      weight: TensorView,
      bias: TensorView,
      eps: Float,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "layerNorm.input")
      try requireFloat32(weight, operation: "layerNorm.weight")
      try requireFloat32(bias, operation: "layerNorm.bias")
      try requireFloat32(output, operation: "layerNorm.output")
      guard let cols = input.shape.dimensions.last, cols > 0 else { return }
      let rows = input.shape.elementCount / cols
      if rows == 0 { return }
      let xA = try device.lookupAllocation(input.buffer)
      let wA = try device.lookupAllocation(weight.buffer)
      let bA = try device.lookupAllocation(bias.buffer)
      let yA = try device.lookupAllocation(output.buffer)
      struct LayerNormParams {
        var rows: UInt32
        var cols: UInt32
        var eps: Float
        var xOffset: UInt32
        var wOffset: UInt32
        var bOffset: UInt32
        var yOffset: UInt32
      }
      var pc = LayerNormParams(
        rows: UInt32(rows),
        cols: UInt32(cols),
        eps: eps,
        xOffset: UInt32(input.byteOffset / 4),
        wOffset: UInt32(weight.byteOffset / 4),
        bOffset: UInt32(bias.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "layernorm_bias_f32")
      try device.encodeCompute(
        label: "layernorm_bias",
        pipeline: pso,
        gridGroups: MTLSize(width: rows, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [input.buffer.id, weight.buffer.id, bias.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(xA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(wA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(bA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(yA.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<LayerNormParams>.stride, index: 4)
      }
    }

    public func addBiasPostLinear(
      data: TensorView,
      bias: TensorView,
      residual: TensorView?,
      applyGELU: Bool
    ) throws {
      try requireFloat32(data, operation: "addBiasPostLinear.data")
      try requireFloat32(bias, operation: "addBiasPostLinear.bias")
      if let residual { try requireFloat32(residual, operation: "addBiasPostLinear.residual") }
      guard let cols = data.shape.dimensions.last, cols > 0 else { return }
      let rows = data.shape.elementCount / cols
      if rows == 0 { return }
      let dA = try device.lookupAllocation(data.buffer)
      let bA = try device.lookupAllocation(bias.buffer)
      let rA = residual != nil ? try device.lookupAllocation(residual!.buffer) : dA
      struct BiasPostLinearParams {
        var rows: UInt32
        var cols: UInt32
        var hasResidual: UInt32
        var applyGELU: UInt32
        var dataOffset: UInt32
        var biasOffset: UInt32
        var resOffset: UInt32
      }
      var pc = BiasPostLinearParams(
        rows: UInt32(rows),
        cols: UInt32(cols),
        hasResidual: residual != nil ? 1 : 0,
        applyGELU: applyGELU ? 1 : 0,
        dataOffset: UInt32(data.byteOffset / 4),
        biasOffset: UInt32(bias.byteOffset / 4),
        resOffset: UInt32((residual?.byteOffset ?? 0) / 4)
      )
      var touched = [data.buffer.id, bias.buffer.id]
      if let residual { touched.append(residual.buffer.id) }
      let pso = try pipelines.pipeline(named: "add_bias_post_linear_f32")
      try device.encodeCompute(
        label: "add_bias_post_linear",
        pipeline: pso,
        gridGroups: MTLSize(width: (cols + 255) / 256, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: touched
      ) { enc in
        enc.setBuffer(dA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(bA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(rA.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<BiasPostLinearParams>.stride, index: 3)
      }
    }

    public func visionRoPE2D(
      qkv: TensorView,
      cosTable: TensorView,
      sinTable: TensorView,
      numHeads: Int,
      headDim: Int
    ) throws {
      try requireFloat32(qkv, operation: "visionRoPE2D.qkv")
      try requireFloat32(cosTable, operation: "visionRoPE2D.cos")
      try requireFloat32(sinTable, operation: "visionRoPE2D.sin")
      let numTokens = qkv.shape.dimensions[0]
      let halfD = headDim / 2
      if numTokens == 0 || numHeads == 0 || halfD == 0 { return }
      let qkvA = try device.lookupAllocation(qkv.buffer)
      let cA = try device.lookupAllocation(cosTable.buffer)
      let sA = try device.lookupAllocation(sinTable.buffer)
      struct VisionRoPEParams {
        var numTokens: UInt32
        var numHeads: UInt32
        var headDim: UInt32
        var qkvOffset: UInt32
        var cosOffset: UInt32
        var sinOffset: UInt32
      }
      var pc = VisionRoPEParams(
        numTokens: UInt32(numTokens),
        numHeads: UInt32(numHeads),
        headDim: UInt32(headDim),
        qkvOffset: UInt32(qkv.byteOffset / 4),
        cosOffset: UInt32(cosTable.byteOffset / 4),
        sinOffset: UInt32(sinTable.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "vision_rope_2d_f32")
      try device.encodeCompute(
        label: "vision_rope_2d",
        pipeline: pso,
        gridGroups: MTLSize(width: (halfD + 31) / 32, height: numHeads, depth: numTokens),
        threadgroupSize: MTLSize(width: 32, height: 1, depth: 1),
        touchedIDs: [qkv.buffer.id, cosTable.buffer.id, sinTable.buffer.id]
      ) { enc in
        enc.setBuffer(qkvA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(cA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(sA.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<VisionRoPEParams>.stride, index: 3)
      }
    }

    public func visionBidirectionalAttention(
      qkv: TensorView,
      output: TensorView,
      numHeads: Int,
      headDim: Int,
      scale: Float
    ) throws {
      try requireFloat32(qkv, operation: "visionAttn.qkv")
      try requireFloat32(output, operation: "visionAttn.output")
      let numTokens = qkv.shape.dimensions[0]
      if numTokens == 0 || numHeads == 0 || headDim == 0 { return }
      guard headDim <= 128 else {
        throw MetalError.invalidDispatch(
          reason: "visionBidirectionalAttention headDim \(headDim) exceeds 128."
        )
      }
      let qkvA = try device.lookupAllocation(qkv.buffer)
      let oA = try device.lookupAllocation(output.buffer)
      struct VisionAttnParams {
        var numTokens: UInt32
        var numHeads: UInt32
        var headDim: UInt32
        var scale: Float
        var qkvOffset: UInt32
        var outOffset: UInt32
      }
      var pc = VisionAttnParams(
        numTokens: UInt32(numTokens),
        numHeads: UInt32(numHeads),
        headDim: UInt32(headDim),
        scale: scale,
        qkvOffset: UInt32(qkv.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "vision_bidirectional_attn_f32")
      try device.encodeCompute(
        label: "vision_bidirectional_attn",
        pipeline: pso,
        gridGroups: MTLSize(width: numHeads, height: numTokens, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [qkv.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(qkvA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(oA.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<VisionAttnParams>.stride, index: 2)
      }
    }
  }
#endif
