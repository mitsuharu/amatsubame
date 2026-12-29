import AmatsubameBackend

import AmatsubameCore

import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif
#if canImport(CVulkan)
  import CVulkan

  // VulkanBackend の GPU サンプリング（argmax/Top-K/ペナルティ）・Vision・列分割カーネル。
  extension VulkanBackend {
    public func argmaxRows(logits: TensorView) throws -> [Int] {
      try requireFloat32(logits, operation: "argmaxRows.logits")
      guard logits.shape.rank == 2, logits.byteOffset.isMultiple(of: 4) else {
        throw VulkanError.invalidDispatch(reason: "argmaxRows の形状またはオフセットが不正です")
      }
      let rows = logits.shape.dimensions[0]
      let cols = logits.shape.dimensions[1]
      if rows == 0 || cols == 0 { return [] }

      let outBuf = try device.allocateBuffer(bytes: rows * 4, usage: .storage)
      defer { device.releaseBuffer(outBuf) }

      if cols >= 4096 {
        // 大規模語彙（248,320 等）は 128 Workgroup × 256 スレッドで並列走査する 2 段リダクションで
        // 単一 Workgroup 走査（~300 us）を ~10 us へ短縮する。
        let numBlocks = min(128, (cols + 255) / 256)
        let partialBytes = rows * numBlocks * 4
        let partialValBuf = try device.allocateBuffer(bytes: partialBytes, usage: .storage)
        defer { device.releaseBuffer(partialValBuf) }
        let partialIdxBuf = try device.allocateBuffer(bytes: partialBytes, usage: .storage)
        defer { device.releaseBuffer(partialIdxBuf) }

        let (lBuf, pvBuf, piBuf, oBuf) = try device.lookupBuffers(
          logits.buffer, partialValBuf, partialIdxBuf, outBuf
        )
        struct ArgmaxStage1PC {
          let rows: UInt32
          let cols: UInt32
          let logitsOffset: UInt32
          let numBlocks: UInt32
        }
        struct ArgmaxStage2PC {
          let rows: UInt32
          let numBlocks: UInt32
        }
        let stage1Pipe = try pipelines.pipeline(
          named: "argmax_rows_stage1",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<ArgmaxStage1PC>.size
        )
        try stage1Pipe.dispatch3(
          lBuf,
          pvBuf,
          piBuf,
          pushConstants: ArgmaxStage1PC(
            rows: UInt32(rows),
            cols: UInt32(cols),
            logitsOffset: UInt32(logits.byteOffset / 4),
            numBlocks: UInt32(numBlocks)
          ),
          groupCountX: UInt32(numBlocks),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1) | (1 << 2)
        )
        let stage2Pipe = try pipelines.pipeline(
          named: "argmax_rows_stage2",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<ArgmaxStage2PC>.size
        )
        try stage2Pipe.dispatch3(
          pvBuf,
          piBuf,
          oBuf,
          pushConstants: ArgmaxStage2PC(
            rows: UInt32(rows),
            numBlocks: UInt32(numBlocks)
          ),
          groupCountX: UInt32(rows),
          writeBindingMask: (1 << 2)
        )
      } else {
        let (lBuf, oBuf) = try device.lookupBuffers(logits.buffer, outBuf)
        struct ArgmaxPC {
          let rows: UInt32
          let cols: UInt32
          let logitsOffset: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "argmax_rows",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<ArgmaxPC>.size
        )
        try pipe.dispatch2(
          lBuf,
          oBuf,
          pushConstants: ArgmaxPC(
            rows: UInt32(rows),
            cols: UInt32(cols),
            logitsOffset: UInt32(logits.byteOffset / 4)
          ),
          groupCountX: UInt32(rows),
          writeBindingMask: (1 << 1)
        )
      }
      var rawIds = [UInt32](repeating: 0, count: rows)
      try rawIds.withUnsafeMutableBytes { dst in
        try device.download(from: outBuf, offset: 0, into: dst)
      }
      return rawIds.map(Int.init)
    }

    public func applyLogitPenalties(
      logits: TensorView,
      tokenIds: [UInt32],
      tokenCounts: [UInt32],
      rowAddedTokens: [UInt32],
      config: LogitPenaltyConfig
    ) throws {
      guard config.isActive else { return }
      try requireFloat32(logits, operation: "applyLogitPenalties.logits")
      guard logits.shape.rank == 2, logits.byteOffset.isMultiple(of: 4) else {
        throw VulkanError.invalidDispatch(
          reason: "applyLogitPenalties の形状またはオフセットが不正です")
      }
      guard tokenIds.count == tokenCounts.count else {
        throw BackendError.shapeMismatch(
          operation: "applyLogitPenalties",
          expected: "tokenIds.count == tokenCounts.count",
          actual: "\(tokenIds.count) vs \(tokenCounts.count)"
        )
      }
      let rows = logits.shape.dimensions[0]
      let vocabSize = logits.shape.dimensions[1]
      let uniqueCount = tokenIds.count
      if rows == 0 || vocabSize == 0 || uniqueCount == 0 { return }

      var packedPairs = [UInt32](repeating: 0, count: uniqueCount * 2)
      for i in 0..<uniqueCount {
        packedPairs[i * 2] = tokenIds[i]
        packedPairs[i * 2 + 1] = tokenCounts[i]
      }
      let pairsBytes = packedPairs.count * MemoryLayout<UInt32>.stride
      let pairsBuf = try persistentScratchBuffer(.logitPenaltyPairs, minBytes: pairsBytes)
      try packedPairs.withUnsafeBytes { raw in
        try device.upload(raw, to: pairsBuf, offset: 0)
      }

      struct PenaltyPC {
        let numRows: UInt32
        let vocabSize: UInt32
        let uniqueCount: UInt32
        let logitsOffset: UInt32
        let presencePenalty: Float
        let frequencyPenalty: Float
        let repetitionPenalty: Float
        let rowAddedCount: UInt32
        let r0: UInt32
        let r1: UInt32
        let r2: UInt32
        let r3: UInt32
        let r4: UInt32
        let r5: UInt32
        let r6: UInt32
        let r7: UInt32
      }

      let pipe = try pipelines.pipeline(
        named: "apply_logit_penalties",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<PenaltyPC>.size
      )
      let (pairsVk, logitsVk) = try device.lookupBuffers(pairsBuf, logits.buffer)

      if rowAddedTokens.count <= 8 {
        let added =
          rowAddedTokens
          + Array(repeating: UInt32.max, count: max(0, 8 - rowAddedTokens.count))
        try pipe.dispatch2(
          pairsVk,
          logitsVk,
          pushConstants: PenaltyPC(
            numRows: UInt32(rows),
            vocabSize: UInt32(vocabSize),
            uniqueCount: UInt32(uniqueCount),
            logitsOffset: UInt32(logits.byteOffset / 4),
            presencePenalty: config.presencePenalty,
            frequencyPenalty: config.frequencyPenalty,
            repetitionPenalty: config.repetitionPenalty,
            rowAddedCount: UInt32(rowAddedTokens.count),
            r0: added[0], r1: added[1], r2: added[2], r3: added[3],
            r4: added[4], r5: added[5], r6: added[6], r7: added[7]
          ),
          groupCountX: UInt32((uniqueCount + 255) / 256),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1)
        )
        return
      }

      // rowAddedTokens > 8 の稀な大バッチ時は、行ごとに累積カウントを更新して安全に適用する。
      var counts = tokenCounts
      for row in 0..<rows {
        if row > 0 && row - 1 < rowAddedTokens.count {
          let addedTok = rowAddedTokens[row - 1]
          for i in 0..<uniqueCount where tokenIds[i] == addedTok {
            counts[i] &+= 1
            packedPairs[i * 2 + 1] = counts[i]
          }
          try packedPairs.withUnsafeBytes { raw in
            try device.upload(raw, to: pairsBuf, offset: 0)
          }
        }
        try pipe.dispatch2(
          pairsVk,
          logitsVk,
          pushConstants: PenaltyPC(
            numRows: 1,
            vocabSize: UInt32(vocabSize),
            uniqueCount: UInt32(uniqueCount),
            logitsOffset: UInt32(logits.byteOffset / 4 + row * vocabSize),
            presencePenalty: config.presencePenalty,
            frequencyPenalty: config.frequencyPenalty,
            repetitionPenalty: config.repetitionPenalty,
            rowAddedCount: 0,
            r0: 0, r1: 0, r2: 0, r3: 0, r4: 0, r5: 0, r6: 0, r7: 0
          ),
          groupCountX: UInt32((uniqueCount + 255) / 256),
          groupCountY: 1,
          writeBindingMask: (1 << 1)
        )
      }
    }

    public func applyLogitBitmask(
      logits: TensorView,
      allowedBitmask: [UInt32]
    ) throws {
      try requireFloat32(logits, operation: "applyLogitBitmask.logits")
      guard logits.shape.rank == 2, logits.byteOffset.isMultiple(of: 4) else {
        throw VulkanError.invalidDispatch(
          reason: "applyLogitBitmask は 2D テンソルと 4B 整列が必要です")
      }
      let rows = logits.shape.dimensions[0]
      let vocabSize = logits.shape.dimensions[1]
      guard rows > 0, vocabSize > 0 else { return }
      let requiredWords = (vocabSize + 31) / 32
      guard allowedBitmask.count >= requiredWords else {
        throw VulkanError.invalidDispatch(
          reason:
            "applyLogitBitmask のマスク長不足: expected >= \(requiredWords), got \(allowedBitmask.count)"
        )
      }

      let maskBytes = requiredWords * MemoryLayout<UInt32>.stride
      let maskBuf = try persistentScratchBuffer(.logitAllowedBitmask, minBytes: maskBytes)
      try allowedBitmask.prefix(requiredWords).withUnsafeBytes { raw in
        try device.upload(raw, to: maskBuf, offset: 0)
      }

      struct BitmaskPC {
        let numRows: UInt32
        let vocabSize: UInt32
        let logitsOffset: UInt32
        let maskWordCount: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "apply_logit_bitmask",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<BitmaskPC>.size
      )
      let (maskVk, logitsVk) = try device.lookupBuffers(maskBuf, logits.buffer)
      try pipe.dispatch2(
        maskVk,
        logitsVk,
        pushConstants: BitmaskPC(
          numRows: UInt32(rows),
          vocabSize: UInt32(vocabSize),
          logitsOffset: UInt32(logits.byteOffset / 4),
          maskWordCount: UInt32(requiredWords)
        ),
        groupCountX: UInt32((vocabSize + 255) / 256),
        groupCountY: UInt32(rows),
        writeBindingMask: (1 << 1)
      )
    }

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
      guard input.shape.rank == 2, output.shape == input.shape,
        weight.shape.rank == 1, bias.shape.rank == 1,
        input.byteOffset.isMultiple(of: 4), weight.byteOffset.isMultiple(of: 4),
        bias.byteOffset.isMultiple(of: 4), output.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(reason: "layerNorm の形状またはオフセットが不正です")
      }
      let rows = input.shape.dimensions[0]
      let dim = input.shape.dimensions[1]
      guard weight.shape.dimensions[0] == dim, bias.shape.dimensions[0] == dim else {
        throw BackendError.shapeMismatch(
          operation: "layerNorm.weightBias",
          expected: "[\(dim)]",
          actual: "\(weight.shape), \(bias.shape)"
        )
      }
      if rows == 0 || dim == 0 { return }

      struct LayerNormPC {
        let rows: UInt32
        let dim: UInt32
        let xOffset: UInt32
        let wOffset: UInt32
        let bOffset: UInt32
        let yOffset: UInt32
        let eps: Float
      }

      let pipe = try pipelines.pipeline(
        named: "layernorm_bias",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<LayerNormPC>.size
      )
      let (xVk, wVk, bVk, yVk) = try device.lookupBuffers(
        input.buffer, weight.buffer, bias.buffer, output.buffer
      )
      try pipe.dispatch4(
        xVk, wVk, bVk, yVk,
        pushConstants: LayerNormPC(
          rows: UInt32(rows),
          dim: UInt32(dim),
          xOffset: UInt32(input.byteOffset / 4),
          wOffset: UInt32(weight.byteOffset / 4),
          bOffset: UInt32(bias.byteOffset / 4),
          yOffset: UInt32(output.byteOffset / 4),
          eps: eps
        ),
        groupCountX: UInt32(rows),
        writeBindingMask: (1 << 3)
      )
    }

    public func addBiasPostLinear(
      data: TensorView,
      bias: TensorView,
      residual: TensorView?,
      applyGELU: Bool
    ) throws {
      try requireFloat32(data, operation: "addBiasPostLinear.data")
      try requireFloat32(bias, operation: "addBiasPostLinear.bias")
      guard data.shape.rank == 2, bias.shape.rank == 1,
        data.byteOffset.isMultiple(of: 4), bias.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(reason: "addBiasPostLinear の形状またはオフセットが不正です")
      }
      let rows = data.shape.dimensions[0]
      let cols = data.shape.dimensions[1]
      guard bias.shape.dimensions[0] == cols else {
        throw BackendError.shapeMismatch(
          operation: "addBiasPostLinear.bias",
          expected: "[\(cols)]",
          actual: "\(bias.shape)"
        )
      }
      if let residual {
        try requireFloat32(residual, operation: "addBiasPostLinear.residual")
        guard residual.shape == data.shape, residual.byteOffset.isMultiple(of: 4) else {
          throw BackendError.shapeMismatch(
            operation: "addBiasPostLinear.residual",
            expected: "\(data.shape)",
            actual: "\(residual.shape)"
          )
        }
        if applyGELU {
          throw BackendError.shapeMismatch(
            operation: "addBiasPostLinear",
            expected: "residual == nil or applyGELU == false",
            actual: "residual != nil && applyGELU == true"
          )
        }
      }
      if rows == 0 || cols == 0 { return }

      struct BiasPC {
        let rows: UInt32
        let cols: UInt32
        let dataOffset: UInt32
        let biasOffset: UInt32
        let resOffset: UInt32
        let mode: UInt32
      }

      let mode: UInt32 = (residual != nil) ? 2 : (applyGELU ? 1 : 0)
      let resBuffer = residual?.buffer ?? data.buffer
      let resOffset = UInt32((residual?.byteOffset ?? data.byteOffset) / 4)
      let writeMask: UInt32 = (residual != nil) ? (1 << 2) : (1 << 0)

      let pipe = try pipelines.pipeline(
        named: "bias_gelu_add",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<BiasPC>.size
      )
      let (dVk, bVk, rVk) = try device.lookupBuffers(data.buffer, bias.buffer, resBuffer)
      try pipe.dispatch3(
        dVk, bVk, rVk,
        pushConstants: BiasPC(
          rows: UInt32(rows),
          cols: UInt32(cols),
          dataOffset: UInt32(data.byteOffset / 4),
          biasOffset: UInt32(bias.byteOffset / 4),
          resOffset: resOffset,
          mode: mode
        ),
        groupCountX: UInt32((cols + 255) / 256),
        groupCountY: UInt32(rows),
        writeBindingMask: writeMask
      )
    }

    public func visionRoPE2D(
      qkv: TensorView,
      cosTable: TensorView,
      sinTable: TensorView,
      numHeads: Int,
      headDim: Int
    ) throws {
      try requireFloat32(qkv, operation: "visionRoPE2D.qkv")
      try requireFloat32(cosTable, operation: "visionRoPE2D.cosTable")
      try requireFloat32(sinTable, operation: "visionRoPE2D.sinTable")
      let embd = numHeads * headDim
      let halfDim = headDim / 2
      guard qkv.shape.rank == 2, qkv.shape.dimensions[1] == embd * 3,
        headDim % 2 == 0, cosTable.shape.rank == 2, sinTable.shape == cosTable.shape,
        qkv.byteOffset.isMultiple(of: 4), cosTable.byteOffset.isMultiple(of: 4),
        sinTable.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(reason: "visionRoPE2D の形状またはオフセットが不正です")
      }
      let nPos = qkv.shape.dimensions[0]
      guard cosTable.shape.dimensions[0] == nPos, cosTable.shape.dimensions[1] == halfDim else {
        throw BackendError.shapeMismatch(
          operation: "visionRoPE2D.trig",
          expected: "[\(nPos), \(halfDim)]",
          actual: "\(cosTable.shape)"
        )
      }
      if nPos == 0 || embd == 0 { return }

      struct VisionRoPEPC {
        let nPos: UInt32
        let embd: UInt32
        let numHeads: UInt32
        let headDim: UInt32
        let qkvOffset: UInt32
        let cosOffset: UInt32
        let sinOffset: UInt32
      }

      let pipe = try pipelines.pipeline(
        named: "vision_rope_2d",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<VisionRoPEPC>.size
      )
      let (qkvVk, cosVk, sinVk) = try device.lookupBuffers(
        qkv.buffer, cosTable.buffer, sinTable.buffer
      )
      let total = nPos * numHeads * halfDim
      try pipe.dispatch3(
        qkvVk, cosVk, sinVk,
        pushConstants: VisionRoPEPC(
          nPos: UInt32(nPos),
          embd: UInt32(embd),
          numHeads: UInt32(numHeads),
          headDim: UInt32(headDim),
          qkvOffset: UInt32(qkv.byteOffset / 4),
          cosOffset: UInt32(cosTable.byteOffset / 4),
          sinOffset: UInt32(sinTable.byteOffset / 4)
        ),
        groupCountX: UInt32((total + 255) / 256),
        writeBindingMask: (1 << 0)
      )
    }

    public func visionBidirectionalAttention(
      qkv: TensorView,
      output: TensorView,
      numHeads: Int,
      headDim: Int,
      scale: Float
    ) throws {
      try requireFloat32(qkv, operation: "visionBidirectionalAttention.qkv")
      try requireFloat32(output, operation: "visionBidirectionalAttention.output")
      let embd = numHeads * headDim
      guard qkv.shape.rank == 2, output.shape.rank == 2,
        qkv.shape.dimensions[1] == embd * 3,
        output.shape.dimensions[0] == qkv.shape.dimensions[0],
        output.shape.dimensions[1] == embd,
        qkv.byteOffset.isMultiple(of: 4), output.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(
          reason: "visionBidirectionalAttention の形状またはオフセットが不正です"
        )
      }
      let nPos = qkv.shape.dimensions[0]
      if nPos == 0 || embd == 0 { return }

      struct VisionAttnPC {
        let nPos: UInt32
        let embd: UInt32
        let numHeads: UInt32
        let headDim: UInt32
        let qkvOffset: UInt32
        let outOffset: UInt32
        let scale: Float
      }

      let useCoopMat =
        dispatcher.cooperativeMatrixTile16Enabled && headDim <= 80 && nPos >= 16
      let pipe = try pipelines.pipeline(
        named: useCoopMat ? "vision_bidirectional_attn_coopmat" : "vision_bidirectional_attn",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<VisionAttnPC>.size
      )
      let (qkvVk, outVk) = try device.lookupBuffers(qkv.buffer, output.buffer)
      let qTile = useCoopMat ? 64 : 32
      try pipe.dispatch2(
        qkvVk, outVk,
        pushConstants: VisionAttnPC(
          nPos: UInt32(nPos),
          embd: UInt32(embd),
          numHeads: UInt32(numHeads),
          headDim: UInt32(headDim),
          qkvOffset: UInt32(qkv.byteOffset / 4),
          outOffset: UInt32(output.byteOffset / 4),
          scale: scale
        ),
        groupCountX: UInt32((nPos + qTile - 1) / qTile),
        groupCountY: UInt32(numHeads),
        writeBindingMask: (1 << 1)
      )
    }

    public func topKRows(
      logits: TensorView,
      k: Int,
      temperature: Float
    ) throws -> [TopKRowResult] {
      try requireFloat32(logits, operation: "topKRows.logits")
      guard logits.shape.rank == 2, logits.byteOffset.isMultiple(of: 4) else {
        throw VulkanError.invalidDispatch(reason: "topKRows の形状またはオフセットが不正です")
      }
      let rows = logits.shape.dimensions[0]
      let cols = logits.shape.dimensions[1]
      if rows == 0 || cols == 0 || k <= 0 { return [] }
      let effectiveK = min(k, cols)
      let invTemp: Float = temperature > 0 ? (1.0 / temperature) : 1.0

      // GPU 2 段階 Top-K カーネルは共有メモリ上限（K <= 128）に対応。超過時は CPU フォールバック。
      guard effectiveK <= 128 else {
        let values = try downloadFloat32(logits)
        var results: [TopKRowResult] = []
        results.reserveCapacity(rows)
        for r in 0..<rows {
          let base = r * cols
          var maxScaled = -Float.infinity
          var sumExp: Float = 0
          var pairs: [(id: Int, val: Float)] = []
          pairs.reserveCapacity(cols)
          for c in 0..<cols {
            let v = values[base + c]
            if v.isNaN { continue }
            let s = v * invTemp
            if s > maxScaled {
              sumExp = maxScaled.isInfinite ? 1.0 : (sumExp * expf(maxScaled - s) + 1.0)
              maxScaled = s
            } else {
              sumExp += expf(s - maxScaled)
            }
            pairs.append((id: c, val: v))
          }
          pairs.sort { lhs, rhs in
            if lhs.val != rhs.val { return lhs.val > rhs.val }
            return lhs.id < rhs.id
          }
          let top = pairs.prefix(effectiveK)
          results.append(
            TopKRowResult(
              tokenIds: top.map(\.id),
              logits: top.map(\.val),
              maxScaled: maxScaled,
              sumExp: sumExp
            ))
        }
        return results
      }

      let numBlocks = min(64, max(1, (cols + 255) / 256))
      let partialCount = rows * numBlocks * effectiveK
      let statCount = rows * numBlocks
      let rowPackedWords = 2 + effectiveK * 2
      let packedBytes = rows * rowPackedWords * 4

      let partialValBuf = try device.allocateBuffer(bytes: partialCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialValBuf) }
      let partialIdxBuf = try device.allocateBuffer(bytes: partialCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialIdxBuf) }
      let partialMaxBuf = try device.allocateBuffer(bytes: statCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialMaxBuf) }
      let partialSumBuf = try device.allocateBuffer(bytes: statCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialSumBuf) }
      let outPackedBuf = try device.allocateBuffer(bytes: packedBytes, usage: .storage)
      defer { device.releaseBuffer(outPackedBuf) }

      let (lVk, pvVk, piVk, pmVk, psVk, outVk) = try device.lookupBuffers(
        logits.buffer, partialValBuf, partialIdxBuf, partialMaxBuf, partialSumBuf, outPackedBuf
      )

      struct TopKStage1PC {
        let rows: UInt32
        let cols: UInt32
        let logitsOffset: UInt32
        let numBlocks: UInt32
        let k: UInt32
        let invTemp: Float
      }
      struct TopKStage2PC {
        let rows: UInt32
        let numBlocks: UInt32
        let k: UInt32
      }
      let stage1Pipe = try pipelines.pipeline(
        named: "topk_rows_stage1",
        bindingCount: 5,
        pushConstantSize: MemoryLayout<TopKStage1PC>.size
      )
      try stage1Pipe.dispatch5(
        lVk, pvVk, piVk, pmVk, psVk,
        pushConstants: TopKStage1PC(
          rows: UInt32(rows),
          cols: UInt32(cols),
          logitsOffset: UInt32(logits.byteOffset / 4),
          numBlocks: UInt32(numBlocks),
          k: UInt32(effectiveK),
          invTemp: invTemp
        ),
        groupCountX: UInt32(numBlocks),
        groupCountY: UInt32(rows),
        writeBindingMask: (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
      )

      let stage2Pipe = try pipelines.pipeline(
        named: "topk_rows_stage2",
        bindingCount: 5,
        pushConstantSize: MemoryLayout<TopKStage2PC>.size
      )
      try stage2Pipe.dispatch5(
        pvVk, piVk, pmVk, psVk, outVk,
        pushConstants: TopKStage2PC(
          rows: UInt32(rows),
          numBlocks: UInt32(numBlocks),
          k: UInt32(effectiveK)
        ),
        groupCountX: UInt32(rows),
        writeBindingMask: (1 << 4)
      )

      var packed = [UInt32](repeating: 0, count: rows * rowPackedWords)
      try packed.withUnsafeMutableBytes { dst in
        try device.download(from: outPackedBuf, offset: 0, into: dst)
      }

      var results: [TopKRowResult] = []
      results.reserveCapacity(rows)
      for r in 0..<rows {
        let base = r * rowPackedWords
        let maxScaled = Float(bitPattern: packed[base])
        let sumExp = Float(bitPattern: packed[base + 1])
        var ids: [Int] = []
        var vals: [Float] = []
        ids.reserveCapacity(effectiveK)
        vals.reserveCapacity(effectiveK)
        for i in 0..<effectiveK {
          let rawId = packed[base + 2 + i * 2]
          if rawId == 0xFFFF_FFFF { break }
          ids.append(Int(rawId))
          vals.append(Float(bitPattern: packed[base + 2 + i * 2 + 1]))
        }
        results.append(
          TopKRowResult(
            tokenIds: ids,
            logits: vals,
            maxScaled: maxScaled,
            sumExp: sumExp
          ))
      }
      return results
    }

    public func splitLastDim(
      input: TensorView,
      firstCols: Int,
      first: TensorView,
      second: TensorView
    ) throws {
      try splitLastDim(
        input: input,
        firstCols: firstCols,
        firstSiluScale: 0.0,
        first: first,
        second: second
      )
    }

    public func splitLastDim4(
      input: TensorView,
      first: TensorView,
      second: TensorView,
      third: TensorView,
      fourth: TensorView
    ) throws {
      try requireFloat32(input, operation: "splitLastDim4.input")
      try requireFloat32(first, operation: "splitLastDim4.first")
      try requireFloat32(second, operation: "splitLastDim4.second")
      try requireFloat32(third, operation: "splitLastDim4.third")
      try requireFloat32(fourth, operation: "splitLastDim4.fourth")
      guard input.shape.rank == 2,
        first.shape.rank == 2, second.shape.rank == 2, third.shape.rank == 2,
        fourth.shape.rank == 2
      else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim4",
          expected: "rank 2 tensors",
          actual: "\(input.shape)"
        )
      }
      let rows = input.shape.dimensions[0]
      let totalCols = input.shape.dimensions[1]
      let c0 = first.shape.dimensions[1]
      let c1 = second.shape.dimensions[1]
      let c2 = third.shape.dimensions[1]
      let c3 = fourth.shape.dimensions[1]
      guard first.shape.dimensions[0] == rows,
        second.shape.dimensions[0] == rows,
        third.shape.dimensions[0] == rows,
        fourth.shape.dimensions[0] == rows,
        c0 + c1 + c2 + c3 == totalCols
      else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim4",
          expected: "[\(rows), \(totalCols)] split into 4 tensors",
          actual: "\(first.shape) + \(second.shape) + \(third.shape) + \(fourth.shape)"
        )
      }
      if rows == 0 || totalCols == 0 { return }

      if c0.isMultiple(of: 4), c1.isMultiple(of: 4), c2.isMultiple(of: 4), c3.isMultiple(of: 4),
        input.byteOffset.isMultiple(of: 16),
        first.byteOffset.isMultiple(of: 16),
        second.byteOffset.isMultiple(of: 16),
        third.byteOffset.isMultiple(of: 16),
        fourth.byteOffset.isMultiple(of: 16)
      {
        struct SplitCols4PC {
          let rows: UInt32
          let c0Vec4, c1Vec4, c2Vec4, c3Vec4: UInt32
          let srcOffset4, dst0Offset4, dst1Offset4, dst2Offset4, dst3Offset4: UInt32
        }
        let (srcBuf, d0Buf, d1Buf, d2Buf, d3Buf) = try device.lookupBuffers(
          input.buffer, first.buffer, second.buffer, third.buffer, fourth.buffer
        )
        let totalCols4 = totalCols / 4
        let pipe = try pipelines.pipeline(
          named: "split_columns4_vec4",
          bindingCount: 5,
          pushConstantSize: MemoryLayout<SplitCols4PC>.size
        )
        try pipe.dispatch5(
          srcBuf, d0Buf, d1Buf, d2Buf, d3Buf,
          pushConstants: SplitCols4PC(
            rows: UInt32(rows),
            c0Vec4: UInt32(c0 / 4),
            c1Vec4: UInt32(c1 / 4),
            c2Vec4: UInt32(c2 / 4),
            c3Vec4: UInt32(c3 / 4),
            srcOffset4: UInt32(input.byteOffset / 16),
            dst0Offset4: UInt32(first.byteOffset / 16),
            dst1Offset4: UInt32(second.byteOffset / 16),
            dst2Offset4: UInt32(third.byteOffset / 16),
            dst3Offset4: UInt32(fourth.byteOffset / 16)
          ),
          groupCountX: UInt32((totalCols4 + 255) / 256),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
        )
        return
      }

      let tmp01 = try allocateTensor(shape: try TensorShape([rows, c0 + c1]))
      let tmp23 = try allocateTensor(shape: try TensorShape([rows, c2 + c3]))
      defer {
        release(tmp01.buffer)
        release(tmp23.buffer)
      }
      try splitLastDim(input: input, firstCols: c0 + c1, first: tmp01, second: tmp23)
      try splitLastDim(input: tmp01, firstCols: c0, first: first, second: second)
      try splitLastDim(input: tmp23, firstCols: c2, first: third, second: fourth)
    }

    public func splitLastDim(
      input: TensorView,
      firstCols: Int,
      firstSiluScale: Float,
      first: TensorView,
      second: TensorView
    ) throws {
      try requireFloat32(input, operation: "splitLastDim.input")
      try requireFloat32(first, operation: "splitLastDim.first")
      try requireFloat32(second, operation: "splitLastDim.second")
      guard input.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim",
          expected: "rank 2",
          actual: "\(input.shape)"
        )
      }
      let rows = input.shape.dimensions[0]
      let totalCols = input.shape.dimensions[1]
      let secondCols = totalCols - firstCols
      guard firstCols >= 0, secondCols >= 0,
        first.shape.dimensions == [rows, firstCols],
        second.shape.dimensions == [rows, secondCols]
      else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim",
          expected: "[\(rows), \(firstCols)] + [\(rows), \(secondCols)]",
          actual: "\(first.shape) + \(second.shape)"
        )
      }
      let total = rows * totalCols
      if total == 0 { return }
      let (srcBuf, dstABuf, dstBBuf) = try device.lookupBuffers(
        input.buffer, first.buffer, second.buffer
      )
      struct SplitColsPC {
        let rows: UInt32
        let firstCols: UInt32
        let secondCols: UInt32
        let srcOffset: UInt32
        let dstAOffset: UInt32
        let dstBOffset: UInt32
        let firstSiluScale: Float
      }
      if firstCols.isMultiple(of: 4),
        secondCols.isMultiple(of: 4),
        input.byteOffset.isMultiple(of: 16),
        first.byteOffset.isMultiple(of: 16),
        second.byteOffset.isMultiple(of: 16)
      {
        let first4 = firstCols / 4
        let second4 = secondCols / 4
        let totalCols4 = first4 + second4
        let pipe = try pipelines.pipeline(
          named: "split_columns_vec4",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<SplitColsPC>.size
        )
        try pipe.dispatch3(
          srcBuf,
          dstABuf,
          dstBBuf,
          pushConstants: SplitColsPC(
            rows: UInt32(rows),
            firstCols: UInt32(first4),
            secondCols: UInt32(second4),
            srcOffset: UInt32(input.byteOffset / 16),
            dstAOffset: UInt32(first.byteOffset / 16),
            dstBOffset: UInt32(second.byteOffset / 16),
            firstSiluScale: firstSiluScale
          ),
          groupCountX: UInt32((totalCols4 + 255) / 256),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1) | (1 << 2),
          timingLabel: device.isGPUTimingEnabled
            ? "split_columns_vec4[\(rows)x\(firstCols)+\(secondCols)]" : nil
        )
        return
      }
      let pipe = try pipelines.pipeline(
        named: "split_columns",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<SplitColsPC>.size
      )
      try pipe.dispatch3(
        srcBuf,
        dstABuf,
        dstBBuf,
        pushConstants: SplitColsPC(
          rows: UInt32(rows),
          firstCols: UInt32(firstCols),
          secondCols: UInt32(secondCols),
          srcOffset: UInt32(input.byteOffset / 4),
          dstAOffset: UInt32(first.byteOffset / 4),
          dstBOffset: UInt32(second.byteOffset / 4),
          firstSiluScale: firstSiluScale
        ),
        groupCountX: UInt32((total + 255) / 256),
        writeBindingMask: (1 << 1) | (1 << 2),
        timingLabel: device.isGPUTimingEnabled
          ? "split_columns[\(rows)x\(firstCols)+\(secondCols)]" : nil
      )
    }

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
      try requireFloat32(qkvCombined, operation: "fusedAttnQKVSplitNormRoPE.qkv")
      try requireFloat32(qNormWeight, operation: "fusedAttnQKVSplitNormRoPE.qNorm")
      try requireFloat32(kNormWeight, operation: "fusedAttnQKVSplitNormRoPE.kNorm")
      try requireFloat32(qOut, operation: "fusedAttnQKVSplitNormRoPE.qOut")
      try requireFloat32(kOut, operation: "fusedAttnQKVSplitNormRoPE.kOut")
      try requireFloat32(vOut, operation: "fusedAttnQKVSplitNormRoPE.vOut")
      try requireFloat32(gateOut, operation: "fusedAttnQKVSplitNormRoPE.gateOut")

      let rowStride = (numHeads * 2 + numKVHeads * 2) * headDim
      guard qkvCombined.shape.rank == 2, qkvCombined.shape.dimensions[1] == rowStride else {
        throw BackendError.shapeMismatch(
          operation: "fusedAttnQKVSplitNormRoPE",
          expected: "[seqLen, \(rowStride)]",
          actual: "\(qkvCombined.shape)"
        )
      }
      guard numHeads > 0, numKVHeads > 0, headDim > 0,
        rotaryDim >= 0, rotaryDim <= headDim, rotaryDim.isMultiple(of: 2)
      else {
        throw BackendError.shapeMismatch(
          operation: "fusedAttnQKVSplitNormRoPE",
          expected: "valid headDim/rotaryDim (even, <= headDim)",
          actual: "heads=\(numHeads), kvHeads=\(numKVHeads), d=\(headDim), rotary=\(rotaryDim)"
        )
      }
      guard qNormWeight.shape.elementCount == headDim, kNormWeight.shape.elementCount == headDim
      else {
        throw BackendError.shapeMismatch(
          operation: "fusedAttnQKVSplitNormRoPE.normWeight",
          expected: "[\(headDim)]",
          actual: "qNorm=\(qNormWeight.shape), kNorm=\(kNormWeight.shape)"
        )
      }
      let seqLen = qkvCombined.shape.dimensions[0]
      guard qOut.shape.elementCount == seqLen * numHeads * headDim,
        kOut.shape.elementCount == seqLen * numKVHeads * headDim,
        vOut.shape.elementCount == seqLen * numKVHeads * headDim,
        gateOut.shape.elementCount == seqLen * numHeads * headDim
      else {
        throw BackendError.shapeMismatch(
          operation: "fusedAttnQKVSplitNormRoPE.outputs",
          expected: "seqLen=\(seqLen), q/gate=\(numHeads * headDim), k/v=\(numKVHeads * headDim)",
          actual: "q=\(qOut.shape), k=\(kOut.shape), v=\(vOut.shape), g=\(gateOut.shape)"
        )
      }
      guard qkvCombined.byteOffset.isMultiple(of: 4),
        qNormWeight.byteOffset.isMultiple(of: 4),
        kNormWeight.byteOffset.isMultiple(of: 4),
        qOut.byteOffset.isMultiple(of: 4),
        kOut.byteOffset.isMultiple(of: 4),
        vOut.byteOffset.isMultiple(of: 4),
        gateOut.byteOffset.isMultiple(of: 4)
      else {
        throw BackendError.shapeMismatch(
          operation: "fusedAttnQKVSplitNormRoPE.alignment",
          expected: "4-byte aligned byteOffset for all 7 tensors",
          actual: "qkv=\(qkvCombined.byteOffset), q=\(qOut.byteOffset)"
        )
      }
      if seqLen == 0 { return }

      let (qkvBuf, qnBuf, knBuf) = try device.lookupBuffers(
        qkvCombined.buffer, qNormWeight.buffer, kNormWeight.buffer
      )
      let (qBuf, kBuf, vBuf, gBuf) = try device.lookupBuffers(
        qOut.buffer, kOut.buffer, vOut.buffer, gateOut.buffer
      )

      struct FusedAttnPC {
        let seqLen: UInt32
        let numHeads: UInt32
        let numKVHeads: UInt32
        let headDim: UInt32
        let rotaryDim: UInt32
        let posBase: Int32
        let logRopeTheta: Float
        let eps: Float
        let weightOffset: Float
        let qkvOffset: UInt32
        let qNormOffset: UInt32
        let kNormOffset: UInt32
        let qOutOffset: UInt32
        let kOutOffset: UInt32
        let vOutOffset: UInt32
        let gateOutOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "attn_qkv_split_norm_rope",
        bindingCount: 7,
        pushConstantSize: MemoryLayout<FusedAttnPC>.size
      )
      try pipe.dispatch(
        buffers: [qkvBuf, qnBuf, knBuf, qBuf, kBuf, vBuf, gBuf],
        pushConstants: FusedAttnPC(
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
        ),
        groupCountX: UInt32(numHeads + numKVHeads * 2),
        groupCountY: UInt32(seqLen),
        groupCountZ: 1,
        writeBindingMask: (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6)
      )
    }

  }
#endif
