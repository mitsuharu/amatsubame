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

  // VulkanBackend の Qwen4 固有複合カーネル（HC・PLE・GatedDeltaNet・MoE・Conv1D）。
  extension VulkanBackend {
    // MARK: - Qwen4 固有複合カーネル（SPIR-V 実行）

    public func moeReduceWeighted(
      accum: TensorView,
      expertOutputs: [TensorView],
      weights: [Float]
    ) throws {
      guard !expertOutputs.isEmpty else { return }
      guard expertOutputs.count == weights.count else {
        throw BackendError.shapeMismatch(
          operation: "moeReduceWeighted",
          expected: "\(expertOutputs.count) weights",
          actual: "\(weights.count) weights"
        )
      }
      // 8 個を超える場合は 8 個単位のチャンクで融合実行する。
      var offset = 0
      while offset < expertOutputs.count {
        let end = min(offset + 8, expertOutputs.count)
        let chunkOutputs = Array(expertOutputs[offset..<end])
        let chunkWeights = Array(weights[offset..<end])
        let count = chunkOutputs.count
        let hiddenSize = accum.shape.elementCount
        if hiddenSize == 0 { return }

        let accAlloc = try device.lookupAllocation(for: accum.buffer)
        var bufs: [VkBuffer] = [accAlloc.buffer]
        bufs.reserveCapacity(9)
        let fallbackBuf = try device.lookupAllocation(for: chunkOutputs[0].buffer).buffer
        for i in 0..<8 {
          if i < count {
            bufs.append(try device.lookupAllocation(for: chunkOutputs[i].buffer).buffer)
          } else {
            bufs.append(fallbackBuf)
          }
        }

        struct MoEReducePC {
          let count: UInt32
          let hiddenSize: UInt32
          let accumOffset: UInt32
          let pad: UInt32
          let w0: Float
          let w1: Float
          let w2: Float
          let w3: Float
          let w4: Float
          let w5: Float
          let w6: Float
          let w7: Float
        }
        let pipe = try pipelines.pipeline(
          named: "moe_reduce_weighted",
          bindingCount: 9,
          pushConstantSize: MemoryLayout<MoEReducePC>.size
        )
        let pc = MoEReducePC(
          count: UInt32(count),
          hiddenSize: UInt32(hiddenSize),
          accumOffset: UInt32(accum.byteOffset / 4),
          pad: 0,
          w0: count > 0 ? chunkWeights[0] : 0,
          w1: count > 1 ? chunkWeights[1] : 0,
          w2: count > 2 ? chunkWeights[2] : 0,
          w3: count > 3 ? chunkWeights[3] : 0,
          w4: count > 4 ? chunkWeights[4] : 0,
          w5: count > 5 ? chunkWeights[5] : 0,
          w6: count > 6 ? chunkWeights[6] : 0,
          w7: count > 7 ? chunkWeights[7] : 0
        )
        // binding 0（accum）のみ書き込み対象として writeBindingMask = 1 を指定する。
        try pipe.dispatch(
          buffers: bufs,
          pushConstants: pc,
          groupCountX: UInt32((hiddenSize + 255) / 256),
          writeBindingMask: 1
        )
        offset = end
      }
    }

    public func scaledSilu(input: TensorView, scale: Float, output: TensorView) throws {
      try dispatchUnary(
        input: input, output: output, op: 3, scale: scale, postScale: 1.0, name: "scaledSilu")
    }

    public func scaledSigmoidScale(
      input: TensorView,
      preScale: Float,
      postScale: Float,
      output: TensorView
    ) throws {
      try dispatchUnary(
        input: input, output: output, op: 4, scale: preScale, postScale: postScale,
        name: "scaledSigmoidScale")
    }

    public func hyperConnectionSigmoidMulMean(
      logits: TensorView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(logits, operation: "hyperConnectionSigmoidMulMean.logits")
      try requireFloat32(normed, operation: "hyperConnectionSigmoidMulMean.normed")
      try requireFloat32(output, operation: "hyperConnectionSigmoidMulMean.output")
      guard logits.shape == normed.shape else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionSigmoidMulMean",
          expected: "\(logits.shape)",
          actual: "\(normed.shape)"
        )
      }
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 { return }

      let (lBuf, nBuf, yBuf) = try device.lookupBuffers(
        logits.buffer, normed.buffer, output.buffer
      )

      struct HCMixReducePC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let logitsOffset: UInt32
        let normedOffset: UInt32
        let yOffset: UInt32
      }
      let useVec4 =
        hiddenSize.isMultiple(of: 4)
        && logits.byteOffset.isMultiple(of: 16)
        && normed.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
      let pipeName = useVec4 ? "hc_sigmoid_mul_reduce_vec4" : "hc_sigmoid_mul_reduce"
      let pipe = try pipelines.pipeline(
        named: pipeName,
        bindingCount: 3,
        pushConstantSize: MemoryLayout<HCMixReducePC>.size
      )
      let pc = HCMixReducePC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        logitsOffset: UInt32(logits.byteOffset / 4),
        normedOffset: UInt32(normed.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let workX = useVec4 ? (hiddenSize / 4) : hiddenSize
      try pipe.dispatch3(
        lBuf,
        nBuf,
        yBuf,
        pushConstants: pc,
        groupCountX: UInt32((workX + 255) / 256),
        groupCountY: UInt32(seqLen),
        timingLabel: device.isGPUTimingEnabled
          ? "\(pipeName)[\(seqLen)x\(hiddenSize)]" : nil
      )
    }

    // Decode（seqLen == 1）および MTP 検証バッチ（seqLen = 2..4）で FP32 + Q8_1 を同時出力する。
    // 非対応条件は nil を返し呼び出し側で通常の hyperConnectionUpSigmoidMulMean へフォールバックする。
    public func hyperConnectionUpSigmoidMulMeanWithQ81(
      downInput: TensorView,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws -> DeviceBuffer? {
      try hyperConnectionUpSigmoidMulMeanWithQ81Strided(
        combinedInput: downInput,
        inFeatures: downInput.shape.dimensions[1],
        downScale: downScale,
        upWeight: upWeight,
        normed: normed,
        hcCount: hcCount,
        output: output
      )
    }

    public func hyperConnectionUpSigmoidMulMeanWithQ81Strided(
      combinedInput: TensorView,
      inFeatures inDim: Int,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws -> DeviceBuffer? {
      try requireFloat32(
        combinedInput, operation: "hyperConnectionUpSigmoidMulMeanWithQ81.downInput")
      try requireFloat32(normed, operation: "hyperConnectionUpSigmoidMulMeanWithQ81.normed")
      try requireFloat32(output, operation: "hyperConnectionUpSigmoidMulMeanWithQ81.output")
      let seqLen = combinedInput.shape.dimensions[0]
      let rowStride = combinedInput.shape.dimensions[1]
      let hcWidth = normed.shape.dimensions[1]
      guard hcCount == 4, inDim == 256, (1...4).contains(seqLen),
        rowStride >= inDim, rowStride.isMultiple(of: 4),
        upWeight.inFeatures == inDim,
        upWeight.outFeatures == hcWidth,
        hcWidth % hcCount == 0,
        device.supportsWave32,
        device.integerDotProduct4x8Enabled,
        combinedInput.byteOffset.isMultiple(of: 16),
        normed.byteOffset.isMultiple(of: 4),
        output.byteOffset.isMultiple(of: 4)
      else {
        return nil
      }
      let hiddenSize = hcWidth / hcCount
      guard hiddenSize >= 32, hiddenSize.isMultiple(of: 32) else {
        return nil
      }

      let isQ80 =
        upWeight.quantFormat == .ggmlQ80 && upWeight.byteOffset.isMultiple(of: 4)
      let isQ6K =
        upWeight.quantFormat == .ggmlQ6K && upWeight.byteOffset.isMultiple(of: 2)
      guard isQ80 || isQ6K else {
        return nil
      }

      let numQ81Blocks = hiddenSize / 32
      let qOutBuf = try device.allocateBuffer(
        bytes: seqLen * numQ81Blocks * 40,
        usage: .storage
      )
      do {
        let (xBuf, wBuf, nBuf, yBuf, qBuf) = try device.lookupBuffers(
          combinedInput.buffer,
          upWeight.buffer,
          normed.buffer,
          output.buffer,
          qOutBuf
        )
        struct HCUpQ81PC {
          let seqLen: UInt32
          let hcCount: UInt32
          let hiddenSize: UInt32
          let inFeatures: UInt32
          let xOff: UInt32
          let wByteOffset: UInt32
          let normedOffset: UInt32
          let yOffset: UInt32
          let downScale: Float
          let xRowStride4: UInt32
        }
        let pipeName =
          isQ80 ? "hc_up_sigmoid_mul_mean_q8_0_q81" : "hc_up_sigmoid_mul_mean_q6_k_q81"
        let pipe = try pipelines.pipeline(
          named: pipeName,
          bindingCount: 5,
          pushConstantSize: MemoryLayout<HCUpQ81PC>.size
        )
        try pipe.dispatch5(
          xBuf,
          wBuf,
          nBuf,
          yBuf,
          qBuf,
          pushConstants: HCUpQ81PC(
            seqLen: UInt32(seqLen),
            hcCount: UInt32(hcCount),
            hiddenSize: UInt32(hiddenSize),
            inFeatures: UInt32(inDim),
            xOff: UInt32(
              isQ80 ? (combinedInput.byteOffset / 16) : (combinedInput.byteOffset / 4)),
            wByteOffset: UInt32(upWeight.byteOffset),
            normedOffset: UInt32(normed.byteOffset / 4),
            yOffset: UInt32(output.byteOffset / 4),
            downScale: downScale,
            xRowStride4: UInt32(rowStride / 4)
          ),
          groupCountX: UInt32(numQ81Blocks),
          groupCountY: UInt32((seqLen + 3) / 4),
          writeBindingMask: (1 << 3) | (1 << 4),
          timingLabel: device.isGPUTimingEnabled
            ? "\(pipeName)[\(hcWidth)x\(inDim)]" : nil
        )
        dispatcher.recordDispatch(isQ80 ? .baselineQ80 : .baselineQ6K)
        return qOutBuf
      } catch {
        device.releaseBuffer(qOutBuf)
        throw error
      }
    }

    public func tryHyperConnectionUpSigmoidMulMeanStrided(
      combinedInput: TensorView,
      inFeatures inDim: Int,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws -> Bool {
      try requireFloat32(combinedInput, operation: "tryHyperConnectionUpSigmoidMulMeanStrided.in")
      try requireFloat32(normed, operation: "tryHyperConnectionUpSigmoidMulMeanStrided.normed")
      try requireFloat32(output, operation: "tryHyperConnectionUpSigmoidMulMeanStrided.output")
      guard combinedInput.shape.rank == 2, normed.shape.rank == 2, output.shape.rank == 2 else {
        return false
      }
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      let rowStride = combinedInput.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      guard hcCount > 0,
        combinedInput.shape.dimensions[0] == seqLen,
        rowStride >= inDim, rowStride.isMultiple(of: 4),
        normed.shape.dimensions == [seqLen, hcWidth],
        upWeight.outFeatures == hcWidth,
        upWeight.inFeatures == inDim
      else {
        return false
      }
      if seqLen == 0 || hiddenSize == 0 { return true }
      return try dispatchFusedHyperConnectionUp(
        downInput: combinedInput,
        inDim: inDim,
        rowStride: rowStride,
        downScale: downScale,
        upWeight: upWeight,
        normed: normed,
        hcCount: hcCount,
        hiddenSize: hiddenSize,
        seqLen: seqLen,
        output: output
      )
    }

    private func dispatchFusedHyperConnectionUp(
      downInput: TensorView,
      inDim: Int,
      rowStride: Int,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      hiddenSize: Int,
      seqLen: Int,
      output: TensorView
    ) throws -> Bool {
      let hcWidth = hcCount * hiddenSize
      // Decode（seqLen == 1）および MTP 検証バッチ（seqLen = 2..4・単一バリア重み共有）の Q6_K
      // （hcCount == 4, inDim == 256: UD-IQ2_M 等で 81 回/tok）を 4 ワープ並列の単一カーネルへ完全融合し、
      // scaledSilu / quantize_q8_1 / 中間バッファ / post を撤廃する。
      let useFusedHCUpQ6K =
        (1...4).contains(seqLen)
        && upWeight.quantFormat == .ggmlQ6K
        && hcCount == 4
        && inDim == 256
        && rowStride.isMultiple(of: 4)
        && device.supportsWave32
        && downInput.byteOffset.isMultiple(of: 16)
        && upWeight.byteOffset.isMultiple(of: 2)
        && normed.byteOffset.isMultiple(of: 4)
        && output.byteOffset.isMultiple(of: 4)
      if useFusedHCUpQ6K {
        let (xBuf, wBuf, nBuf, yBuf) = try device.lookupBuffers(
          downInput.buffer,
          upWeight.buffer,
          normed.buffer,
          output.buffer
        )
        struct HCUpQ6KPC {
          let seqLen: UInt32
          let hcCount: UInt32
          let hiddenSize: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let normedOffset: UInt32
          let yOffset: UInt32
          let downScale: Float
          let xRowStride4: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "hc_up_sigmoid_mul_mean_q6_k",
          bindingCount: 4,
          pushConstantSize: MemoryLayout<HCUpQ6KPC>.size
        )
        try pipe.dispatch4(
          xBuf,
          wBuf,
          nBuf,
          yBuf,
          pushConstants: HCUpQ6KPC(
            seqLen: UInt32(seqLen),
            hcCount: UInt32(hcCount),
            hiddenSize: UInt32(hiddenSize),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(downInput.byteOffset / 4),
            wByteOffset: UInt32(upWeight.byteOffset),
            normedOffset: UInt32(normed.byteOffset / 4),
            yOffset: UInt32(output.byteOffset / 4),
            downScale: downScale,
            xRowStride4: UInt32(rowStride / 4)
          ),
          groupCountX: UInt32((hiddenSize + 1) / 2),
          groupCountY: UInt32((seqLen + 3) / 4),
          writeBindingMask: (1 << 3),
          timingLabel: device.isGPUTimingEnabled
            ? "hc_up_sigmoid_mul_mean_q6_k[\(hcWidth)x\(inDim)]" : nil
        )
        dispatcher.recordDispatch(.baselineQ6K)
        return true
      }

      // Decode（seqLen == 1）および MTP 検証バッチ（seqLen = 2..4, STREAM_PARALLEL 単一バリア重み共有）の
      // Q8_0 重みでは scaledSilu + up 射影 + sigmoid * normed 平均を 1 カーネルへ完全融合する。
      let useStreamParallel = (hcCount == 4 && inDim == 256)
      let useFusedHCUp =
        (seqLen == 1 || (useStreamParallel && (2...4).contains(seqLen)))
        && upWeight.quantFormat == .ggmlQ80
        && device.supportsWave32
        && inDim >= 64
        && inDim.isMultiple(of: 64)
        && rowStride.isMultiple(of: 4)
        && upWeight.byteOffset.isMultiple(of: 4)
        && downInput.byteOffset.isMultiple(of: 16)
        && normed.byteOffset.isMultiple(of: 4)
        && output.byteOffset.isMultiple(of: 4)
      if useFusedHCUp {
        let (xBuf, wBuf, nBuf, yBuf) = try device.lookupBuffers(
          downInput.buffer,
          upWeight.buffer,
          normed.buffer,
          output.buffer
        )
        struct HCUpSigmoidPC {
          let seqLen: UInt32
          let hcCount: UInt32
          let hiddenSize: UInt32
          let inFeatures: UInt32
          let xVec4Offset: UInt32
          let wByteOffset: UInt32
          let normedOffset: UInt32
          let yOffset: UInt32
          let downScale: Float
          let xRowStride4: UInt32
        }
        let pipeName =
          useStreamParallel
          ? "hc_up_sigmoid_mul_mean_q8_0_4warp" : "hc_up_sigmoid_mul_mean_q8_0"
        let pipe = try pipelines.pipeline(
          named: pipeName,
          bindingCount: 4,
          pushConstantSize: MemoryLayout<HCUpSigmoidPC>.size
        )
        let pc = HCUpSigmoidPC(
          seqLen: UInt32(seqLen),
          hcCount: UInt32(hcCount),
          hiddenSize: UInt32(hiddenSize),
          inFeatures: UInt32(inDim),
          xVec4Offset: UInt32(downInput.byteOffset / 16),
          wByteOffset: UInt32(upWeight.byteOffset),
          normedOffset: UInt32(normed.byteOffset / 4),
          yOffset: UInt32(output.byteOffset / 4),
          downScale: downScale,
          xRowStride4: UInt32(rowStride / 4)
        )
        let groupsX =
          useStreamParallel ? UInt32((hiddenSize + 1) / 2) : UInt32((hiddenSize + 3) / 4)
        let groupsY =
          useStreamParallel ? UInt32((seqLen + 3) / 4) : UInt32(seqLen)
        try pipe.dispatch4(
          xBuf,
          wBuf,
          nBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: groupsX,
          groupCountY: groupsY,
          writeBindingMask: (1 << 3),
          timingLabel: device.isGPUTimingEnabled
            ? "\(pipeName)[\(hcWidth)x\(inDim)]" : nil
        )
        dispatcher.recordDispatch(.baselineQ80)
        return true
      }
      return false
    }

    public func hyperConnectionUpSigmoidMulMean(
      downAct: TensorView,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try hyperConnectionUpSigmoidMulMean(
        downInput: downAct,
        downScale: 0.0,
        upWeight: upWeight,
        normed: normed,
        hcCount: hcCount,
        output: output
      )
    }

    public func hyperConnectionUpSigmoidMulMean(
      downInput: TensorView,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(downInput, operation: "hyperConnectionUpSigmoidMulMean.downInput")
      try requireFloat32(normed, operation: "hyperConnectionUpSigmoidMulMean.normed")
      try requireFloat32(output, operation: "hyperConnectionUpSigmoidMulMean.output")
      guard downInput.shape.rank == 2, normed.shape.rank == 2, output.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionUpSigmoidMulMean",
          expected: "rank-2 tensors",
          actual: "downInput=\(downInput.shape), normed=\(normed.shape), out=\(output.shape)"
        )
      }
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      let inDim = downInput.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      guard hcCount > 0,
        downInput.shape.dimensions == [seqLen, inDim],
        normed.shape.dimensions == [seqLen, hcWidth],
        upWeight.outFeatures == hcWidth,
        upWeight.inFeatures == inDim
      else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionUpSigmoidMulMean",
          expected:
            "downInput=[\(seqLen), \(inDim)], up=[\(hcWidth), \(inDim)], normed=[\(seqLen), \(hcWidth)]",
          actual:
            "downInput=\(downInput.shape), up=[\(upWeight.outFeatures), \(upWeight.inFeatures)], normed=\(normed.shape)"
        )
      }
      if seqLen == 0 || hiddenSize == 0 { return }

      if try dispatchFusedHyperConnectionUp(
        downInput: downInput,
        inDim: inDim,
        rowStride: inDim,
        downScale: downScale,
        upWeight: upWeight,
        normed: normed,
        hcCount: hcCount,
        hiddenSize: hiddenSize,
        seqLen: seqLen,
        output: output
      ) {
        return
      }

      let upRaw = try allocateTensor(shape: normed.shape)
      defer { release(upRaw.buffer) }
      if downScale > 0.0 {
        let downAct = try allocateTensor(shape: downInput.shape)
        defer { release(downAct.buffer) }
        try scaledSilu(input: downInput, scale: downScale, output: downAct)
        try linear(input: downAct, weight: upWeight, output: upRaw)
      } else {
        try linear(input: downInput, weight: upWeight, output: upRaw)
      }
      try hyperConnectionSigmoidMulMean(
        logits: upRaw,
        normed: normed,
        hcCount: hcCount,
        output: output
      )
    }

    public func hyperConnectionStreamMean(
      weighted: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(weighted, operation: "hyperConnectionStreamMean.weighted")
      try requireFloat32(output, operation: "hyperConnectionStreamMean.output")
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 { return }

      let xAlloc = try device.lookupAllocation(for: weighted.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)

      struct HCReducePC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "hc_stream_reduce",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<HCReducePC>.size
      )
      let pc = HCReducePC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        xOffset: UInt32(weighted.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [xAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((hiddenSize + 255) / 256),
        groupCountY: UInt32(seqLen)
      )
    }

    public func hyperConnectionStreamInject(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      output: TensorView
    ) throws {
      try hyperConnectionStreamInject(
        residual: residual,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        preScale: 1.0,
        postScale: 0.0,
        output: output
      )
    }

    public func hyperConnectionStreamInject(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      preScale: Float,
      postScale: Float,
      output: TensorView
    ) throws {
      try hyperConnectionStreamInject(
        residual: residual,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        injectionWeightRowStride: injectionWeights.shape.dimensions[1],
        preScale: preScale,
        postScale: postScale,
        output: output
      )
    }

    public func hyperConnectionStreamInject(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      injectionWeightRowStride: Int,
      preScale: Float,
      postScale: Float,
      output: TensorView
    ) throws {
      try requireMatchingFloat32(residual, output, operation: "hyperConnectionStreamInject")
      try requireFloat32(blockOutput, operation: "hyperConnectionStreamInject.block")
      try requireFloat32(injectionWeights, operation: "hyperConnectionStreamInject.weights")
      let seqLen = blockOutput.shape.dimensions[0]
      let hiddenSize = blockOutput.shape.dimensions[1]
      let hcCount = injectionWeights.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      if seqLen == 0 || hcWidth == 0 { return }

      let (rBuf, bBuf, wBuf, oBuf) = try device.lookupBuffers(
        residual.buffer,
        blockOutput.buffer,
        injectionWeights.buffer,
        output.buffer
      )

      struct HCInjectPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let resOffset: UInt32
        let blockOffset: UInt32
        let weightOffset: UInt32
        let outOffset: UInt32
        let preScale: Float
        let postScale: Float
        let injectRowStride: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "hc_stream_inject",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<HCInjectPC>.size
      )
      let pc = HCInjectPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        resOffset: UInt32(residual.byteOffset / 4),
        blockOffset: UInt32(blockOutput.byteOffset / 4),
        weightOffset: UInt32(injectionWeights.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4),
        preScale: preScale,
        postScale: postScale,
        injectRowStride: UInt32(injectionWeightRowStride)
      )
      try pipe.dispatch4(
        rBuf,
        bBuf,
        wBuf,
        oBuf,
        pushConstants: pc,
        groupCountX: UInt32((hcWidth + 255) / 256),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 3)
      )
    }

    public func hyperConnectionStreamInjectAndRMSNorm(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      preScale: Float,
      postScale: Float,
      normWeight: TensorView,
      eps: Float,
      weightOffset: Float,
      outResidual: TensorView,
      outNormed: TensorView
    ) throws {
      try hyperConnectionStreamInjectAndRMSNorm(
        residual: residual,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        injectionWeightRowStride: injectionWeights.shape.dimensions[1],
        preScale: preScale,
        postScale: postScale,
        normWeight: normWeight,
        eps: eps,
        weightOffset: weightOffset,
        outResidual: outResidual,
        outNormed: outNormed
      )
    }

    public func hyperConnectionStreamInjectAndRMSNorm(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      injectionWeightRowStride: Int,
      preScale: Float,
      postScale: Float,
      normWeight: TensorView,
      eps: Float,
      weightOffset: Float,
      outResidual: TensorView,
      outNormed: TensorView
    ) throws {
      try requireMatchingFloat32(
        residual, outResidual, operation: "hyperConnectionStreamInjectAndRMSNorm.residual")
      try requireMatchingFloat32(
        residual, outNormed, operation: "hyperConnectionStreamInjectAndRMSNorm.normed")
      try requireFloat32(blockOutput, operation: "hyperConnectionStreamInjectAndRMSNorm.block")
      try requireFloat32(
        injectionWeights, operation: "hyperConnectionStreamInjectAndRMSNorm.weights")
      let seqLen = blockOutput.shape.dimensions[0]
      let hiddenSize = blockOutput.shape.dimensions[1]
      let hcCount = injectionWeights.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      guard normWeight.shape.dimensions == [hcWidth] else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionStreamInjectAndRMSNorm.normWeight",
          expected: "[\(hcWidth)]",
          actual: "\(normWeight.shape)"
        )
      }
      if seqLen == 0 || hcWidth == 0 { return }

      let normWMode = try dtypeMode(
        normWeight.dtype, operation: "hyperConnectionStreamInjectAndRMSNorm.normWeight")
      let (rBuf, bBuf, iwBuf, nwBuf, orBuf, onBuf) = try device.lookupBuffers(
        residual.buffer,
        blockOutput.buffer,
        injectionWeights.buffer,
        normWeight.buffer,
        outResidual.buffer,
        outNormed.buffer
      )

      struct HCInjectRMSNormPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let resOffset: UInt32
        let blockOffset: UInt32
        let injectWeightOffset: UInt32
        let normWByteOffset: UInt32
        let outResOffset: UInt32
        let outNormedOffset: UInt32
        let normWDtypeMode: UInt32
        let preScale: Float
        let postScale: Float
        let eps: Float
        let normWeightOffset: Float
        let injectRowStride: UInt32
      }
      let useVec4IO =
        (hiddenSize & 3) == 0
        && (normWMode == 0 || ((hcCount * hiddenSize) & 7) == 0)
        && (residual.byteOffset & 15) == 0
        && (blockOutput.byteOffset & 15) == 0
        && (normWeight.byteOffset & 15) == 0
        && (outResidual.byteOffset & 15) == 0
        && (outNormed.byteOffset & 15) == 0
      // Prefill（seqLen >= 16）かつ 4 ストリーム（hiddenSize <= 2048）では 1 WG で全 4 ストリームを一括処理し、
      // blockOutput の重複読込（4→1 回）と WG 発火数・バリア数を 1/4 に削減する。
      let useMultiStream4 =
        useVec4IO && hcCount == 4 && hiddenSize <= 2048 && seqLen >= 16 && device.supportsWave32
      let shaderName: String
      if useMultiStream4 {
        shaderName = "hc_stream_inject_rmsnorm_vec4_ms4"
      } else if useVec4IO {
        shaderName = "hc_stream_inject_rmsnorm_vec4"
      } else {
        shaderName = "hc_stream_inject_rmsnorm"
      }
      let pipe = try pipelines.pipeline(
        named: shaderName,
        bindingCount: 6,
        pushConstantSize: MemoryLayout<HCInjectRMSNormPC>.size
      )
      let pc = HCInjectRMSNormPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        resOffset: UInt32(residual.byteOffset / 4),
        blockOffset: UInt32(blockOutput.byteOffset / 4),
        injectWeightOffset: UInt32(injectionWeights.byteOffset / 4),
        normWByteOffset: UInt32(normWeight.byteOffset),
        outResOffset: UInt32(outResidual.byteOffset / 4),
        outNormedOffset: UInt32(outNormed.byteOffset / 4),
        normWDtypeMode: normWMode,
        preScale: preScale,
        postScale: postScale,
        eps: eps,
        normWeightOffset: weightOffset,
        injectRowStride: UInt32(injectionWeightRowStride)
      )
      try pipe.dispatch6(
        rBuf,
        bBuf,
        iwBuf,
        nwBuf,
        orBuf,
        onBuf,
        pushConstants: pc,
        groupCountX: useMultiStream4 ? 1 : UInt32(hcCount),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 4) | (1 << 5)
      )
    }

    public func gatedDeltaNetRecurrence(
      convOut: TensorView,
      rawA: TensorView,
      rawB: TensorView,
      aLog: TensorView,
      dtBias: TensorView,
      numKHeads: Int,
      numVHeads: Int,
      headKDim: Int,
      headVDim: Int,
      tiledKeyHeads: Bool,
      state: TensorView,
      output: TensorView
    ) throws {
      try requireFloat32(convOut, operation: "gatedDeltaNetRecurrence.convOut")
      try requireFloat32(state, operation: "gatedDeltaNetRecurrence.state")
      try requireFloat32(output, operation: "gatedDeltaNetRecurrence.output")
      let seqLen = convOut.shape.dimensions[0]
      if seqLen == 0 || numVHeads == 0 { return }
      guard headKDim <= 256 else {
        throw VulkanError.invalidDispatch(
          reason: "gatedDeltaNetRecurrence headKDim \(headKDim) exceeds shared memory limit 256."
        )
      }

      let convAlloc = try device.lookupAllocation(for: convOut.buffer)
      let aAlloc = try device.lookupAllocation(for: rawA.buffer)
      let bAlloc = try device.lookupAllocation(for: rawB.buffer)
      let aLogAlloc = try device.lookupAllocation(for: aLog.buffer)
      let dtAlloc = try device.lookupAllocation(for: dtBias.buffer)
      let stateAlloc = try device.lookupAllocation(for: state.buffer)
      let outAlloc = try device.lookupAllocation(for: output.buffer)

      // Prefill（seqLen >= 32）・headKDim == headVDim == 128・CoopMat16 + Wave32 環境では
      // WY 表現による Chunkwise Parallel GatedDeltaNet（C = 32）を起動し、
      // 逐次トークンループを 32× 削減（pp256: 256 ステップ -> 8 チャンク）しつつ Tensor Core 化する。
      if seqLen >= 32,
        headKDim == 128,
        headVDim == 128,
        convOut.byteOffset.isMultiple(of: 16),
        output.byteOffset.isMultiple(of: 16),
        device.cooperativeMatrixF16F32Tile16Enabled,
        device.supportsWave32
      {
        let numChunks = (seqLen + 31) / 32
        let totalChunks = numVHeads * numChunks
        let packedHalfBytes = totalChunks * 13_312 * 2
        let uBytes = totalChunks * 4_096 * 4
        let decayBytes = totalChunks * 4

        let packedHalfBuf = try allocate(bytes: packedHalfBytes, usage: .storage)
        defer { release(packedHalfBuf) }
        let uBuf = try allocate(bytes: uBytes, usage: .storage)
        defer { release(uBuf) }
        let decayBuf = try allocate(bytes: decayBytes, usage: .storage)
        defer { release(decayBuf) }

        let (packedVk, uVk, decayVk) = try device.lookupBuffers(packedHalfBuf, uBuf, decayBuf)

        struct ChunkPrepPC {
          let seqLen: UInt32
          let numKHeads: UInt32
          let numVHeads: UInt32
          let headKDim: UInt32
          let headVDim: UInt32
          let qScale: Float
          let tiledKeyHeads: UInt32
          let rawAOffset: UInt32
          let rawBOffset: UInt32
          let convOffset: UInt32
          let numChunks: UInt32
        }
        let prepPipe = try pipelines.pipeline(
          named: "gated_deltanet_chunk_prep_coopmat",
          bindingCount: 8,
          pushConstantSize: MemoryLayout<ChunkPrepPC>.size
        )
        let prepPC = ChunkPrepPC(
          seqLen: UInt32(seqLen),
          numKHeads: UInt32(numKHeads),
          numVHeads: UInt32(numVHeads),
          headKDim: UInt32(headKDim),
          headVDim: UInt32(headVDim),
          qScale: 1.0 / sqrtf(Float(headKDim)),
          tiledKeyHeads: tiledKeyHeads ? 1 : 0,
          rawAOffset: UInt32(rawA.byteOffset / 4),
          rawBOffset: UInt32(rawB.byteOffset / 4),
          convOffset: UInt32(convOut.byteOffset / 4),
          numChunks: UInt32(numChunks)
        )
        try prepPipe.dispatch(
          buffers: [
            convAlloc.buffer,
            aAlloc.buffer,
            bAlloc.buffer,
            aLogAlloc.buffer,
            dtAlloc.buffer,
            packedVk,
            uVk,
            decayVk,
          ],
          pushConstants: prepPC,
          groupCountX: UInt32(numVHeads),
          groupCountY: UInt32(numChunks),
          writeBindingMask: (1 << 5) | (1 << 6) | (1 << 7)
        )

        struct ChunkStatePC {
          let seqLen: UInt32
          let numVHeads: UInt32
          let headVDim: UInt32
          let outOffset: UInt32
          let numChunks: UInt32
        }
        let statePipe = try pipelines.pipeline(
          named: "gated_deltanet_chunk_state_coopmat",
          bindingCount: 5,
          pushConstantSize: MemoryLayout<ChunkStatePC>.size
        )
        let statePC = ChunkStatePC(
          seqLen: UInt32(seqLen),
          numVHeads: UInt32(numVHeads),
          headVDim: UInt32(headVDim),
          outOffset: UInt32(output.byteOffset / 4),
          numChunks: UInt32(numChunks)
        )
        try statePipe.dispatch5(
          packedVk,
          uVk,
          decayVk,
          stateAlloc.buffer,
          outAlloc.buffer,
          pushConstants: statePC,
          groupCountX: UInt32(numVHeads),
          groupCountY: UInt32(headVDim / 32),
          writeBindingMask: (1 << 3) | (1 << 4)
        )
        return
      }

      struct DeltaNetPC {
        let seqLen: UInt32
        let numKHeads: UInt32
        let numVHeads: UInt32
        let headKDim: UInt32
        let headVDim: UInt32
        let qScale: Float
        let tiledKeyHeads: UInt32
        let rawAOffset: UInt32
        let rawBOffset: UInt32
        let convOffset: UInt32
        let outOffset: UInt32
      }
      let useVec4 =
        device.supportsWave32
        && headKDim == 128
        && headVDim.isMultiple(of: 32)
        && state.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
      let pipe = try pipelines.pipeline(
        named: useVec4 ? "gated_deltanet_step_vec4" : "gated_deltanet_step",
        bindingCount: 7,
        pushConstantSize: MemoryLayout<DeltaNetPC>.size
      )
      let pc = DeltaNetPC(
        seqLen: UInt32(seqLen),
        numKHeads: UInt32(numKHeads),
        numVHeads: UInt32(numVHeads),
        headKDim: UInt32(headKDim),
        headVDim: UInt32(headVDim),
        qScale: 1.0 / sqrtf(Float(headKDim)),
        tiledKeyHeads: tiledKeyHeads ? 1 : 0,
        rawAOffset: UInt32(rawA.byteOffset / 4),
        rawBOffset: UInt32(rawB.byteOffset / 4),
        convOffset: UInt32(convOut.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [
          convAlloc.buffer,
          aAlloc.buffer,
          bAlloc.buffer,
          aLogAlloc.buffer,
          dtAlloc.buffer,
          stateAlloc.buffer,
          outAlloc.buffer,
        ],
        pushConstants: pc,
        groupCountX: UInt32(numVHeads),
        groupCountY: UInt32((headVDim + 31) / 32),
        writeBindingMask: (1 << 5) | (1 << 6)
      )
    }

    public func gatedDeltaNetRecurrenceWithSnapshots(
      convOut: TensorView,
      rawA: TensorView,
      rawB: TensorView,
      aLog: TensorView,
      dtBias: TensorView,
      numKHeads: Int,
      numVHeads: Int,
      headKDim: Int,
      headVDim: Int,
      tiledKeyHeads: Bool,
      state: TensorView,
      snapshotStates: [TensorView],
      output: TensorView
    ) throws {
      try requireFloat32(convOut, operation: "gatedDeltaNetRecurrenceWithSnapshots.convOut")
      try requireFloat32(state, operation: "gatedDeltaNetRecurrenceWithSnapshots.state")
      try requireFloat32(output, operation: "gatedDeltaNetRecurrenceWithSnapshots.output")
      let seqLen = convOut.shape.dimensions[0]
      if seqLen == 0 || numVHeads == 0 { return }
      // MTP 検証バッチ（seqLen = 2..4）では 1 ディスパッチで全ステップをレジスタ常駐実行し、
      // 各トークン直後の再帰状態を snap0..2 へ直接書き出して kv_cache_append コピーを完全排除する。
      guard (2...4).contains(seqLen), snapshotStates.count == seqLen - 1, headKDim <= 256 else {
        let convDim = convOut.shape.dimensions[1]
        let convRowShape = try TensorShape([1, convDim])
        let abRowShape = try TensorShape([1, numVHeads])
        let outRowShape = try TensorShape([numVHeads, headVDim])
        for t in 0..<seqLen {
          let stepConv = try TensorView(
            buffer: convOut.buffer, shape: convRowShape, dtype: .float32,
            byteOffset: convOut.byteOffset + t * convDim * 4)
          let stepA = try TensorView(
            buffer: rawA.buffer, shape: abRowShape, dtype: .float32,
            byteOffset: rawA.byteOffset + t * numVHeads * 4)
          let stepB = try TensorView(
            buffer: rawB.buffer, shape: abRowShape, dtype: .float32,
            byteOffset: rawB.byteOffset + t * numVHeads * 4)
          let stepOut = try TensorView(
            buffer: output.buffer, shape: outRowShape, dtype: .float32,
            byteOffset: output.byteOffset + t * numVHeads * headVDim * 4)
          try gatedDeltaNetRecurrence(
            convOut: stepConv,
            rawA: stepA,
            rawB: stepB,
            aLog: aLog,
            dtBias: dtBias,
            numKHeads: numKHeads,
            numVHeads: numVHeads,
            headKDim: headKDim,
            headVDim: headVDim,
            tiledKeyHeads: tiledKeyHeads,
            state: state,
            output: stepOut
          )
          if t < snapshotStates.count {
            try copyTensorSlice(
              srcK: state,
              srcV: nil,
              dstK: snapshotStates[t].buffer,
              dstV: nil,
              dstElementOffset: 0
            )
          }
        }
        return
      }

      let convAlloc = try device.lookupAllocation(for: convOut.buffer)
      let aAlloc = try device.lookupAllocation(for: rawA.buffer)
      let bAlloc = try device.lookupAllocation(for: rawB.buffer)
      let aLogAlloc = try device.lookupAllocation(for: aLog.buffer)
      let dtAlloc = try device.lookupAllocation(for: dtBias.buffer)
      let stateAlloc = try device.lookupAllocation(for: state.buffer)
      let outAlloc = try device.lookupAllocation(for: output.buffer)
      let snap0Alloc = try device.lookupAllocation(for: snapshotStates[0].buffer)
      let snap1Alloc =
        snapshotStates.count > 1
        ? try device.lookupAllocation(for: snapshotStates[1].buffer) : snap0Alloc
      let snap2Alloc =
        snapshotStates.count > 2
        ? try device.lookupAllocation(for: snapshotStates[2].buffer) : snap0Alloc

      struct DeltaNetPC {
        let seqLen: UInt32
        let numKHeads: UInt32
        let numVHeads: UInt32
        let headKDim: UInt32
        let headVDim: UInt32
        let qScale: Float
        let tiledKeyHeads: UInt32
        let rawAOffset: UInt32
        let rawBOffset: UInt32
        let convOffset: UInt32
        let outOffset: UInt32
      }
      let useVec4 =
        device.supportsWave32
        && headKDim == 128
        && headVDim.isMultiple(of: 32)
        && state.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
        && snapshotStates.allSatisfy { $0.byteOffset.isMultiple(of: 16) }
      let pipe = try pipelines.pipeline(
        named: useVec4 ? "gated_deltanet_step_vec4_snap" : "gated_deltanet_step_snap",
        bindingCount: 10,
        pushConstantSize: MemoryLayout<DeltaNetPC>.size
      )
      let pc = DeltaNetPC(
        seqLen: UInt32(seqLen),
        numKHeads: UInt32(numKHeads),
        numVHeads: UInt32(numVHeads),
        headKDim: UInt32(headKDim),
        headVDim: UInt32(headVDim),
        qScale: 1.0 / sqrtf(Float(headKDim)),
        tiledKeyHeads: tiledKeyHeads ? 1 : 0,
        rawAOffset: UInt32(rawA.byteOffset / 4),
        rawBOffset: UInt32(rawB.byteOffset / 4),
        convOffset: UInt32(convOut.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      var writeMask: UInt32 = (1 << 5) | (1 << 6) | (1 << 7)
      if snapshotStates.count > 1 { writeMask |= (1 << 8) }
      if snapshotStates.count > 2 { writeMask |= (1 << 9) }
      try pipe.dispatch(
        buffers: [
          convAlloc.buffer,
          aAlloc.buffer,
          bAlloc.buffer,
          aLogAlloc.buffer,
          dtAlloc.buffer,
          stateAlloc.buffer,
          outAlloc.buffer,
          snap0Alloc.buffer,
          snap1Alloc.buffer,
          snap2Alloc.buffer,
        ],
        pushConstants: pc,
        groupCountX: UInt32(numVHeads),
        groupCountY: UInt32((headVDim + 31) / 32),
        writeBindingMask: writeMask
      )
    }

    public var supportsStridedGatedDeltaNetConvStep: Bool {
      device.supportsWave32
    }

    public func tryGatedDeltaNetConvRecurrence(
      rawQKV: TensorView,
      qkvRowStride: Int,
      convWeight: TensorView,
      histIn: TensorView,
      histOut: TensorView,
      rawA: TensorView,
      rawARowStride: Int,
      rawB: TensorView,
      rawBRowStride: Int,
      aLog: TensorView,
      dtBias: TensorView,
      numKHeads: Int,
      numVHeads: Int,
      headKDim: Int,
      headVDim: Int,
      tiledKeyHeads: Bool,
      state: TensorView,
      output: TensorView
    ) throws -> Bool {
      try dispatchFusedGatedDeltaNetConvRecurrence(
        rawQKV: rawQKV,
        qkvRowStride: qkvRowStride,
        convWeight: convWeight,
        histIn: histIn,
        histOut: histOut,
        snapshotHistories: nil,
        rawA: rawA,
        rawARowStride: rawARowStride,
        rawB: rawB,
        rawBRowStride: rawBRowStride,
        aLog: aLog,
        dtBias: dtBias,
        numKHeads: numKHeads,
        numVHeads: numVHeads,
        headKDim: headKDim,
        headVDim: headVDim,
        tiledKeyHeads: tiledKeyHeads,
        state: state,
        snapshotStates: nil,
        output: output
      )
    }

    public func tryGatedDeltaNetConvRecurrenceWithSnapshots(
      rawQKV: TensorView,
      qkvRowStride: Int,
      convWeight: TensorView,
      histIn: TensorView,
      histOut: TensorView,
      snapshotHistories: [TensorView],
      rawA: TensorView,
      rawARowStride: Int,
      rawB: TensorView,
      rawBRowStride: Int,
      aLog: TensorView,
      dtBias: TensorView,
      numKHeads: Int,
      numVHeads: Int,
      headKDim: Int,
      headVDim: Int,
      tiledKeyHeads: Bool,
      state: TensorView,
      snapshotStates: [TensorView],
      output: TensorView
    ) throws -> Bool {
      try dispatchFusedGatedDeltaNetConvRecurrence(
        rawQKV: rawQKV,
        qkvRowStride: qkvRowStride,
        convWeight: convWeight,
        histIn: histIn,
        histOut: histOut,
        snapshotHistories: snapshotHistories,
        rawA: rawA,
        rawARowStride: rawARowStride,
        rawB: rawB,
        rawBRowStride: rawBRowStride,
        aLog: aLog,
        dtBias: dtBias,
        numKHeads: numKHeads,
        numVHeads: numVHeads,
        headKDim: headKDim,
        headVDim: headVDim,
        tiledKeyHeads: tiledKeyHeads,
        state: state,
        snapshotStates: snapshotStates,
        output: output
      )
    }

    private func dispatchFusedGatedDeltaNetConvRecurrence(
      rawQKV: TensorView,
      qkvRowStride: Int,
      convWeight: TensorView,
      histIn: TensorView,
      histOut: TensorView,
      snapshotHistories: [TensorView]?,
      rawA: TensorView,
      rawARowStride: Int,
      rawB: TensorView,
      rawBRowStride: Int,
      aLog: TensorView,
      dtBias: TensorView,
      numKHeads: Int,
      numVHeads: Int,
      headKDim: Int,
      headVDim: Int,
      tiledKeyHeads: Bool,
      state: TensorView,
      snapshotStates: [TensorView]?,
      output: TensorView
    ) throws -> Bool {
      guard device.supportsWave32 else { return false }
      let seqLen = rawQKV.shape.dimensions[0]
      if seqLen == 0 || numVHeads == 0 { return true }
      let captureSnapshots = (snapshotHistories != nil || snapshotStates != nil)
      let convDim = numKHeads * headKDim * 2 + numVHeads * headVDim
      guard (1...4).contains(seqLen),
        numKHeads > 0,
        numVHeads > 0,
        numVHeads.isMultiple(of: numKHeads),
        headKDim == 128,
        headVDim > 0,
        headVDim.isMultiple(of: 32),
        qkvRowStride >= convDim,
        rawARowStride >= numVHeads,
        rawBRowStride >= numVHeads,
        rawQKV.dtype == .float32,
        convWeight.dtype == .float32,
        histIn.dtype == .float32,
        histOut.dtype == .float32,
        rawA.dtype == .float32,
        rawB.dtype == .float32,
        aLog.dtype == .float32,
        dtBias.dtype == .float32,
        state.dtype == .float32,
        output.dtype == .float32,
        convWeight.shape.dimensions == [convDim, 4],
        histIn.shape.dimensions == [convDim, 3],
        histOut.shape.dimensions == [convDim, 3],
        histIn.buffer.id != histOut.buffer.id,
        rawQKV.byteOffset.isMultiple(of: 4),
        rawA.byteOffset.isMultiple(of: 4),
        rawB.byteOffset.isMultiple(of: 4),
        convWeight.byteOffset == 0,
        histIn.byteOffset == 0,
        histOut.byteOffset == 0,
        aLog.byteOffset == 0,
        dtBias.byteOffset == 0,
        state.byteOffset == 0,
        output.byteOffset.isMultiple(of: 16)
      else {
        return false
      }

      if captureSnapshots {
        guard (2...4).contains(seqLen),
          let snapHists = snapshotHistories,
          let snapStates = snapshotStates,
          snapHists.count == seqLen - 1,
          snapStates.count == seqLen - 1,
          snapHists.allSatisfy({
            $0.dtype == .float32 && $0.byteOffset == 0 && $0.shape.dimensions == [convDim, 3]
              && $0.buffer.id != histIn.buffer.id
          }),
          snapStates.allSatisfy({ $0.dtype == .float32 && $0.byteOffset == 0 })
        else {
          return false
        }
      }

      struct FusedDeltaNetConvPC {
        let seqLen: UInt32
        let numKHeads: UInt32
        let numVHeads: UInt32
        let headKDim: UInt32
        let headVDim: UInt32
        let qScale: Float
        let tiledKeyHeads: UInt32
        let rawAOffset: UInt32
        let rawBOffset: UInt32
        let qkvOffset: UInt32
        let outOffset: UInt32
        let qkvRowStride: UInt32
        let rawARowStride: UInt32
        let rawBRowStride: UInt32
      }
      let pc = FusedDeltaNetConvPC(
        seqLen: UInt32(seqLen),
        numKHeads: UInt32(numKHeads),
        numVHeads: UInt32(numVHeads),
        headKDim: UInt32(headKDim),
        headVDim: UInt32(headVDim),
        qScale: 1.0 / sqrtf(Float(headKDim)),
        tiledKeyHeads: tiledKeyHeads ? 1 : 0,
        rawAOffset: UInt32(rawA.byteOffset / 4),
        rawBOffset: UInt32(rawB.byteOffset / 4),
        qkvOffset: UInt32(rawQKV.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4),
        qkvRowStride: UInt32(qkvRowStride),
        rawARowStride: UInt32(rawARowStride),
        rawBRowStride: UInt32(rawBRowStride)
      )

      if captureSnapshots, let snapHists = snapshotHistories, let snapStates = snapshotStates {
        let s1StateDev = snapStates.count > 1 ? snapStates[1].buffer : snapStates[0].buffer
        let s2StateDev = snapStates.count > 2 ? snapStates[2].buffer : snapStates[0].buffer
        let s1HistDev = snapHists.count > 1 ? snapHists[1].buffer : snapHists[0].buffer
        let s2HistDev = snapHists.count > 2 ? snapHists[2].buffer : snapHists[0].buffer
        let (
          qkvBuf, aBuf, bBuf, aLogBuf, dtBuf, stateBuf, outBuf, wBuf,
          histInBuf, histOutBuf, s0State, s1State, s2State, s0Hist, s1Hist, s2Hist
        ) = try device.lookupBuffers16(
          rawQKV.buffer, rawA.buffer, rawB.buffer, aLog.buffer, dtBias.buffer,
          state.buffer, output.buffer, convWeight.buffer, histIn.buffer, histOut.buffer,
          snapStates[0].buffer, s1StateDev, s2StateDev,
          snapHists[0].buffer, s1HistDev, s2HistDev
        )

        let pipe = try pipelines.pipeline(
          named: "gated_deltanet_conv_step_vec4_snap",
          bindingCount: 16,
          pushConstantSize: MemoryLayout<FusedDeltaNetConvPC>.size
        )
        var writeMask: UInt32 = (1 << 5) | (1 << 6) | (1 << 9) | (1 << 10) | (1 << 13)
        if snapStates.count > 1 { writeMask |= (1 << 11) | (1 << 14) }
        if snapStates.count > 2 { writeMask |= (1 << 12) | (1 << 15) }
        try pipe.dispatch16(
          qkvBuf, aBuf, bBuf, aLogBuf, dtBuf, stateBuf, outBuf, wBuf, histInBuf, histOutBuf,
          s0State, s1State, s2State, s0Hist, s1Hist, s2Hist,
          pushConstants: pc,
          groupCountX: UInt32(numVHeads),
          groupCountY: UInt32((headVDim + 31) / 32),
          writeBindingMask: writeMask
        )
      } else {
        let (
          qkvBuf, aBuf, bBuf, aLogBuf, dtBuf, stateBuf, outBuf, wBuf, histInBuf, histOutBuf
        ) = try device.lookupBuffers(
          rawQKV.buffer, rawA.buffer, rawB.buffer, aLog.buffer, dtBias.buffer,
          state.buffer, output.buffer, convWeight.buffer, histIn.buffer, histOut.buffer
        )
        let pipe = try pipelines.pipeline(
          named: "gated_deltanet_conv_step_vec4",
          bindingCount: 10,
          pushConstantSize: MemoryLayout<FusedDeltaNetConvPC>.size
        )
        try pipe.dispatch10(
          qkvBuf, aBuf, bBuf, aLogBuf, dtBuf, stateBuf, outBuf, wBuf, histInBuf, histOutBuf,
          pushConstants: pc,
          groupCountX: UInt32(numVHeads),
          groupCountY: UInt32((headVDim + 31) / 32),
          writeBindingMask: (1 << 5) | (1 << 6) | (1 << 9)
        )
      }
      return true
    }

    public func elementwiseScale(input: TensorView, scale: Float, output: TensorView) throws {
      try dispatchUnary(
        input: input,
        output: output,
        op: 2,
        scale: scale,
        name: "elementwiseScale"
      )
    }

    public func elementwiseAddScaled(
      lhs: TensorView,
      rhs: TensorView,
      scale: Float,
      output: TensorView
    ) throws {
      try dispatchBinary(
        lhs: lhs,
        rhs: rhs,
        output: output,
        op: 3,
        alpha: scale,
        name: "elementwiseAddScaled"
      )
    }

    public func causalConv1DSiLU(
      input: TensorView,
      weight: TensorView,
      history: TensorView,
      kernelSize: Int,
      updateHistory: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "causalConv1DSiLU.input")
      try requireFloat32(weight, operation: "causalConv1DSiLU.weight")
      try requireFloat32(history, operation: "causalConv1DSiLU.history")
      try requireFloat32(output, operation: "causalConv1DSiLU.output")
      let seqLen = input.shape.dimensions[0]
      let convDim = input.shape.dimensions[1]
      let histLen = max(0, kernelSize - 1)
      if seqLen == 0 || convDim == 0 { return }
      guard histLen <= 16 else {
        throw VulkanError.invalidDispatch(
          reason: "causalConv1DSiLU histLen \(histLen) exceeds register limit 16."
        )
      }

      let (xBuf, wBuf, hBuf, yBuf) = try device.lookupBuffers(
        input.buffer, weight.buffer, history.buffer, output.buffer)

      struct Conv1DPC {
        let seqLen: UInt32
        let convDim: UInt32
        let kernelSize: UInt32
        let histLen: UInt32
        let updateHistory: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let useTiledVec4 =
        kernelSize == 4
        && histLen == 3
        && seqLen >= 16
        && convDim.isMultiple(of: 4)
        && input.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
        && weight.byteOffset == 0
        && history.byteOffset == 0
      let pipeName = useTiledVec4 ? "causal_conv1d_silu_tiled_vec4" : "causal_conv1d_silu"
      let pipe = try pipelines.pipeline(
        named: pipeName,
        bindingCount: 4,
        pushConstantSize: MemoryLayout<Conv1DPC>.size
      )
      let pc = Conv1DPC(
        seqLen: UInt32(seqLen),
        convDim: UInt32(convDim),
        kernelSize: UInt32(kernelSize),
        histLen: UInt32(histLen),
        updateHistory: updateHistory ? 1 : 0,
        xOffset: UInt32(input.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let gx = useTiledVec4 ? UInt32(((convDim / 4) + 63) / 64) : UInt32((convDim + 255) / 256)
      let gy = useTiledVec4 ? UInt32((seqLen + 15) / 16) : 1
      try pipe.dispatch4(
        xBuf, wBuf, hBuf, yBuf,
        pushConstants: pc,
        groupCountX: gx,
        groupCountY: gy,
        writeBindingMask: updateHistory ? ((1 << 2) | (1 << 3)) : (1 << 3),
        timingLabel: device.isGPUTimingEnabled
          ? "\(pipeName)[\(seqLen)x\(convDim)]" : nil
      )
    }

    public func causalConv1DSiLUWithSnapshots(
      input: TensorView,
      weight: TensorView,
      history: TensorView,
      snapshotHistories: [TensorView],
      kernelSize: Int,
      updateHistory: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "causalConv1DSiLUWithSnapshots.input")
      try requireFloat32(weight, operation: "causalConv1DSiLUWithSnapshots.weight")
      try requireFloat32(history, operation: "causalConv1DSiLUWithSnapshots.history")
      try requireFloat32(output, operation: "causalConv1DSiLUWithSnapshots.output")
      let seqLen = input.shape.dimensions[0]
      let convDim = input.shape.dimensions[1]
      let histLen = max(0, kernelSize - 1)
      if seqLen == 0 || convDim == 0 { return }

      // MTP 検証バッチ（seqLen = 2..4）では 1 ディスパッチで全ステップの畳み込みと
      // 中間 convHistory スナップショット書き出しを完結させ、層あたり最大 6 ディスパッチとバリアを削減する。
      guard (2...4).contains(seqLen),
        updateHistory,
        snapshotHistories.count == seqLen - 1,
        histLen > 0,
        histLen <= 16
      else {
        let rowShape = try TensorShape([1, convDim])
        let rowBytes = convDim * 4
        for t in 0..<seqLen {
          let stepIn = try TensorView(
            buffer: input.buffer, shape: rowShape, dtype: .float32,
            byteOffset: input.byteOffset + t * rowBytes)
          let stepOut = try TensorView(
            buffer: output.buffer, shape: rowShape, dtype: .float32,
            byteOffset: output.byteOffset + t * rowBytes)
          try causalConv1DSiLU(
            input: stepIn,
            weight: weight,
            history: history,
            kernelSize: kernelSize,
            updateHistory: updateHistory,
            output: stepOut
          )
          if updateHistory && t < snapshotHistories.count {
            try copyTensorSlice(
              srcK: history,
              srcV: nil,
              dstK: snapshotHistories[t].buffer,
              dstV: nil,
              dstElementOffset: 0
            )
          }
        }
        return
      }

      let xAlloc = try device.lookupAllocation(for: input.buffer)
      let wAlloc = try device.lookupAllocation(for: weight.buffer)
      let hAlloc = try device.lookupAllocation(for: history.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)
      let s0Alloc = try device.lookupAllocation(for: snapshotHistories[0].buffer)
      let s1Alloc =
        snapshotHistories.count > 1
        ? try device.lookupAllocation(for: snapshotHistories[1].buffer) : s0Alloc
      let s2Alloc =
        snapshotHistories.count > 2
        ? try device.lookupAllocation(for: snapshotHistories[2].buffer) : s0Alloc

      struct Conv1DSnapPC {
        let seqLen: UInt32
        let convDim: UInt32
        let kernelSize: UInt32
        let histLen: UInt32
        let updateHistory: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "causal_conv1d_silu_snap",
        bindingCount: 7,
        pushConstantSize: MemoryLayout<Conv1DSnapPC>.size
      )
      var writeMask: UInt32 = (1 << 2) | (1 << 3) | (1 << 4)
      if snapshotHistories.count > 1 { writeMask |= (1 << 5) }
      if snapshotHistories.count > 2 { writeMask |= (1 << 6) }
      try pipe.dispatch(
        buffers: [
          xAlloc.buffer,
          wAlloc.buffer,
          hAlloc.buffer,
          yAlloc.buffer,
          s0Alloc.buffer,
          s1Alloc.buffer,
          s2Alloc.buffer,
        ],
        pushConstants: Conv1DSnapPC(
          seqLen: UInt32(seqLen),
          convDim: UInt32(convDim),
          kernelSize: UInt32(kernelSize),
          histLen: UInt32(histLen),
          updateHistory: 1,
          xOffset: UInt32(input.byteOffset / 4),
          yOffset: UInt32(output.byteOffset / 4)
        ),
        groupCountX: UInt32((convDim + 255) / 256),
        writeBindingMask: writeMask
      )
    }

    public func splitQGate(
      qGate: TensorView,
      headDim: Int,
      qOut: TensorView,
      gateOut: TensorView
    ) throws {
      try requireFloat32(qGate, operation: "splitQGate.qGate")
      try requireFloat32(qOut, operation: "splitQGate.qOut")
      try requireFloat32(gateOut, operation: "splitQGate.gateOut")
      let totalElements = qOut.shape.elementCount
      if totalElements == 0 { return }

      let (srcBuf, qBuf, gBuf) = try device.lookupBuffers(
        qGate.buffer, qOut.buffer, gateOut.buffer
      )

      struct SplitPC {
        let totalElements: UInt32
        let headDim: UInt32
      }
      let useVec4 =
        headDim.isMultiple(of: 4)
        && totalElements.isMultiple(of: 4)
        && qGate.byteOffset == 0
        && qOut.byteOffset == 0
        && gateOut.byteOffset == 0
      let pipeName = useVec4 ? "split_q_gate_vec4" : "split_q_gate"
      let pipe = try pipelines.pipeline(
        named: pipeName,
        bindingCount: 3,
        pushConstantSize: MemoryLayout<SplitPC>.size
      )
      let workElems = useVec4 ? (totalElements / 4) : totalElements
      let workHeadDim = useVec4 ? (headDim / 4) : headDim
      let pc = SplitPC(
        totalElements: UInt32(workElems),
        headDim: UInt32(workHeadDim)
      )
      try pipe.dispatch3(
        srcBuf,
        qBuf,
        gBuf,
        pushConstants: pc,
        groupCountX: UInt32((workElems + 255) / 256),
        writeBindingMask: (1 << 1) | (1 << 2)
      )
    }

    public func copyTensorSlice(
      srcK: TensorView,
      srcV: TensorView?,
      dstK: DeviceBuffer,
      dstV: DeviceBuffer?,
      dstElementOffset: Int,
      dstDType: DType
    ) throws {
      let mode: UInt32
      let dispatchCount: Int
      let pcDstOffset: UInt32
      let pcSrcKOffset: UInt32
      let pcSrcVOffset: UInt32
      let elemCount = srcK.shape.elementCount
      if elemCount == 0 { return }

      switch (srcK.dtype, dstDType) {
      case (.float32, .float32):
        mode = 0
        dispatchCount = elemCount
        pcDstOffset = UInt32(dstElementOffset)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      case (.float32, .float16):
        guard elemCount % 2 == 0, dstElementOffset % 2 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice FP32->FP16 requires even element count and offset (count=\(elemCount), dstOffset=\(dstElementOffset))."
          )
        }
        mode = 1
        dispatchCount = elemCount / 2
        pcDstOffset = UInt32(dstElementOffset / 2)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      case (.float16, .float16):
        guard elemCount % 2 == 0, dstElementOffset % 2 == 0, srcK.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice FP16->FP16 requires even element count/offset and 4-byte aligned srcOffset."
          )
        }
        mode = 2
        dispatchCount = elemCount / 2
        pcDstOffset = UInt32(dstElementOffset / 2)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      case (.float32, .int8):
        let headDim = srcK.shape.dimensions[srcK.shape.rank - 1]
        guard headDim > 0, headDim.isMultiple(of: 32), dstElementOffset.isMultiple(of: headDim),
          srcK.byteOffset.isMultiple(of: 4), (srcV?.byteOffset ?? 0).isMultiple(of: 4)
        else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice FP32->Q8_0 requires headDim % 32 == 0, dstElementOffset % headDim == 0, and 4B-aligned offsets."
          )
        }
        let numHeadRows = elemCount / headDim
        let numBlocks = headDim >> 5
        let scaleWords = (numBlocks + 1) >> 1
        let kSrcAlloc = try device.lookupAllocation(for: srcK.buffer)
        let kDstAlloc = try device.lookupAllocation(for: dstK)
        let copyBoth = (srcV != nil && dstV != nil)
        let vSrcBuf: VkBuffer
        let vDstBuf: VkBuffer
        if let srcV, let dstV {
          guard srcV.dtype == .float32 else {
            throw BackendError.unsupportedDType(
              operation: "copyTensorSlice.srcV", dtype: srcV.dtype)
          }
          vSrcBuf = try device.lookupAllocation(for: srcV.buffer).buffer
          vDstBuf = try device.lookupAllocation(for: dstV).buffer
        } else {
          vSrcBuf = kSrcAlloc.buffer
          vDstBuf = kDstAlloc.buffer
        }
        struct CopyQ8PC {
          let numHeadRows: UInt32
          let headDim: UInt32
          let dstHeadRowBase: UInt32
          let copyBoth: UInt32
          let srcKOffset: UInt32
          let srcVOffset: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "kv_cache_append_q8",
          bindingCount: 4,
          pushConstantSize: MemoryLayout<CopyQ8PC>.size
        )
        try pipe.dispatch4(
          kSrcAlloc.buffer,
          vSrcBuf,
          kDstAlloc.buffer,
          vDstBuf,
          pushConstants: CopyQ8PC(
            numHeadRows: UInt32(numHeadRows),
            headDim: UInt32(headDim),
            dstHeadRowBase: UInt32(dstElementOffset / headDim),
            copyBoth: copyBoth ? 1 : 0,
            srcKOffset: UInt32(srcK.byteOffset / 4),
            srcVOffset: UInt32((srcV?.byteOffset ?? 0) / 4)
          ),
          groupCountX: UInt32(scaleWords),
          groupCountY: UInt32(numHeadRows),
          groupCountZ: UInt32(copyBoth ? 2 : 1),
          writeBindingMask: copyBoth ? ((1 << 2) | (1 << 3)) : (1 << 2)
        )
        return
      case (.int8, .int8):
        let headDim = srcK.shape.dimensions[srcK.shape.rank - 1]
        guard headDim > 0, headDim.isMultiple(of: 32), dstElementOffset.isMultiple(of: headDim),
          srcK.byteOffset.isMultiple(of: 4), (srcV?.byteOffset ?? 0).isMultiple(of: 4)
        else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice Q8_0->Q8_0 requires headDim % 32 == 0, dstElementOffset % headDim == 0, and 4B-aligned offsets."
          )
        }
        let numHeadRows = elemCount / headDim
        let rowU32 = Q8KVBlockLayout.headRowU32Count(headDim: headDim)
        mode = 0
        dispatchCount = numHeadRows * rowU32
        pcDstOffset = UInt32((dstElementOffset / headDim) * rowU32)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      default:
        throw BackendError.unsupportedDType(operation: "copyTensorSlice", dtype: dstDType)
      }

      let kSrcAlloc = try device.lookupAllocation(for: srcK.buffer)
      let kDstAlloc = try device.lookupAllocation(for: dstK)
      let copyBoth: Bool = (srcV != nil && dstV != nil)
      let vSrcBuf: VkBuffer
      let vDstBuf: VkBuffer
      if let srcV, let dstV {
        guard srcV.dtype == srcK.dtype else {
          throw BackendError.unsupportedDType(operation: "copyTensorSlice.srcV", dtype: srcV.dtype)
        }
        vSrcBuf = try device.lookupAllocation(for: srcV.buffer).buffer
        vDstBuf = try device.lookupAllocation(for: dstV).buffer
      } else {
        vSrcBuf = kSrcAlloc.buffer
        vDstBuf = kDstAlloc.buffer
      }

      struct CopyPC {
        let count: UInt32
        let dstOffset: UInt32
        let copyBoth: UInt32
        let srcKOffset: UInt32
        let srcVOffset: UInt32
        let mode: UInt32
      }
      let useVec4Copy =
        (mode == 0 || mode == 2)
        && (dispatchCount & 3) == 0
        && (pcDstOffset & 3) == 0
        && (pcSrcKOffset & 3) == 0
        && (!copyBoth || (pcSrcVOffset & 3) == 0)
      let finalCount = useVec4Copy ? (dispatchCount >> 2) : dispatchCount
      let pipe = try pipelines.pipeline(
        named: useVec4Copy ? "kv_cache_append_vec4" : "kv_cache_append",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<CopyPC>.size
      )
      let pc = CopyPC(
        count: UInt32(finalCount),
        dstOffset: useVec4Copy ? (pcDstOffset >> 2) : pcDstOffset,
        copyBoth: copyBoth ? 1 : 0,
        srcKOffset: useVec4Copy ? (pcSrcKOffset >> 2) : pcSrcKOffset,
        srcVOffset: useVec4Copy ? (pcSrcVOffset >> 2) : pcSrcVOffset,
        mode: mode
      )
      try pipe.dispatch(
        buffers: [kSrcAlloc.buffer, vSrcBuf, kDstAlloc.buffer, vDstBuf],
        pushConstants: pc,
        groupCountX: UInt32((finalCount + 255) / 256),
        writeBindingMask: copyBoth ? ((1 << 2) | (1 << 3)) : (1 << 2)
      )
    }

    public func gatherRows(
      src: TensorView,
      rowIndices: [UInt32],
      dst: TensorView
    ) throws {
      try requireFloat32(src, operation: "gatherRows.src")
      try requireFloat32(dst, operation: "gatherRows.dst")
      let numRows = rowIndices.count
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let idxBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(idxBuf) }
      try rowIndices.withUnsafeBytes { try upload($0, to: idxBuf, offset: 0) }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let idxAlloc = try device.lookupAllocation(for: idxBuf)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 0)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, idxAlloc.buffer, srcAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func scatterAddWeightedRows(
      src: TensorView,
      rowIndices: [UInt32],
      weights: [Float],
      dst: TensorView
    ) throws {
      try requireFloat32(src, operation: "scatterAddWeightedRows.src")
      try requireFloat32(dst, operation: "scatterAddWeightedRows.dst")
      let numRows = rowIndices.count
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let idxBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(idxBuf) }
      try rowIndices.withUnsafeBytes { try upload($0, to: idxBuf, offset: 0) }

      let weightBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(weightBuf) }
      try weights.withUnsafeBytes { try upload($0, to: weightBuf, offset: 0) }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let idxAlloc = try device.lookupAllocation(for: idxBuf)
      let wAlloc = try device.lookupAllocation(for: weightBuf)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 1)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, idxAlloc.buffer, wAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func scaleRows(
      src: TensorView,
      rowWeights: [Float],
      dst: TensorView
    ) throws {
      try requireFloat32(src, operation: "scaleRows.src")
      try requireFloat32(dst, operation: "scaleRows.dst")
      let numRows = rowWeights.count
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let weightBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(weightBuf) }
      try rowWeights.withUnsafeBytes { try upload($0, to: weightBuf, offset: 0) }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let wAlloc = try device.lookupAllocation(for: weightBuf)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 2)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, srcAlloc.buffer, wAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func scaleRows(
      src: TensorView,
      rowWeights: TensorView,
      dst: TensorView
    ) throws {
      try requireMatchingFloat32(src, dst, operation: "scaleRows.tensor")
      try requireFloat32(rowWeights, operation: "scaleRows.weights")
      let numRows = src.shape.dimensions[0]
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let (srcBuf, wBuf, dstBuf) = try device.lookupBuffers(
        src.buffer, rowWeights.buffer, dst.buffer
      )
      if rowWidth.isMultiple(of: 4),
        src.byteOffset.isMultiple(of: 16),
        dst.byteOffset.isMultiple(of: 16),
        rowWeights.byteOffset.isMultiple(of: 4)
      {
        struct GatherScatterVec4PC {
          let numRows: UInt32
          let rowWidth4: UInt32
          let srcOffset4: UInt32
          let wOffset: UInt32
          let dstOffset4: UInt32
          let op: UInt32
        }
        let rowWidth4 = rowWidth / 4
        let pipe = try pipelines.pipeline(
          named: "gather_scatter_rows_vec4",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<GatherScatterVec4PC>.size
        )
        try pipe.dispatch3(
          srcBuf,
          wBuf,
          dstBuf,
          pushConstants: GatherScatterVec4PC(
            numRows: UInt32(numRows),
            rowWidth4: UInt32(rowWidth4),
            srcOffset4: UInt32(src.byteOffset / 16),
            wOffset: UInt32(rowWeights.byteOffset / 4),
            dstOffset4: UInt32(dst.byteOffset / 16),
            op: 0
          ),
          groupCountX: UInt32((rowWidth4 + 255) / 256),
          groupCountY: UInt32(numRows),
          writeBindingMask: (1 << 2)
        )
        return
      }

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 2)
      try pipe.dispatch(
        buffers: [srcBuf, srcBuf, wBuf, dstBuf],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func sigmoidScaleRows(
      src: TensorView,
      rowLogits: TensorView,
      dst: TensorView
    ) throws {
      try requireMatchingFloat32(src, dst, operation: "sigmoidScaleRows.tensor")
      try requireFloat32(rowLogits, operation: "sigmoidScaleRows.logits")
      let numRows = src.shape.dimensions[0]
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let (srcBuf, wBuf, dstBuf) = try device.lookupBuffers(
        src.buffer, rowLogits.buffer, dst.buffer
      )
      if rowWidth.isMultiple(of: 4),
        src.byteOffset.isMultiple(of: 16),
        dst.byteOffset.isMultiple(of: 16),
        rowLogits.byteOffset.isMultiple(of: 4)
      {
        struct GatherScatterVec4PC {
          let numRows: UInt32
          let rowWidth4: UInt32
          let srcOffset4: UInt32
          let wOffset: UInt32
          let dstOffset4: UInt32
          let op: UInt32
        }
        let rowWidth4 = rowWidth / 4
        let pipe = try pipelines.pipeline(
          named: "gather_scatter_rows_vec4",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<GatherScatterVec4PC>.size
        )
        try pipe.dispatch3(
          srcBuf,
          wBuf,
          dstBuf,
          pushConstants: GatherScatterVec4PC(
            numRows: UInt32(numRows),
            rowWidth4: UInt32(rowWidth4),
            srcOffset4: UInt32(src.byteOffset / 16),
            wOffset: UInt32(rowLogits.byteOffset / 4),
            dstOffset4: UInt32(dst.byteOffset / 16),
            op: 1
          ),
          groupCountX: UInt32((rowWidth4 + 255) / 256),
          groupCountY: UInt32(numRows),
          writeBindingMask: (1 << 2)
        )
        return
      }

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 3)
      try pipe.dispatch(
        buffers: [srcBuf, srcBuf, wBuf, dstBuf],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func rmsNormSiLUMul(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      eps: Float,
      weightOffset: Float,
      output: TensorView
    ) throws {
      try dispatchGDNRMSNormGateMul(
        input: input,
        weight: weight,
        gate: gate,
        gateHeadsPerToken: 0,
        gateTokenStride: 0,
        eps: eps,
        weightOffset: weightOffset,
        useSigmoid: false,
        output: output
      )
    }

    public func rmsNormSiLUMul(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      gateHeadsPerToken: Int,
      gateTokenStride: Int,
      eps: Float,
      weightOffset: Float,
      output: TensorView
    ) throws {
      try dispatchGDNRMSNormGateMul(
        input: input,
        weight: weight,
        gate: gate,
        gateHeadsPerToken: gateHeadsPerToken,
        gateTokenStride: gateTokenStride,
        eps: eps,
        weightOffset: weightOffset,
        useSigmoid: false,
        output: output
      )
    }

    public func rmsNormSigmoidMul(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      eps: Float,
      weightOffset: Float,
      output: TensorView
    ) throws {
      try dispatchGDNRMSNormGateMul(
        input: input,
        weight: weight,
        gate: gate,
        gateHeadsPerToken: 0,
        gateTokenStride: 0,
        eps: eps,
        weightOffset: weightOffset,
        useSigmoid: true,
        output: output
      )
    }

    public func rmsNormSigmoidMul(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      gateHeadsPerToken: Int,
      gateTokenStride: Int,
      eps: Float,
      weightOffset: Float,
      output: TensorView
    ) throws {
      try dispatchGDNRMSNormGateMul(
        input: input,
        weight: weight,
        gate: gate,
        gateHeadsPerToken: gateHeadsPerToken,
        gateTokenStride: gateTokenStride,
        eps: eps,
        weightOffset: weightOffset,
        useSigmoid: true,
        output: output
      )
    }

    private func dispatchGDNRMSNormGateMul(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      gateHeadsPerToken: Int,
      gateTokenStride: Int,
      eps: Float,
      weightOffset: Float,
      useSigmoid: Bool,
      output: TensorView
    ) throws {
      try requireMatchingFloat32(input, output, operation: "rmsNormSiLUMul")
      try requireMatchingFloat32(input, gate, operation: "rmsNormSiLUMul.gate")
      guard !input.shape.dimensions.isEmpty else { return }
      let rowWidth = input.shape.dimensions[input.shape.rank - 1]
      let numRows = input.shape.elementCount / max(rowWidth, 1)
      if numRows == 0 || rowWidth == 0 { return }

      let wDtypeMode: UInt32
      switch weight.dtype {
      case .float32: wDtypeMode = 0
      case .bfloat16: wDtypeMode = 1
      case .float16: wDtypeMode = 2
      default:
        throw BackendError.unsupportedDType(operation: "rmsNormSiLUMul.weight", dtype: weight.dtype)
      }

      let (xBuf, wBuf, zBuf, yBuf) = try device.lookupBuffers(
        input.buffer, weight.buffer, gate.buffer, output.buffer)

      struct GDNNormSiLUPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let xOffset: UInt32
        let wByteOffset: UInt32
        let zOffset: UInt32
        let yOffset: UInt32
        let wDtypeMode: UInt32
        let eps: Float
        let weightOffset: Float
        let gateMode: UInt32
        let zHeadsPerToken: UInt32
        let zTokenStride: UInt32
      }
      let useVec4Warp =
        device.supportsWave32
        && rowWidth == 128
        && input.byteOffset.isMultiple(of: 16)
        && gate.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
        && (gateHeadsPerToken == 0 || gateTokenStride.isMultiple(of: 4))
      let pipe = try pipelines.pipeline(
        named: useVec4Warp ? "gdn_rmsnorm_silu_mul_vec4" : "gdn_rmsnorm_silu_mul",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GDNNormSiLUPC>.size
      )
      let pc = GDNNormSiLUPC(
        numRows: UInt32(numRows),
        rowWidth: UInt32(rowWidth),
        xOffset: UInt32(input.byteOffset / 4),
        wByteOffset: UInt32(weight.byteOffset),
        zOffset: UInt32(gate.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4),
        wDtypeMode: wDtypeMode,
        eps: eps,
        weightOffset: weightOffset,
        gateMode: useSigmoid ? 1 : 0,
        zHeadsPerToken: UInt32(gateHeadsPerToken),
        zTokenStride: UInt32(gateTokenStride)
      )
      try pipe.dispatch4(
        xBuf, wBuf, zBuf, yBuf,
        pushConstants: pc,
        groupCountX: UInt32(useVec4Warp ? ((numRows + 7) / 8) : numRows),
        writeBindingMask: (1 << 3)
      )
    }

    // GatedDeltaNet の RMSNorm(core) * gate(z) から直接 Q8_1 を出力して次段 dp4a outProj へ直結し、
    // 毎層の FP32 gatedView 往復・quantize_q8_1 ディスパッチ・バリアを完全撤廃する。
    public func tryRMSNormSiLUMulLinear(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      eps: Float,
      weightOffset: Float,
      useSigmoid: Bool,
      outProj: MatrixWeightView,
      output: TensorView
    ) throws -> Bool {
      try tryRMSNormSiLUMulLinear(
        input: input,
        weight: weight,
        gate: gate,
        gateHeadsPerToken: 0,
        gateTokenStride: 0,
        eps: eps,
        weightOffset: weightOffset,
        useSigmoid: useSigmoid,
        outProj: outProj,
        output: output
      )
    }

    public func tryRMSNormSiLUMulLinear(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      gateHeadsPerToken: Int,
      gateTokenStride: Int,
      eps: Float,
      weightOffset: Float,
      useSigmoid: Bool,
      outProj: MatrixWeightView,
      output: TensorView
    ) throws -> Bool {
      guard device.supportsWave32,
        device.integerDotProduct4x8Enabled,
        input.dtype == .float32,
        gate.dtype == .float32,
        output.dtype == .float32,
        input.shape == gate.shape,
        input.shape.rank >= 2,
        output.shape.rank == 2
      else {
        return false
      }
      let seqLen = output.shape.dimensions[0]
      let rowWidth = input.shape.dimensions[input.shape.rank - 1]
      let totalElems = input.shape.elementCount
      guard (1...4).contains(seqLen),
        rowWidth >= 64,
        rowWidth.isMultiple(of: 64),
        totalElems == seqLen * outProj.inFeatures,
        outProj.inFeatures.isMultiple(of: rowWidth),
        output.shape.dimensions[1] == outProj.outFeatures
      else {
        return false
      }
      let kernel = try dispatcher.selectLinearKernel(
        rows: seqLen,
        outFeatures: outProj.outFeatures,
        inFeatures: outProj.inFeatures,
        format: outProj.quantFormat,
        byteOffset: outProj.byteOffset
      )
      guard
        dp4aLinearKernelName(
          for: kernel,
          rows: seqLen,
          outFeatures: outProj.outFeatures,
          inFeatures: outProj.inFeatures,
          byteOffset: outProj.byteOffset,
          expertStride: 0,
          isIndirect: false
        ) != nil
      else {
        return false
      }

      let wDtypeMode: UInt32
      switch weight.dtype {
      case .float32: wDtypeMode = 0
      case .bfloat16: wDtypeMode = 1
      case .float16: wDtypeMode = 2
      default:
        return false
      }

      let numRows = totalElems / rowWidth
      let qBytes = seqLen * (outProj.inFeatures / 32) * 40
      let qBuf = try device.allocateBuffer(bytes: qBytes, usage: .storage)
      defer { device.releaseBuffer(qBuf) }

      let (xVk, wVk, zVk, qVk) = try device.lookupBuffers(
        input.buffer, weight.buffer, gate.buffer, qBuf)
      struct GDNNormSiLUPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let xOffset: UInt32
        let wByteOffset: UInt32
        let zOffset: UInt32
        let yOffset: UInt32
        let wDtypeMode: UInt32
        let eps: Float
        let weightOffset: Float
        let gateMode: UInt32
        let zHeadsPerToken: UInt32
        let zTokenStride: UInt32
      }
      let useVec4Warp =
        rowWidth == 128
        && input.byteOffset.isMultiple(of: 16)
        && gate.byteOffset.isMultiple(of: 16)
        && (gateHeadsPerToken == 0 || gateTokenStride.isMultiple(of: 4))
      let pipe = try pipelines.pipeline(
        named: useVec4Warp ? "gdn_rmsnorm_silu_mul_vec4_q81" : "gdn_rmsnorm_silu_mul_q81",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GDNNormSiLUPC>.size
      )
      let pc = GDNNormSiLUPC(
        numRows: UInt32(numRows),
        rowWidth: UInt32(rowWidth),
        xOffset: UInt32(input.byteOffset / 4),
        wByteOffset: UInt32(weight.byteOffset),
        zOffset: UInt32(gate.byteOffset / 4),
        yOffset: 0,
        wDtypeMode: wDtypeMode,
        eps: eps,
        weightOffset: weightOffset,
        gateMode: useSigmoid ? 1 : 0,
        zHeadsPerToken: UInt32(gateHeadsPerToken),
        zTokenStride: UInt32(gateTokenStride)
      )
      try pipe.dispatch4(
        xVk,
        wVk,
        zVk,
        qVk,
        pushConstants: pc,
        groupCountX: UInt32(useVec4Warp ? ((numRows + 7) / 8) : numRows),
        writeBindingMask: (1 << 3)
      )
      return try tryLinearPreQuantizedQ81(
        qBuf: qBuf,
        rows: seqLen,
        weight: outProj,
        output: output
      )
    }

    public func moeRouterTopK(
      logits: TensorView,
      topK: Int,
      normalizeWeights: Bool
    ) throws -> (indices: [Int], weights: [Float]) {
      try requireFloat32(logits, operation: "moeRouterTopK")
      let numExperts = logits.shape.dimensions[logits.shape.rank - 1]
      let seqLen = logits.shape.elementCount / max(numExperts, 1)
      let k = min(topK, min(numExperts, 16))
      guard seqLen > 0, k > 0 else { return ([], []) }

      let packedCount = seqLen * 2 * k
      let outBuf = try allocate(bytes: packedCount * MemoryLayout<UInt32>.stride, usage: .storage)
      defer { release(outBuf) }

      try moeRouterTopKDevice(
        logits: logits, topK: k, normalizeWeights: normalizeWeights, outPacked: outBuf)

      var packed = [UInt32](repeating: 0, count: packedCount)
      try packed.withUnsafeMutableBytes { dst in
        try download(from: outBuf, offset: 0, into: dst)
      }

      var indices = [Int](repeating: 0, count: seqLen * k)
      var weights = [Float](repeating: 0, count: seqLen * k)
      for row in 0..<seqLen {
        let srcBase = row * 2 * k
        let dstBase = row * k
        for j in 0..<k {
          indices[dstBase + j] = Int(packed[srcBase + j])
          weights[dstBase + j] = Float(bitPattern: packed[srcBase + k + j])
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
      try requireFloat32(logits, operation: "moeRouterTopKAndHidden.logits")
      try requireFloat32(hiddenStates, operation: "moeRouterTopKAndHidden.hidden")
      let numExperts = logits.shape.dimensions[logits.shape.rank - 1]
      let seqLen = logits.shape.elementCount / max(numExperts, 1)
      let k = min(topK, min(numExperts, 16))
      guard seqLen > 0, k > 0 else { return ([], [], []) }

      let packedCount = seqLen * 2 * k
      let outBuf = try allocate(bytes: packedCount * MemoryLayout<UInt32>.stride, usage: .storage)
      defer { release(outBuf) }

      try moeRouterTopKDevice(
        logits: logits, topK: k, normalizeWeights: normalizeWeights, outPacked: outBuf)

      var packed = [UInt32](repeating: 0, count: packedCount)
      var hidden = [Float](repeating: 0, count: hiddenStates.shape.elementCount)
      try packed.withUnsafeMutableBytes { packedDst in
        try hidden.withUnsafeMutableBytes { hiddenDst in
          try device.downloadPair(
            firstBuffer: outBuf,
            firstOffset: 0,
            firstDest: packedDst,
            secondBuffer: hiddenStates.buffer,
            secondOffset: hiddenStates.byteOffset,
            secondDest: hiddenDst
          )
        }
      }

      var indices = [Int](repeating: 0, count: seqLen * k)
      var weights = [Float](repeating: 0, count: seqLen * k)
      for row in 0..<seqLen {
        let srcBase = row * 2 * k
        let dstBase = row * k
        for j in 0..<k {
          indices[dstBase + j] = Int(packed[srcBase + j])
          weights[dstBase + j] = Float(bitPattern: packed[srcBase + k + j])
        }
      }
      return (indices, weights, hidden)
    }

    public func concatMTPEmbedHidden(
      normEmbed: TensorView,
      normHidden: TensorView,
      hcCount: Int,
      embedFirst: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(normEmbed, operation: "concatMTPEmbedHidden.embed")
      try requireFloat32(normHidden, operation: "concatMTPEmbedHidden.hidden")
      try requireFloat32(output, operation: "concatMTPEmbedHidden.output")
      let seqLen = normEmbed.shape.dimensions[0]
      let hiddenSize = normEmbed.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return }

      let eAlloc = try device.lookupAllocation(for: normEmbed.buffer)
      let hAlloc = try device.lookupAllocation(for: normHidden.buffer)
      let oAlloc = try device.lookupAllocation(for: output.buffer)

      struct ConcatEHPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let embedFirst: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "mtp_concat_eh",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<ConcatEHPC>.size
      )
      let pc = ConcatEHPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        embedFirst: embedFirst ? 1 : 0
      )
      try pipe.dispatch(
        buffers: [eAlloc.buffer, hAlloc.buffer, oAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((hiddenSize + 255) / 256),
        groupCountY: UInt32(seqLen * hcCount),
        writeBindingMask: (1 << 2)
      )
    }

    public func hyperConnectionExpandStreams(
      embeddings: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(embeddings, operation: "hyperConnectionExpandStreams.embeddings")
      try requireFloat32(output, operation: "hyperConnectionExpandStreams.output")
      guard embeddings.shape.rank == 2, hcCount > 0 else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionExpandStreams",
          expected: "[seqLen, hiddenSize] with hcCount > 0",
          actual: "\(embeddings.shape), hcCount=\(hcCount)"
        )
      }
      let seqLen = embeddings.shape.dimensions[0]
      let hiddenSize = embeddings.shape.dimensions[1]
      let total = seqLen * hcCount * hiddenSize
      guard output.shape.dimensions == [seqLen, hcCount * hiddenSize] else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionExpandStreams.output",
          expected: "[\(seqLen), \(hcCount * hiddenSize)]",
          actual: "\(output.shape)"
        )
      }
      if total == 0 { return }

      let xAlloc = try device.lookupAllocation(for: embeddings.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)
      struct ExpandPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "hc_expand_streams",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<ExpandPC>.size
      )
      let pc = ExpandPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        xOffset: UInt32(embeddings.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [xAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((total + 255) / 256),
        writeBindingMask: (1 << 1)
      )
    }

    public func pleGatedValue(
      keyNormed: TensorView,
      queryNormed: TensorView,
      value: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(keyNormed, operation: "pleGatedValue.keyNormed")
      try requireFloat32(queryNormed, operation: "pleGatedValue.queryNormed")
      try requireFloat32(value, operation: "pleGatedValue.value")
      try requireFloat32(output, operation: "pleGatedValue.output")
      guard value.shape.rank == 2, hcCount > 0 else {
        throw BackendError.shapeMismatch(
          operation: "pleGatedValue",
          expected: "[seqLen, hiddenSize]",
          actual: "\(value.shape)"
        )
      }
      let seqLen = value.shape.dimensions[0]
      let hiddenSize = value.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      guard keyNormed.shape.dimensions == [seqLen, hcWidth],
        queryNormed.shape.dimensions == [seqLen, hcWidth],
        output.shape.dimensions == [seqLen, hcWidth]
      else {
        throw BackendError.shapeMismatch(
          operation: "pleGatedValue",
          expected: "[\(seqLen), \(hcWidth)]",
          actual: "k=\(keyNormed.shape), q=\(queryNormed.shape), out=\(output.shape)"
        )
      }
      if seqLen == 0 || hiddenSize == 0 { return }

      let kAlloc = try device.lookupAllocation(for: keyNormed.buffer)
      let qAlloc = try device.lookupAllocation(for: queryNormed.buffer)
      let vAlloc = try device.lookupAllocation(for: value.buffer)
      let oAlloc = try device.lookupAllocation(for: output.buffer)
      struct PLEGatedPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let kOffset: UInt32
        let qOffset: UInt32
        let vOffset: UInt32
        let outOffset: UInt32
        let invSqrtH: Float
      }
      let pipe = try pipelines.pipeline(
        named: "ple_gated_value",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<PLEGatedPC>.size
      )
      let pc = PLEGatedPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        kOffset: UInt32(keyNormed.byteOffset / 4),
        qOffset: UInt32(queryNormed.byteOffset / 4),
        vOffset: UInt32(value.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4),
        invSqrtH: 1.0 / sqrtf(Float(hiddenSize))
      )
      try pipe.dispatch(
        buffers: [kAlloc.buffer, qAlloc.buffer, vAlloc.buffer, oAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32(hcCount),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 3)
      )
    }

    public func pleDilatedConv1DSiLUAdd(
      input: TensorView,
      weight: TensorView,
      history: TensorView,
      residual: TensorView,
      kernelSize: Int,
      dilation: Int,
      updateHistory: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "pleDilatedConv1DSiLUAdd.input")
      try requireFloat32(weight, operation: "pleDilatedConv1DSiLUAdd.weight")
      try requireFloat32(history, operation: "pleDilatedConv1DSiLUAdd.history")
      try requireFloat32(residual, operation: "pleDilatedConv1DSiLUAdd.residual")
      try requireFloat32(output, operation: "pleDilatedConv1DSiLUAdd.output")
      guard input.shape.rank == 2, history.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "pleDilatedConv1DSiLUAdd",
          expected: "rank-2 tensors",
          actual: "input=\(input.shape), history=\(history.shape)"
        )
      }
      let seqLen = input.shape.dimensions[0]
      let hcWidth = input.shape.dimensions[1]
      let histLen = history.shape.dimensions[1]
      guard histLen <= 32,
        weight.shape.dimensions == [hcWidth, kernelSize],
        history.shape.dimensions == [hcWidth, histLen],
        residual.shape.dimensions == [seqLen, hcWidth],
        output.shape.dimensions == [seqLen, hcWidth],
        input.byteOffset.isMultiple(of: 4), weight.byteOffset == 0,
        history.byteOffset == 0, residual.byteOffset.isMultiple(of: 4),
        output.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(
          reason: "pleDilatedConv1DSiLUAdd の形状またはオフセットが不正です"
        )
      }
      if seqLen == 0 || hcWidth == 0 { return }

      let xAlloc = try device.lookupAllocation(for: input.buffer)
      let wAlloc = try device.lookupAllocation(for: weight.buffer)
      let hAlloc = try device.lookupAllocation(for: history.buffer)
      let rAlloc = try device.lookupAllocation(for: residual.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)
      struct PLEConvPC {
        let seqLen: UInt32
        let hcWidth: UInt32
        let kernelSize: UInt32
        let dilation: UInt32
        let histLen: UInt32
        let updateHistory: UInt32
        let xOffset: UInt32
        let rOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "ple_dilated_conv_silu_add",
        bindingCount: 5,
        pushConstantSize: MemoryLayout<PLEConvPC>.size
      )
      let pc = PLEConvPC(
        seqLen: UInt32(seqLen),
        hcWidth: UInt32(hcWidth),
        kernelSize: UInt32(kernelSize),
        dilation: UInt32(dilation),
        histLen: UInt32(histLen),
        updateHistory: updateHistory ? 1 : 0,
        xOffset: UInt32(input.byteOffset / 4),
        rOffset: UInt32(residual.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      // binding 2 (history) と binding 4 (output) の両方へ書き込むため writeBindingMask を両方立てる。
      try pipe.dispatch(
        buffers: [xAlloc.buffer, wAlloc.buffer, hAlloc.buffer, rAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((hcWidth + 255) / 256),
        writeBindingMask: (1 << 2) | (1 << 4)
      )
    }

    public func makeDraftQ4KWeight(
      from weight: MatrixWeightView,
      minFreeVRAMMarginBytes: UInt64
    ) throws -> MatrixWeightView? {
      guard device.integerDotProduct4x8Enabled,
        device.supportsWave32,
        weight.outFeatures > 0,
        weight.inFeatures > 0,
        weight.inFeatures.isMultiple(of: 256)
      else {
        return nil
      }
      let mode: UInt32
      switch weight.quantFormat {
      case .ggmlQ80: mode = 0
      case .ggmlQ6K: mode = 1
      case .none(.float16): mode = 2
      case .none(.bfloat16): mode = 3
      case .ggmlQ5K: mode = 4
      default:
        return nil
      }
      let numSuperBlocks = (weight.outFeatures * weight.inFeatures) / 256
      guard numSuperBlocks > 0, numSuperBlocks <= Int(UInt32.max) else { return nil }
      let dstBytes = numSuperBlocks * 144
      let usedBytes = device.currentAllocatedBytes
      let requiredTotal = usedBytes &+ UInt64(dstBytes) &+ minFreeVRAMMarginBytes
      guard device.capabilities.vramBytes >= requiredTotal else {
        return nil
      }
      let dstBuf = try allocate(bytes: dstBytes, usage: .weights)
      do {
        let srcAlloc = try device.lookupAllocation(for: weight.buffer)
        let dstAlloc = try device.lookupAllocation(for: dstBuf)
        let totalWGs = (numSuperBlocks + 15) / 16
        let groupsX = min(totalWGs, 32768)
        let groupsY = (totalWGs + groupsX - 1) / groupsX
        struct QuantToQ4KPC {
          let numSuperBlocks: UInt32
          let srcByteOffset: UInt32
          let dstWordOffset: UInt32
          let mode: UInt32
          let groupsX: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "quantize_to_q4_k",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<QuantToQ4KPC>.size
        )
        try pipe.dispatch2(
          srcAlloc.buffer,
          dstAlloc.buffer,
          pushConstants: QuantToQ4KPC(
            numSuperBlocks: UInt32(numSuperBlocks),
            srcByteOffset: UInt32(weight.byteOffset),
            dstWordOffset: 0,
            mode: mode,
            groupsX: UInt32(groupsX)
          ),
          groupCountX: UInt32(groupsX),
          groupCountY: UInt32(groupsY),
          groupCountZ: 1,
          writeBindingMask: (1 << 1)
        )
        return try MatrixWeightView(
          buffer: dstBuf,
          outFeatures: weight.outFeatures,
          inFeatures: weight.inFeatures,
          quantFormat: .ggmlQ4K
        )
      } catch {
        release(dstBuf)
        throw error
      }
    }

  }
#endif
