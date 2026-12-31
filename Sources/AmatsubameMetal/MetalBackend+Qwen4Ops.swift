import AmatsubameBackend
import AmatsubameCore
import Foundation

#if os(macOS) && canImport(Metal)
  import Metal

  extension MetalBackend {
    // MARK: - Hyper-Connections

    public func hyperConnectionExpandStreams(
      embeddings: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(embeddings, operation: "hyperConnectionExpandStreams.embeddings")
      try requireFloat32(output, operation: "hyperConnectionExpandStreams.output")
      guard embeddings.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionExpandStreams", expected: "rank 2",
          actual: "\(embeddings.shape)"
        )
      }
      let seqLen = embeddings.shape.dimensions[0]
      let hiddenSize = embeddings.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return }
      let inAlloc = try device.lookupAllocation(embeddings.buffer)
      let outAlloc = try device.lookupAllocation(output.buffer)
      struct HCExpandParams {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var inOffset: UInt32
        var outOffset: UInt32
      }
      var pc = HCExpandParams(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        inOffset: UInt32(embeddings.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "hc_expand_streams_f32")
      let hcWidth = hcCount * hiddenSize
      try device.encodeCompute(
        label: "hc_expand_streams",
        pipeline: pso,
        gridGroups: MTLSize(width: (hcWidth + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [embeddings.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(inAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(outAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<HCExpandParams>.stride, index: 2)
      }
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
      let seqLen = output.shape.dimensions[0]
      let inF = upWeight.inFeatures
      let rowStride = downInput.shape.dimensions.last ?? inF
      if seqLen <= 8, inF <= 512,
        try dispatchFusedHCUpSigmoidMulMean(
          downInput: downInput,
          inFeatures: inF,
          downRowStride: rowStride,
          downScale: downScale,
          upWeight: upWeight,
          normed: normed,
          hcCount: hcCount,
          output: output
        )
      {
        return
      }
      if seqLen > 8,
        try dispatchFusedHCUpM4SigmoidMulMean(
          downInput: downInput,
          inFeatures: inF,
          downRowStride: rowStride,
          downScale: downScale,
          upWeight: upWeight,
          normed: normed,
          hcCount: hcCount,
          output: output
        )
      {
        return
      }
      // フォールバック（Metal 3 環境等: GEMM 経路 + hc_sigmoid_mul_mean）
      let downAct: TensorView
      let ownsDownAct: Bool
      if downScale > 0.0 {
        let act = try allocateTensor(shape: downInput.shape)
        try scaledSilu(input: downInput, scale: downScale, output: act)
        downAct = act
        ownsDownAct = true
      } else {
        downAct = downInput
        ownsDownAct = false
      }
      defer { if ownsDownAct { release(downAct.buffer) } }
      let logits = try allocateTensor(shape: normed.shape)
      defer { release(logits.buffer) }
      try linear(input: downAct, weight: upWeight, output: logits)
      try hyperConnectionSigmoidMulMean(
        logits: logits, normed: normed, hcCount: hcCount, output: output
      )
    }

    public func tryHyperConnectionUpSigmoidMulMeanStrided(
      combinedInput: TensorView,
      inFeatures: Int,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws -> Bool {
      let seqLen = output.shape.dimensions[0]
      let rowStride = combinedInput.shape.dimensions.last ?? inFeatures
      if seqLen <= 8, inFeatures <= 512 {
        return try dispatchFusedHCUpSigmoidMulMean(
          downInput: combinedInput,
          inFeatures: inFeatures,
          downRowStride: rowStride,
          downScale: downScale,
          upWeight: upWeight,
          normed: normed,
          hcCount: hcCount,
          output: output
        )
      }
      if seqLen > 8 {
        return try dispatchFusedHCUpM4SigmoidMulMean(
          downInput: combinedInput,
          inFeatures: inFeatures,
          downRowStride: rowStride,
          downScale: downScale,
          upWeight: upWeight,
          normed: normed,
          hcCount: hcCount,
          output: output
        )
      }
      return false
    }

    private func dispatchFusedHCUpM4SigmoidMulMean(
      downInput: TensorView,
      inFeatures: Int,
      downRowStride: Int,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws -> Bool {
      guard pipelines.hasMetal4TensorKernels,
        inFeatures.isMultiple(of: 64),
        let fmtCode = Self.formatCode(for: upWeight.quantFormat)
      else {
        return false
      }
      let seqLen = output.shape.dimensions[0]
      let bm = (seqLen >= 64) ? 64 : 32
      let bmTag = (bm == 64) ? "64" : "32"
      let kName: String
      switch fmtCode {
      case 0: kName = "hc_up_m4_\(bmTag)_f32"
      case 1: kName = "hc_up_m4_\(bmTag)_f16"
      case 2: kName = "hc_up_m4_\(bmTag)_bf16"
      case 3: kName = "hc_up_m4_\(bmTag)_q8_0"
      case 4: kName = "hc_up_m4_\(bmTag)_q4_k"
      case 5: kName = "hc_up_m4_\(bmTag)_q5_k"
      case 6: kName = "hc_up_m4_\(bmTag)_q6_k"
      default: return false
      }
      try requireFloat32(downInput, operation: "hcUpM4.down")
      try requireFloat32(normed, operation: "hcUpM4.normed")
      try requireFloat32(output, operation: "hcUpM4.output")
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return true }
      let rowBytes = try upWeight.quantFormat.byteCount(forElementCount: inFeatures)
      let dA = try device.lookupAllocation(downInput.buffer)
      let uA = try device.lookupAllocation(upWeight.buffer)
      let nA = try device.lookupAllocation(normed.buffer)
      let oA = try device.lookupAllocation(output.buffer)

      // 1. scaledSilu + FP16 変換を 1 回だけ実行して device half バッファへ常駐
      let halfBuf = try persistentScratch("hc_up_m4_half", minBytes: seqLen * inFeatures * 2)
      let hA = try device.lookupAllocation(halfBuf)
      struct ScaledSiLUToF16Params {
        var seqLen: UInt32
        var inFeatures: UInt32
        var downRowStride: UInt32
        var downOffset: UInt32
        var downScale: Float
      }
      var castPC = ScaledSiLUToF16Params(
        seqLen: UInt32(seqLen),
        inFeatures: UInt32(inFeatures),
        downRowStride: UInt32(downRowStride),
        downOffset: UInt32(downInput.byteOffset / 4),
        downScale: downScale
      )
      let castPSO = try pipelines.pipeline(named: "scaled_silu_to_f16_strided")
      try device.encodeCompute(
        label: "hc_up_cast_silu_f16",
        pipeline: castPSO,
        gridGroups: MTLSize(width: ((inFeatures + 3) / 4 + 63) / 64, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
        touchedIDs: [downInput.buffer.id, halfBuf.id],
        readIDs: [downInput.buffer.id],
        writeIDs: [halfBuf.id]
      ) { enc in
        enc.setBuffer(dA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(hA.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&castPC, length: MemoryLayout<ScaledSiLUToF16Params>.stride, index: 2)
      }

      // 2. Metal 4 devHalfA 融合 Up + Sigmoid*Normed + Mean (BM=32, BK=64, 8 KiB smem)
      struct HCUpM4Params {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var inFeatures: UInt32
        var downRowStride: UInt32
        var upRowByteSize: UInt32
        var downScale: Float
        var downOffset: UInt32
        var upByteOffset: UInt32
        var normedOffset: UInt32
        var outOffset: UInt32
      }
      var pc = HCUpM4Params(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        inFeatures: UInt32(inFeatures),
        downRowStride: UInt32(downRowStride),
        upRowByteSize: UInt32(rowBytes),
        downScale: downScale,
        downOffset: UInt32(downInput.byteOffset / 4),
        upByteOffset: UInt32(upWeight.byteOffset),
        normedOffset: UInt32(normed.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      let outElemCount = seqLen * hiddenSize
      let outHalfBuf = try persistentScratch("gemm_m4_a_half", minBytes: outElemCount * 2)
      let ohA = try device.lookupAllocation(outHalfBuf)
      let pso = try pipelines.pipeline(named: kName)
      try device.encodeCompute(
        label: "hc_up_m4_\(upWeight.quantFormat.displayName)",
        pipeline: pso,
        gridGroups: MTLSize(
          width: (hiddenSize + 31) / 32, height: (seqLen + bm - 1) / bm, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [
          halfBuf.id, upWeight.buffer.id, normed.buffer.id, output.buffer.id, outHalfBuf.id,
        ],
        readIDs: [halfBuf.id, upWeight.buffer.id, normed.buffer.id],
        writeIDs: [output.buffer.id, outHalfBuf.id]
      ) { enc in
        enc.setBuffer(hA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(uA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(nA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(oA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(ohA.mtlBuffer, offset: 0, index: 4)
        enc.setBuffer(device.iqGridBuffer, offset: 0, index: 5)
        enc.setBytes(&pc, length: MemoryLayout<HCUpM4Params>.stride, index: 6)
      }
      device.recordHalfCastCache(
        bufId: output.buffer.id, byteOffset: output.byteOffset, elemCount: outElemCount)
      return true
    }

    private func dispatchFusedHCUpSigmoidMulMean(
      downInput: TensorView,
      inFeatures: Int,
      downRowStride: Int,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws -> Bool {
      guard let fmtCode = Self.formatCode(for: upWeight.quantFormat),
        fmtCode <= 6
      else {
        return false
      }
      try requireFloat32(downInput, operation: "hcUpSigmoidMulMean.down")
      try requireFloat32(normed, operation: "hcUpSigmoidMulMean.normed")
      try requireFloat32(output, operation: "hcUpSigmoidMulMean.output")
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return true }
      let rowBytes = try upWeight.quantFormat.byteCount(forElementCount: inFeatures)
      let dA = try device.lookupAllocation(downInput.buffer)
      let uA = try device.lookupAllocation(upWeight.buffer)
      let nA = try device.lookupAllocation(normed.buffer)
      let oA = try device.lookupAllocation(output.buffer)
      struct HCUpSigmoidMulMeanParams {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var inFeatures: UInt32
        var downRowStride: UInt32
        var upRowByteSize: UInt32
        var upFormatCode: UInt32
        var downScale: Float
        var downOffset: UInt32
        var upByteOffset: UInt32
        var normedOffset: UInt32
        var outOffset: UInt32
      }
      var pc = HCUpSigmoidMulMeanParams(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        inFeatures: UInt32(inFeatures),
        downRowStride: UInt32(downRowStride),
        upRowByteSize: UInt32(rowBytes),
        upFormatCode: fmtCode,
        downScale: downScale,
        downOffset: UInt32(downInput.byteOffset / 4),
        upByteOffset: UInt32(upWeight.byteOffset),
        normedOffset: UInt32(normed.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      if seqLen == 1 && inFeatures == 256 && (fmtCode == 3 || fmtCode == 6) {
        let pso = try pipelines.pipeline(named: "hc_up_decode_256_f32")
        try device.encodeCompute(
          label: "hc_up_fused_\(upWeight.quantFormat.displayName)",
          pipeline: pso,
          gridGroups: MTLSize(width: (hiddenSize + 3) / 4, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
          touchedIDs: [downInput.buffer.id, upWeight.buffer.id, normed.buffer.id, output.buffer.id]
        ) { enc in
          enc.setBuffer(dA.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(uA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(nA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(oA.mtlBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<HCUpSigmoidMulMeanParams>.stride, index: 4)
        }
        return true
      }
      let pso = try pipelines.pipeline(named: "hc_up_sigmoid_mul_mean_f32")
      try device.encodeCompute(
        label: "hc_up_fused_\(upWeight.quantFormat.displayName)",
        pipeline: pso,
        gridGroups: MTLSize(width: (hiddenSize + 3) / 4, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [downInput.buffer.id, upWeight.buffer.id, normed.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(dA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(uA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(nA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(oA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(device.iqGridBuffer, offset: 0, index: 4)
        enc.setBytes(&pc, length: MemoryLayout<HCUpSigmoidMulMeanParams>.stride, index: 5)
      }
      return true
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
      guard output.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionSigmoidMulMean", expected: "rank 2", actual: "\(output.shape)"
        )
      }
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return }
      let lAlloc = try device.lookupAllocation(logits.buffer)
      let nAlloc = try device.lookupAllocation(normed.buffer)
      let oAlloc = try device.lookupAllocation(output.buffer)
      struct HCSigmoidMulMeanParams {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var logitsOffset: UInt32
        var normedOffset: UInt32
        var outOffset: UInt32
      }
      var pc = HCSigmoidMulMeanParams(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        logitsOffset: UInt32(logits.byteOffset / 4),
        normedOffset: UInt32(normed.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "hc_sigmoid_mul_mean_f32")
      try device.encodeCompute(
        label: "hc_sigmoid_mul_mean",
        pipeline: pso,
        gridGroups: MTLSize(width: (hiddenSize + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [logits.buffer.id, normed.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(lAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(nAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(oAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<HCSigmoidMulMeanParams>.stride, index: 3)
      }
    }

    public func hyperConnectionStreamMean(
      weighted: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(weighted, operation: "hyperConnectionStreamMean.weighted")
      try requireFloat32(output, operation: "hyperConnectionStreamMean.output")
      guard output.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionStreamMean", expected: "rank 2", actual: "\(output.shape)"
        )
      }
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return }
      let inAlloc = try device.lookupAllocation(weighted.buffer)
      let outAlloc = try device.lookupAllocation(output.buffer)
      struct HCStreamMeanParams {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var inOffset: UInt32
        var outOffset: UInt32
      }
      var pc = HCStreamMeanParams(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        inOffset: UInt32(weighted.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "hc_stream_mean_f32")
      try device.encodeCompute(
        label: "hc_stream_mean",
        pipeline: pso,
        gridGroups: MTLSize(width: (hiddenSize + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [weighted.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(inAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(outAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<HCStreamMeanParams>.stride, index: 2)
      }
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
        injectionWeightRowStride: injectionWeights.shape.dimensions.last ?? 4,
        preScale: 0,
        postScale: 0,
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
        injectionWeightRowStride: injectionWeights.shape.dimensions.last ?? 4,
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
      try requireFloat32(residual, operation: "hcStreamInject.residual")
      try requireFloat32(blockOutput, operation: "hcStreamInject.blockOutput")
      try requireFloat32(injectionWeights, operation: "hcStreamInject.weights")
      try requireFloat32(output, operation: "hcStreamInject.output")
      let seqLen = blockOutput.shape.dimensions[0]
      let hiddenSize = blockOutput.shape.dimensions[1]
      let hcWidth = residual.shape.dimensions[1]
      let hcCount = hcWidth / hiddenSize
      if seqLen == 0 || hcWidth == 0 { return }

      let rAlloc = try device.lookupAllocation(residual.buffer)
      let bAlloc = try device.lookupAllocation(blockOutput.buffer)
      let wAlloc = try device.lookupAllocation(injectionWeights.buffer)
      let oAlloc = try device.lookupAllocation(output.buffer)
      struct HCInjectParams {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var resOffset: UInt32
        var blockOffset: UInt32
        var weightOffset: UInt32
        var outOffset: UInt32
        var preScale: Float
        var postScale: Float
        var injectRowStride: UInt32
      }
      var pc = HCInjectParams(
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
      let pso = try pipelines.pipeline(named: "hc_stream_inject_f32")
      try device.encodeCompute(
        label: "hc_stream_inject",
        pipeline: pso,
        gridGroups: MTLSize(width: (hcWidth + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [
          residual.buffer.id, blockOutput.buffer.id, injectionWeights.buffer.id, output.buffer.id,
        ]
      ) { enc in
        enc.setBuffer(rAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(bAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(oAlloc.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<HCInjectParams>.stride, index: 4)
      }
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
        injectionWeightRowStride: injectionWeights.shape.dimensions.last ?? 4,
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
      try requireFloat32(residual, operation: "hcInjectRMSNorm.residual")
      try requireFloat32(blockOutput, operation: "hcInjectRMSNorm.blockOutput")
      try requireFloat32(injectionWeights, operation: "hcInjectRMSNorm.weights")
      try requireFloat32(outResidual, operation: "hcInjectRMSNorm.outResidual")
      try requireFloat32(outNormed, operation: "hcInjectRMSNorm.outNormed")
      let seqLen = blockOutput.shape.dimensions[0]
      let hiddenSize = blockOutput.shape.dimensions[1]
      let hcWidth = residual.shape.dimensions[1]
      let hcCount = hcWidth / hiddenSize
      if seqLen == 0 || hcWidth == 0 { return }

      let nwDType = try Self.dtypeCode(normWeight.dtype)
      let rAlloc = try device.lookupAllocation(residual.buffer)
      let bAlloc = try device.lookupAllocation(blockOutput.buffer)
      let wAlloc = try device.lookupAllocation(injectionWeights.buffer)
      let nwAlloc = try device.lookupAllocation(normWeight.buffer)
      let orAlloc = try device.lookupAllocation(outResidual.buffer)
      let onAlloc = try device.lookupAllocation(outNormed.buffer)
      struct HCInjectRMSNormParams {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var resOffset: UInt32
        var blockOffset: UInt32
        var weightOffset: UInt32
        var normWByteOffset: UInt32
        var normWDType: UInt32
        var outResOffset: UInt32
        var outNormOffset: UInt32
        var preScale: Float
        var postScale: Float
        var eps: Float
        var weightOffsetVal: Float
        var injectRowStride: UInt32
      }
      var pc = HCInjectRMSNormParams(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        resOffset: UInt32(residual.byteOffset / 4),
        blockOffset: UInt32(blockOutput.byteOffset / 4),
        weightOffset: UInt32(injectionWeights.byteOffset / 4),
        normWByteOffset: UInt32(normWeight.byteOffset),
        normWDType: nwDType,
        outResOffset: UInt32(outResidual.byteOffset / 4),
        outNormOffset: UInt32(outNormed.byteOffset / 4),
        preScale: preScale,
        postScale: postScale,
        eps: eps,
        weightOffsetVal: weightOffset,
        injectRowStride: UInt32(injectionWeightRowStride)
      )
      if seqLen >= 8 && pipelines.hasMetal4TensorKernels {
        let outElemCount = seqLen * hcWidth
        let halfBuf = try persistentScratch("gemm_m4_a_half", minBytes: outElemCount * 2)
        let halfAlloc = try device.lookupAllocation(halfBuf)
        let pso = try pipelines.pipeline(named: "hc_stream_inject_rmsnorm_f16shadow_f32")
        try device.encodeCompute(
          label: "hc_stream_inject_rmsnorm_f16",
          pipeline: pso,
          gridGroups: MTLSize(width: hcCount, height: seqLen, depth: 1),
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: [
            residual.buffer.id, blockOutput.buffer.id, injectionWeights.buffer.id,
            normWeight.buffer.id, outResidual.buffer.id, outNormed.buffer.id, halfBuf.id,
          ],
          readIDs: [
            residual.buffer.id, blockOutput.buffer.id, injectionWeights.buffer.id,
            normWeight.buffer.id,
          ],
          writeIDs: [outResidual.buffer.id, outNormed.buffer.id, halfBuf.id]
        ) { enc in
          enc.setBuffer(rAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(bAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(nwAlloc.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(orAlloc.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(onAlloc.mtlBuffer, offset: 0, index: 5)
          enc.setBuffer(halfAlloc.mtlBuffer, offset: 0, index: 6)
          enc.setBytes(&pc, length: MemoryLayout<HCInjectRMSNormParams>.stride, index: 7)
        }
        device.recordHalfCastCache(
          bufId: outNormed.buffer.id, byteOffset: outNormed.byteOffset, elemCount: outElemCount)
      } else {
        let pso = try pipelines.pipeline(named: "hc_stream_inject_rmsnorm_f32")
        try device.encodeCompute(
          label: "hc_stream_inject_rmsnorm",
          pipeline: pso,
          gridGroups: MTLSize(width: hcCount, height: seqLen, depth: 1),
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: [
            residual.buffer.id, blockOutput.buffer.id, injectionWeights.buffer.id,
            normWeight.buffer.id, outResidual.buffer.id, outNormed.buffer.id,
          ]
        ) { enc in
          enc.setBuffer(rAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(bAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(nwAlloc.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(orAlloc.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(onAlloc.mtlBuffer, offset: 0, index: 5)
          enc.setBytes(&pc, length: MemoryLayout<HCInjectRMSNormParams>.stride, index: 6)
        }
      }
    }

    // MARK: - PLE (Engram)

    public func pleGatedValue(
      keyNormed: TensorView,
      queryNormed: TensorView,
      value: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(keyNormed, operation: "pleGatedValue.key")
      try requireFloat32(queryNormed, operation: "pleGatedValue.query")
      try requireFloat32(value, operation: "pleGatedValue.value")
      try requireFloat32(output, operation: "pleGatedValue.output")
      let seqLen = value.shape.dimensions[0]
      let hiddenSize = value.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return }
      let kAlloc = try device.lookupAllocation(keyNormed.buffer)
      let qAlloc = try device.lookupAllocation(queryNormed.buffer)
      let vAlloc = try device.lookupAllocation(value.buffer)
      let oAlloc = try device.lookupAllocation(output.buffer)
      struct PLEGatedParams {
        var seqLen: UInt32
        var hcCount: UInt32
        var hiddenSize: UInt32
        var kOffset: UInt32
        var qOffset: UInt32
        var vOffset: UInt32
        var outOffset: UInt32
        var invSqrtH: Float
      }
      var pc = PLEGatedParams(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        kOffset: UInt32(keyNormed.byteOffset / 4),
        qOffset: UInt32(queryNormed.byteOffset / 4),
        vOffset: UInt32(value.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4),
        invSqrtH: 1.0 / sqrtf(Float(hiddenSize))
      )
      let pso = try pipelines.pipeline(named: "ple_gated_value_f32")
      try device.encodeCompute(
        label: "ple_gated_value",
        pipeline: pso,
        gridGroups: MTLSize(width: hcCount, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [keyNormed.buffer.id, queryNormed.buffer.id, value.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(kAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(qAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(vAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(oAlloc.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<PLEGatedParams>.stride, index: 4)
      }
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
      try requireFloat32(input, operation: "pleDilatedConv.input")
      try requireFloat32(weight, operation: "pleDilatedConv.weight")
      try requireFloat32(history, operation: "pleDilatedConv.history")
      try requireFloat32(residual, operation: "pleDilatedConv.residual")
      try requireFloat32(output, operation: "pleDilatedConv.output")
      let seqLen = input.shape.dimensions[0]
      let hcWidth = input.shape.dimensions[1]
      let histLen = max(0, (kernelSize - 1) * dilation)
      if seqLen == 0 || hcWidth == 0 { return }
      let xAlloc = try device.lookupAllocation(input.buffer)
      let wAlloc = try device.lookupAllocation(weight.buffer)
      let hAlloc = try device.lookupAllocation(history.buffer)
      let rAlloc = try device.lookupAllocation(residual.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct PLEDilatedConvParams {
        var seqLen: UInt32
        var hcWidth: UInt32
        var kernelSize: UInt32
        var dilation: UInt32
        var histLen: UInt32
        var updateHistory: UInt32
        var xOffset: UInt32
        var wOffset: UInt32
        var histOffset: UInt32
        var rOffset: UInt32
        var yOffset: UInt32
      }
      var pc = PLEDilatedConvParams(
        seqLen: UInt32(seqLen),
        hcWidth: UInt32(hcWidth),
        kernelSize: UInt32(kernelSize),
        dilation: UInt32(dilation),
        histLen: UInt32(histLen),
        updateHistory: updateHistory ? 1 : 0,
        xOffset: UInt32(input.byteOffset / 4),
        wOffset: UInt32(weight.byteOffset / 4),
        histOffset: UInt32(history.byteOffset / 4),
        rOffset: UInt32(residual.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "ple_dilated_conv1d_silu_add_f32")
      try device.encodeCompute(
        label: "ple_dilated_conv1d_silu_add",
        pipeline: pso,
        gridGroups: MTLSize(width: (hcWidth + 255) / 256, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [
          input.buffer.id, weight.buffer.id, history.buffer.id, residual.buffer.id,
          output.buffer.id,
        ]
      ) { enc in
        enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(hAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(rAlloc.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 4)
        enc.setBytes(&pc, length: MemoryLayout<PLEDilatedConvParams>.stride, index: 5)
      }
    }

    // MARK: - GatedDeltaNet (Conv1D + Recurrence + RMSNorm Gate)

    public func causalConv1DSiLU(
      input: TensorView,
      weight: TensorView,
      history: TensorView,
      kernelSize: Int,
      updateHistory: Bool,
      output: TensorView
    ) throws {
      try causalConv1DSiLUWithSnapshots(
        input: input,
        weight: weight,
        history: history,
        snapshotHistories: [],
        kernelSize: kernelSize,
        updateHistory: updateHistory,
        output: output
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
      try requireFloat32(input, operation: "causalConv1DSiLU.input")
      try requireFloat32(weight, operation: "causalConv1DSiLU.weight")
      try requireFloat32(history, operation: "causalConv1DSiLU.history")
      try requireFloat32(output, operation: "causalConv1DSiLU.output")
      let seqLen = input.shape.dimensions[0]
      let channels = input.shape.dimensions[1]
      let histLen = max(0, kernelSize - 1)
      if seqLen == 0 || channels == 0 { return }
      guard snapshotHistories.count <= 3 else {
        throw MetalError.invalidDispatch(
          reason: "causalConv1DSiLUWithSnapshots supports at most 3 snapshots."
        )
      }
      let xAlloc = try device.lookupAllocation(input.buffer)
      let wAlloc = try device.lookupAllocation(weight.buffer)
      let hAlloc = try device.lookupAllocation(history.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)
      let s0Alloc =
        snapshotHistories.count > 0
        ? try device.lookupAllocation(snapshotHistories[0].buffer) : hAlloc
      let s1Alloc =
        snapshotHistories.count > 1
        ? try device.lookupAllocation(snapshotHistories[1].buffer) : hAlloc
      let s2Alloc =
        snapshotHistories.count > 2
        ? try device.lookupAllocation(snapshotHistories[2].buffer) : hAlloc

      struct CausalConv1DParams {
        var seqLen: UInt32
        var channels: UInt32
        var kernelSize: UInt32
        var histLen: UInt32
        var updateHistory: UInt32
        var snapCount: UInt32
        var xOffset: UInt32
        var xRowStride: UInt32
        var wOffset: UInt32
        var histOffset: UInt32
        var yOffset: UInt32
      }
      var pc = CausalConv1DParams(
        seqLen: UInt32(seqLen),
        channels: UInt32(channels),
        kernelSize: UInt32(kernelSize),
        histLen: UInt32(histLen),
        updateHistory: updateHistory ? 1 : 0,
        snapCount: UInt32(snapshotHistories.count),
        xOffset: UInt32(input.byteOffset / 4),
        xRowStride: UInt32(channels),
        wOffset: UInt32(weight.byteOffset / 4),
        histOffset: UInt32(history.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      var touched = [input.buffer.id, weight.buffer.id, history.buffer.id, output.buffer.id]
      for s in snapshotHistories { touched.append(s.buffer.id) }
      let pso = try pipelines.pipeline(named: "causal_conv1d_silu_f32")
      try device.encodeCompute(
        label: "causal_conv1d_silu",
        pipeline: pso,
        gridGroups: MTLSize(width: (channels + 255) / 256, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: touched
      ) { enc in
        enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(hAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(
          s0Alloc.mtlBuffer,
          offset: snapshotHistories.count > 0 ? snapshotHistories[0].byteOffset : 0, index: 4)
        enc.setBuffer(
          s1Alloc.mtlBuffer,
          offset: snapshotHistories.count > 1 ? snapshotHistories[1].byteOffset : 0, index: 5)
        enc.setBuffer(
          s2Alloc.mtlBuffer,
          offset: snapshotHistories.count > 2 ? snapshotHistories[2].byteOffset : 0, index: 6)
        enc.setBytes(&pc, length: MemoryLayout<CausalConv1DParams>.stride, index: 7)
      }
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
      try gatedDeltaNetRecurrenceWithSnapshots(
        convOut: convOut,
        rawA: rawA,
        rawB: rawB,
        aLog: aLog,
        dtBias: dtBias,
        numKHeads: numKHeads,
        numVHeads: numVHeads,
        headKDim: headKDim,
        headVDim: headVDim,
        tiledKeyHeads: tiledKeyHeads,
        state: state,
        snapshotStates: [],
        output: output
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
      try requireFloat32(convOut, operation: "gdnRecurrence.convOut")
      try requireFloat32(rawA, operation: "gdnRecurrence.rawA")
      try requireFloat32(rawB, operation: "gdnRecurrence.rawB")
      try requireFloat32(aLog, operation: "gdnRecurrence.aLog")
      try requireFloat32(dtBias, operation: "gdnRecurrence.dtBias")
      try requireFloat32(state, operation: "gdnRecurrence.state")
      try requireFloat32(output, operation: "gdnRecurrence.output")
      guard headKDim <= 128, snapshotStates.count <= 3 else {
        throw MetalError.invalidDispatch(
          reason:
            "gatedDeltaNetRecurrence supports headKDim <= 128 and <= 3 snapshots (got \(headKDim), \(snapshotStates.count))."
        )
      }
      let seqLen = convOut.shape.dimensions[0]
      if seqLen == 0 || numVHeads == 0 || headVDim == 0 { return }

      let cAlloc = try device.lookupAllocation(convOut.buffer)
      let aAlloc = try device.lookupAllocation(rawA.buffer)
      let bAlloc = try device.lookupAllocation(rawB.buffer)
      let alAlloc = try device.lookupAllocation(aLog.buffer)
      let dtAlloc = try device.lookupAllocation(dtBias.buffer)
      let stAlloc = try device.lookupAllocation(state.buffer)
      let outAlloc = try device.lookupAllocation(output.buffer)
      let s0Alloc =
        snapshotStates.count > 0 ? try device.lookupAllocation(snapshotStates[0].buffer) : stAlloc
      let s1Alloc =
        snapshotStates.count > 1 ? try device.lookupAllocation(snapshotStates[1].buffer) : stAlloc
      let s2Alloc =
        snapshotStates.count > 2 ? try device.lookupAllocation(snapshotStates[2].buffer) : stAlloc

      struct GDNStepParams {
        var seqLen: UInt32
        var numKHeads: UInt32
        var numVHeads: UInt32
        var headKDim: UInt32
        var headVDim: UInt32
        var qScale: Float
        var tiledKeyHeads: UInt32
        var snapCount: UInt32
        var convOffset: UInt32
        var rawAOffset: UInt32
        var rawBOffset: UInt32
        var aLogOffset: UInt32
        var dtBiasOffset: UInt32
        var stateOffset: UInt32
        var outOffset: UInt32
      }
      var pc = GDNStepParams(
        seqLen: UInt32(seqLen),
        numKHeads: UInt32(numKHeads),
        numVHeads: UInt32(numVHeads),
        headKDim: UInt32(headKDim),
        headVDim: UInt32(headVDim),
        qScale: 1.0 / sqrtf(Float(headKDim)),
        tiledKeyHeads: tiledKeyHeads ? 1 : 0,
        snapCount: UInt32(snapshotStates.count),
        convOffset: UInt32(convOut.byteOffset / 4),
        rawAOffset: UInt32(rawA.byteOffset / 4),
        rawBOffset: UInt32(rawB.byteOffset / 4),
        aLogOffset: UInt32(aLog.byteOffset / 4),
        dtBiasOffset: UInt32(dtBias.byteOffset / 4),
        stateOffset: UInt32(state.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      // Prefill (seqLen >= 16, スナップショット無し): Q/K L2 正規化と decay/beta を前処理カーネルで
      // (t, head) ごとに 1 回だけ計算し、再帰ループ内の 32× 重複超越関数・正規化リダクションを排除する。
      if seqLen >= 16 && snapshotStates.isEmpty {
        let qkBytes = seqLen * numKHeads * headKDim * 4
        let dbBytes = seqLen * numVHeads * 8
        let qNormBuf = try persistentScratch("gdn_q_norm", minBytes: qkBytes)
        let kNormBuf = try persistentScratch("gdn_k_norm", minBytes: qkBytes)
        let dbBuf = try persistentScratch("gdn_decay_beta", minBytes: dbBytes)
        let qnA = try device.lookupAllocation(qNormBuf)
        let knA = try device.lookupAllocation(kNormBuf)
        let dbA = try device.lookupAllocation(dbBuf)
        struct GDNPrepParams {
          var seqLen: UInt32
          var numKHeads: UInt32
          var numVHeads: UInt32
          var headKDim: UInt32
          var headVDim: UInt32
          var convOffset: UInt32
          var rawAOffset: UInt32
          var rawBOffset: UInt32
          var aLogOffset: UInt32
          var dtBiasOffset: UInt32
          var qScale: Float
        }
        var prepPC = GDNPrepParams(
          seqLen: UInt32(seqLen),
          numKHeads: UInt32(numKHeads),
          numVHeads: UInt32(numVHeads),
          headKDim: UInt32(headKDim),
          headVDim: UInt32(headVDim),
          convOffset: UInt32(convOut.byteOffset / 4),
          rawAOffset: UInt32(rawA.byteOffset / 4),
          rawBOffset: UInt32(rawB.byteOffset / 4),
          aLogOffset: UInt32(aLog.byteOffset / 4),
          dtBiasOffset: UInt32(dtBias.byteOffset / 4),
          qScale: 1.0 / sqrtf(Float(headKDim))
        )
        let prepPSO = try pipelines.pipeline(named: "gdn_prep_qk_ab_f32")
        try device.encodeCompute(
          label: "gdn_prep_qk_ab",
          pipeline: prepPSO,
          gridGroups: MTLSize(width: max(numKHeads, numVHeads), height: seqLen, depth: 1),
          threadgroupSize: MTLSize(width: 32, height: 1, depth: 1),
          touchedIDs: [
            convOut.buffer.id, rawA.buffer.id, rawB.buffer.id, aLog.buffer.id, dtBias.buffer.id,
            qNormBuf.id, kNormBuf.id, dbBuf.id,
          ]
        ) { enc in
          enc.setBuffer(cAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(aAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(bAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(alAlloc.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(dtAlloc.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(qnA.mtlBuffer, offset: 0, index: 5)
          enc.setBuffer(knA.mtlBuffer, offset: 0, index: 6)
          enc.setBuffer(dbA.mtlBuffer, offset: 0, index: 7)
          enc.setBytes(&prepPC, length: MemoryLayout<GDNPrepParams>.stride, index: 8)
        }

        let prefillPSO = try pipelines.pipeline(named: "gated_deltanet_prefill_f32")
        try device.encodeCompute(
          label: "gated_deltanet_prefill",
          pipeline: prefillPSO,
          gridGroups: MTLSize(width: numVHeads, height: (headVDim + 31) / 32, depth: 1),
          threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
          touchedIDs: [
            convOut.buffer.id, qNormBuf.id, kNormBuf.id, dbBuf.id, state.buffer.id,
            output.buffer.id,
          ]
        ) { enc in
          enc.setBuffer(cAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(qnA.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(knA.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(dbA.mtlBuffer, offset: 0, index: 3)
          enc.setBuffer(stAlloc.mtlBuffer, offset: 0, index: 4)
          enc.setBuffer(outAlloc.mtlBuffer, offset: 0, index: 5)
          enc.setBytes(&pc, length: MemoryLayout<GDNStepParams>.stride, index: 6)
        }
        return
      }

      var touched = [
        convOut.buffer.id, rawA.buffer.id, rawB.buffer.id, aLog.buffer.id, dtBias.buffer.id,
        state.buffer.id, output.buffer.id,
      ]
      for s in snapshotStates { touched.append(s.buffer.id) }
      let pso = try pipelines.pipeline(named: "gated_deltanet_step_f32")
      try device.encodeCompute(
        label: "gated_deltanet_step",
        pipeline: pso,
        gridGroups: MTLSize(width: numVHeads, height: (headVDim + 15) / 16, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: touched
      ) { enc in
        enc.setBuffer(cAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(aAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(bAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(alAlloc.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(dtAlloc.mtlBuffer, offset: 0, index: 4)
        enc.setBuffer(stAlloc.mtlBuffer, offset: 0, index: 5)
        enc.setBuffer(outAlloc.mtlBuffer, offset: 0, index: 6)
        enc.setBuffer(
          s0Alloc.mtlBuffer,
          offset: snapshotStates.count > 0 ? snapshotStates[0].byteOffset : 0, index: 7)
        enc.setBuffer(
          s1Alloc.mtlBuffer,
          offset: snapshotStates.count > 1 ? snapshotStates[1].byteOffset : 0, index: 8)
        enc.setBuffer(
          s2Alloc.mtlBuffer,
          offset: snapshotStates.count > 2 ? snapshotStates[2].byteOffset : 0, index: 9)
        enc.setBytes(&pc, length: MemoryLayout<GDNStepParams>.stride, index: 10)
      }
    }

    public func rmsNormSiLUMul(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      eps: Float,
      weightOffset: Float,
      output: TensorView
    ) throws {
      try dispatchGDNRMSNormGate(
        input: input, weight: weight, gate: gate,
        gateHeadsPerToken: 0, gateTokenStride: 0,
        eps: eps, weightOffset: weightOffset, useSigmoid: false, output: output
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
      try dispatchGDNRMSNormGate(
        input: input, weight: weight, gate: gate,
        gateHeadsPerToken: gateHeadsPerToken, gateTokenStride: gateTokenStride,
        eps: eps, weightOffset: weightOffset, useSigmoid: false, output: output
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
      try dispatchGDNRMSNormGate(
        input: input, weight: weight, gate: gate,
        gateHeadsPerToken: 0, gateTokenStride: 0,
        eps: eps, weightOffset: weightOffset, useSigmoid: true, output: output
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
      try dispatchGDNRMSNormGate(
        input: input, weight: weight, gate: gate,
        gateHeadsPerToken: gateHeadsPerToken, gateTokenStride: gateTokenStride,
        eps: eps, weightOffset: weightOffset, useSigmoid: true, output: output
      )
    }

    private func dispatchGDNRMSNormGate(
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
      try requireFloat32(input, operation: "gdnRMSNormGate.input")
      try requireFloat32(gate, operation: "gdnRMSNormGate.gate")
      try requireFloat32(output, operation: "gdnRMSNormGate.output")
      guard let headDim = input.shape.dimensions.last, headDim > 0 else { return }
      let rows = input.shape.elementCount / headDim
      if rows == 0 { return }
      let wDType = try Self.dtypeCode(weight.dtype)
      let xAlloc = try device.lookupAllocation(input.buffer)
      let wAlloc = try device.lookupAllocation(weight.buffer)
      let gAlloc = try device.lookupAllocation(gate.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct GDNRMSNormGateParams {
        var rows: UInt32
        var headDim: UInt32
        var weightCount: UInt32
        var weightDType: UInt32
        var useSigmoid: UInt32
        var gateHeadsPerToken: UInt32
        var gateTokenStride: UInt32
        var eps: Float
        var weightOffset: Float
        var xOffset: UInt32
        var wByteOffset: UInt32
        var gateOffset: UInt32
        var yOffset: UInt32
      }
      var pc = GDNRMSNormGateParams(
        rows: UInt32(rows),
        headDim: UInt32(headDim),
        weightCount: UInt32(weight.shape.elementCount),
        weightDType: wDType,
        useSigmoid: useSigmoid ? 1 : 0,
        gateHeadsPerToken: UInt32(gateHeadsPerToken),
        gateTokenStride: UInt32(gateTokenStride),
        eps: eps,
        weightOffset: weightOffset,
        xOffset: UInt32(input.byteOffset / 4),
        wByteOffset: UInt32(weight.byteOffset),
        gateOffset: UInt32(gate.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "gdn_rmsnorm_gate_mul_f32")
      try device.encodeCompute(
        label: useSigmoid ? "gdn_rmsnorm_sigmoid_mul" : "gdn_rmsnorm_silu_mul",
        pipeline: pso,
        gridGroups: MTLSize(width: rows, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [input.buffer.id, weight.buffer.id, gate.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(gAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<GDNRMSNormGateParams>.stride, index: 4)
      }
    }

    // MARK: - MTP / MoE Reduce

    public func concatMTPEmbedHidden(
      normEmbed: TensorView,
      normHidden: TensorView,
      hcCount: Int,
      embedFirst: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(normEmbed, operation: "concatMTPEmbedHidden.normEmbed")
      try requireFloat32(normHidden, operation: "concatMTPEmbedHidden.normHidden")
      try requireFloat32(output, operation: "concatMTPEmbedHidden.output")
      let seqLen = normEmbed.shape.dimensions[0]
      let hiddenSize = normEmbed.shape.dimensions[1]
      let outWidth = hcCount * 2 * hiddenSize
      if seqLen == 0 || outWidth == 0 { return }
      let eAlloc = try device.lookupAllocation(normEmbed.buffer)
      let hAlloc = try device.lookupAllocation(normHidden.buffer)
      let oAlloc = try device.lookupAllocation(output.buffer)
      struct MTPConcatParams {
        var seqLen: UInt32
        var hiddenSize: UInt32
        var hcCount: UInt32
        var embedFirst: UInt32
        var embedOffset: UInt32
        var hiddenOffset: UInt32
        var outOffset: UInt32
      }
      var pc = MTPConcatParams(
        seqLen: UInt32(seqLen),
        hiddenSize: UInt32(hiddenSize),
        hcCount: UInt32(hcCount),
        embedFirst: embedFirst ? 1 : 0,
        embedOffset: UInt32(normEmbed.byteOffset / 4),
        hiddenOffset: UInt32(normHidden.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "mtp_concat_eh_f32")
      try device.encodeCompute(
        label: "mtp_concat_eh",
        pipeline: pso,
        gridGroups: MTLSize(width: (outWidth + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [normEmbed.buffer.id, normHidden.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(eAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(hAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(oAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<MTPConcatParams>.stride, index: 3)
      }
    }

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
      let hiddenSize = accum.shape.elementCount
      if hiddenSize == 0 { return }
      let accAlloc = try device.lookupAllocation(accum.buffer)
      let pso = try pipelines.pipeline(named: "moe_reduce_weighted_f32")

      var offset = 0
      while offset < expertOutputs.count {
        let end = min(offset + 8, expertOutputs.count)
        let chunkOut = Array(expertOutputs[offset..<end])
        let chunkW = Array(weights[offset..<end])
        let count = chunkOut.count
        var allocs: [MetalDevice.Allocation] = []
        allocs.reserveCapacity(8)
        let fb = try device.lookupAllocation(chunkOut[0].buffer)
        var touched = [accum.buffer.id]
        for i in 0..<8 {
          if i < count {
            allocs.append(try device.lookupAllocation(chunkOut[i].buffer))
            touched.append(chunkOut[i].buffer.id)
          } else {
            allocs.append(fb)
          }
        }
        struct MoEReduceParams {
          var count: UInt32
          var hiddenSize: UInt32
          var accumOffset: UInt32
          var weights: (Float, Float, Float, Float, Float, Float, Float, Float)
          var offsets: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
        }
        var wArr = [Float](repeating: 0, count: 8)
        var oArr = [UInt32](repeating: 0, count: 8)
        for i in 0..<count {
          wArr[i] = chunkW[i]
          oArr[i] = UInt32(chunkOut[i].byteOffset / 4)
        }
        var pc = MoEReduceParams(
          count: UInt32(count),
          hiddenSize: UInt32(hiddenSize),
          accumOffset: UInt32(accum.byteOffset / 4),
          weights: (wArr[0], wArr[1], wArr[2], wArr[3], wArr[4], wArr[5], wArr[6], wArr[7]),
          offsets: (oArr[0], oArr[1], oArr[2], oArr[3], oArr[4], oArr[5], oArr[6], oArr[7])
        )
        try device.encodeCompute(
          label: "moe_reduce_weighted",
          pipeline: pso,
          gridGroups: MTLSize(width: (hiddenSize + 255) / 256, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: touched
        ) { enc in
          enc.setBuffer(accAlloc.mtlBuffer, offset: 0, index: 0)
          for i in 0..<8 {
            enc.setBuffer(allocs[i].mtlBuffer, offset: 0, index: 1 + i)
          }
          enc.setBytes(&pc, length: MemoryLayout<MoEReduceParams>.stride, index: 9)
        }
        offset = end
      }
    }
  }
#endif
