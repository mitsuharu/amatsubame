import AmatsubameCore

import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif
extension ComputeBackend {
  // MARK: - Qwen4 固有演算の既定参照実装（CPUBackend 等でそのまま利用可能）

  public func elementwiseScale(input: TensorView, scale: Float, output: TensorView) throws {
    let vals = try downloadFloat32(input)
    let scaled = vals.map { $0 * scale }
    try scaled.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func elementwiseAddScaled(
    lhs: TensorView,
    rhs: TensorView,
    scale: Float,
    output: TensorView
  ) throws {
    let a = try downloadFloat32(lhs)
    let b = try downloadFloat32(rhs)
    var out = [Float](repeating: 0, count: a.count)
    for i in 0..<a.count {
      out[i] = a[i] + b[i] * scale
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func sigmoidMul(
    lhs: TensorView,
    gate: TensorView,
    output: TensorView
  ) throws {
    let a = try downloadFloat32(lhs)
    let g = try downloadFloat32(gate)
    guard a.count == g.count else {
      throw BackendError.shapeMismatch(
        operation: "sigmoidMul",
        expected: "\(lhs.shape)",
        actual: "\(gate.shape)"
      )
    }
    var out = [Float](repeating: 0, count: a.count)
    for i in 0..<a.count {
      out[i] = a[i] / (1.0 + expf(-g[i]))
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func splitQGate(
    qGate: TensorView,
    headDim: Int,
    qOut: TensorView,
    gateOut: TensorView
  ) throws {
    let vals = try downloadFloat32(qGate)
    let totalElems = qOut.shape.elementCount
    let headCount = totalElems / headDim
    var q = [Float](repeating: 0, count: totalElems)
    var g = [Float](repeating: 0, count: totalElems)
    for h in 0..<headCount {
      let srcBase = h * (headDim * 2)
      let dstBase = h * headDim
      for d in 0..<headDim {
        q[dstBase + d] = vals[srcBase + d]
        g[dstBase + d] = vals[srcBase + headDim + d]
      }
    }
    try q.withUnsafeBytes { try upload($0, to: qOut.buffer, offset: qOut.byteOffset) }
    try g.withUnsafeBytes { try upload($0, to: gateOut.buffer, offset: gateOut.byteOffset) }
  }

  public func copyTensorSlice(
    srcK: TensorView,
    srcV: TensorView?,
    dstK: DeviceBuffer,
    dstV: DeviceBuffer?,
    dstElementOffset: Int
  ) throws {
    try copyTensorSlice(
      srcK: srcK,
      srcV: srcV,
      dstK: dstK,
      dstV: dstV,
      dstElementOffset: dstElementOffset,
      dstDType: .float32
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
    func copyOne(src: TensorView, dst: DeviceBuffer) throws {
      switch (src.dtype, dstDType) {
      case (.float32, .float32):
        let vals = try downloadFloat32(src)
        try vals.withUnsafeBytes { try upload($0, to: dst, offset: dstElementOffset * 4) }
      case (.float32, .float16):
        let vals = try downloadFloat32(src)
        let f16Bits: [UInt16] = vals.map {
          Float16Bits(min(max($0, -65504.0), 65504.0)).bitPattern
        }
        try f16Bits.withUnsafeBytes { try upload($0, to: dst, offset: dstElementOffset * 2) }
      case (.float16, .float16):
        var raw = [UInt16](repeating: 0, count: src.shape.elementCount)
        try raw.withUnsafeMutableBytes {
          try download(from: src.buffer, offset: src.byteOffset, into: $0)
        }
        try raw.withUnsafeBytes { try upload($0, to: dst, offset: dstElementOffset * 2) }
      case (.float32, .int8):
        let headDim = src.shape.dimensions[src.shape.rank - 1]
        guard headDim > 0, headDim.isMultiple(of: 32), dstElementOffset.isMultiple(of: headDim)
        else {
          throw BackendError.shapeMismatch(
            operation: "copyTensorSlice.q8",
            expected: "headDim % 32 == 0 and dstElementOffset % headDim == 0",
            actual: "headDim=\(headDim), dstElementOffset=\(dstElementOffset)"
          )
        }
        let vals = try downloadFloat32(src)
        let packed = Q8KVBlockLayout.quantizeHeadRows(vals, headDim: headDim)
        let rowBytes = Q8KVBlockLayout.headRowBytes(headDim: headDim)
        let dstByteOffset = (dstElementOffset / headDim) * rowBytes
        try packed.withUnsafeBytes { try upload($0, to: dst, offset: dstByteOffset) }
      case (.int8, .int8):
        let headDim = src.shape.dimensions[src.shape.rank - 1]
        guard headDim > 0, headDim.isMultiple(of: 32), dstElementOffset.isMultiple(of: headDim)
        else {
          throw BackendError.shapeMismatch(
            operation: "copyTensorSlice.q8",
            expected: "headDim % 32 == 0 and dstElementOffset % headDim == 0",
            actual: "headDim=\(headDim), dstElementOffset=\(dstElementOffset)"
          )
        }
        let headRows = src.shape.elementCount / headDim
        let rowBytes = Q8KVBlockLayout.headRowBytes(headDim: headDim)
        var raw = [UInt8](repeating: 0, count: headRows * rowBytes)
        try raw.withUnsafeMutableBytes {
          try download(from: src.buffer, offset: src.byteOffset, into: $0)
        }
        let dstByteOffset = (dstElementOffset / headDim) * rowBytes
        try raw.withUnsafeBytes { try upload($0, to: dst, offset: dstByteOffset) }
      default:
        throw BackendError.unsupportedDType(operation: "copyTensorSlice", dtype: dstDType)
      }
    }
    try copyOne(src: srcK, dst: dstK)
    if let srcV, let dstV {
      try copyOne(src: srcV, dst: dstV)
    }
  }

  public func gatherRows(
    src: TensorView,
    rowIndices: [UInt32],
    dst: TensorView
  ) throws {
    let rowWidth = src.shape.dimensions[src.shape.rank - 1]
    let srcVals = try downloadFloat32(src)
    var dstVals = [Float](repeating: 0, count: rowIndices.count * rowWidth)
    for (i, rowIdx) in rowIndices.enumerated() {
      let sBase = Int(rowIdx) * rowWidth
      let dBase = i * rowWidth
      for d in 0..<rowWidth {
        dstVals[dBase + d] = srcVals[sBase + d]
      }
    }
    try dstVals.withUnsafeBytes { try upload($0, to: dst.buffer, offset: dst.byteOffset) }
  }

  public func scatterAddWeightedRows(
    src: TensorView,
    rowIndices: [UInt32],
    weights: [Float],
    dst: TensorView
  ) throws {
    let rowWidth = src.shape.dimensions[src.shape.rank - 1]
    let srcVals = try downloadFloat32(src)
    var dstVals = try downloadFloat32(dst)
    for (i, rowIdx) in rowIndices.enumerated() {
      let sBase = i * rowWidth
      let dBase = Int(rowIdx) * rowWidth
      let w = weights[i]
      for d in 0..<rowWidth {
        dstVals[dBase + d] += srcVals[sBase + d] * w
      }
    }
    try dstVals.withUnsafeBytes { try upload($0, to: dst.buffer, offset: dst.byteOffset) }
  }

  public func scaleRows(
    src: TensorView,
    rowWeights: [Float],
    dst: TensorView
  ) throws {
    let rowWidth = src.shape.dimensions[src.shape.rank - 1]
    let srcVals = try downloadFloat32(src)
    var dstVals = [Float](repeating: 0, count: srcVals.count)
    for (i, w) in rowWeights.enumerated() {
      let base = i * rowWidth
      for d in 0..<rowWidth {
        dstVals[base + d] = srcVals[base + d] * w
      }
    }
    try dstVals.withUnsafeBytes { try upload($0, to: dst.buffer, offset: dst.byteOffset) }
  }

  public func scaleRows(
    src: TensorView,
    rowWeights: TensorView,
    dst: TensorView
  ) throws {
    let weights = try downloadFloat32(rowWeights)
    try scaleRows(src: src, rowWeights: weights, dst: dst)
  }

  public func moeRouterTopK(
    logits: TensorView,
    topK: Int,
    normalizeWeights: Bool
  ) throws -> (indices: [Int], weights: [Float]) {
    let numExperts = logits.shape.dimensions[logits.shape.rank - 1]
    let seqLen = logits.shape.elementCount / max(numExperts, 1)
    let k = min(topK, numExperts)
    guard seqLen > 0, k > 0 else { return ([], []) }

    let rawLogits = try downloadFloat32(logits)
    var outIndices = [Int](repeating: 0, count: seqLen * k)
    var outWeights = [Float](repeating: 0, count: seqLen * k)

    for row in 0..<seqLen {
      let base = row * numExperts
      var maxVal = -Float.greatestFiniteMagnitude
      for e in 0..<numExperts {
        let v = rawLogits[base + e]
        if v > maxVal { maxVal = v }
      }
      var probs = [Float](repeating: 0, count: numExperts)
      var sumExp: Float = 0
      for e in 0..<numExperts {
        let ex = expf(rawLogits[base + e] - maxVal)
        probs[e] = ex
        sumExp += ex
      }
      let invSum: Float = sumExp > 0 ? (1.0 / sumExp) : 0
      for e in 0..<numExperts {
        probs[e] *= invSum
      }

      let ranked = (0..<numExperts).sorted { lhs, rhs in
        if rawLogits[base + lhs] != rawLogits[base + rhs] {
          return rawLogits[base + lhs] > rawLogits[base + rhs]
        }
        return lhs < rhs
      }
      var sumW: Float = 0
      for j in 0..<k {
        let idx = ranked[j]
        outIndices[row * k + j] = idx
        outWeights[row * k + j] = probs[idx]
        sumW += probs[idx]
      }
      if normalizeWeights && sumW > 0 {
        let invW = 1.0 / sumW
        for j in 0..<k {
          outWeights[row * k + j] *= invW
        }
      }
    }
    return (outIndices, outWeights)
  }

  public func moeRouterTopKAndHidden(
    logits: TensorView,
    hiddenStates: TensorView,
    topK: Int,
    normalizeWeights: Bool
  ) throws -> (indices: [Int], weights: [Float], hidden: [Float]) {
    let topKResult = try moeRouterTopK(
      logits: logits,
      topK: topK,
      normalizeWeights: normalizeWeights
    )
    let hidden = try downloadFloat32(hiddenStates)
    return (topKResult.indices, topKResult.weights, hidden)
  }

  public func concatMTPEmbedHidden(
    normEmbed: TensorView,
    normHidden: TensorView,
    hcCount: Int,
    embedFirst: Bool,
    output: TensorView
  ) throws {
    let seqLen = normEmbed.shape.dimensions[0]
    let hiddenSize = normEmbed.shape.dimensions[1]
    let eVals = try downloadFloat32(normEmbed)
    let hVals = try downloadFloat32(normHidden)
    var out = [Float](repeating: 0, count: seqLen * hcCount * 2 * hiddenSize)
    for t in 0..<seqLen {
      let eBase = t * hiddenSize
      for s in 0..<hcCount {
        let streamRow = t * hcCount + s
        let hBase = streamRow * hiddenSize
        let dBase = streamRow * 2 * hiddenSize
        if embedFirst {
          for d in 0..<hiddenSize {
            out[dBase + d] = eVals[eBase + d]
            out[dBase + hiddenSize + d] = hVals[hBase + d]
          }
        } else {
          for d in 0..<hiddenSize {
            out[dBase + d] = hVals[hBase + d]
            out[dBase + hiddenSize + d] = eVals[eBase + d]
          }
        }
      }
    }
    try out.withUnsafeBytes { try upload($0, to: output.buffer, offset: output.byteOffset) }
  }

  public func causalConv1DSiLU(
    input: TensorView,
    weight: TensorView,
    history: TensorView,
    kernelSize: Int,
    updateHistory: Bool,
    output: TensorView
  ) throws {
    let seqLen = input.shape.dimensions[0]
    let convDim = input.shape.dimensions[1]
    let histLen = max(0, kernelSize - 1)
    let rawX = try downloadFloat32(input)
    let w = try downloadFloat32(weight)
    var hist = histLen > 0 ? try downloadFloat32(history) : []
    let initialHist = hist
    var out = [Float](repeating: 0, count: seqLen * convDim)

    for c in 0..<convDim {
      let wBase = c * kernelSize
      let hBase = c * histLen
      for t in 0..<seqLen {
        var acc: Float = 0
        for k in 0..<kernelSize {
          let srcT = t - (kernelSize - 1 - k)
          let val: Float
          if srcT >= 0 {
            val = rawX[srcT * convDim + c]
          } else {
            let histIdx = histLen + srcT
            val = histIdx >= 0 ? initialHist[hBase + histIdx] : 0
          }
          acc += val * w[wBase + k]
        }
        out[t * convDim + c] = acc / (1.0 + expf(-acc))
      }
      if updateHistory && histLen > 0 {
        if seqLen >= histLen {
          for i in 0..<histLen {
            hist[hBase + i] = rawX[(seqLen - histLen + i) * convDim + c]
          }
        } else {
          let shift = seqLen
          for i in 0..<(histLen - shift) {
            hist[hBase + i] = initialHist[hBase + i + shift]
          }
          for i in 0..<shift {
            hist[hBase + (histLen - shift) + i] = rawX[i * convDim + c]
          }
        }
      }
    }

    if updateHistory && histLen > 0 {
      try hist.withUnsafeBytes { raw in
        try upload(raw, to: history.buffer, offset: history.byteOffset)
      }
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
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
    let seqLen = input.shape.dimensions[0]
    let convDim = input.shape.dimensions[1]
    if seqLen == 0 || convDim == 0 { return }
    if seqLen == 1 || snapshotHistories.isEmpty {
      try causalConv1DSiLU(
        input: input,
        weight: weight,
        history: history,
        kernelSize: kernelSize,
        updateHistory: updateHistory,
        output: output
      )
      return
    }
    let rowShape = try TensorShape([1, convDim])
    let rowBytes = convDim * 4
    for t in 0..<seqLen {
      let stepIn = try TensorView(
        buffer: input.buffer,
        shape: rowShape,
        dtype: .float32,
        byteOffset: input.byteOffset + t * rowBytes
      )
      let stepOut = try TensorView(
        buffer: output.buffer,
        shape: rowShape,
        dtype: .float32,
        byteOffset: output.byteOffset + t * rowBytes
      )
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
  }

  public func scaledSilu(input: TensorView, scale: Float, output: TensorView) throws {
    let vals = try downloadFloat32(input)
    var out = [Float](repeating: 0, count: vals.count)
    for i in 0..<vals.count {
      let s = vals[i] * scale
      out[i] = s / (1.0 + expf(-s))
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func scaledSigmoidScale(
    input: TensorView,
    preScale: Float,
    postScale: Float,
    output: TensorView
  ) throws {
    let vals = try downloadFloat32(input)
    var out = [Float](repeating: 0, count: vals.count)
    for i in 0..<vals.count {
      let s = vals[i] * preScale
      out[i] = postScale / (1.0 + expf(-s))
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func hyperConnectionSigmoidMulMean(
    logits: TensorView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws {
    let seqLen = output.shape.dimensions[0]
    let hiddenSize = output.shape.dimensions[1]
    let invHcCount: Float = 1.0 / Float(hcCount)
    let lVals = try downloadFloat32(logits)
    let nVals = try downloadFloat32(normed)
    var out = [Float](repeating: 0, count: seqLen * hiddenSize)
    for t in 0..<seqLen {
      let outBase = t * hiddenSize
      let inBase = t * hcCount * hiddenSize
      for s in 0..<hcCount {
        let sBase = inBase + s * hiddenSize
        for d in 0..<hiddenSize {
          let sig = 1.0 / (1.0 + expf(-lVals[sBase + d]))
          out[outBase + d] += sig * nVals[sBase + d] * invHcCount
        }
      }
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func hyperConnectionUpSigmoidMulMean(
    downAct: TensorView,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws {
    let upRaw = try allocateTensor(shape: normed.shape)
    defer { release(upRaw.buffer) }
    try linear(input: downAct, weight: upWeight, output: upRaw)
    try hyperConnectionSigmoidMulMean(
      logits: upRaw,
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
    if downScale > 0.0 {
      let downAct = try allocateTensor(shape: downInput.shape)
      defer { release(downAct.buffer) }
      try scaledSilu(input: downInput, scale: downScale, output: downAct)
      try hyperConnectionUpSigmoidMulMean(
        downAct: downAct,
        upWeight: upWeight,
        normed: normed,
        hcCount: hcCount,
        output: output
      )
    } else {
      try hyperConnectionUpSigmoidMulMean(
        downAct: downInput,
        upWeight: upWeight,
        normed: normed,
        hcCount: hcCount,
        output: output
      )
    }
  }

  public func moeReduceWeighted(
    accum: TensorView,
    expertOutputs: [TensorView],
    weights: [Float]
  ) throws {
    for (outView, w) in zip(expertOutputs, weights) {
      try elementwiseAddScaled(lhs: accum, rhs: outView, scale: w, output: accum)
    }
  }

  public func hyperConnectionStreamMean(
    weighted: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws {
    let seqLen = output.shape.dimensions[0]
    let hiddenSize = output.shape.dimensions[1]
    let invHcCount: Float = 1.0 / Float(hcCount)
    let weightedValues = try downloadFloat32(weighted)
    var mixedValues = [Float](repeating: 0, count: seqLen * hiddenSize)
    for t in 0..<seqLen {
      let outBase = t * hiddenSize
      for stream in 0..<hcCount {
        let inBase = (t * hcCount + stream) * hiddenSize
        for d in 0..<hiddenSize {
          mixedValues[outBase + d] += weightedValues[inBase + d]
        }
      }
      for d in 0..<hiddenSize {
        mixedValues[outBase + d] *= invHcCount
      }
    }
    try mixedValues.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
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
      preScale: 1.0,
      postScale: 0.0,
      output: output
    )
  }

  public func hyperConnectionUpSigmoidMulMeanWithQ81Strided(
    combinedInput: TensorView,
    inFeatures: Int,
    downScale: Float,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws -> DeviceBuffer? {
    nil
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
    false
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
    let seqLen = blockOutput.shape.dimensions[0]
    let hcCount = injectionWeights.shape.dimensions[1]
    if injectionWeightRowStride == hcCount || seqLen <= 1 {
      try hyperConnectionStreamInject(
        residual: residual,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        preScale: preScale,
        postScale: postScale,
        output: output
      )
      return
    }
    let hiddenSize = blockOutput.shape.dimensions[1]
    var outValues = try downloadFloat32(residual)
    let blockValues = try downloadFloat32(blockOutput)
    let totalWeightFloats = (seqLen - 1) * injectionWeightRowStride + hcCount
    let rawView = try TensorView(
      buffer: injectionWeights.buffer,
      shape: try TensorShape([totalWeightFloats]),
      dtype: .float32,
      byteOffset: injectionWeights.byteOffset
    )
    let weights = try downloadFloat32(rawView)
    for t in 0..<seqLen {
      let blockBase = t * hiddenSize
      let weightBase = t * injectionWeightRowStride
      for stream in 0..<hcCount {
        let raw = weights[weightBase + stream]
        let scale = postScale > 0.0 ? (postScale / (1.0 + expf(-raw * preScale))) : raw
        let outBase = (t * hcCount + stream) * hiddenSize
        for d in 0..<hiddenSize {
          outValues[outBase + d] += blockValues[blockBase + d] * scale
        }
      }
    }
    try outValues.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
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
    let seqLen = blockOutput.shape.dimensions[0]
    let hcCount = injectionWeights.shape.dimensions[1]
    if injectionWeightRowStride == hcCount || seqLen <= 1 {
      try hyperConnectionStreamInjectAndRMSNorm(
        residual: residual,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        preScale: preScale,
        postScale: postScale,
        normWeight: normWeight,
        eps: eps,
        weightOffset: weightOffset,
        outResidual: outResidual,
        outNormed: outNormed
      )
      return
    }
    try hyperConnectionStreamInject(
      residual: residual,
      blockOutput: blockOutput,
      injectionWeights: injectionWeights,
      injectionWeightRowStride: injectionWeightRowStride,
      preScale: preScale,
      postScale: postScale,
      output: outResidual
    )
    let hiddenSize = blockOutput.shape.dimensions[1]
    try rmsNorm(
      input: outResidual,
      weight: normWeight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: hiddenSize,
      output: outNormed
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
    let seqLen = blockOutput.shape.dimensions[0]
    let hiddenSize = blockOutput.shape.dimensions[1]
    let hcCount = injectionWeights.shape.dimensions[1]
    var outValues = try downloadFloat32(residual)
    let blockValues = try downloadFloat32(blockOutput)
    let weights = try downloadFloat32(injectionWeights)
    for t in 0..<seqLen {
      let blockBase = t * hiddenSize
      let weightBase = t * hcCount
      for stream in 0..<hcCount {
        let raw = weights[weightBase + stream]
        let scale = postScale > 0.0 ? (postScale / (1.0 + expf(-raw * preScale))) : raw
        let outBase = (t * hcCount + stream) * hiddenSize
        for d in 0..<hiddenSize {
          outValues[outBase + d] += blockValues[blockBase + d] * scale
        }
      }
    }
    try outValues.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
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
    let hiddenSize = blockOutput.shape.dimensions[1]
    try hyperConnectionStreamInject(
      residual: residual,
      blockOutput: blockOutput,
      injectionWeights: injectionWeights,
      preScale: preScale,
      postScale: postScale,
      output: outResidual
    )
    try rmsNorm(
      input: outResidual,
      weight: normWeight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: hiddenSize,
      output: outNormed
    )
  }

  public func sigmoidScaleRows(
    src: TensorView,
    rowLogits: TensorView,
    dst: TensorView
  ) throws {
    let numRows = src.shape.dimensions[0]
    let rowWidth = src.shape.dimensions[src.shape.rank - 1]
    let srcVals = try downloadFloat32(src)
    let logits = try downloadFloat32(rowLogits)
    var out = [Float](repeating: 0, count: numRows * rowWidth)
    for r in 0..<numRows {
      let w = 1.0 / (1.0 + expf(-logits[r]))
      let base = r * rowWidth
      for d in 0..<rowWidth {
        out[base + d] = srcVals[base + d] * w
      }
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: dst.buffer, offset: dst.byteOffset)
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
    let normed = try allocateTensor(shape: input.shape)
    defer { release(normed.buffer) }
    try rmsNorm(
      input: input,
      weight: weight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: nil,
      output: normed
    )
    try siluMul(gate: gate, up: normed, output: output)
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
    if gateHeadsPerToken == 0 {
      try rmsNormSiLUMul(
        input: input,
        weight: weight,
        gate: gate,
        eps: eps,
        weightOffset: weightOffset,
        output: output
      )
      return
    }
    let rowWidth = input.shape.dimensions[input.shape.rank - 1]
    let numRows = input.shape.elementCount / max(rowWidth, 1)
    let tokenCount = numRows / gateHeadsPerToken
    let valueDim = gateHeadsPerToken * rowWidth
    let packedShape = try TensorShape([tokenCount, gateTokenStride])
    let rawAll = try downloadFloat32(
      TensorView(
        buffer: gate.buffer, shape: packedShape, dtype: .float32, byteOffset: gate.byteOffset))
    var denseGate = [Float](repeating: 0, count: numRows * rowWidth)
    for t in 0..<tokenCount {
      let srcBase = t * gateTokenStride
      let dstBase = t * valueDim
      for i in 0..<valueDim {
        denseGate[dstBase + i] = rawAll[srcBase + i]
      }
    }
    let denseView = try uploadFloat32(denseGate, shape: input.shape)
    defer { release(denseView.buffer) }
    try rmsNormSiLUMul(
      input: input,
      weight: weight,
      gate: denseView,
      eps: eps,
      weightOffset: weightOffset,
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
    let normed = try allocateTensor(shape: input.shape)
    defer { release(normed.buffer) }
    try rmsNorm(
      input: input,
      weight: weight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: nil,
      output: normed
    )
    try sigmoidMul(lhs: normed, gate: gate, output: output)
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
    if gateHeadsPerToken == 0 {
      try rmsNormSigmoidMul(
        input: input,
        weight: weight,
        gate: gate,
        eps: eps,
        weightOffset: weightOffset,
        output: output
      )
      return
    }
    let rowWidth = input.shape.dimensions[input.shape.rank - 1]
    let numRows = input.shape.elementCount / max(rowWidth, 1)
    let tokenCount = numRows / gateHeadsPerToken
    let valueDim = gateHeadsPerToken * rowWidth
    let packedShape = try TensorShape([tokenCount, gateTokenStride])
    let rawAll = try downloadFloat32(
      TensorView(
        buffer: gate.buffer, shape: packedShape, dtype: .float32, byteOffset: gate.byteOffset))
    var denseGate = [Float](repeating: 0, count: numRows * rowWidth)
    for t in 0..<tokenCount {
      let srcBase = t * gateTokenStride
      let dstBase = t * valueDim
      for i in 0..<valueDim {
        denseGate[dstBase + i] = rawAll[srcBase + i]
      }
    }
    let denseView = try uploadFloat32(denseGate, shape: input.shape)
    defer { release(denseView.buffer) }
    try rmsNormSigmoidMul(
      input: input,
      weight: weight,
      gate: denseView,
      eps: eps,
      weightOffset: weightOffset,
      output: output
    )
  }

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
    return false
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
    if gateHeadsPerToken == 0 {
      return try tryRMSNormSiLUMulLinear(
        input: input,
        weight: weight,
        gate: gate,
        eps: eps,
        weightOffset: weightOffset,
        useSigmoid: useSigmoid,
        outProj: outProj,
        output: output
      )
    }
    return false
  }

  public func hyperConnectionUpSigmoidMulMeanWithQ81(
    downInput: TensorView,
    downScale: Float,
    upWeight: MatrixWeightView,
    normed: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws -> DeviceBuffer? {
    return nil
  }

  public func tryLinearPreQuantized(
    q81Input: DeviceBuffer,
    rows: Int,
    weight: MatrixWeightView,
    output: TensorView
  ) throws -> Bool {
    return false
  }

  public func causalGQAAttention(
    q: TensorView,
    k: TensorView,
    v: TensorView,
    pastLen: Int,
    scale: Float,
    output: TensorView
  ) throws {
    let seqLen = q.shape.dimensions[0]
    let numHeads = q.shape.dimensions[1]
    let headDim = q.shape.dimensions[2]
    let totalKVLen = k.shape.dimensions[0]
    let numKVHeads = k.shape.dimensions[1]
    let gqaGroup = numHeads / numKVHeads

    func downloadKVAsFloat32(_ view: TensorView) throws -> [Float] {
      switch view.dtype {
      case .float32:
        return try downloadFloat32(view)
      case .float16:
        var bits = [UInt16](repeating: 0, count: view.shape.elementCount)
        try bits.withUnsafeMutableBytes {
          try download(from: view.buffer, offset: view.byteOffset, into: $0)
        }
        return bits.map { Float16Bits(bitPattern: $0).floatValue }
      case .int8:
        let headRows = view.shape.elementCount / headDim
        let rowBytes = Q8KVBlockLayout.headRowBytes(headDim: headDim)
        var raw = [UInt8](repeating: 0, count: headRows * rowBytes)
        try raw.withUnsafeMutableBytes {
          try download(from: view.buffer, offset: view.byteOffset, into: $0)
        }
        return raw.withUnsafeBytes {
          Q8KVBlockLayout.dequantizeHeadRows($0, headRows: headRows, headDim: headDim)
        }
      default:
        throw BackendError.unsupportedDType(operation: "causalGQAAttention", dtype: view.dtype)
      }
    }

    let qVals = try downloadFloat32(q)
    let kVals = try downloadKVAsFloat32(k)
    let vVals = try downloadKVAsFloat32(v)
    var attnOut = [Float](repeating: 0, count: seqLen * numHeads * headDim)

    for qIdx in 0..<seqLen {
      let validKeyCount = min(pastLen + qIdx + 1, totalKVLen)
      var scores = [Float](repeating: 0, count: validKeyCount)
      for h in 0..<numHeads {
        let kvHead = h / gqaGroup
        let qBase = (qIdx * numHeads + h) * headDim
        var maxScore = -Float.infinity
        for kIdx in 0..<validKeyCount {
          let kBase = (kIdx * numKVHeads + kvHead) * headDim
          var dot: Float = 0
          for d in 0..<headDim {
            dot += qVals[qBase + d] * kVals[kBase + d]
          }
          let s = dot * scale
          scores[kIdx] = s
          if s > maxScore { maxScore = s }
        }
        var sumExp: Float = 0
        for kIdx in 0..<validKeyCount {
          let e = expf(scores[kIdx] - maxScore)
          scores[kIdx] = e
          sumExp += e
        }
        let invSum = sumExp > 0 ? (1.0 / sumExp) : 0
        let outBase = (qIdx * numHeads + h) * headDim
        for kIdx in 0..<validKeyCount {
          let w = scores[kIdx] * invSum
          let vBase = (kIdx * numKVHeads + kvHead) * headDim
          for d in 0..<headDim {
            attnOut[outBase + d] += w * vVals[vBase + d]
          }
        }
      }
    }
    try attnOut.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func applyLogitPenalties(
    logits: TensorView,
    tokenIds: [UInt32],
    tokenCounts: [UInt32],
    rowAddedTokens: [UInt32],
    config: LogitPenaltyConfig
  ) throws {
    guard config.isActive else { return }
    guard logits.shape.rank == 2 else {
      throw BackendError.shapeMismatch(
        operation: "applyLogitPenalties",
        expected: "rank 2",
        actual: "\(logits.shape)"
      )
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
    if rows == 0 || vocabSize == 0 || tokenIds.isEmpty { return }

    var values = try downloadFloat32(logits)
    for row in 0..<rows {
      let rowBase = row * vocabSize
      let addedEnd = min(row, rowAddedTokens.count)
      for idx in 0..<tokenIds.count {
        let tok = Int(tokenIds[idx])
        guard tok >= 0 && tok < vocabSize else { continue }
        var cnt = Int(tokenCounts[idx])
        if addedEnd > 0 {
          let tokU32 = tokenIds[idx]
          for r in 0..<addedEnd where rowAddedTokens[r] == tokU32 {
            cnt += 1
          }
        }
        if cnt <= 0 { continue }
        var z = values[rowBase + tok]
        if config.repetitionPenalty != 1.0 {
          z = (z > 0) ? (z / config.repetitionPenalty) : (z * config.repetitionPenalty)
        }
        z -= config.frequencyPenalty * Float(cnt) + config.presencePenalty
        values[rowBase + tok] = z
      }
    }
    try values.withUnsafeBytes { raw in
      try upload(raw, to: logits.buffer, offset: logits.byteOffset)
    }
  }

  public func applyLogitBitmask(
    logits: TensorView,
    allowedBitmask: [UInt32]
  ) throws {
    guard logits.shape.rank == 2 else {
      throw BackendError.shapeMismatch(
        operation: "applyLogitBitmask",
        expected: "rank 2",
        actual: "\(logits.shape)"
      )
    }
    let rows = logits.shape.dimensions[0]
    let vocabSize = logits.shape.dimensions[1]
    if rows == 0 || vocabSize == 0 || allowedBitmask.isEmpty { return }
    var values = try downloadFloat32(logits)
    let wordCount = allowedBitmask.count
    for row in 0..<rows {
      let rowBase = row * vocabSize
      for tok in 0..<vocabSize {
        let wordIdx = tok >> 5
        let allowed = wordIdx < wordCount && ((allowedBitmask[wordIdx] >> (tok & 31)) & 1) != 0
        if !allowed {
          values[rowBase + tok] = -1.0e30
        }
      }
    }
    try values.withUnsafeBytes { raw in
      try upload(raw, to: logits.buffer, offset: logits.byteOffset)
    }
  }

  public func layerNorm(
    input: TensorView,
    weight: TensorView,
    bias: TensorView,
    eps: Float,
    output: TensorView
  ) throws {
    guard input.shape.rank == 2, output.shape == input.shape,
      weight.shape.rank == 1, bias.shape.rank == 1
    else {
      throw BackendError.shapeMismatch(
        operation: "layerNorm",
        expected: "input/output [rows, dim], weight/bias [dim]",
        actual: "\(input.shape), \(output.shape), \(weight.shape), \(bias.shape)"
      )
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

    let x = try downloadFloat32(input)
    let w = try downloadFloat32(weight)
    let b = try downloadFloat32(bias)
    var out = [Float](repeating: 0, count: rows * dim)
    let invDim = 1.0 / Float(dim)

    for r in 0..<rows {
      let base = r * dim
      var mean: Float = 0
      for c in 0..<dim { mean += x[base + c] }
      mean *= invDim
      var variance: Float = 0
      for c in 0..<dim {
        let d = x[base + c] - mean
        variance += d * d
      }
      let invStd = 1.0 / sqrtf(variance * invDim + eps)
      for c in 0..<dim {
        out[base + c] = ((x[base + c] - mean) * invStd) * w[c] + b[c]
      }
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func addBiasPostLinear(
    data: TensorView,
    bias: TensorView,
    residual: TensorView?,
    applyGELU: Bool
  ) throws {
    guard data.shape.rank == 2, bias.shape.rank == 1 else {
      throw BackendError.shapeMismatch(
        operation: "addBiasPostLinear",
        expected: "data [rows, cols], bias [cols]",
        actual: "\(data.shape), \(bias.shape)"
      )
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
      guard residual.shape == data.shape else {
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

    var vals = try downloadFloat32(data)
    let b = try downloadFloat32(bias)
    if let residual {
      var res = try downloadFloat32(residual)
      for r in 0..<rows {
        let base = r * cols
        for c in 0..<cols {
          res[base + c] += vals[base + c] + b[c]
        }
      }
      try res.withUnsafeBytes { raw in
        try upload(raw, to: residual.buffer, offset: residual.byteOffset)
      }
      return
    }

    if applyGELU {
      let kSqrt2OverPi: Float = 0.7978845608028654
      for r in 0..<rows {
        let base = r * cols
        for c in 0..<cols {
          let v = vals[base + c] + b[c]
          let inner = kSqrt2OverPi * (v + 0.044715 * v * v * v)
          vals[base + c] = 0.5 * v * (1.0 + tanhf(inner))
        }
      }
    } else {
      for r in 0..<rows {
        let base = r * cols
        for c in 0..<cols {
          vals[base + c] += b[c]
        }
      }
    }
    try vals.withUnsafeBytes { raw in
      try upload(raw, to: data.buffer, offset: data.byteOffset)
    }
  }

  public func visionRoPE2D(
    qkv: TensorView,
    cosTable: TensorView,
    sinTable: TensorView,
    numHeads: Int,
    headDim: Int
  ) throws {
    let embd = numHeads * headDim
    let halfDim = headDim / 2
    guard qkv.shape.rank == 2, qkv.shape.dimensions[1] == embd * 3,
      headDim % 2 == 0, cosTable.shape.rank == 2, sinTable.shape == cosTable.shape
    else {
      throw BackendError.shapeMismatch(
        operation: "visionRoPE2D",
        expected: "qkv [nPos, 3*embd], cos/sin [nPos, headDim/2]",
        actual: "\(qkv.shape), \(cosTable.shape), \(sinTable.shape)"
      )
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

    var buf = try downloadFloat32(qkv)
    let cosVals = try downloadFloat32(cosTable)
    let sinVals = try downloadFloat32(sinTable)
    let stride = embd * 3

    for t in 0..<nPos {
      let rowBase = t * stride
      let trigBase = t * halfDim
      for h in 0..<numHeads {
        let qBase = rowBase + h * headDim
        let kBase = rowBase + embd + h * headDim
        for i in 0..<halfDim {
          let c = cosVals[trigBase + i]
          let s = sinVals[trigBase + i]
          let q0 = buf[qBase + i]
          let q1 = buf[qBase + i + halfDim]
          buf[qBase + i] = q0 * c - q1 * s
          buf[qBase + i + halfDim] = q0 * s + q1 * c

          let k0 = buf[kBase + i]
          let k1 = buf[kBase + i + halfDim]
          buf[kBase + i] = k0 * c - k1 * s
          buf[kBase + i + halfDim] = k0 * s + k1 * c
        }
      }
    }
    try buf.withUnsafeBytes { raw in
      try upload(raw, to: qkv.buffer, offset: qkv.byteOffset)
    }
  }

  public func visionBidirectionalAttention(
    qkv: TensorView,
    output: TensorView,
    numHeads: Int,
    headDim: Int,
    scale: Float
  ) throws {
    let embd = numHeads * headDim
    guard qkv.shape.rank == 2, output.shape.rank == 2,
      qkv.shape.dimensions[1] == embd * 3,
      output.shape.dimensions[0] == qkv.shape.dimensions[0],
      output.shape.dimensions[1] == embd
    else {
      throw BackendError.shapeMismatch(
        operation: "visionBidirectionalAttention",
        expected: "qkv [nPos, 3*embd], output [nPos, embd]",
        actual: "\(qkv.shape), \(output.shape)"
      )
    }
    let nPos = qkv.shape.dimensions[0]
    if nPos == 0 || embd == 0 { return }

    let qkvVals = try downloadFloat32(qkv)
    let stride = embd * 3
    var out = [Float](repeating: 0, count: nPos * embd)
    var scores = [Float](repeating: 0, count: nPos)

    for h in 0..<numHeads {
      let hOff = h * headDim
      for i in 0..<nPos {
        let qBase = i * stride + hOff
        var maxScore = -Float.greatestFiniteMagnitude
        for j in 0..<nPos {
          let kBase = j * stride + embd + hOff
          var dot: Float = 0
          for d in 0..<headDim {
            dot += qkvVals[qBase + d] * qkvVals[kBase + d]
          }
          let s = dot * scale
          scores[j] = s
          if s > maxScore { maxScore = s }
        }
        var sumExp: Float = 0
        for j in 0..<nPos {
          let e = expf(scores[j] - maxScore)
          scores[j] = e
          sumExp += e
        }
        let invSum = 1.0 / max(sumExp, 1e-20)
        let oBase = i * embd + hOff
        for j in 0..<nPos {
          let w = scores[j] * invSum
          let vBase = j * stride + embd * 2 + hOff
          for d in 0..<headDim {
            out[oBase + d] += w * qkvVals[vBase + d]
          }
        }
      }
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func topKRows(
    logits: TensorView,
    k: Int,
    temperature: Float
  ) throws -> [TopKRowResult] {
    guard logits.shape.rank == 2 else {
      throw BackendError.shapeMismatch(
        operation: "topKRows",
        expected: "rank 2",
        actual: "\(logits.shape)"
      )
    }
    let rows = logits.shape.dimensions[0]
    let cols = logits.shape.dimensions[1]
    if rows == 0 || cols == 0 || k <= 0 { return [] }
    let effectiveK = min(k, cols)
    let invTemp: Float = temperature > 0 ? (1.0 / temperature) : 1.0
    let values = try downloadFloat32(logits)
    var results: [TopKRowResult] = []
    results.reserveCapacity(rows)

    for r in 0..<rows {
      let base = r * cols
      var maxScaled = -Float.infinity
      var sumExp: Float = 0
      var topIds: [Int] = []
      var topVals: [Float] = []
      topIds.reserveCapacity(effectiveK)
      topVals.reserveCapacity(effectiveK)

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
        if topVals.count < effectiveK {
          topVals.append(v)
          topIds.append(c)
          var p = topVals.count - 1
          while p > 0
            && (topVals[p] > topVals[p - 1]
              || (topVals[p] == topVals[p - 1] && topIds[p] < topIds[p - 1]))
          {
            topVals.swapAt(p, p - 1)
            topIds.swapAt(p, p - 1)
            p -= 1
          }
        } else {
          let lastIdx = effectiveK - 1
          if v > topVals[lastIdx] || (v == topVals[lastIdx] && c < topIds[lastIdx]) {
            topVals[lastIdx] = v
            topIds[lastIdx] = c
            var p = lastIdx
            while p > 0
              && (topVals[p] > topVals[p - 1]
                || (topVals[p] == topVals[p - 1] && topIds[p] < topIds[p - 1]))
            {
              topVals.swapAt(p, p - 1)
              topIds.swapAt(p, p - 1)
              p -= 1
            }
          }
        }
      }
      results.append(
        TopKRowResult(
          tokenIds: topIds, logits: topVals, maxScaled: maxScaled, sumExp: sumExp))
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

  public func splitLastDim(
    input: TensorView,
    firstCols: Int,
    firstSiluScale: Float,
    first: TensorView,
    second: TensorView
  ) throws {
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
    if rows == 0 || totalCols == 0 { return }
    let src = try downloadFloat32(input)
    var dstA = [Float](repeating: 0, count: rows * firstCols)
    var dstB = [Float](repeating: 0, count: rows * secondCols)
    for r in 0..<rows {
      let sBase = r * totalCols
      let aBase = r * firstCols
      let bBase = r * secondCols
      if firstSiluScale != 0.0 {
        for c in 0..<firstCols {
          let s = src[sBase + c] * firstSiluScale
          dstA[aBase + c] = s / (1.0 + expf(-s))
        }
      } else {
        for c in 0..<firstCols { dstA[aBase + c] = src[sBase + c] }
      }
      for c in 0..<secondCols { dstB[bBase + c] = src[sBase + firstCols + c] }
    }
    try dstA.withUnsafeBytes { try upload($0, to: first.buffer, offset: first.byteOffset) }
    try dstB.withUnsafeBytes { try upload($0, to: second.buffer, offset: second.byteOffset) }
  }

  public func linearSplitLastDim(
    input: TensorView,
    weight: MatrixWeightView,
    firstCols: Int,
    firstSiluScale: Float,
    first: TensorView,
    second: TensorView
  ) throws {
    guard input.shape.rank == 2 else {
      throw BackendError.shapeMismatch(
        operation: "linearSplitLastDim",
        expected: "rank 2",
        actual: "\(input.shape)"
      )
    }
    let rows = input.shape.dimensions[0]
    let combined = try allocateTensor(shape: try TensorShape([rows, weight.outFeatures]))
    defer { release(combined.buffer) }
    try linear(input: input, weight: weight, output: combined)
    try splitLastDim(
      input: combined,
      firstCols: firstCols,
      firstSiluScale: firstSiluScale,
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
    guard input.shape.rank == 2 else {
      throw BackendError.shapeMismatch(
        operation: "splitLastDim4",
        expected: "rank 2",
        actual: "\(input.shape)"
      )
    }
    let rows = input.shape.dimensions[0]
    let totalCols = input.shape.dimensions[1]
    let c0 = first.shape.dimensions[1]
    let c1 = second.shape.dimensions[1]
    let c2 = third.shape.dimensions[1]
    let c3 = fourth.shape.dimensions[1]
    guard first.shape.rank == 2, second.shape.rank == 2, third.shape.rank == 2,
      fourth.shape.rank == 2,
      first.shape.dimensions[0] == rows, second.shape.dimensions[0] == rows,
      third.shape.dimensions[0] == rows, fourth.shape.dimensions[0] == rows,
      c0 + c1 + c2 + c3 == totalCols
    else {
      throw BackendError.shapeMismatch(
        operation: "splitLastDim4",
        expected: "[\(rows), \(totalCols)] split into 4 rank-2 tensors",
        actual: "\(first.shape) + \(second.shape) + \(third.shape) + \(fourth.shape)"
      )
    }
    if rows == 0 || totalCols == 0 { return }
    let src = try downloadFloat32(input)
    var d0 = [Float](repeating: 0, count: rows * c0)
    var d1 = [Float](repeating: 0, count: rows * c1)
    var d2 = [Float](repeating: 0, count: rows * c2)
    var d3 = [Float](repeating: 0, count: rows * c3)
    for r in 0..<rows {
      let sBase = r * totalCols
      for c in 0..<c0 { d0[r * c0 + c] = src[sBase + c] }
      for c in 0..<c1 { d1[r * c1 + c] = src[sBase + c0 + c] }
      for c in 0..<c2 { d2[r * c2 + c] = src[sBase + c0 + c1 + c] }
      for c in 0..<c3 { d3[r * c3 + c] = src[sBase + c0 + c1 + c2 + c] }
    }
    try d0.withUnsafeBytes { try upload($0, to: first.buffer, offset: first.byteOffset) }
    try d1.withUnsafeBytes { try upload($0, to: second.buffer, offset: second.byteOffset) }
    try d2.withUnsafeBytes { try upload($0, to: third.buffer, offset: third.byteOffset) }
    try d3.withUnsafeBytes { try upload($0, to: fourth.buffer, offset: fourth.byteOffset) }
  }

  public func quantizedEmbeddingLookup(
    table: MatrixWeightView,
    tokenIds: [Int],
    output: TensorView
  ) throws {
    let vocabSize = table.outFeatures
    let dim = table.inFeatures
    guard output.dtype == .float32, output.shape.dimensions == [tokenIds.count, dim] else {
      throw BackendError.shapeMismatch(
        operation: "quantizedEmbeddingLookup",
        expected: "[\(tokenIds.count), \(dim)] float32",
        actual: "\(output.shape) \(output.dtype)"
      )
    }
    if tokenIds.isEmpty || dim == 0 { return }
    let rowBytes = try table.quantFormat.byteCount(forElementCount: dim)
    var rawRow = [UInt8](repeating: 0, count: rowBytes)
    var out = [Float](repeating: 0, count: tokenIds.count * dim)
    try out.withUnsafeMutableBufferPointer { outBuf in
      guard let outBase = outBuf.baseAddress else { return }
      for (idx, tokenId) in tokenIds.enumerated() {
        guard tokenId >= 0, tokenId < vocabSize else {
          throw BackendError.tokenIndexOutOfRange(tokenId: tokenId, vocabSize: vocabSize)
        }
        try rawRow.withUnsafeMutableBytes { dst in
          try download(
            from: table.buffer,
            offset: table.byteOffset + tokenId * rowBytes,
            into: dst
          )
        }
        try rawRow.withUnsafeBytes { src in
          try GGMLDequantizer.dequantizeRow(
            bytes: src,
            elementCount: dim,
            format: table.quantFormat,
            into: outBase + idx * dim
          )
        }
      }
    }
    try out.withUnsafeBytes { try upload($0, to: output.buffer, offset: output.byteOffset) }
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
    let qGateDim = numHeads * headDim * 2
    let kvDim = numKVHeads * headDim
    let rowStride = qGateDim + kvDim * 2
    guard qkvCombined.shape.rank == 2, qkvCombined.shape.dimensions[1] == rowStride else {
      throw BackendError.shapeMismatch(
        operation: "fusedAttnQKVSplitNormRoPE",
        expected: "[seqLen, \(rowStride)]",
        actual: "\(qkvCombined.shape)"
      )
    }
    let seqLen = qkvCombined.shape.dimensions[0]
    if seqLen == 0 { return }

    let qkv = try downloadFloat32(qkvCombined)
    let qw = try downloadFloat32(qNormWeight)
    let kw = try downloadFloat32(kNormWeight)

    var qRes = [Float](repeating: 0, count: seqLen * numHeads * headDim)
    var kRes = [Float](repeating: 0, count: seqLen * numKVHeads * headDim)
    var vRes = [Float](repeating: 0, count: seqLen * numKVHeads * headDim)
    var gRes = [Float](repeating: 0, count: seqLen * numHeads * headDim)

    let halfRot = rotaryDim / 2
    let logTheta = Float(log(ropeTheta))

    for t in 0..<seqLen {
      let rowBase = t * rowStride
      let pos = Float(posBase + t)

      for h in 0..<numHeads {
        let srcQ = rowBase + h * (headDim * 2)
        let srcG = srcQ + headDim
        let dstBase = (t * numHeads + h) * headDim
        var sumSq: Float = 0
        for d in 0..<headDim {
          let v = qkv[srcQ + d]
          sumSq += v * v
          gRes[dstBase + d] = qkv[srcG + d]
        }
        let invRms = 1.0 / sqrtf(sumSq / Float(headDim) + eps)
        for d in 0..<halfRot {
          let x0 = qkv[srcQ + d] * invRms * (weightOffset + qw[d])
          let x1 = qkv[srcQ + halfRot + d] * invRms * (weightOffset + qw[halfRot + d])
          let angle = pos * expf(-(Float(2 * d) / Float(rotaryDim)) * logTheta)
          let c = cosf(angle)
          let s = sinf(angle)
          qRes[dstBase + d] = x0 * c - x1 * s
          qRes[dstBase + halfRot + d] = x1 * c + x0 * s
        }
        for d in rotaryDim..<headDim {
          qRes[dstBase + d] = qkv[srcQ + d] * invRms * (weightOffset + qw[d])
        }
      }

      for kv in 0..<numKVHeads {
        let srcK = rowBase + qGateDim + kv * headDim
        let srcV = rowBase + qGateDim + kvDim + kv * headDim
        let dstBase = (t * numKVHeads + kv) * headDim
        var sumSq: Float = 0
        for d in 0..<headDim {
          let v = qkv[srcK + d]
          sumSq += v * v
          vRes[dstBase + d] = qkv[srcV + d]
        }
        let invRms = 1.0 / sqrtf(sumSq / Float(headDim) + eps)
        for d in 0..<halfRot {
          let x0 = qkv[srcK + d] * invRms * (weightOffset + kw[d])
          let x1 = qkv[srcK + halfRot + d] * invRms * (weightOffset + kw[halfRot + d])
          let angle = pos * expf(-(Float(2 * d) / Float(rotaryDim)) * logTheta)
          let c = cosf(angle)
          let s = sinf(angle)
          kRes[dstBase + d] = x0 * c - x1 * s
          kRes[dstBase + halfRot + d] = x1 * c + x0 * s
        }
        for d in rotaryDim..<headDim {
          kRes[dstBase + d] = qkv[srcK + d] * invRms * (weightOffset + kw[d])
        }
      }
    }

    try qRes.withUnsafeBytes { try upload($0, to: qOut.buffer, offset: qOut.byteOffset) }
    try kRes.withUnsafeBytes { try upload($0, to: kOut.buffer, offset: kOut.byteOffset) }
    try vRes.withUnsafeBytes { try upload($0, to: vOut.buffer, offset: vOut.byteOffset) }
    try gRes.withUnsafeBytes { try upload($0, to: gateOut.buffer, offset: gateOut.byteOffset) }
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
    let seqLen = convOut.shape.dimensions[0]
    if seqLen == 0 || numVHeads == 0 { return }
    if seqLen == 1 || snapshotStates.isEmpty {
      try gatedDeltaNetRecurrence(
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
        output: output
      )
      return
    }
    let convDim = convOut.shape.dimensions[1]
    let convRowShape = try TensorShape([1, convDim])
    let abRowShape = try TensorShape([1, numVHeads])
    let outRowShape = try TensorShape([numVHeads, headVDim])
    let convRowBytes = convDim * 4
    let abRowBytes = numVHeads * 4
    let outRowBytes = numVHeads * headVDim * 4
    for t in 0..<seqLen {
      let stepConv = try TensorView(
        buffer: convOut.buffer, shape: convRowShape, dtype: .float32,
        byteOffset: convOut.byteOffset + t * convRowBytes)
      let stepA = try TensorView(
        buffer: rawA.buffer, shape: abRowShape, dtype: .float32,
        byteOffset: rawA.byteOffset + t * abRowBytes)
      let stepB = try TensorView(
        buffer: rawB.buffer, shape: abRowShape, dtype: .float32,
        byteOffset: rawB.byteOffset + t * abRowBytes)
      let stepOut = try TensorView(
        buffer: output.buffer, shape: outRowShape, dtype: .float32,
        byteOffset: output.byteOffset + t * outRowBytes)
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
  }

  public var supportsStridedGatedDeltaNetConvStep: Bool {
    false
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
    false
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
    false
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
    state: TensorView,
    output: TensorView
  ) throws {
    try gatedDeltaNetRecurrence(
      convOut: convOut,
      rawA: rawA,
      rawB: rawB,
      aLog: aLog,
      dtBias: dtBias,
      numKHeads: numKHeads,
      numVHeads: numVHeads,
      headKDim: headKDim,
      headVDim: headVDim,
      tiledKeyHeads: false,
      state: state,
      output: output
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
    let seqLen = convOut.shape.dimensions[0]
    let keyDim = numKHeads * headKDim
    let valueDim = numVHeads * headVDim
    let convDim = keyDim * 2 + valueDim
    let gvaRepeat = numVHeads / numKHeads
    let qScale: Float = 1.0 / sqrtf(Float(headKDim))

    let convVals = try downloadFloat32(convOut)
    let aVals = try downloadFloat32(rawA)
    let bVals = try downloadFloat32(rawB)
    let aLogVals = try downloadFloat32(aLog)
    let dtBiasVals = try downloadFloat32(dtBias)
    var stateVals = try downloadFloat32(state)
    var coreOut = [Float](repeating: 0, count: seqLen * valueDim)
    var qVec = [Float](repeating: 0, count: headKDim)
    var kVec = [Float](repeating: 0, count: headKDim)
    var kvMem = [Float](repeating: 0, count: headVDim)

    for t in 0..<seqLen {
      let convBase = t * convDim
      let abBase = t * numVHeads
      let outTimeBase = t * valueDim
      for hv in 0..<numVHeads {
        // HF Safetensors は repeat_interleave（hv / gvaRepeat）、
        // GGUF は ggml_repeat_4d 準拠のタイル配置（hv % numKHeads）で V ヘッドが並ぶ。
        let hk = tiledKeyHeads ? (hv % numKHeads) : (hv / gvaRepeat)
        let qStart = convBase + hk * headKDim
        let kStart = convBase + keyDim + hk * headKDim
        let vStart = convBase + keyDim * 2 + hv * headVDim

        var qNormSq: Float = 0
        var kNormSq: Float = 0
        for d in 0..<headKDim {
          let qv = convVals[qStart + d]
          let kv = convVals[kStart + d]
          qNormSq += qv * qv
          kNormSq += kv * kv
        }
        let qInv = (1.0 / sqrtf(qNormSq + 1e-6)) * qScale
        let kInv = 1.0 / sqrtf(kNormSq + 1e-6)
        for d in 0..<headKDim {
          qVec[d] = convVals[qStart + d] * qInv
          kVec[d] = convVals[kStart + d] * kInv
        }

        let aPlusBias = aVals[abBase + hv] + dtBiasVals[hv]
        let softplus = aPlusBias > 20.0 ? aPlusBias : log1pf(expf(aPlusBias))
        let decay = expf(-expf(aLogVals[hv]) * softplus)
        let beta = 1.0 / (1.0 + expf(-bVals[abBase + hv]))

        let stateBase = hv * headKDim * headVDim
        for dv in 0..<headVDim { kvMem[dv] = 0 }
        for dk in 0..<headKDim {
          let rowBase = stateBase + dk * headVDim
          let kt = kVec[dk]
          for dv in 0..<headVDim {
            let decayed = stateVals[rowBase + dv] * decay
            stateVals[rowBase + dv] = decayed
            kvMem[dv] += decayed * kt
          }
        }
        let outHeadBase = outTimeBase + hv * headVDim
        for dk in 0..<headKDim {
          let rowBase = stateBase + dk * headVDim
          let kt = kVec[dk]
          let qt = qVec[dk]
          for dv in 0..<headVDim {
            let delta = (convVals[vStart + dv] - kvMem[dv]) * beta
            let updated = stateVals[rowBase + dv] + kt * delta
            stateVals[rowBase + dv] = updated
            coreOut[outHeadBase + dv] += updated * qt
          }
        }
      }
    }

    try stateVals.withUnsafeBytes { raw in
      try upload(raw, to: state.buffer, offset: state.byteOffset)
    }
    try coreOut.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func hyperConnectionExpandStreams(
    embeddings: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws {
    let seqLen = embeddings.shape.dimensions[0]
    let hiddenSize = embeddings.shape.dimensions[1]
    let src = try downloadFloat32(embeddings)
    var dst = [Float](repeating: 0, count: seqLen * hcCount * hiddenSize)
    for t in 0..<seqLen {
      let srcBase = t * hiddenSize
      for stream in 0..<hcCount {
        let dstBase = (t * hcCount + stream) * hiddenSize
        for d in 0..<hiddenSize {
          dst[dstBase + d] = src[srcBase + d]
        }
      }
    }
    try dst.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func pleGatedValue(
    keyNormed: TensorView,
    queryNormed: TensorView,
    value: TensorView,
    hcCount: Int,
    output: TensorView
  ) throws {
    let seqLen = value.shape.dimensions[0]
    let hiddenSize = value.shape.dimensions[1]
    let kVals = try downloadFloat32(keyNormed)
    let qVals = try downloadFloat32(queryNormed)
    let vVals = try downloadFloat32(value)
    let invSqrtH: Float = 1.0 / sqrtf(Float(hiddenSize))
    var out = [Float](repeating: 0, count: seqLen * hcCount * hiddenSize)
    for t in 0..<seqLen {
      let vBase = t * hiddenSize
      for stream in 0..<hcCount {
        let base = (t * hcCount + stream) * hiddenSize
        var dot: Float = 0
        for d in 0..<hiddenSize {
          dot += kVals[base + d] * qVals[base + d]
        }
        let rawGate = dot * invSqrtH
        let absClamped = max(abs(rawGate), 1e-6)
        let sign: Float = rawGate > 0 ? 1.0 : (rawGate < 0 ? -1.0 : 0.0)
        let shaped = sqrtf(absClamped) * sign
        let sigGate = 1.0 / (1.0 + expf(-shaped))
        for d in 0..<hiddenSize {
          out[base + d] = sigGate * vVals[vBase + d]
        }
      }
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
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
    let seqLen = input.shape.dimensions[0]
    let hcWidth = input.shape.dimensions[1]
    let histLen = history.shape.dimensions[1]
    let xVals = try downloadFloat32(input)
    let wVals = try downloadFloat32(weight)
    var hVals = try downloadFloat32(history)
    var out = try downloadFloat32(residual)
    let initialHist = hVals

    for c in 0..<hcWidth {
      let wBase = c * kernelSize
      let hBase = c * histLen
      for t in 0..<seqLen {
        var acc: Float = 0
        for k in 0..<kernelSize {
          let srcT = t - (kernelSize - 1 - k) * dilation
          let val: Float
          if srcT >= 0 {
            val = xVals[srcT * hcWidth + c]
          } else {
            let histIdx = histLen + srcT
            val = histIdx >= 0 ? initialHist[hBase + histIdx] : 0
          }
          acc += val * wVals[wBase + k]
        }
        out[t * hcWidth + c] += acc / (1.0 + expf(-acc))
      }
      if updateHistory && histLen > 0 {
        if seqLen >= histLen {
          for i in 0..<histLen {
            hVals[hBase + i] = xVals[(seqLen - histLen + i) * hcWidth + c]
          }
        } else {
          let shift = seqLen
          for i in 0..<(histLen - shift) {
            hVals[hBase + i] = initialHist[hBase + i + shift]
          }
          for i in 0..<shift {
            hVals[hBase + (histLen - shift) + i] = xVals[i * hcWidth + c]
          }
        }
      }
    }

    if updateHistory {
      try hVals.withUnsafeBytes { raw in
        try upload(raw, to: history.buffer, offset: history.byteOffset)
      }
    }
    try out.withUnsafeBytes { raw in
      try upload(raw, to: output.buffer, offset: output.byteOffset)
    }
  }

  public func argmaxRows(logits: TensorView) throws -> [Int] {
    guard logits.dtype == .float32, logits.shape.rank == 2 else {
      throw BackendError.shapeMismatch(
        operation: "argmaxRows",
        expected: "[rows, cols] float32",
        actual: "\(logits.shape) \(logits.dtype)"
      )
    }
    let rows = logits.shape.dimensions[0]
    let cols = logits.shape.dimensions[1]
    if rows == 0 || cols == 0 { return [] }
    let values = try downloadFloat32(logits)
    var result: [Int] = []
    result.reserveCapacity(rows)
    for r in 0..<rows {
      let base = r * cols
      var bestIdx = 0
      var bestVal = values[base]
      for c in 1..<cols {
        let v = values[base + c]
        if v > bestVal || (bestVal.isNaN && !v.isNaN) {
          bestVal = v
          bestIdx = c
        }
      }
      result.append(bestIdx)
    }
    return result
  }

  public func clearBuffer(_ buffer: DeviceBuffer, offset: Int, byteCount: Int) throws {
    let (end, overflow) = offset.addingReportingOverflow(byteCount)
    guard offset >= 0, byteCount >= 0, !overflow, end <= buffer.byteCount else {
      throw BackendError.outOfBoundsAccess(
        offset: offset,
        length: byteCount,
        capacity: buffer.byteCount
      )
    }
    if byteCount == 0 { return }
    let chunkSize = min(byteCount, 64 * 1024)
    let zeros = [UInt8](repeating: 0, count: chunkSize)
    try zeros.withUnsafeBytes { zeroRaw in
      var cursor = 0
      while cursor < byteCount {
        let n = min(chunkSize, byteCount - cursor)
        try upload(
          UnsafeRawBufferPointer(rebasing: zeroRaw[0..<n]),
          to: buffer,
          offset: offset + cursor
        )
        cursor += n
      }
    }
  }

  public func allocateZeroedTensor(
    shape: TensorShape,
    dtype: DType = .float32,
    usage: BufferUsage = .storage
  ) throws -> TensorView {
    let bytes = try shape.byteCount(dtype: dtype)
    let buffer = try allocate(bytes: bytes, usage: usage)
    do {
      try clearBuffer(buffer, offset: 0, byteCount: bytes)
      return try TensorView(buffer: buffer, shape: shape, dtype: dtype)
    } catch {
      release(buffer)
      throw error
    }
  }

  public func makeDraftQ4KWeight(
    from weight: MatrixWeightView,
    minFreeVRAMMarginBytes: UInt64
  ) throws -> MatrixWeightView? {
    nil
  }
}
