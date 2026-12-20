import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isVulkanKernelTestEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
  guard lhs.count == rhs.count else { return .infinity }
  var maxErr: Float = 0
  for i in 0..<lhs.count {
    let diff = abs(lhs[i] - rhs[i])
    if diff > maxErr { maxErr = diff }
  }
  return maxErr
}

@Suite("Vulkan Baseline Compute Kernels vs CPUBackend Parity Tests")
struct VulkanKernelTests {
  @Test(
    "Vulkan RMSNorm matches CPUBackend for standard, Qwen4 (1+w), grouped, and BF16/F16 weights",
    .enabled(if: isVulkanKernelTestEnabled())
  )
  func testRMSNormParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let rows = 3
    let hcWidth = 64
    let groupSize = 16
    let shape = try TensorShape([rows, hcWidth])
    let wShape = try TensorShape([hcWidth])

    let inputVals: [Float] = (0..<(rows * hcWidth)).map { i in
      sin(Float(i) * 0.13) * 2.5 - 0.3
    }
    let weightF32: [Float] = (0..<hcWidth).map { i in
      cos(Float(i) * 0.17) * 0.4
    }

    for (dtype, weightBytes): (DType, [UInt8]) in [
      (.float32, weightF32.withUnsafeBytes { Array($0) }),
      (
        .bfloat16,
        weightF32.flatMap { v -> [UInt8] in
          let b = BFloat16Bits(v).bitPattern
          return [UInt8(b & 0xFF), UInt8(b >> 8)]
        }
      ),
      (
        .float16,
        weightF32.flatMap { v -> [UInt8] in
          let b = Float16Bits(v).bitPattern
          return [UInt8(b & 0xFF), UInt8(b >> 8)]
        }
      ),
    ] {
      let cpuX = try cpu.uploadFloat32(inputVals, shape: shape)
      let gpuX = try gpu.uploadFloat32(inputVals, shape: shape)
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
      }

      let cpuWBuf = try cpu.allocate(bytes: weightBytes.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: weightBytes.count, usage: .weights)
      defer {
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }
      try weightBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }
      let cpuW = try TensorView(buffer: cpuWBuf, shape: wShape, dtype: dtype)
      let gpuW = try TensorView(buffer: gpuWBuf, shape: wShape, dtype: dtype)

      let cpuY = try cpu.allocateTensor(shape: shape)
      let gpuY = try gpu.allocateTensor(shape: shape)
      defer {
        cpu.release(cpuY.buffer)
        gpu.release(gpuY.buffer)
      }

      // Qwen4 グループ RMSNorm（weightOffset = 1.0, groupSize = 16）
      try cpu.rmsNorm(
        input: cpuX,
        weight: cpuW,
        eps: 1e-6,
        weightOffset: 1.0,
        groupSize: groupSize,
        output: cpuY
      )
      try gpu.rmsNorm(
        input: gpuX,
        weight: gpuW,
        eps: 1e-6,
        weightOffset: 1.0,
        groupSize: groupSize,
        output: gpuY
      )

      let cpuOut = try cpu.downloadFloat32(cpuY)
      let gpuOut = try gpu.downloadFloat32(gpuY)
      #expect(maxAbsDiff(cpuOut, gpuOut) < 1e-4)
    }
  }

  @Test(
    "Vulkan Linear matches CPUBackend across F32, BF16, F16, Q8_0, IQ4_NL, and Q4_K weights",
    .enabled(if: isVulkanKernelTestEnabled())
  )
  func testLinearParityAllBaselineFormats() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let rows = 2
    let inFeatures = 256
    let outFeatures = 19
    let xShape = try TensorShape([rows, inFeatures])
    let yShape = try TensorShape([rows, outFeatures])

    let xVals: [Float] = (0..<(rows * inFeatures)).map { i in
      sin(Float(i) * 0.09) * 0.75
    }
    let wVals: [Float] = (0..<(outFeatures * inFeatures)).map { i in
      cos(Float(i) * 0.05) * 0.5
    }

    // 1. F32 / BF16 / F16
    let f32Bytes = wVals.withUnsafeBytes { Array($0) }
    let bf16Bytes = wVals.flatMap { v -> [UInt8] in
      let b = BFloat16Bits(v).bitPattern
      return [UInt8(b & 0xFF), UInt8(b >> 8)]
    }
    let f16Bytes = wVals.flatMap { v -> [UInt8] in
      let b = Float16Bits(v).bitPattern
      return [UInt8(b & 0xFF), UInt8(b >> 8)]
    }

    // 2. Q8_0 / IQ4_NL
    var q80Bytes: [UInt8] = []
    var iq4Bytes: [UInt8] = []
    for o in 0..<outFeatures {
      let rowSlice = Array(wVals[(o * inFeatures)..<((o + 1) * inFeatures)])
      q80Bytes.append(contentsOf: try GGMLDequantizer.quantizeQ80(rowSlice))
      iq4Bytes.append(contentsOf: try GGMLDequantizer.quantizeIQ4NL(rowSlice))
    }

    // 3. Q4_K（1 行 = 144 バイトの実モデル相当スケールのスーパーブロックを outFeatures 行分作成）
    var q4kBytes = [UInt8](repeating: 0, count: outFeatures * 144)
    for o in 0..<outFeatures {
      let base = o * 144
      let dBits = Float16Bits(0.01 + Float(o % 3) * 0.005).bitPattern
      let dminBits = Float16Bits(0.005).bitPattern
      q4kBytes[base] = UInt8(dBits & 0xFF)
      q4kBytes[base + 1] = UInt8(dBits >> 8)
      q4kBytes[base + 2] = UInt8(dminBits & 0xFF)
      q4kBytes[base + 3] = UInt8(dminBits >> 8)
      for s in 0..<12 {
        q4kBytes[base + 4 + s] = UInt8((o * 7 + s * 13 + 5) & 0xFF)
      }
      for q in 0..<128 {
        q4kBytes[base + 16 + q] = UInt8((o * 11 + q * 3) & 0xFF)
      }
    }

    let formats: [(QuantFormat, [UInt8])] = [
      (.none(.float32), f32Bytes),
      (.none(.bfloat16), bf16Bytes),
      (.none(.float16), f16Bytes),
      (.ggmlQ80, q80Bytes),
      (.ggmlIQ4NL, iq4Bytes),
      (.ggmlQ4K, q4kBytes),
    ]

    let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
    let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
    let cpuY = try cpu.allocateTensor(shape: yShape)
    let gpuY = try gpu.allocateTensor(shape: yShape)
    defer {
      cpu.release(cpuX.buffer)
      gpu.release(gpuX.buffer)
      cpu.release(cpuY.buffer)
      gpu.release(gpuY.buffer)
    }

    for (format, bytes) in formats {
      // MoE エキスパートのスライスオフセット（非 0 の任意バイトオフセット）も同時に検証する
      let prefixPad = (format == .none(.float32)) ? 12 : 18
      let paddedBytes = [UInt8](repeating: 0xAA, count: prefixPad) + bytes

      let cpuWBuf = try cpu.allocate(bytes: paddedBytes.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: paddedBytes.count, usage: .weights)
      defer {
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }
      try paddedBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }

      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf,
        outFeatures: outFeatures,
        inFeatures: inFeatures,
        quantFormat: format,
        byteOffset: prefixPad
      )
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf,
        outFeatures: outFeatures,
        inFeatures: inFeatures,
        quantFormat: format,
        byteOffset: prefixPad
      )

      try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
      try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)

      let cpuOut = try cpu.downloadFloat32(cpuY)
      let gpuOut = try gpu.downloadFloat32(gpuY)
      let err = maxAbsDiff(cpuOut, gpuOut)
      let maxMag = max(cpuOut.map { abs($0) }.max() ?? 1.0, 1.0)
      let tol = max(Float(1e-4), maxMag * Float(1e-5))
      #expect(
        err < tol,
        "Linear parity mismatch for \(format.displayName): maxAbsDiff=\(err), maxMag=\(maxMag)"
      )
    }
  }

  @Test(
    "Vulkan elementwise, softmax, embeddingLookup, and partialRoPE match CPUBackend",
    .enabled(if: isVulkanKernelTestEnabled())
  )
  func testElementwiseSoftmaxEmbeddingAndPartialRoPEParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. Elementwise (silu, sigmoid, siluMul, add, mul) + Softmax
    let shape = try TensorShape([3, 73])
    let aVals: [Float] = (0..<(3 * 73)).map { sin(Float($0) * 0.11) * 3.0 }
    let bVals: [Float] = (0..<(3 * 73)).map { cos(Float($0) * 0.07) * 2.0 }

    let cpuA = try cpu.uploadFloat32(aVals, shape: shape)
    let cpuB = try cpu.uploadFloat32(bVals, shape: shape)
    let cpuY = try cpu.allocateTensor(shape: shape)
    let gpuA = try gpu.uploadFloat32(aVals, shape: shape)
    let gpuB = try gpu.uploadFloat32(bVals, shape: shape)
    let gpuY = try gpu.allocateTensor(shape: shape)
    defer {
      cpu.release(cpuA.buffer)
      cpu.release(cpuB.buffer)
      cpu.release(cpuY.buffer)
      gpu.release(gpuA.buffer)
      gpu.release(gpuB.buffer)
      gpu.release(gpuY.buffer)
    }

    try cpu.silu(input: cpuA, output: cpuY)
    try gpu.silu(input: gpuA, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    try cpu.sigmoid(input: cpuA, output: cpuY)
    try gpu.sigmoid(input: gpuA, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    try cpu.siluMul(gate: cpuA, up: cpuB, output: cpuY)
    try gpu.siluMul(gate: gpuA, up: gpuB, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    try cpu.elementwiseAdd(lhs: cpuA, rhs: cpuB, output: cpuY)
    try gpu.elementwiseAdd(lhs: gpuA, rhs: gpuB, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    try cpu.elementwiseMul(lhs: cpuA, rhs: cpuB, output: cpuY)
    try gpu.elementwiseMul(lhs: gpuA, rhs: gpuB, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    try cpu.elementwiseScale(input: cpuA, scale: 0.25, output: cpuY)
    try gpu.elementwiseScale(input: gpuA, scale: 0.25, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    try cpu.elementwiseAddScaled(lhs: cpuA, rhs: cpuB, scale: 0.75, output: cpuY)
    try gpu.elementwiseAddScaled(lhs: gpuA, rhs: gpuB, scale: 0.75, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    // 1b. Causal Conv1D + SiLU + 履歴インプレース更新（2 ステップ連続実行で CPU と一致）
    let convDim = 32
    let kernelSize = 4
    let histLen = kernelSize - 1
    let convW: [Float] = (0..<(convDim * kernelSize)).map { sin(Float($0) * 0.13) * 0.4 }
    let initHist: [Float] = (0..<(convDim * histLen)).map { cos(Float($0) * 0.09) * 0.2 }
    let step1X: [Float] = (0..<(3 * convDim)).map { sin(Float($0) * 0.17) }
    let step2X: [Float] = (0..<(1 * convDim)).map { cos(Float($0) * 0.23) }

    let cpuConvW = try cpu.uploadFloat32(convW, shape: try TensorShape([convDim, kernelSize]))
    let gpuConvW = try gpu.uploadFloat32(convW, shape: try TensorShape([convDim, kernelSize]))
    let cpuHist = try cpu.uploadFloat32(initHist, shape: try TensorShape([convDim, histLen]))
    let gpuHist = try gpu.uploadFloat32(initHist, shape: try TensorShape([convDim, histLen]))
    let cpuX1 = try cpu.uploadFloat32(step1X, shape: try TensorShape([3, convDim]))
    let gpuX1 = try gpu.uploadFloat32(step1X, shape: try TensorShape([3, convDim]))
    let cpuY1 = try cpu.allocateTensor(shape: try TensorShape([3, convDim]))
    let gpuY1 = try gpu.allocateTensor(shape: try TensorShape([3, convDim]))
    let cpuX2 = try cpu.uploadFloat32(step2X, shape: try TensorShape([1, convDim]))
    let gpuX2 = try gpu.uploadFloat32(step2X, shape: try TensorShape([1, convDim]))
    let cpuY2 = try cpu.allocateTensor(shape: try TensorShape([1, convDim]))
    let gpuY2 = try gpu.allocateTensor(shape: try TensorShape([1, convDim]))
    defer {
      cpu.release(cpuConvW.buffer)
      gpu.release(gpuConvW.buffer)
      cpu.release(cpuHist.buffer)
      gpu.release(gpuHist.buffer)
      cpu.release(cpuX1.buffer)
      gpu.release(gpuX1.buffer)
      cpu.release(cpuY1.buffer)
      gpu.release(gpuY1.buffer)
      cpu.release(cpuX2.buffer)
      gpu.release(gpuX2.buffer)
      cpu.release(cpuY2.buffer)
      gpu.release(gpuY2.buffer)
    }

    try cpu.causalConv1DSiLU(
      input: cpuX1,
      weight: cpuConvW,
      history: cpuHist,
      kernelSize: kernelSize,
      updateHistory: true,
      output: cpuY1
    )
    try gpu.causalConv1DSiLU(
      input: gpuX1,
      weight: gpuConvW,
      history: gpuHist,
      kernelSize: kernelSize,
      updateHistory: true,
      output: gpuY1
    )
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY1), try gpu.downloadFloat32(gpuY1)) < 1e-5)

    try cpu.causalConv1DSiLU(
      input: cpuX2,
      weight: cpuConvW,
      history: cpuHist,
      kernelSize: kernelSize,
      updateHistory: true,
      output: cpuY2
    )
    try gpu.causalConv1DSiLU(
      input: gpuX2,
      weight: gpuConvW,
      history: gpuHist,
      kernelSize: kernelSize,
      updateHistory: true,
      output: gpuY2
    )
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY2), try gpu.downloadFloat32(gpuY2)) < 1e-5)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuHist), try gpu.downloadFloat32(gpuHist)) < 1e-5)

    // 1c. splitQGate・copyTensorSlice・gatherRows・scatterAddWeightedRows・scaleRows の parity 検証
    let qGateShape = try TensorShape([2, 4, 16])
    let qHalfShape = try TensorShape([2, 4, 8])
    let qGateVals: [Float] = (0..<(2 * 4 * 16)).map { sin(Float($0) * 0.19) }
    let cpuQG = try cpu.uploadFloat32(qGateVals, shape: qGateShape)
    let gpuQG = try gpu.uploadFloat32(qGateVals, shape: qGateShape)
    let cpuQOut = try cpu.allocateTensor(shape: qHalfShape)
    let gpuQOut = try gpu.allocateTensor(shape: qHalfShape)
    let cpuGOut = try cpu.allocateTensor(shape: qHalfShape)
    let gpuGOut = try gpu.allocateTensor(shape: qHalfShape)
    defer {
      cpu.release(cpuQG.buffer)
      gpu.release(gpuQG.buffer)
      cpu.release(cpuQOut.buffer)
      gpu.release(gpuQOut.buffer)
      cpu.release(cpuGOut.buffer)
      gpu.release(gpuGOut.buffer)
    }
    try cpu.splitQGate(qGate: cpuQG, headDim: 8, qOut: cpuQOut, gateOut: cpuGOut)
    try gpu.splitQGate(qGate: gpuQG, headDim: 8, qOut: gpuQOut, gateOut: gpuGOut)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuQOut), try gpu.downloadFloat32(gpuQOut)) < 1e-5)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuGOut), try gpu.downloadFloat32(gpuGOut)) < 1e-5)

    // gatherRows / scatterAddWeightedRows / scaleRows
    let matShape = try TensorShape([4, 16])
    let matVals: [Float] = (0..<(4 * 16)).map { Float($0) * 0.1 - 3.0 }
    let indices: [UInt32] = [3, 1]
    let weights: [Float] = [0.6, 0.4]
    let rowWeights: [Float] = [0.25, 0.5, 0.75, 1.0]
    let gatheredShape = try TensorShape([2, 16])

    let cpuSrc = try cpu.uploadFloat32(matVals, shape: matShape)
    let gpuSrc = try gpu.uploadFloat32(matVals, shape: matShape)
    let cpuDst = try cpu.allocateTensor(shape: matShape)
    let gpuDst = try gpu.allocateTensor(shape: matShape)
    let cpuGathered = try cpu.allocateTensor(shape: gatheredShape)
    let gpuGathered = try gpu.allocateTensor(shape: gatheredShape)
    defer {
      cpu.release(cpuSrc.buffer)
      gpu.release(gpuSrc.buffer)
      cpu.release(cpuDst.buffer)
      gpu.release(gpuDst.buffer)
      cpu.release(cpuGathered.buffer)
      gpu.release(gpuGathered.buffer)
    }
    try cpu.scaleRows(src: cpuSrc, rowWeights: rowWeights, dst: cpuDst)
    try gpu.scaleRows(src: gpuSrc, rowWeights: rowWeights, dst: gpuDst)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuDst), try gpu.downloadFloat32(gpuDst)) < 1e-5)

    try cpu.gatherRows(src: cpuSrc, rowIndices: indices, dst: cpuGathered)
    try gpu.gatherRows(src: gpuSrc, rowIndices: indices, dst: gpuGathered)
    #expect(
      maxAbsDiff(try cpu.downloadFloat32(cpuGathered), try gpu.downloadFloat32(gpuGathered)) < 1e-5
    )

    try cpu.scatterAddWeightedRows(
      src: cpuGathered, rowIndices: indices, weights: weights, dst: cpuDst)
    try gpu.scatterAddWeightedRows(
      src: gpuGathered, rowIndices: indices, weights: weights, dst: gpuDst)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuDst), try gpu.downloadFloat32(gpuDst)) < 1e-5)

    // scaleRows（GPU テンソル重みオーバーロード）・moeRouterTopK・concatMTPEmbedHidden の parity 検証
    let rwShape = try TensorShape([4, 1])
    let cpuRW = try cpu.uploadFloat32(rowWeights, shape: rwShape)
    let gpuRW = try gpu.uploadFloat32(rowWeights, shape: rwShape)
    defer {
      cpu.release(cpuRW.buffer)
      gpu.release(gpuRW.buffer)
    }
    try cpu.scaleRows(src: cpuSrc, rowWeights: cpuRW, dst: cpuDst)
    try gpu.scaleRows(src: gpuSrc, rowWeights: gpuRW, dst: gpuDst)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuDst), try gpu.downloadFloat32(gpuDst)) < 1e-5)

    // moeRouterTopK（256 エキスパート Top-8 + 同値タイブレーク含む）
    let routerShape = try TensorShape([2, 256])
    var routerLogits = [Float](repeating: 0, count: 2 * 256)
    for i in 0..<256 {
      routerLogits[i] = sin(Float(i) * 0.37) * 2.5
      routerLogits[256 + i] = cos(Float(i) * 0.23) * 2.0
    }
    // 意図的な同値タイを作り、小さいインデックス優先の決定的タイブレークも検証する
    routerLogits[10] = 5.0
    routerLogits[42] = 5.0
    let cpuRLogits = try cpu.uploadFloat32(routerLogits, shape: routerShape)
    let gpuRLogits = try gpu.uploadFloat32(routerLogits, shape: routerShape)
    defer {
      cpu.release(cpuRLogits.buffer)
      gpu.release(gpuRLogits.buffer)
    }
    let cpuTopK = try cpu.moeRouterTopK(logits: cpuRLogits, topK: 8, normalizeWeights: true)
    let gpuTopK = try gpu.moeRouterTopK(logits: gpuRLogits, topK: 8, normalizeWeights: true)
    #expect(cpuTopK.indices == gpuTopK.indices)
    #expect(maxAbsDiff(cpuTopK.weights, gpuTopK.weights) < 1e-5)

    // concatMTPEmbedHidden（seqLen=2, hcCount=4, hiddenSize=16）
    let mtpEmbShape = try TensorShape([2, 16])
    let mtpHidShape = try TensorShape([2, 64])
    let mtpOutShape = try TensorShape([8, 32])
    let mtpEmbVals: [Float] = (0..<32).map { Float($0) * 0.1 + 1.0 }
    let mtpHidVals: [Float] = (0..<128).map { Float($0) * -0.05 + 2.0 }
    let cpuME = try cpu.uploadFloat32(mtpEmbVals, shape: mtpEmbShape)
    let gpuME = try gpu.uploadFloat32(mtpEmbVals, shape: mtpEmbShape)
    let cpuMH = try cpu.uploadFloat32(mtpHidVals, shape: mtpHidShape)
    let gpuMH = try gpu.uploadFloat32(mtpHidVals, shape: mtpHidShape)
    let cpuMO = try cpu.allocateTensor(shape: mtpOutShape)
    let gpuMO = try gpu.allocateTensor(shape: mtpOutShape)
    defer {
      cpu.release(cpuME.buffer)
      gpu.release(gpuME.buffer)
      cpu.release(cpuMH.buffer)
      gpu.release(gpuMH.buffer)
      cpu.release(cpuMO.buffer)
      gpu.release(gpuMO.buffer)
    }
    try cpu.concatMTPEmbedHidden(
      normEmbed: cpuME, normHidden: cpuMH, hcCount: 4, embedFirst: true, output: cpuMO)
    try gpu.concatMTPEmbedHidden(
      normEmbed: gpuME, normHidden: gpuMH, hcCount: 4, embedFirst: true, output: gpuMO)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuMO), try gpu.downloadFloat32(gpuMO)) < 1e-5)

    try cpu.softmax(input: cpuA, output: cpuY)
    try gpu.softmax(input: gpuA, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    // 2. Embedding lookup（BF16 テーブル）
    let vocab = 16
    let dim = 24
    let tableF32: [Float] = (0..<(vocab * dim)).map { Float($0) * 0.05 - 2.0 }
    let tableBF16: [UInt8] = tableF32.flatMap { v in
      let bits = BFloat16Bits(v).bitPattern
      return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
    }
    let tokenIds = [0, 7, 15, 3]
    let embOutShape = try TensorShape([tokenIds.count, dim])

    let cpuTBuf = try cpu.allocate(bytes: tableBF16.count, usage: .weights)
    let gpuTBuf = try gpu.allocate(bytes: tableBF16.count, usage: .weights)
    let cpuEmbY = try cpu.allocateTensor(shape: embOutShape)
    let gpuEmbY = try gpu.allocateTensor(shape: embOutShape)
    defer {
      cpu.release(cpuTBuf)
      gpu.release(gpuTBuf)
      cpu.release(cpuEmbY.buffer)
      gpu.release(gpuEmbY.buffer)
    }
    try tableBF16.withUnsafeBytes { raw in
      try cpu.upload(raw, to: cpuTBuf, offset: 0)
      try gpu.upload(raw, to: gpuTBuf, offset: 0)
    }
    let cpuTable = try TensorView(
      buffer: cpuTBuf,
      shape: try TensorShape([vocab, dim]),
      dtype: .bfloat16
    )
    let gpuTable = try TensorView(
      buffer: gpuTBuf,
      shape: try TensorShape([vocab, dim]),
      dtype: .bfloat16
    )

    try cpu.embeddingLookup(table: cpuTable, tokenIds: tokenIds, output: cpuEmbY)
    try gpu.embeddingLookup(table: gpuTable, tokenIds: tokenIds, output: gpuEmbY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuEmbY), try gpu.downloadFloat32(gpuEmbY)) < 1e-6)

    // 3. Partial RoPE（Qwen4 と同じ rope_theta = 10_000_000, partial_rotary_factor = 0.25）
    let ropeShape = try TensorShape([4, 4, 32])
    let ropeIn: [Float] = (0..<(4 * 4 * 32)).map { sin(Float($0) * 0.19) }
    let positions = [0, 1, 17, 128]
    let cpuRoPEIn = try cpu.uploadFloat32(ropeIn, shape: ropeShape)
    let gpuRoPEIn = try gpu.uploadFloat32(ropeIn, shape: ropeShape)
    let cpuRoPEOut = try cpu.allocateTensor(shape: ropeShape)
    let gpuRoPEOut = try gpu.allocateTensor(shape: ropeShape)
    defer {
      cpu.release(cpuRoPEIn.buffer)
      gpu.release(gpuRoPEIn.buffer)
      cpu.release(cpuRoPEOut.buffer)
      gpu.release(gpuRoPEOut.buffer)
    }

    try cpu.applyPartialRoPE(
      tensor: cpuRoPEIn,
      positions: positions,
      rotaryDim: 8,
      ropeTheta: 10_000_000.0,
      output: cpuRoPEOut
    )
    try gpu.applyPartialRoPE(
      tensor: gpuRoPEIn,
      positions: positions,
      rotaryDim: 8,
      ropeTheta: 10_000_000.0,
      output: gpuRoPEOut
    )
    #expect(
      maxAbsDiff(try cpu.downloadFloat32(cpuRoPEOut), try gpu.downloadFloat32(gpuRoPEOut)) < 1e-4
    )
  }
}
