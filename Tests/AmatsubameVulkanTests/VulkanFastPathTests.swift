import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isVulkanFastPathEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
  guard lhs.count == rhs.count else { return .infinity }
  var best: Float = 0
  for i in 0..<lhs.count {
    let d = abs(lhs[i] - rhs[i])
    if d > best { best = d }
  }
  return best
}

@Suite("Vulkan Fast Paths (Cooperative Matrix Tensor Core & FP8 E4M3 Block-128) Tests")
struct VulkanFastPathTests {
  // MARK: - 全プラットフォーム Tier 1 ユニットテスト

  @Test("FP8E4M3Bits encodes and decodes normal, subnormal, max finite (448), and NaN accurately")
  func testFP8E4M3BitEncoding() {
    #expect(FP8E4M3Bits(0.0).floatValue == 0.0)
    #expect(FP8E4M3Bits(1.0).floatValue == 1.0)
    #expect(FP8E4M3Bits(-1.5).floatValue == -1.5)
    #expect(FP8E4M3Bits(448.0).floatValue == 448.0)
    #expect(FP8E4M3Bits(1000.0).floatValue == 448.0)
    #expect(FP8E4M3Bits(-1000.0).floatValue == -448.0)
    #expect(FP8E4M3Bits(bitPattern: 0x7F).floatValue.isNaN)
    #expect(FP8E4M3Bits(bitPattern: 0xFF).floatValue.isNaN)
    // 最小正の非正規化数: 2^(-9) = 1/512
    #expect(FP8E4M3Bits(bitPattern: 0x01).floatValue == 1.0 / 512.0)
  }

  @Test("VulkanKernelDispatcher routes Cooperative Matrix, FP8, and Baseline by capability")
  func testKernelDispatcherRoutingAndFP4Reservation() throws {
    let rtx4070Caps = DeviceCapabilities(
      deviceName: "NVIDIA GeForce RTX 4070",
      vramBytes: 12 * 1024 * 1024 * 1024,
      maxKernelTier: .nativeFP8,
      subgroupSize: 32,
      supportsFloat16: true,
      supportsBFloat16: true,
      supportsCooperativeMatrix: true,
      supportsFloat8: true,
      supportsFloat4: false
    )
    let rtxDispatcher = VulkanKernelDispatcher(
      capabilities: rtx4070Caps,
      cooperativeMatrixTile16Enabled: true
    )

    // Prefill GEMM (16 倍数) -> Cooperative Matrix Tensor Core 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 32,
        outFeatures: 64,
        inFeatures: 128,
        format: .none(.float16),
        byteOffset: 0
      ) == .cooperativeMatrixF16
    )
    // Decode GEMV (rows=1) -> Baseline FP16 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 1,
        outFeatures: 64,
        inFeatures: 128,
        format: .none(.float16),
        byteOffset: 0
      ) == .baselineHalf
    )
    // Q8_0 Prefill (rows >= 16, tileCount >= 32, inFeatures % 32 == 0, byteOffset % 2 == 0) -> Cooperative Matrix Q8_0 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 65,
        outFeatures: 973,
        inFeatures: 96,
        format: .ggmlQ80,
        byteOffset: 34
      ) == .cooperativeMatrixQ80
    )
    // Q8_0 低占有率形状 (tileCount < 32) または Decode (rows < 16) -> Baseline Q8_0 経路（dp4a へ委譲）
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 64,
        outFeatures: 256,
        inFeatures: 8192,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .baselineQ80
    )
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 15,
        outFeatures: 2048,
        inFeatures: 128,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .baselineQ80
    )
    // BF16 Prefill (rows >= 16, inFeatures % 2 == 0, byteOffset % 4 == 0) -> Cooperative Matrix BF16 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 19,
        outFeatures: 77,
        inFeatures: 70,
        format: .none(.bfloat16),
        byteOffset: 8
      ) == .cooperativeMatrixBF16
    )
    // BF16 byteOffset 非4倍数または Decode -> Baseline Half 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 32,
        outFeatures: 64,
        inFeatures: 128,
        format: .none(.bfloat16),
        byteOffset: 2
      ) == .baselineHalf
    )
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 4,
        outFeatures: 64,
        inFeatures: 128,
        format: .none(.bfloat16),
        byteOffset: 0
      ) == .baselineHalf
    )
    // Cooperative Matrix 無効時（Lavapipe 等）は Q8_0 / BF16 とも Baseline へフォールバック
    let fallbackDispatcher = VulkanKernelDispatcher(
      capabilities: rtx4070Caps,
      cooperativeMatrixTile16Enabled: false
    )
    #expect(
      try fallbackDispatcher.selectLinearKernel(
        rows: 64,
        outFeatures: 128,
        inFeatures: 256,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .baselineQ80
    )
    #expect(
      try fallbackDispatcher.selectLinearKernel(
        rows: 64,
        outFeatures: 128,
        inFeatures: 256,
        format: .none(.bfloat16),
        byteOffset: 0
      ) == .baselineHalf
    )
    // FP8 Block-128 -> FP8 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 1,
        outFeatures: 256,
        inFeatures: 256,
        format: .fp8Block128,
        byteOffset: 0
      ) == .fp8Block128
    )
    #expect(!rtxDispatcher.supportsNativeFP4Path)

    // 将来の Blackwell（FP4 対応）拡張スロット判定
    let blackwellCaps = DeviceCapabilities(
      deviceName: "Future Blackwell GPU",
      vramBytes: 16 * 1024 * 1024 * 1024,
      maxKernelTier: .nativeFP4,
      subgroupSize: 32,
      supportsFloat16: true,
      supportsBFloat16: true,
      supportsCooperativeMatrix: true,
      supportsFloat8: true,
      supportsFloat4: true
    )
    let blackwellDispatcher = VulkanKernelDispatcher(
      capabilities: blackwellCaps,
      cooperativeMatrixTile16Enabled: true
    )
    #expect(blackwellDispatcher.supportsNativeFP4Path)
  }

  // MARK: - Tier 3 Vulkan 実行テスト（Lavapipe + RTX 4070 実機）

  @Test(
    "Vulkan FP8 E4M3 block-128 Linear matches CPUBackend with 2D block scales and unscaled",
    .enabled(if: isVulkanFastPathEnabled())
  )
  func testFP8Block128LinearParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let rows = 3
    let outFeatures = 144  // 2 ブロック行 (128 + 16) をまたぐ境界形状
    let inFeatures = 256  // 2 ブロック列 (128 + 128)
    let xShape = try TensorShape([rows, inFeatures])
    let yShape = try TensorShape([rows, outFeatures])

    let xVals: [Float] = (0..<(rows * inFeatures)).map { sin(Float($0) * 0.07) * 0.5 }
    let wFloat: [Float] = (0..<(outFeatures * inFeatures)).map { i in
      let row = i / inFeatures
      let col = i % inFeatures
      // ブロックごとに異なるスケール分布を作って 2D スケール索引の正当性を検証する
      let blockGain: Float = (row >= 128 ? 2.5 : 0.4) * (col >= 128 ? 1.8 : 0.6)
      return cos(Float(i) * 0.03) * blockGain
    }
    let (fp8Weights, blockScales) = try GGMLDequantizer.quantizeFP8E4M3Block128(
      wFloat,
      rows: outFeatures,
      cols: inFeatures,
      blockRows: 128,
      blockCols: 128
    )

    let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
    let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
    let cpuY = try cpu.allocateTensor(shape: yShape)
    let gpuY = try gpu.allocateTensor(shape: yShape)
    let cpuWBuf = try cpu.allocate(bytes: fp8Weights.count, usage: .weights)
    let gpuWBuf = try gpu.allocate(bytes: fp8Weights.count, usage: .weights)
    let cpuSBuf = try cpu.allocate(
      bytes: blockScales.count * MemoryLayout<Float>.stride,
      usage: .weights
    )
    let gpuSBuf = try gpu.allocate(
      bytes: blockScales.count * MemoryLayout<Float>.stride,
      usage: .weights
    )
    defer {
      cpu.release(cpuX.buffer)
      gpu.release(gpuX.buffer)
      cpu.release(cpuY.buffer)
      gpu.release(gpuY.buffer)
      cpu.release(cpuWBuf)
      gpu.release(gpuWBuf)
      cpu.release(cpuSBuf)
      gpu.release(gpuSBuf)
    }

    try fp8Weights.withUnsafeBytes { raw in
      try cpu.upload(raw, to: cpuWBuf, offset: 0)
      try gpu.upload(raw, to: gpuWBuf, offset: 0)
    }
    try blockScales.withUnsafeBytes { raw in
      try cpu.upload(raw, to: cpuSBuf, offset: 0)
      try gpu.upload(raw, to: gpuSBuf, offset: 0)
    }

    // 1. 128x128 ブロック FP32 スケール付き
    let cpuW = try MatrixWeightView(
      buffer: cpuWBuf,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: .fp8Block128,
      scaleBuffer: cpuSBuf,
      scaleBlockRows: 128,
      scaleBlockCols: 128
    )
    let gpuW = try MatrixWeightView(
      buffer: gpuWBuf,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: .fp8Block128,
      scaleBuffer: gpuSBuf,
      scaleBlockRows: 128,
      scaleBlockCols: 128
    )

    try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
    try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
    let errScaled = maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY))
    #expect(errScaled < 1e-4, "FP8 block-128 scaled mismatch: \(errScaled)")

    // 2. スケールなし（scaleBuffer = nil）
    let cpuWNoScale = try MatrixWeightView(
      buffer: cpuWBuf,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: .fp8Block128
    )
    let gpuWNoScale = try MatrixWeightView(
      buffer: gpuWBuf,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: .fp8Block128
    )
    try cpu.linear(input: cpuX, weight: cpuWNoScale, output: cpuY)
    try gpu.linear(input: gpuX, weight: gpuWNoScale, output: gpuY)
    let cpuUnscaled = try cpu.downloadFloat32(cpuY)
    let gpuUnscaled = try gpu.downloadFloat32(gpuY)
    let errUnscaled = maxAbsDiff(cpuUnscaled, gpuUnscaled)
    let maxUnscaledMag = max(cpuUnscaled.map { abs($0) }.max() ?? 1.0, 1.0)
    let unscaledTol = max(Float(1e-4), maxUnscaledMag * Float(1e-5))
    #expect(
      errUnscaled < unscaledTol,
      "FP8 unscaled mismatch: err=\(errUnscaled), maxMag=\(maxUnscaledMag)"
    )
    #expect((gpu.dispatcher.dispatchStats()[.fp8Block128] ?? 0) >= 2)
  }

  @Test(
    "Vulkan Cooperative Matrix Tensor Core Prefill GEMM matches CPUBackend on RTX 4070 and falls back on Lavapipe",
    .enabled(if: isVulkanFastPathEnabled())
  )
  func testCooperativeMatrixPrefillGEMMParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let rows = 32
    let inFeatures = 128
    let outFeatures = 64
    let xShape = try TensorShape([rows, inFeatures])
    let yShape = try TensorShape([rows, outFeatures])

    // FP16 変換誤差を最小化して Tensor Core 累積との厳密な数値一致を検証する
    let xVals: [Float] = (0..<(rows * inFeatures)).map { i in
      Float16Bits(sin(Float(i) * 0.09) * 0.5).floatValue
    }
    let wVals: [Float] = (0..<(outFeatures * inFeatures)).map { i in
      cos(Float(i) * 0.05) * 0.4
    }
    let wF16Bytes: [UInt8] = wVals.flatMap { v in
      let bits = Float16Bits(v).bitPattern
      return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
    }

    let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
    let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
    let cpuY = try cpu.allocateTensor(shape: yShape)
    let gpuY = try gpu.allocateTensor(shape: yShape)
    let cpuWBuf = try cpu.allocate(bytes: wF16Bytes.count, usage: .weights)
    let gpuWBuf = try gpu.allocate(bytes: wF16Bytes.count, usage: .weights)
    defer {
      cpu.release(cpuX.buffer)
      gpu.release(gpuX.buffer)
      cpu.release(cpuY.buffer)
      gpu.release(gpuY.buffer)
      cpu.release(cpuWBuf)
      gpu.release(gpuWBuf)
    }

    try wF16Bytes.withUnsafeBytes { raw in
      try cpu.upload(raw, to: cpuWBuf, offset: 0)
      try gpu.upload(raw, to: gpuWBuf, offset: 0)
    }

    let cpuW = try MatrixWeightView(
      buffer: cpuWBuf,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: .none(.float16)
    )
    let gpuW = try MatrixWeightView(
      buffer: gpuWBuf,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: .none(.float16)
    )

    try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
    try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)

    let cpuOut = try cpu.downloadFloat32(cpuY)
    let gpuOut = try gpu.downloadFloat32(gpuY)
    let err = maxAbsDiff(cpuOut, gpuOut)
    #expect(err < 1e-3, "Prefill GEMM CPU vs Vulkan maxAbsDiff=\(err)")

    let stats = gpu.dispatcher.dispatchStats()
    if gpu.capabilities.deviceName.contains("RTX 4070") {
      // RTX 4070 実機では実際に VK_KHR_cooperative_matrix（Tensor Core）経路が走ったことを保証する
      #expect(gpu.device.cooperativeMatrixF16F32Tile16Enabled)
      #expect((stats[.cooperativeMatrixF16] ?? 0) >= 1)
    } else if !gpu.device.cooperativeMatrixF16F32Tile16Enabled {
      // Lavapipe 等の非対応環境では自動的に Baseline 経路へフォールバックすること
      #expect((stats[.baselineHalf] ?? 0) >= 1)
    }
  }

  @Test(
    "Vulkan fused HyperConnection kernels, Q8_0 pair-unrolled shader, downloadPair, and 2-slot async kickPendingWork match CPUBackend",
    .enabled(if: isVulkanFastPathEnabled())
  )
  func testFusedHyperConnectionAndAsyncKickParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let seqLen = 5
    let hcCount = 4
    let hiddenSize = 64
    let hcWidth = hcCount * hiddenSize
    let hcShape = try TensorShape([seqLen, hcWidth])
    let outShape = try TensorShape([seqLen, hiddenSize])

    let logitsVals: [Float] = (0..<(seqLen * hcWidth)).map { sin(Float($0) * 0.11) * 1.2 }
    let normedVals: [Float] = (0..<(seqLen * hcWidth)).map { cos(Float($0) * 0.07) * 0.8 }

    let cpuLogits = try cpu.uploadFloat32(logitsVals, shape: hcShape)
    let cpuNormed = try cpu.uploadFloat32(normedVals, shape: hcShape)
    let cpuScaledSilu = try cpu.allocateTensor(shape: hcShape)
    let cpuScaledSig = try cpu.allocateTensor(shape: hcShape)
    let cpuMix = try cpu.allocateTensor(shape: outShape)

    let gpuLogits = try gpu.uploadFloat32(logitsVals, shape: hcShape)
    let gpuNormed = try gpu.uploadFloat32(normedVals, shape: hcShape)
    let gpuScaledSilu = try gpu.allocateTensor(shape: hcShape)
    let gpuScaledSig = try gpu.allocateTensor(shape: hcShape)
    let gpuMix = try gpu.allocateTensor(shape: outShape)
    defer {
      for v in [cpuLogits, cpuNormed, cpuScaledSilu, cpuScaledSig, cpuMix] {
        cpu.release(v.buffer)
      }
      for v in [gpuLogits, gpuNormed, gpuScaledSilu, gpuScaledSig, gpuMix] {
        gpu.release(v.buffer)
      }
    }

    // 1. 融合単項カーネル + 非同期 kickPendingWork を挟んだ 2 スロット連続投入の検証
    try cpu.scaledSilu(input: cpuLogits, scale: 0.25, output: cpuScaledSilu)
    try cpu.scaledSigmoidScale(
      input: cpuLogits, preScale: 0.25, postScale: 2.0, output: cpuScaledSig)
    try cpu.hyperConnectionSigmoidMulMean(
      logits: cpuLogits, normed: cpuNormed, hcCount: hcCount, output: cpuMix)

    try gpu.scaledSilu(input: gpuLogits, scale: 0.25, output: gpuScaledSilu)
    try gpu.kickPendingWork()
    try gpu.scaledSigmoidScale(
      input: gpuLogits, preScale: 0.25, postScale: 2.0, output: gpuScaledSig)
    try gpu.kickPendingWork()
    try gpu.hyperConnectionSigmoidMulMean(
      logits: gpuLogits, normed: gpuNormed, hcCount: hcCount, output: gpuMix)

    // downloadPair で 2 バッファを一括取得して整合性を検証
    var gpuSiluOut = [Float](repeating: 0, count: hcShape.elementCount)
    var gpuMixOut = [Float](repeating: 0, count: outShape.elementCount)
    try gpuSiluOut.withUnsafeMutableBytes { d1 in
      try gpuMixOut.withUnsafeMutableBytes { d2 in
        try gpu.device.downloadPair(
          firstBuffer: gpuScaledSilu.buffer,
          firstOffset: 0,
          firstDest: d1,
          secondBuffer: gpuMix.buffer,
          secondOffset: 0,
          secondDest: d2
        )
      }
    }
    let gpuSigOut = try gpu.downloadFloat32(gpuScaledSig)

    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuScaledSilu), gpuSiluOut) < 1e-4)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuScaledSig), gpuSigOut) < 1e-4)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuMix), gpuMixOut) < 1e-4)

    // 2. Q8_0 ペア展開経路（偶数ブロック inFeatures=256、rows=1/5）と奇数ブロック経路（inFeatures=96、rows=1）
    for (rows, inFeatures) in [(1, 256), (5, 256), (1, 96)] {
      let outFeatures = 32
      let rowBytes = try QuantFormat.ggmlQ80.byteCount(forElementCount: inFeatures)
      var wBytes = [UInt8](repeating: 0, count: outFeatures * rowBytes)
      let scaleBits = Float16Bits(0.0625).bitPattern
      for o in 0..<outFeatures {
        for blk in 0..<(inFeatures / 32) {
          let base = o * rowBytes + blk * 34
          wBytes[base] = UInt8(scaleBits & 0xFF)
          wBytes[base + 1] = UInt8(scaleBits >> 8)
          for k in 0..<32 {
            let signedVal = Int8(((o * 7 + blk * 13 + k * 5) % 120) - 60)
            wBytes[base + 2 + k] = UInt8(bitPattern: signedVal)
          }
        }
      }
      let xVals: [Float] = (0..<(rows * inFeatures)).map { sin(Float($0) * 0.05) * 0.6 }
      let xShape = try TensorShape([rows, inFeatures])
      let yShape = try TensorShape([rows, outFeatures])

      let cX = try cpu.uploadFloat32(xVals, shape: xShape)
      let gX = try gpu.uploadFloat32(xVals, shape: xShape)
      let cY = try cpu.allocateTensor(shape: yShape)
      let gY = try gpu.allocateTensor(shape: yShape)
      let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
      let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
      defer {
        cpu.release(cX.buffer)
        gpu.release(gX.buffer)
        cpu.release(cY.buffer)
        gpu.release(gY.buffer)
        cpu.release(cWBuf)
        gpu.release(gWBuf)
      }
      try wBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cWBuf, offset: 0)
        try gpu.upload(raw, to: gWBuf, offset: 0)
      }
      let cW = try MatrixWeightView(
        buffer: cWBuf, outFeatures: outFeatures, inFeatures: inFeatures, quantFormat: .ggmlQ80)
      let gW = try MatrixWeightView(
        buffer: gWBuf, outFeatures: outFeatures, inFeatures: inFeatures, quantFormat: .ggmlQ80)
      try cpu.linear(input: cX, weight: cW, output: cY)
      try gpu.linear(input: gX, weight: gW, output: gY)
      let err = maxAbsDiff(try cpu.downloadFloat32(cY), try gpu.downloadFloat32(gY))
      #expect(err < 1e-3, "Q8_0 parity rows=\(rows) in=\(inFeatures) err=\(err)")
    }
  }

  @Test(
    "Vulkan Round 5 kernels (Q8_0 dp4a Prefill, Q8_0 vec1 Decode, moeReduceWeighted, register-column GDN with byteOffset) match CPUBackend",
    .enabled(if: isVulkanFastPathEnabled())
  )
  func testRound5Dp4aVec1MoEReduceAndGDNParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. Q8_0 vec1 (rows=1, out=260) & Q8_0 dp4a Prefill (rows=8, out=128, in=512)
    for (rows, outFeatures, inFeatures, tolRel) in [
      (1, 260, 512, Float(1e-3)),
      (8, 128, 512, Float(0.015)),
    ] {
      let rowBytes = try QuantFormat.ggmlQ80.byteCount(forElementCount: inFeatures)
      var wBytes = [UInt8](repeating: 0, count: outFeatures * rowBytes)
      let scaleBits = Float16Bits(0.03125).bitPattern
      for o in 0..<outFeatures {
        for blk in 0..<(inFeatures / 32) {
          let base = o * rowBytes + blk * 34
          wBytes[base] = UInt8(scaleBits & 0xFF)
          wBytes[base + 1] = UInt8(scaleBits >> 8)
          for k in 0..<32 {
            let signedVal = Int8(((o * 11 + blk * 17 + k * 7) % 120) - 60)
            wBytes[base + 2 + k] = UInt8(bitPattern: signedVal)
          }
        }
      }
      let xVals: [Float] = (0..<(rows * inFeatures)).map {
        sin(Float($0) * 0.037) * 0.7 + cos(Float($0) * 0.019) * 0.3
      }
      let xShape = try TensorShape([rows, inFeatures])
      let yShape = try TensorShape([rows, outFeatures])

      let cX = try cpu.uploadFloat32(xVals, shape: xShape)
      let gX = try gpu.uploadFloat32(xVals, shape: xShape)
      let cY = try cpu.allocateTensor(shape: yShape)
      let gY = try gpu.allocateTensor(shape: yShape)
      let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
      let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
      defer {
        cpu.release(cX.buffer)
        gpu.release(gX.buffer)
        cpu.release(cY.buffer)
        gpu.release(gY.buffer)
        cpu.release(cWBuf)
        gpu.release(gWBuf)
      }
      try wBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cWBuf, offset: 0)
        try gpu.upload(raw, to: gWBuf, offset: 0)
      }
      let cW = try MatrixWeightView(
        buffer: cWBuf, outFeatures: outFeatures, inFeatures: inFeatures, quantFormat: .ggmlQ80)
      let gW = try MatrixWeightView(
        buffer: gWBuf, outFeatures: outFeatures, inFeatures: inFeatures, quantFormat: .ggmlQ80)
      try cpu.linear(input: cX, weight: cW, output: cY)
      try gpu.linear(input: gX, weight: gW, output: gY)
      let cOut = try cpu.downloadFloat32(cY)
      let gOut = try gpu.downloadFloat32(gY)
      let maxErr = maxAbsDiff(cOut, gOut)
      let maxMag = max(cOut.map { abs($0) }.max() ?? 1.0, 1.0)
      #expect(
        maxErr / maxMag < tolRel,
        "Q8_0 rows=\(rows) out=\(outFeatures) relErr=\(maxErr / maxMag) maxErr=\(maxErr)"
      )
    }

    if gpu.capabilities.deviceName.contains("RTX 4070") {
      #expect(gpu.device.integerDotProduct4x8Enabled)
    }

    // 2. moeReduceWeighted（1..8 本の独立バッファを 1 パスで重み付き加算）
    let hiddenSize = 512
    let vecShape = try TensorShape([1, hiddenSize])
    let baseVals: [Float] = (0..<hiddenSize).map { sin(Float($0) * 0.05) }
    let weights: [Float] = [0.21, 0.17, 0.14, 0.12, 0.11, 0.09, 0.09, 0.07]
    let cAcc = try cpu.uploadFloat32(baseVals, shape: vecShape)
    let gAcc = try gpu.uploadFloat32(baseVals, shape: vecShape)
    var cOuts: [TensorView] = []
    var gOuts: [TensorView] = []
    for e in 0..<8 {
      let vals: [Float] = (0..<hiddenSize).map { cos(Float($0 * (e + 1)) * 0.03) }
      cOuts.append(try cpu.uploadFloat32(vals, shape: vecShape))
      gOuts.append(try gpu.uploadFloat32(vals, shape: vecShape))
    }
    defer {
      cpu.release(cAcc.buffer)
      gpu.release(gAcc.buffer)
      for v in cOuts { cpu.release(v.buffer) }
      for v in gOuts { gpu.release(v.buffer) }
    }
    try cpu.moeReduceWeighted(accum: cAcc, expertOutputs: cOuts, weights: weights)
    try gpu.moeReduceWeighted(accum: gAcc, expertOutputs: gOuts, weights: weights)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cAcc), try gpu.downloadFloat32(gAcc)) < 1e-4)

    // 3. レジスタ列 GatedDeltaNet + 非ゼロ byteOffset の rawA / rawB スライス（結合 ssm_beta_alpha 互換）
    let seqLen = 6
    let numKHeads = 2
    let numVHeads = 4
    let headKDim = 32
    let headVDim = 32
    let convDim = (numKHeads * 2 + numVHeads) * headKDim
    let convVals: [Float] = (0..<(seqLen * convDim)).map { sin(Float($0) * 0.07) * 0.5 }
    let baVals: [Float] = (0..<(seqLen * numVHeads * 2)).map { cos(Float($0) * 0.13) * 0.3 }
    let aLogVals: [Float] = [-1.2, -0.8, -1.5, -0.6]
    let dtVals: [Float] = [0.1, -0.2, 0.3, -0.1]
    let initState: [Float] = (0..<(numVHeads * headKDim * headVDim)).map {
      sin(Float($0) * 0.011) * 0.05
    }

    let convShape = try TensorShape([seqLen, convDim])
    let baCombinedShape = try TensorShape([seqLen * numVHeads * 2])
    let abSliceShape = try TensorShape([seqLen, numVHeads])
    let headShape = try TensorShape([numVHeads])
    let stateShape = try TensorShape([numVHeads, headKDim, headVDim])
    let outShape = try TensorShape([seqLen * numVHeads, headVDim])

    let cConv = try cpu.uploadFloat32(convVals, shape: convShape)
    let gConv = try gpu.uploadFloat32(convVals, shape: convShape)
    let cBA = try cpu.uploadFloat32(baVals, shape: baCombinedShape)
    let gBA = try gpu.uploadFloat32(baVals, shape: baCombinedShape)
    let cALog = try cpu.uploadFloat32(aLogVals, shape: headShape)
    let gALog = try gpu.uploadFloat32(aLogVals, shape: headShape)
    let cDt = try cpu.uploadFloat32(dtVals, shape: headShape)
    let gDt = try gpu.uploadFloat32(dtVals, shape: headShape)
    let cState = try cpu.uploadFloat32(initState, shape: stateShape)
    let gState = try gpu.uploadFloat32(initState, shape: stateShape)
    let cGDNOut = try cpu.allocateTensor(shape: outShape)
    let gGDNOut = try gpu.allocateTensor(shape: outShape)
    defer {
      for v in [cConv, cBA, cALog, cDt, cState, cGDNOut] { cpu.release(v.buffer) }
      for v in [gConv, gBA, gALog, gDt, gState, gGDNOut] { gpu.release(v.buffer) }
    }

    let cB = try TensorView(buffer: cBA.buffer, shape: abSliceShape, dtype: .float32, byteOffset: 0)
    let cA = try TensorView(
      buffer: cBA.buffer, shape: abSliceShape, dtype: .float32,
      byteOffset: seqLen * numVHeads * 4)
    let gB = try TensorView(buffer: gBA.buffer, shape: abSliceShape, dtype: .float32, byteOffset: 0)
    let gA = try TensorView(
      buffer: gBA.buffer, shape: abSliceShape, dtype: .float32,
      byteOffset: seqLen * numVHeads * 4)

    try cpu.gatedDeltaNetRecurrence(
      convOut: cConv, rawA: cA, rawB: cB, aLog: cALog, dtBias: cDt,
      numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
      tiledKeyHeads: true, state: cState, output: cGDNOut)
    try gpu.gatedDeltaNetRecurrence(
      convOut: gConv, rawA: gA, rawB: gB, aLog: gALog, dtBias: gDt,
      numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
      tiledKeyHeads: true, state: gState, output: gGDNOut)

    #expect(maxAbsDiff(try cpu.downloadFloat32(cGDNOut), try gpu.downloadFloat32(gGDNOut)) < 1e-4)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cState), try gpu.downloadFloat32(gState)) < 1e-4)
  }

  @Test(
    "Vulkan Cooperative Matrix Q8_0 and BF16 64x64x32 GEMM match CPUBackend on aligned and boundary shapes",
    .enabled(if: isVulkanFastPathEnabled())
  )
  func testCooperativeMatrixQ80AndBF16PrefillGEMMParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. Q8_0: tileCount >= 32 の 64 倍数整列形状と非64倍数・奇数ブロック・byteOffset%4==2 の境界形状を両方検証
    let q80Cases: [(rows: Int, outFeatures: Int, inFeatures: Int, byteOffset: Int)] = [
      (64, 2048, 256, 0),
      (65, 973, 96, 34),
    ]
    for c in q80Cases {
      let rowBytes = try QuantFormat.ggmlQ80.byteCount(forElementCount: c.inFeatures)
      var rawBytes = [UInt8](repeating: 0xAA, count: c.byteOffset + c.outFeatures * rowBytes)
      for o in 0..<c.outFeatures {
        for blk in 0..<(c.inFeatures / 32) {
          let scaleVal = Float16Bits(0.03125 + Float((o + blk) % 5) * 0.015625).bitPattern
          let base = c.byteOffset + o * rowBytes + blk * 34
          rawBytes[base] = UInt8(scaleVal & 0xFF)
          rawBytes[base + 1] = UInt8(scaleVal >> 8)
          for k in 0..<32 {
            let signedVal = Int8(((o * 11 + blk * 17 + k * 7) % 121) - 60)
            rawBytes[base + 2 + k] = UInt8(bitPattern: signedVal)
          }
        }
      }

      let xVals: [Float] = (0..<(c.rows * c.inFeatures)).map { i in
        sin(Float(i) * 0.043) * 0.5
      }
      let xShape = try TensorShape([c.rows, c.inFeatures])
      let yShape = try TensorShape([c.rows, c.outFeatures])

      let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
      let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
      let cpuY = try cpu.allocateTensor(shape: yShape)
      let gpuY = try gpu.allocateTensor(shape: yShape)
      let cpuWBuf = try cpu.allocate(bytes: rawBytes.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: rawBytes.count, usage: .weights)
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuY.buffer)
        gpu.release(gpuY.buffer)
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }

      try rawBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }

      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf,
        outFeatures: c.outFeatures,
        inFeatures: c.inFeatures,
        quantFormat: .ggmlQ80,
        byteOffset: c.byteOffset
      )
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf,
        outFeatures: c.outFeatures,
        inFeatures: c.inFeatures,
        quantFormat: .ggmlQ80,
        byteOffset: c.byteOffset
      )

      try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
      try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)

      let cpuOut = try cpu.downloadFloat32(cpuY)
      let gpuOut = try gpu.downloadFloat32(gpuY)
      let err = maxAbsDiff(cpuOut, gpuOut)
      let maxMag = max(cpuOut.map { abs($0) }.max() ?? 1.0, 1.0)
      let tol = max(Float(2e-3), maxMag * Float(2e-3))
      #expect(
        err < tol,
        "Q8_0 CoopMat mismatch (rows=\(c.rows), out=\(c.outFeatures), in=\(c.inFeatures), off=\(c.byteOffset)): err=\(err), tol=\(tol)"
      )
    }

    // 2. BF16: 64 倍数整列形状と非64倍数・非32倍数 K・非ゼロ byteOffset の境界形状を検証
    let bf16Cases: [(rows: Int, outFeatures: Int, inFeatures: Int, byteOffset: Int)] = [
      (64, 128, 256, 0),
      (19, 77, 70, 8),
    ]
    for c in bf16Cases {
      var rawBytes = [UInt8](
        repeating: 0x55,
        count: c.byteOffset + c.outFeatures * c.inFeatures * 2
      )
      for idx in 0..<(c.outFeatures * c.inFeatures) {
        let v = cos(Float(idx) * 0.037) * 0.45
        let bf16Bits = UInt16(truncatingIfNeeded: v.bitPattern >> 16)
        let pos = c.byteOffset + idx * 2
        rawBytes[pos] = UInt8(bf16Bits & 0xFF)
        rawBytes[pos + 1] = UInt8(bf16Bits >> 8)
      }

      let xVals: [Float] = (0..<(c.rows * c.inFeatures)).map { i in
        sin(Float(i) * 0.061) * 0.5
      }
      let xShape = try TensorShape([c.rows, c.inFeatures])
      let yShape = try TensorShape([c.rows, c.outFeatures])

      let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
      let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
      let cpuY = try cpu.allocateTensor(shape: yShape)
      let gpuY = try gpu.allocateTensor(shape: yShape)
      let cpuWBuf = try cpu.allocate(bytes: rawBytes.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: rawBytes.count, usage: .weights)
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuY.buffer)
        gpu.release(gpuY.buffer)
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }

      try rawBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }

      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf,
        outFeatures: c.outFeatures,
        inFeatures: c.inFeatures,
        quantFormat: .none(.bfloat16),
        byteOffset: c.byteOffset
      )
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf,
        outFeatures: c.outFeatures,
        inFeatures: c.inFeatures,
        quantFormat: .none(.bfloat16),
        byteOffset: c.byteOffset
      )

      try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
      try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)

      let cpuOut = try cpu.downloadFloat32(cpuY)
      let gpuOut = try gpu.downloadFloat32(gpuY)
      let err = maxAbsDiff(cpuOut, gpuOut)
      let maxMag = max(cpuOut.map { abs($0) }.max() ?? 1.0, 1.0)
      let tol = max(Float(2e-3), maxMag * Float(1e-3))
      #expect(
        err < tol,
        "BF16 CoopMat mismatch (rows=\(c.rows), out=\(c.outFeatures), in=\(c.inFeatures), off=\(c.byteOffset)): err=\(err), tol=\(tol)"
      )
    }

    let stats = gpu.dispatcher.dispatchStats()
    if gpu.device.cooperativeMatrixF16F32Tile16Enabled {
      #expect((stats[.cooperativeMatrixQ80] ?? 0) >= 2)
      #expect((stats[.cooperativeMatrixBF16] ?? 0) >= 2)
    } else {
      #expect((stats[.baselineQ80] ?? 0) >= 2)
      #expect((stats[.baselineHalf] ?? 0) >= 2)
    }
  }

  @Test(
    "PR #71 Decode kernels (fused HC Up+SigmoidMulMean, 2-col Q8_0 vec4, and 2-stage parallel argmaxRows) match CPUBackend on aligned and boundary shapes"
  )
  func decodeFusedHC2ColQ80AndParallelArgmaxParity() throws {
    guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
      return
    }
    let cpu = CPUBackend()
    let gpu = try VulkanBackend()

    // 1. 融合 HC Up + SigmoidMulMean (Q8_0): Qwen4-35B-A3B 標準形状 (in=256, hc=4)・MTP (seq=3)・
    //    非4倍数 hiddenSize・一般 inFeatures (128)・非16バイト整列 byteOffset フォールバックを網羅検証。
    struct HCCase {
      let seqLen: Int
      let hcCount: Int
      let hiddenSize: Int
      let inFeatures: Int
      let xByteOffset: Int
      let wByteOffset: Int
    }
    let hcCases: [HCCase] = [
      HCCase(
        seqLen: 1, hcCount: 4, hiddenSize: 64, inFeatures: 256, xByteOffset: 0, wByteOffset: 0),
      HCCase(
        seqLen: 3, hcCount: 4, hiddenSize: 67, inFeatures: 256, xByteOffset: 16, wByteOffset: 4),
      HCCase(
        seqLen: 2, hcCount: 4, hiddenSize: 32, inFeatures: 128, xByteOffset: 0, wByteOffset: 0),
      HCCase(
        seqLen: 1, hcCount: 4, hiddenSize: 40, inFeatures: 256, xByteOffset: 4, wByteOffset: 0),
    ]
    for c in hcCases {
      let hcWidth = c.hcCount * c.hiddenSize
      let blocksPerRow = c.inFeatures / 32
      let wRowBytes = blocksPerRow * 34
      var wBytes = [UInt8](repeating: 0xAA, count: c.wByteOffset + hcWidth * wRowBytes)
      for r in 0..<hcWidth {
        for b in 0..<blocksPerRow {
          let base = c.wByteOffset + r * wRowBytes + b * 34
          let scale = Float16Bits(0.025 + Float((r + b) % 7) * 0.008).bitPattern
          wBytes[base] = UInt8(scale & 0xFF)
          wBytes[base + 1] = UInt8(scale >> 8)
          for i in 0..<32 {
            let q = Int8(((r * 13 + b * 7 + i * 5) % 21) - 10)
            wBytes[base + 2 + i] = UInt8(bitPattern: q)
          }
        }
      }
      let padFloats = c.xByteOffset / 4
      let xVals: [Float] = (0..<(c.seqLen * c.inFeatures)).map { i in
        sin(Float(i) * 0.053) * 0.6
      }
      let paddedX = [Float](repeating: -999.0, count: padFloats) + xVals
      let normedVals: [Float] = (0..<(c.seqLen * hcWidth)).map { i in
        cos(Float(i) * 0.041) * 0.8
      }

      let xShape = try TensorShape([c.seqLen, c.inFeatures])
      let nShape = try TensorShape([c.seqLen, hcWidth])
      let yShape = try TensorShape([c.seqLen, c.hiddenSize])

      let cpuXRaw = try cpu.uploadFloat32(paddedX, shape: try TensorShape([paddedX.count]))
      let gpuXRaw = try gpu.uploadFloat32(paddedX, shape: try TensorShape([paddedX.count]))
      let cpuX = try TensorView(
        buffer: cpuXRaw.buffer, shape: xShape, dtype: .float32, byteOffset: c.xByteOffset)
      let gpuX = try TensorView(
        buffer: gpuXRaw.buffer, shape: xShape, dtype: .float32, byteOffset: c.xByteOffset)
      let cpuN = try cpu.uploadFloat32(normedVals, shape: nShape)
      let gpuN = try gpu.uploadFloat32(normedVals, shape: nShape)
      let cpuY = try cpu.allocateTensor(shape: yShape)
      let gpuY = try gpu.allocateTensor(shape: yShape)
      let cpuWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
      defer {
        cpu.release(cpuXRaw.buffer)
        gpu.release(gpuXRaw.buffer)
        cpu.release(cpuN.buffer)
        gpu.release(gpuN.buffer)
        cpu.release(cpuY.buffer)
        gpu.release(gpuY.buffer)
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }
      try wBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }
      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf, outFeatures: hcWidth, inFeatures: c.inFeatures, quantFormat: .ggmlQ80,
        byteOffset: c.wByteOffset)
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf, outFeatures: hcWidth, inFeatures: c.inFeatures, quantFormat: .ggmlQ80,
        byteOffset: c.wByteOffset)

      try cpu.hyperConnectionUpSigmoidMulMean(
        downAct: cpuX, upWeight: cpuW, normed: cpuN, hcCount: c.hcCount, output: cpuY)
      try gpu.hyperConnectionUpSigmoidMulMean(
        downAct: gpuX, upWeight: gpuW, normed: gpuN, hcCount: c.hcCount, output: gpuY)

      let cpuOut = try cpu.downloadFloat32(cpuY)
      let gpuOut = try gpu.downloadFloat32(gpuY)
      let err = maxAbsDiff(cpuOut, gpuOut)
      #expect(
        err < 1e-3,
        "Fused HC Up+SigmoidMulMean mismatch (seq=\(c.seqLen), H=\(c.hiddenSize), in=\(c.inFeatures), xOff=\(c.xByteOffset)): err=\(err)"
      )
    }

    // 2. 2-col/warp Q8_0 vec4 Decode カーネル (outFeatures = 1024..4096) の偶数・奇数境界形状を検証。
    let q80Cases: [(outFeatures: Int, inFeatures: Int)] = [
      (2048, 256),
      (1029, 128),
    ]
    for c in q80Cases {
      let blocksPerRow = c.inFeatures / 32
      let wRowBytes = blocksPerRow * 34
      var wBytes = [UInt8](repeating: 0, count: c.outFeatures * wRowBytes)
      for r in 0..<c.outFeatures {
        for b in 0..<blocksPerRow {
          let base = r * wRowBytes + b * 34
          let scale = Float16Bits(0.02 + Float((r * 3 + b) % 9) * 0.006).bitPattern
          wBytes[base] = UInt8(scale & 0xFF)
          wBytes[base + 1] = UInt8(scale >> 8)
          for i in 0..<32 {
            let q = Int8(((r * 11 + b * 5 + i * 3) % 23) - 11)
            wBytes[base + 2 + i] = UInt8(bitPattern: q)
          }
        }
      }
      let xVals: [Float] = (0..<c.inFeatures).map { i in cos(Float(i) * 0.071) * 0.5 }
      let xShape = try TensorShape([1, c.inFeatures])
      let yShape = try TensorShape([1, c.outFeatures])
      let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
      let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
      let cpuY = try cpu.allocateTensor(shape: yShape)
      let gpuY = try gpu.allocateTensor(shape: yShape)
      let cpuWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuY.buffer)
        gpu.release(gpuY.buffer)
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }
      try wBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }
      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf, outFeatures: c.outFeatures, inFeatures: c.inFeatures,
        quantFormat: .ggmlQ80)
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf, outFeatures: c.outFeatures, inFeatures: c.inFeatures,
        quantFormat: .ggmlQ80)

      try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
      try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)

      let cpuOut = try cpu.downloadFloat32(cpuY)
      let gpuOut = try gpu.downloadFloat32(gpuY)
      let err = maxAbsDiff(cpuOut, gpuOut)
      #expect(
        err < 1e-3,
        "2-col Q8_0 vec4 Decode mismatch (out=\(c.outFeatures), in=\(c.inFeatures)): err=\(err)"
      )
    }

    // 3. 2 段階並列 GPU argmaxRows (cols >= 4096): 同値最小インデックス・NaN・全負数・端インデックスを検証。
    let rows = 3
    let cols = 65537
    var logits = [Float](repeating: -50.0, count: rows * cols)
    // 行 0: 同値最大が複数（最小インデックス 12345 を選ぶこと）+ NaN 混入
    logits[0 * cols + 100] = .nan
    logits[0 * cols + 12345] = 42.5
    logits[0 * cols + 60000] = 42.5
    logits[0 * cols + 65536] = .nan
    // 行 1: すべて負数で末尾インデックスが最大
    for c in 0..<cols {
      logits[1 * cols + c] = -100.0 - Float(cols - 1 - c) * 0.001
    }
    // 行 2: 先頭インデックス 0 が最大
    logits[2 * cols + 0] = 0.0

    let logitsShape = try TensorShape([rows, cols])
    let cpuLogits = try cpu.uploadFloat32(logits, shape: logitsShape)
    let gpuLogits = try gpu.uploadFloat32(logits, shape: logitsShape)
    defer {
      cpu.release(cpuLogits.buffer)
      gpu.release(gpuLogits.buffer)
    }
    let cpuIds = try cpu.argmaxRows(logits: cpuLogits)
    let gpuIds = try gpu.argmaxRows(logits: gpuLogits)
    #expect(cpuIds == [12345, cols - 1, 0])
    #expect(gpuIds == cpuIds)
  }
}
