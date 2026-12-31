import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import Foundation
import Testing

@testable import AmatsubameVulkan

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
    // Q8_0 Prefill (rows >= 16, tileCount64 >= 64, inFeatures % 32 == 0, byteOffset % 2 == 0) -> 64x64 CoopMat Q8_0 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 193,
        outFeatures: 973,
        inFeatures: 96,
        format: .ggmlQ80,
        byteOffset: 34
      ) == .cooperativeMatrixQ80
    )
    // Q8_0 細長高 K 形状（inFeatures >= 2048 かつ rows * outFeatures <= 262_144）:
    // - GDN inProjBA [64x2048] @ rows=256、HC [260x8192] @ rows=64/256 は
    //   64x32 タイル（重み再利用 2x）＋ Z 軸 Split-K（4..8 分割）で 64〜144 WG を飽和させる。
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 256,
        outFeatures: 64,
        inFeatures: 2048,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .cooperativeMatrixQ80Tile64x32
    )
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 64,
        outFeatures: 260,
        inFeatures: 8192,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .cooperativeMatrixQ80Tile64x32
    )
    // Q8_0 低 K かつ低占有率形状 (inFeatures < 2048 かつ tileCount32 < 32) -> Baseline Q8_0 経路（dp4a へ委譲）
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 128,
        outFeatures: 64,
        inFeatures: 1024,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .baselineQ80
    )
    // Q8_0 2 ウェーブ（64 WG）＋ Split-K 基準のタイル選択:
    // - rows=256, [512x2048] (shared_expert): 64x32 tileCount=64 -> 64x32 CoopMat 経路
    // - rows=64, [2048x4096] (o_proj): 64x32 tileCount=64 -> 64x32 CoopMat 経路
    // - rows=256, [260x8192] (hc_down_inject): 64x64 tileCount=20 × splitK=4 = 80 WG -> 64x64 Split-K 経路（X 読込 9->5 回）
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 256,
        outFeatures: 512,
        inFeatures: 2048,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .cooperativeMatrixQ80Tile64x32
    )
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 64,
        outFeatures: 2048,
        inFeatures: 4096,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .cooperativeMatrixQ80Tile64x32
    )
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 256,
        outFeatures: 260,
        inFeatures: 8192,
        format: .ggmlQ80,
        byteOffset: 0
      ) == .cooperativeMatrixQ80
    )
    // FP32 Prefill (routerGate [256x2048] 等) -> 32x32 CoopMat FP32 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 64,
        outFeatures: 256,
        inFeatures: 2048,
        format: .none(.float32),
        byteOffset: 0
      ) == .cooperativeMatrixF32
    )
    // Decode (rows < 16) -> Baseline Q8_0 / FP32 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 1,
        outFeatures: 256,
        inFeatures: 2048,
        format: .none(.float32),
        byteOffset: 0
      ) == .baselineF32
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
    // BF16 Prefill (tileCount64 >= 8, inFeatures % 2 == 0, byteOffset % 4 == 0) -> Cooperative Matrix BF16 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 200,
        outFeatures: 129,
        inFeatures: 70,
        format: .none(.bfloat16),
        byteOffset: 8
      ) == .cooperativeMatrixBF16
    )
    // BF16 細長 Prefill (tileCount64 < 8) -> SM 遊休を避けて Baseline Half (linear_bf16_f16_vec4) 経路
    #expect(
      try rtxDispatcher.selectLinearKernel(
        rows: 19,
        outFeatures: 77,
        inFeatures: 70,
        format: .none(.bfloat16),
        byteOffset: 8
      ) == .baselineHalf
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

    // 1. Q8_0: tileCount64 >= 64 の 64 倍数整列形状と非64倍数・奇数ブロック・byteOffset%4==2 の境界形状を両方検証
    let q80Cases: [(rows: Int, outFeatures: Int, inFeatures: Int, byteOffset: Int)] = [
      (128, 2048, 256, 0),
      (193, 973, 96, 34),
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

  #if canImport(CVulkan)
    @Test(
      "PR #72 Decode MoE direct Q8_1 gate_up + dp4a_id down (Q4_K/Q5_K/Q6_K/IQ4_XS) and 5-wave overlapped forwardIndirectMoEDecode match CPUBackend"
    )
    func decodeMoEDirectQ81AndFiveWaveOverlapParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let cpu = CPUBackend()
      let gpu = try VulkanBackend()
      guard gpu.device.integerDotProduct4x8Enabled, gpu.device.capabilities.subgroupSize == 32
      else {
        return
      }

      func makeKQuantBytes(
        format: QuantFormat, rows: Int, inFeatures: Int, seed: Int
      ) throws -> [UInt8] {
        let blockBytes: Int
        switch format {
        case .ggmlQ4K: blockBytes = 144
        case .ggmlQ5K: blockBytes = 176
        case .ggmlQ6K: blockBytes = 210
        case .ggmlIQ4XS: blockBytes = 136
        default: fatalError("unsupported test format")
        }
        let blocksPerRow = inFeatures / 256
        let rowBytes = blocksPerRow * blockBytes
        var bytes = [UInt8](repeating: 0, count: rows * rowBytes)
        for r in 0..<rows {
          for b in 0..<blocksPerRow {
            let base = r * rowBytes + b * blockBytes
            let mix = seed * 31 + r * 17 + b * 7
            switch format {
            case .ggmlQ4K:
              let d = Float16Bits(0.015 + Float(mix % 5) * 0.004).bitPattern
              let dmin = Float16Bits(0.005 + Float((mix + 2) % 4) * 0.002).bitPattern
              bytes[base] = UInt8(d & 0xFF)
              bytes[base + 1] = UInt8(d >> 8)
              bytes[base + 2] = UInt8(dmin & 0xFF)
              bytes[base + 3] = UInt8(dmin >> 8)
              for i in 0..<12 { bytes[base + 4 + i] = UInt8((mix + i * 11) & 0x3F) }
              for i in 0..<128 { bytes[base + 16 + i] = UInt8((mix * 3 + i * 7) & 0xFF) }
            case .ggmlQ5K:
              let d = Float16Bits(0.014 + Float(mix % 5) * 0.003).bitPattern
              let dmin = Float16Bits(0.004 + Float((mix + 1) % 4) * 0.002).bitPattern
              bytes[base] = UInt8(d & 0xFF)
              bytes[base + 1] = UInt8(d >> 8)
              bytes[base + 2] = UInt8(dmin & 0xFF)
              bytes[base + 3] = UInt8(dmin >> 8)
              for i in 0..<12 { bytes[base + 4 + i] = UInt8((mix + i * 9) & 0x3F) }
              for i in 0..<32 { bytes[base + 16 + i] = UInt8((mix + i * 13) & 0xFF) }
              for i in 0..<128 { bytes[base + 48 + i] = UInt8((mix * 5 + i * 11) & 0xFF) }
            case .ggmlQ6K:
              for i in 0..<128 { bytes[base + i] = UInt8((mix + i * 7) & 0xFF) }
              for i in 0..<64 { bytes[base + 128 + i] = UInt8((mix * 3 + i * 5) & 0xFF) }
              for i in 0..<16 {
                let s = Int8(((mix + i * 3) % 15) - 7)
                bytes[base + 192 + i] = UInt8(bitPattern: s)
              }
              let d = Float16Bits(0.012 + Float(mix % 5) * 0.003).bitPattern
              bytes[base + 208] = UInt8(d & 0xFF)
              bytes[base + 209] = UInt8(d >> 8)
            case .ggmlIQ4XS:
              let d = Float16Bits(0.010 + Float(mix % 5) * 0.002).bitPattern
              bytes[base] = UInt8(d & 0xFF)
              bytes[base + 1] = UInt8(d >> 8)
              bytes[base + 2] = UInt8((mix * 3) & 0xFF)
              bytes[base + 3] = UInt8((mix * 5) & 0xFF)
              for i in 0..<4 { bytes[base + 4 + i] = UInt8((mix + i * 17) & 0xFF) }
              for i in 0..<128 { bytes[base + 8 + i] = UInt8((mix * 7 + i * 13) & 0xFF) }
            default: break
            }
          }
        }
        return bytes
      }

      // 1. 全 4 K-Quant 形式（Q4_K / Q5_K / Q6_K / IQ4_XS）× 2 形状（numBlocks==2 特化経路 + 非16倍数出力幅 & numBlocks==1 一般経路）
      let formats: [QuantFormat] = [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlIQ4XS]
      let shapes: [(inDim: Int, inter: Int, outDim: Int, numExperts: Int, topK: Int)] = [
        (512, 512, 260, 6, 4),
        (256, 256, 130, 5, 3),
      ]
      for (sIdx, s) in shapes.enumerated() {
        for (fIdx, fmt) in formats.enumerated() {
          let xVals: [Float] = (0..<s.inDim).map { i in
            sin(Float(i + sIdx * 11 + fIdx * 7) * 0.05) * 0.4
          }
          let gBytes = try makeKQuantBytes(
            format: fmt, rows: s.numExperts * s.inter, inFeatures: s.inDim, seed: 10 + fIdx)
          let uBytes = try makeKQuantBytes(
            format: fmt, rows: s.numExperts * s.inter, inFeatures: s.inDim, seed: 20 + fIdx)
          let dBytes = try makeKQuantBytes(
            format: fmt, rows: s.numExperts * s.outDim, inFeatures: s.inter, seed: 30 + fIdx)
          let gSlice = gBytes.count / s.numExperts
          let uSlice = uBytes.count / s.numExperts
          let dSlice = dBytes.count / s.numExperts

          let gCpuBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
          let uCpuBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
          let dCpuBuf = try cpu.allocate(bytes: dBytes.count, usage: .weights)
          let gGpuBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
          let uGpuBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
          let dGpuBuf = try gpu.allocate(bytes: dBytes.count, usage: .weights)
          defer {
            cpu.release(gCpuBuf)
            cpu.release(uCpuBuf)
            cpu.release(dCpuBuf)
            gpu.release(gGpuBuf)
            gpu.release(uGpuBuf)
            gpu.release(dGpuBuf)
          }
          try gBytes.withUnsafeBytes {
            try cpu.upload($0, to: gCpuBuf, offset: 0)
            try gpu.upload($0, to: gGpuBuf, offset: 0)
          }
          try uBytes.withUnsafeBytes {
            try cpu.upload($0, to: uCpuBuf, offset: 0)
            try gpu.upload($0, to: uGpuBuf, offset: 0)
          }
          try dBytes.withUnsafeBytes {
            try cpu.upload($0, to: dCpuBuf, offset: 0)
            try gpu.upload($0, to: dGpuBuf, offset: 0)
          }

          let gViews = try (0..<s.numExperts).map { e in
            try MatrixWeightView(
              buffer: gGpuBuf, outFeatures: s.inter, inFeatures: s.inDim, quantFormat: fmt,
              byteOffset: e * gSlice)
          }
          let uViews = try (0..<s.numExperts).map { e in
            try MatrixWeightView(
              buffer: uGpuBuf, outFeatures: s.inter, inFeatures: s.inDim, quantFormat: fmt,
              byteOffset: e * uSlice)
          }
          let dViews = try (0..<s.numExperts).map { e in
            try MatrixWeightView(
              buffer: dGpuBuf, outFeatures: s.outDim, inFeatures: s.inter, quantFormat: fmt,
              byteOffset: e * dSlice)
          }
          let gateMat = try #require(ExpertMatrix(gViews))
          let upMat = try #require(ExpertMatrix(uViews))
          let downMat = try #require(ExpertMatrix(dViews))

          let chosen = Array(0..<s.topK).map { (s.numExperts - 1 - $0) % s.numExperts }
          var packedRaw = [UInt32](repeating: 0, count: s.topK * 2)
          for k in 0..<s.topK {
            packedRaw[k] = UInt32(chosen[k])
            packedRaw[s.topK + k] = (Float(1.0) / Float(s.topK)).bitPattern
          }
          let packedBuf = try gpu.allocate(bytes: packedRaw.count * 4, usage: .storage)
          defer { gpu.release(packedBuf) }
          try packedRaw.withUnsafeBytes { try gpu.upload($0, to: packedBuf, offset: 0) }

          let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([1, s.inDim]))
          defer { gpu.release(gpuX.buffer) }
          let gpuOut = try gpu.allocateTensor(shape: try TensorShape([s.topK, s.outDim]))
          defer { gpu.release(gpuOut.buffer) }

          let usedFast = try gpu.linearIndirectGateUpDownQ81Decode(
            input: gpuX, gate: gateMat, up: upMat, down: downMat,
            topkPacked: packedBuf, topK: s.topK, output: gpuOut)
          #expect(usedFast)
          let gpuResult = try gpu.downloadFloat32(gpuOut)

          let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([1, s.inDim]))
          defer { cpu.release(cpuX.buffer) }
          var cpuResult: [Float] = []
          cpuResult.reserveCapacity(s.topK * s.outDim)
          for e in chosen {
            let gView = try MatrixWeightView(
              buffer: gCpuBuf, outFeatures: s.inter, inFeatures: s.inDim, quantFormat: fmt,
              byteOffset: e * gSlice)
            let uView = try MatrixWeightView(
              buffer: uCpuBuf, outFeatures: s.inter, inFeatures: s.inDim, quantFormat: fmt,
              byteOffset: e * uSlice)
            let dView = try MatrixWeightView(
              buffer: dCpuBuf, outFeatures: s.outDim, inFeatures: s.inter, quantFormat: fmt,
              byteOffset: e * dSlice)
            let gOut = try cpu.allocateTensor(shape: try TensorShape([1, s.inter]))
            let uOut = try cpu.allocateTensor(shape: try TensorShape([1, s.inter]))
            let actOut = try cpu.allocateTensor(shape: try TensorShape([1, s.inter]))
            let dOut = try cpu.allocateTensor(shape: try TensorShape([1, s.outDim]))
            defer {
              cpu.release(gOut.buffer)
              cpu.release(uOut.buffer)
              cpu.release(actOut.buffer)
              cpu.release(dOut.buffer)
            }
            try cpu.linear(input: cpuX, weight: gView, output: gOut)
            try cpu.linear(input: cpuX, weight: uView, output: uOut)
            try cpu.siluMul(gate: gOut, up: uOut, output: actOut)
            try cpu.linear(input: actOut, weight: dView, output: dOut)
            cpuResult.append(contentsOf: try cpu.downloadFloat32(dOut))
          }

          let err = maxAbsDiff(cpuResult, gpuResult)
          let maxMag = max(cpuResult.map { abs($0) }.max() ?? 1.0, 1.0)
          let tol = max(Float(0.08), maxMag * Float(0.05))
          #expect(
            err < tol,
            "Decode MoE Q8_1 mismatch (fmt=\(fmt), in=\(s.inDim), inter=\(s.inter), out=\(s.outDim)): err=\(err), tol=\(tol)"
          )
        }
      }

      // 2. 5 ウェーブ並列 forwardIndirectMoEDecode（Shared Expert + Routed Q4_K/Q5_K、実モデル同等の inter=512）の
      //    既存 dp4a GPU 経路（linearIndirectGateUpSiLU + linearIndirectExperts）との厳密一致を検証
      let hiddenDim = 512
      let sharedI = 128
      let routedI = 512
      let numE = 6
      let kTop = 2
      let xVals: [Float] = (0..<hiddenDim).map { i in cos(Float(i) * 0.06) * 0.5 }
      let routerWVals: [Float] = (0..<(numE * hiddenDim)).map { i in sin(Float(i) * 0.03) * 0.2 }
      let sGateVals: [Float] = (0..<(sharedI * hiddenDim)).map { i in cos(Float(i) * 0.04) * 0.15 }
      let sUpVals: [Float] = (0..<(sharedI * hiddenDim)).map { i in sin(Float(i) * 0.05) * 0.15 }
      let sDownVals: [Float] = (0..<(hiddenDim * sharedI)).map { i in cos(Float(i) * 0.07) * 0.15 }
      let sExpGateVals: [Float] = (0..<hiddenDim).map { i in sin(Float(i) * 0.09) * 0.1 }

      let rGateBytes = try makeKQuantBytes(
        format: .ggmlQ4K, rows: numE * routedI, inFeatures: hiddenDim, seed: 41)
      let rUpBytes = try makeKQuantBytes(
        format: .ggmlQ4K, rows: numE * routedI, inFeatures: hiddenDim, seed: 42)
      let rDownBytes = try makeKQuantBytes(
        format: .ggmlQ5K, rows: numE * hiddenDim, inFeatures: routedI, seed: 43)

      func uploadF32Matrix(
        _ vals: [Float], out: Int, `in`: Int, onto b: any ComputeBackend
      ) throws -> MatrixWeightView {
        let buf = try b.allocate(bytes: vals.count * 4, usage: .weights)
        try vals.withUnsafeBytes { try b.upload($0, to: buf, offset: 0) }
        return try MatrixWeightView(
          buffer: buf, outFeatures: out, inFeatures: `in`, quantFormat: .none(.float32))
      }

      let gRouter = try uploadF32Matrix(routerWVals, out: numE, in: hiddenDim, onto: gpu)
      let gSGate = try uploadF32Matrix(sGateVals, out: sharedI, in: hiddenDim, onto: gpu)
      let gSUp = try uploadF32Matrix(sUpVals, out: sharedI, in: hiddenDim, onto: gpu)
      let gSDown = try uploadF32Matrix(sDownVals, out: hiddenDim, in: sharedI, onto: gpu)
      let gSEGate = try uploadF32Matrix(sExpGateVals, out: 1, in: hiddenDim, onto: gpu)
      let gRGateBuf = try gpu.allocate(bytes: rGateBytes.count, usage: .weights)
      let gRUpBuf = try gpu.allocate(bytes: rUpBytes.count, usage: .weights)
      let gRDownBuf = try gpu.allocate(bytes: rDownBytes.count, usage: .weights)
      let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([1, hiddenDim]))
      defer {
        gpu.release(gRouter.buffer)
        gpu.release(gSGate.buffer)
        gpu.release(gSUp.buffer)
        gpu.release(gSDown.buffer)
        gpu.release(gSEGate.buffer)
        gpu.release(gRGateBuf)
        gpu.release(gRUpBuf)
        gpu.release(gRDownBuf)
        gpu.release(gpuX.buffer)
      }
      try rGateBytes.withUnsafeBytes { try gpu.upload($0, to: gRGateBuf, offset: 0) }
      try rUpBytes.withUnsafeBytes { try gpu.upload($0, to: gRUpBuf, offset: 0) }
      try rDownBytes.withUnsafeBytes { try gpu.upload($0, to: gRDownBuf, offset: 0) }

      let rgMat = try #require(
        ExpertMatrix(
          try (0..<numE).map { e in
            try MatrixWeightView(
              buffer: gRGateBuf, outFeatures: routedI, inFeatures: hiddenDim,
              quantFormat: .ggmlQ4K,
              byteOffset: e * (rGateBytes.count / numE))
          }))
      let ruMat = try #require(
        ExpertMatrix(
          try (0..<numE).map { e in
            try MatrixWeightView(
              buffer: gRUpBuf, outFeatures: routedI, inFeatures: hiddenDim, quantFormat: .ggmlQ4K,
              byteOffset: e * (rUpBytes.count / numE))
          }))
      let rdMat = try #require(
        ExpertMatrix(
          try (0..<numE).map { e in
            try MatrixWeightView(
              buffer: gRDownBuf, outFeatures: hiddenDim, inFeatures: routedI,
              quantFormat: .ggmlQ5K,
              byteOffset: e * (rDownBytes.count / numE))
          }))

      let fastView = try #require(
        try gpu.forwardIndirectMoEDecode(
          hiddenStates: gpuX,
          routerGate: gRouter,
          sharedGateProj: gSGate,
          sharedUpProj: gSUp,
          sharedDownProj: gSDown,
          sharedExpertGate: gSEGate,
          routedGate: rgMat,
          routedUp: ruMat,
          routedDown: rdMat,
          topK: kTop,
          normalizeWeights: true
        ))
      defer { gpu.release(fastView.buffer) }
      let fastOut = try gpu.downloadFloat32(fastView)

      // 既存非融合 GPU 経路（linearIndirectGateUpSiLU + linearIndirectExperts）との厳密一致を検証
      let rLogits = try gpu.allocateTensor(shape: try TensorShape([1, numE]))
      let sG = try gpu.allocateTensor(shape: try TensorShape([1, sharedI]))
      let sU = try gpu.allocateTensor(shape: try TensorShape([1, sharedI]))
      let sGRaw = try gpu.allocateTensor(shape: try TensorShape([1, 1]))
      let sA = try gpu.allocateTensor(shape: try TensorShape([1, sharedI]))
      let sO = try gpu.allocateTensor(shape: try TensorShape([1, hiddenDim]))
      let refAcc = try gpu.allocateTensor(shape: try TensorShape([1, hiddenDim]))
      let pk = try gpu.allocate(bytes: 8 * kTop, usage: .storage)
      let actRef = try gpu.allocateTensor(shape: try TensorShape([kTop, routedI]))
      let outRef = try gpu.allocateTensor(shape: try TensorShape([kTop, hiddenDim]))
      defer {
        gpu.release(rLogits.buffer)
        gpu.release(sG.buffer)
        gpu.release(sU.buffer)
        gpu.release(sGRaw.buffer)
        gpu.release(sA.buffer)
        gpu.release(sO.buffer)
        gpu.release(refAcc.buffer)
        gpu.release(pk)
        gpu.release(actRef.buffer)
        gpu.release(outRef.buffer)
      }
      try gpu.linear(input: gpuX, weight: gRouter, output: rLogits)
      try gpu.linear(input: gpuX, weight: gSGate, output: sG)
      try gpu.linear(input: gpuX, weight: gSUp, output: sU)
      try gpu.linear(input: gpuX, weight: gSEGate, output: sGRaw)
      try gpu.siluMul(gate: sG, up: sU, output: sA)
      try gpu.linear(input: sA, weight: gSDown, output: sO)
      try gpu.sigmoidScaleRows(src: sO, rowLogits: sGRaw, dst: refAcc)
      try gpu.moeRouterTopKDevice(
        logits: rLogits, topK: kTop, normalizeWeights: true, outPacked: pk)
      try gpu.linearIndirectGateUpSiLU(
        input: gpuX, gate: rgMat, up: ruMat, topkPacked: pk, topK: kTop, output: actRef)
      try gpu.linearIndirectExperts(
        input: actRef, perSlotInput: true, matrix: rdMat, topkPacked: pk, topK: kTop,
        output: outRef)
      try gpu.moeReduceWeightedDevice(
        accum: refAcc, expertOutputs: outRef, topkPacked: pk, topK: kTop)
      let refOut = try gpu.downloadFloat32(refAcc)

      let diff = maxAbsDiff(refOut, fastOut)
      let maxMag = max(refOut.map { abs($0) }.max() ?? 1.0, 1.0)
      let tol = max(Float(1e-3), maxMag * Float(1e-4))
      #expect(
        diff < tol,
        "5-wave forwardIndirectMoEDecode vs reference dp4a GPU diff=\(diff), tol=\(tol), maxMag=\(maxMag)"
      )
    }

    @Test(
      "AsyncStageHandoffBackend pre-records next GPU batch while source GPU executes and delivers bit-exact output"
    )
    func asyncStageHandoffPreRecordsNextBackendWhileSourceExecutes() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu0 = try VulkanBackend()
      let gpu1 = try VulkanBackend()
      let count = 2048
      let shape = try TensorShape([1, count])
      let inputVals: [Float] = (0..<count).map { i in sin(Float(i) * 0.05) * 2.0 - 0.5 }
      let x0 = try gpu0.uploadFloat32(inputVals, shape: shape)
      let y0 = try gpu0.allocateTensor(shape: shape)
      defer {
        gpu0.release(x0.buffer)
        gpu0.release(y0.buffer)
      }
      // GPU 0 で SiLU を実行しつつ非同期ダウンロードを開始
      try gpu0.silu(input: x0, output: y0)
      guard let token = try gpu0.beginAsyncStageDownload(from: y0) else {
        // Lavapipe 等の HOST_VISIBLE 専用 UMA デバイスでは同期ゼロコピー経路へフォールバックする。
        // 離散 GPU（DEVICE_LOCAL）では必ず非同期ステージングハンドオフ経路が有効になることを保証する。
        #expect(gpu0.device.deviceInfo.deviceType != "discrete_gpu")
        return
      }

      // GPU 0 完了前に GPU 1 の遅延アップロード + Sigmoid を先行記録
      let x1 = try gpu1.allocateTensor(shape: shape)
      let y1 = try gpu1.allocateTensor(shape: shape)
      defer {
        gpu1.release(x1.buffer)
        gpu1.release(y1.buffer)
      }
      let recorded = try gpu1.recordDeferredStageUpload(to: x1) { dstPtr in
        try gpu0.finishAsyncStageDownload(token, into: dstPtr)
      }
      #expect(recorded)
      try gpu1.sigmoid(input: x1, output: y1)
      let actual = try gpu1.downloadFloat32(y1)

      let expected: [Float] = inputVals.map { v in
        let s = v / (1.0 + expf(-v))
        return 1.0 / (1.0 + expf(-s))
      }
      let err = maxAbsDiff(expected, actual)
      #expect(err < 1e-5, "AsyncStageHandoff mismatch: err=\(err)")
    }

    @Test(
      "PR #73 Decode non-MoE fused kernels (4-warp HC Up+scaledSiLU, Inject+RMSNorm, Q8_0 vec1 2-col, subgroup RMSNorm) match CPUBackend"
    )
    func decodeNonMoEFusedKernelsMatchCPUBackend() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let cpu = CPUBackend()
      let gpu = try VulkanBackend()

      func makeQ80Bytes(rows: Int, inFeatures: Int, seed: Int) -> [UInt8] {
        let blocksPerRow = inFeatures / 32
        let rowBytes = blocksPerRow * 34
        var bytes = [UInt8](repeating: 0, count: rows * rowBytes)
        for r in 0..<rows {
          for b in 0..<blocksPerRow {
            let base = r * rowBytes + b * 34
            let mix = (r * 29 + b * 17 + seed * 13) & 0x7FFF
            let scale = Float16Bits(0.015 + Float(mix % 7) * 0.004).bitPattern
            bytes[base] = UInt8(scale & 0xFF)
            bytes[base + 1] = UInt8(scale >> 8)
            for i in 0..<32 {
              let q = Int8(((mix + i * 11) % 23) - 11)
              bytes[base + 2 + i] = UInt8(bitPattern: q)
            }
          }
        }
        return bytes
      }

      // 1. 4-warp HC Up + fused scaledSiLU (hcCount=4, inDim=256) on seqLen=1 & seqLen=3
      for (seqLen, hiddenSize, downScale) in [
        (1, 512, Float(0.25)),
        (3, 259, Float(0.25)),
        (1, 256, Float(0.0)),
      ] {
        let hcCount = 4
        let inDim = 256
        let hcWidth = hcCount * hiddenSize
        let downVals: [Float] = (0..<(seqLen * inDim)).map { i in sin(Float(i) * 0.07) * 1.8 }
        let normedVals: [Float] = (0..<(seqLen * hcWidth)).map { i in cos(Float(i) * 0.03) * 0.9 }
        let wBytes = makeQ80Bytes(rows: hcWidth, inFeatures: inDim, seed: hiddenSize)

        let cDown = try cpu.uploadFloat32(downVals, shape: try TensorShape([seqLen, inDim]))
        let cNorm = try cpu.uploadFloat32(normedVals, shape: try TensorShape([seqLen, hcWidth]))
        let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        let cOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
        let gDown = try gpu.uploadFloat32(downVals, shape: try TensorShape([seqLen, inDim]))
        let gNorm = try gpu.uploadFloat32(normedVals, shape: try TensorShape([seqLen, hcWidth]))
        let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        let gOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
        defer {
          cpu.release(cDown.buffer)
          cpu.release(cNorm.buffer)
          cpu.release(cWBuf)
          cpu.release(cOut.buffer)
          gpu.release(gDown.buffer)
          gpu.release(gNorm.buffer)
          gpu.release(gWBuf)
          gpu.release(gOut.buffer)
        }
        try wBytes.withUnsafeBytes {
          try cpu.upload($0, to: cWBuf, offset: 0)
          try gpu.upload($0, to: gWBuf, offset: 0)
        }
        let cW = try MatrixWeightView(
          buffer: cWBuf, outFeatures: hcWidth, inFeatures: inDim, quantFormat: .ggmlQ80)
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: hcWidth, inFeatures: inDim, quantFormat: .ggmlQ80)
        try cpu.hyperConnectionUpSigmoidMulMean(
          downInput: cDown, downScale: downScale, upWeight: cW, normed: cNorm,
          hcCount: hcCount, output: cOut)
        try gpu.hyperConnectionUpSigmoidMulMean(
          downInput: gDown, downScale: downScale, upWeight: gW, normed: gNorm,
          hcCount: hcCount, output: gOut)
        let diff = maxAbsDiff(try cpu.downloadFloat32(cOut), try gpu.downloadFloat32(gOut))
        #expect(
          diff < 2e-4,
          "4-warp HC Up+scaledSiLU mismatch (seq=\(seqLen), H=\(hiddenSize), s=\(downScale)): \(diff)"
        )
      }

      // 2. Fused hc_stream_inject_rmsnorm (register-cached <=2048 & fallback >2048, raw/pre-activated)
      for (seqLen, hiddenSize, postScale) in [
        (1, 2048, Float(2.0)),
        (4, 256, Float(2.0)),
        (1, 2304, Float(0.0)),
      ] {
        let hcCount = 4
        let hcWidth = hcCount * hiddenSize
        let resVals: [Float] = (0..<(seqLen * hcWidth)).map { i in sin(Float(i) * 0.02) * 0.8 }
        let blkVals: [Float] = (0..<(seqLen * hiddenSize)).map { i in cos(Float(i) * 0.05) * 0.6 }
        let injVals: [Float] = (0..<(seqLen * hcCount)).map { i in sin(Float(i) * 0.3) * 1.2 }
        let nwVals: [Float] = (0..<hcWidth).map { i in 0.9 + sin(Float(i) * 0.04) * 0.1 }

        let cRes = try cpu.uploadFloat32(resVals, shape: try TensorShape([seqLen, hcWidth]))
        let cBlk = try cpu.uploadFloat32(blkVals, shape: try TensorShape([seqLen, hiddenSize]))
        let cInj = try cpu.uploadFloat32(injVals, shape: try TensorShape([seqLen, hcCount]))
        let cNW = try cpu.uploadFloat32(nwVals, shape: try TensorShape([hcWidth]))
        let cOutRes = try cpu.allocateTensor(shape: cRes.shape)
        let cOutNorm = try cpu.allocateTensor(shape: cRes.shape)

        let gRes = try gpu.uploadFloat32(resVals, shape: try TensorShape([seqLen, hcWidth]))
        let gBlk = try gpu.uploadFloat32(blkVals, shape: try TensorShape([seqLen, hiddenSize]))
        let gInj = try gpu.uploadFloat32(injVals, shape: try TensorShape([seqLen, hcCount]))
        let gNW = try gpu.uploadFloat32(nwVals, shape: try TensorShape([hcWidth]))
        let gOutRes = try gpu.allocateTensor(shape: gRes.shape)
        let gOutNorm = try gpu.allocateTensor(shape: gRes.shape)
        defer {
          cpu.release(cRes.buffer)
          cpu.release(cBlk.buffer)
          cpu.release(cInj.buffer)
          cpu.release(cNW.buffer)
          cpu.release(cOutRes.buffer)
          cpu.release(cOutNorm.buffer)
          gpu.release(gRes.buffer)
          gpu.release(gBlk.buffer)
          gpu.release(gInj.buffer)
          gpu.release(gNW.buffer)
          gpu.release(gOutRes.buffer)
          gpu.release(gOutNorm.buffer)
        }
        let preScale: Float = postScale > 0.0 ? 0.25 : 1.0
        try cpu.hyperConnectionStreamInjectAndRMSNorm(
          residual: cRes, blockOutput: cBlk, injectionWeights: cInj,
          preScale: preScale, postScale: postScale, normWeight: cNW,
          eps: 1e-6, weightOffset: 1.0, outResidual: cOutRes, outNormed: cOutNorm)
        try gpu.hyperConnectionStreamInjectAndRMSNorm(
          residual: gRes, blockOutput: gBlk, injectionWeights: gInj,
          preScale: preScale, postScale: postScale, normWeight: gNW,
          eps: 1e-6, weightOffset: 1.0, outResidual: gOutRes, outNormed: gOutNorm)
        let resDiff = maxAbsDiff(
          try cpu.downloadFloat32(cOutRes), try gpu.downloadFloat32(gOutRes))
        let normDiff = maxAbsDiff(
          try cpu.downloadFloat32(cOutNorm), try gpu.downloadFloat32(gOutNorm))
        #expect(resDiff < 1e-5, "Inject+RMSNorm residual diff (H=\(hiddenSize)): \(resDiff)")
        #expect(normDiff < 1e-4, "Inject+RMSNorm normed diff (H=\(hiddenSize)): \(normDiff)")
      }

      // 3. Q8_0 vec1 2-col ([260x2048], wide-K [260x4096], [512x2048], and odd boundary [131x256])
      for (outF, inF) in [(260, 2048), (260, 4096), (512, 2048), (131, 256)] {
        let xVals: [Float] = (0..<inF).map { i in cos(Float(i) * 0.04) * 0.7 }
        let wBytes = makeQ80Bytes(rows: outF, inFeatures: inF, seed: outF)
        let cX = try cpu.uploadFloat32(xVals, shape: try TensorShape([1, inF]))
        let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        let cY = try cpu.allocateTensor(shape: try TensorShape([1, outF]))
        let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([1, inF]))
        let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        let gY = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
        defer {
          cpu.release(cX.buffer)
          cpu.release(cWBuf)
          cpu.release(cY.buffer)
          gpu.release(gX.buffer)
          gpu.release(gWBuf)
          gpu.release(gY.buffer)
        }
        try wBytes.withUnsafeBytes {
          try cpu.upload($0, to: cWBuf, offset: 0)
          try gpu.upload($0, to: gWBuf, offset: 0)
        }
        let cW = try MatrixWeightView(
          buffer: cWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)
        try cpu.linear(input: cX, weight: cW, output: cY)
        try gpu.linear(input: gX, weight: gW, output: gY)
        let diff = maxAbsDiff(try cpu.downloadFloat32(cY), try gpu.downloadFloat32(gY))
        #expect(diff < 5e-4, "Q8_0 vec1 2-col mismatch [\(outF)x\(inF)]: \(diff)")
      }

      // 4. Subgroup-accelerated rmsnorm.comp (small=128, cached=2048, fallback=2304)
      for groupSize in [128, 2048, 2304] {
        let xVals: [Float] = (0..<(2 * groupSize)).map { i in sin(Float(i) * 0.05) * 1.5 }
        let wVals: [Float] = (0..<groupSize).map { i in 0.8 + cos(Float(i) * 0.03) * 0.2 }
        let cX = try cpu.uploadFloat32(xVals, shape: try TensorShape([2, groupSize]))
        let cW = try cpu.uploadFloat32(wVals, shape: try TensorShape([groupSize]))
        let cY = try cpu.allocateTensor(shape: cX.shape)
        let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([2, groupSize]))
        let gW = try gpu.uploadFloat32(wVals, shape: try TensorShape([groupSize]))
        let gY = try gpu.allocateTensor(shape: gX.shape)
        defer {
          cpu.release(cX.buffer)
          cpu.release(cW.buffer)
          cpu.release(cY.buffer)
          gpu.release(gX.buffer)
          gpu.release(gW.buffer)
          gpu.release(gY.buffer)
        }
        try cpu.rmsNorm(
          input: cX, weight: cW, eps: 1e-6, weightOffset: 1.0, groupSize: groupSize, output: cY)
        try gpu.rmsNorm(
          input: gX, weight: gW, eps: 1e-6, weightOffset: 1.0, groupSize: groupSize, output: gY)
        let diff = maxAbsDiff(try cpu.downloadFloat32(cY), try gpu.downloadFloat32(gY))
        #expect(diff < 1e-4, "Subgroup rmsnorm mismatch (group=\(groupSize)): \(diff)")
      }
    }

    @Test(
      "PR #74 CoopMat 32x64x32 MoE K-Quant (all 4 formats, fused & non-fused, skewed tiles) and Split-K FlashDecoding (FP32 & FP16 KV) match CPUBackend"
    )
    func coopMat32MoEAndSplitKFlashDecodingMatchCPUBackend() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let cpu = CPUBackend()
      let gpu = try VulkanBackend()

      func makeKQuantBytes(
        format: QuantFormat, rows: Int, inFeatures: Int, seed: Int
      ) -> [UInt8] {
        let blockBytes: Int
        switch format {
        case .ggmlQ4K: blockBytes = 144
        case .ggmlQ5K: blockBytes = 176
        case .ggmlQ6K: blockBytes = 210
        case .ggmlIQ4XS: blockBytes = 136
        default: fatalError("unsupported test format")
        }
        let blocksPerRow = inFeatures / 256
        let rowBytes = blocksPerRow * blockBytes
        var bytes = [UInt8](repeating: 0, count: rows * rowBytes)
        for r in 0..<rows {
          for b in 0..<blocksPerRow {
            let base = r * rowBytes + b * blockBytes
            let mix = seed * 31 + r * 17 + b * 7
            switch format {
            case .ggmlQ4K:
              let d = Float16Bits(0.015 + Float(mix % 5) * 0.004).bitPattern
              let dmin = Float16Bits(0.005 + Float((mix + 2) % 4) * 0.002).bitPattern
              bytes[base] = UInt8(d & 0xFF)
              bytes[base + 1] = UInt8(d >> 8)
              bytes[base + 2] = UInt8(dmin & 0xFF)
              bytes[base + 3] = UInt8(dmin >> 8)
              for i in 0..<12 { bytes[base + 4 + i] = UInt8((mix + i * 11) & 0x3F) }
              for i in 0..<128 { bytes[base + 16 + i] = UInt8((mix * 3 + i * 7) & 0xFF) }
            case .ggmlQ5K:
              let d = Float16Bits(0.014 + Float(mix % 5) * 0.003).bitPattern
              let dmin = Float16Bits(0.004 + Float((mix + 1) % 4) * 0.002).bitPattern
              bytes[base] = UInt8(d & 0xFF)
              bytes[base + 1] = UInt8(d >> 8)
              bytes[base + 2] = UInt8(dmin & 0xFF)
              bytes[base + 3] = UInt8(dmin >> 8)
              for i in 0..<12 { bytes[base + 4 + i] = UInt8((mix + i * 9) & 0x3F) }
              for i in 0..<32 { bytes[base + 16 + i] = UInt8((mix + i * 13) & 0xFF) }
              for i in 0..<128 { bytes[base + 48 + i] = UInt8((mix * 5 + i * 11) & 0xFF) }
            case .ggmlQ6K:
              for i in 0..<128 { bytes[base + i] = UInt8((mix + i * 7) & 0xFF) }
              for i in 0..<64 { bytes[base + 128 + i] = UInt8((mix * 3 + i * 5) & 0xFF) }
              for i in 0..<16 {
                let s = Int8(((mix + i * 3) % 15) - 7)
                bytes[base + 192 + i] = UInt8(bitPattern: s)
              }
              let d = Float16Bits(0.012 + Float(mix % 5) * 0.003).bitPattern
              bytes[base + 208] = UInt8(d & 0xFF)
              bytes[base + 209] = UInt8(d >> 8)
            case .ggmlIQ4XS:
              let d = Float16Bits(0.010 + Float(mix % 5) * 0.002).bitPattern
              bytes[base] = UInt8(d & 0xFF)
              bytes[base + 1] = UInt8(d >> 8)
              bytes[base + 2] = UInt8((mix * 3) & 0xFF)
              bytes[base + 3] = UInt8((mix * 5) & 0xFF)
              for i in 0..<4 { bytes[base + 4 + i] = UInt8((mix + i * 17) & 0xFF) }
              for i in 0..<128 { bytes[base + 8 + i] = UInt8((mix * 7 + i * 13) & 0xFF) }
            default: break
            }
          }
        }
        return bytes
      }

      // 1. CoopMat 32x64x32 MoE（seqLen = 128, topK = 2, numExperts = 12, 非 64 倍数 outFeatures = 130）
      //    Expert ごとの件数を 40（32+8）/ 32 / 25 / 16 / 1 / 0 と意図的に偏らせ、
      //    32 行フルタイル・後半部分タイル（17..31）・前半のみ（<=16）・0 件の全境界を網羅する。
      let seqLen = 128
      let topK = 2
      let totalSlots = seqLen * topK
      let numExperts = 12
      let inDim = 256
      let outDim = 130

      var slotExperts = [Int](repeating: 0, count: totalSlots)
      let quotas = [40, 32, 25, 16, 1, 0, 24, 24, 24, 24, 23, 23]  // sum = 256
      var cursor = 0
      for (e, cnt) in quotas.enumerated() {
        for _ in 0..<cnt {
          slotExperts[cursor] = e
          cursor += 1
        }
      }
      var packedRaw = [UInt32](repeating: 0, count: seqLen * topK * 2)
      for t in 0..<seqLen {
        for k in 0..<topK {
          packedRaw[t * topK * 2 + k] = UInt32(slotExperts[t * topK + k])
          packedRaw[t * topK * 2 + topK + k] = Float(0.5).bitPattern
        }
      }
      let packedBuf = try gpu.allocate(bytes: packedRaw.count * 4, usage: .storage)
      defer { gpu.release(packedBuf) }
      try packedRaw.withUnsafeBytes { try gpu.upload($0, to: packedBuf, offset: 0) }

      let xVals: [Float] = (0..<(seqLen * inDim)).map { i in sin(Float(i) * 0.03) * 0.4 }
      let xPerSlotVals: [Float] = (0..<(totalSlots * inDim)).map { i in cos(Float(i) * 0.02) * 0.4 }
      let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([seqLen, inDim]))
      let gpuXSlot = try gpu.uploadFloat32(
        xPerSlotVals, shape: try TensorShape([totalSlots, inDim]))
      let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([seqLen, inDim]))
      let cpuXSlot = try cpu.uploadFloat32(
        xPerSlotVals, shape: try TensorShape([totalSlots, inDim]))
      defer {
        gpu.release(gpuX.buffer)
        gpu.release(gpuXSlot.buffer)
        cpu.release(cpuX.buffer)
        cpu.release(cpuXSlot.buffer)
      }

      for (fIdx, fmt) in [QuantFormat.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlIQ4XS].enumerated() {
        let gBytes = makeKQuantBytes(
          format: fmt, rows: numExperts * outDim, inFeatures: inDim, seed: 50 + fIdx)
        let uBytes = makeKQuantBytes(
          format: fmt, rows: numExperts * outDim, inFeatures: inDim, seed: 60 + fIdx)
        let sliceBytes = gBytes.count / numExperts

        let gCpuBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        let uCpuBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        let gGpuBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let uGpuBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        let gpuOutNonFused = try gpu.allocateTensor(shape: try TensorShape([totalSlots, outDim]))
        let gpuOutPerSlot = try gpu.allocateTensor(shape: try TensorShape([totalSlots, outDim]))
        let gpuOutFused = try gpu.allocateTensor(shape: try TensorShape([totalSlots, outDim]))
        defer {
          cpu.release(gCpuBuf)
          cpu.release(uCpuBuf)
          gpu.release(gGpuBuf)
          gpu.release(uGpuBuf)
          gpu.release(gpuOutNonFused.buffer)
          gpu.release(gpuOutPerSlot.buffer)
          gpu.release(gpuOutFused.buffer)
        }
        try gBytes.withUnsafeBytes {
          try cpu.upload($0, to: gCpuBuf, offset: 0)
          try gpu.upload($0, to: gGpuBuf, offset: 0)
        }
        try uBytes.withUnsafeBytes {
          try cpu.upload($0, to: uCpuBuf, offset: 0)
          try gpu.upload($0, to: uGpuBuf, offset: 0)
        }
        let gMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gGpuBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: fmt,
                byteOffset: e * sliceBytes)
            }))
        let uMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: uGpuBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: fmt,
                byteOffset: e * sliceBytes)
            }))

        try gpu.linearIndirectExperts(
          input: gpuX, perSlotInput: false, matrix: gMat, topkPacked: packedBuf, topK: topK,
          output: gpuOutNonFused)
        try gpu.linearIndirectExperts(
          input: gpuXSlot, perSlotInput: true, matrix: gMat, topkPacked: packedBuf, topK: topK,
          output: gpuOutPerSlot)
        try gpu.linearIndirectGateUpSiLU(
          input: gpuX, gate: gMat, up: uMat, topkPacked: packedBuf, topK: topK, output: gpuOutFused)

        let actualNonFused = try gpu.downloadFloat32(gpuOutNonFused)
        let actualPerSlot = try gpu.downloadFloat32(gpuOutPerSlot)
        let actualFused = try gpu.downloadFloat32(gpuOutFused)

        // CPU リファレンスを Expert ごとに一括計算（全 128 トークン×2 スロットを検証）
        var expNonFused = [Float](repeating: 0, count: totalSlots * outDim)
        var expPerSlot = [Float](repeating: 0, count: totalSlots * outDim)
        var expFused = [Float](repeating: 0, count: totalSlots * outDim)
        let cAllG = try cpu.allocateTensor(shape: try TensorShape([seqLen, outDim]))
        let cAllU = try cpu.allocateTensor(shape: try TensorShape([seqLen, outDim]))
        let cAllSlotG = try cpu.allocateTensor(shape: try TensorShape([totalSlots, outDim]))
        defer {
          cpu.release(cAllG.buffer)
          cpu.release(cAllU.buffer)
          cpu.release(cAllSlotG.buffer)
        }
        for e in 0..<numExperts where quotas[e] > 0 {
          let gView = try MatrixWeightView(
            buffer: gCpuBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: fmt,
            byteOffset: e * sliceBytes)
          let uView = try MatrixWeightView(
            buffer: uCpuBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: fmt,
            byteOffset: e * sliceBytes)
          try cpu.linear(input: cpuX, weight: gView, output: cAllG)
          try cpu.linear(input: cpuX, weight: uView, output: cAllU)
          try cpu.linear(input: cpuXSlot, weight: gView, output: cAllSlotG)
          let gHost = try cpu.downloadFloat32(cAllG)
          let uHost = try cpu.downloadFloat32(cAllU)
          let sHost = try cpu.downloadFloat32(cAllSlotG)
          for slot in 0..<totalSlots where slotExperts[slot] == e {
            let tok = slot / topK
            for d in 0..<outDim {
              let gv = gHost[tok * outDim + d]
              let uv = uHost[tok * outDim + d]
              expNonFused[slot * outDim + d] = gv
              expPerSlot[slot * outDim + d] = sHost[slot * outDim + d]
              expFused[slot * outDim + d] = (gv / (1.0 + expf(-gv))) * uv
            }
          }
        }
        let errNF = maxAbsDiff(expNonFused, actualNonFused)
        let errPS = maxAbsDiff(expPerSlot, actualPerSlot)
        let errFU = maxAbsDiff(expFused, actualFused)
        let magNF = max(expNonFused.map { abs($0) }.max() ?? 1.0, 1.0)
        let magPS = max(expPerSlot.map { abs($0) }.max() ?? 1.0, 1.0)
        let magFU = max(expFused.map { abs($0) }.max() ?? 1.0, 1.0)
        #expect(
          errNF < max(Float(0.01), magNF * Float(0.002)),
          "CoopMat32 non-fused mismatch (\(fmt)): err=\(errNF), maxMag=\(magNF)")
        #expect(
          errPS < max(Float(0.01), magPS * Float(0.002)),
          "CoopMat32 perSlot mismatch (\(fmt)): err=\(errPS), maxMag=\(magPS)")
        #expect(
          errFU < max(Float(0.01), magFU * Float(0.004)),
          "CoopMat32 fused Gate+Up mismatch (\(fmt)): err=\(errFU), maxMag=\(magFU)")
      }

      // 2. 2 段階 Split-K FlashDecoding（seqLen = 1, FP32 & FP16 KV, 境界・非 2 の冪・事前確保 KV）
      struct SplitKCase {
        let totalKVLen: Int
        let pastLen: Int
        let numQHeads: Int
        let numKVHeads: Int
        let headDim: Int
      }
      let cases: [SplitKCase] = [
        .init(totalKVLen: 512, pastLen: 511, numQHeads: 8, numKVHeads: 2, headDim: 128),
        .init(totalKVLen: 1025, pastLen: 1024, numQHeads: 16, numKVHeads: 2, headDim: 256),
        .init(totalKVLen: 2048, pastLen: 600, numQHeads: 4, numKVHeads: 1, headDim: 256),
        .init(totalKVLen: 4200, pastLen: 4199, numQHeads: 4, numKVHeads: 2, headDim: 128),
      ]
      for c in cases {
        let qCount = c.numQHeads * c.headDim
        let kvCount = c.totalKVLen * c.numKVHeads * c.headDim
        let qVals: [Float] = (0..<qCount).map { i in sin(Float(i) * 0.07) * 0.6 }
        var kVals = [Float](repeating: 0, count: kvCount)
        var vVals = [Float](repeating: 0, count: kvCount)
        let validCount = min(c.pastLen + 1, c.totalKVLen)
        for pos in 0..<c.totalKVLen {
          let rowBase = pos * c.numKVHeads * c.headDim
          for j in 0..<(c.numKVHeads * c.headDim) {
            if pos < validCount {
              kVals[rowBase + j] = cos(Float(pos * 13 + j) * 0.03) * 0.5
              vVals[rowBase + j] = sin(Float(pos * 11 + j) * 0.05) * 0.7
            } else {
              // 未来位置に巨大な毒値を入れ、validKeyCount 境界を超えて参照されないことを検証する。
              kVals[rowBase + j] = 1e4
              vVals[rowBase + j] = 1e4
            }
          }
        }
        let scale = 1.0 / sqrtf(Float(c.headDim))
        let qShape = try TensorShape([1, c.numQHeads, c.headDim])
        let kvShape = try TensorShape([c.totalKVLen, c.numKVHeads, c.headDim])

        // 2a. FP32 KV
        let cQ = try cpu.uploadFloat32(qVals, shape: qShape)
        let cK = try cpu.uploadFloat32(kVals, shape: kvShape)
        let cV = try cpu.uploadFloat32(vVals, shape: kvShape)
        let cOut = try cpu.allocateTensor(shape: qShape)
        let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
        let gK = try gpu.uploadFloat32(kVals, shape: kvShape)
        let gV = try gpu.uploadFloat32(vVals, shape: kvShape)
        let gOut = try gpu.allocateTensor(shape: qShape)
        defer {
          cpu.release(cQ.buffer)
          cpu.release(cK.buffer)
          cpu.release(cV.buffer)
          cpu.release(cOut.buffer)
          gpu.release(gQ.buffer)
          gpu.release(gK.buffer)
          gpu.release(gV.buffer)
          gpu.release(gOut.buffer)
        }
        try cpu.causalGQAAttention(
          q: cQ, k: cK, v: cV, pastLen: c.pastLen, scale: scale, output: cOut)
        try gpu.causalGQAAttention(
          q: gQ, k: gK, v: gV, pastLen: c.pastLen, scale: scale, output: gOut)
        let f32Diff = maxAbsDiff(try cpu.downloadFloat32(cOut), try gpu.downloadFloat32(gOut))
        #expect(
          f32Diff < 2e-4,
          "Split-K FP32 mismatch (kv=\(c.totalKVLen), past=\(c.pastLen), D=\(c.headDim)): \(f32Diff)"
        )

        // 2b. FP16 KV
        let kF16: [UInt16] = kVals.map { Float16Bits($0).bitPattern }
        let vF16: [UInt16] = vVals.map { Float16Bits($0).bitPattern }
        let cKF16Buf = try cpu.allocate(bytes: kF16.count * 2, usage: .storage)
        let cVF16Buf = try cpu.allocate(bytes: vF16.count * 2, usage: .storage)
        let gKF16Buf = try gpu.allocate(bytes: kF16.count * 2, usage: .storage)
        let gVF16Buf = try gpu.allocate(bytes: vF16.count * 2, usage: .storage)
        defer {
          cpu.release(cKF16Buf)
          cpu.release(cVF16Buf)
          gpu.release(gKF16Buf)
          gpu.release(gVF16Buf)
        }
        try kF16.withUnsafeBytes {
          try cpu.upload($0, to: cKF16Buf, offset: 0)
          try gpu.upload($0, to: gKF16Buf, offset: 0)
        }
        try vF16.withUnsafeBytes {
          try cpu.upload($0, to: cVF16Buf, offset: 0)
          try gpu.upload($0, to: gVF16Buf, offset: 0)
        }
        let cKF16 = try TensorView(buffer: cKF16Buf, shape: kvShape, dtype: .float16)
        let cVF16 = try TensorView(buffer: cVF16Buf, shape: kvShape, dtype: .float16)
        let gKF16 = try TensorView(buffer: gKF16Buf, shape: kvShape, dtype: .float16)
        let gVF16 = try TensorView(buffer: gVF16Buf, shape: kvShape, dtype: .float16)
        try cpu.causalGQAAttention(
          q: cQ, k: cKF16, v: cVF16, pastLen: c.pastLen, scale: scale, output: cOut)
        try gpu.causalGQAAttention(
          q: gQ, k: gKF16, v: gVF16, pastLen: c.pastLen, scale: scale, output: gOut)
        let f16Diff = maxAbsDiff(try cpu.downloadFloat32(cOut), try gpu.downloadFloat32(gOut))
        #expect(
          f16Diff < 2e-3,
          "Split-K FP16 mismatch (kv=\(c.totalKVLen), past=\(c.pastLen), D=\(c.headDim)): \(f16Diff)"
        )
      }
    }

    @Test(
      "PR #77 GPU-resident Lightning Indexer (poolIndexerKeyGroups + sparseCausalGQAAttention FP32/FP16 Decode Split-K & straddling Prefill) match CPU reference"
    )
    func gpuSparseAttentionMatchesCPUReference() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let cpu = CPUBackend()
      let gpu = try VulkanBackend()

      func cpuSparseRef(
        qVals: [Float],
        kVals: [Float],
        vVals: [Float],
        idxQVals: [Float],
        idxKVals: [Float],
        seqLen: Int,
        pastLen: Int,
        totalKVLen: Int,
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        idxNumHeads: Int,
        idxNumKVHeads: Int,
        idxHeadDim: Int,
        budget: Int,
        compressRatio: Int
      ) throws -> [Float] {
        var keyCache = IndexerKeyCache(
          numKVHeads: idxNumKVHeads, headDim: idxHeadDim, compressRatio: compressRatio)
        try keyCache.append(keys: idxKVals, tokenCount: totalKVLen)
        let groupKeys = keyCache.groupKeys
        let kGroupStride = idxNumKVHeads * idxHeadDim
        let invIdxScale = 1.0 / (Float(idxNumHeads) * sqrtf(Float(idxHeadDim)))
        let attnScale = 1.0 / sqrtf(Float(headDim))

        var out = [Float](repeating: 0, count: seqLen * numQHeads * headDim)
        let qRowElems = numQHeads * headDim
        let kvRowElems = numKVHeads * headDim

        for t in 0..<seqLen {
          let qPos = pastLen + t
          let validTokens = min(qPos + 1, totalKVLen)
          let causalCompleteGroups = min(validTokens / compressRatio, keyCache.completeGroupCount)
          var scores = [Float](repeating: 0, count: causalCompleteGroups)
          let qIdxBase = t * idxNumHeads * idxHeadDim
          for g in 0..<causalCompleteGroups {
            let kBase = g * kGroupStride
            var headSum: Float = 0
            for h in 0..<idxNumHeads {
              let kvH = h % idxNumKVHeads
              var dot: Float = 0
              for d in 0..<idxHeadDim {
                let qv = idxQVals[qIdxBase + h * idxHeadDim + d]
                let kv = groupKeys[kBase + kvH * idxHeadDim + d]
                dot += qv * kv
              }
              if dot > 0 { headSum += dot }
            }
            scores[g] = headSum * invIdxScale
          }
          let selected = LightningIndexerSelector.selectCausalTokenIndices(
            groupScores: scores,
            queryPosition: qPos,
            totalKVLen: totalKVLen,
            budget: budget,
            compressRatio: compressRatio
          )
          var gatheredK = [Float](repeating: 0, count: selected.count * kvRowElems)
          var gatheredV = [Float](repeating: 0, count: selected.count * kvRowElems)
          for (sIdx, pos) in selected.enumerated() {
            let src = pos * kvRowElems
            let dst = sIdx * kvRowElems
            for j in 0..<kvRowElems {
              gatheredK[dst + j] = kVals[src + j]
              gatheredV[dst + j] = vVals[src + j]
            }
          }
          let qSlice = Array(qVals[(t * qRowElems)..<((t + 1) * qRowElems)])
          let cQ = try cpu.uploadFloat32(qSlice, shape: try TensorShape([1, numQHeads, headDim]))
          let cK = try cpu.uploadFloat32(
            gatheredK, shape: try TensorShape([selected.count, numKVHeads, headDim]))
          let cV = try cpu.uploadFloat32(
            gatheredV, shape: try TensorShape([selected.count, numKVHeads, headDim]))
          let cO = try cpu.allocateTensor(shape: cQ.shape)
          defer {
            cpu.release(cQ.buffer)
            cpu.release(cK.buffer)
            cpu.release(cV.buffer)
            cpu.release(cO.buffer)
          }
          try cpu.causalGQAAttention(
            q: cQ, k: cK, v: cV, pastLen: selected.count - 1, scale: attnScale, output: cO)
          let stepOut = try cpu.downloadFloat32(cO)
          for j in 0..<qRowElems {
            out[t * qRowElems + j] = stepOut[j]
          }
        }
        return out
      }

      // 1. Decode（seqLen=1, totalKVLen=2500 > budget=1024, compressRatio=16 -> 156 グループから上位 64 + 末尾 4）
      //    FP32 KV と FP16 KV の双方で GPU Split-K スパース経路が CPU リファレンスと一致することを検証。
      do {
        let totalKVLen = 2500
        let pastLen = 2499
        let numQHeads = 8
        let numKVHeads = 2
        let headDim = 128
        let idxNumHeads = 4
        let idxNumKVHeads = 1
        let idxHeadDim = 128
        let budget = 1024
        let compressRatio = 16
        let rowDim = idxNumKVHeads * idxHeadDim

        let qVals = (0..<(numQHeads * headDim)).map { i in sin(Float(i) * 0.07) * 0.6 }
        let kVals = (0..<(totalKVLen * numKVHeads * headDim)).map { i in
          cos(Float(i) * 0.013) * 0.5
        }
        let vVals = (0..<(totalKVLen * numKVHeads * headDim)).map { i in
          sin(Float(i) * 0.017) * 0.6
        }
        let idxQVals = (0..<(idxNumHeads * idxHeadDim)).map { i in cos(Float(i) * 0.05) * 0.5 }
        let idxKVals = (0..<(totalKVLen * rowDim)).map { i in
          // グループ間で明確なスコア差が出るよう低周波成分を混ぜる
          sin(Float(i / (rowDim * compressRatio)) * 0.73 + Float(i % rowDim) * 0.05) * 0.4
        }

        let expected = try cpuSparseRef(
          qVals: qVals, kVals: kVals, vVals: vVals, idxQVals: idxQVals, idxKVals: idxKVals,
          seqLen: 1, pastLen: pastLen, totalKVLen: totalKVLen,
          numQHeads: numQHeads, numKVHeads: numKVHeads, headDim: headDim,
          idxNumHeads: idxNumHeads, idxNumKVHeads: idxNumKVHeads, idxHeadDim: idxHeadDim,
          budget: budget, compressRatio: compressRatio)

        let completeGroups = totalKVLen / compressRatio
        let gIdxRaw = try gpu.uploadFloat32(
          idxKVals, shape: try TensorShape([totalKVLen, rowDim]))
        let gIdxGrp = try gpu.allocateTensor(
          shape: try TensorShape([completeGroups, idxNumKVHeads, idxHeadDim]))
        let gIdxQ = try gpu.uploadFloat32(
          idxQVals, shape: try TensorShape([1, idxNumHeads, idxHeadDim]))
        let gQ = try gpu.uploadFloat32(qVals, shape: try TensorShape([1, numQHeads, headDim]))
        let gK = try gpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let gV = try gpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let gOut = try gpu.allocateTensor(shape: gQ.shape)
        defer {
          for v in [gIdxRaw, gIdxGrp, gIdxQ, gQ, gK, gV, gOut] { gpu.release(v.buffer) }
        }
        try gpu.poolIndexerKeyGroups(
          rawKeys: gIdxRaw.buffer, groupKeys: gIdxGrp.buffer,
          startGroup: 0, groupCount: completeGroups,
          compressRatio: compressRatio, rowDim: rowDim)

        // 1a. FP32 KV
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: gK, v: gV, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: 1.0 / sqrtf(Float(headDim)),
          budget: budget, compressRatio: compressRatio, output: gOut)
        let f32Diff = maxAbsDiff(expected, try gpu.downloadFloat32(gOut))
        #expect(f32Diff < 2e-4, "GPU Sparse Decode FP32 mismatch: \(f32Diff)")

        // 1b. FP16 KV
        let kF16 = kVals.map { Float16Bits($0).bitPattern }
        let vF16 = vVals.map { Float16Bits($0).bitPattern }
        let gKF16Buf = try gpu.allocate(bytes: kF16.count * 2, usage: .storage)
        let gVF16Buf = try gpu.allocate(bytes: vF16.count * 2, usage: .storage)
        defer {
          gpu.release(gKF16Buf)
          gpu.release(gVF16Buf)
        }
        try kF16.withUnsafeBytes { try gpu.upload($0, to: gKF16Buf, offset: 0) }
        try vF16.withUnsafeBytes { try gpu.upload($0, to: gVF16Buf, offset: 0) }
        let kvShape = try TensorShape([totalKVLen, numKVHeads, headDim])
        let gKF16 = try TensorView(buffer: gKF16Buf, shape: kvShape, dtype: .float16)
        let gVF16 = try TensorView(buffer: gVF16Buf, shape: kvShape, dtype: .float16)
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: gKF16, v: gVF16, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: 1.0 / sqrtf(Float(headDim)),
          budget: budget, compressRatio: compressRatio, output: gOut)
        let f16Diff = maxAbsDiff(expected, try gpu.downloadFloat32(gOut))
        #expect(f16Diff < 2e-3, "GPU Sparse Decode FP16 mismatch: \(f16Diff)")
      }

      // 2. Prefill（seqLen=12 が budget=256 境界を跨ぐケース: pastLen=250 -> 前半 6 クエリ密、後半 6 クエリ疎）
      do {
        let seqLen = 12
        let pastLen = 250
        let totalKVLen = pastLen + seqLen
        let numQHeads = 4
        let numKVHeads = 2
        let headDim = 64
        let idxNumHeads = 4
        let idxNumKVHeads = 1
        let idxHeadDim = 32
        let budget = 256
        let compressRatio = 16
        let rowDim = idxNumKVHeads * idxHeadDim

        let qVals = (0..<(seqLen * numQHeads * headDim)).map { i in sin(Float(i) * 0.04) * 0.5 }
        let kVals = (0..<(totalKVLen * numKVHeads * headDim)).map { i in
          cos(Float(i) * 0.03) * 0.5
        }
        let vVals = (0..<(totalKVLen * numKVHeads * headDim)).map { i in
          sin(Float(i) * 0.05) * 0.6
        }
        let idxQVals = (0..<(seqLen * idxNumHeads * idxHeadDim)).map { i in
          cos(Float(i) * 0.06) * 0.5
        }
        let idxKVals = (0..<(totalKVLen * rowDim)).map { i in
          sin(Float(i / (rowDim * compressRatio)) * 0.91 + Float(i % rowDim) * 0.07) * 0.5
        }

        let expected = try cpuSparseRef(
          qVals: qVals, kVals: kVals, vVals: vVals, idxQVals: idxQVals, idxKVals: idxKVals,
          seqLen: seqLen, pastLen: pastLen, totalKVLen: totalKVLen,
          numQHeads: numQHeads, numKVHeads: numKVHeads, headDim: headDim,
          idxNumHeads: idxNumHeads, idxNumKVHeads: idxNumKVHeads, idxHeadDim: idxHeadDim,
          budget: budget, compressRatio: compressRatio)

        let completeGroups = totalKVLen / compressRatio
        let gIdxRaw = try gpu.uploadFloat32(
          idxKVals, shape: try TensorShape([totalKVLen, rowDim]))
        let gIdxGrp = try gpu.allocateTensor(
          shape: try TensorShape([completeGroups, idxNumKVHeads, idxHeadDim]))
        let gIdxQ = try gpu.uploadFloat32(
          idxQVals, shape: try TensorShape([seqLen, idxNumHeads, idxHeadDim]))
        let gQ = try gpu.uploadFloat32(
          qVals, shape: try TensorShape([seqLen, numQHeads, headDim]))
        let gK = try gpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let gV = try gpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let gOut = try gpu.allocateTensor(shape: gQ.shape)
        defer {
          for v in [gIdxRaw, gIdxGrp, gIdxQ, gQ, gK, gV, gOut] { gpu.release(v.buffer) }
        }
        // 増分プーリング（前半 8 グループ + 後半残りグループ）も同時検証
        try gpu.poolIndexerKeyGroups(
          rawKeys: gIdxRaw.buffer, groupKeys: gIdxGrp.buffer,
          startGroup: 0, groupCount: 8, compressRatio: compressRatio, rowDim: rowDim)
        try gpu.poolIndexerKeyGroups(
          rawKeys: gIdxRaw.buffer, groupKeys: gIdxGrp.buffer,
          startGroup: 8, groupCount: completeGroups - 8,
          compressRatio: compressRatio, rowDim: rowDim)

        try gpu.sparseCausalGQAAttention(
          q: gQ, k: gK, v: gV, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: 1.0 / sqrtf(Float(headDim)),
          budget: budget, compressRatio: compressRatio, output: gOut)
        let prefillDiff = maxAbsDiff(expected, try gpu.downloadFloat32(gOut))
        #expect(prefillDiff < 2e-4, "GPU Sparse Prefill straddling budget mismatch: \(prefillDiff)")
      }

      // 3. Qwen4-35B-A3B 実モデル同一設定（compressRatio=4, budget=2048 -> groupBudget=512,
      //    totalKVLen=4099 [1024 グループ + 末尾 3]）＋同点タイブレーク境界を検証。
      do {
        let totalKVLen = 4099
        let pastLen = 4098
        let numQHeads = 4
        let numKVHeads = 2
        let headDim = 128
        let idxNumHeads = 4
        let idxNumKVHeads = 1
        let idxHeadDim = 128
        let budget = 2048
        let compressRatio = 4
        let rowDim = idxNumKVHeads * idxHeadDim

        let qVals = (0..<(numQHeads * headDim)).map { i in sin(Float(i) * 0.05) * 0.5 }
        let kVals = (0..<(totalKVLen * numKVHeads * headDim)).map { i in
          cos(Float(i) * 0.011) * 0.4
        }
        let vVals = (0..<(totalKVLen * numKVHeads * headDim)).map { i in
          sin(Float(i) * 0.019) * 0.5
        }
        let idxQVals = (0..<(idxNumHeads * idxHeadDim)).map { i in cos(Float(i) * 0.03) * 0.4 }
        // 一部グループを定数にして同点タイブレーク（小さいグループ番号優先）も同時に踏む
        let idxKVals = (0..<(totalKVLen * rowDim)).map { i -> Float in
          let g = i / (rowDim * compressRatio)
          if g % 7 == 0 { return 0.25 }
          return sin(Float(g) * 0.37 + Float(i % rowDim) * 0.04) * 0.4
        }

        let expected = try cpuSparseRef(
          qVals: qVals, kVals: kVals, vVals: vVals, idxQVals: idxQVals, idxKVals: idxKVals,
          seqLen: 1, pastLen: pastLen, totalKVLen: totalKVLen,
          numQHeads: numQHeads, numKVHeads: numKVHeads, headDim: headDim,
          idxNumHeads: idxNumHeads, idxNumKVHeads: idxNumKVHeads, idxHeadDim: idxHeadDim,
          budget: budget, compressRatio: compressRatio)

        let completeGroups = totalKVLen / compressRatio
        let gIdxRaw = try gpu.uploadFloat32(
          idxKVals, shape: try TensorShape([totalKVLen, rowDim]))
        let gIdxGrp = try gpu.allocateTensor(
          shape: try TensorShape([completeGroups, idxNumKVHeads, idxHeadDim]))
        let gIdxQ = try gpu.uploadFloat32(
          idxQVals, shape: try TensorShape([1, idxNumHeads, idxHeadDim]))
        let gQ = try gpu.uploadFloat32(qVals, shape: try TensorShape([1, numQHeads, headDim]))
        let gK = try gpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let gV = try gpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let gOut = try gpu.allocateTensor(shape: gQ.shape)
        defer {
          for v in [gIdxRaw, gIdxGrp, gIdxQ, gQ, gK, gV, gOut] { gpu.release(v.buffer) }
        }
        try gpu.poolIndexerKeyGroups(
          rawKeys: gIdxRaw.buffer, groupKeys: gIdxGrp.buffer,
          startGroup: 0, groupCount: completeGroups,
          compressRatio: compressRatio, rowDim: rowDim)
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: gK, v: gV, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: 1.0 / sqrtf(Float(headDim)),
          budget: budget, compressRatio: compressRatio, output: gOut)
        let diff512 = maxAbsDiff(expected, try gpu.downloadFloat32(gOut))
        #expect(diff512 < 2e-4, "GPU Sparse 4099 (groupBudget=512 + ties) mismatch: \(diff512)")
      }
    }

    @Test(
      "Phase 9 PR 2: FP32/Q8_0 32x32 CoopMat・1-Warp RMSNorm・vec4 要素演算が CPU 参照実装と一致する",
      .enabled(if: isVulkanFastPathEnabled())
    )
    func testPhase9NonMoEPrefillCoopMatAndVectorizedKernelsParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      // 1. FP32 32x32 CoopMat (端数行/列: rows=37, out=75, in=128)
      do {
        let rows = 37
        let outF = 75
        let inF = 128
        let xVals = (0..<(rows * inF)).map { sin(Float($0) * 0.031) * 0.4 }
        let wVals = (0..<(outF * inF)).map { cos(Float($0) * 0.019) * 0.3 }

        let cX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cWBuf = try cpu.allocate(bytes: wVals.count * 4, usage: .weights)
        try wVals.withUnsafeBytes { try cpu.upload($0, to: cWBuf, offset: 0) }
        let cW = try MatrixWeightView(
          buffer: cWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .none(.float32))
        let cY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        try cpu.linear(input: cX, weight: cW, output: cY)
        let expected = try cpu.downloadFloat32(cY)

        let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gWBuf = try gpu.allocate(bytes: wVals.count * 4, usage: .weights)
        try wVals.withUnsafeBytes { try gpu.upload($0, to: gWBuf, offset: 0) }
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .none(.float32))
        let gY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(gX.buffer)
          gpu.release(gWBuf)
          gpu.release(gY.buffer)
        }
        try gpu.linear(input: gX, weight: gW, output: gY)
        let actual = try gpu.downloadFloat32(gY)
        let diff = maxAbsDiff(expected, actual)
        #expect(diff < 5e-3, "linear_f32_coopmat diff=\(diff)")
        if gpu.device.cooperativeMatrixF16F32Tile16Enabled {
          #expect((gpu.dispatcher.dispatchStats()[.cooperativeMatrixF32] ?? 0) >= 1)
        }
      }

      // 2. Q8_0 32x32 CoopMat (hc_down 相当の中規模細長形状 + 非4倍数 byteOffset=34)
      do {
        let rows = 128
        let outF = 260
        let inF = 256
        let xVals = (0..<(rows * inF)).map { sin(Float($0) * 0.023) * 0.35 }
        let padBytes = 34
        let rowBytes = try QuantFormat.ggmlQ80.byteCount(forElementCount: inF)
        var rawQ8 = [UInt8](repeating: 0xAA, count: padBytes + outF * rowBytes)
        for o in 0..<outF {
          for blk in 0..<(inF / 32) {
            let scaleVal = Float16Bits(0.03125 + Float((o + blk) % 5) * 0.015625).bitPattern
            let base = padBytes + o * rowBytes + blk * 34
            rawQ8[base] = UInt8(scaleVal & 0xFF)
            rawQ8[base + 1] = UInt8(scaleVal >> 8)
            for k in 0..<32 {
              let q = Int8(((o * 7 + blk * 13 + k * 5) % 127) - 63)
              rawQ8[base + 2 + k] = UInt8(bitPattern: q)
            }
          }
        }

        let cX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cWBuf = try cpu.allocate(bytes: rawQ8.count, usage: .weights)
        try rawQ8.withUnsafeBytes { try cpu.upload($0, to: cWBuf, offset: 0) }
        let cW = try MatrixWeightView(
          buffer: cWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80,
          byteOffset: padBytes)
        let cY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        try cpu.linear(input: cX, weight: cW, output: cY)
        let expected = try cpu.downloadFloat32(cY)

        let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gWBuf = try gpu.allocate(bytes: rawQ8.count, usage: .weights)
        try rawQ8.withUnsafeBytes { try gpu.upload($0, to: gWBuf, offset: 0) }
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80,
          byteOffset: padBytes)
        let gY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(gX.buffer)
          gpu.release(gWBuf)
          gpu.release(gY.buffer)
        }
        try gpu.linear(input: gX, weight: gW, output: gY)
        let actual = try gpu.downloadFloat32(gY)
        let diff = maxAbsDiff(expected, actual)
        let maxMag = max(1.0, expected.map(abs).max() ?? 1.0)
        #expect(diff / maxMag < 2e-3, "linear_q8_0_coopmat32 relDiff=\(diff / maxMag) abs=\(diff)")
        if gpu.device.cooperativeMatrixF16F32Tile16Enabled {
          #expect((gpu.dispatcher.dispatchStats()[.cooperativeMatrixQ80Tile32] ?? 0) >= 1)
        }
      }

      // 3. 1-Warp RMSNorm (groupSize=128) & vec4 RMSNorm (groupSize=2048) + 4-wide elementwise (奇数長 1027)
      do {
        for (rows, width, grp) in [(9, 512, 128), (5, 2048, 2048)] {
          let xVals = (0..<(rows * width)).map { sin(Float($0) * 0.041) * 1.2 }
          let wVals = (0..<width).map { cos(Float($0) * 0.029) * 0.25 }
          let cX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, width]))
          let cW = try cpu.uploadFloat32(wVals, shape: try TensorShape([width]))
          let cY = try cpu.allocateTensor(shape: try TensorShape([rows, width]))
          try cpu.rmsNorm(
            input: cX, weight: cW, eps: 1e-6, weightOffset: 1.0, groupSize: grp, output: cY)
          let expected = try cpu.downloadFloat32(cY)

          let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, width]))
          let gW = try gpu.uploadFloat32(wVals, shape: try TensorShape([width]))
          let gY = try gpu.allocateTensor(shape: try TensorShape([rows, width]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gW.buffer)
            gpu.release(gY.buffer)
          }
          try gpu.rmsNorm(
            input: gX, weight: gW, eps: 1e-6, weightOffset: 1.0, groupSize: grp, output: gY)
          let diff = maxAbsDiff(expected, try gpu.downloadFloat32(gY))
          #expect(diff < 1e-4, "rmsNorm(groupSize=\(grp)) diff=\(diff)")
        }

        let oddCount = 1027
        let aVals = (0..<oddCount).map { sin(Float($0) * 0.07) * 2.0 }
        let bVals = (0..<oddCount).map { cos(Float($0) * 0.05) * 1.5 }
        let shape = try TensorShape([oddCount])
        let cA = try cpu.uploadFloat32(aVals, shape: shape)
        let cB = try cpu.uploadFloat32(bVals, shape: shape)
        let cU = try cpu.allocateTensor(shape: shape)
        let cBin = try cpu.allocateTensor(shape: shape)
        try cpu.silu(input: cA, output: cU)
        try cpu.siluMul(gate: cA, up: cB, output: cBin)

        let gA = try gpu.uploadFloat32(aVals, shape: shape)
        let gB = try gpu.uploadFloat32(bVals, shape: shape)
        let gU = try gpu.allocateTensor(shape: shape)
        let gBin = try gpu.allocateTensor(shape: shape)
        defer {
          for v in [gA, gB, gU, gBin] { gpu.release(v.buffer) }
        }
        try gpu.silu(input: gA, output: gU)
        try gpu.siluMul(gate: gA, up: gB, output: gBin)
        #expect(maxAbsDiff(try cpu.downloadFloat32(cU), try gpu.downloadFloat32(gU)) < 1e-5)
        #expect(maxAbsDiff(try cpu.downloadFloat32(cBin), try gpu.downloadFloat32(gBin)) < 1e-5)
      }

      // 4. 真の vec4 SSBO 経路（4 の倍数・16B アライン）の elementwise_unary_vec4 / elementwise_binary_vec4 数値一致
      do {
        let alignedCount = 1024
        let aVals = (0..<alignedCount).map { sin(Float($0) * 0.053) * 1.8 }
        let bVals = (0..<alignedCount).map { cos(Float($0) * 0.037) * 1.3 }
        let shape = try TensorShape([alignedCount])
        let cA = try cpu.uploadFloat32(aVals, shape: shape)
        let cB = try cpu.uploadFloat32(bVals, shape: shape)
        let cU = try cpu.allocateTensor(shape: shape)
        let cBin = try cpu.allocateTensor(shape: shape)
        try cpu.scaledSilu(input: cA, scale: 0.35, output: cU)
        try cpu.siluMul(gate: cA, up: cB, output: cBin)

        let gA = try gpu.uploadFloat32(aVals, shape: shape)
        let gB = try gpu.uploadFloat32(bVals, shape: shape)
        let gU = try gpu.allocateTensor(shape: shape)
        let gBin = try gpu.allocateTensor(shape: shape)
        defer {
          for v in [gA, gB, gU, gBin] { gpu.release(v.buffer) }
        }
        try gpu.scaledSilu(input: gA, scale: 0.35, output: gU)
        try gpu.siluMul(gate: gA, up: gB, output: gBin)
        #expect(maxAbsDiff(try cpu.downloadFloat32(cU), try gpu.downloadFloat32(gU)) < 1e-5)
        #expect(maxAbsDiff(try cpu.downloadFloat32(cBin), try gpu.downloadFloat32(gBin)) < 1e-5)
      }

    }

    @Test(
      "Phase 9 PR 3: GQA 8-Head 共有 SMEM Prefill Attention (Dense / Sparse, FP32 & FP16 KV) が CPU 参照実装と一致する",
      .enabled(if: isVulkanFastPathEnabled())
    )
    func testGQA8SharedSMEMPrefillAttentionParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      // 1. Dense GQA-8 Prefill（TILE_KV=8 の端数を含む validKeyCount: pastLen=21, seqLen=35 -> 22..56）
      do {
        let seqLen = 35
        let pastLen = 21
        let totalKVLen = pastLen + seqLen
        let numQHeads = 16
        let numKVHeads = 2
        let headDim = 256
        let scale = 1.0 / sqrtf(Float(headDim))

        let qVals = (0..<(seqLen * numQHeads * headDim)).map { sin(Float($0) * 0.017) * 0.6 }
        let kVals = (0..<(totalKVLen * numKVHeads * headDim)).map { cos(Float($0) * 0.013) * 0.5 }
        let vVals = (0..<(totalKVLen * numKVHeads * headDim)).map { sin(Float($0) * 0.029) * 0.4 }
        let qShape = try TensorShape([seqLen, numQHeads, headDim])
        let kvShape = try TensorShape([totalKVLen, numKVHeads, headDim])

        // 1a. FP32 KV
        let cQ = try cpu.uploadFloat32(qVals, shape: qShape)
        let cK = try cpu.uploadFloat32(kVals, shape: kvShape)
        let cV = try cpu.uploadFloat32(vVals, shape: kvShape)
        let cOut = try cpu.allocateTensor(shape: qShape)
        try cpu.causalGQAAttention(
          q: cQ, k: cK, v: cV, pastLen: pastLen, scale: scale, output: cOut)
        let expectedF32 = try cpu.downloadFloat32(cOut)

        let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
        let gK = try gpu.uploadFloat32(kVals, shape: kvShape)
        let gV = try gpu.uploadFloat32(vVals, shape: kvShape)
        let gOut = try gpu.allocateTensor(shape: qShape)
        defer {
          for v in [gQ, gK, gV, gOut] { gpu.release(v.buffer) }
        }
        try gpu.causalGQAAttention(
          q: gQ, k: gK, v: gV, pastLen: pastLen, scale: scale, output: gOut)
        let diffF32 = maxAbsDiff(expectedF32, try gpu.downloadFloat32(gOut))
        #expect(diffF32 < 1e-4, "gqa_attention_gqa8 FP32 KV diff=\(diffF32)")

        // 1b. FP16 KV（FP16 量子化済みの K / V で厳密比較）
        let kF16Bits = kVals.map { Float16Bits($0).bitPattern }
        let vF16Bits = vVals.map { Float16Bits($0).bitPattern }
        let kQuantVals = kF16Bits.map { Float16Bits(bitPattern: $0).floatValue }
        let vQuantVals = vF16Bits.map { Float16Bits(bitPattern: $0).floatValue }
        let cKF16Ref = try cpu.uploadFloat32(kQuantVals, shape: kvShape)
        let cVF16Ref = try cpu.uploadFloat32(vQuantVals, shape: kvShape)
        let cOutF16Ref = try cpu.allocateTensor(shape: qShape)
        try cpu.causalGQAAttention(
          q: cQ, k: cKF16Ref, v: cVF16Ref, pastLen: pastLen, scale: scale, output: cOutF16Ref)
        let expectedF16 = try cpu.downloadFloat32(cOutF16Ref)

        let gKF16Buf = try gpu.allocate(bytes: kF16Bits.count * 2, usage: .storage)
        let gVF16Buf = try gpu.allocate(bytes: vF16Bits.count * 2, usage: .storage)
        defer {
          gpu.release(gKF16Buf)
          gpu.release(gVF16Buf)
        }
        try kF16Bits.withUnsafeBytes { try gpu.upload($0, to: gKF16Buf, offset: 0) }
        try vF16Bits.withUnsafeBytes { try gpu.upload($0, to: gVF16Buf, offset: 0) }
        let gKF16 = try TensorView(buffer: gKF16Buf, shape: kvShape, dtype: .float16)
        let gVF16 = try TensorView(buffer: gVF16Buf, shape: kvShape, dtype: .float16)
        try gpu.causalGQAAttention(
          q: gQ, k: gKF16, v: gVF16, pastLen: pastLen, scale: scale, output: gOut)
        let diffF16 = maxAbsDiff(expectedF16, try gpu.downloadFloat32(gOut))
        #expect(diffF16 < 1e-4, "gqa_attention_gqa8 FP16 KV diff=\(diffF16)")
      }

      // 2. Sparse GQA-8 Prefill（選択グループ + 端数テールトークンを含むケース, FP32 & FP16 KV）
      do {
        let seqLen = 20
        let pastLen = 70
        let totalKVLen = pastLen + seqLen
        let numQHeads = 16
        let numKVHeads = 2
        let headDim = 256
        let idxNumHeads = 2
        let idxNumKVHeads = 1
        let idxHeadDim = 32
        let compressRatio = 4
        let budget = 32
        let completeGroups = totalKVLen / compressRatio
        let rowDim = idxNumKVHeads * idxHeadDim
        let scale = 1.0 / sqrtf(Float(headDim))

        let qVals = (0..<(seqLen * numQHeads * headDim)).map { sin(Float($0) * 0.019) * 0.5 }
        let kVals = (0..<(totalKVLen * numKVHeads * headDim)).map { cos(Float($0) * 0.011) * 0.5 }
        let vVals = (0..<(totalKVLen * numKVHeads * headDim)).map { sin(Float($0) * 0.023) * 0.4 }
        let idxQVals = (0..<(seqLen * idxNumHeads * idxHeadDim)).map {
          cos(Float($0) * 0.031) * 0.6
        }
        let idxRawKVals = (0..<(totalKVLen * rowDim)).map { sin(Float($0) * 0.043) * 0.7 }

        let qShape = try TensorShape([seqLen, numQHeads, headDim])
        let kvShape = try TensorShape([totalKVLen, numKVHeads, headDim])
        let idxQShape = try TensorShape([seqLen, idxNumHeads, idxHeadDim])
        let idxRawShape = try TensorShape([totalKVLen, rowDim])
        let idxGrpShape = try TensorShape([completeGroups, idxNumKVHeads, idxHeadDim])

        // CPU 参照実装（グループ平均プーリング + LightningIndexerSelector + causalGQAAttention）
        let runCPUSparseRef = { (refK: [Float], refV: [Float]) throws -> [Float] in
          var groupKeys = [Float](repeating: 0, count: completeGroups * rowDim)
          let invRatio = 1.0 / Float(compressRatio)
          for g in 0..<completeGroups {
            for r in 0..<compressRatio {
              let src = (g * compressRatio + r) * rowDim
              let dst = g * rowDim
              for d in 0..<rowDim {
                groupKeys[dst + d] += idxRawKVals[src + d] * invRatio
              }
            }
          }
          let invIdxScale = 1.0 / sqrtf(Float(idxHeadDim))
          let qRowElems = numQHeads * headDim
          let kvRowElems = numKVHeads * headDim
          var out = [Float](repeating: 0, count: seqLen * qRowElems)
          for t in 0..<seqLen {
            let qPos = pastLen + t
            let causalComplete = min(qPos + 1, totalKVLen) / compressRatio
            var scores = [Float](repeating: 0, count: causalComplete)
            let qIdxBase = t * idxNumHeads * idxHeadDim
            for g in 0..<causalComplete {
              let kBase = g * rowDim
              var headSum: Float = 0
              for h in 0..<idxNumHeads {
                let kvH = h % idxNumKVHeads
                var dot: Float = 0
                for d in 0..<idxHeadDim {
                  let qv = idxQVals[qIdxBase + h * idxHeadDim + d]
                  let kv = groupKeys[kBase + kvH * idxHeadDim + d]
                  dot += qv * kv
                }
                if dot > 0 { headSum += dot }
              }
              scores[g] = headSum * invIdxScale
            }
            let selected = LightningIndexerSelector.selectCausalTokenIndices(
              groupScores: scores, queryPosition: qPos, totalKVLen: totalKVLen,
              budget: budget, compressRatio: compressRatio)
            var gK = [Float](repeating: 0, count: selected.count * kvRowElems)
            var gV = [Float](repeating: 0, count: selected.count * kvRowElems)
            for (sIdx, pos) in selected.enumerated() {
              for j in 0..<kvRowElems {
                gK[sIdx * kvRowElems + j] = refK[pos * kvRowElems + j]
                gV[sIdx * kvRowElems + j] = refV[pos * kvRowElems + j]
              }
            }
            let qSlice = Array(qVals[(t * qRowElems)..<((t + 1) * qRowElems)])
            let cQ = try cpu.uploadFloat32(qSlice, shape: try TensorShape([1, numQHeads, headDim]))
            let cK = try cpu.uploadFloat32(
              gK, shape: try TensorShape([selected.count, numKVHeads, headDim]))
            let cV = try cpu.uploadFloat32(
              gV, shape: try TensorShape([selected.count, numKVHeads, headDim]))
            let cO = try cpu.allocateTensor(shape: cQ.shape)
            defer {
              for b in [cQ.buffer, cK.buffer, cV.buffer, cO.buffer] { cpu.release(b) }
            }
            try cpu.causalGQAAttention(
              q: cQ, k: cK, v: cV, pastLen: selected.count - 1, scale: scale, output: cO)
            let stepOut = try cpu.downloadFloat32(cO)
            for j in 0..<qRowElems {
              out[t * qRowElems + j] = stepOut[j]
            }
          }
          return out
        }

        let expectedF32 = try runCPUSparseRef(kVals, vVals)

        let gIdxRaw = try gpu.uploadFloat32(idxRawKVals, shape: idxRawShape)
        let gIdxGrp = try gpu.allocateTensor(shape: idxGrpShape)
        try gpu.poolIndexerKeyGroups(
          rawKeys: gIdxRaw.buffer, groupKeys: gIdxGrp.buffer,
          startGroup: 0, groupCount: completeGroups,
          compressRatio: compressRatio, rowDim: rowDim)
        let gIdxQ = try gpu.uploadFloat32(idxQVals, shape: idxQShape)
        let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
        let gK = try gpu.uploadFloat32(kVals, shape: kvShape)
        let gV = try gpu.uploadFloat32(vVals, shape: kvShape)
        let gOut = try gpu.allocateTensor(shape: qShape)
        defer {
          for v in [gIdxRaw, gIdxGrp, gIdxQ, gQ, gK, gV, gOut] { gpu.release(v.buffer) }
        }
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: gK, v: gV, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: scale, budget: budget, compressRatio: compressRatio,
          output: gOut)
        let diffF32 = maxAbsDiff(expectedF32, try gpu.downloadFloat32(gOut))
        #expect(diffF32 < 1e-4, "gqa_attention_sparse_gqa8 FP32 KV diff=\(diffF32)")

        // FP16 KV
        let kF16Bits = kVals.map { Float16Bits($0).bitPattern }
        let vF16Bits = vVals.map { Float16Bits($0).bitPattern }
        let kQuantVals = kF16Bits.map { Float16Bits(bitPattern: $0).floatValue }
        let vQuantVals = vF16Bits.map { Float16Bits(bitPattern: $0).floatValue }
        let expectedF16 = try runCPUSparseRef(kQuantVals, vQuantVals)

        let gKF16Buf = try gpu.allocate(bytes: kF16Bits.count * 2, usage: .storage)
        let gVF16Buf = try gpu.allocate(bytes: vF16Bits.count * 2, usage: .storage)
        defer {
          gpu.release(gKF16Buf)
          gpu.release(gVF16Buf)
        }
        try kF16Bits.withUnsafeBytes { try gpu.upload($0, to: gKF16Buf, offset: 0) }
        try vF16Bits.withUnsafeBytes { try gpu.upload($0, to: gVF16Buf, offset: 0) }
        let gKF16 = try TensorView(buffer: gKF16Buf, shape: kvShape, dtype: .float16)
        let gVF16 = try TensorView(buffer: gVF16Buf, shape: kvShape, dtype: .float16)
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: gKF16, v: gVF16, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: scale, budget: budget, compressRatio: compressRatio,
          output: gOut)
        let diffF16 = maxAbsDiff(expectedF16, try gpu.downloadFloat32(gOut))
        #expect(diffF16 < 1e-4, "gqa_attention_sparse_gqa8 FP16 KV diff=\(diffF16)")
      }
    }

    @Test(
      "Phase 9 PR 4: vec4 Indexer・Subgroup Top-K・GQA-8 Split-K (Dense/Sparse FP16)・永続スクラッチ再利用が CPU 参照実装と一致する",
      .enabled(if: isVulkanFastPathEnabled())
    )
    func testPhase9SparseDecodeGQA8SplitKAndVec4IndexerParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      // 1. Dense GQA-8 Split-K FlashDecoding（seqLen=1, validKeyCount=1100, headDim=256, FP16 KV）
      do {
        let totalKVLen = 1100
        let pastLen = 1099
        let numQHeads = 16
        let numKVHeads = 2
        let headDim = 256
        let scale = 1.0 / sqrtf(Float(headDim))
        let qShape = try TensorShape([1, numQHeads, headDim])
        let kvShape = try TensorShape([totalKVLen, numKVHeads, headDim])

        let qVals = (0..<(numQHeads * headDim)).map { sin(Float($0) * 0.021) * 0.5 }
        let kVals = (0..<(totalKVLen * numKVHeads * headDim)).map { cos(Float($0) * 0.013) * 0.45 }
        let vVals = (0..<(totalKVLen * numKVHeads * headDim)).map { sin(Float($0) * 0.017) * 0.4 }
        let kF16 = kVals.map { Float16Bits($0).bitPattern }
        let vF16 = vVals.map { Float16Bits($0).bitPattern }
        let kRef = kF16.map { Float16Bits(bitPattern: $0).floatValue }
        let vRef = vF16.map { Float16Bits(bitPattern: $0).floatValue }

        let cQ = try cpu.uploadFloat32(qVals, shape: qShape)
        let cK = try cpu.uploadFloat32(kRef, shape: kvShape)
        let cV = try cpu.uploadFloat32(vRef, shape: kvShape)
        let cOut = try cpu.allocateTensor(shape: qShape)
        try cpu.causalGQAAttention(
          q: cQ, k: cK, v: cV, pastLen: pastLen, scale: scale, output: cOut)
        let expected = try cpu.downloadFloat32(cOut)

        let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
        let gKBuf = try gpu.allocate(bytes: kF16.count * 2, usage: .storage)
        let gVBuf = try gpu.allocate(bytes: vF16.count * 2, usage: .storage)
        let gOut = try gpu.allocateTensor(shape: qShape)
        defer {
          gpu.release(gQ.buffer)
          gpu.release(gKBuf)
          gpu.release(gVBuf)
          gpu.release(gOut.buffer)
        }
        try kF16.withUnsafeBytes { try gpu.upload($0, to: gKBuf, offset: 0) }
        try vF16.withUnsafeBytes { try gpu.upload($0, to: gVBuf, offset: 0) }
        let gK = try TensorView(buffer: gKBuf, shape: kvShape, dtype: .float16)
        let gV = try TensorView(buffer: gVBuf, shape: kvShape, dtype: .float16)
        try gpu.causalGQAAttention(
          q: gQ, k: gK, v: gV, pastLen: pastLen, scale: scale, output: gOut)
        let diff = maxAbsDiff(expected, try gpu.downloadFloat32(gOut))
        #expect(diff < 1e-4, "gqa_attention_splitk_gqa8_stage1 diff=\(diff)")
      }

      // 2. Sparse GQA-8 Split-K + vec4 Indexer (idxHeadDim=128, idxNumHeads=4, groupBudget=512, 同点あり)
      do {
        let totalKVLen = 2501
        let pastLen = 2500
        let numQHeads = 16
        let numKVHeads = 2
        let headDim = 256
        let idxNumHeads = 4
        let idxNumKVHeads = 1
        let idxHeadDim = 128
        let compressRatio = 4
        let budget = 1024
        let completeGroups = totalKVLen / compressRatio
        let rowDim = idxNumKVHeads * idxHeadDim
        let scale = 1.0 / sqrtf(Float(headDim))

        let qVals = (0..<(numQHeads * headDim)).map { sin(Float($0) * 0.027) * 0.5 }
        let kVals = (0..<(totalKVLen * numKVHeads * headDim)).map { cos(Float($0) * 0.011) * 0.4 }
        let vVals = (0..<(totalKVLen * numKVHeads * headDim)).map { sin(Float($0) * 0.019) * 0.5 }
        let idxQVals = (0..<(idxNumHeads * idxHeadDim)).map { cos(Float($0) * 0.037) * 0.5 }
        let idxRawKVals = (0..<(totalKVLen * rowDim)).map { i -> Float in
          let g = i / (rowDim * compressRatio)
          if g % 9 == 0 { return 0.25 }
          return sin(Float(g) * 0.41 + Float(i % rowDim) * 0.03) * 0.5
        }
        let kF16 = kVals.map { Float16Bits($0).bitPattern }
        let vF16 = vVals.map { Float16Bits($0).bitPattern }
        let kRef = kF16.map { Float16Bits(bitPattern: $0).floatValue }
        let vRef = vF16.map { Float16Bits(bitPattern: $0).floatValue }

        // CPU 参照計算
        var groupKeys = [Float](repeating: 0, count: completeGroups * rowDim)
        let invRatio = 1.0 / Float(compressRatio)
        for g in 0..<completeGroups {
          for r in 0..<compressRatio {
            let src = (g * compressRatio + r) * rowDim
            let dst = g * rowDim
            for d in 0..<rowDim {
              groupKeys[dst + d] += idxRawKVals[src + d] * invRatio
            }
          }
        }
        let invIdxScale = 1.0 / (Float(idxNumHeads) * sqrtf(Float(idxHeadDim)))
        var scores = [Float](repeating: 0, count: completeGroups)
        for g in 0..<completeGroups {
          var headSum: Float = 0
          for h in 0..<idxNumHeads {
            var dot: Float = 0
            for d in 0..<idxHeadDim {
              let qv = idxQVals[h * idxHeadDim + d]
              let kv = groupKeys[g * rowDim + d]
              dot += qv * kv
            }
            if dot > 0 { headSum += dot }
          }
          scores[g] = headSum * invIdxScale
        }
        let selected = LightningIndexerSelector.selectCausalTokenIndices(
          groupScores: scores, queryPosition: pastLen, totalKVLen: totalKVLen,
          budget: budget, compressRatio: compressRatio)
        let kvRowElems = numKVHeads * headDim
        var gatheredK = [Float](repeating: 0, count: selected.count * kvRowElems)
        var gatheredV = [Float](repeating: 0, count: selected.count * kvRowElems)
        for (sIdx, pos) in selected.enumerated() {
          for j in 0..<kvRowElems {
            gatheredK[sIdx * kvRowElems + j] = kRef[pos * kvRowElems + j]
            gatheredV[sIdx * kvRowElems + j] = vRef[pos * kvRowElems + j]
          }
        }
        let qShape = try TensorShape([1, numQHeads, headDim])
        let cQ = try cpu.uploadFloat32(qVals, shape: qShape)
        let cK = try cpu.uploadFloat32(
          gatheredK, shape: try TensorShape([selected.count, numKVHeads, headDim]))
        let cV = try cpu.uploadFloat32(
          gatheredV, shape: try TensorShape([selected.count, numKVHeads, headDim]))
        let cOut = try cpu.allocateTensor(shape: qShape)
        try cpu.causalGQAAttention(
          q: cQ, k: cK, v: cV, pastLen: selected.count - 1, scale: scale, output: cOut)
        let expected = try cpu.downloadFloat32(cOut)

        let kvShape = try TensorShape([totalKVLen, numKVHeads, headDim])
        let gIdxRaw = try gpu.uploadFloat32(
          idxRawKVals, shape: try TensorShape([totalKVLen, rowDim]))
        let gIdxGrp = try gpu.allocateTensor(
          shape: try TensorShape([completeGroups, idxNumKVHeads, idxHeadDim]))
        let gIdxQ = try gpu.uploadFloat32(
          idxQVals, shape: try TensorShape([1, idxNumHeads, idxHeadDim]))
        let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
        let gKBuf = try gpu.allocate(bytes: kF16.count * 2, usage: .storage)
        let gVBuf = try gpu.allocate(bytes: vF16.count * 2, usage: .storage)
        let gOut = try gpu.allocateTensor(shape: qShape)
        defer {
          let toRelease = [
            gIdxRaw.buffer, gIdxGrp.buffer, gIdxQ.buffer, gQ.buffer, gKBuf, gVBuf, gOut.buffer,
          ]
          for b in toRelease {
            gpu.release(b)
          }
        }
        try kF16.withUnsafeBytes { try gpu.upload($0, to: gKBuf, offset: 0) }
        try vF16.withUnsafeBytes { try gpu.upload($0, to: gVBuf, offset: 0) }
        let gK = try TensorView(buffer: gKBuf, shape: kvShape, dtype: .float16)
        let gV = try TensorView(buffer: gVBuf, shape: kvShape, dtype: .float16)
        try gpu.poolIndexerKeyGroups(
          rawKeys: gIdxRaw.buffer, groupKeys: gIdxGrp.buffer,
          startGroup: 0, groupCount: completeGroups,
          compressRatio: compressRatio, rowDim: rowDim)
        // 同一バックエンドで 2 回連続実行し、永続スクラッチバッファの再利用と拡張の整合性も同時検証する。
        for _ in 0..<2 {
          try gpu.sparseCausalGQAAttention(
            q: gQ, k: gK, v: gV, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
            pastLen: pastLen, scale: scale, budget: budget, compressRatio: compressRatio,
            output: gOut)
          let diff = maxAbsDiff(expected, try gpu.downloadFloat32(gOut))
          #expect(diff < 1e-4, "PR 4 sparse GQA-8 Split-K + vec4 Indexer diff=\(diff)")
        }
      }
    }

    @Test(
      "Phase 9 PR 5: Shared Expert 融合 Q8_0 Gate+Up+SiLU と MoE 融合 Down+SharedSigmoid+Reduce (Q4_K/Q5_K/Q6_K/IQ4_XS, topK=8, 奇数境界) が CPU と一致する"
    )
    func phase9DecodeMoEFusedSharedGateUpAndDownReduceParity() throws {
      do {
        guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
          return
        }
        let cpu = CPUBackend()
        let gpu = try VulkanBackend()
        guard gpu.device.integerDotProduct4x8Enabled, gpu.device.capabilities.subgroupSize == 32
        else {
          return
        }

        func makeQ80Bytes(rows: Int, inFeatures: Int, seed: Int) -> [UInt8] {
          let blocksPerRow = inFeatures / 32
          let rowBytes = blocksPerRow * 34
          var out = [UInt8](repeating: 0, count: rows * rowBytes)
          for r in 0..<rows {
            for b in 0..<blocksPerRow {
              let base = r * rowBytes + b * 34
              let mix = seed * 37 + r * 19 + b * 11
              let scale = Float16Bits(0.012 + Float(mix % 7) * 0.003).bitPattern
              out[base] = UInt8(scale & 0xFF)
              out[base + 1] = UInt8(scale >> 8)
              for i in 0..<32 {
                let q = Int8(((mix + i * 7) % 31) - 15)
                out[base + 2 + i] = UInt8(bitPattern: q)
              }
            }
          }
          return out
        }

        func makeKQuantBytes(
          format: QuantFormat, rows: Int, inFeatures: Int, seed: Int
        ) -> [UInt8] {
          let blockBytes: Int
          switch format {
          case .ggmlQ4K: blockBytes = 144
          case .ggmlQ5K: blockBytes = 176
          case .ggmlQ6K: blockBytes = 210
          case .ggmlIQ4XS: blockBytes = 136
          default: fatalError("unsupported test format")
          }
          let blocksPerRow = inFeatures / 256
          let rowBytes = blocksPerRow * blockBytes
          var bytes = [UInt8](repeating: 0, count: rows * rowBytes)
          for r in 0..<rows {
            for b in 0..<blocksPerRow {
              let base = r * rowBytes + b * blockBytes
              let mix = seed * 31 + r * 17 + b * 7
              switch format {
              case .ggmlQ4K:
                let d = Float16Bits(0.015 + Float(mix % 5) * 0.004).bitPattern
                let dmin = Float16Bits(0.005 + Float((mix + 2) % 4) * 0.002).bitPattern
                bytes[base] = UInt8(d & 0xFF)
                bytes[base + 1] = UInt8(d >> 8)
                bytes[base + 2] = UInt8(dmin & 0xFF)
                bytes[base + 3] = UInt8(dmin >> 8)
                for i in 0..<12 { bytes[base + 4 + i] = UInt8((mix + i * 11) & 0x3F) }
                for i in 0..<128 { bytes[base + 16 + i] = UInt8((mix * 3 + i * 7) & 0xFF) }
              case .ggmlQ5K:
                let d = Float16Bits(0.014 + Float(mix % 5) * 0.003).bitPattern
                let dmin = Float16Bits(0.004 + Float((mix + 1) % 4) * 0.002).bitPattern
                bytes[base] = UInt8(d & 0xFF)
                bytes[base + 1] = UInt8(d >> 8)
                bytes[base + 2] = UInt8(dmin & 0xFF)
                bytes[base + 3] = UInt8(dmin >> 8)
                for i in 0..<12 { bytes[base + 4 + i] = UInt8((mix + i * 9) & 0x3F) }
                for i in 0..<32 { bytes[base + 16 + i] = UInt8((mix + i * 13) & 0xFF) }
                for i in 0..<128 { bytes[base + 48 + i] = UInt8((mix * 5 + i * 11) & 0xFF) }
              case .ggmlQ6K:
                for i in 0..<128 { bytes[base + i] = UInt8((mix + i * 7) & 0xFF) }
                for i in 0..<64 { bytes[base + 128 + i] = UInt8((mix * 3 + i * 5) & 0xFF) }
                for i in 0..<16 {
                  let s = Int8(((mix + i * 3) % 15) - 7)
                  bytes[base + 192 + i] = UInt8(bitPattern: s)
                }
                let d = Float16Bits(0.012 + Float(mix % 5) * 0.003).bitPattern
                bytes[base + 208] = UInt8(d & 0xFF)
                bytes[base + 209] = UInt8(d >> 8)
              case .ggmlIQ4XS:
                let d = Float16Bits(0.015 + Float(mix % 5) * 0.003).bitPattern
                bytes[base] = UInt8(d & 0xFF)
                bytes[base + 1] = UInt8(d >> 8)
                bytes[base + 2] = UInt8((mix * 3) & 0xFF)
                bytes[base + 3] = UInt8((mix * 5) & 0xFF)
                for i in 0..<4 { bytes[base + 4 + i] = UInt8((mix + i * 17) & 0xFF) }
                for i in 0..<128 { bytes[base + 8 + i] = UInt8((mix * 7 + i * 13) & 0xFF) }
              default:
                break
              }
            }
          }
          return bytes
        }

        let hiddenDim = 256
        // 奇数 sharedInter=65 で 2 列/WG の末尾境界（hasCol1 == false）も同時に検証する。
        let sharedInter = 65
        let routedInter = 512
        let numExperts = 10
        let topK = 8

        let xVals: [Float] = (0..<hiddenDim).map { i in cos(Float(i) * 0.05) * 0.45 }
        let routerWVals: [Float] = (0..<(numExperts * hiddenDim)).map { i in
          sin(Float(i) * 0.031) * 0.25
        }
        let sGateQ80 = makeQ80Bytes(rows: sharedInter, inFeatures: hiddenDim, seed: 3)
        let sUpQ80 = makeQ80Bytes(rows: sharedInter, inFeatures: hiddenDim, seed: 7)
        let sDownVals: [Float] = (0..<(hiddenDim * sharedInter)).map { i in
          cos(Float(i) * 0.043) * 0.12
        }
        let sGateRawWVals: [Float] = (0..<hiddenDim).map { i in sin(Float(i) * 0.09) * 0.1 }

        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([1, hiddenDim]))
        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([1, hiddenDim]))
        let cpuRouterView = try cpu.uploadFloat32(
          routerWVals, shape: try TensorShape([numExperts, hiddenDim]))
        let cpuRouterBuf = cpuRouterView.buffer
        let gpuRouterView = try gpu.uploadFloat32(
          routerWVals, shape: try TensorShape([numExperts, hiddenDim]))
        let gpuRouterBuf = gpuRouterView.buffer
        let cpuSGateBuf = try cpu.allocate(bytes: sGateQ80.count, usage: .weights)
        let gpuSGateBuf = try gpu.allocate(bytes: sGateQ80.count, usage: .weights)
        let cpuSUpBuf = try cpu.allocate(bytes: sUpQ80.count, usage: .weights)
        let gpuSUpBuf = try gpu.allocate(bytes: sUpQ80.count, usage: .weights)
        let cpuSDownView = try cpu.uploadFloat32(
          sDownVals, shape: try TensorShape([hiddenDim, sharedInter]))
        let cpuSDownBuf = cpuSDownView.buffer
        let gpuSDownView = try gpu.uploadFloat32(
          sDownVals, shape: try TensorShape([hiddenDim, sharedInter]))
        let gpuSDownBuf = gpuSDownView.buffer
        let cpuSGateRawView = try cpu.uploadFloat32(
          sGateRawWVals, shape: try TensorShape([1, hiddenDim]))
        let cpuSGateRawBuf = cpuSGateRawView.buffer
        let gpuSGateRawView = try gpu.uploadFloat32(
          sGateRawWVals, shape: try TensorShape([1, hiddenDim]))
        let gpuSGateRawBuf = gpuSGateRawView.buffer
        defer {
          for b in [
            cpuX.buffer, cpuRouterBuf, cpuSGateBuf, cpuSUpBuf, cpuSDownBuf, cpuSGateRawBuf,
          ] {
            cpu.release(b)
          }
          for b in [
            gpuX.buffer, gpuRouterBuf, gpuSGateBuf, gpuSUpBuf, gpuSDownBuf, gpuSGateRawBuf,
          ] {
            gpu.release(b)
          }
        }
        try sGateQ80.withUnsafeBytes {
          try cpu.upload($0, to: cpuSGateBuf, offset: 0)
          try gpu.upload($0, to: gpuSGateBuf, offset: 0)
        }
        try sUpQ80.withUnsafeBytes {
          try cpu.upload($0, to: cpuSUpBuf, offset: 0)
          try gpu.upload($0, to: gpuSUpBuf, offset: 0)
        }

        let cpuRouterW = try MatrixWeightView(
          buffer: cpuRouterBuf, outFeatures: numExperts, inFeatures: hiddenDim,
          quantFormat: .none(.float32))
        let gpuRouterW = try MatrixWeightView(
          buffer: gpuRouterBuf, outFeatures: numExperts, inFeatures: hiddenDim,
          quantFormat: .none(.float32))
        let cpuSGateW = try MatrixWeightView(
          buffer: cpuSGateBuf, outFeatures: sharedInter, inFeatures: hiddenDim,
          quantFormat: .ggmlQ80)
        let gpuSGateW = try MatrixWeightView(
          buffer: gpuSGateBuf, outFeatures: sharedInter, inFeatures: hiddenDim,
          quantFormat: .ggmlQ80)
        let cpuSUpW = try MatrixWeightView(
          buffer: cpuSUpBuf, outFeatures: sharedInter, inFeatures: hiddenDim, quantFormat: .ggmlQ80)
        let gpuSUpW = try MatrixWeightView(
          buffer: gpuSUpBuf, outFeatures: sharedInter, inFeatures: hiddenDim, quantFormat: .ggmlQ80)
        let cpuSDownW = try MatrixWeightView(
          buffer: cpuSDownBuf, outFeatures: hiddenDim, inFeatures: sharedInter,
          quantFormat: .none(.float32))
        let gpuSDownW = try MatrixWeightView(
          buffer: gpuSDownBuf, outFeatures: hiddenDim, inFeatures: sharedInter,
          quantFormat: .none(.float32))
        let cpuSGateRawW = try MatrixWeightView(
          buffer: cpuSGateRawBuf, outFeatures: 1, inFeatures: hiddenDim,
          quantFormat: .none(.float32))
        let gpuSGateRawW = try MatrixWeightView(
          buffer: gpuSGateRawBuf, outFeatures: 1, inFeatures: hiddenDim,
          quantFormat: .none(.float32))

        // CPU 側 Shared Expert + Top-K ルーティングを算出
        let cLogits = try cpu.allocateTensor(shape: try TensorShape([1, numExperts]))
        let cSG = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
        let cSU = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
        let cSAct = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
        let cSOut = try cpu.allocateTensor(shape: try TensorShape([1, hiddenDim]))
        let cSGateRaw = try cpu.allocateTensor(shape: try TensorShape([1, 1]))
        defer {
          for b in [
            cLogits.buffer, cSG.buffer, cSU.buffer, cSAct.buffer, cSOut.buffer, cSGateRaw.buffer,
          ] {
            cpu.release(b)
          }
        }
        try cpu.linear(input: cpuX, weight: cpuRouterW, output: cLogits)
        try cpu.linear(input: cpuX, weight: cpuSGateW, output: cSG)
        try cpu.linear(input: cpuX, weight: cpuSUpW, output: cSU)
        try cpu.siluMul(gate: cSG, up: cSU, output: cSAct)
        try cpu.linear(input: cSAct, weight: cpuSDownW, output: cSOut)
        try cpu.linear(input: cpuX, weight: cpuSGateRawW, output: cSGateRaw)

        let routerLogits = try cpu.downloadFloat32(cLogits)
        let maxL = routerLogits.max() ?? 0
        let exps = routerLogits.map { exp($0 - maxL) }
        let sumExp = exps.reduce(0, +)
        let probs = exps.map { $0 / sumExp }
        let topPairs = probs.enumerated().sorted { $0.element > $1.element }.prefix(topK)
        let wNorm = topPairs.reduce(Float(0)) { $0 + $1.element }
        let sOutVals = try cpu.downloadFloat32(cSOut)
        let sGateScalar = try cpu.downloadFloat32(cSGateRaw)[0]
        let sScale = 1.0 / (1.0 + exp(-sGateScalar))

        let formats: [QuantFormat] = [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlIQ4XS]
        for (idx, fmt) in formats.enumerated() {
          let gBytes = makeKQuantBytes(
            format: fmt, rows: numExperts * routedInter, inFeatures: hiddenDim, seed: 11 + idx)
          let uBytes = makeKQuantBytes(
            format: fmt, rows: numExperts * routedInter, inFeatures: hiddenDim, seed: 29 + idx)
          let dBytes = makeKQuantBytes(
            format: fmt, rows: numExperts * hiddenDim, inFeatures: routedInter, seed: 47 + idx)
          let gSlice = gBytes.count / numExperts
          let uSlice = uBytes.count / numExperts
          let dSlice = dBytes.count / numExperts

          let cGBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
          let cUBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
          let cDBuf = try cpu.allocate(bytes: dBytes.count, usage: .weights)
          let gGBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
          let gUBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
          let gDBuf = try gpu.allocate(bytes: dBytes.count, usage: .weights)
          defer {
            for b in [cGBuf, cUBuf, cDBuf] { cpu.release(b) }
            for b in [gGBuf, gUBuf, gDBuf] { gpu.release(b) }
          }
          try gBytes.withUnsafeBytes {
            try cpu.upload($0, to: cGBuf, offset: 0)
            try gpu.upload($0, to: gGBuf, offset: 0)
          }
          try uBytes.withUnsafeBytes {
            try cpu.upload($0, to: cUBuf, offset: 0)
            try gpu.upload($0, to: gUBuf, offset: 0)
          }
          try dBytes.withUnsafeBytes {
            try cpu.upload($0, to: cDBuf, offset: 0)
            try gpu.upload($0, to: gDBuf, offset: 0)
          }

          let gViews = try (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: gGBuf, outFeatures: routedInter, inFeatures: hiddenDim, quantFormat: fmt,
              byteOffset: e * gSlice)
          }
          let uViews = try (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: gUBuf, outFeatures: routedInter, inFeatures: hiddenDim, quantFormat: fmt,
              byteOffset: e * uSlice)
          }
          let dViews = try (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: gDBuf, outFeatures: hiddenDim, inFeatures: routedInter, quantFormat: fmt,
              byteOffset: e * dSlice)
          }
          let gateMat = try #require(ExpertMatrix(gViews))
          let upMat = try #require(ExpertMatrix(uViews))
          let downMat = try #require(ExpertMatrix(dViews))

          let gpuOutView = try #require(
            try gpu.forwardIndirectMoEDecode(
              hiddenStates: gpuX,
              routerGate: gpuRouterW,
              sharedGateProj: gpuSGateW,
              sharedUpProj: gpuSUpW,
              sharedDownProj: gpuSDownW,
              sharedExpertGate: gpuSGateRawW,
              routedGate: gateMat,
              routedUp: upMat,
              routedDown: downMat,
              topK: topK,
              normalizeWeights: true
            ))
          defer { gpu.release(gpuOutView.buffer) }
          let gpuResult = try gpu.downloadFloat32(gpuOutView)

          var expected = sOutVals.map { $0 * sScale }
          let cEG = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let cEU = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let cEAct = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let cED = try cpu.allocateTensor(shape: try TensorShape([1, hiddenDim]))
          defer {
            for b in [cEG.buffer, cEU.buffer, cEAct.buffer, cED.buffer] { cpu.release(b) }
          }
          for (e, prob) in topPairs {
            let w = prob / wNorm
            let gw = try MatrixWeightView(
              buffer: cGBuf, outFeatures: routedInter, inFeatures: hiddenDim, quantFormat: fmt,
              byteOffset: e * gSlice)
            let uw = try MatrixWeightView(
              buffer: cUBuf, outFeatures: routedInter, inFeatures: hiddenDim, quantFormat: fmt,
              byteOffset: e * uSlice)
            let dw = try MatrixWeightView(
              buffer: cDBuf, outFeatures: hiddenDim, inFeatures: routedInter, quantFormat: fmt,
              byteOffset: e * dSlice)
            try cpu.linear(input: cpuX, weight: gw, output: cEG)
            try cpu.linear(input: cpuX, weight: uw, output: cEU)
            try cpu.siluMul(gate: cEG, up: cEU, output: cEAct)
            try cpu.linear(input: cEAct, weight: dw, output: cED)
            let dVals = try cpu.downloadFloat32(cED)
            for i in 0..<hiddenDim {
              expected[i] += w * dVals[i]
            }
          }

          let err = maxAbsDiff(expected, gpuResult)
          let maxMag = max(expected.map { abs($0) }.max() ?? 1.0, 1.0)
          let tol = max(Float(0.08), maxMag * Float(0.05))
          #expect(
            err < tol,
            "PR 5 fused MoE Decode mismatch (fmt=\(fmt)): err=\(err), tol=\(tol)"
          )
        }
      }
    }

    @Test("VulkanPipelineCache.requiresSubgroupSize32 covers all Wave32 & CoopMat shaders")
    func testRequiresSubgroupSize32Coverage() {
      let wave32Shaders = [
        "linear_q8_0_vec1_2col_vec4",
        "linear_q8_0_vec1_2col_vec4_r4",
        "linear_q8_0_gate_up_silu_vec4",
        "hc_up_sigmoid_mul_mean_q8_0",
        "hc_up_sigmoid_mul_mean_q8_0_4warp",
        "indexer_score_groups_vec4",
        "indexer_select_groups",
        "linear_q4_k_moe_gate_up_q81_dp4a",
        "linear_q5_k_moe_down_reduce_dp4a",
        "linear_q4_k_moe_coopmat32",
        "linear_q8_0_coopmat",
        "linear_f16_coopmat",
        "vision_bidirectional_attn_coopmat",
        "gqa_attention_gqa8_q8",
        "gqa_attention_splitk_gqa8_stage1_q8",
        "attn_qkv_split_norm_rope",
        "gated_deltanet_step_snap",
        "topk_rows_stage1",
        "quantize_q8_1",
      ]
      for name in wave32Shaders {
        #expect(
          VulkanPipelineCache.requiresSubgroupSize32(named: name),
          "Expected requiresSubgroupSize32 == true for \(name)"
        )
      }
      #expect(!VulkanPipelineCache.requiresSubgroupSize32(named: "elementwise_binary_vec4"))
      #expect(!VulkanPipelineCache.requiresSubgroupSize32(named: "split_columns_vec4"))
      #expect(!VulkanPipelineCache.requiresSubgroupSize32(named: "hc_sigmoid_mul_reduce_vec4"))
      #expect(!VulkanPipelineCache.requiresSubgroupSize32(named: "silu_mul_tiles_32_vec4"))
      #expect(!VulkanPipelineCache.requiresSubgroupSize32(named: "split_q_gate_vec4"))
    }

    @Test("Phase 35-1: hc_sigmoid_mul_reduce_vec4・split_q_gate_vec4 の整列/非整列経路が CPU と一致")
    func testPhase35PrefillHelperVec4Parity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // (1) hc_sigmoid_mul_reduce:
      //     - (4, 516): hcCount == 4 アンロール vec4 経路（2 WG/行）
      //     - (3, 128): hcCount != 4 汎用 vec4 経路
      //     - (4, 14):  非 4 倍数スカラーフォールバック経路
      for (hcCount, hiddenSize, seqLen) in [(4, 516, 5), (3, 128, 4), (4, 14, 3)] {
        let inShape = try TensorShape([seqLen, hcCount * hiddenSize])
        let outShape = try TensorShape([seqLen, hiddenSize])
        let logitsVals: [Float] = (0..<inShape.elementCount).map {
          sin(Float($0) * 0.13) * 2.5
        }
        let normedVals: [Float] = (0..<inShape.elementCount).map {
          cos(Float($0) * 0.17) * 1.5
        }
        let cLog = try cpu.uploadFloat32(logitsVals, shape: inShape)
        let cNorm = try cpu.uploadFloat32(normedVals, shape: inShape)
        let cOut = try cpu.allocateTensor(shape: outShape)
        let gLog = try gpu.uploadFloat32(logitsVals, shape: inShape)
        let gNorm = try gpu.uploadFloat32(normedVals, shape: inShape)
        let gOut = try gpu.allocateTensor(shape: outShape)
        defer {
          cpu.release(cLog.buffer)
          cpu.release(cNorm.buffer)
          cpu.release(cOut.buffer)
          gpu.release(gLog.buffer)
          gpu.release(gNorm.buffer)
          gpu.release(gOut.buffer)
        }
        try cpu.hyperConnectionSigmoidMulMean(
          logits: cLog, normed: cNorm, hcCount: hcCount, output: cOut)
        try gpu.hyperConnectionSigmoidMulMean(
          logits: gLog, normed: gNorm, hcCount: hcCount, output: gOut)
        let err = maxAbsDiff(try cpu.downloadFloat32(cOut), try gpu.downloadFloat32(gOut))
        #expect(
          err < 1e-5,
          "hc_sigmoid_mul_reduce mismatch (hc=\(hcCount), hidden=\(hiddenSize)): err=\(err)"
        )
      }

      // (2) hc_sigmoid_mul_reduce_vec4: 非ゼロ 16B 整列 byteOffset 検証
      do {
        let hcCount = 4
        let hiddenSize = 256
        let totalSeq = 3
        let sliceSeq = 2
        let fullIn = try TensorShape([totalSeq, hcCount * hiddenSize])
        let sliceIn = try TensorShape([sliceSeq, hcCount * hiddenSize])
        let fullOut = try TensorShape([totalSeq, hiddenSize])
        let sliceOut = try TensorShape([sliceSeq, hiddenSize])
        let logitsVals: [Float] = (0..<fullIn.elementCount).map { sin(Float($0) * 0.11) }
        let normedVals: [Float] = (0..<fullIn.elementCount).map { cos(Float($0) * 0.07) }
        let cLogFull = try cpu.uploadFloat32(logitsVals, shape: fullIn)
        let cNormFull = try cpu.uploadFloat32(normedVals, shape: fullIn)
        let cOutFull = try cpu.allocateTensor(shape: fullOut)
        let gLogFull = try gpu.uploadFloat32(logitsVals, shape: fullIn)
        let gNormFull = try gpu.uploadFloat32(normedVals, shape: fullIn)
        let gOutFull = try gpu.allocateTensor(shape: fullOut)
        defer {
          cpu.release(cLogFull.buffer)
          cpu.release(cNormFull.buffer)
          cpu.release(cOutFull.buffer)
          gpu.release(gLogFull.buffer)
          gpu.release(gNormFull.buffer)
          gpu.release(gOutFull.buffer)
        }
        let inByteOff = hcCount * hiddenSize * 4
        let outByteOff = hiddenSize * 4
        let cLogSlice = try TensorView(
          buffer: cLogFull.buffer, shape: sliceIn, dtype: .float32, byteOffset: inByteOff)
        let cNormSlice = try TensorView(
          buffer: cNormFull.buffer, shape: sliceIn, dtype: .float32, byteOffset: inByteOff)
        let cOutSlice = try TensorView(
          buffer: cOutFull.buffer, shape: sliceOut, dtype: .float32, byteOffset: outByteOff)
        let gLogSlice = try TensorView(
          buffer: gLogFull.buffer, shape: sliceIn, dtype: .float32, byteOffset: inByteOff)
        let gNormSlice = try TensorView(
          buffer: gNormFull.buffer, shape: sliceIn, dtype: .float32, byteOffset: inByteOff)
        let gOutSlice = try TensorView(
          buffer: gOutFull.buffer, shape: sliceOut, dtype: .float32, byteOffset: outByteOff)
        try cpu.hyperConnectionSigmoidMulMean(
          logits: cLogSlice, normed: cNormSlice, hcCount: hcCount, output: cOutSlice)
        try gpu.hyperConnectionSigmoidMulMean(
          logits: gLogSlice, normed: gNormSlice, hcCount: hcCount, output: gOutSlice)
        let err = maxAbsDiff(
          try cpu.downloadFloat32(cOutSlice), try gpu.downloadFloat32(gOutSlice))
        #expect(err < 1e-5, "hc_sigmoid_mul_reduce_vec4 offset mismatch: err=\(err)")
      }

      // (3) split_q_gate: vec4（headDim=128）およびスカラーフォールバック（headDim=6）
      for (seqLen, heads, headDim) in [(3, 4, 128), (2, 3, 6)] {
        let qgShape = try TensorShape([seqLen, heads, headDim * 2])
        let halfShape = try TensorShape([seqLen, heads, headDim])
        let vals: [Float] = (0..<qgShape.elementCount).map { sin(Float($0) * 0.23) }
        let cQG = try cpu.uploadFloat32(vals, shape: qgShape)
        let cQ = try cpu.allocateTensor(shape: halfShape)
        let cG = try cpu.allocateTensor(shape: halfShape)
        let gQG = try gpu.uploadFloat32(vals, shape: qgShape)
        let gQ = try gpu.allocateTensor(shape: halfShape)
        let gG = try gpu.allocateTensor(shape: halfShape)
        defer {
          cpu.release(cQG.buffer)
          cpu.release(cQ.buffer)
          cpu.release(cG.buffer)
          gpu.release(gQG.buffer)
          gpu.release(gQ.buffer)
          gpu.release(gG.buffer)
        }
        try cpu.splitQGate(qGate: cQG, headDim: headDim, qOut: cQ, gateOut: cG)
        try gpu.splitQGate(qGate: gQG, headDim: headDim, qOut: gQ, gateOut: gG)
        #expect(maxAbsDiff(try cpu.downloadFloat32(cQ), try gpu.downloadFloat32(gQ)) < 1e-6)
        #expect(maxAbsDiff(try cpu.downloadFloat32(cG), try gpu.downloadFloat32(gG)) < 1e-6)
      }
    }

    @Test("Phase 35-3: causal_conv1d_silu_tiled_vec4（複数チャンク連続履歴更新・奇数長・非整列）が CPU と一致")
    func testPhase35CausalConv1DTiledVec4Parity() throws {
      #expect(!VulkanPipelineCache.requiresSubgroupSize32(named: "causal_conv1d_silu_tiled_vec4"))
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // (1) 単一タイル(16), 奇数長マルチタイル(17), 非 256 倍数チャネル(516), 履歴非更新(35), 非 4 倍数フォールバック(14)
      let cases: [(Int, Int, Bool)] = [
        (16, 512, true),
        (17, 512, true),
        (64, 516, true),
        (35, 256, false),
        (20, 14, true),
      ]
      for (seqLen, convDim, updateHistory) in cases {
        let xShape = try TensorShape([seqLen, convDim])
        let wShape = try TensorShape([convDim, 4])
        let hShape = try TensorShape([convDim, 3])
        let xVals: [Float] = (0..<xShape.elementCount).map { sin(Float($0) * 0.07) * 1.2 }
        let wVals: [Float] = (0..<wShape.elementCount).map { cos(Float($0) * 0.19) * 0.5 }
        let hVals: [Float] = (0..<hShape.elementCount).map { sin(Float($0) * 0.29) * 0.8 }

        let cX = try cpu.uploadFloat32(xVals, shape: xShape)
        let cW = try cpu.uploadFloat32(wVals, shape: wShape)
        let cH = try cpu.uploadFloat32(hVals, shape: hShape)
        let cY = try cpu.allocateTensor(shape: xShape)
        let gX = try gpu.uploadFloat32(xVals, shape: xShape)
        let gW = try gpu.uploadFloat32(wVals, shape: wShape)
        let gH = try gpu.uploadFloat32(hVals, shape: hShape)
        let gY = try gpu.allocateTensor(shape: xShape)
        defer {
          cpu.release(cX.buffer)
          cpu.release(cW.buffer)
          cpu.release(cH.buffer)
          cpu.release(cY.buffer)
          gpu.release(gX.buffer)
          gpu.release(gW.buffer)
          gpu.release(gH.buffer)
          gpu.release(gY.buffer)
        }
        try cpu.causalConv1DSiLU(
          input: cX, weight: cW, history: cH, kernelSize: 4, updateHistory: updateHistory,
          output: cY)
        try gpu.causalConv1DSiLU(
          input: gX, weight: gW, history: gH, kernelSize: 4, updateHistory: updateHistory,
          output: gY)

        let yErr = maxAbsDiff(try cpu.downloadFloat32(cY), try gpu.downloadFloat32(gY))
        let hErr = maxAbsDiff(try cpu.downloadFloat32(cH), try gpu.downloadFloat32(gH))
        #expect(
          yErr < 1e-5 && hErr < 1e-6,
          "conv1d tiled mismatch seq=\(seqLen) dim=\(convDim) upd=\(updateHistory): y=\(yErr) h=\(hErr)"
        )
      }

      // (2) 2 チャンク連続呼び出し（履歴引き継ぎ）＋非ゼロ 16B 整列 byteOffset 検証
      do {
        let convDim = 512
        let chunkSeq = 32
        let fullShape = try TensorShape([chunkSeq * 2, convDim])
        let chunkShape = try TensorShape([chunkSeq, convDim])
        let wShape = try TensorShape([convDim, 4])
        let hShape = try TensorShape([convDim, 3])
        let xVals: [Float] = (0..<fullShape.elementCount).map { cos(Float($0) * 0.05) }
        let wVals: [Float] = (0..<wShape.elementCount).map { sin(Float($0) * 0.13) * 0.4 }
        let hVals: [Float] = (0..<hShape.elementCount).map { cos(Float($0) * 0.21) * 0.6 }

        let cXFull = try cpu.uploadFloat32(xVals, shape: fullShape)
        let cW = try cpu.uploadFloat32(wVals, shape: wShape)
        let cH = try cpu.uploadFloat32(hVals, shape: hShape)
        let cYFull = try cpu.allocateTensor(shape: fullShape)
        let gXFull = try gpu.uploadFloat32(xVals, shape: fullShape)
        let gW = try gpu.uploadFloat32(wVals, shape: wShape)
        let gH = try gpu.uploadFloat32(hVals, shape: hShape)
        let gYFull = try gpu.allocateTensor(shape: fullShape)
        defer {
          cpu.release(cXFull.buffer)
          cpu.release(cW.buffer)
          cpu.release(cH.buffer)
          cpu.release(cYFull.buffer)
          gpu.release(gXFull.buffer)
          gpu.release(gW.buffer)
          gpu.release(gH.buffer)
          gpu.release(gYFull.buffer)
        }
        let chunkBytes = chunkSeq * convDim * 4
        for c in 0..<2 {
          let off = c * chunkBytes
          let cX = try TensorView(
            buffer: cXFull.buffer, shape: chunkShape, dtype: .float32, byteOffset: off)
          let cY = try TensorView(
            buffer: cYFull.buffer, shape: chunkShape, dtype: .float32, byteOffset: off)
          let gX = try TensorView(
            buffer: gXFull.buffer, shape: chunkShape, dtype: .float32, byteOffset: off)
          let gY = try TensorView(
            buffer: gYFull.buffer, shape: chunkShape, dtype: .float32, byteOffset: off)
          try cpu.causalConv1DSiLU(
            input: cX, weight: cW, history: cH, kernelSize: 4, updateHistory: true, output: cY)
          try gpu.causalConv1DSiLU(
            input: gX, weight: gW, history: gH, kernelSize: 4, updateHistory: true, output: gY)
        }
        #expect(maxAbsDiff(try cpu.downloadFloat32(cYFull), try gpu.downloadFloat32(gYFull)) < 1e-5)
        #expect(maxAbsDiff(try cpu.downloadFloat32(cH), try gpu.downloadFloat32(gH)) < 1e-6)
      }
    }
  #endif
}
