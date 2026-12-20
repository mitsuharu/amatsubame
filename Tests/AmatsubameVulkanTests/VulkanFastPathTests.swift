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
}
