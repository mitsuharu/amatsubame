import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isPhase20VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicQ80Floats(count: Int, seed: UInt64, scale: Float = 0.05) -> [Float] {
  var state = seed ^ 0x9E37_79B9_7F4A_7C15
  var out = [Float](repeating: 0, count: count)
  for i in 0..<count {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let v = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
    out[i] = v * scale
  }
  return out
}

private func quantizeToGGMLQ80(_ values: [Float]) -> [UInt8] {
  precondition(values.count % 32 == 0)
  let blocks = values.count / 32
  var out = [UInt8](repeating: 0, count: blocks * 34)
  for b in 0..<blocks {
    let base = b * 32
    var amax: Float = 0
    for i in 0..<32 {
      let a = abs(values[base + i])
      if a > amax { amax = a }
    }
    let scale = amax / 127.0
    let invScale: Float = scale > 0 ? (1.0 / scale) : 0
    let f16Bits = Float16(scale).bitPattern
    let outBase = b * 34
    out[outBase + 0] = UInt8(f16Bits & 0xFF)
    out[outBase + 1] = UInt8((f16Bits >> 8) & 0xFF)
    for i in 0..<32 {
      let q = max(-127, min(127, Int((values[base + i] * invScale).rounded())))
      out[outBase + 2 + i] = UInt8(bitPattern: Int8(q))
    }
  }
  return out
}

private func maxAbsDiffQ80(_ a: [Float], _ b: [Float]) -> Float {
  guard a.count == b.count else { return .infinity }
  var m: Float = 0
  for i in 0..<a.count {
    let d = abs(a[i] - b[i])
    if d > m { m = d }
  }
  return m
}

@Suite("Phase 20-1: Narrow High-K Q8_0 Split-K CoopMat Tests")
struct Phase20Q80SplitKCoopMatTests {
  @Test(
    "VulkanKernelDispatcher が細長高 K Q8_0 形状（[260x8192], [512x2048], [64x2048]）で 64x32 Split-K CoopMat を選択する"
  )
  func dispatcherSelectsSplitKQ80Tile64x32() throws {
    let caps = DeviceCapabilities(
      deviceName: "MockRTX",
      vramBytes: 16 * 1024 * 1024 * 1024,
      maxKernelTier: .cooperativeMatrix,
      subgroupSize: 32,
      supportsFloat16: true,
      supportsBFloat16: true,
      supportsCooperativeMatrix: true,
      cooperativeMatrixTile16Enabled: true,
      supportsIntDotProduct: true,
      supportsFloat8: false,
      supportsFloat4: false
    )
    let dispatcher = VulkanKernelDispatcher(
      capabilities: caps,
      cooperativeMatrixTile16Enabled: true
    )

    // pp64 の HC [260x8192]、Shared Expert [512x2048]、GDN inProjBA [64x2048] は 64x32 Split-K、
    // pp256 の HC [260x8192]（M>=128, K>=4096）は X 再読込を 9->5 回へ削減する 64x64 Split-K を選択する。
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 64, outFeatures: 260, inFeatures: 8192, format: .ggmlQ80, byteOffset: 0
      ) == .cooperativeMatrixQ80Tile64x32
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 256, outFeatures: 260, inFeatures: 8192, format: .ggmlQ80, byteOffset: 0
      ) == .cooperativeMatrixQ80
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 64, outFeatures: 512, inFeatures: 2048, format: .ggmlQ80, byteOffset: 0
      ) == .cooperativeMatrixQ80Tile64x32
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 64, outFeatures: 64, inFeatures: 2048, format: .ggmlQ80, byteOffset: 0
      ) == .cooperativeMatrixQ80Tile64x32
    )
    // 大規模行列（64x64 >= 64 WG）は引き続き 64x64 を維持
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 256, outFeatures: 4096, inFeatures: 2048, format: .ggmlQ80, byteOffset: 0
      ) == .cooperativeMatrixQ80
    )
    // Decode (rows=1) は baselineQ80 (vec4 / 2col) を維持
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: 260, inFeatures: 8192, format: .ggmlQ80, byteOffset: 0
      ) == .baselineQ80
    )
  }

  #if canImport(CVulkan)
    @Test(
      "64x32 / 32x32 Split-K linear_q8_0_coopmat32（[260x8192], [512x2048], [64x2048], 端数形状）が CPU と数値一致する",
      .enabled(if: isPhase20VulkanEnabled())
    )
    func q80CoopMatSplitKParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      // - (64, 260, 8192): pp64 HC 結合射影（splitK = 8, 末尾 4 列端数 + 0..256 直接 coopMatStore）
      // - (256, 260, 8192): pp256 HC 結合射影（splitK = 4）
      // - (64, 512, 2048): pp64 Shared Expert（splitK = 4）
      // - (64, 64, 2048): pp64 GDN inProjBA（splitK = 8）
      // - (37, 67, 2048): 非 16 倍数 M/N 境界（sC フォールバック経路含む）
      let shapes: [(Int, Int, Int)] = [
        (64, 260, 8192),
        (256, 260, 8192),
        (64, 512, 2048),
        (64, 64, 2048),
        (37, 67, 2048),
      ]

      for (idx, (rows, outDim, inDim)) in shapes.enumerated() {
        let xVals = makeDeterministicQ80Floats(
          count: rows * inDim, seed: UInt64(idx + 31), scale: 0.15
        )
        let wFloats = makeDeterministicQ80Floats(
          count: outDim * inDim, seed: UInt64(idx + 127), scale: 0.04
        )
        let wBytes = quantizeToGGMLQ80(wFloats)

        let xCPU = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
        let wCPUBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: wCPUBuf, offset: 0) }
        let yCPU = try cpu.allocateTensor(shape: try TensorShape([rows, outDim]))
        defer {
          cpu.release(xCPU.buffer)
          cpu.release(wCPUBuf)
          cpu.release(yCPU.buffer)
        }
        let wCPU = try MatrixWeightView(
          buffer: wCPUBuf,
          outFeatures: outDim,
          inFeatures: inDim,
          quantFormat: .ggmlQ80,
          byteOffset: 0
        )
        try cpu.linear(input: xCPU, weight: wCPU, output: yCPU)
        let expected = try cpu.downloadFloat32(yCPU)

        let xGPU = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
        let wGPUBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: wGPUBuf, offset: 0) }
        let yGPU = try gpu.allocateTensor(shape: try TensorShape([rows, outDim]))
        defer {
          gpu.release(xGPU.buffer)
          gpu.release(wGPUBuf)
          gpu.release(yGPU.buffer)
        }
        let wGPU = try MatrixWeightView(
          buffer: wGPUBuf,
          outFeatures: outDim,
          inFeatures: inDim,
          quantFormat: .ggmlQ80,
          byteOffset: 0
        )
        try gpu.linear(input: xGPU, weight: wGPU, output: yGPU)
        let actual = try gpu.downloadFloat32(yGPU)

        let diff = maxAbsDiffQ80(expected, actual)
        #expect(
          diff < 2e-2,
          "Q8_0 Split-K CoopMat mismatch for shape (\(rows), \(outDim), \(inDim)): maxAbsDiff=\(diff)"
        )
      }
    }
  #endif
}
