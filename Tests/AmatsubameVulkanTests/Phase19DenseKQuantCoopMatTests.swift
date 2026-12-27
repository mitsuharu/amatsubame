import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isPhase19VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicFloats(count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
  var state = seed ^ 0x9E37_79B9_7F4A_7C15
  var out = [Float](repeating: 0, count: count)
  for i in 0..<count {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let v = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
    out[i] = v * scale
  }
  return out
}

private func makeDeterministicKQuantBytes(
  format: QuantFormat, outDim: Int, inDim: Int, seed: UInt64
) -> Data {
  let blocksPerRow = inDim / 256
  let blockBytes: Int
  switch format {
  case .ggmlQ4K: blockBytes = 144
  case .ggmlQ5K: blockBytes = 176
  case .ggmlQ6K: blockBytes = 210
  default: fatalError("Unsupported test format")
  }
  let rowBytes = blocksPerRow * blockBytes
  var data = Data(count: outDim * rowBytes)
  var state = seed ^ 0xA076_1D64_78BD_642F
  data.withUnsafeMutableBytes { raw in
    let ptr = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
    for row in 0..<outDim {
      for blk in 0..<blocksPerRow {
        let base = row * rowBytes + blk * blockBytes
        switch format {
        case .ggmlQ4K:
          // d = Float16(0.002) ≈ 0x1818, dmin = Float16(0.001) ≈ 0x1418
          ptr[base + 0] = 0x18
          ptr[base + 1] = 0x18
          ptr[base + 2] = 0x18
          ptr[base + 3] = 0x14
          for s in 0..<12 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 4 + s] = UInt8((state >> 48) & 0x3F)
          }
          for q in 0..<128 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 16 + q] = UInt8(truncatingIfNeeded: state >> 56)
          }
        case .ggmlQ5K:
          ptr[base + 0] = 0x18
          ptr[base + 1] = 0x18
          ptr[base + 2] = 0x18
          ptr[base + 3] = 0x14
          for s in 0..<12 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 4 + s] = UInt8((state >> 48) & 0x3F)
          }
          for qh in 0..<32 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 16 + qh] = UInt8(truncatingIfNeeded: state >> 56)
          }
          for qs in 0..<128 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 48 + qs] = UInt8(truncatingIfNeeded: state >> 56)
          }
        case .ggmlQ6K:
          for i in 0..<192 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + i] = UInt8(truncatingIfNeeded: state >> 56)
          }
          for sc in 0..<16 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            let v = Int8(bitPattern: UInt8((state >> 48) & 0x1F)) &- 16
            ptr[base + 192 + sc] = UInt8(bitPattern: v)
          }
          ptr[base + 208] = 0x18
          ptr[base + 209] = 0x14
        default:
          break
        }
      }
    }
  }
  return data
}

@Suite("Phase 19-1: Dense Q4_K / Q5_K / Q6_K CoopMat GEMM Tests")
struct Phase19DenseKQuantCoopMatTests {
  // MARK: - Tier 1 ディスパッチャ単体テスト（全プラットフォーム共通）

  @Test("VulkanKernelDispatcher が Dense Q4_K/Q5_K/Q6_K の 64x64 と 64x32 CoopMat を正確に選択する")
  func denseKQuantCoopMatDispatchSelection() throws {
    let caps = DeviceCapabilities(
      deviceName: "Test GPU",
      vramBytes: 16 * 1024 * 1024 * 1024,
      maxKernelTier: .cooperativeMatrix,
      subgroupSize: 32,
      supportsFloat16: true,
      supportsBFloat16: true,
      supportsCooperativeMatrix: true
    )
    let dispatcher = VulkanKernelDispatcher(
      capabilities: caps, cooperativeMatrixTile16Enabled: true)

    // 大形状 [256, 2048, 2048]: tileCount64 = 4 * 32 = 128 >= 64 -> 64x64 CoopMat
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 256, outFeatures: 2048, inFeatures: 2048, format: .ggmlQ4K, byteOffset: 0
      ) == .cooperativeMatrixQ4K
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 256, outFeatures: 2048, inFeatures: 2048, format: .ggmlQ5K, byteOffset: 0
      ) == .cooperativeMatrixQ5K
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 256, outFeatures: 2048, inFeatures: 2048, format: .ggmlQ6K, byteOffset: 2
      ) == .cooperativeMatrixQ6K
    )

    // 中・細長形状 [64, 512, 2048]: tileCount64 = 1 * 8 = 8 < 64 -> 64x32 CoopMat
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 64, outFeatures: 512, inFeatures: 2048, format: .ggmlQ4K, byteOffset: 0
      ) == .cooperativeMatrixQ4KTile64x32
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 64, outFeatures: 512, inFeatures: 2048, format: .ggmlQ5K, byteOffset: 0
      ) == .cooperativeMatrixQ5KTile64x32
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 64, outFeatures: 512, inFeatures: 2048, format: .ggmlQ6K, byteOffset: 0
      ) == .cooperativeMatrixQ6KTile64x32
    )

    // Decode (rows == 1) や非 16B アライン Q4_K は baseline 経路へフォールバック
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: 2048, inFeatures: 2048, format: .ggmlQ4K, byteOffset: 0
      ) == .baselineQ4K
    )
    #expect(
      try dispatcher.selectLinearKernel(
        rows: 64, outFeatures: 2048, inFeatures: 2048, format: .ggmlQ4K, byteOffset: 4
      ) == .baselineQ4K
    )
  }

  // MARK: - Tier 3 Vulkan Validation Layer 数値一致テスト

  #if canImport(CVulkan)
    @Test(
      "Dense Q4_K / Q5_K / Q6_K の 64x64・64x32・端数形状 CoopMat が CPU 参照と一致する",
      .enabled(if: isPhase19VulkanEnabled())
    )
    func denseKQuantCoopMatParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let formats: [QuantFormat] = [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K]
      // (rows, outDim, inDim):
      // - (256, 1024, 512): tileCount64 = 4*16 = 64 -> 64x64 CoopMat 直接書込経路
      // - (64, 512, 512): tileCount64 = 1*8 = 8 -> 64x32 CoopMat 直接書込経路
      // - (37, 73, 512): 端数 M/N 境界 -> 64x32 CoopMat + sC フォールバック経路
      let shapes: [(Int, Int, Int)] = [
        (256, 1024, 512),
        (64, 512, 512),
        (37, 73, 512),
      ]

      for (fIdx, format) in formats.enumerated() {
        for (sIdx, (rows, outDim, inDim)) in shapes.enumerated() {
          let seed = UInt64(fIdx * 100 + sIdx * 13 + 7)
          let xVals = makeDeterministicFloats(count: rows * inDim, seed: seed, scale: 0.3)
          let wBytes = makeDeterministicKQuantBytes(
            format: format, outDim: outDim, inDim: inDim, seed: seed + 999)

          let xCPU = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
          let wCPUBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          let yCPU = try cpu.allocateTensor(shape: try TensorShape([rows, outDim]))
          defer {
            cpu.release(xCPU.buffer)
            cpu.release(wCPUBuf)
            cpu.release(yCPU.buffer)
          }
          try wBytes.withUnsafeBytes { try cpu.upload($0, to: wCPUBuf, offset: 0) }
          let wCPU = try MatrixWeightView(
            buffer: wCPUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: 0)
          try cpu.linear(input: xCPU, weight: wCPU, output: yCPU)
          let expected = try cpu.downloadFloat32(yCPU)

          let xGPU = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
          let wGPUBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          let yGPU = try gpu.allocateTensor(shape: try TensorShape([rows, outDim]))
          defer {
            gpu.release(xGPU.buffer)
            gpu.release(wGPUBuf)
            gpu.release(yGPU.buffer)
          }
          try wBytes.withUnsafeBytes { try gpu.upload($0, to: wGPUBuf, offset: 0) }
          let wGPU = try MatrixWeightView(
            buffer: wGPUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: 0)
          try gpu.linear(input: xGPU, weight: wGPU, output: yGPU)
          let actual = try gpu.downloadFloat32(yGPU)

          var maxErr: Float = 0
          for i in 0..<expected.count {
            let d = abs(actual[i] - expected[i])
            if d > maxErr { maxErr = d }
          }
          #expect(
            maxErr < 2e-2,
            "\(format.displayName) shape (\(rows), \(outDim), \(inDim)) maxErr = \(maxErr)"
          )
        }
      }
    }
  #endif
}
