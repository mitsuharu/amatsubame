import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 28-1 Q8_0 CoopMat Coalesced Shuffle & MMA Prefetch Tests")
  struct Phase28Q80CoopMatPrefetchTests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.3) -> [Float] {
      var s = seed ^ 0x9E37_79B9_7F4A_7C15
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packQ80(rows: Int, cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 32
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 34)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0025).bitPattern
      for r in 0..<rows {
        for b in 0..<blocksPerRow {
          let base = (r * blocksPerRow + b) * 34
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<34 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func maxRelErr(_ a: [Float], _ b: [Float]) -> Float {
      var maxAbs: Float = 0
      var maxRef: Float = 1e-6
      for i in 0..<a.count {
        maxAbs = max(maxAbs, abs(a[i] - b[i]))
        maxRef = max(maxRef, abs(b[i]))
      }
      return maxAbs / maxRef
    }

    @Test("Q8_0 CoopMat 64x64 / 64x32 / 32x32 のコアレス先読み高速経路と非整列フォールバックが CPU と一致する")
    func testQ80CoopMatFastAndFallbackPathsMatchCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      struct Case {
        let label: String
        let rows: Int
        let outFeatures: Int
        let inFeatures: Int
        let byteOffset: Int
      }
      let cases: [Case] = [
        // 64x64 高速経路（4B 整列・偶数ブロック・端数行＆端数列）
        Case(
          label: "64x64-fast-aligned", rows: 256, outFeatures: 1024, inFeatures: 256,
          byteOffset: 0),
        Case(
          label: "64x64-fast-tail", rows: 140, outFeatures: 1044, inFeatures: 384,
          byteOffset: 64),
        // 64x64 Split-K 高速経路（HC [260x4096] 相当の端数行＆端数列）
        Case(
          label: "64x64-fast-splitk-hc260", rows: 132, outFeatures: 260, inFeatures: 4096,
          byteOffset: 0),
        // 64x32 Split-K 高速経路（HC [260x2048] 相当の端数列）
        Case(
          label: "64x32-fast-hc260", rows: 64, outFeatures: 260, inFeatures: 2048,
          byteOffset: 0),
        // 32x32 高速経路
        Case(label: "32x32-fast", rows: 32, outFeatures: 132, inFeatures: 256, byteOffset: 0),
        // 非 4B 整列（byteOffset % 4 == 2）＆奇数ブロック数（inFeatures = 96）フォールバック経路
        Case(
          label: "64x64-fallback-unaligned", rows: 128, outFeatures: 1024, inFeatures: 128,
          byteOffset: 2),
        Case(
          label: "64x32-fallback-oddblk", rows: 64, outFeatures: 260, inFeatures: 96,
          byteOffset: 0),
      ]

      for (ci, tc) in cases.enumerated() {
        let xHost = makeFloatData(tc.rows * tc.inFeatures, seed: UInt64(28100 + ci * 10))
        let wBytes = packQ80(
          rows: tc.outFeatures, cols: tc.inFeatures, seed: UInt64(28101 + ci * 10))
        var paddedW = [UInt8](repeating: 0, count: tc.byteOffset)
        paddedW.append(contentsOf: wBytes)

        let xGpu = try gpu.uploadFloat32(xHost, shape: try TensorShape([tc.rows, tc.inFeatures]))
        let wGpuBuf = try gpu.allocate(bytes: paddedW.count, usage: .weights)
        try paddedW.withUnsafeBytes { try gpu.upload($0, to: wGpuBuf, offset: 0) }
        let yGpu = try gpu.allocateTensor(shape: try TensorShape([tc.rows, tc.outFeatures]))
        defer {
          gpu.release(xGpu.buffer)
          gpu.release(wGpuBuf)
          gpu.release(yGpu.buffer)
        }
        let wGpu = try MatrixWeightView(
          buffer: wGpuBuf, outFeatures: tc.outFeatures, inFeatures: tc.inFeatures,
          quantFormat: .ggmlQ80, byteOffset: tc.byteOffset)
        try gpu.linear(input: xGpu, weight: wGpu, output: yGpu)

        let xCpu = try cpu.uploadFloat32(xHost, shape: try TensorShape([tc.rows, tc.inFeatures]))
        let wCpuBuf = try cpu.allocate(bytes: paddedW.count, usage: .weights)
        try paddedW.withUnsafeBytes { try cpu.upload($0, to: wCpuBuf, offset: 0) }
        let yCpu = try cpu.allocateTensor(shape: try TensorShape([tc.rows, tc.outFeatures]))
        defer {
          cpu.release(xCpu.buffer)
          cpu.release(wCpuBuf)
          cpu.release(yCpu.buffer)
        }
        let wCpu = try MatrixWeightView(
          buffer: wCpuBuf, outFeatures: tc.outFeatures, inFeatures: tc.inFeatures,
          quantFormat: .ggmlQ80, byteOffset: tc.byteOffset)
        try cpu.linear(input: xCpu, weight: wCpu, output: yCpu)

        let actual = try gpu.downloadFloat32(yGpu)
        let expected = try cpu.downloadFloat32(yCpu)
        let rel = maxRelErr(actual, expected)
        #expect(rel < 1e-2, "\(tc.label) maxRelErr=\(rel)")
        for v in actual {
          #expect(v.isFinite, "\(tc.label) produced non-finite output")
        }
      }
    }
  }
#endif
