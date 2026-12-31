import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 33-2 Dense K-Quant dp4a_2col R1/R4 Split & Coalesced wU32 Tests")
  struct Phase33KQuantDp4a2ColR4Tests {
    private func makeFloatData(_ count: Int, seed: UInt64) -> [Float] {
      var s = seed
      return (0..<count).map { _ in
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let v = Float(Int32(bitPattern: UInt32(truncatingIfNeeded: s >> 33)) % 1000) / 1000.0
        return v * 0.5
      }
    }

    private func packQ4K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 144)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1
        return UInt8(truncatingIfNeeded: s >> 56)
      }
      for r in 0..<rows {
        for b in 0..<blocksPerRow {
          let base = (r * blocksPerRow + b) * 144
          let d16 = Float16Bits(0.00022).bitPattern
          let dmin16 = Float16Bits(0.00011).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<144 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packQ5K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 176)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1
        return UInt8(truncatingIfNeeded: s >> 56)
      }
      for r in 0..<rows {
        for b in 0..<blocksPerRow {
          let base = (r * blocksPerRow + b) * 176
          let d16 = Float16Bits(0.00015).bitPattern
          let dmin16 = Float16Bits(0.00008).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<176 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packQ6K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 210)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1
        return UInt8(truncatingIfNeeded: s >> 56)
      }
      for r in 0..<rows {
        for b in 0..<blocksPerRow {
          let base = (r * blocksPerRow + b) * 210
          for i in 0..<208 { bytes[base + i] = nextByte() }
          let d16 = Float16Bits(0.00018).bitPattern
          bytes[base + 208] = UInt8(d16 & 0xFF)
          bytes[base + 209] = UInt8(d16 >> 8)
        }
      }
      return bytes
    }

    @Test("requiresSubgroupSize32 covers all K-Quant dp4a_2col and _2col_r4 variants")
    func testRequiresSubgroupSize32CoversKQuant2ColR4() {
      for name in [
        "linear_q4_k_dp4a_2col",
        "linear_q4_k_dp4a_2col_r4",
        "linear_q5_k_dp4a_2col",
        "linear_q5_k_dp4a_2col_r4",
        "linear_q6_k_dp4a_2col",
        "linear_q6_k_dp4a_2col_r4",
      ] {
        #expect(VulkanPipelineCache.requiresSubgroupSize32(named: name))
      }
    }

    @Test("Q4_K / Q5_K / Q6_K dp4a_2col（rows=1）および _2col_r4（rows=2..4・奇数末尾列・オフセット）が CPU と一致する")
    func testKQuantDp4a2ColR1AndR4MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let cases: [(QuantFormat, Int, Int, Int, Int)] = [
        (.ggmlQ4K, 1, 1025, 512, 0),
        (.ggmlQ4K, 2, 1031, 512, 16),
        (.ggmlQ4K, 3, 1025, 768, 32),
        (.ggmlQ4K, 4, 1024, 512, 16),
        (.ggmlQ5K, 1, 1025, 512, 0),
        (.ggmlQ5K, 2, 1031, 512, 16),
        (.ggmlQ5K, 3, 1025, 768, 32),
        (.ggmlQ5K, 4, 1024, 512, 16),
        (.ggmlQ6K, 1, 1025, 512, 0),
        (.ggmlQ6K, 2, 1031, 512, 2),
        (.ggmlQ6K, 3, 1025, 768, 1),
        (.ggmlQ6K, 4, 1024, 512, 3),
      ]

      for (idx, (fmt, rows, outF, inF, padBytes)) in cases.enumerated() {
        let xVals = makeFloatData(rows * inF, seed: UInt64(33200 + idx))
        let rawW: [UInt8]
        switch fmt {
        case .ggmlQ4K: rawW = packQ4K(outF, inF, seed: UInt64(33300 + idx))
        case .ggmlQ5K: rawW = packQ5K(outF, inF, seed: UInt64(33400 + idx))
        case .ggmlQ6K: rawW = packQ6K(outF, inF, seed: UInt64(33500 + idx))
        default: fatalError("unexpected format")
        }
        var paddedW = [UInt8](repeating: 0, count: padBytes)
        paddedW.append(contentsOf: rawW)

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gpuWBuf = try gpu.allocate(bytes: paddedW.count, usage: .weights)
        try paddedW.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
        let gpuW = try MatrixWeightView(
          buffer: gpuWBuf, outFeatures: outF, inFeatures: inF,
          quantFormat: fmt, byteOffset: padBytes)
        let gpuY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuWBuf)
          gpu.release(gpuY.buffer)
        }
        try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
        let got = try gpu.downloadFloat32(gpuY)

        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cpuWBuf = try cpu.allocate(bytes: paddedW.count, usage: .weights)
        try paddedW.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
        let cpuW = try MatrixWeightView(
          buffer: cpuWBuf, outFeatures: outF, inFeatures: inF,
          quantFormat: fmt, byteOffset: padBytes)
        let cpuY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuWBuf)
          cpu.release(cpuY.buffer)
        }
        try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
        let expected = try cpu.downloadFloat32(cpuY)

        var maxAbs: Float = 0
        for i in 0..<expected.count {
          maxAbs = max(maxAbs, abs(got[i] - expected[i]))
        }
        #expect(
          maxAbs < 0.08,
          "K-Quant 2col mismatch fmt=\(fmt) rows=\(rows) outF=\(outF) inF=\(inF) pad=\(padBytes) maxAbs=\(maxAbs)"
        )
      }
    }
  }
#endif
