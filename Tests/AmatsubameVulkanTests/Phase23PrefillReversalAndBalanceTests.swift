import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 23-3 Unfused CoopMat MoE Prefill & Branchless K4 / IQ4_XS Tests")
  struct Phase23PrefillReversalAndBalanceTests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
      var s = seed
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packQ4K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 144)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 144
          let d16 = Float16Bits(0.0004).bitPattern
          let dmin16 = Float16Bits(0.0002).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<16 { bytes[base + i] = nextByte() }
          for i in 16..<144 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packQ5K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 176)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 176
          let d16 = Float16Bits(0.0003).bitPattern
          let dmin16 = Float16Bits(0.00015).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<16 { bytes[base + i] = nextByte() }
          for i in 16..<176 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packIQ4XS(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 136)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 136
          let d16 = Float16Bits(0.00015).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<136 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packBytes(format: QuantFormat, rows: Int, cols: Int, seed: UInt64) -> [UInt8] {
      switch format {
      case .ggmlQ4K: return packQ4K(rows, cols, seed: seed)
      case .ggmlQ5K: return packQ5K(rows, cols, seed: seed)
      case .ggmlIQ4XS: return packIQ4XS(rows, cols, seed: seed)
      default: fatalError("Unexpected format \(format)")
      }
    }

    @Test("非融合 CoopMat MoE Prefill（TILE_M16 / TILE_M32・Q4_K / IQ4_XS / 混在量子化）が CPU と厳密一致する")
    func testUnfusedCoopMatMoEPrefillParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let numExperts = 8
      let topK = 2
      let hidden = 512
      let inter = 256

      let cases: [(seqLen: Int, gateFmt: QuantFormat, upFmt: QuantFormat, downFmt: QuantFormat)] = [
        (32, .ggmlQ4K, .ggmlQ4K, .ggmlQ5K),
        (144, .ggmlIQ4XS, .ggmlIQ4XS, .ggmlQ5K),
        (144, .ggmlIQ4XS, .ggmlQ4K, .ggmlQ5K),
      ]

      for (caseIdx, c) in cases.enumerated() {
        let gBytes = packBytes(
          format: c.gateFmt, rows: numExperts * inter, cols: hidden, seed: UInt64(100 + caseIdx))
        let uBytes = packBytes(
          format: c.upFmt, rows: numExperts * inter, cols: hidden, seed: UInt64(200 + caseIdx))
        let dBytes = packBytes(
          format: c.downFmt, rows: numExperts * hidden, cols: inter, seed: UInt64(300 + caseIdx))

        let gStride = gBytes.count / numExperts
        let uStride = uBytes.count / numExperts
        let dStride = dBytes.count / numExperts

        let gBufG = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let uBufG = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        let dBufG = try gpu.allocate(bytes: dBytes.count, usage: .weights)
        defer {
          gpu.release(gBufG)
          gpu.release(uBufG)
          gpu.release(dBufG)
        }
        try gBytes.withUnsafeBytes { try gpu.upload($0, to: gBufG, offset: 0) }
        try uBytes.withUnsafeBytes { try gpu.upload($0, to: uBufG, offset: 0) }
        try dBytes.withUnsafeBytes { try gpu.upload($0, to: dBufG, offset: 0) }

        let gViews = try (0..<numExperts).map { e in
          try MatrixWeightView(
            buffer: gBufG, outFeatures: inter, inFeatures: hidden,
            quantFormat: c.gateFmt, byteOffset: e * gStride)
        }
        let uViews = try (0..<numExperts).map { e in
          try MatrixWeightView(
            buffer: uBufG, outFeatures: inter, inFeatures: hidden,
            quantFormat: c.upFmt, byteOffset: e * uStride)
        }
        let dViews = try (0..<numExperts).map { e in
          try MatrixWeightView(
            buffer: dBufG, outFeatures: hidden, inFeatures: inter,
            quantFormat: c.downFmt, byteOffset: e * dStride)
        }
        let gateMatG = try #require(ExpertMatrix(gViews))
        let upMatG = try #require(ExpertMatrix(uViews))
        let downMatG = try #require(ExpertMatrix(dViews))

        let gBufC = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        let uBufC = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        let dBufC = try cpu.allocate(bytes: dBytes.count, usage: .weights)
        defer {
          cpu.release(gBufC)
          cpu.release(uBufC)
          cpu.release(dBufC)
        }
        try gBytes.withUnsafeBytes { try cpu.upload($0, to: gBufC, offset: 0) }
        try uBytes.withUnsafeBytes { try cpu.upload($0, to: uBufC, offset: 0) }
        try dBytes.withUnsafeBytes { try cpu.upload($0, to: dBufC, offset: 0) }

        let xData = makeFloatData(c.seqLen * hidden, seed: UInt64(400 + caseIdx), scale: 0.3)
        let initAccum = makeFloatData(c.seqLen * hidden, seed: UInt64(500 + caseIdx), scale: 0.1)

        // スキューのあるルーティング（Expert 0 に >16 トークン集中させて TILE_M32 後半 16 行も検証）
        var packed = [UInt32](repeating: 0, count: c.seqLen * topK * 2)
        var cpuIndices = [[Int]]()
        var cpuWeights = [[Float]]()
        for t in 0..<c.seqLen {
          let e0 = (t % 3 == 0) ? 0 : ((t * 5 + 1) % numExperts)
          let e1 = (e0 + 1 + (t % (numExperts - 1))) % numExperts
          let w0: Float = 0.65
          let w1: Float = 0.35
          let base = t * topK * 2
          packed[base + 0] = UInt32(e0)
          packed[base + 1] = UInt32(e1)
          packed[base + 2] = w0.bitPattern
          packed[base + 3] = w1.bitPattern
          cpuIndices.append([e0, e1])
          cpuWeights.append([w0, w1])
        }

        let xG = try gpu.uploadFloat32(xData, shape: try TensorShape([c.seqLen, hidden]))
        let accG = try gpu.uploadFloat32(initAccum, shape: try TensorShape([c.seqLen, hidden]))
        let pkBufG = try gpu.allocate(bytes: packed.count * 4, usage: .storage)
        defer {
          gpu.release(xG.buffer)
          gpu.release(accG.buffer)
          gpu.release(pkBufG)
        }
        try packed.withUnsafeBytes { try gpu.upload($0, to: pkBufG, offset: 0) }

        try gpu.forwardIndirectMoERoutedPrefill(
          input: xG, gate: gateMatG, up: upMatG, down: downMatG,
          topkPacked: pkBufG, topK: topK, accum: accG)
        let got = try gpu.downloadFloat32(accG)

        // CPU リファレンス計算
        var expected = initAccum
        let xRowBuf = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
        let gRowBuf = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let uRowBuf = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let actRowBuf = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let dRowBuf = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
        defer {
          cpu.release(xRowBuf.buffer)
          cpu.release(gRowBuf.buffer)
          cpu.release(uRowBuf.buffer)
          cpu.release(actRowBuf.buffer)
          cpu.release(dRowBuf.buffer)
        }
        for t in 0..<c.seqLen {
          let rowSlice = Array(xData[(t * hidden)..<((t + 1) * hidden)])
          try rowSlice.withUnsafeBytes { try cpu.upload($0, to: xRowBuf.buffer, offset: 0) }
          for k in 0..<topK {
            let e = cpuIndices[t][k]
            let w = cpuWeights[t][k]
            let gw = try MatrixWeightView(
              buffer: gBufC, outFeatures: inter, inFeatures: hidden,
              quantFormat: c.gateFmt, byteOffset: e * gStride)
            let uw = try MatrixWeightView(
              buffer: uBufC, outFeatures: inter, inFeatures: hidden,
              quantFormat: c.upFmt, byteOffset: e * uStride)
            let dw = try MatrixWeightView(
              buffer: dBufC, outFeatures: hidden, inFeatures: inter,
              quantFormat: c.downFmt, byteOffset: e * dStride)
            try cpu.linear(input: xRowBuf, weight: gw, output: gRowBuf)
            try cpu.linear(input: xRowBuf, weight: uw, output: uRowBuf)
            try cpu.siluMul(gate: gRowBuf, up: uRowBuf, output: actRowBuf)
            try cpu.linear(input: actRowBuf, weight: dw, output: dRowBuf)
            let outRow = try cpu.downloadFloat32(dRowBuf)
            for j in 0..<hidden {
              expected[t * hidden + j] += w * outRow[j]
            }
          }
        }

        var maxDiff: Float = 0
        var maxRef: Float = 1e-6
        for i in 0..<got.count {
          maxDiff = max(maxDiff, abs(got[i] - expected[i]))
          maxRef = max(maxRef, abs(expected[i]))
        }
        let relDiff = maxDiff / maxRef
        #expect(
          maxDiff < 1e-2 && relDiff < 2e-3,
          "unfused MoE prefill case \(caseIdx) (seq=\(c.seqLen), \(c.gateFmt)/\(c.upFmt)/\(c.downFmt)) maxDiff=\(maxDiff) maxRef=\(maxRef) relDiff=\(relDiff)"
        )
      }
    }

    @Test("分岐レス decodeScaleMinK4 適用後の Dense Q4_K / Q5_K CoopMat Prefill が CPU と厳密一致する")
    func testBranchlessDenseKQuantCoopMatParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()
      let rows = 80
      let outF = 128
      let inF = 512

      for fmt in [QuantFormat.ggmlQ4K, QuantFormat.ggmlQ5K] {
        let wBytes = packBytes(format: fmt, rows: outF, cols: inF, seed: 9001)
        let wG = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        let wC = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        defer {
          gpu.release(wG)
          cpu.release(wC)
        }
        try wBytes.withUnsafeBytes {
          try gpu.upload($0, to: wG, offset: 0)
          try cpu.upload($0, to: wC, offset: 0)
        }
        let wvG = try MatrixWeightView(
          buffer: wG, outFeatures: outF, inFeatures: inF, quantFormat: fmt)
        let wvC = try MatrixWeightView(
          buffer: wC, outFeatures: outF, inFeatures: inF, quantFormat: fmt)

        let xData = makeFloatData(rows * inF, seed: 9002, scale: 0.35)
        let xG = try gpu.uploadFloat32(xData, shape: try TensorShape([rows, inF]))
        let yG = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        let xC = try cpu.uploadFloat32(xData, shape: try TensorShape([rows, inF]))
        let yC = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(xG.buffer)
          gpu.release(yG.buffer)
          cpu.release(xC.buffer)
          cpu.release(yC.buffer)
        }
        try gpu.linear(input: xG, weight: wvG, output: yG)
        try cpu.linear(input: xC, weight: wvC, output: yC)
        let got = try gpu.downloadFloat32(yG)
        let exp = try cpu.downloadFloat32(yC)
        var maxDiff: Float = 0
        for i in 0..<got.count {
          maxDiff = max(maxDiff, abs(got[i] - exp[i]))
        }
        #expect(maxDiff < 2e-2, "dense \(fmt) coopmat maxDiff=\(maxDiff)")
      }
    }
  }
#endif
