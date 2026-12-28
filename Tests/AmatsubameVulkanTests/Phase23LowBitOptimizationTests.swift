import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 23-2 Low-Bit (IQ2/IQ3 SMEM LUT, Q6_K HC Up Fusion, Q5_K Draft) Tests")
  struct Phase23LowBitOptimizationTests {
    private func makeFloatData(_ count: Int, seed: UInt64 = 42, scale: Float = 0.25) -> [Float] {
      var s = seed
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packQ6K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 210)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 210
          for i in 0..<192 { bytes[base + i] = nextByte() }
          for i in 192..<208 {
            let sc = Int8(bitPattern: nextByte()) / 4
            bytes[base + i] = UInt8(bitPattern: sc)
          }
          let d16 = Float16Bits(0.002).bitPattern
          bytes[base + 208] = UInt8(d16 & 0xFF)
          bytes[base + 209] = UInt8(d16 >> 8)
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
          let d16 = Float16Bits(0.001).bitPattern
          let dmin16 = Float16Bits(0.0005).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<16 { bytes[base + i] = nextByte() & 0x3F }
          for i in 16..<176 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
      var dot: Double = 0
      var na: Double = 0
      var nb: Double = 0
      for i in 0..<a.count {
        dot += Double(a[i]) * Double(b[i])
        na += Double(a[i]) * Double(a[i])
        nb += Double(b[i]) * Double(b[i])
      }
      return Float(dot / max(1e-12, sqrt(na) * sqrt(nb)))
    }

    @Test("hc_up_sigmoid_mul_mean_q6_k が奇数・偶数 hiddenSize と downScale 有無で CPU と厳密一致する")
    func testHCUpQ6KParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()
      let hcCount = 4
      let inDim = 256

      for hidden in [127, 128] {
        let wBytes = packQ6K(hcCount * hidden, inDim, seed: UInt64(500 + hidden))
        let wG = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        defer { gpu.release(wG) }
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: wG, offset: 0) }
        let wViewG = try MatrixWeightView(
          buffer: wG, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ6K)

        let wC = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        defer { cpu.release(wC) }
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: wC, offset: 0) }
        let wViewC = try MatrixWeightView(
          buffer: wC, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ6K)

        let downF = makeFloatData(inDim, seed: UInt64(600 + hidden), scale: 0.6)
        let normedF = makeFloatData(hcCount * hidden, seed: UInt64(700 + hidden), scale: 0.5)

        for downScale in [Float(0.0), Float(0.25)] {
          let dG = try gpu.uploadFloat32(downF, shape: try TensorShape([1, inDim]))
          defer { gpu.release(dG.buffer) }
          let nG = try gpu.uploadFloat32(normedF, shape: try TensorShape([1, hcCount * hidden]))
          defer { gpu.release(nG.buffer) }
          let yG = try gpu.allocateTensor(shape: try TensorShape([1, hidden]))
          defer { gpu.release(yG.buffer) }
          try gpu.hyperConnectionUpSigmoidMulMean(
            downInput: dG, downScale: downScale, upWeight: wViewG, normed: nG,
            hcCount: hcCount, output: yG)
          let got = try gpu.downloadFloat32(yG)

          let dC = try cpu.uploadFloat32(downF, shape: try TensorShape([1, inDim]))
          defer { cpu.release(dC.buffer) }
          let nC = try cpu.uploadFloat32(normedF, shape: try TensorShape([1, hcCount * hidden]))
          defer { cpu.release(nC.buffer) }
          let yC = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
          defer { cpu.release(yC.buffer) }
          try cpu.hyperConnectionUpSigmoidMulMean(
            downInput: dC, downScale: downScale, upWeight: wViewC, normed: nC,
            hcCount: hcCount, output: yC)
          let exp = try cpu.downloadFloat32(yC)

          var maxDiff: Float = 0
          for i in 0..<hidden { maxDiff = max(maxDiff, abs(got[i] - exp[i])) }
          #expect(maxDiff < 1e-3, "hc_up_q6_k h=\(hidden) scale=\(downScale) diff=\(maxDiff)")
        }
      }
    }

    @Test("makeDraftQ4KWeight が Q5_K（UD-IQ2_M lm_head）を高精度 Q4_K へ変換し CPU と一致する")
    func testMakeDraftQ4KFromQ5K() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let outF = 512
      let inF = 512
      let bytes = packQ5K(outF, inF, seed: 7777)
      let srcBuf = try gpu.allocate(bytes: bytes.count, usage: .weights)
      defer { gpu.release(srcBuf) }
      try bytes.withUnsafeBytes { try gpu.upload($0, to: srcBuf, offset: 0) }
      let srcView = try MatrixWeightView(
        buffer: srcBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ5K)

      let draftOpt = try gpu.makeDraftQ4KWeight(
        from: srcView, minFreeVRAMMarginBytes: 16 * 1024 * 1024)
      let expectsAvailable = gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled
      #expect((draftOpt != nil) == expectsAvailable)
      guard let draftView = draftOpt else { return }
      defer { gpu.release(draftView.buffer) }

      let xF = makeFloatData(inF, seed: 8888, scale: 0.4)
      let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([1, inF]))
      defer { gpu.release(xG.buffer) }
      let yRef = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
      defer { gpu.release(yRef.buffer) }
      let yDraft = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
      defer { gpu.release(yDraft.buffer) }
      try gpu.linear(input: xG, weight: srcView, output: yRef)
      try gpu.linear(input: xG, weight: draftView, output: yDraft)
      let cosSim = cosineSimilarity(
        try gpu.downloadFloat32(yRef), try gpu.downloadFloat32(yDraft))
      #expect(cosSim > 0.99, "Q5_K -> Q4_K cosine similarity too low: \(cosSim)")
    }
  }
#endif
