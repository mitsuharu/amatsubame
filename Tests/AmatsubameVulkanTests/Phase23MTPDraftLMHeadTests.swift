import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 23-1 MTP Draft Q4_K LMHead & Branchless K-Quant dp4a Tests")
  struct Phase23MTPDraftLMHeadTests {
    private func makeFloatData(_ count: Int, seed: UInt64 = 42, scale: Float = 0.2) -> [Float] {
      var s = seed
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packQ80(_ floats: [Float]) -> [UInt8] {
      let blocks = floats.count / 32
      var out = [UInt8](repeating: 0, count: blocks * 34)
      for b in 0..<blocks {
        let base = b * 32
        var maxAbs: Float = 0
        for i in 0..<32 { maxAbs = max(maxAbs, abs(floats[base + i])) }
        let d: Float = maxAbs > 0 ? maxAbs / 127.0 : 0.0
        let invD: Float = d > 0 ? 1.0 / d : 0.0
        let d16 = Float16Bits(d).bitPattern
        out[b * 34] = UInt8(d16 & 0xFF)
        out[b * 34 + 1] = UInt8(d16 >> 8)
        for i in 0..<32 {
          let q = Int(round(floats[base + i] * invD))
          let clamped = max(-127, min(127, q))
          out[b * 34 + 2 + i] = UInt8(bitPattern: Int8(clamped))
        }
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

    private func packF16(_ floats: [Float]) -> [UInt8] {
      var out = [UInt8](repeating: 0, count: floats.count * 2)
      for i in 0..<floats.count {
        let bits = Float16Bits(floats[i]).bitPattern
        out[i * 2] = UInt8(bits & 0xFF)
        out[i * 2 + 1] = UInt8(bits >> 8)
      }
      return out
    }

    private func packBF16(_ floats: [Float]) -> [UInt8] {
      var out = [UInt8](repeating: 0, count: floats.count * 2)
      for i in 0..<floats.count {
        let bits = BFloat16Bits(floats[i]).bitPattern
        out[i * 2] = UInt8(bits & 0xFF)
        out[i * 2 + 1] = UInt8(bits >> 8)
      }
      return out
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

    @Test(
      "makeDraftQ4KWeight が Q8_0/Q6_K/F16/BF16 から高精度 Q4_K 重みを生成し VRAM 不足時は nil を返す"
    )
    func testMakeDraftQ4KWeightAllModes() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()
      let outF = 512
      let inF = 768  // 3 superblocks (odd numBlocks -> exercises 2-block unroll + tail)
      let rawFloats = makeFloatData(outF * inF, seed: 2026, scale: 0.25)
      let xFloats = makeFloatData(inF, seed: 3030, scale: 0.5)

      let cases: [(String, QuantFormat, [UInt8])] = [
        ("Q8_0", .ggmlQ80, packQ80(rawFloats)),
        ("Q6_K", .ggmlQ6K, packQ6K(outF, inF, seed: 4040)),
        ("F16", .none(.float16), packF16(rawFloats)),
        ("BF16", .none(.bfloat16), packBF16(rawFloats)),
      ]

      let xG = try gpu.uploadFloat32(xFloats, shape: try TensorShape([1, inF]))
      defer { gpu.release(xG.buffer) }
      let yRef = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
      defer { gpu.release(yRef.buffer) }
      let yDraft = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
      defer { gpu.release(yDraft.buffer) }

      let expectsAvailable = gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled

      for (label, fmt, bytes) in cases {
        let srcBuf = try gpu.allocate(bytes: bytes.count, usage: .weights)
        defer { gpu.release(srcBuf) }
        try bytes.withUnsafeBytes { try gpu.upload($0, to: srcBuf, offset: 0) }
        let srcView = try MatrixWeightView(
          buffer: srcBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt)

        // VRAM マージン超過時は必ず nil を返す
        let oomSafe = try gpu.makeDraftQ4KWeight(
          from: srcView, minFreeVRAMMarginBytes: UInt64.max / 2)
        #expect(oomSafe == nil, "\(label) should return nil when VRAM margin is insufficient")

        let draftOpt = try gpu.makeDraftQ4KWeight(
          from: srcView, minFreeVRAMMarginBytes: 16 * 1024 * 1024)
        #expect((draftOpt != nil) == expectsAvailable, "\(label) availability mismatch")
        guard let draftView = draftOpt else { continue }
        defer { gpu.release(draftView.buffer) }
        #expect(draftView.quantFormat == .ggmlQ4K)

        // GPU linear 比較（変換元 vs Q4_K ドラフト）
        try gpu.linear(input: xG, weight: srcView, output: yRef)
        try gpu.linear(input: xG, weight: draftView, output: yDraft)
        let refVals = try gpu.downloadFloat32(yRef)
        let draftVals = try gpu.downloadFloat32(yDraft)
        let cosSim = cosineSimilarity(refVals, draftVals)
        #expect(cosSim > 0.99, "\(label) -> Q4_K cosine similarity too low: \(cosSim)")

        // CPU 側でも同じ Q4_K バイト列を復号し GPU linear_q4_k_dp4a と厳密一致することを確認
        var q4Bytes = [UInt8](repeating: 0, count: draftView.buffer.byteCount)
        try q4Bytes.withUnsafeMutableBytes {
          try gpu.download(from: draftView.buffer, offset: 0, into: $0)
        }
        let cBuf = try cpu.allocate(bytes: q4Bytes.count, usage: .weights)
        defer { cpu.release(cBuf) }
        try q4Bytes.withUnsafeBytes { try cpu.upload($0, to: cBuf, offset: 0) }
        let cView = try MatrixWeightView(
          buffer: cBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ4K)
        let xC = try cpu.uploadFloat32(xFloats, shape: try TensorShape([1, inF]))
        defer { cpu.release(xC.buffer) }
        let yC = try cpu.allocateTensor(shape: try TensorShape([1, outF]))
        defer { cpu.release(yC.buffer) }
        try cpu.linear(input: xC, weight: cView, output: yC)
        let cpuQ4Vals = try cpu.downloadFloat32(yC)
        var maxDiff: Float = 0
        var maxAbs: Float = 0
        for i in 0..<outF {
          maxDiff = max(maxDiff, abs(draftVals[i] - cpuQ4Vals[i]))
          maxAbs = max(maxAbs, abs(cpuQ4Vals[i]))
        }
        let tol = max(0.05, maxAbs * 0.02)
        #expect(maxDiff < tol, "\(label) GPU vs CPU Q4_K mismatch: \(maxDiff) (tol=\(tol))")
      }
    }

    @Test(
      "分岐ゼロ decodeScaleMinK4 ＆ 2 ブロック先読み後の linear_q4_k_dp4a / q5_k_dp4a が CPU と一致する"
    )
    func testBranchlessQ4KQ5KDP4AParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()
      let outF = 512

      for inF in [512, 768] {
        let sbPerRow = inF / 256
        for isQ5 in [false, true] {
          let blkBytes = isQ5 ? 176 : 144
          let fmt: QuantFormat = isQ5 ? .ggmlQ5K : .ggmlQ4K
          var bytes = [UInt8](repeating: 0, count: outF * sbPerRow * blkBytes)
          var s: UInt64 = isQ5 ? 9001 : 8001
          func nextByte() -> UInt8 {
            s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return UInt8((s >> 56) & 0xFF)
          }
          for r in 0..<outF {
            for sb in 0..<sbPerRow {
              let base = (r * sbPerRow + sb) * blkBytes
              let d16 = Float16Bits(0.001).bitPattern
              let dmin16 = Float16Bits(0.0005).bitPattern
              bytes[base + 0] = UInt8(d16 & 0xFF)
              bytes[base + 1] = UInt8(d16 >> 8)
              bytes[base + 2] = UInt8(dmin16 & 0xFF)
              bytes[base + 3] = UInt8(dmin16 >> 8)
              for i in 4..<16 { bytes[base + i] = nextByte() & 0x3F }
              for i in 16..<blkBytes { bytes[base + i] = nextByte() }
            }
          }

          let gBuf = try gpu.allocate(bytes: bytes.count, usage: .weights)
          defer { gpu.release(gBuf) }
          try bytes.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
          let gView = try MatrixWeightView(
            buffer: gBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt)

          let cBuf = try cpu.allocate(bytes: bytes.count, usage: .weights)
          defer { cpu.release(cBuf) }
          try bytes.withUnsafeBytes { try cpu.upload($0, to: cBuf, offset: 0) }
          let cView = try MatrixWeightView(
            buffer: cBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt)

          for rows in [1, 3] {
            let xF = makeFloatData(rows * inF, seed: UInt64(1000 + inF + rows), scale: 0.4)
            let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
            defer { gpu.release(xG.buffer) }
            let yG = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
            defer { gpu.release(yG.buffer) }
            try gpu.linear(input: xG, weight: gView, output: yG)
            let got = try gpu.downloadFloat32(yG)

            let xC = try cpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
            defer { cpu.release(xC.buffer) }
            let yC = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
            defer { cpu.release(yC.buffer) }
            try cpu.linear(input: xC, weight: cView, output: yC)
            let exp = try cpu.downloadFloat32(yC)

            var maxDiff: Float = 0
            var maxAbs: Float = 0
            for i in 0..<exp.count {
              maxDiff = max(maxDiff, abs(got[i] - exp[i]))
              maxAbs = max(maxAbs, abs(exp[i]))
            }
            let tol = max(0.05, maxAbs * 0.02)
            #expect(
              maxDiff < tol,
              "fmt=\(fmt.displayName) inF=\(inF) rows=\(rows) maxDiff=\(maxDiff) tol=\(tol)"
            )
          }
        }
      }
    }
  }
#endif
