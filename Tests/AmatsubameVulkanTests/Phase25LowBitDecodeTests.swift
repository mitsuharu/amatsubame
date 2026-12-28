import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 25-1 Low-Bit Coalesced Q6_K HC Up, Zero-Barrier Q8_1 & Shared Q8_1 dp4a Tests")
  struct Phase25LowBitDecodeTests {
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
          let d16 = Float16Bits(0.0003).bitPattern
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
          let d16 = Float16Bits(0.0002).bitPattern
          let dmin16 = Float16Bits(0.0001).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<144 { bytes[base + i] = nextByte() }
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

    @Test(
      "hc_up_sigmoid_mul_mean_q6_k コアレス subgroupShuffle 版が seq=1..4・奇数 hiddenSize・2B オフセットで CPU と厳密一致する"
    )
    func testCoalescedHCUpQ6KBatch4Parity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()
      let hcCount = 4
      let inDim = 256

      for hidden in [127, 128] {
        let wBytes = packQ6K(hcCount * hidden, inDim, seed: UInt64(4100 + hidden))
        // rem2 == 2 境界を検証するため先頭 2B パディング付きバッファも試す
        for padBytes in [0, 2] {
          var padded = [UInt8](repeating: 0, count: padBytes)
          padded.append(contentsOf: wBytes)
          let wG = try gpu.allocate(bytes: padded.count, usage: .weights)
          defer { gpu.release(wG) }
          try padded.withUnsafeBytes { try gpu.upload($0, to: wG, offset: 0) }
          let wViewG = try MatrixWeightView(
            buffer: wG, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ6K,
            byteOffset: padBytes)

          let wC = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          defer { cpu.release(wC) }
          try wBytes.withUnsafeBytes { try cpu.upload($0, to: wC, offset: 0) }
          let wViewC = try MatrixWeightView(
            buffer: wC, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ6K)

          for seqLen in [1, 3, 4] {
            let downF = makeFloatData(
              seqLen * inDim, seed: UInt64(4200 + seqLen + hidden), scale: 0.5)
            let normedF = makeFloatData(
              seqLen * hcCount * hidden, seed: UInt64(4300 + seqLen + hidden), scale: 0.4)
            let downScale: Float = (seqLen == 1) ? 0.25 : 0.0

            let dG = try gpu.uploadFloat32(downF, shape: try TensorShape([seqLen, inDim]))
            defer { gpu.release(dG.buffer) }
            let nG = try gpu.uploadFloat32(
              normedF, shape: try TensorShape([seqLen, hcCount * hidden]))
            defer { gpu.release(nG.buffer) }
            let yG = try gpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
            defer { gpu.release(yG.buffer) }
            try gpu.hyperConnectionUpSigmoidMulMean(
              downInput: dG, downScale: downScale, upWeight: wViewG, normed: nG,
              hcCount: hcCount, output: yG)
            let got = try gpu.downloadFloat32(yG)

            let dC = try cpu.uploadFloat32(downF, shape: try TensorShape([seqLen, inDim]))
            defer { cpu.release(dC.buffer) }
            let nC = try cpu.uploadFloat32(
              normedF, shape: try TensorShape([seqLen, hcCount * hidden]))
            defer { cpu.release(nC.buffer) }
            let yC = try cpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
            defer { cpu.release(yC.buffer) }
            try cpu.hyperConnectionUpSigmoidMulMean(
              downInput: dC, downScale: downScale, upWeight: wViewC, normed: nC,
              hcCount: hcCount, output: yC)
            let expected = try cpu.downloadFloat32(yC)

            var maxDiff: Float = 0
            for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
            #expect(
              maxDiff < 1e-3,
              "hc_up_q6_k hidden=\(hidden) pad=\(padBytes) seq=\(seqLen) maxDiff=\(maxDiff)"
            )
          }
        }
      }
    }

    @Test("linear_q6_k_dp4a 2 ブロックアンロールと quantize_q8_1 ゼロバリア版が CPU と一致する")
    func testQ6K2BlockUnrollAndZeroBarrierQ81Parity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      for inF in [512, 768] {
        let outF = 512
        let wBytes = packQ6K(outF, inF, seed: UInt64(4400 + inF))
        let xF = makeFloatData(inF, seed: UInt64(4500 + inF), scale: 0.45)

        let wG = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        defer { gpu.release(wG) }
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: wG, offset: 0) }
        let wViewG = try MatrixWeightView(
          buffer: wG, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ6K)
        let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([1, inF]))
        defer { gpu.release(xG.buffer) }
        let yG = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
        defer { gpu.release(yG.buffer) }
        try gpu.linear(input: xG, weight: wViewG, output: yG)
        let got = try gpu.downloadFloat32(yG)

        let wC = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        defer { cpu.release(wC) }
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: wC, offset: 0) }
        let wViewC = try MatrixWeightView(
          buffer: wC, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ6K)
        let xC = try cpu.uploadFloat32(xF, shape: try TensorShape([1, inF]))
        defer { cpu.release(xC.buffer) }
        let yC = try cpu.allocateTensor(shape: try TensorShape([1, outF]))
        defer { cpu.release(yC.buffer) }
        try cpu.linear(input: xC, weight: wViewC, output: yC)
        let expected = try cpu.downloadFloat32(yC)

        let cos = cosineSimilarity(got, expected)
        #expect(cos > 0.999, "linear_q6_k_dp4a inF=\(inF) cos=\(cos)")
      }
    }

    @Test("linear_q4_k/q5_k_shared_gate_up_q81_dp4a（SM 飽和条件 rows>=2）が CPU と一致する")
    func testSharedGateUpQ81DirectDp4aParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let hidden = 512
      let sharedInter = 512
      let routedInter = 512
      let numExperts = 8
      let topK = 4

      let routerF = makeFloatData(numExperts * hidden, seed: 4601, scale: 0.25)
      let sGateScalarF = makeFloatData(hidden, seed: 4602, scale: 0.25)
      let rGBuf = try gpu.uploadFloat32(routerF, shape: try TensorShape([numExperts, hidden]))
      defer { gpu.release(rGBuf.buffer) }
      let rGPU = try MatrixWeightView(
        buffer: rGBuf.buffer, outFeatures: numExperts, inFeatures: hidden,
        quantFormat: .none(.float32))
      let sgGBuf = try gpu.uploadFloat32(sGateScalarF, shape: try TensorShape([1, hidden]))
      defer { gpu.release(sgGBuf.buffer) }
      let sgGPU = try MatrixWeightView(
        buffer: sgGBuf.buffer, outFeatures: 1, inFeatures: hidden, quantFormat: .none(.float32))

      let rCBuf = try cpu.uploadFloat32(routerF, shape: try TensorShape([numExperts, hidden]))
      defer { cpu.release(rCBuf.buffer) }
      let rCPU = try MatrixWeightView(
        buffer: rCBuf.buffer, outFeatures: numExperts, inFeatures: hidden,
        quantFormat: .none(.float32))
      let sgCBuf = try cpu.uploadFloat32(sGateScalarF, shape: try TensorShape([1, hidden]))
      defer { cpu.release(sgCBuf.buffer) }
      let sgCPU = try MatrixWeightView(
        buffer: sgCBuf.buffer, outFeatures: 1, inFeatures: hidden, quantFormat: .none(.float32))

      for (idx, fmt) in [QuantFormat.ggmlQ4K, QuantFormat.ggmlQ5K].enumerated() {
        func pack(_ r: Int, _ c: Int, _ seed: UInt64) -> [UInt8] {
          fmt == .ggmlQ4K ? packQ4K(r, c, seed: seed) : packQ5K(r, c, seed: seed)
        }
        let sGBytes = pack(sharedInter, hidden, UInt64(4610 + idx * 10))
        let sUBytes = pack(sharedInter, hidden, UInt64(4611 + idx * 10))
        let sDBytes = pack(hidden, sharedInter, UInt64(4612 + idx * 10))
        let eGBytes = pack(numExperts * routedInter, hidden, UInt64(4613 + idx * 10))
        let eUBytes = pack(numExperts * routedInter, hidden, UInt64(4614 + idx * 10))
        let eDBytes = pack(numExperts * hidden, routedInter, UInt64(4615 + idx * 10))
        let guStride = eGBytes.count / numExperts
        let dStride = eDBytes.count / numExperts

        func upload(_ bytes: [UInt8], outF: Int, inF: Int) throws -> (
          MatrixWeightView, MatrixWeightView
        ) {
          let gb = try gpu.allocate(bytes: bytes.count, usage: .weights)
          try bytes.withUnsafeBytes { try gpu.upload($0, to: gb, offset: 0) }
          let cb = try cpu.allocate(bytes: bytes.count, usage: .weights)
          try bytes.withUnsafeBytes { try cpu.upload($0, to: cb, offset: 0) }
          return (
            try MatrixWeightView(buffer: gb, outFeatures: outF, inFeatures: inF, quantFormat: fmt),
            try MatrixWeightView(buffer: cb, outFeatures: outF, inFeatures: inF, quantFormat: fmt)
          )
        }

        let (sGG, sGC) = try upload(sGBytes, outF: sharedInter, inF: hidden)
        defer {
          gpu.release(sGG.buffer)
          cpu.release(sGC.buffer)
        }
        let (sUG, sUC) = try upload(sUBytes, outF: sharedInter, inF: hidden)
        defer {
          gpu.release(sUG.buffer)
          cpu.release(sUC.buffer)
        }
        let (sDG, sDC) = try upload(sDBytes, outF: hidden, inF: sharedInter)
        defer {
          gpu.release(sDG.buffer)
          cpu.release(sDC.buffer)
        }
        let (eGG, eGC) = try upload(eGBytes, outF: routedInter, inF: hidden)
        defer {
          gpu.release(eGG.buffer)
          cpu.release(eGC.buffer)
        }
        let (eUG, eUC) = try upload(eUBytes, outF: routedInter, inF: hidden)
        defer {
          gpu.release(eUG.buffer)
          cpu.release(eUC.buffer)
        }
        let (eDG, eDC) = try upload(eDBytes, outF: hidden, inF: routedInter)
        defer {
          gpu.release(eDG.buffer)
          cpu.release(eDC.buffer)
        }

        let rGateG = try #require(ExpertMatrix(first: eGG, stride: guStride, count: numExperts))
        let rUpG = try #require(ExpertMatrix(first: eUG, stride: guStride, count: numExperts))
        let rDownG = try #require(ExpertMatrix(first: eDG, stride: dStride, count: numExperts))

        // seq=4 は 4 * (512/32) = 64 >= 32 WG で direct Q8_1 経路が自動選択される
        let seqLen = 4
        let hF = makeFloatData(seqLen * hidden, seed: UInt64(4650 + idx), scale: 0.4)
        let hG = try gpu.uploadFloat32(hF, shape: try TensorShape([seqLen, hidden]))
        defer { gpu.release(hG.buffer) }
        guard
          let outG = try gpu.forwardIndirectMoEBatch4(
            hiddenStates: hG,
            routerGate: rGPU,
            sharedGateProj: sGG,
            sharedUpProj: sUG,
            sharedDownProj: sDG,
            sharedExpertGate: sgGPU,
            routedGate: rGateG,
            routedUp: rUpG,
            routedDown: rDownG,
            topK: topK,
            normalizeWeights: true
          )
        else { continue }
        defer { gpu.release(outG.buffer) }
        let got = try gpu.downloadFloat32(outG)

        let hC = try cpu.uploadFloat32(hF, shape: try TensorShape([seqLen, hidden]))
        defer { cpu.release(hC.buffer) }
        let logitsC = try cpu.allocateTensor(shape: try TensorShape([seqLen, numExperts]))
        defer { cpu.release(logitsC.buffer) }
        try cpu.linear(input: hC, weight: rCPU, output: logitsC)
        let logits = try cpu.downloadFloat32(logitsC)
        let sGateRawC = try cpu.allocateTensor(shape: try TensorShape([seqLen, 1]))
        defer { cpu.release(sGateRawC.buffer) }
        try cpu.linear(input: hC, weight: sgCPU, output: sGateRawC)
        let sGateRaw = try cpu.downloadFloat32(sGateRawC)

        let sGateC = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        defer { cpu.release(sGateC.buffer) }
        let sUpC = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        defer { cpu.release(sUpC.buffer) }
        let sActC = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        defer { cpu.release(sActC.buffer) }
        let sOutC = try cpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
        defer { cpu.release(sOutC.buffer) }
        try cpu.linear(input: hC, weight: sGC, output: sGateC)
        try cpu.linear(input: hC, weight: sUC, output: sUpC)
        try cpu.siluMul(gate: sGateC, up: sUpC, output: sActC)
        try cpu.linear(input: sActC, weight: sDC, output: sOutC)
        var expected = try cpu.downloadFloat32(sOutC)

        for t in 0..<seqLen {
          let sig = 1.0 / (1.0 + exp(-sGateRaw[t]))
          for d in 0..<hidden { expected[t * hidden + d] *= sig }
          let rowLogits = Array(logits[(t * numExperts)..<((t + 1) * numExperts)])
          let maxL = rowLogits.max() ?? 0
          let exps = rowLogits.map { exp($0 - maxL) }
          let sumE = exps.reduce(0, +)
          let probs = exps.map { $0 / sumE }
          let picked = Array(
            probs.enumerated().sorted {
              $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
            }.prefix(topK))
          let wSum = picked.map(\.element).reduce(0, +)
          let xRowC = try cpu.uploadFloat32(
            Array(hF[(t * hidden)..<((t + 1) * hidden)]), shape: try TensorShape([1, hidden]))
          defer { cpu.release(xRowC.buffer) }
          for (eId, prob) in picked {
            let w = prob / wSum
            let egW = try MatrixWeightView(
              buffer: eGC.buffer, outFeatures: routedInter, inFeatures: hidden, quantFormat: fmt,
              byteOffset: eId * guStride)
            let euW = try MatrixWeightView(
              buffer: eUC.buffer, outFeatures: routedInter, inFeatures: hidden, quantFormat: fmt,
              byteOffset: eId * guStride)
            let edW = try MatrixWeightView(
              buffer: eDC.buffer, outFeatures: hidden, inFeatures: routedInter, quantFormat: fmt,
              byteOffset: eId * dStride)
            let g1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
            defer { cpu.release(g1.buffer) }
            let u1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
            defer { cpu.release(u1.buffer) }
            let a1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
            defer { cpu.release(a1.buffer) }
            let o1 = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
            defer { cpu.release(o1.buffer) }
            try cpu.linear(input: xRowC, weight: egW, output: g1)
            try cpu.linear(input: xRowC, weight: euW, output: u1)
            try cpu.siluMul(gate: g1, up: u1, output: a1)
            try cpu.linear(input: a1, weight: edW, output: o1)
            let eOut = try cpu.downloadFloat32(o1)
            for d in 0..<hidden { expected[t * hidden + d] += w * eOut[d] }
          }
        }
        let cos = cosineSimilarity(got, expected)
        #expect(cos > 0.999, "Shared Q8_1 dp4a \(fmt) seq=4 cos=\(cos)")
      }
    }
  }
#endif
