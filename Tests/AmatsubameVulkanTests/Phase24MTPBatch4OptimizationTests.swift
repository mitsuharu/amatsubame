import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 24-1 MTP Batch=2..4 Direct Q8_1 & HC Up Fusion Tests")
  struct Phase24MTPBatch4OptimizationTests {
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
          let d16 = Float16Bits(0.0001).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<136 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    @Test("hc_up_sigmoid_mul_mean_q8_0_4warp が seq=1..4 の奇数 hiddenSize 境界で CPU と一致する")
    func testHCUpStreamParallelBatch4Boundary() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let hcCount = 4
      let inDim = 256
      let hidden = 131
      let wUpQ8 = packQ80(makeFloatData(hcCount * hidden * inDim, seed: 2401, scale: 0.2))
      let wUpGBuf = try gpu.allocate(bytes: wUpQ8.count, usage: .weights)
      defer { gpu.release(wUpGBuf) }
      try wUpQ8.withUnsafeBytes { try gpu.upload($0, to: wUpGBuf, offset: 0) }
      let wUpGPU = try MatrixWeightView(
        buffer: wUpGBuf, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ80)

      let wUpCBuf = try cpu.allocate(bytes: wUpQ8.count, usage: .weights)
      defer { cpu.release(wUpCBuf) }
      try wUpQ8.withUnsafeBytes { try cpu.upload($0, to: wUpCBuf, offset: 0) }
      let wUpCPU = try MatrixWeightView(
        buffer: wUpCBuf, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ80)

      for seqLen in 1...4 {
        for downScale in [Float(0.0), Float(0.375)] {
          let downF = makeFloatData(seqLen * inDim, seed: UInt64(2410 + seqLen), scale: 0.5)
          let normedF = makeFloatData(
            seqLen * hcCount * hidden, seed: UInt64(2420 + seqLen), scale: 0.5)

          let dG = try gpu.uploadFloat32(downF, shape: try TensorShape([seqLen, inDim]))
          defer { gpu.release(dG.buffer) }
          let nG = try gpu.uploadFloat32(
            normedF, shape: try TensorShape([seqLen, hcCount * hidden]))
          defer { gpu.release(nG.buffer) }
          let yG = try gpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
          defer { gpu.release(yG.buffer) }
          try gpu.hyperConnectionUpSigmoidMulMean(
            downInput: dG, downScale: downScale, upWeight: wUpGPU, normed: nG,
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
            downInput: dC, downScale: downScale, upWeight: wUpCPU, normed: nC,
            hcCount: hcCount, output: yC)
          let expected = try cpu.downloadFloat32(yC)

          var maxDiff: Float = 0
          for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
          #expect(
            maxDiff < 1e-3,
            "hc_up odd hidden seq=\(seqLen) scale=\(downScale) diff=\(maxDiff)"
          )
        }
      }
    }

    @Test("linear_q8_0_2col_vec4 の大出力次元（outFeatures=5120, rows=2..4）が CPU と一致する")
    func testLinearQ80TwoColLargeOutFeaturesBatch4() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let outF = 5120
      let inF = 256
      let wQ8 = packQ80(makeFloatData(outF * inF, seed: 2431, scale: 0.15))
      let wGBuf = try gpu.allocate(bytes: wQ8.count, usage: .weights)
      defer { gpu.release(wGBuf) }
      try wQ8.withUnsafeBytes { try gpu.upload($0, to: wGBuf, offset: 0) }
      let wGPU = try MatrixWeightView(
        buffer: wGBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)

      let wCBuf = try cpu.allocate(bytes: wQ8.count, usage: .weights)
      defer { cpu.release(wCBuf) }
      try wQ8.withUnsafeBytes { try cpu.upload($0, to: wCBuf, offset: 0) }
      let wCPU = try MatrixWeightView(
        buffer: wCBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)

      for rows in 2...4 {
        let xF = makeFloatData(rows * inF, seed: UInt64(2440 + rows), scale: 0.4)
        let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
        defer { gpu.release(xG.buffer) }
        let yG = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer { gpu.release(yG.buffer) }
        try gpu.linear(input: xG, weight: wGPU, output: yG)
        let got = try gpu.downloadFloat32(yG)

        let xC = try cpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
        defer { cpu.release(xC.buffer) }
        let yC = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer { cpu.release(yC.buffer) }
        try cpu.linear(input: xC, weight: wCPU, output: yC)
        let expected = try cpu.downloadFloat32(yC)

        var maxDiff: Float = 0
        for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
        #expect(maxDiff < 2e-3, "2col out=5120 rows=\(rows) maxDiff=\(maxDiff)")
      }
    }

    @Test(
      "forwardIndirectMoEBatch4 4-Wave 直接 Q8_1（Q4_K/Q5_K/IQ4_XS, topK=8）が seq=1 Decode および CPU と一致する"
    )
    func testDirectQ81Batch4MatchesSeq1AndCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let hidden = 512
      let sharedInter = 512
      let routedInter = 512
      let numExperts = 16
      let topK = 8

      let routerF = makeFloatData(numExperts * hidden, seed: 2451, scale: 0.25)
      let sGateScalarF = makeFloatData(hidden, seed: 2452, scale: 0.25)
      let rGBuf = try gpu.uploadFloat32(routerF, shape: try TensorShape([numExperts, hidden]))
      defer { gpu.release(rGBuf.buffer) }
      let rGPU = try MatrixWeightView(
        buffer: rGBuf.buffer, outFeatures: numExperts, inFeatures: hidden,
        quantFormat: .none(.float32))
      let sgScalarGBuf = try gpu.uploadFloat32(sGateScalarF, shape: try TensorShape([1, hidden]))
      defer { gpu.release(sgScalarGBuf.buffer) }
      let sgScalarGPU = try MatrixWeightView(
        buffer: sgScalarGBuf.buffer, outFeatures: 1, inFeatures: hidden,
        quantFormat: .none(.float32))

      let rCBuf = try cpu.uploadFloat32(routerF, shape: try TensorShape([numExperts, hidden]))
      defer { cpu.release(rCBuf.buffer) }
      let rCPU = try MatrixWeightView(
        buffer: rCBuf.buffer, outFeatures: numExperts, inFeatures: hidden,
        quantFormat: .none(.float32))
      let sgScalarCBuf = try cpu.uploadFloat32(sGateScalarF, shape: try TensorShape([1, hidden]))
      defer { cpu.release(sgScalarCBuf.buffer) }
      let sgScalarCPU = try MatrixWeightView(
        buffer: sgScalarCBuf.buffer, outFeatures: 1, inFeatures: hidden,
        quantFormat: .none(.float32))

      func uploadQ8(_ seed: UInt64, outF: Int, inF: Int) throws -> (
        MatrixWeightView, MatrixWeightView
      ) {
        let bytes = packQ80(makeFloatData(outF * inF, seed: seed, scale: 0.15))
        let gb = try gpu.allocate(bytes: bytes.count, usage: .weights)
        try bytes.withUnsafeBytes { try gpu.upload($0, to: gb, offset: 0) }
        let cb = try cpu.allocate(bytes: bytes.count, usage: .weights)
        try bytes.withUnsafeBytes { try cpu.upload($0, to: cb, offset: 0) }
        return (
          try MatrixWeightView(
            buffer: gb, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80),
          try MatrixWeightView(
            buffer: cb, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)
        )
      }
      let (sGateG, sGateC) = try uploadQ8(2453, outF: sharedInter, inF: hidden)
      defer {
        gpu.release(sGateG.buffer)
        cpu.release(sGateC.buffer)
      }
      let (sUpG, sUpC) = try uploadQ8(2454, outF: sharedInter, inF: hidden)
      defer {
        gpu.release(sUpG.buffer)
        cpu.release(sUpC.buffer)
      }
      let (sDownG, sDownC) = try uploadQ8(2455, outF: hidden, inF: sharedInter)
      defer {
        gpu.release(sDownG.buffer)
        cpu.release(sDownC.buffer)
      }

      let cases: [(String, QuantFormat, QuantFormat)] = [
        ("Q4K_Q5K", .ggmlQ4K, .ggmlQ5K),
        ("IQ4XS_Q5K", .ggmlIQ4XS, .ggmlQ5K),
        ("Q5K_Q4K", .ggmlQ5K, .ggmlQ4K),
      ]

      for (idx, (label, guFmt, downFmt)) in cases.enumerated() {
        func packExpert(_ fmt: QuantFormat, rows: Int, cols: Int, seed: UInt64) -> [UInt8] {
          switch fmt {
          case .ggmlQ4K: return packQ4K(rows, cols, seed: seed)
          case .ggmlQ5K: return packQ5K(rows, cols, seed: seed)
          case .ggmlIQ4XS: return packIQ4XS(rows, cols, seed: seed)
          default: fatalError("unexpected")
          }
        }
        let gBytes = packExpert(
          guFmt, rows: numExperts * routedInter, cols: hidden, seed: UInt64(2460 + idx * 10))
        let uBytes = packExpert(
          guFmt, rows: numExperts * routedInter, cols: hidden, seed: UInt64(2461 + idx * 10))
        let dBytes = packExpert(
          downFmt, rows: numExperts * hidden, cols: routedInter, seed: UInt64(2462 + idx * 10))
        let guStride = gBytes.count / numExperts
        let dStride = dBytes.count / numExperts

        let gGBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        defer { gpu.release(gGBuf) }
        try gBytes.withUnsafeBytes { try gpu.upload($0, to: gGBuf, offset: 0) }
        let uGBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        defer { gpu.release(uGBuf) }
        try uBytes.withUnsafeBytes { try gpu.upload($0, to: uGBuf, offset: 0) }
        let dGBuf = try gpu.allocate(bytes: dBytes.count, usage: .weights)
        defer { gpu.release(dGBuf) }
        try dBytes.withUnsafeBytes { try gpu.upload($0, to: dGBuf, offset: 0) }

        let gFirstG = try MatrixWeightView(
          buffer: gGBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: guFmt)
        let uFirstG = try MatrixWeightView(
          buffer: uGBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: guFmt)
        let dFirstG = try MatrixWeightView(
          buffer: dGBuf, outFeatures: hidden, inFeatures: routedInter, quantFormat: downFmt)

        let routedGateG = try #require(
          ExpertMatrix(first: gFirstG, stride: guStride, count: numExperts))
        let routedUpG = try #require(
          ExpertMatrix(first: uFirstG, stride: guStride, count: numExperts))
        let routedDownG = try #require(
          ExpertMatrix(first: dFirstG, stride: dStride, count: numExperts))

        let gCBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        defer { cpu.release(gCBuf) }
        try gBytes.withUnsafeBytes { try cpu.upload($0, to: gCBuf, offset: 0) }
        let uCBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        defer { cpu.release(uCBuf) }
        try uBytes.withUnsafeBytes { try cpu.upload($0, to: uCBuf, offset: 0) }
        let dCBuf = try cpu.allocate(bytes: dBytes.count, usage: .weights)
        defer { cpu.release(dCBuf) }
        try dBytes.withUnsafeBytes { try cpu.upload($0, to: dCBuf, offset: 0) }

        for seqLen in [2, 3, 4] {
          let hF = makeFloatData(
            seqLen * hidden, seed: UInt64(2500 + idx * 10 + seqLen), scale: 0.4)
          let hG = try gpu.uploadFloat32(hF, shape: try TensorShape([seqLen, hidden]))
          defer { gpu.release(hG.buffer) }

          let batchOutOpt = try gpu.forwardIndirectMoEBatch4(
            hiddenStates: hG,
            routerGate: rGPU,
            sharedGateProj: sGateG,
            sharedUpProj: sUpG,
            sharedDownProj: sDownG,
            sharedExpertGate: sgScalarGPU,
            routedGate: routedGateG,
            routedUp: routedUpG,
            routedDown: routedDownG,
            topK: topK,
            normalizeWeights: true
          )
          guard let batchOut = batchOutOpt else {
            // Lavapipe 等 Wave32 非対応環境では nil 許容
            continue
          }
          defer { gpu.release(batchOut.buffer) }
          let gotBatch = try gpu.downloadFloat32(batchOut)

          // 各トークン行が seq=1 Decode（forwardIndirectMoEDecode）および CPU と一致することを検証
          for t in 0..<seqLen {
            let rowSlice = Array(hF[(t * hidden)..<((t + 1) * hidden)])
            let h1G = try gpu.uploadFloat32(rowSlice, shape: try TensorShape([1, hidden]))
            defer { gpu.release(h1G.buffer) }
            if let singleOut = try gpu.forwardIndirectMoEDecode(
              hiddenStates: h1G,
              routerGate: rGPU,
              sharedGateProj: sGateG,
              sharedUpProj: sUpG,
              sharedDownProj: sDownG,
              sharedExpertGate: sgScalarGPU,
              routedGate: routedGateG,
              routedUp: routedUpG,
              routedDown: routedDownG,
              topK: topK,
              normalizeWeights: true
            ) {
              defer { gpu.release(singleOut.buffer) }
              let gotSingle = try gpu.downloadFloat32(singleOut)
              var maxSeq1Diff: Float = 0
              for d in 0..<hidden {
                maxSeq1Diff = max(maxSeq1Diff, abs(gotBatch[t * hidden + d] - gotSingle[d]))
              }
              #expect(
                maxSeq1Diff < 1e-4,
                "\(label) seq=\(seqLen) row=\(t) vs seq=1 diff=\(maxSeq1Diff)"
              )
            }

            // CPU 参照計算（Shared + Top-K Routed）
            let h1C = try cpu.uploadFloat32(rowSlice, shape: try TensorShape([1, hidden]))
            defer { cpu.release(h1C.buffer) }
            let rLogitsC = try cpu.allocateTensor(shape: try TensorShape([1, numExperts]))
            defer { cpu.release(rLogitsC.buffer) }
            try cpu.linear(input: h1C, weight: rCPU, output: rLogitsC)
            let logits = try cpu.downloadFloat32(rLogitsC)
            let maxL = logits.max() ?? 0
            let exps = logits.map { exp($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let probs = exps.map { $0 / sumE }
            let sorted = probs.enumerated().sorted {
              $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
            }.prefix(topK)
            let wSum = sorted.reduce(Float(0)) { $0 + $1.element }

            let sgC = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
            defer { cpu.release(sgC.buffer) }
            let suC = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
            defer { cpu.release(suC.buffer) }
            let saC = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
            defer { cpu.release(saC.buffer) }
            let soC = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
            defer { cpu.release(soC.buffer) }
            let sGateValC = try cpu.allocateTensor(shape: try TensorShape([1, 1]))
            defer { cpu.release(sGateValC.buffer) }
            try cpu.linear(input: h1C, weight: sGateC, output: sgC)
            try cpu.linear(input: h1C, weight: sUpC, output: suC)
            try cpu.siluMul(gate: sgC, up: suC, output: saC)
            try cpu.linear(input: saC, weight: sDownC, output: soC)
            try cpu.linear(input: h1C, weight: sgScalarCPU, output: sGateValC)
            let sOutF = try cpu.downloadFloat32(soC)
            let sGateScalar = try cpu.downloadFloat32(sGateValC)[0]
            let sScale = 1.0 / (1.0 + exp(-sGateScalar))
            var expected = sOutF.map { $0 * sScale }

            for (eid, prob) in sorted {
              let weight = prob / wSum
              let egW = try MatrixWeightView(
                buffer: gCBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: guFmt,
                byteOffset: eid * guStride)
              let euW = try MatrixWeightView(
                buffer: uCBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: guFmt,
                byteOffset: eid * guStride)
              let edW = try MatrixWeightView(
                buffer: dCBuf, outFeatures: hidden, inFeatures: routedInter, quantFormat: downFmt,
                byteOffset: eid * dStride)
              let egO = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(egO.buffer) }
              let euO = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(euO.buffer) }
              let eaO = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(eaO.buffer) }
              let edO = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
              defer { cpu.release(edO.buffer) }
              try cpu.linear(input: h1C, weight: egW, output: egO)
              try cpu.linear(input: h1C, weight: euW, output: euO)
              try cpu.siluMul(gate: egO, up: euO, output: eaO)
              try cpu.linear(input: eaO, weight: edW, output: edO)
              let edF = try cpu.downloadFloat32(edO)
              for d in 0..<hidden { expected[d] += weight * edF[d] }
            }

            var maxCPUDiff: Float = 0
            var maxCPUAbs: Float = 1.0
            for d in 0..<hidden {
              maxCPUDiff = max(maxCPUDiff, abs(gotBatch[t * hidden + d] - expected[d]))
              maxCPUAbs = max(maxCPUAbs, abs(expected[d]))
            }
            #expect(
              maxCPUDiff / maxCPUAbs < 0.02,
              "\(label) seq=\(seqLen) row=\(t) vs CPU relDiff=\(maxCPUDiff / maxCPUAbs)"
            )
          }
        }
      }
    }
  }
#endif
