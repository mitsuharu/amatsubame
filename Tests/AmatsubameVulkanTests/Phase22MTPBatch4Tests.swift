import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 22-4 MTP Batch=2..4 & Parallel Upload Tests")
  struct Phase22MTPBatch4Tests {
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
          let d16 = Float16Bits(0.001).bitPattern
          let dmin16 = Float16Bits(0.0005).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<16 { bytes[base + i] = nextByte() & 0x3F }
          for i in 16..<144 { bytes[base + i] = nextByte() }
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
          let d16 = Float16Bits(0.0005).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<136 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    @Test("hc_up_sigmoid_mul_mean_q8_0_4warp と linear_q8_0_2col_vec4 が rows=1..4 で CPU と一致する")
    func testHCUpAnd2ColBatch4() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // 1. hc_up_sigmoid_mul_mean_q8_0_4warp (hcCount=4, inDim=256, hiddenSize=128) for seq=1..4
      let hcCount = 4
      let inDim = 256
      let hidden = 128
      let wUpF = makeFloatData(hcCount * hidden * inDim, seed: 101, scale: 0.2)
      let wUpQ8 = packQ80(wUpF)
      let wUpBuf = try gpu.allocate(bytes: wUpQ8.count, usage: .weights)
      defer { gpu.release(wUpBuf) }
      try wUpQ8.withUnsafeBytes { try gpu.upload($0, to: wUpBuf, offset: 0) }
      let wUpGPU = try MatrixWeightView(
        buffer: wUpBuf, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ80)
      let wUpCPUBuf = try cpu.allocate(bytes: wUpQ8.count, usage: .weights)
      defer { cpu.release(wUpCPUBuf) }
      try wUpQ8.withUnsafeBytes { try cpu.upload($0, to: wUpCPUBuf, offset: 0) }
      let wUpCPU = try MatrixWeightView(
        buffer: wUpCPUBuf, outFeatures: hcCount * hidden, inFeatures: inDim, quantFormat: .ggmlQ80)

      for seqLen in 1...4 {
        for downScale in [Float(0.0), Float(0.25)] {
          let downF = makeFloatData(seqLen * inDim, seed: UInt64(200 + seqLen), scale: 0.5)
          let normedF = makeFloatData(
            seqLen * hcCount * hidden, seed: UInt64(300 + seqLen), scale: 0.5)

          let dGPU = try gpu.uploadFloat32(downF, shape: try TensorShape([seqLen, inDim]))
          defer { gpu.release(dGPU.buffer) }
          let nGPU = try gpu.uploadFloat32(
            normedF, shape: try TensorShape([seqLen, hcCount * hidden]))
          defer { gpu.release(nGPU.buffer) }
          let yGPU = try gpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
          defer { gpu.release(yGPU.buffer) }
          try gpu.hyperConnectionUpSigmoidMulMean(
            downInput: dGPU, downScale: downScale, upWeight: wUpGPU, normed: nGPU,
            hcCount: hcCount, output: yGPU)
          let got = try gpu.downloadFloat32(yGPU)

          let dCPU = try cpu.uploadFloat32(downF, shape: try TensorShape([seqLen, inDim]))
          defer { cpu.release(dCPU.buffer) }
          let nCPU = try cpu.uploadFloat32(
            normedF, shape: try TensorShape([seqLen, hcCount * hidden]))
          defer { cpu.release(nCPU.buffer) }
          let yCPU = try cpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
          defer { cpu.release(yCPU.buffer) }
          try cpu.hyperConnectionUpSigmoidMulMean(
            downInput: dCPU, downScale: downScale, upWeight: wUpCPU, normed: nCPU,
            hcCount: hcCount, output: yCPU)
          let expected = try cpu.downloadFloat32(yCPU)

          var maxDiff: Float = 0
          for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
          #expect(maxDiff < 1e-3, "hc_up seq=\(seqLen) scale=\(downScale) maxDiff=\(maxDiff)")
        }
      }

      // 2. linear_q8_0_2col_vec4 (outFeatures=1024, inFeatures=256) for rows=1..4
      let outF = 1024
      let inF = 256
      let w2F = makeFloatData(outF * inF, seed: 555, scale: 0.2)
      let w2Q8 = packQ80(w2F)
      let w2GBuf = try gpu.allocate(bytes: w2Q8.count, usage: .weights)
      defer { gpu.release(w2GBuf) }
      try w2Q8.withUnsafeBytes { try gpu.upload($0, to: w2GBuf, offset: 0) }
      let w2GPU = try MatrixWeightView(
        buffer: w2GBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)
      let w2CBuf = try cpu.allocate(bytes: w2Q8.count, usage: .weights)
      defer { cpu.release(w2CBuf) }
      try w2Q8.withUnsafeBytes { try cpu.upload($0, to: w2CBuf, offset: 0) }
      let w2CPU = try MatrixWeightView(
        buffer: w2CBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)

      for rows in 1...4 {
        let xF = makeFloatData(rows * inF, seed: UInt64(600 + rows), scale: 0.5)
        let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
        defer { gpu.release(xG.buffer) }
        let yG = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer { gpu.release(yG.buffer) }
        try gpu.linear(input: xG, weight: w2GPU, output: yG)
        let got = try gpu.downloadFloat32(yG)

        let xC = try cpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
        defer { cpu.release(xC.buffer) }
        let yC = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer { cpu.release(yC.buffer) }
        try cpu.linear(input: xC, weight: w2CPU, output: yC)
        let expected = try cpu.downloadFloat32(yC)

        var maxDiff: Float = 0
        for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
        #expect(maxDiff < 1e-3, "2col rows=\(rows) maxDiff=\(maxDiff)")
      }
    }

    @Test(
      "forwardIndirectMoEBatch4 (DualRouter + Fused Shared + Indirect Grouped dp4a Q4_K/IQ4_XS) が seq=2..4 で CPU と一致する"
    )
    func testForwardIndirectMoEBatch4() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let hidden = 512
      let sharedInter = 512
      let routedInter = 512
      let numExperts = 8
      let topK = 2

      // Router (F32), SharedExpertGate (F32)
      let routerF = makeFloatData(numExperts * hidden, seed: 701, scale: 0.3)
      let sGateScalarF = makeFloatData(hidden, seed: 702, scale: 0.3)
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

      // Shared Gate / Up / Down (Q8_0)
      let sGateQ8 = packQ80(makeFloatData(sharedInter * hidden, seed: 703, scale: 0.2))
      let sUpQ8 = packQ80(makeFloatData(sharedInter * hidden, seed: 704, scale: 0.2))
      let sDownQ8 = packQ80(makeFloatData(hidden * sharedInter, seed: 705, scale: 0.2))
      func uploadQ8(_ bytes: [UInt8], outF: Int, inF: Int) throws -> (
        MatrixWeightView, MatrixWeightView
      ) {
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
      let (sGateG, sGateC) = try uploadQ8(sGateQ8, outF: sharedInter, inF: hidden)
      defer {
        gpu.release(sGateG.buffer)
        cpu.release(sGateC.buffer)
      }
      let (sUpG, sUpC) = try uploadQ8(sUpQ8, outF: sharedInter, inF: hidden)
      defer {
        gpu.release(sUpG.buffer)
        cpu.release(sUpC.buffer)
      }
      let (sDownG, sDownC) = try uploadQ8(sDownQ8, outF: hidden, inF: sharedInter)
      defer {
        gpu.release(sDownG.buffer)
        cpu.release(sDownC.buffer)
      }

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

      // Test both IQ4_XS and Q4_K routed gate/up with Q4_K down
      for useIQ4 in [true, false] {
        var gateBytes = [UInt8]()
        var upBytes = [UInt8]()
        var downBytes = [UInt8]()
        for e in 0..<numExperts {
          let gb =
            useIQ4
            ? packIQ4XS(routedInter, hidden, seed: UInt64(800 + e))
            : packQ4K(routedInter, hidden, seed: UInt64(800 + e))
          let ub =
            useIQ4
            ? packIQ4XS(routedInter, hidden, seed: UInt64(900 + e))
            : packQ4K(routedInter, hidden, seed: UInt64(900 + e))
          let db = packQ4K(hidden, routedInter, seed: UInt64(1000 + e))
          gateBytes.append(contentsOf: gb)
          upBytes.append(contentsOf: ub)
          downBytes.append(contentsOf: db)
        }
        let gStride = gateBytes.count / numExperts
        let uStride = upBytes.count / numExperts
        let dStride = downBytes.count / numExperts
        let gFmt: QuantFormat = useIQ4 ? .ggmlIQ4XS : .ggmlQ4K

        let gBuf = try gpu.allocate(bytes: gateBytes.count, usage: .weights)
        defer { gpu.release(gBuf) }
        try gateBytes.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
        let uBuf = try gpu.allocate(bytes: upBytes.count, usage: .weights)
        defer { gpu.release(uBuf) }
        try upBytes.withUnsafeBytes { try gpu.upload($0, to: uBuf, offset: 0) }
        let dBuf = try gpu.allocate(bytes: downBytes.count, usage: .weights)
        defer { gpu.release(dBuf) }
        try downBytes.withUnsafeBytes { try gpu.upload($0, to: dBuf, offset: 0) }

        let gCBuf = try cpu.allocate(bytes: gateBytes.count, usage: .weights)
        defer { cpu.release(gCBuf) }
        try gateBytes.withUnsafeBytes { try cpu.upload($0, to: gCBuf, offset: 0) }
        let uCBuf = try cpu.allocate(bytes: upBytes.count, usage: .weights)
        defer { cpu.release(uCBuf) }
        try upBytes.withUnsafeBytes { try cpu.upload($0, to: uCBuf, offset: 0) }
        let dCBuf = try cpu.allocate(bytes: downBytes.count, usage: .weights)
        defer { cpu.release(dCBuf) }
        try downBytes.withUnsafeBytes { try cpu.upload($0, to: dCBuf, offset: 0) }

        let gMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: gBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: gFmt),
            stride: gStride, count: numExperts))
        let uMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: uBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: gFmt),
            stride: uStride, count: numExperts))
        let dMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: dBuf, outFeatures: hidden, inFeatures: routedInter, quantFormat: .ggmlQ4K),
            stride: dStride, count: numExperts))

        for seqLen in 2...4 {
          let xF = makeFloatData(seqLen * hidden, seed: UInt64(1100 + seqLen), scale: 0.4)
          let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([seqLen, hidden]))
          defer { gpu.release(xG.buffer) }

          let outOpt = try gpu.forwardIndirectMoEBatch4(
            hiddenStates: xG,
            routerGate: rGPU,
            sharedGateProj: sGateG,
            sharedUpProj: sUpG,
            sharedDownProj: sDownG,
            sharedExpertGate: sgScalarGPU,
            routedGate: gMat,
            routedUp: uMat,
            routedDown: dMat,
            topK: topK,
            normalizeWeights: true
          )
          let wave32 = gpu.device.supportsWave32
          let dp4a = gpu.device.integerDotProduct4x8Enabled
          #expect(
            (outOpt != nil) == (wave32 && dp4a),
            "batch4 availability mismatch (wave32=\(wave32), dp4a=\(dp4a))"
          )
          guard let outG = outOpt else { continue }
          defer { gpu.release(outG.buffer) }
          let got = try gpu.downloadFloat32(outG)

          // Reference CPU
          let xC = try cpu.uploadFloat32(xF, shape: try TensorShape([seqLen, hidden]))
          defer { cpu.release(xC.buffer) }
          let rLogitsC = try cpu.allocateTensor(shape: try TensorShape([seqLen, numExperts]))
          defer { cpu.release(rLogitsC.buffer) }
          try cpu.linear(input: xC, weight: rCPU, output: rLogitsC)
          let logits = try cpu.downloadFloat32(rLogitsC)

          let sGateOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          defer { cpu.release(sGateOut.buffer) }
          let sUpOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          defer { cpu.release(sUpOut.buffer) }
          let sActOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          defer { cpu.release(sActOut.buffer) }
          let sDownOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
          defer { cpu.release(sDownOut.buffer) }
          let sScalarOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, 1]))
          defer { cpu.release(sScalarOut.buffer) }
          try cpu.linear(input: xC, weight: sGateC, output: sGateOut)
          try cpu.linear(input: xC, weight: sUpC, output: sUpOut)
          try cpu.siluMul(gate: sGateOut, up: sUpOut, output: sActOut)
          try cpu.linear(input: sActOut, weight: sDownC, output: sDownOut)
          try cpu.linear(input: xC, weight: sgScalarCPU, output: sScalarOut)
          try cpu.sigmoidScaleRows(src: sDownOut, rowLogits: sScalarOut, dst: sDownOut)
          var expected = try cpu.downloadFloat32(sDownOut)

          for t in 0..<seqLen {
            let rowL = Array(logits[(t * numExperts)..<((t + 1) * numExperts)])
            let maxL = rowL.max() ?? 0
            var probs = rowL.map { exp($0 - maxL) }
            let sumP = probs.reduce(0, +)
            probs = probs.map { $0 / sumP }
            let sorted = (0..<numExperts).sorted { probs[$0] > probs[$1] }
            let topIdx = Array(sorted.prefix(topK))
            let topSum = topIdx.reduce(Float(0)) { $0 + probs[$1] }
            let xRowT = try cpu.uploadFloat32(
              Array(xF[(t * hidden)..<((t + 1) * hidden)]),
              shape: try TensorShape([1, hidden]))
            defer { cpu.release(xRowT.buffer) }
            let egOut = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
            defer { cpu.release(egOut.buffer) }
            let euOut = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
            defer { cpu.release(euOut.buffer) }
            let eaOut = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
            defer { cpu.release(eaOut.buffer) }
            let edOut = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
            defer { cpu.release(edOut.buffer) }
            for e in topIdx {
              let w = probs[e] / topSum
              let gw = try MatrixWeightView(
                buffer: gCBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: gFmt,
                byteOffset: e * gStride)
              let uw = try MatrixWeightView(
                buffer: uCBuf, outFeatures: routedInter, inFeatures: hidden, quantFormat: gFmt,
                byteOffset: e * uStride)
              let dw = try MatrixWeightView(
                buffer: dCBuf, outFeatures: hidden, inFeatures: routedInter, quantFormat: .ggmlQ4K,
                byteOffset: e * dStride)
              try cpu.linear(input: xRowT, weight: gw, output: egOut)
              try cpu.linear(input: xRowT, weight: uw, output: euOut)
              try cpu.siluMul(gate: egOut, up: euOut, output: eaOut)
              try cpu.linear(input: eaOut, weight: dw, output: edOut)
              let edVals = try cpu.downloadFloat32(edOut)
              for o in 0..<hidden { expected[t * hidden + o] += w * edVals[o] }
            }
          }

          var maxDiff: Float = 0
          var maxAbs: Float = 0
          for i in 0..<expected.count {
            maxDiff = max(maxDiff, abs(got[i] - expected[i]))
            maxAbs = max(maxAbs, abs(expected[i]))
          }
          let tol = max(0.05, maxAbs * 0.02)
          #expect(
            maxDiff < tol,
            "batch4 useIQ4=\(useIQ4) seq=\(seqLen) maxDiff=\(maxDiff) maxAbs=\(maxAbs) got0=\(got[0]) exp0=\(expected[0])"
          )
        }
      }
    }

    @Test("大容量並列 memcpy ステージングアップロード（>= 4 MiB）がデータ整合性を保つ")
    func testLargeParallelUpload() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      // 8 MiB (2,097,152 floats) -> exercises 4-thread parallel memcpy in VulkanDevice.upload
      let count = 2 * 1024 * 1024
      var src = [Float](repeating: 0, count: count)
      for i in 0..<count {
        src[i] = Float((i * 131 + 7) & 0xFFFF) * 0.01
      }
      let tv = try gpu.uploadFloat32(src, shape: try TensorShape([count]))
      defer { gpu.release(tv.buffer) }
      let got = try gpu.downloadFloat32(tv)
      #expect(got.count == count)
      for idx in [0, 1, 1023, count / 4 - 1, count / 4, count / 2, (3 * count) / 4, count - 1] {
        #expect(got[idx] == src[idx], "mismatch at \(idx): \(got[idx]) != \(src[idx])")
      }
    }
  }
#endif
