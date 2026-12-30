import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 26-3 Coalesced IQ/Q6_K MoE Decode & GDN RMSNorm+Gate+Q8_1 Fusion Tests")
  struct Phase26CoalescedIQMoEAndGDNQ81Tests {
    private func makeFloatData(_ count: Int, seed: UInt64) -> [Float] {
      var s = seed
      return (0..<count).map { _ in
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 40) & 0xFFFFFF) / Float(0x100_0000)
        return (u - 0.5) * 0.6
      }
    }

    private func packIQ(_ rows: Int, _ cols: Int, blockBytes: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * blockBytes)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0005).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * blockBytes
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<blockBytes { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packQ6K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 210)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0002).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 210
          for i in 0..<192 { bytes[base + i] = nextByte() }
          for i in 0..<16 {
            let v = Int8(bitPattern: nextByte())
            let clamped = Int8(max(-10, min(10, Int(v) % 11)))
            bytes[base + 192 + i] = UInt8(bitPattern: clamped)
          }
          bytes[base + 208] = UInt8(d16 & 0xFF)
          bytes[base + 209] = UInt8(d16 >> 8)
        }
      }
      return bytes
    }

    private func packQ80(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 32
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 34)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.001).bitPattern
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

    @Test("1-Load コアレス IQ（2B 整列）& Q6_K MoE Decode の CPU 一致・奇数 IQ フォールバック")
    func coalescedIQAndQ6KMoEDecodeMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let numExperts = 4
      let topK = 2
      let hidden = 512
      let inter = 256
      let sharedInter = 128

      // (gateUpFormat, gateUpBlockBytes, downFormat, downBlockBytes, padBytes, expectFastPath)
      // IQ2/IQ3 の完全分岐レス SHFL アンパックは GGML 仕様通り 2B 整列（bOff = 0, 2）専用とし、
      // 奇数オフセット（pad = 1, 3）では nil を返して汎用アンアライン経路へ安全にフォールバックする。
      let cases: [(QuantFormat, Int, QuantFormat, Int, Int, Bool)] = [
        (.ggmlIQ3XXS, 98, .ggmlIQ3S, 110, 0, true),
        (.ggmlIQ3XXS, 98, .ggmlIQ3S, 110, 2, true),
        (.ggmlIQ2S, 82, .ggmlQ6K, 210, 2, true),
        (.ggmlQ6K, 210, .ggmlIQ2XXS, 66, 0, true),
        (.ggmlQ6K, 210, .ggmlQ6K, 210, 1, true),
        (.ggmlQ6K, 210, .ggmlQ6K, 210, 3, true),
        (.ggmlIQ3XXS, 98, .ggmlIQ3S, 110, 1, false),
        (.ggmlQ6K, 210, .ggmlIQ2XXS, 66, 3, false),
      ]

      for (idx, (guFmt, guBlk, dFmt, dBlk, pad, expectFastForAlignment)) in cases.enumerated() {
        let xVals = makeFloatData(hidden, seed: UInt64(8100 + idx))
        let routerW = makeFloatData(numExperts * hidden, seed: UInt64(8200 + idx))
        let sharedGateW = makeFloatData(hidden, seed: UInt64(8300 + idx))
        let sgRaw = packQ80(sharedInter, hidden, seed: UInt64(8400 + idx))
        let suRaw = packQ80(sharedInter, hidden, seed: UInt64(8500 + idx))
        let sdRaw = packQ80(hidden, sharedInter, seed: UInt64(8600 + idx))

        let gRaw =
          (guFmt == .ggmlQ6K)
          ? packQ6K(numExperts * inter, hidden, seed: UInt64(8700 + idx))
          : packIQ(numExperts * inter, hidden, blockBytes: guBlk, seed: UInt64(8700 + idx))
        let uRaw =
          (guFmt == .ggmlQ6K)
          ? packQ6K(numExperts * inter, hidden, seed: UInt64(8800 + idx))
          : packIQ(numExperts * inter, hidden, blockBytes: guBlk, seed: UInt64(8800 + idx))
        let dRaw =
          (dFmt == .ggmlQ6K)
          ? packQ6K(numExperts * hidden, inter, seed: UInt64(8900 + idx))
          : packIQ(numExperts * hidden, inter, blockBytes: dBlk, seed: UInt64(8900 + idx))

        let gStride = gRaw.count / numExperts
        let uStride = uRaw.count / numExperts
        let dStride = dRaw.count / numExperts

        var gPad = [UInt8](repeating: 0, count: pad)
        gPad.append(contentsOf: gRaw)
        var uPad = [UInt8](repeating: 0, count: pad)
        uPad.append(contentsOf: uRaw)
        var dPad = [UInt8](repeating: 0, count: pad)
        dPad.append(contentsOf: dRaw)

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([1, hidden]))
        let rBuf = try gpu.uploadFloat32(routerW, shape: try TensorShape([numExperts, hidden]))
        let segBuf = try gpu.uploadFloat32(sharedGateW, shape: try TensorShape([1, hidden]))
        let sgBuf = try gpu.allocate(bytes: sgRaw.count, usage: .weights)
        let suBuf = try gpu.allocate(bytes: suRaw.count, usage: .weights)
        let sdBuf = try gpu.allocate(bytes: sdRaw.count, usage: .weights)
        let gBuf = try gpu.allocate(bytes: gPad.count, usage: .weights)
        let uBuf = try gpu.allocate(bytes: uPad.count, usage: .weights)
        let dBuf = try gpu.allocate(bytes: dPad.count, usage: .weights)
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(rBuf.buffer)
          gpu.release(segBuf.buffer)
          gpu.release(sgBuf)
          gpu.release(suBuf)
          gpu.release(sdBuf)
          gpu.release(gBuf)
          gpu.release(uBuf)
          gpu.release(dBuf)
        }
        try sgRaw.withUnsafeBytes { try gpu.upload($0, to: sgBuf, offset: 0) }
        try suRaw.withUnsafeBytes { try gpu.upload($0, to: suBuf, offset: 0) }
        try sdRaw.withUnsafeBytes { try gpu.upload($0, to: sdBuf, offset: 0) }
        try gPad.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
        try uPad.withUnsafeBytes { try gpu.upload($0, to: uBuf, offset: 0) }
        try dPad.withUnsafeBytes { try gpu.upload($0, to: dBuf, offset: 0) }

        let rMat = try MatrixWeightView(
          buffer: rBuf.buffer, outFeatures: numExperts, inFeatures: hidden,
          quantFormat: .none(.float32))
        let segMat = try MatrixWeightView(
          buffer: segBuf.buffer, outFeatures: 1, inFeatures: hidden,
          quantFormat: .none(.float32))
        let sgMat = try MatrixWeightView(
          buffer: sgBuf, outFeatures: sharedInter, inFeatures: hidden, quantFormat: .ggmlQ80)
        let suMat = try MatrixWeightView(
          buffer: suBuf, outFeatures: sharedInter, inFeatures: hidden, quantFormat: .ggmlQ80)
        let sdMat = try MatrixWeightView(
          buffer: sdBuf, outFeatures: hidden, inFeatures: sharedInter, quantFormat: .ggmlQ80)
        let gMat = try #require(
          ExpertMatrix(
            (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gBuf, outFeatures: inter, inFeatures: hidden,
                quantFormat: guFmt, byteOffset: pad + e * gStride)
            }))
        let uMat = try #require(
          ExpertMatrix(
            (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: uBuf, outFeatures: inter, inFeatures: hidden,
                quantFormat: guFmt, byteOffset: pad + e * uStride)
            }))
        let dMat = try #require(
          ExpertMatrix(
            (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: dBuf, outFeatures: hidden, inFeatures: inter,
                quantFormat: dFmt, byteOffset: pad + e * dStride)
            }))

        let maybeOut = try gpu.forwardIndirectMoEDecode(
          hiddenStates: gpuX,
          routerGate: rMat,
          sharedGateProj: sgMat,
          sharedUpProj: suMat,
          sharedDownProj: sdMat,
          sharedExpertGate: segMat,
          routedGate: gMat,
          routedUp: uMat,
          routedDown: dMat,
          topK: topK,
          normalizeWeights: true
        )
        let expectFast =
          expectFastForAlignment && gpu.device.supportsWave32
          && gpu.device.integerDotProduct4x8Enabled
        if !expectFast {
          #expect(maybeOut == nil)
          continue
        }
        let gpuOut = try #require(maybeOut)
        defer { gpu.release(gpuOut.buffer) }
        let got = try gpu.downloadFloat32(gpuOut)

        // CPU 参照計算
        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([1, hidden]))
        let rBufC = try cpu.uploadFloat32(routerW, shape: try TensorShape([numExperts, hidden]))
        let segBufC = try cpu.uploadFloat32(sharedGateW, shape: try TensorShape([1, hidden]))
        let sgBufC = try cpu.allocate(bytes: sgRaw.count, usage: .weights)
        let suBufC = try cpu.allocate(bytes: suRaw.count, usage: .weights)
        let sdBufC = try cpu.allocate(bytes: sdRaw.count, usage: .weights)
        let gBufC = try cpu.allocate(bytes: gPad.count, usage: .weights)
        let uBufC = try cpu.allocate(bytes: uPad.count, usage: .weights)
        let dBufC = try cpu.allocate(bytes: dPad.count, usage: .weights)
        let logitsC = try cpu.allocateTensor(shape: try TensorShape([1, numExperts]))
        let segRawC = try cpu.allocateTensor(shape: try TensorShape([1, 1]))
        let sgOutC = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
        let suOutC = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
        let sActC = try cpu.allocateTensor(shape: try TensorShape([1, sharedInter]))
        let sOutC = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
        let accC = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(rBufC.buffer)
          cpu.release(segBufC.buffer)
          cpu.release(sgBufC)
          cpu.release(suBufC)
          cpu.release(sdBufC)
          cpu.release(gBufC)
          cpu.release(uBufC)
          cpu.release(dBufC)
          cpu.release(logitsC.buffer)
          cpu.release(segRawC.buffer)
          cpu.release(sgOutC.buffer)
          cpu.release(suOutC.buffer)
          cpu.release(sActC.buffer)
          cpu.release(sOutC.buffer)
          cpu.release(accC.buffer)
        }
        try sgRaw.withUnsafeBytes { try cpu.upload($0, to: sgBufC, offset: 0) }
        try suRaw.withUnsafeBytes { try cpu.upload($0, to: suBufC, offset: 0) }
        try sdRaw.withUnsafeBytes { try cpu.upload($0, to: sdBufC, offset: 0) }
        try gPad.withUnsafeBytes { try cpu.upload($0, to: gBufC, offset: 0) }
        try uPad.withUnsafeBytes { try cpu.upload($0, to: uBufC, offset: 0) }
        try dPad.withUnsafeBytes { try cpu.upload($0, to: dBufC, offset: 0) }

        try cpu.linear(
          input: cpuX,
          weight: try MatrixWeightView(
            buffer: rBufC.buffer, outFeatures: numExperts, inFeatures: hidden,
            quantFormat: .none(.float32)),
          output: logitsC
        )
        try cpu.linear(
          input: cpuX,
          weight: try MatrixWeightView(
            buffer: segBufC.buffer, outFeatures: 1, inFeatures: hidden,
            quantFormat: .none(.float32)),
          output: segRawC
        )
        try cpu.linear(
          input: cpuX,
          weight: try MatrixWeightView(
            buffer: sgBufC, outFeatures: sharedInter, inFeatures: hidden, quantFormat: .ggmlQ80),
          output: sgOutC
        )
        try cpu.linear(
          input: cpuX,
          weight: try MatrixWeightView(
            buffer: suBufC, outFeatures: sharedInter, inFeatures: hidden, quantFormat: .ggmlQ80),
          output: suOutC
        )
        try cpu.siluMul(gate: sgOutC, up: suOutC, output: sActC)
        try cpu.linear(
          input: sActC,
          weight: try MatrixWeightView(
            buffer: sdBufC, outFeatures: hidden, inFeatures: sharedInter, quantFormat: .ggmlQ80),
          output: sOutC
        )
        try cpu.sigmoidScaleRows(src: sOutC, rowLogits: segRawC, dst: accC)
        var expected = try cpu.downloadFloat32(accC)

        let topk = try cpu.moeRouterTopK(logits: logitsC, topK: topK, normalizeWeights: true)
        let gOutC = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let uOutC = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let actC = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let dOutC = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
        defer {
          cpu.release(gOutC.buffer)
          cpu.release(uOutC.buffer)
          cpu.release(actC.buffer)
          cpu.release(dOutC.buffer)
        }
        for k in 0..<topK {
          let eid = topk.indices[k]
          let wt = topk.weights[k]
          try cpu.linear(
            input: cpuX,
            weight: try MatrixWeightView(
              buffer: gBufC, outFeatures: inter, inFeatures: hidden,
              quantFormat: guFmt, byteOffset: pad + eid * gStride),
            output: gOutC
          )
          try cpu.linear(
            input: cpuX,
            weight: try MatrixWeightView(
              buffer: uBufC, outFeatures: inter, inFeatures: hidden,
              quantFormat: guFmt, byteOffset: pad + eid * uStride),
            output: uOutC
          )
          try cpu.siluMul(gate: gOutC, up: uOutC, output: actC)
          try cpu.linear(
            input: actC,
            weight: try MatrixWeightView(
              buffer: dBufC, outFeatures: hidden, inFeatures: inter,
              quantFormat: dFmt, byteOffset: pad + eid * dStride),
            output: dOutC
          )
          let dVals = try cpu.downloadFloat32(dOutC)
          for col in 0..<hidden { expected[col] += wt * dVals[col] }
        }

        var maxAbs: Float = 0
        for i in 0..<expected.count { maxAbs = max(maxAbs, abs(got[i] - expected[i])) }
        #expect(
          maxAbs < 0.08,
          "Coalesced MoE Decode mismatch idx=\(idx) pad=\(pad) maxAbs=\(maxAbs)"
        )
      }
    }

    @Test("GDN rmsNormSigmoidMul（vec4 / scalar）と直接 Q8_1 tryRMSNormSiLUMulLinear が一致")
    func gdnRMSNormGateAndDirectQ81LinearMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // (1) FP32 rmsNormSigmoidMul: headDim = 128（vec4 1-warp ゼロバリア経路）および headDim = 96（スカラー経路）
      for (idx, (numRows, rowWidth)) in [(12, 128), (5, 96)].enumerated() {
        let xVals = makeFloatData(numRows * rowWidth, seed: UInt64(9100 + idx))
        let zVals = makeFloatData(numRows * rowWidth, seed: UInt64(9200 + idx))
        let wVals = makeFloatData(rowWidth, seed: UInt64(9300 + idx))

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([numRows, rowWidth]))
        let gpuZ = try gpu.uploadFloat32(zVals, shape: try TensorShape([numRows, rowWidth]))
        let gpuW = try gpu.uploadFloat32(wVals, shape: try TensorShape([rowWidth]))
        let gpuY = try gpu.allocateTensor(shape: try TensorShape([numRows, rowWidth]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuZ.buffer)
          gpu.release(gpuW.buffer)
          gpu.release(gpuY.buffer)
        }
        try gpu.rmsNormSigmoidMul(
          input: gpuX, weight: gpuW, gate: gpuZ, eps: 1e-6, weightOffset: 0.0, output: gpuY)
        let got = try gpu.downloadFloat32(gpuY)

        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([numRows, rowWidth]))
        let cpuZ = try cpu.uploadFloat32(zVals, shape: try TensorShape([numRows, rowWidth]))
        let cpuW = try cpu.uploadFloat32(wVals, shape: try TensorShape([rowWidth]))
        let cpuY = try cpu.allocateTensor(shape: try TensorShape([numRows, rowWidth]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuZ.buffer)
          cpu.release(cpuW.buffer)
          cpu.release(cpuY.buffer)
        }
        try cpu.rmsNormSigmoidMul(
          input: cpuX, weight: cpuW, gate: cpuZ, eps: 1e-6, weightOffset: 0.0, output: cpuY)
        let expected = try cpu.downloadFloat32(cpuY)

        var maxAbs: Float = 0
        for i in 0..<expected.count { maxAbs = max(maxAbs, abs(got[i] - expected[i])) }
        #expect(
          maxAbs < 1e-5,
          "rmsNormSigmoidMul mismatch rowWidth=\(rowWidth) maxAbs=\(maxAbs)"
        )
      }

      // (2) tryRMSNormSiLUMulLinear: 直接 Q8_1 出力 -> Q6_K dp4a outProj（Sigmoid/SiLU・seqLen=1,3・headDim=128,64）
      let q81Cases: [(Int, Int, Int, Int, Bool)] = [
        (1, 4, 128, 512, true),
        (3, 4, 128, 512, false),
        (1, 8, 64, 512, true),
      ]
      for (idx, (seqLen, numHeads, headDim, outDim, useSigmoid)) in q81Cases.enumerated() {
        let inDim = numHeads * headDim
        let xVals = makeFloatData(seqLen * inDim, seed: UInt64(9400 + idx))
        let zVals = makeFloatData(seqLen * inDim, seed: UInt64(9500 + idx))
        let nwVals = makeFloatData(headDim, seed: UInt64(9600 + idx))
        let outProjRaw = packQ6K(outDim, inDim, seed: UInt64(9700 + idx))

        let normShape = try TensorShape([seqLen * numHeads, headDim])
        let gpuX = try gpu.uploadFloat32(xVals, shape: normShape)
        let gpuZ = try gpu.uploadFloat32(zVals, shape: normShape)
        let gpuNW = try gpu.uploadFloat32(nwVals, shape: try TensorShape([headDim]))
        let gpuWBuf = try gpu.allocate(bytes: outProjRaw.count, usage: .weights)
        try outProjRaw.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
        let gpuOutProj = try MatrixWeightView(
          buffer: gpuWBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: .ggmlQ6K)
        let gpuY = try gpu.allocateTensor(shape: try TensorShape([seqLen, outDim]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuZ.buffer)
          gpu.release(gpuNW.buffer)
          gpu.release(gpuWBuf)
          gpu.release(gpuY.buffer)
        }

        let ran = try gpu.tryRMSNormSiLUMulLinear(
          input: gpuX, weight: gpuNW, gate: gpuZ, eps: 1e-6, weightOffset: 0.0,
          useSigmoid: useSigmoid, outProj: gpuOutProj, output: gpuY
        )
        let expectRan = gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled
        #expect(ran == expectRan)
        if !ran {
          continue
        }
        let got = try gpu.downloadFloat32(gpuY)

        // CPU 参照計算
        let cpuX = try cpu.uploadFloat32(xVals, shape: normShape)
        let cpuZ = try cpu.uploadFloat32(zVals, shape: normShape)
        let cpuNW = try cpu.uploadFloat32(nwVals, shape: try TensorShape([headDim]))
        let cpuGated = try cpu.allocateTensor(shape: normShape)
        let cpuWBuf = try cpu.allocate(bytes: outProjRaw.count, usage: .weights)
        try outProjRaw.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
        let cpuOutProj = try MatrixWeightView(
          buffer: cpuWBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: .ggmlQ6K)
        let cpuY = try cpu.allocateTensor(shape: try TensorShape([seqLen, outDim]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuZ.buffer)
          cpu.release(cpuNW.buffer)
          cpu.release(cpuGated.buffer)
          cpu.release(cpuWBuf)
          cpu.release(cpuY.buffer)
        }
        if useSigmoid {
          try cpu.rmsNormSigmoidMul(
            input: cpuX, weight: cpuNW, gate: cpuZ, eps: 1e-6, weightOffset: 0.0, output: cpuGated)
        } else {
          try cpu.rmsNormSiLUMul(
            input: cpuX, weight: cpuNW, gate: cpuZ, eps: 1e-6, weightOffset: 0.0, output: cpuGated)
        }
        let flatGated = try TensorView(
          buffer: cpuGated.buffer, shape: try TensorShape([seqLen, inDim]), dtype: .float32)
        try cpu.linear(input: flatGated, weight: cpuOutProj, output: cpuY)
        let expected = try cpu.downloadFloat32(cpuY)

        var maxAbs: Float = 0
        for i in 0..<expected.count { maxAbs = max(maxAbs, abs(got[i] - expected[i])) }
        #expect(
          maxAbs < 0.05,
          "tryRMSNormSiLUMulLinear mismatch idx=\(idx) useSigmoid=\(useSigmoid) maxAbs=\(maxAbs)"
        )
      }
    }
  }
#endif
