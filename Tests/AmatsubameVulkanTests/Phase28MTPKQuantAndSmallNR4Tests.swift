import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 28-3 MTP K-Quant Register-Split & Small-N Q8_0 R4 Tests")
  struct Phase28MTPKQuantAndSmallNR4Tests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
      var s = seed ^ 0x9E37_79B9_7F4A_7C15
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packQ80(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 32
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 34)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.002).bitPattern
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

    private func packQ4K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 144)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0002).bitPattern
      let dmin16 = Float16Bits(0.0001).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 144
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
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 176)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.00015).bitPattern
      let dmin16 = Float16Bits(0.00008).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 176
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
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 210)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0003).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 210
          for i in 0..<192 { bytes[base + i] = nextByte() }
          for i in 192..<208 {
            let sc = Int8(bitPattern: nextByte()) / 4
            bytes[base + i] = UInt8(bitPattern: sc)
          }
          bytes[base + 208] = UInt8(d16 & 0xFF)
          bytes[base + 209] = UInt8(d16 >> 8)
        }
      }
      return bytes
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
      precondition(a.count == b.count)
      var m: Float = 0
      for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > m { m = d }
      }
      return m
    }

    @Test("Q4_K / Q5_K / Q6_K dp4a_2col の rows = 2..4 レジスタ分離経路が CPU と数値一致する")
    func testKQuantDp4a2ColRows2To4MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let formats: [(name: String, fmt: QuantFormat, pack: (Int, Int, UInt64) -> [UInt8])] = [
        ("Q4_K", .ggmlQ4K, packQ4K),
        ("Q5_K", .ggmlQ5K, packQ5K),
        ("Q6_K", .ggmlQ6K, packQ6K),
      ]
      let shapes: [(rows: Int, outN: Int, inK: Int)] = [
        (2, 512, 1024),
        (3, 513, 1024),
        (4, 512, 2048),
      ]

      for (fi, entry) in formats.enumerated() {
        for (si, sh) in shapes.enumerated() {
          let seed = UInt64(28300 + fi * 100 + si)
          let xHost = makeFloatData(sh.rows * sh.inK, seed: seed, scale: 0.3)
          let wBytes = entry.pack(sh.outN, sh.inK, seed + 17)

          let xGpu = try gpu.uploadFloat32(xHost, shape: try TensorShape([sh.rows, sh.inK]))
          let wGpuBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          let yGpuBuf = try gpu.allocate(bytes: sh.rows * sh.outN * 4, usage: .storage)
          defer {
            gpu.release(xGpu.buffer)
            gpu.release(wGpuBuf)
            gpu.release(yGpuBuf)
          }
          try wBytes.withUnsafeBytes { try gpu.upload($0, to: wGpuBuf, offset: 0) }
          let yGpuView = try TensorView(
            buffer: yGpuBuf, shape: try TensorShape([sh.rows, sh.outN]), dtype: .float32)
          let wGpuView = try MatrixWeightView(
            buffer: wGpuBuf, outFeatures: sh.outN, inFeatures: sh.inK, quantFormat: entry.fmt)
          try gpu.linear(input: xGpu, weight: wGpuView, output: yGpuView)
          let yGpu = try gpu.downloadFloat32(yGpuView)

          let xCpu = try cpu.uploadFloat32(xHost, shape: try TensorShape([sh.rows, sh.inK]))
          let wCpuBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          let yCpuBuf = try cpu.allocate(bytes: sh.rows * sh.outN * 4, usage: .storage)
          defer {
            cpu.release(xCpu.buffer)
            cpu.release(wCpuBuf)
            cpu.release(yCpuBuf)
          }
          try wBytes.withUnsafeBytes { try cpu.upload($0, to: wCpuBuf, offset: 0) }
          let yCpuView = try TensorView(
            buffer: yCpuBuf, shape: try TensorShape([sh.rows, sh.outN]), dtype: .float32)
          let wCpuView = try MatrixWeightView(
            buffer: wCpuBuf, outFeatures: sh.outN, inFeatures: sh.inK, quantFormat: entry.fmt)
          try cpu.linear(input: xCpu, weight: wCpuView, output: yCpuView)
          let yCpu = try cpu.downloadFloat32(yCpuView)

          let diff = maxAbsDiff(yGpu, yCpu)
          #expect(
            diff < 3e-2,
            "\(entry.name) rows=\(sh.rows) [\(sh.outN)x\(sh.inK)] maxDiff=\(diff)"
          )
        }
      }
    }

    @Test("linear_q8_0_vec1_1col_vec4 の rows = 1..4（[260×8192]・奇数 outFeatures）が CPU と数値一致する")
    func testQ80Vec1OneColRows1To4MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let cases: [(rows: Int, outN: Int, inK: Int)] = [
        (1, 260, 4096),
        (2, 260, 4096),
        (3, 129, 4096),
        (4, 260, 8192),
      ]
      for (idx, tc) in cases.enumerated() {
        let seed = UInt64(28400 + idx * 13)
        let xHost = makeFloatData(tc.rows * tc.inK, seed: seed, scale: 0.3)
        let wBytes = packQ80(tc.outN, tc.inK, seed: seed + 5)

        let xGpu = try gpu.uploadFloat32(xHost, shape: try TensorShape([tc.rows, tc.inK]))
        let wGpuBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        let yGpuBuf = try gpu.allocate(bytes: tc.rows * tc.outN * 4, usage: .storage)
        defer {
          gpu.release(xGpu.buffer)
          gpu.release(wGpuBuf)
          gpu.release(yGpuBuf)
        }
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: wGpuBuf, offset: 0) }
        let yGpuView = try TensorView(
          buffer: yGpuBuf, shape: try TensorShape([tc.rows, tc.outN]), dtype: .float32)
        let wGpuView = try MatrixWeightView(
          buffer: wGpuBuf, outFeatures: tc.outN, inFeatures: tc.inK, quantFormat: .ggmlQ80)
        try gpu.linear(input: xGpu, weight: wGpuView, output: yGpuView)
        let yGpu = try gpu.downloadFloat32(yGpuView)

        let xCpu = try cpu.uploadFloat32(xHost, shape: try TensorShape([tc.rows, tc.inK]))
        let wCpuBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        let yCpuBuf = try cpu.allocate(bytes: tc.rows * tc.outN * 4, usage: .storage)
        defer {
          cpu.release(xCpu.buffer)
          cpu.release(wCpuBuf)
          cpu.release(yCpuBuf)
        }
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: wCpuBuf, offset: 0) }
        let yCpuView = try TensorView(
          buffer: yCpuBuf, shape: try TensorShape([tc.rows, tc.outN]), dtype: .float32)
        let wCpuView = try MatrixWeightView(
          buffer: wCpuBuf, outFeatures: tc.outN, inFeatures: tc.inK, quantFormat: .ggmlQ80)
        try cpu.linear(input: xCpu, weight: wCpuView, output: yCpuView)
        let yCpu = try cpu.downloadFloat32(yCpuView)

        let diff = maxAbsDiff(yGpu, yCpu)
        #expect(
          diff < 3e-4,
          "Q8_0 1-col rows=\(tc.rows) [\(tc.outN)x\(tc.inK)] maxDiff=\(diff)"
        )
      }
    }

    @Test("forwardIndirectMoEBatch4（linear_q8_0_gate_up_silu_1warp rows=2..4）が CPU と数値一致する")
    func testIndirectMoEBatch4OneWarpSharedMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let hiddenSize = 512
      let sharedInter = 257  // 非 4 倍数テール境界を同時検証
      let routedInter = 512
      let numExperts = 8
      let topK = 2

      let routerW = makeFloatData(numExperts * hiddenSize, seed: 28510, scale: 0.1)
      let sharedGateW = makeFloatData(hiddenSize, seed: 28511, scale: 0.1)
      let sGateBytes = packQ80(sharedInter, hiddenSize, seed: 28512)
      let sUpBytes = packQ80(sharedInter, hiddenSize, seed: 28513)
      let sDownW = makeFloatData(hiddenSize * sharedInter, seed: 28514, scale: 0.08)
      let rGateBytes = packQ4K(numExperts * routedInter, hiddenSize, seed: 28515)
      let rUpBytes = packQ4K(numExperts * routedInter, hiddenSize, seed: 28516)
      let rDownBytes = packQ4K(numExperts * hiddenSize, routedInter, seed: 28517)

      let routerGpu = try gpu.uploadFloat32(
        routerW, shape: try TensorShape([numExperts, hiddenSize]))
      let sharedGateScalarGpu = try gpu.uploadFloat32(
        sharedGateW, shape: try TensorShape([1, hiddenSize]))
      let sGateBuf = try gpu.allocate(bytes: sGateBytes.count, usage: .weights)
      let sUpBuf = try gpu.allocate(bytes: sUpBytes.count, usage: .weights)
      let sDownGpu = try gpu.uploadFloat32(
        sDownW, shape: try TensorShape([hiddenSize, sharedInter]))
      let rGateBuf = try gpu.allocate(bytes: rGateBytes.count, usage: .weights)
      let rUpBuf = try gpu.allocate(bytes: rUpBytes.count, usage: .weights)
      let rDownBuf = try gpu.allocate(bytes: rDownBytes.count, usage: .weights)
      defer {
        gpu.release(routerGpu.buffer)
        gpu.release(sharedGateScalarGpu.buffer)
        gpu.release(sGateBuf)
        gpu.release(sUpBuf)
        gpu.release(sDownGpu.buffer)
        gpu.release(rGateBuf)
        gpu.release(rUpBuf)
        gpu.release(rDownBuf)
      }
      try sGateBytes.withUnsafeBytes { try gpu.upload($0, to: sGateBuf, offset: 0) }
      try sUpBytes.withUnsafeBytes { try gpu.upload($0, to: sUpBuf, offset: 0) }
      try rGateBytes.withUnsafeBytes { try gpu.upload($0, to: rGateBuf, offset: 0) }
      try rUpBytes.withUnsafeBytes { try gpu.upload($0, to: rUpBuf, offset: 0) }
      try rDownBytes.withUnsafeBytes { try gpu.upload($0, to: rDownBuf, offset: 0) }

      let rGateStride = rGateBytes.count / numExperts
      let rUpStride = rUpBytes.count / numExperts
      let rDownStride = rDownBytes.count / numExperts
      let routedGateMat = try #require(
        ExpertMatrix(
          (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: rGateBuf, outFeatures: routedInter, inFeatures: hiddenSize,
              quantFormat: .ggmlQ4K, byteOffset: e * rGateStride)
          }))
      let routedUpMat = try #require(
        ExpertMatrix(
          (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: rUpBuf, outFeatures: routedInter, inFeatures: hiddenSize,
              quantFormat: .ggmlQ4K, byteOffset: e * rUpStride)
          }))
      let routedDownMat = try #require(
        ExpertMatrix(
          (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: rDownBuf, outFeatures: hiddenSize, inFeatures: routedInter,
              quantFormat: .ggmlQ4K, byteOffset: e * rDownStride)
          }))

      let routerMat = try MatrixWeightView(
        buffer: routerGpu.buffer, outFeatures: numExperts, inFeatures: hiddenSize,
        quantFormat: .none(.float32))
      let sharedGateScalarMat = try MatrixWeightView(
        buffer: sharedGateScalarGpu.buffer, outFeatures: 1, inFeatures: hiddenSize,
        quantFormat: .none(.float32))
      let sGateMat = try MatrixWeightView(
        buffer: sGateBuf, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80)
      let sUpMat = try MatrixWeightView(
        buffer: sUpBuf, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80)
      let sDownMat = try MatrixWeightView(
        buffer: sDownGpu.buffer, outFeatures: hiddenSize, inFeatures: sharedInter,
        quantFormat: .none(.float32))

      let rCpu = try cpu.uploadFloat32(routerW, shape: try TensorShape([numExperts, hiddenSize]))
      let sgScalarCpu = try cpu.uploadFloat32(
        sharedGateW, shape: try TensorShape([1, hiddenSize]))
      let sGateCpu = try cpu.allocate(bytes: sGateBytes.count, usage: .weights)
      let sUpCpu = try cpu.allocate(bytes: sUpBytes.count, usage: .weights)
      let sDownCpu = try cpu.uploadFloat32(
        sDownW, shape: try TensorShape([hiddenSize, sharedInter]))
      let rGateCpu = try cpu.allocate(bytes: rGateBytes.count, usage: .weights)
      let rUpCpu = try cpu.allocate(bytes: rUpBytes.count, usage: .weights)
      let rDownCpu = try cpu.allocate(bytes: rDownBytes.count, usage: .weights)
      defer {
        cpu.release(rCpu.buffer)
        cpu.release(sgScalarCpu.buffer)
        cpu.release(sGateCpu)
        cpu.release(sUpCpu)
        cpu.release(sDownCpu.buffer)
        cpu.release(rGateCpu)
        cpu.release(rUpCpu)
        cpu.release(rDownCpu)
      }
      try sGateBytes.withUnsafeBytes { try cpu.upload($0, to: sGateCpu, offset: 0) }
      try sUpBytes.withUnsafeBytes { try cpu.upload($0, to: sUpCpu, offset: 0) }
      try rGateBytes.withUnsafeBytes { try cpu.upload($0, to: rGateCpu, offset: 0) }
      try rUpBytes.withUnsafeBytes { try cpu.upload($0, to: rUpCpu, offset: 0) }
      try rDownBytes.withUnsafeBytes { try cpu.upload($0, to: rDownCpu, offset: 0) }

      for seqLen in [2, 3, 4] {
        let hHost = makeFloatData(seqLen * hiddenSize, seed: UInt64(28600 + seqLen), scale: 0.35)
        let hGpu = try gpu.uploadFloat32(hHost, shape: try TensorShape([seqLen, hiddenSize]))
        defer { gpu.release(hGpu.buffer) }

        let outGpuOpt = try gpu.forwardIndirectMoEBatch4(
          hiddenStates: hGpu,
          routerGate: routerMat,
          sharedGateProj: sGateMat,
          sharedUpProj: sUpMat,
          sharedDownProj: sDownMat,
          sharedExpertGate: sharedGateScalarMat,
          routedGate: routedGateMat,
          routedUp: routedUpMat,
          routedDown: routedDownMat,
          topK: topK,
          normalizeWeights: true,
          preQuantizedInputQ81: nil
        )
        guard gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled else {
          #expect(
            outGpuOpt == nil,
            "非 Wave32 環境（Lavapipe 等）では forwardIndirectMoEBatch4 は nil フォールバックすべき")
          continue
        }
        let outGpu = try #require(outGpuOpt)
        defer { gpu.release(outGpu.buffer) }
        let yGpu = try gpu.downloadFloat32(outGpu)

        // CPU 参照で各トークンを厳密算出
        let hCpu = try cpu.uploadFloat32(hHost, shape: try TensorShape([seqLen, hiddenSize]))
        let logitsCpu = try cpu.allocateTensor(shape: try TensorShape([seqLen, numExperts]))
        let sgRawCpu = try cpu.allocateTensor(shape: try TensorShape([seqLen, 1]))
        let sGateOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        let sUpOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        let sActOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        let sDownOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
        defer {
          cpu.release(hCpu.buffer)
          cpu.release(logitsCpu.buffer)
          cpu.release(sgRawCpu.buffer)
          cpu.release(sGateOut.buffer)
          cpu.release(sUpOut.buffer)
          cpu.release(sActOut.buffer)
          cpu.release(sDownOut.buffer)
        }
        try cpu.linear(
          input: hCpu,
          weight: try MatrixWeightView(
            buffer: rCpu.buffer, outFeatures: numExperts, inFeatures: hiddenSize,
            quantFormat: .none(.float32)),
          output: logitsCpu)
        try cpu.linear(
          input: hCpu,
          weight: try MatrixWeightView(
            buffer: sgScalarCpu.buffer, outFeatures: 1, inFeatures: hiddenSize,
            quantFormat: .none(.float32)),
          output: sgRawCpu)
        try cpu.linear(
          input: hCpu,
          weight: try MatrixWeightView(
            buffer: sGateCpu, outFeatures: sharedInter, inFeatures: hiddenSize,
            quantFormat: .ggmlQ80),
          output: sGateOut)
        try cpu.linear(
          input: hCpu,
          weight: try MatrixWeightView(
            buffer: sUpCpu, outFeatures: sharedInter, inFeatures: hiddenSize,
            quantFormat: .ggmlQ80),
          output: sUpOut)
        try cpu.siluMul(gate: sGateOut, up: sUpOut, output: sActOut)
        try cpu.linear(
          input: sActOut,
          weight: try MatrixWeightView(
            buffer: sDownCpu.buffer, outFeatures: hiddenSize, inFeatures: sharedInter,
            quantFormat: .none(.float32)),
          output: sDownOut)

        let logitsArr = try cpu.downloadFloat32(logitsCpu)
        let sgRawArr = try cpu.downloadFloat32(sgRawCpu)
        var yCpu = try cpu.downloadFloat32(sDownOut)
        for t in 0..<seqLen {
          let sg = 1.0 / (1.0 + exp(-sgRawArr[t]))
          for d in 0..<hiddenSize {
            yCpu[t * hiddenSize + d] *= sg
          }
          // Softmax + TopK routing
          let baseL = t * numExperts
          var maxL = -Float.infinity
          for e in 0..<numExperts { maxL = max(maxL, logitsArr[baseL + e]) }
          var probs = [Float](repeating: 0, count: numExperts)
          var sumExp: Float = 0
          for e in 0..<numExperts {
            let v = exp(logitsArr[baseL + e] - maxL)
            probs[e] = v
            sumExp += v
          }
          for e in 0..<numExperts { probs[e] /= sumExp }
          let sorted = (0..<numExperts).sorted { probs[$0] > probs[$1] }
          let chosen = Array(sorted.prefix(topK))
          let wSum = chosen.reduce(Float(0)) { $0 + probs[$1] }

          let xTok = Array(hHost[(t * hiddenSize)..<((t + 1) * hiddenSize)])
          let xTokCpu = try cpu.uploadFloat32(xTok, shape: try TensorShape([1, hiddenSize]))
          let eGate = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let eUp = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let eAct = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let eDown = try cpu.allocateTensor(shape: try TensorShape([1, hiddenSize]))
          defer {
            cpu.release(xTokCpu.buffer)
            cpu.release(eGate.buffer)
            cpu.release(eUp.buffer)
            cpu.release(eAct.buffer)
            cpu.release(eDown.buffer)
          }
          for e in chosen {
            let weight = probs[e] / wSum
            try cpu.linear(
              input: xTokCpu,
              weight: try MatrixWeightView(
                buffer: rGateCpu, outFeatures: routedInter, inFeatures: hiddenSize,
                quantFormat: .ggmlQ4K, byteOffset: e * rGateStride),
              output: eGate)
            try cpu.linear(
              input: xTokCpu,
              weight: try MatrixWeightView(
                buffer: rUpCpu, outFeatures: routedInter, inFeatures: hiddenSize,
                quantFormat: .ggmlQ4K, byteOffset: e * rUpStride),
              output: eUp)
            try cpu.siluMul(gate: eGate, up: eUp, output: eAct)
            try cpu.linear(
              input: eAct,
              weight: try MatrixWeightView(
                buffer: rDownCpu, outFeatures: hiddenSize, inFeatures: routedInter,
                quantFormat: .ggmlQ4K, byteOffset: e * rDownStride),
              output: eDown)
            let eOut = try cpu.downloadFloat32(eDown)
            for d in 0..<hiddenSize {
              yCpu[t * hiddenSize + d] += weight * eOut[d]
            }
          }
        }

        let diff = maxAbsDiff(yGpu, yCpu)
        #expect(diff < 2e-2, "Batch4 seq=\(seqLen) 1-warp shared MoE maxDiff=\(diff)")
      }
    }

    @Test("linear_shared_gate_up_q81_dp4a（Q4_K / Q5_K・2 行共有単一ウェーブ rows = 2, 3, 4）が通常経路と一致する")
    func testSharedGateUpQ81TwoRowSingleWaveMatchesStandard() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)

      let outN = 512
      let inK = 512
      let formats: [(name: String, fmt: QuantFormat, pack: (Int, Int, UInt64) -> [UInt8])] = [
        ("Q4_K", .ggmlQ4K, packQ4K),
        ("Q5_K", .ggmlQ5K, packQ5K),
      ]
      let downBytes = packQ6K(inK, outN, seed: 28799)
      let downBuf = try gpu.allocate(bytes: downBytes.count, usage: .weights)
      defer { gpu.release(downBuf) }
      try downBytes.withUnsafeBytes { try gpu.upload($0, to: downBuf, offset: 0) }
      let downMat = try MatrixWeightView(
        buffer: downBuf, outFeatures: inK, inFeatures: outN, quantFormat: .ggmlQ6K)

      for (fi, entry) in formats.enumerated() {
        let gBytes = entry.pack(outN, inK, UInt64(28700 + fi * 10 + 1))
        let uBytes = entry.pack(outN, inK, UInt64(28700 + fi * 10 + 2))
        let gBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let uBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        defer {
          gpu.release(gBuf)
          gpu.release(uBuf)
        }
        try gBytes.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
        try uBytes.withUnsafeBytes { try gpu.upload($0, to: uBuf, offset: 0) }
        let gMat = try MatrixWeightView(
          buffer: gBuf, outFeatures: outN, inFeatures: inK, quantFormat: entry.fmt)
        let uMat = try MatrixWeightView(
          buffer: uBuf, outFeatures: outN, inFeatures: inK, quantFormat: entry.fmt)

        for rows in [2, 3, 4] {
          let xHost = makeFloatData(rows * inK, seed: UInt64(28800 + fi * 20 + rows), scale: 0.35)
          let xView = try gpu.uploadFloat32(xHost, shape: try TensorShape([rows, inK]))
          defer { gpu.release(xView.buffer) }

          let qIn = try gpu.quantizeInputQ81(input: xView, rows: rows, inDim: inK)
          defer { gpu.device.releaseBuffer(qIn) }

          let qActOpt = try gpu.tryFusedSharedGateUpQ81Dp4a(
            qBuf: qIn, rows: rows, gate: gMat, up: uMat, down: downMat)
          guard gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled else {
            #expect(
              qActOpt == nil,
              "非 Wave32 / 非 dp4a 環境では tryFusedSharedGateUpQ81Dp4a は nil フォールバックすべき")
            continue
          }
          let qAct = try #require(qActOpt)
          defer { gpu.device.releaseBuffer(qAct) }

          // 参照: 非融合 FP32 出力 -> quantizeInputQ81
          let fpAct = try gpu.allocateTensor(shape: try TensorShape([rows, outN]))
          defer { gpu.release(fpAct.buffer) }
          let usedFp = try gpu.tryFusedSharedGateUpDp4a(
            qBuf: qIn, rows: rows, gate: gMat, up: uMat, output: fpAct)
          #expect(usedFp)
          let qRef = try gpu.quantizeInputQ81(input: fpAct, rows: rows, inDim: outN)
          defer { gpu.device.releaseBuffer(qRef) }

          // Q8_1 出力を次段 Q6_K Down へ通して FP32 出力の一致を検証
          let yFused = try gpu.allocateTensor(shape: try TensorShape([rows, inK]))
          let yRef = try gpu.allocateTensor(shape: try TensorShape([rows, inK]))
          defer {
            gpu.release(yFused.buffer)
            gpu.release(yRef.buffer)
          }
          #expect(
            try gpu.tryLinearPreQuantizedQ81(
              qBuf: qAct, rows: rows, weight: downMat, output: yFused))
          #expect(
            try gpu.tryLinearPreQuantizedQ81(
              qBuf: qRef, rows: rows, weight: downMat, output: yRef))

          let fusedArr = try gpu.downloadFloat32(yFused)
          let refArr = try gpu.downloadFloat32(yRef)
          let diff = maxAbsDiff(fusedArr, refArr)
          #expect(
            diff < 1e-4,
            "\(entry.name) shared_gate_up_q81 rows=\(rows) maxDiff=\(diff)"
          )
        }
      }
    }
  }
#endif
