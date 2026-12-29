import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 27-2 HC Up Q8_1 Fusion & Small-N Decode GEMV Tests")
  struct Phase27HCUpQ81AndSmallNGEMVTests {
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

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
      precondition(a.count == b.count)
      var m: Float = 0
      for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > m { m = d }
      }
      return m
    }

    @Test("linear_q8_0_vec1_1col_vec4（[260×8192]・[128×4096]・奇数行）が CPU と数値一致する")
    func testQ80Vec1OneColMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let cases: [(outN: Int, inK: Int)] = [
        (260, 8192),
        (128, 4096),
        (257, 4096),
      ]
      for (idx, tc) in cases.enumerated() {
        let xHost = makeFloatData(tc.inK, seed: UInt64(2701 + idx), scale: 0.35)
        let wBytes = packQ80(tc.outN, tc.inK, seed: UInt64(2801 + idx))

        let xGpuView = try gpu.uploadFloat32(xHost, shape: try TensorShape([1, tc.inK]))
        let wGpuBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        let yGpuBuf = try gpu.allocate(bytes: tc.outN * 4, usage: .storage)
        defer {
          gpu.release(xGpuView.buffer)
          gpu.release(wGpuBuf)
          gpu.release(yGpuBuf)
        }
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: wGpuBuf, offset: 0) }
        let yGpuView = try TensorView(
          buffer: yGpuBuf, shape: try TensorShape([1, tc.outN]), dtype: .float32)
        let wGpuView = try MatrixWeightView(
          buffer: wGpuBuf, outFeatures: tc.outN, inFeatures: tc.inK, quantFormat: .ggmlQ80)
        try gpu.linear(input: xGpuView, weight: wGpuView, output: yGpuView)
        let yGpu = try gpu.downloadFloat32(yGpuView)

        let xCpuView = try cpu.uploadFloat32(xHost, shape: try TensorShape([1, tc.inK]))
        let wCpuBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        let yCpuBuf = try cpu.allocate(bytes: tc.outN * 4, usage: .storage)
        defer {
          cpu.release(xCpuView.buffer)
          cpu.release(wCpuBuf)
          cpu.release(yCpuBuf)
        }
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: wCpuBuf, offset: 0) }
        let yCpuView = try TensorView(
          buffer: yCpuBuf, shape: try TensorShape([1, tc.outN]), dtype: .float32)
        try cpu.linear(
          input: xCpuView,
          weight: try MatrixWeightView(
            buffer: wCpuBuf, outFeatures: tc.outN, inFeatures: tc.inK, quantFormat: .ggmlQ80),
          output: yCpuView
        )
        let yCpu = try cpu.downloadFloat32(yCpuView)

        let diff = maxAbsDiff(yGpu, yCpu)
        #expect(diff < 2e-4, "Q8_0 1-col [\(tc.outN)x\(tc.inK)] maxDiff=\(diff)")
      }
    }

    @Test(
      "forwardIndirectMoEDecode（linear_q8_0_gate_up_silu_1warp + preQuantizedInputQ81）が CPU と数値一致する"
    )
    func testIndirectMoEDecodeOneWarpSharedAndPreQuantizedQ81() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let hiddenSize = 512
      let sharedInter = 512
      let routedInter = 256
      let numExperts = 8
      let topK = 2
      let hcCount = 4
      let inDim = 256
      let hcWidth = hcCount * hiddenSize

      let downInputHost = makeFloatData(inDim, seed: 2901, scale: 0.35)
      let normedHost = makeFloatData(hcWidth, seed: 2902, scale: 0.4)
      let hcUpBytes = packQ80(hcWidth, inDim, seed: 2903)

      let routerW = makeFloatData(numExperts * hiddenSize, seed: 2910, scale: 0.1)
      let sharedGateW = makeFloatData(hiddenSize, seed: 2911, scale: 0.1)
      let sGateBytes = packQ80(sharedInter, hiddenSize, seed: 2912)
      let sUpBytes = packQ80(sharedInter, hiddenSize, seed: 2913)
      let sDownBytes = packQ80(hiddenSize, sharedInter, seed: 2914)
      let rGateBytes = packQ4K(numExperts * routedInter, hiddenSize, seed: 2915)
      let rUpBytes = packQ4K(numExperts * routedInter, hiddenSize, seed: 2916)
      let rDownBytes = packQ4K(numExperts * hiddenSize, routedInter, seed: 2917)

      let dView = try gpu.uploadFloat32(downInputHost, shape: try TensorShape([1, inDim]))
      let nView = try gpu.uploadFloat32(normedHost, shape: try TensorShape([1, hcWidth]))
      let wHcUp = try gpu.allocate(bytes: hcUpBytes.count, usage: .weights)
      let hGpuBuf = try gpu.allocate(bytes: hiddenSize * 4, usage: .storage)
      let routerGpu = try gpu.uploadFloat32(
        routerW, shape: try TensorShape([numExperts, hiddenSize]))
      let sharedGateScalarGpu = try gpu.uploadFloat32(
        sharedGateW, shape: try TensorShape([1, hiddenSize]))
      let sGateBuf = try gpu.allocate(bytes: sGateBytes.count, usage: .weights)
      let sUpBuf = try gpu.allocate(bytes: sUpBytes.count, usage: .weights)
      let sDownBuf = try gpu.allocate(bytes: sDownBytes.count, usage: .weights)
      let rGateBuf = try gpu.allocate(bytes: rGateBytes.count, usage: .weights)
      let rUpBuf = try gpu.allocate(bytes: rUpBytes.count, usage: .weights)
      let rDownBuf = try gpu.allocate(bytes: rDownBytes.count, usage: .weights)
      defer {
        gpu.release(dView.buffer)
        gpu.release(nView.buffer)
        gpu.release(wHcUp)
        gpu.release(hGpuBuf)
        gpu.release(routerGpu.buffer)
        gpu.release(sharedGateScalarGpu.buffer)
        gpu.release(sGateBuf)
        gpu.release(sUpBuf)
        gpu.release(sDownBuf)
        gpu.release(rGateBuf)
        gpu.release(rUpBuf)
        gpu.release(rDownBuf)
      }
      try hcUpBytes.withUnsafeBytes { try gpu.upload($0, to: wHcUp, offset: 0) }
      try sGateBytes.withUnsafeBytes { try gpu.upload($0, to: sGateBuf, offset: 0) }
      try sUpBytes.withUnsafeBytes { try gpu.upload($0, to: sUpBuf, offset: 0) }
      try sDownBytes.withUnsafeBytes { try gpu.upload($0, to: sDownBuf, offset: 0) }
      try rGateBytes.withUnsafeBytes { try gpu.upload($0, to: rGateBuf, offset: 0) }
      try rUpBytes.withUnsafeBytes { try gpu.upload($0, to: rUpBuf, offset: 0) }
      try rDownBytes.withUnsafeBytes { try gpu.upload($0, to: rDownBuf, offset: 0) }

      let hGpuView = try TensorView(
        buffer: hGpuBuf, shape: try TensorShape([1, hiddenSize]), dtype: .float32)
      let hcUpWeight = try MatrixWeightView(
        buffer: wHcUp, outFeatures: hcWidth, inFeatures: inDim, quantFormat: .ggmlQ80)
      let q81Opt = try gpu.hyperConnectionUpSigmoidMulMeanWithQ81(
        downInput: dView,
        downScale: 1.0 / 16.0,
        upWeight: hcUpWeight,
        normed: nView,
        hcCount: hcCount,
        output: hGpuView
      )
      defer {
        if let q = q81Opt { gpu.release(q) }
      }
      if gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled {
        #expect(q81Opt != nil, "Wave32 + dp4a 環境では Q8_1 バッファを返すべき")
      } else {
        #expect(q81Opt == nil, "非 Wave32 環境（Lavapipe 等）では nil フォールバックすべき")
        try gpu.hyperConnectionUpSigmoidMulMean(
          downInput: dView,
          downScale: 1.0 / 16.0,
          upWeight: hcUpWeight,
          normed: nView,
          hcCount: hcCount,
          output: hGpuView
        )
      }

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
        buffer: sDownBuf, outFeatures: hiddenSize, inFeatures: sharedInter, quantFormat: .ggmlQ80)

      let outPreOpt = try gpu.forwardIndirectMoEDecode(
        hiddenStates: hGpuView,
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
        preQuantizedInputQ81: q81Opt
      )
      guard gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled else {
        #expect(
          outPreOpt == nil, "非 Wave32 環境（Lavapipe 等）では forwardIndirectMoEDecode は nil フォールバックすべき")
        return
      }
      let outPre = try #require(outPreOpt)
      defer { gpu.release(outPre.buffer) }

      let outStdOpt = try gpu.forwardIndirectMoEDecode(
        hiddenStates: hGpuView,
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
      let outStd = try #require(outStdOpt)
      defer { gpu.release(outStd.buffer) }

      let yPre = try gpu.downloadFloat32(outPre)
      let yStd = try gpu.downloadFloat32(outStd)
      let hHost = try gpu.downloadFloat32(hGpuView)

      // CPU 参照で Shared Expert + Routed Expert を合成検証
      let hCpu = try cpu.uploadFloat32(hHost, shape: try TensorShape([1, hiddenSize]))
      let rCpu = try cpu.uploadFloat32(routerW, shape: try TensorShape([numExperts, hiddenSize]))
      let sgScalarCpu = try cpu.uploadFloat32(
        sharedGateW, shape: try TensorShape([1, hiddenSize]))
      let sGateCpu = try cpu.allocate(bytes: sGateBytes.count, usage: .weights)
      let sUpCpu = try cpu.allocate(bytes: sUpBytes.count, usage: .weights)
      let sDownCpu = try cpu.allocate(bytes: sDownBytes.count, usage: .weights)
      let rGateCpu = try cpu.allocate(bytes: rGateBytes.count, usage: .weights)
      let rUpCpu = try cpu.allocate(bytes: rUpBytes.count, usage: .weights)
      let rDownCpu = try cpu.allocate(bytes: rDownBytes.count, usage: .weights)
      defer {
        cpu.release(hCpu.buffer)
        cpu.release(rCpu.buffer)
        cpu.release(sgScalarCpu.buffer)
        cpu.release(sGateCpu)
        cpu.release(sUpCpu)
        cpu.release(sDownCpu)
        cpu.release(rGateCpu)
        cpu.release(rUpCpu)
        cpu.release(rDownCpu)
      }
      try sGateBytes.withUnsafeBytes { try cpu.upload($0, to: sGateCpu, offset: 0) }
      try sUpBytes.withUnsafeBytes { try cpu.upload($0, to: sUpCpu, offset: 0) }
      try sDownBytes.withUnsafeBytes { try cpu.upload($0, to: sDownCpu, offset: 0) }
      try rGateBytes.withUnsafeBytes { try cpu.upload($0, to: rGateCpu, offset: 0) }
      try rUpBytes.withUnsafeBytes { try cpu.upload($0, to: rUpCpu, offset: 0) }
      try rDownBytes.withUnsafeBytes { try cpu.upload($0, to: rDownCpu, offset: 0) }

      let logitsBuf = try cpu.allocate(bytes: numExperts * 4, usage: .storage)
      let sgOutBuf = try cpu.allocate(bytes: 4, usage: .storage)
      let sGateOutBuf = try cpu.allocate(bytes: sharedInter * 4, usage: .storage)
      let sUpOutBuf = try cpu.allocate(bytes: sharedInter * 4, usage: .storage)
      let sActBuf = try cpu.allocate(bytes: sharedInter * 4, usage: .storage)
      let sDownOutBuf = try cpu.allocate(bytes: hiddenSize * 4, usage: .storage)
      defer {
        cpu.release(logitsBuf)
        cpu.release(sgOutBuf)
        cpu.release(sGateOutBuf)
        cpu.release(sUpOutBuf)
        cpu.release(sActBuf)
        cpu.release(sDownOutBuf)
      }
      let logitsView = try TensorView(
        buffer: logitsBuf, shape: try TensorShape([1, numExperts]), dtype: .float32)
      let sgOutView = try TensorView(
        buffer: sgOutBuf, shape: try TensorShape([1, 1]), dtype: .float32)
      try cpu.linear(
        input: hCpu,
        weight: try MatrixWeightView(
          buffer: rCpu.buffer, outFeatures: numExperts, inFeatures: hiddenSize,
          quantFormat: .none(.float32)),
        output: logitsView)
      try cpu.linear(
        input: hCpu,
        weight: try MatrixWeightView(
          buffer: sgScalarCpu.buffer, outFeatures: 1, inFeatures: hiddenSize,
          quantFormat: .none(.float32)),
        output: sgOutView)
      let top = try cpu.moeRouterTopK(logits: logitsView, topK: topK, normalizeWeights: true)
      let sgVal = try cpu.downloadFloat32(sgOutView)[0]
      let sgScale = 1.0 / (1.0 + exp(-sgVal))

      let sGateOutView = try TensorView(
        buffer: sGateOutBuf, shape: try TensorShape([1, sharedInter]), dtype: .float32)
      let sUpOutView = try TensorView(
        buffer: sUpOutBuf, shape: try TensorShape([1, sharedInter]), dtype: .float32)
      let sActView = try TensorView(
        buffer: sActBuf, shape: try TensorShape([1, sharedInter]), dtype: .float32)
      let sDownOutView = try TensorView(
        buffer: sDownOutBuf, shape: try TensorShape([1, hiddenSize]), dtype: .float32)
      try cpu.linear(
        input: hCpu,
        weight: try MatrixWeightView(
          buffer: sGateCpu, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80
        ),
        output: sGateOutView)
      try cpu.linear(
        input: hCpu,
        weight: try MatrixWeightView(
          buffer: sUpCpu, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80),
        output: sUpOutView)
      try cpu.siluMul(gate: sGateOutView, up: sUpOutView, output: sActView)
      try cpu.linear(
        input: sActView,
        weight: try MatrixWeightView(
          buffer: sDownCpu, outFeatures: hiddenSize, inFeatures: sharedInter, quantFormat: .ggmlQ80
        ),
        output: sDownOutView)
      var yCpu = try cpu.downloadFloat32(sDownOutView).map { $0 * sgScale }

      let eGateBuf = try cpu.allocate(bytes: routedInter * 4, usage: .storage)
      let eUpBuf = try cpu.allocate(bytes: routedInter * 4, usage: .storage)
      let eActBuf = try cpu.allocate(bytes: routedInter * 4, usage: .storage)
      let eDownBuf = try cpu.allocate(bytes: hiddenSize * 4, usage: .storage)
      defer {
        cpu.release(eGateBuf)
        cpu.release(eUpBuf)
        cpu.release(eActBuf)
        cpu.release(eDownBuf)
      }
      let eGateView = try TensorView(
        buffer: eGateBuf, shape: try TensorShape([1, routedInter]), dtype: .float32)
      let eUpView = try TensorView(
        buffer: eUpBuf, shape: try TensorShape([1, routedInter]), dtype: .float32)
      let eActView = try TensorView(
        buffer: eActBuf, shape: try TensorShape([1, routedInter]), dtype: .float32)
      let eDownView = try TensorView(
        buffer: eDownBuf, shape: try TensorShape([1, hiddenSize]), dtype: .float32)
      for k in 0..<topK {
        let e = top.indices[k]
        let w = top.weights[k]
        try cpu.linear(
          input: hCpu,
          weight: try MatrixWeightView(
            buffer: rGateCpu, outFeatures: routedInter, inFeatures: hiddenSize,
            quantFormat: .ggmlQ4K, byteOffset: e * rGateStride),
          output: eGateView)
        try cpu.linear(
          input: hCpu,
          weight: try MatrixWeightView(
            buffer: rUpCpu, outFeatures: routedInter, inFeatures: hiddenSize,
            quantFormat: .ggmlQ4K, byteOffset: e * rUpStride),
          output: eUpView)
        try cpu.siluMul(gate: eGateView, up: eUpView, output: eActView)
        try cpu.linear(
          input: eActView,
          weight: try MatrixWeightView(
            buffer: rDownCpu, outFeatures: hiddenSize, inFeatures: routedInter,
            quantFormat: .ggmlQ4K, byteOffset: e * rDownStride),
          output: eDownView)
        let dOut = try cpu.downloadFloat32(eDownView)
        for i in 0..<hiddenSize { yCpu[i] += dOut[i] * w }
      }

      let preVsStd = maxAbsDiff(yPre, yStd)
      let preVsCpu = maxAbsDiff(yPre, yCpu)
      #expect(preVsStd < 1e-5, "preQuantizedInputQ81 vs std GPU maxDiff=\(preVsStd)")
      #expect(preVsCpu < 5e-3, "IndirectMoEDecode 1-warp+Q81 vs CPU maxDiff=\(preVsCpu)")
    }

    @Test("linear_f32_vec4 / _dual 4-way 先読み（[256×2048]・[1×2048]・奇数行）が CPU と数値一致する")
    func testF32Vec4FourWayMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      for (idx, tc) in [(256, 2048), (1, 2048), (129, 1024)].enumerated() {
        let (outN, inK) = tc
        let xHost = makeFloatData(inK, seed: UInt64(3201 + idx), scale: 0.4)
        let wHost = makeFloatData(outN * inK, seed: UInt64(3301 + idx), scale: 0.1)

        let xGpuView = try gpu.uploadFloat32(xHost, shape: try TensorShape([1, inK]))
        let wGpuViewTensor = try gpu.uploadFloat32(wHost, shape: try TensorShape([outN, inK]))
        let yGpuBuf = try gpu.allocate(bytes: outN * 4, usage: .storage)
        defer {
          gpu.release(xGpuView.buffer)
          gpu.release(wGpuViewTensor.buffer)
          gpu.release(yGpuBuf)
        }
        let yGpuView = try TensorView(
          buffer: yGpuBuf, shape: try TensorShape([1, outN]), dtype: .float32)
        try gpu.linear(
          input: xGpuView,
          weight: try MatrixWeightView(
            buffer: wGpuViewTensor.buffer, outFeatures: outN, inFeatures: inK,
            quantFormat: .none(.float32)),
          output: yGpuView
        )
        let yGpu = try gpu.downloadFloat32(yGpuView)

        let xCpuView = try cpu.uploadFloat32(xHost, shape: try TensorShape([1, inK]))
        let wCpuViewTensor = try cpu.uploadFloat32(wHost, shape: try TensorShape([outN, inK]))
        let yCpuBuf = try cpu.allocate(bytes: outN * 4, usage: .storage)
        defer {
          cpu.release(xCpuView.buffer)
          cpu.release(wCpuViewTensor.buffer)
          cpu.release(yCpuBuf)
        }
        let yCpuView = try TensorView(
          buffer: yCpuBuf, shape: try TensorShape([1, outN]), dtype: .float32)
        try cpu.linear(
          input: xCpuView,
          weight: try MatrixWeightView(
            buffer: wCpuViewTensor.buffer, outFeatures: outN, inFeatures: inK,
            quantFormat: .none(.float32)),
          output: yCpuView
        )
        let yCpu = try cpu.downloadFloat32(yCpuView)

        let diff = maxAbsDiff(yGpu, yCpu)
        #expect(diff < 1e-4, "F32 vec4 4-way [\(outN)x\(inK)] maxDiff=\(diff)")
      }
    }

    @Test("hyperConnectionUpSigmoidMulMeanWithQ81（Q8_0 / Q6_K）の FP32 と Q8_1 出力が通常経路および CPU と一致する")
    func testHCUpSigmoidMulMeanWithQ81MatchesStandardAndCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let hcCount = 4
      let hiddenSize = 2048
      let inDim = 256
      let hcWidth = hcCount * hiddenSize
      let downOutN = 1024

      let downInputHost = makeFloatData(inDim, seed: 3401, scale: 0.4)
      let normedHost = makeFloatData(hcWidth, seed: 3402, scale: 0.5)
      let q4kWeightBytes = packQ4K(downOutN, hiddenSize, seed: 3403)

      let formats: [(String, QuantFormat, [UInt8])] = [
        ("Q8_0", .ggmlQ80, packQ80(hcWidth, inDim, seed: 3410)),
        ("Q6_K", .ggmlQ6K, packQ6K(hcWidth, inDim, seed: 3411)),
      ]

      for (label, fmt, upBytes) in formats {
        for downScale in [Float(0.0), Float(1.0 / 16.0)] {
          let dView = try gpu.uploadFloat32(downInputHost, shape: try TensorShape([1, inDim]))
          let nView = try gpu.uploadFloat32(normedHost, shape: try TensorShape([1, hcWidth]))
          let wUpGpu = try gpu.allocate(bytes: upBytes.count, usage: .weights)
          let yFusedGpu = try gpu.allocate(bytes: hiddenSize * 4, usage: .storage)
          let yStdGpu = try gpu.allocate(bytes: hiddenSize * 4, usage: .storage)
          let wDownGpu = try gpu.allocate(bytes: q4kWeightBytes.count, usage: .weights)
          let linPreGpu = try gpu.allocate(bytes: downOutN * 4, usage: .storage)
          let linStdGpu = try gpu.allocate(bytes: downOutN * 4, usage: .storage)
          defer {
            gpu.release(dView.buffer)
            gpu.release(nView.buffer)
            gpu.release(wUpGpu)
            gpu.release(yFusedGpu)
            gpu.release(yStdGpu)
            gpu.release(wDownGpu)
            gpu.release(linPreGpu)
            gpu.release(linStdGpu)
          }
          try upBytes.withUnsafeBytes { try gpu.upload($0, to: wUpGpu, offset: 0) }
          try q4kWeightBytes.withUnsafeBytes { try gpu.upload($0, to: wDownGpu, offset: 0) }

          let upWeight = try MatrixWeightView(
            buffer: wUpGpu, outFeatures: hcWidth, inFeatures: inDim, quantFormat: fmt)
          let yFusedView = try TensorView(
            buffer: yFusedGpu, shape: try TensorShape([1, hiddenSize]), dtype: .float32)
          let yStdView = try TensorView(
            buffer: yStdGpu, shape: try TensorShape([1, hiddenSize]), dtype: .float32)

          let q81Buf = try gpu.hyperConnectionUpSigmoidMulMeanWithQ81(
            downInput: dView,
            downScale: downScale,
            upWeight: upWeight,
            normed: nView,
            hcCount: hcCount,
            output: yFusedView
          )
          guard gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled else {
            #expect(q81Buf == nil, "\(label) non-Wave32 should safely fall back to nil")
            continue
          }
          let unwrappedQ81 = try #require(q81Buf, "\(label) seq=1 should return Q8_1 buffer")
          defer { gpu.release(unwrappedQ81) }

          try gpu.hyperConnectionUpSigmoidMulMean(
            downInput: dView,
            downScale: downScale,
            upWeight: upWeight,
            normed: nView,
            hcCount: hcCount,
            output: yStdView
          )

          let downWeight = try MatrixWeightView(
            buffer: wDownGpu, outFeatures: downOutN, inFeatures: hiddenSize, quantFormat: .ggmlQ4K)
          let linPreView = try TensorView(
            buffer: linPreGpu, shape: try TensorShape([1, downOutN]), dtype: .float32)
          let linStdView = try TensorView(
            buffer: linStdGpu, shape: try TensorShape([1, downOutN]), dtype: .float32)
          let usedPre = try gpu.tryLinearPreQuantized(
            q81Input: unwrappedQ81, rows: 1, weight: downWeight, output: linPreView
          )
          #expect(usedPre, "\(label) tryLinearPreQuantized on Q4_K should succeed")
          try gpu.linear(input: yStdView, weight: downWeight, output: linStdView)

          let yFused = try gpu.downloadFloat32(yFusedView)
          let yStd = try gpu.downloadFloat32(yStdView)
          let linPre = try gpu.downloadFloat32(linPreView)
          let linStd = try gpu.downloadFloat32(linStdView)

          // CPU 参照検証
          let dCpuView = try cpu.uploadFloat32(downInputHost, shape: try TensorShape([1, inDim]))
          let nCpuView = try cpu.uploadFloat32(normedHost, shape: try TensorShape([1, hcWidth]))
          let wUpCpu = try cpu.allocate(bytes: upBytes.count, usage: .weights)
          let yCpuBuf = try cpu.allocate(bytes: hiddenSize * 4, usage: .storage)
          defer {
            cpu.release(dCpuView.buffer)
            cpu.release(nCpuView.buffer)
            cpu.release(wUpCpu)
            cpu.release(yCpuBuf)
          }
          try upBytes.withUnsafeBytes { try cpu.upload($0, to: wUpCpu, offset: 0) }
          let yCpuView = try TensorView(
            buffer: yCpuBuf, shape: try TensorShape([1, hiddenSize]), dtype: .float32)
          try cpu.hyperConnectionUpSigmoidMulMean(
            downInput: dCpuView,
            downScale: downScale,
            upWeight: try MatrixWeightView(
              buffer: wUpCpu, outFeatures: hcWidth, inFeatures: inDim, quantFormat: fmt),
            normed: nCpuView,
            hcCount: hcCount,
            output: yCpuView
          )
          let yCpu = try cpu.downloadFloat32(yCpuView)

          let fp32CpuDiff = maxAbsDiff(yFused, yCpu)
          let fp32StdDiff = maxAbsDiff(yFused, yStd)
          let q81LinearDiff = maxAbsDiff(linPre, linStd)
          #expect(
            fp32CpuDiff < 2e-4, "\(label) scale=\(downScale) FP32 vs CPU maxDiff=\(fp32CpuDiff)")
          #expect(
            fp32StdDiff < 2e-5,
            "\(label) scale=\(downScale) FP32 vs std GPU maxDiff=\(fp32StdDiff)")
          #expect(
            q81LinearDiff < 5e-4,
            "\(label) scale=\(downScale) Q8_1 linear vs std maxDiff=\(q81LinearDiff)")
        }

        // seqLen > 4（Prefill 領域）は nil を返す仕様を検証（Phase 28-2 で seq=1..4 を 4 行重み共有対応済み）
        let d5 = try gpu.allocate(bytes: 5 * inDim * 4, usage: .storage)
        let n5 = try gpu.allocate(bytes: 5 * hcWidth * 4, usage: .storage)
        let w5 = try gpu.allocate(bytes: upBytes.count, usage: .weights)
        let y5 = try gpu.allocate(bytes: 5 * hiddenSize * 4, usage: .storage)
        defer {
          gpu.release(d5)
          gpu.release(n5)
          gpu.release(w5)
          gpu.release(y5)
        }
        let res5 = try gpu.hyperConnectionUpSigmoidMulMeanWithQ81(
          downInput: try TensorView(
            buffer: d5, shape: try TensorShape([5, inDim]), dtype: .float32),
          downScale: 0.0,
          upWeight: try MatrixWeightView(
            buffer: w5, outFeatures: hcWidth, inFeatures: inDim, quantFormat: fmt),
          normed: try TensorView(
            buffer: n5, shape: try TensorShape([5, hcWidth]), dtype: .float32),
          hcCount: hcCount,
          output: try TensorView(
            buffer: y5, shape: try TensorShape([5, hiddenSize]), dtype: .float32)
        )
        #expect(res5 == nil, "\(label) seq=5 must return nil and fall back to prefill path")
      }
    }
  }
#endif
