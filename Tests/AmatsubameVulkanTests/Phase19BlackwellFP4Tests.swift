import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import AmatsubameWeights
import Foundation
import Testing

private func isPhase19FP4VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicFP4Bytes(
  outFeatures: Int,
  inFeatures: Int,
  format: QuantFormat,
  seed: Int
) throws -> [UInt8] {
  let rowBytes = try format.byteCount(forElementCount: inFeatures)
  let blockElems = format.elementsPerBlock
  let blockBytes = format.bytesPerBlock
  let blocksPerRow = inFeatures / blockElems
  var bytes = [UInt8](repeating: 0, count: outFeatures * rowBytes)
  var state: UInt64 = UInt64(bitPattern: Int64(seed &* 0x9E37_79B9)) ^ 0xCAFE_BABE_1234_5678
  func nextByte() -> UInt8 {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    return UInt8((state >> 56) & 0xFF)
  }
  for i in 0..<bytes.count {
    bytes[i] = nextByte()
  }
  for r in 0..<outFeatures {
    for b in 0..<blocksPerRow {
      let base = r * rowBytes + b * blockBytes
      if format == .ggmlMXFP4 {
        // E8M0: 120..126 -> 2^(-7)..2^(-1), half -> 2^(-8)..2^(-2) (安全な FP16/FP32 範囲)
        bytes[base] = UInt8(120 + ((r + b + seed) % 7))
      } else if format == .ggmlNVFP4 {
        // UE4M3: exp=3..6, man=0..7 (0.0625..0.9375, half -> 0.03125..0.46875)
        for s in 0..<4 {
          let exp = UInt8(3 + ((r + b + s + seed) % 4))
          let man = UInt8((r * 3 + b + s + seed) % 8)
          bytes[base + s] = (exp << 3) | man
        }
      }
    }
  }
  return bytes
}

private func maxRelErrFP4(_ actual: [Float], _ expected: [Float]) -> Float {
  guard actual.count == expected.count else { return .infinity }
  var maxErr: Float = 0
  var maxRef: Float = 1e-6
  for i in 0..<actual.count {
    let e = abs(actual[i] - expected[i])
    if e > maxErr { maxErr = e }
    let r = abs(expected[i])
    if r > maxRef { maxRef = r }
  }
  return maxErr / maxRef
}

@Suite("Phase 19-4 Native FP4 (MXFP4 / NVFP4) & Blackwell Capability Tests")
struct Phase19BlackwellFP4Tests {
  @Test("GGUFFile 型コード・ブロック長および E8M0 / UE4M3 / E2M1 デクォンタイズが公式仕様と一致する")
  func ggufAndExactFP4Formulas() throws {
    #expect(QuantFormat.ggmlMXFP4.elementsPerBlock == 32)
    #expect(QuantFormat.ggmlMXFP4.bytesPerBlock == 17)
    #expect(try GGUFFile.ggmlTypeCode(for: .ggmlMXFP4) == 39)
    #expect(try GGUFFile.mapGGMLType(39, tensorName: "w.mxfp4") == .ggmlMXFP4)

    #expect(QuantFormat.ggmlNVFP4.elementsPerBlock == 64)
    #expect(QuantFormat.ggmlNVFP4.bytesPerBlock == 36)
    #expect(try GGUFFile.ggmlTypeCode(for: .ggmlNVFP4) == 40)
    #expect(try GGUFFile.mapGGMLType(40, tensorName: "w.nvfp4") == .ggmlNVFP4)

    // E8M0: x=127 -> 2^0 * 0.5 = 0.5, x=129 -> 2^2 * 0.5 = 2.0, x=0 -> 2^-128
    #expect(GGMLDequantizer.e8m0ToFP32Half(127) == 0.5)
    #expect(GGMLDequantizer.e8m0ToFP32Half(129) == 2.0)
    #expect(GGMLDequantizer.e8m0ToFP32Half(0) == Float(bitPattern: 0x0020_0000))
    #expect(GGMLDequantizer.e8m0ToFP32Half(1) == Float(bitPattern: 0x0040_0000))

    // UE4M3: x=0 -> 0, x=0x7F -> 0, exp=7, man=0 -> 1.0 * 0.5 = 0.5, exp=7, man=4 -> 1.5 * 0.5 = 0.75
    #expect(GGMLDequantizer.ue4m3ToFP32Half(0) == 0.0)
    #expect(GGMLDequantizer.ue4m3ToFP32Half(0x7F) == 0.0)
    #expect(GGMLDequantizer.ue4m3ToFP32Half(7 << 3) == 0.5)
    #expect(GGMLDequantizer.ue4m3ToFP32Half((7 << 3) | 4) == 0.75)

    // MXFP4 1 ブロック (32 要素) の厳密一致確認
    // d = 0.5 -> kvalues * 0.5 = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}
    var mxBlk = [UInt8](repeating: 0, count: 17)
    mxBlk[0] = 127
    for j in 0..<16 {
      mxBlk[1 + j] = UInt8(j) | (UInt8(15 - j) << 4)
    }
    var mxOut = [Float](repeating: 0, count: 32)
    try mxBlk.withUnsafeBytes { raw in
      try mxOut.withUnsafeMutableBufferPointer { dst in
        try GGMLDequantizer.dequantizeRow(
          bytes: raw, elementCount: 32, format: .ggmlMXFP4, into: dst.baseAddress!)
      }
    }
    let expectedE2M1: [Float] = [
      0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6,
    ]
    for j in 0..<16 {
      #expect(mxOut[j] == expectedE2M1[j])
      #expect(mxOut[j + 16] == expectedE2M1[15 - j])
    }

    // NVFP4 1 ブロック (64 要素) の厳密一致確認
    var nvBlk = [UInt8](repeating: 0, count: 36)
    nvBlk[0] = 7 << 3  // d = 0.5
    nvBlk[1] = 8 << 3  // d = 1.0
    nvBlk[2] = (7 << 3) | 4  // d = 0.75
    nvBlk[3] = 0x7F  // d = 0.0 (NaN -> 0)
    nvBlk[4 + 0] = 0x73  // sub 0, j=0: lo=3 -> 3*0.5=1.5, hi=7 -> 12*0.5=6.0
    nvBlk[4 + 8] = 0xF5  // sub 1, j=0: lo=5 -> 6*1.0=6.0, hi=15 -> -12*1.0=-12.0
    nvBlk[4 + 16] = 0xA4  // sub 2, j=0: lo=4 -> 4*0.75=3.0, hi=10 -> -2*0.75=-1.5
    nvBlk[4 + 24] = 0x77  // sub 3, j=0: d=0 -> 0.0
    var nvOut = [Float](repeating: 0, count: 64)
    try nvBlk.withUnsafeBytes { raw in
      try nvOut.withUnsafeMutableBufferPointer { dst in
        try GGMLDequantizer.dequantizeRow(
          bytes: raw, elementCount: 64, format: .ggmlNVFP4, into: dst.baseAddress!)
      }
    }
    #expect(nvOut[0] == 1.5)
    #expect(nvOut[8] == 6.0)
    #expect(nvOut[16] == 6.0)
    #expect(nvOut[24] == -12.0)
    #expect(nvOut[32] == 3.0)
    #expect(nvOut[40] == -1.5)
    #expect(nvOut[48] == 0.0)
    #expect(nvOut[56] == 0.0)
  }

  @Test("FastCPUQuantGEMM（Swift SIMD8 & C AVX2 Q8_K MoE）が MXFP4 / NVFP4 で参照実装と一致する")
  func cpuAndAVX2FP4Parity() throws {
    let inDim = 512
    let outDim = 256
    let rows = 5
    let xData: [Float] = (0..<(rows * inDim)).map { i in
      sin(Float(i) * 0.031) * 0.5 + cos(Float(i) * 0.017) * 0.25
    }
    for format in [QuantFormat.ggmlMXFP4, .ggmlNVFP4] {
      let rowBytes = try format.byteCount(forElementCount: inDim)
      let rawW = try makeDeterministicFP4Bytes(
        outFeatures: outDim, inFeatures: inDim, format: format, seed: 77)

      var refOut = [Float](repeating: 0, count: rows * outDim)
      var deqRow = [Float](repeating: 0, count: inDim)
      try rawW.withUnsafeBytes { rawBuf in
        for o in 0..<outDim {
          let slice = UnsafeRawBufferPointer(
            rebasing: rawBuf[(o * rowBytes)..<((o + 1) * rowBytes)])
          try deqRow.withUnsafeMutableBufferPointer { dst in
            try GGMLDequantizer.dequantizeRow(
              bytes: slice, elementCount: inDim, format: format, into: dst.baseAddress!)
          }
          for r in 0..<rows {
            var sum: Float = 0
            for k in 0..<inDim { sum += xData[r * inDim + k] * deqRow[k] }
            refOut[r * outDim + o] = sum
          }
        }
      }

      var simdOut = [Float](repeating: 0, count: rows * outDim)
      let ok = xData.withUnsafeBufferPointer { xPtr in
        rawW.withUnsafeBufferPointer { wPtr in
          simdOut.withUnsafeMutableBufferPointer { yPtr in
            FastCPUQuantGEMM.matmul(
              x: xPtr.baseAddress!, rows: rows, inFeatures: inDim,
              weights: wPtr.baseAddress!, outFeatures: outDim,
              format: format, rowWeightBytes: rowBytes, output: yPtr.baseAddress!)
          }
        }
      }
      #expect(ok)
      #expect(maxRelErrFP4(simdOut, refOut) < 1e-4)

      // AVX2 MoE 経路（format_id 18 / 19）
      let downRowBytes = try format.byteCount(forElementCount: outDim)
      let upW = try makeDeterministicFP4Bytes(
        outFeatures: outDim, inFeatures: inDim, format: format, seed: 78)
      let downW = try makeDeterministicFP4Bytes(
        outFeatures: inDim, inFeatures: outDim, format: format, seed: 79)
      var moeOut = [Float](repeating: 0, count: rows * inDim)
      let moeOk = rawW.withUnsafeBufferPointer { gPtr in
        upW.withUnsafeBufferPointer { uPtr in
          downW.withUnsafeBufferPointer { dPtr in
            let job = FastCPUQuantGEMM.ExpertJob(
              gatePtr: gPtr.baseAddress!, upPtr: uPtr.baseAddress!, downPtr: dPtr.baseAddress!,
              gateFormat: format, upFormat: format, downFormat: format,
              gateRowBytes: rowBytes, upRowBytes: rowBytes, downRowBytes: downRowBytes,
              tokenIndices: Array(0..<rows), tokenWeights: [Float](repeating: 0.6, count: rows)
            )
            return FastCPUQuantGEMM.runMoEExpertsBatch(
              jobs: [job], hiddenStates: xData, seqLen: rows,
              hiddenSize: inDim, moeIntermediateSize: outDim, accum: &moeOut)
          }
        }
      }
      #expect(moeOk)

      var gRef = [Float](repeating: 0, count: rows * outDim)
      var uRef = [Float](repeating: 0, count: rows * outDim)
      _ = xData.withUnsafeBufferPointer { xPtr in
        rawW.withUnsafeBufferPointer { wPtr in
          gRef.withUnsafeMutableBufferPointer { yPtr in
            FastCPUQuantGEMM.matmul(
              x: xPtr.baseAddress!, rows: rows, inFeatures: inDim,
              weights: wPtr.baseAddress!, outFeatures: outDim,
              format: format, rowWeightBytes: rowBytes, output: yPtr.baseAddress!)
          }
        }
      }
      _ = xData.withUnsafeBufferPointer { xPtr in
        upW.withUnsafeBufferPointer { wPtr in
          uRef.withUnsafeMutableBufferPointer { yPtr in
            FastCPUQuantGEMM.matmul(
              x: xPtr.baseAddress!, rows: rows, inFeatures: inDim,
              weights: wPtr.baseAddress!, outFeatures: outDim,
              format: format, rowWeightBytes: rowBytes, output: yPtr.baseAddress!)
          }
        }
      }
      let actRef = zip(gRef, uRef).map { ($0 / (1.0 + expf(-$0))) * $1 }
      var dRef = [Float](repeating: 0, count: rows * inDim)
      _ = actRef.withUnsafeBufferPointer { aPtr in
        downW.withUnsafeBufferPointer { wPtr in
          dRef.withUnsafeMutableBufferPointer { yPtr in
            FastCPUQuantGEMM.matmul(
              x: aPtr.baseAddress!, rows: rows, inFeatures: outDim,
              weights: wPtr.baseAddress!, outFeatures: inDim,
              format: format, rowWeightBytes: downRowBytes, output: yPtr.baseAddress!)
          }
        }
      }
      let moeErr = maxRelErrFP4(moeOut, dRef.map { $0 * 0.6 })
      #expect(moeErr < 3e-2, "AVX2 FP4 MoE format=\(format.displayName) relErr=\(moeErr)")
    }
  }

  @Test("VulkanKernelDispatcher が MXFP4 / NVFP4 で Baseline と 64x64 / 64x32 CoopMat を適切に選択する")
  func dispatcherFP4Selection() throws {
    let caps = DeviceCapabilities(
      deviceName: "NVIDIA GeForce RTX 5060 Ti",
      vramBytes: 16 * 1024 * 1024 * 1024,
      maxKernelTier: .nativeFP4,
      subgroupSize: 32,
      supportsFloat16: true,
      supportsBFloat16: true,
      supportsCooperativeMatrix: true,
      supportsFloat8: true,
      supportsFloat4: true
    )
    let disp = VulkanKernelDispatcher(capabilities: caps, cooperativeMatrixTile16Enabled: true)
    #expect(disp.supportsNativeFP4Path)
    // Decode (rows=1) -> Baseline (dp4a は VulkanBackend 側で選択)
    #expect(
      try disp.selectLinearKernel(
        rows: 1, outFeatures: 2048, inFeatures: 2048, format: .ggmlMXFP4, byteOffset: 0)
        == .baselineMXFP4)
    #expect(
      try disp.selectLinearKernel(
        rows: 1, outFeatures: 2048, inFeatures: 2048, format: .ggmlNVFP4, byteOffset: 0)
        == .baselineNVFP4)
    // Prefill 小タイル (<64 WG) -> 64x32 CoopMat
    #expect(
      try disp.selectLinearKernel(
        rows: 32, outFeatures: 256, inFeatures: 512, format: .ggmlMXFP4, byteOffset: 0)
        == .cooperativeMatrixMXFP4Tile64x32)
    #expect(
      try disp.selectLinearKernel(
        rows: 32, outFeatures: 256, inFeatures: 512, format: .ggmlNVFP4, byteOffset: 0)
        == .cooperativeMatrixNVFP4Tile64x32)
    // Prefill 大タイル (>=64 WG) -> 64x64 CoopMat
    #expect(
      try disp.selectLinearKernel(
        rows: 256, outFeatures: 2048, inFeatures: 2048, format: .ggmlMXFP4, byteOffset: 0)
        == .cooperativeMatrixMXFP4)
    #expect(
      try disp.selectLinearKernel(
        rows: 256, outFeatures: 2048, inFeatures: 2048, format: .ggmlNVFP4, byteOffset: 0)
        == .cooperativeMatrixNVFP4)
  }

  #if canImport(CVulkan)
    @Test(
      "実機 Vulkan デバイスで MXFP4 / NVFP4 の Baseline・dp4a・CoopMat 64x32/64x64・Indirect MoE が CPU と一致し、Blackwell で nativeFP4 判定される",
      .enabled(if: isPhase19FP4VulkanEnabled())
    )
    func vulkanFP4AllPathsAndBlackwellDetection() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      // RTX 5000 (Blackwell) 等で VK_EXT_shader_ocp_microscaling_types がある場合は nativeFP4 が有効化される。
      if gpu.device.deviceInfo.supportedExtensions.contains("VK_EXT_shader_ocp_microscaling_types")
      {
        #expect(gpu.capabilities.supportsFloat4)
        #expect(gpu.capabilities.maxKernelTier == .nativeFP4)
        #expect(gpu.dispatcher.supportsNativeFP4Path)
      }

      let inDim = 512
      let step: Float = 1.0 / 65536.0
      func makeInput(rows: Int, mul: Int) -> [Float] {
        (0..<(rows * inDim)).map { idx in
          let lane = idx & 31
          let q = lane == 0 ? 127 : ((idx * mul) % 255) - 127
          return Float(q) * step
        }
      }

      let formats: [QuantFormat] = [.ggmlMXFP4, .ggmlNVFP4]
      for format in formats {
        // 1. Baseline (outDim=32, leadPad=1 非4B境界), dp4a (outDim=512, rows=1),
        //    CoopMat 64x32 (outDim=128, rows=32), CoopMat 64x64 (outDim=512, rows=512 は重いので 256x1024? -> 64x64: rows=256, outDim=1024 -> 4*16=64 WG!)
        let cases: [(rows: Int, outDim: Int, leadPad: Int)] = [
          (1, 32, 1),
          (5, 32, 3),
          (1, 512, 0),
          (32, 128, 1),
          (256, 1024, 0),
        ]
        for c in cases {
          let xData = makeInput(rows: c.rows, mul: 17 + c.rows)
          let rawW = try makeDeterministicFP4Bytes(
            outFeatures: c.outDim, inFeatures: inDim, format: format, seed: c.outDim + c.rows)
          let padded = [UInt8](repeating: 0, count: c.leadPad) + rawW
          let cX = try cpu.uploadFloat32(xData, shape: TensorShape([c.rows, inDim]))
          let gX = try gpu.uploadFloat32(xData, shape: TensorShape([c.rows, inDim]))
          let cWBuf = try cpu.allocate(bytes: padded.count, usage: .weights)
          let gWBuf = try gpu.allocate(bytes: padded.count, usage: .weights)
          let cY = try cpu.allocateTensor(shape: TensorShape([c.rows, c.outDim]))
          let gY = try gpu.allocateTensor(shape: TensorShape([c.rows, c.outDim]))
          defer {
            cpu.release(cX.buffer)
            gpu.release(gX.buffer)
            cpu.release(cWBuf)
            gpu.release(gWBuf)
            cpu.release(cY.buffer)
            gpu.release(gY.buffer)
          }
          try padded.withUnsafeBytes {
            try cpu.upload($0, to: cWBuf, offset: 0)
            try gpu.upload($0, to: gWBuf, offset: 0)
          }
          let cW = try MatrixWeightView(
            buffer: cWBuf, outFeatures: c.outDim, inFeatures: inDim,
            quantFormat: format, byteOffset: c.leadPad)
          let gW = try MatrixWeightView(
            buffer: gWBuf, outFeatures: c.outDim, inFeatures: inDim,
            quantFormat: format, byteOffset: c.leadPad)

          try cpu.linear(input: cX, weight: cW, output: cY)
          try gpu.linear(input: gX, weight: gW, output: gY)
          let ref = try cpu.downloadFloat32(cY)
          let got = try gpu.downloadFloat32(gY)
          let relErr = maxRelErrFP4(got, ref)
          #expect(
            relErr < 3e-3,
            "Vulkan FP4 format=\(format.displayName) rows=\(c.rows) outDim=\(c.outDim) pad=\(c.leadPad) relErr=\(relErr)"
          )
        }

        // 2. Indirect MoE (Gate/Up SiLU + Down, seqLen=1 & 4)
        let hiddenDim = 256
        let interDim = 512
        let numExperts = 4
        let topK = 2
        let gateSliceBytes = try TensorShape([interDim, hiddenDim]).byteCount(quantFormat: format)
        let downSliceBytes = try TensorShape([hiddenDim, interDim]).byteCount(quantFormat: format)
        var gateAll: [UInt8] = []
        var upAll: [UInt8] = []
        var downAll: [UInt8] = []
        for e in 0..<numExperts {
          gateAll += try makeDeterministicFP4Bytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 500 + e)
          upAll += try makeDeterministicFP4Bytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 600 + e)
          downAll += try makeDeterministicFP4Bytes(
            outFeatures: hiddenDim, inFeatures: interDim, format: format, seed: 700 + e)
        }
        let gGBuf = try gpu.allocate(bytes: gateAll.count, usage: .weights)
        let gUBuf = try gpu.allocate(bytes: upAll.count, usage: .weights)
        let gDBuf = try gpu.allocate(bytes: downAll.count, usage: .weights)
        let cGBuf = try cpu.allocate(bytes: gateAll.count, usage: .weights)
        let cUBuf = try cpu.allocate(bytes: upAll.count, usage: .weights)
        let cDBuf = try cpu.allocate(bytes: downAll.count, usage: .weights)
        defer {
          gpu.release(gGBuf)
          gpu.release(gUBuf)
          gpu.release(gDBuf)
          cpu.release(cGBuf)
          cpu.release(cUBuf)
          cpu.release(cDBuf)
        }
        try gateAll.withUnsafeBytes {
          try gpu.upload($0, to: gGBuf, offset: 0)
          try cpu.upload($0, to: cGBuf, offset: 0)
        }
        try upAll.withUnsafeBytes {
          try gpu.upload($0, to: gUBuf, offset: 0)
          try cpu.upload($0, to: cUBuf, offset: 0)
        }
        try downAll.withUnsafeBytes {
          try gpu.upload($0, to: gDBuf, offset: 0)
          try cpu.upload($0, to: cDBuf, offset: 0)
        }
        let gGateMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map {
              try MatrixWeightView(
                buffer: gGBuf, outFeatures: interDim, inFeatures: hiddenDim,
                quantFormat: format, byteOffset: $0 * gateSliceBytes)
            }))
        let gUpMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map {
              try MatrixWeightView(
                buffer: gUBuf, outFeatures: interDim, inFeatures: hiddenDim,
                quantFormat: format, byteOffset: $0 * gateSliceBytes)
            }))
        let gDownMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map {
              try MatrixWeightView(
                buffer: gDBuf, outFeatures: hiddenDim, inFeatures: interDim,
                quantFormat: format, byteOffset: $0 * downSliceBytes)
            }))
        let cGateViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cGBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let cUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cUBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let cDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cDBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: format, byteOffset: $0 * downSliceBytes)
        }

        for seqLen in [1, 4] {
          let xData: [Float] = (0..<(seqLen * hiddenDim)).map { sin(Float($0) * 0.037) * 0.4 }
          var logits: [Float] = []
          for t in 0..<seqLen {
            logits += [
              Float((t + 1) % 4) * 0.3, Float((t + 2) % 4) * 0.5,
              Float((t + 3) % 4) * 0.2, Float(t % 4) * 0.6,
            ]
          }
          let gX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, hiddenDim]))
          let gLogits = try gpu.uploadFloat32(logits, shape: TensorShape([seqLen, numExperts]))
          let topkBuf = try gpu.allocate(bytes: seqLen * topK * 8, usage: .storage)
          let gAct = try gpu.allocateTensor(shape: TensorShape([seqLen * topK, interDim]))
          let gOut = try gpu.allocateTensor(shape: TensorShape([seqLen * topK, hiddenDim]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gLogits.buffer)
            gpu.release(topkBuf)
            gpu.release(gAct.buffer)
            gpu.release(gOut.buffer)
          }
          try gpu.moeRouterTopKDevice(
            logits: gLogits, topK: topK, normalizeWeights: true, outPacked: topkBuf)
          try gpu.linearIndirectGateUpSiLU(
            input: gX, gate: gGateMat, up: gUpMat, topkPacked: topkBuf, topK: topK, output: gAct)
          try gpu.linearIndirectExperts(
            input: gAct, perSlotInput: true, matrix: gDownMat, topkPacked: topkBuf,
            topK: topK, output: gOut)
          let gotSlots = try gpu.downloadFloat32(gOut)

          var refSlots = [Float](repeating: 0, count: seqLen * topK * hiddenDim)
          for t in 0..<seqLen {
            let cX = try cpu.uploadFloat32(
              Array(xData[(t * hiddenDim)..<((t + 1) * hiddenDim)]),
              shape: TensorShape([1, hiddenDim]))
            defer { cpu.release(cX.buffer) }
            let rowLogits = Array(logits[(t * numExperts)..<((t + 1) * numExperts)])
            let maxL = rowLogits.max() ?? 0
            let exps = rowLogits.map { expf($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let ranked = exps.map { $0 / sumE }.enumerated().sorted { $0.element > $1.element }
              .prefix(topK)
            for (kIdx, item) in ranked.enumerated() {
              let e = item.offset
              let cG = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
              let cU = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
              let cD = try cpu.allocateTensor(shape: TensorShape([1, hiddenDim]))
              defer {
                cpu.release(cG.buffer)
                cpu.release(cU.buffer)
                cpu.release(cD.buffer)
              }
              try cpu.linear(input: cX, weight: cGateViews[e], output: cG)
              try cpu.linear(input: cX, weight: cUpViews[e], output: cU)
              let gF = try cpu.downloadFloat32(cG)
              let uF = try cpu.downloadFloat32(cU)
              let actF = zip(gF, uF).map { ($0 / (1.0 + expf(-$0))) * $1 }
              let cAct = try cpu.uploadFloat32(actF, shape: TensorShape([1, interDim]))
              defer { cpu.release(cAct.buffer) }
              try cpu.linear(input: cAct, weight: cDownViews[e], output: cD)
              let dF = try cpu.downloadFloat32(cD)
              let slotOff = (t * topK + kIdx) * hiddenDim
              for d in 0..<hiddenDim { refSlots[slotOff + d] = dF[d] }
            }
          }
          let relErr = maxRelErrFP4(gotSlots, refSlots)
          #expect(
            relErr < 2e-2,
            "Vulkan FP4 Indirect MoE format=\(format.displayName) seqLen=\(seqLen) relErr=\(relErr)"
          )
        }
      }
    }
  #endif
}
