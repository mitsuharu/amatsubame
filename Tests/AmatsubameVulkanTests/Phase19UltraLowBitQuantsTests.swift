import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import AmatsubameWeights
import CAmatsubameSIMD
import Foundation
import Testing

private func isPhase19ULVulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicUltraLowBytes(
  outFeatures: Int,
  inFeatures: Int,
  format: QuantFormat,
  seed: Int
) throws -> [UInt8] {
  let rowBytes = try format.byteCount(forElementCount: inFeatures)
  let blocksPerRow = inFeatures / 256
  let blockBytes = format.bytesPerBlock
  var bytes = [UInt8](repeating: 0, count: outFeatures * rowBytes)
  var state: UInt64 = UInt64(bitPattern: Int64(seed &* 0x9E37_79B9)) ^ 0xA55A_5AA5_1357_2468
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
      switch format {
      case .ggmlQ8K:
        let dVal: Float = 0.0078125 + Float((r + b + seed) % 7) * 0.001953125
        let bits = dVal.bitPattern
        bytes[base + 0] = UInt8(bits & 0xFF)
        bytes[base + 1] = UInt8((bits >> 8) & 0xFF)
        bytes[base + 2] = UInt8((bits >> 16) & 0xFF)
        bytes[base + 3] = UInt8((bits >> 24) & 0xFF)
      case .ggmlIQ1S:
        let dVal: Float = 0.015625 + Float((r + b + seed) % 7) * 0.00390625
        let dBits = Float16Bits(dVal).bitPattern
        bytes[base + 0] = UInt8(dBits & 0xFF)
        bytes[base + 1] = UInt8(dBits >> 8)
      case .ggmlIQ1M:
        let dVal: Float = 0.015625 + Float((r + b + seed) % 7) * 0.00390625
        let dBits = Float16Bits(dVal).bitPattern
        // scales[0..7] の上位 4 bit ずつに FP16 scaleBits を分割格納する。
        let nib0 = UInt16(dBits & 0x000F)
        let nib1 = UInt16((dBits >> 4) & 0x000F)
        let nib2 = UInt16((dBits >> 8) & 0x000F)
        let nib3 = UInt16((dBits >> 12) & 0x000F)
        let nibs: [UInt16] = [nib0, nib1, nib2, nib3]
        for sIdx in 0..<4 {
          let off = base + 48 + sIdx * 2
          let lo12 = (UInt16(bytes[off]) | (UInt16(bytes[off + 1]) << 8)) & 0x0FFF
          let packed = lo12 | (nibs[sIdx] << 12)
          bytes[off] = UInt8(packed & 0xFF)
          bytes[off + 1] = UInt8(packed >> 8)
        }
      case .ggmlTQ10:
        let dVal: Float = 0.03125 + Float((r + b + seed) % 7) * 0.0078125
        let dBits = Float16Bits(dVal).bitPattern
        bytes[base + 52] = UInt8(dBits & 0xFF)
        bytes[base + 53] = UInt8(dBits >> 8)
      case .ggmlTQ20:
        let dVal: Float = 0.03125 + Float((r + b + seed) % 7) * 0.0078125
        let dBits = Float16Bits(dVal).bitPattern
        bytes[base + 64] = UInt8(dBits & 0xFF)
        bytes[base + 65] = UInt8(dBits >> 8)
      default:
        break
      }
    }
  }
  return bytes
}

private func maxRelErrUL(_ actual: [Float], _ expected: [Float]) -> Float {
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

@Suite("Phase 19-2 Ultra-Low-Bit (IQ1_S/IQ1_M/TQ1_0/TQ2_0) & Q8_K Quantization Tests")
struct Phase19UltraLowBitQuantsTests {
  @Test("GGUFFile の型コードとブロックサイズが Q8_K / IQ1_* / TQ* 全 5 形式で公式仕様と一致する")
  func ggufTypeCodesAndBlockSizes() throws {
    let expected: [(QuantFormat, UInt32, Int)] = [
      (.ggmlQ8K, 15, 292),
      (.ggmlIQ1S, 19, 50),
      (.ggmlIQ1M, 29, 56),
      (.ggmlTQ10, 34, 54),
      (.ggmlTQ20, 35, 66),
    ]
    for (fmt, code, bytes) in expected {
      #expect(fmt.elementsPerBlock == 256)
      #expect(fmt.bytesPerBlock == bytes)
      #expect(try GGUFFile.ggmlTypeCode(for: fmt) == code)
      #expect(try GGUFFile.mapGGMLType(code, tensorName: fmt.displayName) == fmt)
    }
    // GPU 共有 LUT バッファ長が iq1s_grid (4096 u32) 拡張込みで 8448 u32 であることも確認。
    #expect(amatsubame_iq_grid_packed_u32_count() == 8448)
  }

  @Test("GGMLDequantizer の 5 形式デクォンタイズが公式ビットレイアウト数式と完全一致する")
  func exactDequantizerFormulas() throws {
    // 1. Q8_K: y[j] = d * int8(qs[j])
    do {
      var blk = [UInt8](repeating: 0, count: 292)
      let d: Float = 0.25
      let dBits = d.bitPattern
      blk[0] = UInt8(dBits & 0xFF)
      blk[1] = UInt8((dBits >> 8) & 0xFF)
      blk[2] = UInt8((dBits >> 16) & 0xFF)
      blk[3] = UInt8((dBits >> 24) & 0xFF)
      for j in 0..<256 {
        let q = Int8(((j * 7) % 255) - 127)
        blk[4 + j] = UInt8(bitPattern: q)
      }
      var out = [Float](repeating: 0, count: 256)
      try blk.withUnsafeBytes { raw in
        try out.withUnsafeMutableBufferPointer { dst in
          try GGMLDequantizer.dequantizeRow(
            bytes: raw, elementCount: 256, format: .ggmlQ8K, into: dst.baseAddress!)
        }
      }
      for j in 0..<256 {
        let expected = d * Float(Int8(((j * 7) % 255) - 127))
        #expect(abs(out[j] - expected) < 1e-6)
      }
    }

    // 2. IQ1_S: dl = d * (2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125 : 0.125
    do {
      var blk = [UInt8](repeating: 0, count: 50)
      let d: Float = 0.5
      let dBits = Float16Bits(d).bitPattern
      blk[0] = UInt8(dBits & 0xFF)
      blk[1] = UInt8(dBits >> 8)
      blk[2] = 0x3A  // qs[0]
      let qh0: UInt16 = 0x8000 | (3 << 12) | 5  // delta=-0.125, ls=3 -> dl=3.5, l=0 high bits=5
      blk[34] = UInt8(qh0 & 0xFF)
      blk[35] = UInt8(qh0 >> 8)
      var out = [Float](repeating: 0, count: 256)
      try blk.withUnsafeBytes { raw in
        try out.withUnsafeMutableBufferPointer { dst in
          try GGMLDequantizer.dequantizeRow(
            bytes: raw, elementCount: 256, format: .ggmlIQ1S, into: dst.baseAddress!)
        }
      }
      let grid = amatsubame_iq1s_grid_ptr()!
      let g64 = grid[Int(0x3A) | (5 << 8)]
      for j in 0..<8 {
        let q = Int8(bitPattern: UInt8(truncatingIfNeeded: g64 >> (j * 8)))
        let expected = Float(3.5) * (Float(q) - 0.125)
        #expect(abs(out[j] - expected) < 1e-5)
      }
    }

    // 3. IQ1_M: 4 words top nibbles -> FP16 d, dl1/dl2, qh delta bit 3/7
    do {
      var blk = [UInt8](repeating: 0, count: 56)
      let d: Float = 0.25
      let dBits = Float16Bits(d).bitPattern
      let sc0: UInt16 = ((dBits & 0x000F) << 12) | (2 << 0) | (5 << 3)  // ib=0: dl1=5d, dl2=11d
      let sc1: UInt16 = ((dBits >> 4) & 0x000F) << 12
      let sc2: UInt16 = ((dBits >> 8) & 0x000F) << 12
      let sc3: UInt16 = ((dBits >> 12) & 0x000F) << 12
      let scs: [UInt16] = [sc0, sc1, sc2, sc3]
      for i in 0..<4 {
        blk[48 + i * 2] = UInt8(scs[i] & 0xFF)
        blk[48 + i * 2 + 1] = UInt8(scs[i] >> 8)
      }
      blk[0] = 0x11  // l=0
      blk[2] = 0x22  // l=2
      blk[32] = 0x08 | 0x03  // l=0: idx_hi=3, delta=-0.125
      blk[33] = 0x04  // l=2: idx_hi=4, delta=+0.125
      var out = [Float](repeating: 0, count: 256)
      try blk.withUnsafeBytes { raw in
        try out.withUnsafeMutableBufferPointer { dst in
          try GGMLDequantizer.dequantizeRow(
            bytes: raw, elementCount: 256, format: .ggmlIQ1M, into: dst.baseAddress!)
        }
      }
      let grid = amatsubame_iq1s_grid_ptr()!
      let g0 = grid[0x11 | (3 << 8)]
      let g2 = grid[0x22 | (4 << 8)]
      for j in 0..<8 {
        let q0 = Int8(bitPattern: UInt8(truncatingIfNeeded: g0 >> (j * 8)))
        let q2 = Int8(bitPattern: UInt8(truncatingIfNeeded: g2 >> (j * 8)))
        #expect(abs(out[j] - Float(5.0 * d) * (Float(q0) - 0.125)) < 1e-5)
        #expect(abs(out[16 + j] - Float(11.0 * d) * (Float(q2) + 0.125)) < 1e-5)
      }
    }

    // 4. TQ1_0: qs[0]=0 -> -d, qs[1]=242 -> (242*pow3[n] & 0xFF)*3>>8 - 1
    do {
      var blk = [UInt8](repeating: 0, count: 54)
      blk[0] = 0
      blk[1] = 242  // all 2s in base-3 (242 = 3^5 - 1) -> xi=2 -> +1
      let d: Float = 0.5
      let dBits = Float16Bits(d).bitPattern
      blk[52] = UInt8(dBits & 0xFF)
      blk[53] = UInt8(dBits >> 8)
      var out = [Float](repeating: 0, count: 256)
      try blk.withUnsafeBytes { raw in
        try out.withUnsafeMutableBufferPointer { dst in
          try GGMLDequantizer.dequantizeRow(
            bytes: raw, elementCount: 256, format: .ggmlTQ10, into: dst.baseAddress!)
        }
      }
      let pow3: [UInt8] = [1, 3, 9, 27, 81]
      for n in 0..<5 {
        #expect(abs(out[n * 32 + 0] - (-d)) < 1e-6)
        let q = UInt8(242) &* pow3[n]
        let xi = (UInt16(q) * 3) >> 8
        let expected = Float(Int(xi) - 1) * d
        #expect(abs(out[n * 32 + 1] - expected) < 1e-6)
      }
    }

    // 5. TQ2_0: qs[0] = 0b11_10_01_00 -> l=0:-d, l=1:0, l=2:+d, l=3:+2d
    do {
      var blk = [UInt8](repeating: 0, count: 66)
      blk[0] = 0b11_10_01_00
      let d: Float = 0.75
      let dBits = Float16Bits(d).bitPattern
      blk[64] = UInt8(dBits & 0xFF)
      blk[65] = UInt8(dBits >> 8)
      var out = [Float](repeating: 0, count: 256)
      try blk.withUnsafeBytes { raw in
        try out.withUnsafeMutableBufferPointer { dst in
          try GGMLDequantizer.dequantizeRow(
            bytes: raw, elementCount: 256, format: .ggmlTQ20, into: dst.baseAddress!)
        }
      }
      #expect(abs(out[0] - (-d)) < 1e-6)
      #expect(abs(out[32] - 0.0) < 1e-6)
      #expect(abs(out[64] - d) < 1e-6)
      #expect(abs(out[96] - (2.0 * d)) < 1e-6)
    }
  }

  @Test("FastCPUQuantGEMM（Swift SIMD8 & C AVX2 Q8_K MoE）が GGMLDequantizer 参照実装と一致する")
  func cpuFastGEMMAndAVX2Parity() throws {
    let inDim = 512
    let outDim = 256
    let rows = 5
    let xData: [Float] = (0..<(rows * inDim)).map { i in
      sin(Float(i) * 0.037) * 0.5 + cos(Float(i) * 0.013) * 0.25
    }
    let formats: [QuantFormat] = [.ggmlQ8K, .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20]

    for format in formats {
      let rowBytes = try format.byteCount(forElementCount: inDim)
      let rawW = try makeDeterministicUltraLowBytes(
        outFeatures: outDim, inFeatures: inDim, format: format, seed: 42)

      // 1. 純 GGMLDequantizer 参照出力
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
            for k in 0..<inDim {
              sum += xData[r * inDim + k] * deqRow[k]
            }
            refOut[r * outDim + o] = sum
          }
        }
      }

      // 2. FastCPUQuantGEMM.matmul (Swift SIMD8)
      var simdOut = [Float](repeating: 0, count: rows * outDim)
      let ok = xData.withUnsafeBufferPointer { xPtr in
        rawW.withUnsafeBufferPointer { wPtr in
          simdOut.withUnsafeMutableBufferPointer { yPtr in
            FastCPUQuantGEMM.matmul(
              x: xPtr.baseAddress!, rows: rows, inFeatures: inDim,
              weights: wPtr.baseAddress!, outFeatures: outDim,
              format: format, rowWeightBytes: rowBytes, output: yPtr.baseAddress!
            )
          }
        }
      }
      #expect(ok)
      let simdErr = maxRelErrUL(simdOut, refOut)
      #expect(simdErr < 1e-4, "Swift SIMD8 format=\(format.displayName) relErr=\(simdErr)")

      // 3. FastCPUQuantGEMM.runMoEExpertsBatch (AVX2 Q8_K 整数内積経路含む)
      let downRowBytes = try format.byteCount(forElementCount: outDim)
      let gateW = rawW
      let upW = try makeDeterministicUltraLowBytes(
        outFeatures: outDim, inFeatures: inDim, format: format, seed: 43)
      let downW = try makeDeterministicUltraLowBytes(
        outFeatures: inDim, inFeatures: outDim, format: format, seed: 44)
      let tokIndices = Array(0..<rows)
      let tokWeights = [Float](repeating: 0.75, count: rows)
      var moeOut = [Float](repeating: 0, count: rows * inDim)
      let moeOk = gateW.withUnsafeBufferPointer { gPtr in
        upW.withUnsafeBufferPointer { uPtr in
          downW.withUnsafeBufferPointer { dPtr in
            let job = FastCPUQuantGEMM.ExpertJob(
              gatePtr: gPtr.baseAddress!, upPtr: uPtr.baseAddress!, downPtr: dPtr.baseAddress!,
              gateFormat: format, upFormat: format, downFormat: format,
              gateRowBytes: rowBytes, upRowBytes: rowBytes, downRowBytes: downRowBytes,
              tokenIndices: tokIndices, tokenWeights: tokWeights
            )
            return FastCPUQuantGEMM.runMoEExpertsBatch(
              jobs: [job], hiddenStates: xData, seqLen: rows,
              hiddenSize: inDim, moeIntermediateSize: outDim, accum: &moeOut
            )
          }
        }
      }
      #expect(moeOk)

      // 参照 MoE（matmul 経由）
      var gRef = [Float](repeating: 0, count: rows * outDim)
      var uRef = [Float](repeating: 0, count: rows * outDim)
      _ = xData.withUnsafeBufferPointer { xPtr in
        gateW.withUnsafeBufferPointer { wPtr in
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
      let scaledRef = dRef.map { $0 * 0.75 }
      let moeErr = maxRelErrUL(moeOut, scaledRef)
      // 2 段の Q8_K 入力量子化（Gate/Up + Down）の丸め誤差を含めて 3% 未満で一致することを確認。
      #expect(moeErr < 3e-2, "AVX2 MoE format=\(format.displayName) relErr=\(moeErr)")
    }
  }

  #if canImport(CVulkan)
    @Test(
      "Q8_K / IQ1_S / IQ1_M / TQ1_0 / TQ2_0 の Vulkan Baseline & dp4a Linear（非4B境界含む）が CPU と一致する",
      .enabled(if: isPhase19ULVulkanEnabled())
    )
    func vulkanDenseBaselineAndDp4aParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let inDim = 512
      let step: Float = 1.0 / 65536.0
      let x1Data: [Float] = (0..<inDim).map { idx in
        let lane = idx & 31
        let q = lane == 0 ? 127 : ((idx * 19) % 255) - 127
        return Float(q) * step
      }
      let x5Data: [Float] = (0..<(5 * inDim)).map { idx in
        let lane = idx & 31
        let q = lane == 0 ? 127 : ((idx * 29) % 255) - 127
        return Float(q) * step
      }

      let cpuX1 = try cpu.uploadFloat32(x1Data, shape: TensorShape([1, inDim]))
      let cpuX5 = try cpu.uploadFloat32(x5Data, shape: TensorShape([5, inDim]))
      let gpuX1 = try gpu.uploadFloat32(x1Data, shape: TensorShape([1, inDim]))
      let gpuX5 = try gpu.uploadFloat32(x5Data, shape: TensorShape([5, inDim]))
      defer {
        cpu.release(cpuX1.buffer)
        cpu.release(cpuX5.buffer)
        gpu.release(gpuX1.buffer)
        gpu.release(gpuX5.buffer)
      }

      let formats: [QuantFormat] = [.ggmlQ8K, .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20]
      for format in formats {
        // outDim=32 -> Baseline 経路（非 4B オフセット含む）、outDim=512 -> dp4a 経路
        for outDim in [32, 512] {
          let leadPad = (outDim == 32) ? 2 : 0
          let rawWeights = try makeDeterministicUltraLowBytes(
            outFeatures: outDim, inFeatures: inDim, format: format, seed: outDim + 13)
          let padded = [UInt8](repeating: 0, count: leadPad) + rawWeights
          let cpuWBuf = try cpu.allocate(bytes: padded.count, usage: .weights)
          let gpuWBuf = try gpu.allocate(bytes: padded.count, usage: .weights)
          defer {
            cpu.release(cpuWBuf)
            gpu.release(gpuWBuf)
          }
          try padded.withUnsafeBytes {
            try cpu.upload($0, to: cpuWBuf, offset: 0)
            try gpu.upload($0, to: gpuWBuf, offset: 0)
          }
          let cpuW = try MatrixWeightView(
            buffer: cpuWBuf, outFeatures: outDim, inFeatures: inDim,
            quantFormat: format, byteOffset: leadPad)
          let gpuW = try MatrixWeightView(
            buffer: gpuWBuf, outFeatures: outDim, inFeatures: inDim,
            quantFormat: format, byteOffset: leadPad)

          for (rows, cX, gX) in [(1, cpuX1, gpuX1), (5, cpuX5, gpuX5)] {
            let cY = try cpu.allocateTensor(shape: TensorShape([rows, outDim]))
            let gY = try gpu.allocateTensor(shape: TensorShape([rows, outDim]))
            defer {
              cpu.release(cY.buffer)
              gpu.release(gY.buffer)
            }
            try cpu.linear(input: cX, weight: cpuW, output: cY)
            try gpu.linear(input: gX, weight: gpuW, output: gY)
            let ref = try cpu.downloadFloat32(cY)
            let got = try gpu.downloadFloat32(gY)
            let relErr = maxRelErrUL(got, ref)
            #expect(
              relErr < 2e-3,
              "Vulkan linear format=\(format.displayName) outDim=\(outDim) rows=\(rows) relErr=\(relErr)"
            )
          }
        }
      }
    }

    @Test(
      "Q8_K / IQ1_S / IQ1_M / TQ1_0 / TQ2_0 の Indirect MoE（Decode & Prefill）が CPU 参照と一致する",
      .enabled(if: isPhase19ULVulkanEnabled())
    )
    func vulkanIndirectMoEParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let hiddenDim = 256
      let interDim = 512
      let numExperts = 4
      let topK = 2
      let formats: [QuantFormat] = [.ggmlQ8K, .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20]

      for format in formats {
        let gateSliceBytes = try TensorShape([interDim, hiddenDim]).byteCount(quantFormat: format)
        let downSliceBytes = try TensorShape([hiddenDim, interDim]).byteCount(quantFormat: format)
        var gateAll: [UInt8] = []
        var upAll: [UInt8] = []
        var downAll: [UInt8] = []
        for e in 0..<numExperts {
          gateAll += try makeDeterministicUltraLowBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 100 + e)
          upAll += try makeDeterministicUltraLowBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 200 + e)
          downAll += try makeDeterministicUltraLowBytes(
            outFeatures: hiddenDim, inFeatures: interDim, format: format, seed: 300 + e)
        }

        let gGateBuf = try gpu.allocate(bytes: gateAll.count, usage: .weights)
        let gUpBuf = try gpu.allocate(bytes: upAll.count, usage: .weights)
        let gDownBuf = try gpu.allocate(bytes: downAll.count, usage: .weights)
        let cGateBuf = try cpu.allocate(bytes: gateAll.count, usage: .weights)
        let cUpBuf = try cpu.allocate(bytes: upAll.count, usage: .weights)
        let cDownBuf = try cpu.allocate(bytes: downAll.count, usage: .weights)
        defer {
          gpu.release(gGateBuf)
          gpu.release(gUpBuf)
          gpu.release(gDownBuf)
          cpu.release(cGateBuf)
          cpu.release(cUpBuf)
          cpu.release(cDownBuf)
        }
        try gateAll.withUnsafeBytes {
          try gpu.upload($0, to: gGateBuf, offset: 0)
          try cpu.upload($0, to: cGateBuf, offset: 0)
        }
        try upAll.withUnsafeBytes {
          try gpu.upload($0, to: gUpBuf, offset: 0)
          try cpu.upload($0, to: cUpBuf, offset: 0)
        }
        try downAll.withUnsafeBytes {
          try gpu.upload($0, to: gDownBuf, offset: 0)
          try cpu.upload($0, to: cDownBuf, offset: 0)
        }

        let gGateViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gGateBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let gUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gUpBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let gDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gDownBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: format, byteOffset: $0 * downSliceBytes)
        }
        let cGateViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cGateBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let cUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cUpBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let cDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cDownBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: format, byteOffset: $0 * downSliceBytes)
        }
        let gGateMat = try #require(ExpertMatrix(gGateViews))
        let gUpMat = try #require(ExpertMatrix(gUpViews))
        let gDownMat = try #require(ExpertMatrix(gDownViews))

        for seqLen in [1, 4] {
          let xData: [Float] = (0..<(seqLen * hiddenDim)).map { idx in
            sin(Float(idx) * 0.041 + 0.2) * 0.4
          }
          var logits: [Float] = []
          for t in 0..<seqLen {
            logits += [
              Float((t + 1) % 4) * 0.4,
              Float((t + 2) % 4) * 0.5,
              Float((t + 3) % 4) * 0.3,
              Float(t % 4) * 0.6,
            ]
          }
          let gX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, hiddenDim]))
          let gLogits = try gpu.uploadFloat32(logits, shape: TensorShape([seqLen, numExperts]))
          let topkBuf = try gpu.allocate(bytes: seqLen * topK * 8, usage: .storage)
          let gAct = try gpu.allocateTensor(shape: TensorShape([seqLen * topK, interDim]))
          let gExpertOut = try gpu.allocateTensor(shape: TensorShape([seqLen * topK, hiddenDim]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gLogits.buffer)
            gpu.release(topkBuf)
            gpu.release(gAct.buffer)
            gpu.release(gExpertOut.buffer)
          }

          try gpu.moeRouterTopKDevice(
            logits: gLogits, topK: topK, normalizeWeights: true, outPacked: topkBuf)
          try gpu.linearIndirectGateUpSiLU(
            input: gX, gate: gGateMat, up: gUpMat, topkPacked: topkBuf, topK: topK, output: gAct)
          try gpu.linearIndirectExperts(
            input: gAct, perSlotInput: true, matrix: gDownMat, topkPacked: topkBuf,
            topK: topK, output: gExpertOut)
          let gotSlots = try gpu.downloadFloat32(gExpertOut)

          // CPU 参照
          var refSlots = [Float](repeating: 0, count: seqLen * topK * hiddenDim)
          for t in 0..<seqLen {
            let rowX = Array(xData[(t * hiddenDim)..<((t + 1) * hiddenDim)])
            let cX = try cpu.uploadFloat32(rowX, shape: TensorShape([1, hiddenDim]))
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
              for d in 0..<hiddenDim {
                refSlots[slotOff + d] = dF[d]
              }
            }
          }

          let relErr = maxRelErrUL(gotSlots, refSlots)
          #expect(
            relErr < 2e-2,
            "Indirect MoE format=\(format.displayName) seqLen=\(seqLen) relErr=\(relErr)"
          )
        }
      }
    }
  #endif
}
