import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 26-1 MoE dp4a 128-bit uvec4 & Coalesced Q6_K dp4a 2-Col Tests")
  struct Phase26MoEDp4aAndQ6K2ColTests {
    private func makeFloatData(_ count: Int, seed: UInt64) -> [Float] {
      var s = seed
      return (0..<count).map { _ in
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 40) & 0xFFFFFF) / Float(0x100_0000)
        return (u - 0.5) * 0.6
      }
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
          for i in 0..<16 {
            let v = Int8(bitPattern: nextByte())
            let clamped = Int8(max(-12, min(12, Int(v) % 13)))
            bytes[base + 192 + i] = UInt8(bitPattern: clamped)
          }
          let d16 = Float16Bits(0.0002).bitPattern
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

    @Test("linear_q6_k_dp4a_2col（2-Load コアレス・rows=1..4・奇数末尾列・全 bOff=0..3）が CPU と一致")
    func q6kDp4a2ColCoalescedMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // bOff = 0, 1, 2, 3（奇数 numBlocks 含む）および奇数末尾列 outF = 1025、rows = 1/3/4 を網羅検証する。
      let cases: [(Int, Int, Int, Int)] = [
        (1, 1025, 512, 0),
        (1, 1025, 768, 1),
        (3, 1025, 512, 2),
        (4, 1024, 512, 3),
      ]
      for (cIdx, (rows, outF, inF, padBytes)) in cases.enumerated() {
        let xVals = makeFloatData(rows * inF, seed: UInt64(6100 + cIdx))
        let rawW = packQ6K(outF, inF, seed: UInt64(6200 + cIdx))
        var paddedW = [UInt8](repeating: 0, count: padBytes)
        paddedW.append(contentsOf: rawW)

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gpuWBuf = try gpu.allocate(bytes: paddedW.count, usage: .weights)
        try paddedW.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
        let gpuW = try MatrixWeightView(
          buffer: gpuWBuf, outFeatures: outF, inFeatures: inF,
          quantFormat: .ggmlQ6K, byteOffset: padBytes)
        let gpuY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuWBuf)
          gpu.release(gpuY.buffer)
        }
        try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
        let got = try gpu.downloadFloat32(gpuY)

        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cpuWBuf = try cpu.allocate(bytes: paddedW.count, usage: .weights)
        try paddedW.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
        let cpuW = try MatrixWeightView(
          buffer: cpuWBuf, outFeatures: outF, inFeatures: inF,
          quantFormat: .ggmlQ6K, byteOffset: padBytes)
        let cpuY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuWBuf)
          cpu.release(cpuY.buffer)
        }
        try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
        let expected = try cpu.downloadFloat32(cpuY)

        var maxAbs: Float = 0
        for i in 0..<expected.count {
          maxAbs = max(maxAbs, abs(got[i] - expected[i]))
        }
        #expect(
          maxAbs < 0.08,
          "Q6_K 2col mismatch rows=\(rows) outF=\(outF) inF=\(inF) pad=\(padBytes) maxAbs=\(maxAbs)"
        )
      }
    }

    @Test("Q4_K / Q5_K MoE 128-bit uvec4 gate_up_q81 + down_reduce（16B整列＆非16Bフォールバック）が CPU と一致")
    func moeUvec4GateUpAndDownReduceMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let numExperts = 4
      let topK = 2
      let hidden = 512
      let inter = 256

      for (idx, (gFmt, dFmt, pad)) in [
        (QuantFormat.ggmlQ4K, QuantFormat.ggmlQ5K, 0),
        (QuantFormat.ggmlQ5K, QuantFormat.ggmlQ4K, 16),
        (QuantFormat.ggmlQ4K, QuantFormat.ggmlQ5K, 4),
      ].enumerated() {
        let xVals = makeFloatData(hidden, seed: UInt64(6400 + idx))
        let gRaw = (gFmt == .ggmlQ4K ? packQ4K : packQ5K)(
          numExperts * inter, hidden, UInt64(6500 + idx))
        let uRaw = (gFmt == .ggmlQ4K ? packQ4K : packQ5K)(
          numExperts * inter, hidden, UInt64(6600 + idx))
        let dRaw = (dFmt == .ggmlQ4K ? packQ4K : packQ5K)(
          numExperts * hidden, inter, UInt64(6700 + idx))
        let gStride = gRaw.count / numExperts
        let uStride = uRaw.count / numExperts
        let dStride = dRaw.count / numExperts

        var gPad = [UInt8](repeating: 0, count: pad)
        gPad.append(contentsOf: gRaw)
        var uPad = [UInt8](repeating: 0, count: pad)
        uPad.append(contentsOf: uRaw)
        var dPad = [UInt8](repeating: 0, count: pad)
        dPad.append(contentsOf: dRaw)

        let logits: [Float] = [0.2, 1.5, -0.4, 0.9]
        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([1, hidden]))
        let gpuLogits = try gpu.uploadFloat32(logits, shape: try TensorShape([1, numExperts]))
        let packed = try gpu.allocate(bytes: 8 * topK, usage: .storage)
        let gBuf = try gpu.allocate(bytes: gPad.count, usage: .weights)
        let uBuf = try gpu.allocate(bytes: uPad.count, usage: .weights)
        let dBuf = try gpu.allocate(bytes: dPad.count, usage: .weights)
        let gpuOut = try gpu.allocateTensor(shape: try TensorShape([topK, hidden]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuLogits.buffer)
          gpu.release(packed)
          gpu.release(gBuf)
          gpu.release(uBuf)
          gpu.release(dBuf)
          gpu.release(gpuOut.buffer)
        }
        try gPad.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
        try uPad.withUnsafeBytes { try gpu.upload($0, to: uBuf, offset: 0) }
        try dPad.withUnsafeBytes { try gpu.upload($0, to: dBuf, offset: 0) }

        try gpu.moeRouterTopKDevice(
          logits: gpuLogits, topK: topK, normalizeWeights: true, outPacked: packed)
        let gMat = try #require(
          ExpertMatrix(
            (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gBuf, outFeatures: inter, inFeatures: hidden,
                quantFormat: gFmt, byteOffset: pad + e * gStride)
            }))
        let uMat = try #require(
          ExpertMatrix(
            (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: uBuf, outFeatures: inter, inFeatures: hidden,
                quantFormat: gFmt, byteOffset: pad + e * uStride)
            }))
        let dMat = try #require(
          ExpertMatrix(
            (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: dBuf, outFeatures: hidden, inFeatures: inter,
                quantFormat: dFmt, byteOffset: pad + e * dStride)
            }))
        let ran = try gpu.linearIndirectGateUpDownQ81Decode(
          input: gpuX, gate: gMat, up: uMat, down: dMat,
          topkPacked: packed, topK: topK, output: gpuOut)
        let expectRan = pad.isMultiple(of: 16) && gpu.device.supportsWave32
        #expect(ran == expectRan)
        if !ran {
          continue
        }
        let got = try gpu.downloadFloat32(gpuOut)

        // CPU 参照計算
        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([1, hidden]))
        let cpuLogits = try cpu.uploadFloat32(logits, shape: try TensorShape([1, numExperts]))
        let topk = try cpu.moeRouterTopK(logits: cpuLogits, topK: topK, normalizeWeights: true)
        let gBufC = try cpu.allocate(bytes: gPad.count, usage: .weights)
        let uBufC = try cpu.allocate(bytes: uPad.count, usage: .weights)
        let dBufC = try cpu.allocate(bytes: dPad.count, usage: .weights)
        let tmpG = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let tmpU = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let tmpA = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
        let tmpD = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuLogits.buffer)
          cpu.release(gBufC)
          cpu.release(uBufC)
          cpu.release(dBufC)
          cpu.release(tmpG.buffer)
          cpu.release(tmpU.buffer)
          cpu.release(tmpA.buffer)
          cpu.release(tmpD.buffer)
        }
        try gPad.withUnsafeBytes { try cpu.upload($0, to: gBufC, offset: 0) }
        try uPad.withUnsafeBytes { try cpu.upload($0, to: uBufC, offset: 0) }
        try dPad.withUnsafeBytes { try cpu.upload($0, to: dBufC, offset: 0) }
        var expected = [Float](repeating: 0, count: topK * hidden)
        for k in 0..<topK {
          let eid = Int(topk.indices[k])
          let gv = try MatrixWeightView(
            buffer: gBufC, outFeatures: inter, inFeatures: hidden,
            quantFormat: gFmt, byteOffset: pad + eid * gStride)
          let uv = try MatrixWeightView(
            buffer: uBufC, outFeatures: inter, inFeatures: hidden,
            quantFormat: gFmt, byteOffset: pad + eid * uStride)
          let dv = try MatrixWeightView(
            buffer: dBufC, outFeatures: hidden, inFeatures: inter,
            quantFormat: dFmt, byteOffset: pad + eid * dStride)
          try cpu.linear(input: cpuX, weight: gv, output: tmpG)
          try cpu.linear(input: cpuX, weight: uv, output: tmpU)
          try cpu.siluMul(gate: tmpG, up: tmpU, output: tmpA)
          try cpu.linear(input: tmpA, weight: dv, output: tmpD)
          let dOut = try cpu.downloadFloat32(tmpD)
          for j in 0..<hidden { expected[k * hidden + j] = dOut[j] }
        }
        var maxAbs: Float = 0
        for i in 0..<(topK * hidden) { maxAbs = max(maxAbs, abs(got[i] - expected[i])) }
        #expect(maxAbs < 0.05, "MoE uvec4 mismatch case=\(idx) maxAbs=\(maxAbs)")
      }
    }
  }
#endif
