import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  private func isPhase29MoEVulkanEnabled() -> Bool {
    ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
      && VulkanDevice.isSupportedPlatform
  }

  @Suite("Phase 29-2: MoE CoopMat MMA Prefetch & Q6_K ql Reuse Tests")
  struct Phase29MoECoopMatPrefetchTests {
    private func makeFloatData(_ count: Int, seed: UInt64) -> [Float] {
      var s = seed
      return (0..<count).map { _ in
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 40) & 0xFFFFFF) / Float(0x100_0000)
        return (u - 0.5) * 0.4
      }
    }

    private func packWeight(_ format: QuantFormat, rows: Int, cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      switch format {
      case .ggmlQ4K:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 144)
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
      case .ggmlQ5K:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 176)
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
      case .ggmlQ6K:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 210)
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 210
            for i in 0..<192 { bytes[base + i] = nextByte() }
            for i in 0..<16 {
              let v = Int8(bitPattern: nextByte())
              let clamped = Int8(max(-10, min(10, Int(v) % 11)))
              bytes[base + 192 + i] = UInt8(bitPattern: clamped)
            }
            let d16 = Float16Bits(0.0002).bitPattern
            bytes[base + 208] = UInt8(d16 & 0xFF)
            bytes[base + 209] = UInt8(d16 >> 8)
          }
        }
        return bytes
      case .ggmlIQ4XS:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 136)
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
      case .ggmlIQ2S:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 82)
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 82
            let d16 = Float16Bits(0.002).bitPattern
            bytes[base + 0] = UInt8(d16 & 0xFF)
            bytes[base + 1] = UInt8(d16 >> 8)
            for i in 2..<82 { bytes[base + i] = nextByte() }
          }
        }
        return bytes
      default:
        fatalError("Unsupported test format")
      }
    }

    private func verifyPrefillMoE(
      gpu: VulkanBackend,
      cpu: CPUBackend,
      gateUpFormat: QuantFormat,
      downFormat: QuantFormat,
      seqLen: Int,
      inDim: Int,
      interDim: Int,
      outDim: Int,
      seedBase: UInt64
    ) throws {
      let numExperts = 4
      let topK = 2
      // Expert 0 へ高集中（> 32 スロット）＋他 Expert へ分散させて TILE_M16 / TILE_M32 / TILE_M64 全経路を踏む。
      var logits = [Float](repeating: -20.0, count: seqLen * numExperts)
      for t in 0..<seqLen {
        let e0 = (t < 36) ? 0 : (1 + (t % 3))
        let e1 = (e0 == 0) ? (1 + (t % 3)) : 0
        logits[t * numExperts + e0] = 2.0
        logits[t * numExperts + e1] = 1.0
      }

      let xVals = makeFloatData(seqLen * inDim, seed: seedBase)
      let baseAccum = makeFloatData(seqLen * outDim, seed: seedBase + 1)
      let gRaw = packWeight(
        gateUpFormat, rows: numExperts * interDim, cols: inDim, seed: seedBase + 2)
      let uRaw = packWeight(
        gateUpFormat, rows: numExperts * interDim, cols: inDim, seed: seedBase + 3)
      let dRaw = packWeight(
        downFormat, rows: numExperts * outDim, cols: interDim, seed: seedBase + 4)
      let gStride = gRaw.count / numExperts
      let uStride = uRaw.count / numExperts
      let dStride = dRaw.count / numExperts

      let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([seqLen, inDim]))
      let gpuLogits = try gpu.uploadFloat32(logits, shape: try TensorShape([seqLen, numExperts]))
      let gpuAccum = try gpu.uploadFloat32(baseAccum, shape: try TensorShape([seqLen, outDim]))
      let packed = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
      let gBuf = try gpu.allocate(bytes: gRaw.count, usage: .weights)
      let uBuf = try gpu.allocate(bytes: uRaw.count, usage: .weights)
      let dBuf = try gpu.allocate(bytes: dRaw.count, usage: .weights)
      defer {
        gpu.release(gpuX.buffer)
        gpu.release(gpuLogits.buffer)
        gpu.release(gpuAccum.buffer)
        gpu.release(packed)
        gpu.release(gBuf)
        gpu.release(uBuf)
        gpu.release(dBuf)
      }
      try gRaw.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
      try uRaw.withUnsafeBytes { try gpu.upload($0, to: uBuf, offset: 0) }
      try dRaw.withUnsafeBytes { try gpu.upload($0, to: dBuf, offset: 0) }

      try gpu.moeRouterTopKDevice(
        logits: gpuLogits, topK: topK, normalizeWeights: true, outPacked: packed)

      let gMat = try #require(
        ExpertMatrix(
          (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: gBuf, outFeatures: interDim, inFeatures: inDim,
              quantFormat: gateUpFormat, byteOffset: e * gStride)
          }))
      let uMat = try #require(
        ExpertMatrix(
          (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: uBuf, outFeatures: interDim, inFeatures: inDim,
              quantFormat: gateUpFormat, byteOffset: e * uStride)
          }))
      let dMat = try #require(
        ExpertMatrix(
          (0..<numExperts).map { e in
            try MatrixWeightView(
              buffer: dBuf, outFeatures: outDim, inFeatures: interDim,
              quantFormat: downFormat, byteOffset: e * dStride)
          }))

      try gpu.forwardIndirectMoERoutedPrefill(
        input: gpuX,
        gate: gMat,
        up: uMat,
        down: dMat,
        topkPacked: packed,
        topK: topK,
        accum: gpuAccum
      )
      let got = try gpu.downloadFloat32(gpuAccum)

      let cpuLogits = try cpu.uploadFloat32(logits, shape: try TensorShape([seqLen, numExperts]))
      let topk = try cpu.moeRouterTopK(logits: cpuLogits, topK: topK, normalizeWeights: true)
      let gBufC = try cpu.allocate(bytes: gRaw.count, usage: .weights)
      let uBufC = try cpu.allocate(bytes: uRaw.count, usage: .weights)
      let dBufC = try cpu.allocate(bytes: dRaw.count, usage: .weights)
      defer {
        cpu.release(cpuLogits.buffer)
        cpu.release(gBufC)
        cpu.release(uBufC)
        cpu.release(dBufC)
      }
      try gRaw.withUnsafeBytes { try cpu.upload($0, to: gBufC, offset: 0) }
      try uRaw.withUnsafeBytes { try cpu.upload($0, to: uBufC, offset: 0) }
      try dRaw.withUnsafeBytes { try cpu.upload($0, to: dBufC, offset: 0) }

      var expected = baseAccum
      for t in 0..<seqLen {
        let tokX = Array(xVals[(t * inDim)..<((t + 1) * inDim)])
        let cpuTokX = try cpu.uploadFloat32(tokX, shape: try TensorShape([1, inDim]))
        let gOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
        let uOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
        let actOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
        let dOut = try cpu.allocateTensor(shape: try TensorShape([1, outDim]))
        defer {
          cpu.release(cpuTokX.buffer)
          cpu.release(gOut.buffer)
          cpu.release(uOut.buffer)
          cpu.release(actOut.buffer)
          cpu.release(dOut.buffer)
        }
        for k in 0..<topK {
          let eid = topk.indices[t * topK + k]
          let wt = topk.weights[t * topK + k]
          let gw = try MatrixWeightView(
            buffer: gBufC, outFeatures: interDim, inFeatures: inDim,
            quantFormat: gateUpFormat, byteOffset: eid * gStride)
          let uw = try MatrixWeightView(
            buffer: uBufC, outFeatures: interDim, inFeatures: inDim,
            quantFormat: gateUpFormat, byteOffset: eid * uStride)
          let dw = try MatrixWeightView(
            buffer: dBufC, outFeatures: outDim, inFeatures: interDim,
            quantFormat: downFormat, byteOffset: eid * dStride)
          try cpu.linear(input: cpuTokX, weight: gw, output: gOut)
          try cpu.linear(input: cpuTokX, weight: uw, output: uOut)
          try cpu.siluMul(gate: gOut, up: uOut, output: actOut)
          try cpu.linear(input: actOut, weight: dw, output: dOut)
          let dVals = try cpu.downloadFloat32(dOut)
          for col in 0..<outDim {
            expected[t * outDim + col] += wt * dVals[col]
          }
        }
      }

      var maxAbs: Float = 0
      for i in 0..<expected.count {
        maxAbs = max(maxAbs, abs(got[i] - expected[i]))
      }
      #expect(
        maxAbs < 3e-2,
        "\(gateUpFormat.displayName)/\(downFormat.displayName) seq=\(seqLen) maxAbs=\(maxAbs)"
      )
    }

    @Test(
      "Q4_K / Q5_K / IQ4_XS / Q6_K / IQ2_S の MoE CoopMat MMA 先発行・Q6_K ql 再利用が CPU 参照と一致する",
      .enabled(if: isPhase29MoEVulkanEnabled())
    )
    func moeCoopMatPrefetchParityAllFormats() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      // 1) Q4_K Gate+Up (4 SB) + Q5_K Down (2 SB)
      try verifyPrefillMoE(
        gpu: gpu, cpu: cpu, gateUpFormat: .ggmlQ4K, downFormat: .ggmlQ5K,
        seqLen: 40, inDim: 1024, interDim: 512, outDim: 512, seedBase: 29201)
      // 2) IQ4_XS Gate+Up (4 SB) + Q6_K Down TILE_M64 (2 SB, ql 再利用 + 4-step MMA 先発行)
      try verifyPrefillMoE(
        gpu: gpu, cpu: cpu, gateUpFormat: .ggmlIQ4XS, downFormat: .ggmlQ6K,
        seqLen: 40, inDim: 1024, interDim: 512, outDim: 512, seedBase: 29202)
      // 3) IQ2_S Gate+Up (4 SB, 遅延 subgroupShuffleXor 先発行) + Q4_K Down (2 SB)
      try verifyPrefillMoE(
        gpu: gpu, cpu: cpu, gateUpFormat: .ggmlIQ2S, downFormat: .ggmlQ4K,
        seqLen: 40, inDim: 1024, interDim: 512, outDim: 512, seedBase: 29203)
    }
  }
#endif
