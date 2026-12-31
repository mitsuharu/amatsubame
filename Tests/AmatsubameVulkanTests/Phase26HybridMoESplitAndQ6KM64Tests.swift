import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 26-2 Hybrid MoE Split (dp4a + CoopMat) & Q6_K TILE_M64 Tests")
  struct Phase26HybridMoESplitAndQ6KM64Tests {
    private func makeFloatData(_ count: Int, seed: UInt64) -> [Float] {
      var s = seed
      return (0..<count).map { _ in
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 40) & 0xFFFFFF) / Float(0x100_0000)
        return (u - 0.5) * 0.5
      }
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
            let clamped = Int8(max(-10, min(10, Int(v) % 11)))
            bytes[base + 192 + i] = UInt8(bitPattern: clamped)
          }
          let d16 = Float16Bits(0.0002).bitPattern
          bytes[base + 208] = UInt8(d16 & 0xFF)
          bytes[base + 209] = UInt8(d16 >> 8)
        }
      }
      return bytes
    }

    private func runAndComparePrefillMoE(
      gpu: VulkanBackend,
      cpu: CPUBackend,
      seqLen: Int,
      topK: Int,
      numExperts: Int,
      inDim: Int,
      interDim: Int,
      outDim: Int,
      gateUpFormat: QuantFormat,
      downFormat: QuantFormat,
      assignments: [(Int, Int)],
      seedBase: UInt64
    ) throws {
      precondition(assignments.count == seqLen && topK == 2)

      let xVals = makeFloatData(seqLen * inDim, seed: seedBase)
      let baseAccum = makeFloatData(seqLen * outDim, seed: seedBase + 1)

      let gRaw = (gateUpFormat == .ggmlQ4K ? packQ4K : packQ5K)(
        numExperts * interDim, inDim, seedBase + 2)
      let uRaw = (gateUpFormat == .ggmlQ4K ? packQ4K : packQ5K)(
        numExperts * interDim, inDim, seedBase + 3)
      let dRaw: [UInt8]
      switch downFormat {
      case .ggmlQ6K:
        dRaw = packQ6K(numExperts * outDim, interDim, seed: seedBase + 4)
      case .ggmlQ5K:
        dRaw = packQ5K(numExperts * outDim, interDim, seed: seedBase + 4)
      default:
        dRaw = packQ4K(numExperts * outDim, interDim, seed: seedBase + 4)
      }
      let gStride = gRaw.count / numExperts
      let uStride = uRaw.count / numExperts
      let dStride = dRaw.count / numExperts

      // 指定された Top-2 Expert ペアが必ず選ばれるよう決定論的 logits を構成する。
      var logits = [Float](repeating: -20.0, count: seqLen * numExperts)
      for t in 0..<seqLen {
        let (e0, e1) = assignments[t]
        logits[t * numExperts + e0] = 2.0
        logits[t * numExperts + e1] = 1.0
      }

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

      // CPU 参照計算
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
        maxAbs < 0.05,
        "Hybrid MoE Prefill mismatch seqLen=\(seqLen) outDim=\(outDim) maxAbs=\(maxAbs)"
      )
    }

    @Test("短文ハイブリッド分割（smallのみ / coopのみ / small+coop混在・非64倍数列）が CPU と一致")
    func hybridSplitShortPromptModesMatchCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let seqLen = 20
      let numExperts = 16

      // (1) small-only: 全 Expert の割当数 <= 4（totalCoop == 0）
      let smallOnly = (0..<seqLen).map { t in (t % 12, (t + 4) % 12) }
      try runAndComparePrefillMoE(
        gpu: gpu, cpu: cpu, seqLen: seqLen, topK: 2, numExperts: numExperts,
        inDim: 512, interDim: 256, outDim: 260,
        gateUpFormat: .ggmlQ4K, downFormat: .ggmlQ5K,
        assignments: smallOnly, seedBase: 7100
      )

      // (2) coop-only: 2 Expert に 20 行ずつ集中（totalSmall == 0）
      let coopOnly = [(Int, Int)](repeating: (0, 1), count: seqLen)
      try runAndComparePrefillMoE(
        gpu: gpu, cpu: cpu, seqLen: seqLen, topK: 2, numExperts: numExperts,
        inDim: 512, interDim: 256, outDim: 260,
        gateUpFormat: .ggmlQ4K, downFormat: .ggmlQ5K,
        assignments: coopOnly, seedBase: 7200
      )

      // (3) mixed: Expert 0/1 は 11 行（奇数行数の CoopMat タイルで silu_mul_tiles_vec4 端数分岐を検証）、
      //            Expert 2..13 は 1..4 行（dp4a small）
      let mixed = (0..<seqLen).map { t in
        if t < 11 {
          return (0, 1)
        }
        return (2 + ((t - 11) % 8), 10 + ((t - 11) % 4))
      }
      try runAndComparePrefillMoE(
        gpu: gpu, cpu: cpu, seqLen: seqLen, topK: 2, numExperts: numExperts,
        inDim: 512, interDim: 256, outDim: 260,
        gateUpFormat: .ggmlQ4K, downFormat: .ggmlQ5K,
        assignments: mixed, seedBase: 7300
      )
    }

    @Test("長文ハイブリッド分割＋Q6_K TILE_M64（74行/50行ホットExpert＋小タイル混在・非64倍数列）が CPU と一致")
    func longPrefillHybridSplitAndQ6KM64HotExpertMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // seqLen = 128（useTile32 = true）かつ downFormat = Q6_K（useDownTile64 = true）で
      // moe_group_tiles_split_32_d64 + silu_mul_tiles_32 + linear_q6_k_moe_coopmat64 を検証する。
      // - Expert 0: 74 行（TILE_M64 2 タイル分割：64 行フル＋10 行端数）
      // - Expert 1: 50 行（TILE_M64 単一タイル：4 象限すべて起動＋第 4 象限端数）
      // - Expert 2: 22 行（CoopMat32 単一タイル）
      // - Expert 3..15: 各 1..4 行（smallTiles dp4a）
      let seqLen = 128
      let numExperts = 16
      var assignments: [(Int, Int)] = []
      assignments.reserveCapacity(seqLen)
      for t in 0..<seqLen {
        let e0: Int
        let e1: Int
        if t < 50 {
          e0 = 0
          e1 = 1
        } else if t < 72 {
          e0 = 0
          e1 = 2
        } else if t < 74 {
          e0 = 0
          e1 = 3
        } else {
          // 残り 54 トークン（108 スロット）は Expert 3..15 に各 1..4 行ずつ収まるよう配分する。
          let idx = t - 74
          if idx < 22 {
            // Expert 3..13 に各 2 行ずつ（Expert 3 は計 4 行、4..13 は各 2 行）
            e0 = 3 + (idx % 11)
            e1 = 14 + (idx % 2)
          } else {
            // 残りは Expert 14/15 へ集中させ CoopMat32 タイルも複数生成する。
            e0 = 14
            e1 = 15
          }
        }
        assignments.append((e0, e1))
      }

      try runAndComparePrefillMoE(
        gpu: gpu, cpu: cpu, seqLen: seqLen, topK: 2, numExperts: numExperts,
        inDim: 512, interDim: 256, outDim: 260,
        gateUpFormat: .ggmlQ4K, downFormat: .ggmlQ6K,
        assignments: assignments, seedBase: 7400
      )
    }
  }
#endif
