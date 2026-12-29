import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 27-4 IQ Coalesced Grouped Prefill & IQ3 TILE_M64 Tests")
  struct Phase27IQCoalescedGroupedPrefillTests {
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

    private func packIQ(_ fmt: QuantFormat, rows: Int, cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      let blockBytes: Int
      switch fmt {
      case .ggmlIQ2XXS: blockBytes = 66
      case .ggmlIQ2XS: blockBytes = 74
      case .ggmlIQ2S: blockBytes = 82
      case .ggmlIQ3XXS: blockBytes = 98
      case .ggmlIQ3S: blockBytes = 110
      default: fatalError("Unsupported format in Phase 27-4 IQ test: \(fmt)")
      }
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * blockBytes)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0003).bitPattern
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

    private func makeExpertMatrix(
      backend: ComputeBackend,
      fmt: QuantFormat,
      numExperts: Int,
      outFeatures: Int,
      inFeatures: Int,
      seed: UInt64
    ) throws -> (ExpertMatrix, DeviceBuffer) {
      let oneBytes = packIQ(fmt, rows: outFeatures, cols: inFeatures, seed: seed).count
      let stride = ((oneBytes + 255) / 256) * 256
      var all = [UInt8](repeating: 0, count: numExperts * stride)
      for e in 0..<numExperts {
        let eb = packIQ(
          fmt, rows: outFeatures, cols: inFeatures, seed: seed &+ UInt64(e) &* 0x517C_C1B7)
        all.replaceSubrange((e * stride)..<(e * stride + eb.count), with: eb)
      }
      let buf = try backend.allocate(bytes: all.count, usage: .weights)
      try all.withUnsafeBytes { try backend.upload($0, to: buf, offset: 0) }
      let first = try MatrixWeightView(
        buffer: buf,
        outFeatures: outFeatures,
        inFeatures: inFeatures,
        quantFormat: fmt,
        byteOffset: 0
      )
      let matrix = try #require(ExpertMatrix(first: first, stride: stride, count: numExperts))
      return (matrix, buf)
    }

    private func runCPUReference(
      cpu: CPUBackend,
      input: [Float],
      seqLen: Int,
      hiddenDim: Int,
      interDim: Int,
      topK: Int,
      ids: [Int],
      weights: [Float],
      gateFmt: QuantFormat,
      downFmt: QuantFormat,
      numExperts: Int,
      gateSeed: UInt64,
      upSeed: UInt64,
      downSeed: UInt64
    ) throws -> [Float] {
      let (gMat, gBuf) = try makeExpertMatrix(
        backend: cpu, fmt: gateFmt, numExperts: numExperts,
        outFeatures: interDim, inFeatures: hiddenDim, seed: gateSeed)
      let (uMat, uBuf) = try makeExpertMatrix(
        backend: cpu, fmt: gateFmt, numExperts: numExperts,
        outFeatures: interDim, inFeatures: hiddenDim, seed: upSeed)
      let (dMat, dBuf) = try makeExpertMatrix(
        backend: cpu, fmt: downFmt, numExperts: numExperts,
        outFeatures: hiddenDim, inFeatures: interDim, seed: downSeed)
      defer {
        cpu.release(gBuf)
        cpu.release(uBuf)
        cpu.release(dBuf)
      }

      var accum = [Float](repeating: 0, count: seqLen * hiddenDim)
      let xTensor = try cpu.uploadFloat32(input, shape: try TensorShape([seqLen, hiddenDim]))
      defer { cpu.release(xTensor.buffer) }
      let gateOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
      let upOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
      let downOut = try cpu.allocateTensor(shape: try TensorShape([1, hiddenDim]))
      defer {
        cpu.release(gateOut.buffer)
        cpu.release(upOut.buffer)
        cpu.release(downOut.buffer)
      }

      for t in 0..<seqLen {
        let xView = try TensorView(
          buffer: xTensor.buffer, shape: try TensorShape([1, hiddenDim]), dtype: .float32,
          byteOffset: t * hiddenDim * 4)
        for k in 0..<topK {
          let e = ids[t * topK + k]
          let w = weights[t * topK + k]
          let gW = try MatrixWeightView(
            buffer: gBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: gateFmt,
            byteOffset: e * gMat.stride)
          let uW = try MatrixWeightView(
            buffer: uBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: gateFmt,
            byteOffset: e * uMat.stride)
          let dW = try MatrixWeightView(
            buffer: dBuf, outFeatures: hiddenDim, inFeatures: interDim, quantFormat: downFmt,
            byteOffset: e * dMat.stride)
          try cpu.linear(input: xView, weight: gW, output: gateOut)
          try cpu.linear(input: xView, weight: uW, output: upOut)
          try cpu.siluMul(gate: gateOut, up: upOut, output: gateOut)
          try cpu.linear(input: gateOut, weight: dW, output: downOut)
          let dHost = try cpu.downloadFloat32(downOut)
          for h in 0..<hiddenDim {
            accum[t * hiddenDim + h] += w * dHost[h]
          }
        }
      }
      return accum
    }

    private func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
      var dot = 0.0
      var na = 0.0
      var nb = 0.0
      for i in 0..<a.count {
        dot += Double(a[i]) * Double(b[i])
        na += Double(a[i]) * Double(a[i])
        nb += Double(b[i]) * Double(b[i])
      }
      guard na > 0, nb > 0 else { return 1.0 }
      return Float(dot / (sqrt(na) * sqrt(nb)))
    }

    @Test("全 5 種 IQ2/IQ3 形式のグループ化 2-col 1-Load コアレス Prefill が CPU と一致する")
    func testIQCoalescedGrouped2ColPrefillMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      // seqLen = 20, topK = 2, numExperts = 16 で rCount = 1, 2, 3, 4 の小タイルと
      // rCount > 4 の CoopMat タイルが混在するルーティングを構成する。
      let seqLen = 20
      let hiddenDim = 256
      let interDim = 256
      let topK = 2
      let numExperts = 16

      var ids = [Int](repeating: 0, count: seqLen * topK)
      var weights = [Float](repeating: 0, count: seqLen * topK)
      // Expert 0: 1 slot, Expert 1: 2 slots, Expert 2: 3 slots, Expert 3: 4 slots,
      // Expert 4: 18 slots (CoopMat), Expert 5: 12 slots (CoopMat)
      let pattern: [Int] = [
        0, 4, 1, 4, 1, 4, 2, 4, 2, 4,
        2, 4, 3, 4, 3, 4, 3, 4, 3, 4,
        4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        4, 5, 4, 5, 4, 5, 5, 5, 5, 5,
      ]
      for i in 0..<(seqLen * topK) {
        ids[i] = pattern[i]
        weights[i] = (i % 2 == 0) ? 0.65 : 0.35
      }
      var packed = [UInt32](repeating: 0, count: seqLen * topK * 2)
      for t in 0..<seqLen {
        for k in 0..<topK {
          packed[t * topK * 2 + k] = UInt32(ids[t * topK + k])
          packed[t * topK * 2 + topK + k] = weights[t * topK + k].bitPattern
        }
      }

      let xHost = makeFloatData(seqLen * hiddenDim, seed: 27401, scale: 0.4)
      let zeros = [Float](repeating: 0, count: seqLen * hiddenDim)
      let formats: [QuantFormat] = [
        .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      ]

      for (fi, fmt) in formats.enumerated() {
        let gSeed = UInt64(27410 + fi * 10)
        let uSeed = UInt64(27411 + fi * 10)
        let dSeed = UInt64(27412 + fi * 10)

        let expected = try runCPUReference(
          cpu: cpu, input: xHost, seqLen: seqLen, hiddenDim: hiddenDim, interDim: interDim,
          topK: topK, ids: ids, weights: weights,
          gateFmt: fmt, downFmt: fmt, numExperts: numExperts,
          gateSeed: gSeed, upSeed: uSeed, downSeed: dSeed)

        let (gMat, gBuf) = try makeExpertMatrix(
          backend: gpu, fmt: fmt, numExperts: numExperts,
          outFeatures: interDim, inFeatures: hiddenDim, seed: gSeed)
        let (uMat, uBuf) = try makeExpertMatrix(
          backend: gpu, fmt: fmt, numExperts: numExperts,
          outFeatures: interDim, inFeatures: hiddenDim, seed: uSeed)
        let (dMat, dBuf) = try makeExpertMatrix(
          backend: gpu, fmt: fmt, numExperts: numExperts,
          outFeatures: hiddenDim, inFeatures: interDim, seed: dSeed)
        let xView = try gpu.uploadFloat32(xHost, shape: try TensorShape([seqLen, hiddenDim]))
        let topkBuf = try gpu.allocate(bytes: packed.count * 4, usage: .weights)
        try packed.withUnsafeBytes { try gpu.upload($0, to: topkBuf, offset: 0) }
        let accum = try gpu.uploadFloat32(zeros, shape: try TensorShape([seqLen, hiddenDim]))
        defer {
          gpu.release(gBuf)
          gpu.release(uBuf)
          gpu.release(dBuf)
          gpu.release(xView.buffer)
          gpu.release(topkBuf)
          gpu.release(accum.buffer)
        }

        try gpu.forwardIndirectMoERoutedPrefill(
          input: xView, gate: gMat, up: uMat, down: dMat,
          topkPacked: topkBuf, topK: topK, accum: accum)

        let actual = try gpu.downloadFloat32(accum)
        let cos = cosineSimilarity(actual, expected)
        #expect(cos > 0.998, "Format \(fmt) grouped 2-col prefill cosSim=\(cos)")
        for v in actual {
          #expect(v.isFinite, "Format \(fmt) produced non-finite output")
        }
      }
    }

    @Test("useTile32（seqLen=128）でも IQ2/IQ3 小タイル分割（rCount=1..4）と CoopMat32 が混在して CPU と一致する")
    func testIQUseTile32MixedSmallSplitMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      // seqLen = 128, topK = 2, numExperts = 8 で Expert 0..3 に rCount = 1, 2, 3, 4（2-col 1-Load dp4a 経路）、
      // Expert 4..7 に rCount > 32（CoopMat32 経路）を割り当て、useTile32 時の小タイル分割解放を検証する。
      let seqLen = 128
      let hiddenDim = 256
      let interDim = 256
      let topK = 2
      let numExperts = 8

      var ids = [Int](repeating: 0, count: seqLen * topK)
      var weights = [Float](repeating: 0, count: seqLen * topK)
      // 先頭 10 スロットへ Expert 0(1), 1(2), 2(3), 3(4) を配置し、残り 246 スロットを Expert 4..7 へ均等配分する。
      let smallSlots: [Int] = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3]
      for i in 0..<(seqLen * topK) {
        if i < smallSlots.count {
          ids[i] = smallSlots[i]
        } else {
          ids[i] = 4 + ((i - smallSlots.count) % 4)
        }
        weights[i] = (i % 2 == 0) ? 0.6 : 0.4
      }
      var packed = [UInt32](repeating: 0, count: seqLen * topK * 2)
      for t in 0..<seqLen {
        for k in 0..<topK {
          packed[t * topK * 2 + k] = UInt32(ids[t * topK + k])
          packed[t * topK * 2 + topK + k] = weights[t * topK + k].bitPattern
        }
      }

      let xHost = makeFloatData(seqLen * hiddenDim, seed: 27490, scale: 0.35)
      let zeros = [Float](repeating: 0, count: seqLen * hiddenDim)
      let pairs: [(QuantFormat, QuantFormat)] = [
        (.ggmlIQ3XXS, .ggmlIQ3S),
        (.ggmlIQ2S, .ggmlIQ3XXS),
      ]

      for (fi, (gFmt, dFmt)) in pairs.enumerated() {
        let gSeed = UInt64(27500 + fi * 10)
        let uSeed = UInt64(27501 + fi * 10)
        let dSeed = UInt64(27502 + fi * 10)

        let expected = try runCPUReference(
          cpu: cpu, input: xHost, seqLen: seqLen, hiddenDim: hiddenDim, interDim: interDim,
          topK: topK, ids: ids, weights: weights,
          gateFmt: gFmt, downFmt: dFmt, numExperts: numExperts,
          gateSeed: gSeed, upSeed: uSeed, downSeed: dSeed)

        let (gMat, gBuf) = try makeExpertMatrix(
          backend: gpu, fmt: gFmt, numExperts: numExperts,
          outFeatures: interDim, inFeatures: hiddenDim, seed: gSeed)
        let (uMat, uBuf) = try makeExpertMatrix(
          backend: gpu, fmt: gFmt, numExperts: numExperts,
          outFeatures: interDim, inFeatures: hiddenDim, seed: uSeed)
        let (dMat, dBuf) = try makeExpertMatrix(
          backend: gpu, fmt: dFmt, numExperts: numExperts,
          outFeatures: hiddenDim, inFeatures: interDim, seed: dSeed)
        let xView = try gpu.uploadFloat32(xHost, shape: try TensorShape([seqLen, hiddenDim]))
        let topkBuf = try gpu.allocate(bytes: packed.count * 4, usage: .weights)
        try packed.withUnsafeBytes { try gpu.upload($0, to: topkBuf, offset: 0) }
        let accum = try gpu.uploadFloat32(zeros, shape: try TensorShape([seqLen, hiddenDim]))
        defer {
          gpu.release(gBuf)
          gpu.release(uBuf)
          gpu.release(dBuf)
          gpu.release(xView.buffer)
          gpu.release(topkBuf)
          gpu.release(accum.buffer)
        }

        try gpu.forwardIndirectMoERoutedPrefill(
          input: xView, gate: gMat, up: uMat, down: dMat,
          topkPacked: topkBuf, topK: topK, accum: accum)

        let actual = try gpu.downloadFloat32(accum)
        let cos = cosineSimilarity(actual, expected)
        #expect(cos > 0.998, "Pair (\(gFmt), \(dFmt)) useTile32 mixed smallSplit cosSim=\(cos)")
        for v in actual {
          #expect(v.isFinite, "Pair (\(gFmt), \(dFmt)) produced non-finite output")
        }
      }
    }
  }
#endif
