import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 27-1 Grouped 2-Col 128-bit/64-bit MoE Gate+Up dp4a Tests")
  struct Phase27GroupedMoEDp4a2ColTests {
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

    private func packIQ4XS(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 136)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0003).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 136
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<136 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    @Test("グループ化 2 列 dp4a（Q4_K / Q5_K / IQ4_XS・rCount=1..4 全網羅・seq=20/128）が CPU と数値一致する")
    func groupedMoE2ColDp4aMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let numExperts = 16
      let topK = 2
      let inDim = 512
      let interDim = 256
      let outDim = 256

      let formats: [(String, QuantFormat)] = [
        ("Q4_K", .ggmlQ4K),
        ("Q5_K", .ggmlQ5K),
        ("IQ4_XS", .ggmlIQ4XS),
      ]

      for (fi, (label, fmt)) in formats.enumerated() {
        for seqLen in [20, 128] {
          // Expert 0: rCount=1, Expert 1: rCount=2, Expert 2: rCount=3, Expert 3: rCount=4 (すべて small),
          // 残りは Expert 4..7 へ集中（CoopMat 経路）し、全 rCount 境界を確実に通す。
          var assignments: [(Int, Int)] = []
          for t in 0..<seqLen {
            let e0: Int
            if t == 0 {
              e0 = 0
            } else if t < 3 {
              e0 = 1
            } else if t < 6 {
              e0 = 2
            } else if t < 10 {
              e0 = 3
            } else {
              e0 = 4 + (t % 4)
            }
            let e1 = 8 + (t % 4)
            assignments.append((e0, e1))
          }

          let seedBase = UInt64(7100 + fi * 1000 + seqLen)
          let xVals = makeFloatData(seqLen * inDim, seed: seedBase)
          let baseAccum = makeFloatData(seqLen * outDim, seed: seedBase + 1)

          let gRaw: [UInt8]
          let uRaw: [UInt8]
          let dRaw = packQ5K(numExperts * outDim, interDim, seed: seedBase + 4)
          switch fmt {
          case .ggmlQ4K:
            gRaw = packQ4K(numExperts * interDim, inDim, seed: seedBase + 2)
            uRaw = packQ4K(numExperts * interDim, inDim, seed: seedBase + 3)
          case .ggmlQ5K:
            gRaw = packQ5K(numExperts * interDim, inDim, seed: seedBase + 2)
            uRaw = packQ5K(numExperts * interDim, inDim, seed: seedBase + 3)
          default:
            gRaw = packIQ4XS(numExperts * interDim, inDim, seed: seedBase + 2)
            uRaw = packIQ4XS(numExperts * interDim, inDim, seed: seedBase + 3)
          }
          let gStride = gRaw.count / numExperts
          let uStride = uRaw.count / numExperts
          let dStride = dRaw.count / numExperts

          var logits = [Float](repeating: -20.0, count: seqLen * numExperts)
          for t in 0..<seqLen {
            let (e0, e1) = assignments[t]
            logits[t * numExperts + e0] = 2.0
            logits[t * numExperts + e1] = 1.0
          }

          let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([seqLen, inDim]))
          let gpuLogits = try gpu.uploadFloat32(
            logits, shape: try TensorShape([seqLen, numExperts]))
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
                  quantFormat: fmt, byteOffset: e * gStride)
              }))
          let uMat = try #require(
            ExpertMatrix(
              (0..<numExperts).map { e in
                try MatrixWeightView(
                  buffer: uBuf, outFeatures: interDim, inFeatures: inDim,
                  quantFormat: fmt, byteOffset: e * uStride)
              }))
          let dMat = try #require(
            ExpertMatrix(
              (0..<numExperts).map { e in
                try MatrixWeightView(
                  buffer: dBuf, outFeatures: outDim, inFeatures: interDim,
                  quantFormat: .ggmlQ5K, byteOffset: e * dStride)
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
          let cpuLogits = try cpu.uploadFloat32(
            logits, shape: try TensorShape([seqLen, numExperts]))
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
            let xC = try cpu.uploadFloat32(tokX, shape: try TensorShape([1, inDim]))
            let gOutC = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
            let uOutC = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
            let actC = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
            let dOutC = try cpu.allocateTensor(shape: try TensorShape([1, outDim]))
            defer {
              cpu.release(xC.buffer)
              cpu.release(gOutC.buffer)
              cpu.release(uOutC.buffer)
              cpu.release(actC.buffer)
              cpu.release(dOutC.buffer)
            }
            for k in 0..<topK {
              let eid = topk.indices[t * topK + k]
              let w = topk.weights[t * topK + k]
              let gView = try MatrixWeightView(
                buffer: gBufC, outFeatures: interDim, inFeatures: inDim,
                quantFormat: fmt, byteOffset: eid * gStride)
              let uView = try MatrixWeightView(
                buffer: uBufC, outFeatures: interDim, inFeatures: inDim,
                quantFormat: fmt, byteOffset: eid * uStride)
              let dView = try MatrixWeightView(
                buffer: dBufC, outFeatures: outDim, inFeatures: interDim,
                quantFormat: .ggmlQ5K, byteOffset: eid * dStride)
              try cpu.linear(input: xC, weight: gView, output: gOutC)
              try cpu.linear(input: xC, weight: uView, output: uOutC)
              try cpu.siluMul(gate: gOutC, up: uOutC, output: actC)
              try cpu.linear(input: actC, weight: dView, output: dOutC)
              let dVals = try cpu.downloadFloat32(dOutC)
              for c in 0..<outDim {
                expected[t * outDim + c] += w * dVals[c]
              }
            }
          }

          var maxDiff: Float = 0
          for i in 0..<expected.count {
            #expect(!got[i].isNaN, "\(label) seq=\(seqLen) produced NaN at \(i)")
            maxDiff = max(maxDiff, abs(got[i] - expected[i]))
          }
          #expect(maxDiff < 0.05, "\(label) seq=\(seqLen) maxDiff=\(maxDiff)")
        }
      }
    }
  }
#endif
