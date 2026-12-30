import AmatsubameBackend
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 32-1 HyperConnection Strided Zero-Copy Combined Output Tests")
  struct Phase32HCStridedZeroCopyTests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.4) -> [Float] {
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

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
      precondition(a.count == b.count)
      var m: Float = 0
      for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > m { m = d }
      }
      return m
    }

    @Test("ストライド結合出力（rowStride=260）の HC Up ＆ StreamInject(+RMSNorm) が splitLastDim と一致")
    func testStridedHCMatchesSplitLastDimReference() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let hcCount = 4
      let inDim = 256
      let combinedCols = inDim + hcCount
      let hiddenSize = 2048
      let hcWidth = hcCount * hiddenSize
      let invHcCount: Float = 1.0 / Float(hcCount)
      let expectWave32 = gpu.device.supportsWave32
      let expectQ81 = expectWave32 && gpu.device.integerDotProduct4x8Enabled

      let formats: [(String, QuantFormat)] = [("Q8_0", .ggmlQ80), ("Q6_K", .ggmlQ6K)]
      for (fi, (label, fmt)) in formats.enumerated() {
        let wBytes =
          (fmt == .ggmlQ80)
          ? packQ80(hcWidth, inDim, seed: UInt64(32100 + fi))
          : packQ6K(hcWidth, inDim, seed: UInt64(32100 + fi))
        let wBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        defer { gpu.release(wBuf) }
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: wBuf, offset: 0) }
        let upWeight = try MatrixWeightView(
          buffer: wBuf, outFeatures: hcWidth, inFeatures: inDim, quantFormat: fmt, byteOffset: 0)

        for seqLen in [2, 3, 4] {
          let combinedHost = makeFloatData(
            seqLen * combinedCols, seed: UInt64(32110 + fi * 100 + seqLen), scale: 0.8)
          let normedHost = makeFloatData(
            seqLen * hcWidth, seed: UInt64(32120 + fi * 100 + seqLen), scale: 0.5)
          let residualHost = makeFloatData(
            seqLen * hcWidth, seed: UInt64(32130 + fi * 100 + seqLen), scale: 0.5)
          let blockHost = makeFloatData(
            seqLen * hiddenSize, seed: UInt64(32140 + fi * 100 + seqLen), scale: 0.5)
          let normWHost = makeFloatData(
            hcWidth, seed: UInt64(32150 + fi * 100 + seqLen), scale: 0.3)

          let combinedView = try gpu.uploadFloat32(
            combinedHost, shape: try TensorShape([seqLen, combinedCols]))
          let normedView = try gpu.uploadFloat32(
            normedHost, shape: try TensorShape([seqLen, hcWidth]))
          let residualView = try gpu.uploadFloat32(
            residualHost, shape: try TensorShape([seqLen, hcWidth]))
          let blockView = try gpu.uploadFloat32(
            blockHost, shape: try TensorShape([seqLen, hiddenSize]))
          let normWView = try gpu.uploadFloat32(
            normWHost, shape: try TensorShape([hcWidth]))
          let splitDown = try gpu.allocateTensor(shape: try TensorShape([seqLen, inDim]))
          let splitInject = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcCount]))
          let refMixed = try gpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
          let stridedMixed = try gpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
          let refQ81Mixed = try gpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
          let stridedQ81Mixed = try gpu.allocateTensor(
            shape: try TensorShape([seqLen, hiddenSize]))
          let refInjectOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
          let stridedInjectOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
          let refResOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
          let refNormOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
          let stridedResOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
          let stridedNormOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
          defer {
            gpu.release(combinedView.buffer)
            gpu.release(normedView.buffer)
            gpu.release(residualView.buffer)
            gpu.release(blockView.buffer)
            gpu.release(normWView.buffer)
            gpu.release(splitDown.buffer)
            gpu.release(splitInject.buffer)
            gpu.release(refMixed.buffer)
            gpu.release(stridedMixed.buffer)
            gpu.release(refQ81Mixed.buffer)
            gpu.release(stridedQ81Mixed.buffer)
            gpu.release(refInjectOut.buffer)
            gpu.release(stridedInjectOut.buffer)
            gpu.release(refResOut.buffer)
            gpu.release(refNormOut.buffer)
            gpu.release(stridedResOut.buffer)
            gpu.release(stridedNormOut.buffer)
          }

          try gpu.splitLastDim(
            input: combinedView, firstCols: inDim, firstSiluScale: invHcCount,
            first: splitDown, second: splitInject)
          try gpu.hyperConnectionUpSigmoidMulMean(
            downInput: splitDown, downScale: 0.0, upWeight: upWeight,
            normed: normedView, hcCount: hcCount, output: refMixed)
          let refFP32 = try gpu.downloadFloat32(refMixed)

          // (1) Strided FP32 HC Up
          let ranFP32 = try gpu.tryHyperConnectionUpSigmoidMulMeanStrided(
            combinedInput: combinedView, inFeatures: inDim, downScale: invHcCount,
            upWeight: upWeight, normed: normedView, hcCount: hcCount, output: stridedMixed)
          #expect(ranFP32 == expectWave32)
          if ranFP32 {
            let gotFP32 = try gpu.downloadFloat32(stridedMixed)
            let diff = maxAbsDiff(refFP32, gotFP32)
            #expect(diff == 0.0, "\(label) seq=\(seqLen) strided FP32 diff=\(diff)")
          }

          // (2) Strided FP32+Q8_1 HC Up vs splitLastDim + contiguous FP32+Q8_1 HC Up
          let refQBufOpt = try gpu.hyperConnectionUpSigmoidMulMeanWithQ81(
            downInput: splitDown, downScale: 0.0, upWeight: upWeight,
            normed: normedView, hcCount: hcCount, output: refQ81Mixed)
          let qBufOpt = try gpu.hyperConnectionUpSigmoidMulMeanWithQ81Strided(
            combinedInput: combinedView, inFeatures: inDim, downScale: invHcCount,
            upWeight: upWeight, normed: normedView, hcCount: hcCount, output: stridedQ81Mixed)
          #expect((qBufOpt != nil) == expectQ81)
          if let qBuf = qBufOpt, let refQBuf = refQBufOpt {
            defer { gpu.release(qBuf) }
            defer { gpu.release(refQBuf) }
            let refQ81FP32 = try gpu.downloadFloat32(refQ81Mixed)
            let gotFP32 = try gpu.downloadFloat32(stridedQ81Mixed)
            let diff = maxAbsDiff(refQ81FP32, gotFP32)
            #expect(diff == 0.0, "\(label) seq=\(seqLen) strided Q81 FP32 diff=\(diff)")

            var gotQ = [UInt8](repeating: 0, count: seqLen * (hiddenSize / 32) * 40)
            var refQ = [UInt8](repeating: 0, count: seqLen * (hiddenSize / 32) * 40)
            try gotQ.withUnsafeMutableBytes { try gpu.download(from: qBuf, offset: 0, into: $0) }
            try refQ.withUnsafeMutableBytes { try gpu.download(from: refQBuf, offset: 0, into: $0) }
            #expect(gotQ == refQ, "\(label) seq=\(seqLen) strided Q8_1 mismatch")
          }

          // (3) Strided StreamInject & StreamInjectAndRMSNorm
          let stridedInjectView = try TensorView(
            buffer: combinedView.buffer,
            shape: try TensorShape([seqLen, hcCount]),
            dtype: .float32,
            byteOffset: combinedView.byteOffset + inDim * 4
          )
          try gpu.hyperConnectionStreamInject(
            residual: residualView, blockOutput: blockView, injectionWeights: splitInject,
            preScale: invHcCount, postScale: 2.0, output: refInjectOut)
          try gpu.hyperConnectionStreamInject(
            residual: residualView, blockOutput: blockView, injectionWeights: stridedInjectView,
            injectionWeightRowStride: combinedCols, preScale: invHcCount, postScale: 2.0,
            output: stridedInjectOut)
          let injDiff = maxAbsDiff(
            try gpu.downloadFloat32(refInjectOut),
            try gpu.downloadFloat32(stridedInjectOut))
          #expect(injDiff == 0.0, "\(label) seq=\(seqLen) strided inject diff=\(injDiff)")

          try gpu.hyperConnectionStreamInjectAndRMSNorm(
            residual: residualView, blockOutput: blockView, injectionWeights: splitInject,
            preScale: invHcCount, postScale: 2.0, normWeight: normWView, eps: 1e-6,
            weightOffset: 1.0, outResidual: refResOut, outNormed: refNormOut)
          try gpu.hyperConnectionStreamInjectAndRMSNorm(
            residual: residualView, blockOutput: blockView, injectionWeights: stridedInjectView,
            injectionWeightRowStride: combinedCols, preScale: invHcCount, postScale: 2.0,
            normWeight: normWView, eps: 1e-6, weightOffset: 1.0,
            outResidual: stridedResOut, outNormed: stridedNormOut)
          let resDiff = maxAbsDiff(
            try gpu.downloadFloat32(refResOut),
            try gpu.downloadFloat32(stridedResOut))
          let normDiff = maxAbsDiff(
            try gpu.downloadFloat32(refNormOut),
            try gpu.downloadFloat32(stridedNormOut))
          #expect(resDiff == 0.0, "\(label) seq=\(seqLen) strided res diff=\(resDiff)")
          #expect(normDiff == 0.0, "\(label) seq=\(seqLen) strided norm diff=\(normDiff)")
        }
      }
    }
  }
#endif
