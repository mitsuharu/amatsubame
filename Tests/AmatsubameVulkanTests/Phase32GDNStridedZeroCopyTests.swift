import AmatsubameBackend
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 32-4 GDN QKVZ+BA Strided Zero-Copy Gate Tests")
  struct Phase32GDNStridedZeroCopyTests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.5) -> [Float] {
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

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
      precondition(a.count == b.count)
      var m: Float = 0
      for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > m { m = d }
      }
      return m
    }

    @Test("Strided gdn_rmsnorm_silu_mul (FP32 & Q8_1 fused Linear, SiLU & Sigmoid) matches dense z")
    func testStridedGDNRMSNormGateParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let backend = try VulkanBackend(enableValidation: true)

      let numVHeads = 4
      let headVDim = 128
      let valueDim = numVHeads * headVDim
      let convDim = valueDim * 2
      let hiddenSize = 256
      let outWBytes = packQ80(hiddenSize, valueDim, seed: 32401)
      let outWBuf = try backend.allocate(bytes: outWBytes.count, usage: .weights)
      try outWBytes.withUnsafeBytes { try backend.upload($0, to: outWBuf, offset: 0) }
      let outProj = try MatrixWeightView(
        buffer: outWBuf,
        outFeatures: hiddenSize,
        inFeatures: valueDim,
        quantFormat: .ggmlQ80
      )
      let normW = makeFloatData(headVDim, seed: 32402, scale: 0.8)
      let normWView = try backend.uploadFloat32(normW, shape: try TensorShape([headVDim]))
      defer {
        backend.release(outWBuf)
        backend.release(normWView.buffer)
      }

      // 両結合レイアウト: [seq, convDim+valueDim] (UD-IQ2_M 相当) と [seq, convDim+valueDim+2*numVHeads] (UD-Q4_K_M 相当)
      for extraCols in [0, numVHeads * 2] {
        let tokenStride = convDim + valueDim + extraCols
        for seqLen in [2, 3, 4] {
          let normShape = try TensorShape([seqLen * numVHeads, headVDim])
          let coreData = makeFloatData(seqLen * valueDim, seed: UInt64(32410 + seqLen + extraCols))
          let zData = makeFloatData(seqLen * valueDim, seed: UInt64(32420 + seqLen + extraCols))
          var combined = [Float](repeating: -9.5, count: seqLen * tokenStride)
          for t in 0..<seqLen {
            let dstBase = t * tokenStride + convDim
            for i in 0..<valueDim {
              combined[dstBase + i] = zData[t * valueDim + i]
            }
          }

          let coreView = try backend.uploadFloat32(coreData, shape: normShape)
          let denseZView = try backend.uploadFloat32(zData, shape: normShape)
          let combinedView = try backend.uploadFloat32(
            combined, shape: try TensorShape([seqLen, tokenStride]))
          let stridedZView = try TensorView(
            buffer: combinedView.buffer,
            shape: normShape,
            dtype: .float32,
            byteOffset: combinedView.byteOffset + convDim * 4
          )
          defer {
            backend.release(coreView.buffer)
            backend.release(denseZView.buffer)
            backend.release(combinedView.buffer)
          }

          for useSigmoid in [false, true] {
            // 1. FP32 出力（gdn_rmsnorm_silu_mul_vec4 / scalar 両方を環境に応じて検証）
            let refFP32 = try backend.allocateTensor(shape: normShape)
            let stridedFP32 = try backend.allocateTensor(shape: normShape)
            defer {
              backend.release(refFP32.buffer)
              backend.release(stridedFP32.buffer)
            }
            if useSigmoid {
              try backend.rmsNormSigmoidMul(
                input: coreView, weight: normWView, gate: denseZView,
                eps: 1e-6, weightOffset: 0.0, output: refFP32)
              try backend.rmsNormSigmoidMul(
                input: coreView, weight: normWView, gate: stridedZView,
                gateHeadsPerToken: numVHeads, gateTokenStride: tokenStride,
                eps: 1e-6, weightOffset: 0.0, output: stridedFP32)
            } else {
              try backend.rmsNormSiLUMul(
                input: coreView, weight: normWView, gate: denseZView,
                eps: 1e-6, weightOffset: 0.0, output: refFP32)
              try backend.rmsNormSiLUMul(
                input: coreView, weight: normWView, gate: stridedZView,
                gateHeadsPerToken: numVHeads, gateTokenStride: tokenStride,
                eps: 1e-6, weightOffset: 0.0, output: stridedFP32)
            }
            let fp32Diff = maxAbsDiff(
              try backend.downloadFloat32(refFP32), try backend.downloadFloat32(stridedFP32))
            #expect(fp32Diff == 0.0, "FP32 diff=\(fp32Diff) seq=\(seqLen) sig=\(useSigmoid)")

            // 2. Q8_1 直接出力 + outProj 融合（gdn_rmsnorm_silu_mul_vec4_q81）
            let refLin = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
            let stridedLin = try backend.allocateTensor(
              shape: try TensorShape([seqLen, hiddenSize]))
            defer {
              backend.release(refLin.buffer)
              backend.release(stridedLin.buffer)
            }
            let usedRef = try backend.tryRMSNormSiLUMulLinear(
              input: coreView, weight: normWView, gate: denseZView,
              eps: 1e-6, weightOffset: 0.0, useSigmoid: useSigmoid,
              outProj: outProj, output: refLin)
            let usedStrided = try backend.tryRMSNormSiLUMulLinear(
              input: coreView, weight: normWView, gate: stridedZView,
              gateHeadsPerToken: numVHeads, gateTokenStride: tokenStride,
              eps: 1e-6, weightOffset: 0.0, useSigmoid: useSigmoid,
              outProj: outProj, output: stridedLin)
            #expect(usedRef == usedStrided)
            if usedRef {
              let linDiff = maxAbsDiff(
                try backend.downloadFloat32(refLin), try backend.downloadFloat32(stridedLin))
              #expect(linDiff == 0.0, "Q81 linear diff=\(linDiff) seq=\(seqLen) sig=\(useSigmoid)")
            }
          }
        }
      }
    }
  }
#endif
