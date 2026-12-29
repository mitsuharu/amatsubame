import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 26-4 Batch-4 Dense/Sparse Split-K GQA-8 Tests")
  struct Phase26Batch4SplitKAndPrefillTests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.3) -> [Float] {
      var s = seed ^ 0x9E37_79B9_7F4A_7C15
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packF16(_ floats: [Float]) -> [UInt8] {
      var out = [UInt8](repeating: 0, count: floats.count * 2)
      for i in 0..<floats.count {
        let f16 = Float16Bits(floats[i]).bitPattern
        out[i * 2] = UInt8(f16 & 0xFF)
        out[i * 2 + 1] = UInt8(f16 >> 8)
      }
      return out
    }

    private func packQ8KV(_ src: [Float], tokens: Int, kvHeads: Int, headDim: Int) -> [UInt8] {
      let rowBytes = headDim + (headDim / 32) * 2
      var out = [UInt8](repeating: 0, count: tokens * kvHeads * rowBytes)
      out.withUnsafeMutableBytes { raw in
        let dst = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
        for t in 0..<tokens {
          for h in 0..<kvHeads {
            let srcBase = (t * kvHeads + h) * headDim
            let dstPtr = dst.advanced(by: (t * kvHeads + h) * rowBytes)
            let blocks = headDim / 32
            let scalePtr = dstPtr.advanced(by: headDim)
            for b in 0..<blocks {
              var maxAbs: Float = 0
              for i in 0..<32 { maxAbs = max(maxAbs, abs(src[srcBase + b * 32 + i])) }
              let d: Float = maxAbs > 0 ? maxAbs / 127.0 : 0
              let invD: Float = d > 0 ? 1.0 / d : 0
              let d16 = Float16Bits(d).bitPattern
              scalePtr[b * 2] = UInt8(d16 & 0xFF)
              scalePtr[b * 2 + 1] = UInt8(d16 >> 8)
              for i in 0..<32 {
                let q = max(-127, min(127, Int(round(src[srcBase + b * 32 + i] * invD))))
                dstPtr[b * 32 + i] = UInt8(bitPattern: Int8(q))
              }
            }
          }
        }
      }
      return out
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
      guard a.count == b.count else { return .infinity }
      var m: Float = 0
      for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > m { m = d }
      }
      return m
    }

    @Test("Batch-4（seqLen=2..4）Dense Split-K GQA-8（FP16 / Q8_0 KV・短〜長文・<32 境界）が CPU と一致する")
    func batch4DenseSplitKGQA8MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let numQHeads = 16
      let numKVHeads = 2
      let headDim = 256
      let scale: Float = 1.0 / sqrtf(Float(headDim))

      // (seqLen, pastLen):
      // - pastLen=10: validKeyCount=11 < 32（gqa_attention_gqa8 経路、seqLen=2..3 のスカラー転落解消確認）
      // - pastLen=40: 短文 Split-K (numSplits=3..4)
      // - pastLen=140: 中距離 Split-K (numSplits=5)
      // - pastLen=540: 長文 Split-K (numSplits=8)
      let cases: [(Int, Int)] = [
        (2, 10),
        (3, 10),
        (2, 40),
        (3, 40),
        (4, 40),
        (3, 140),
        (4, 540),
      ]

      for (idx, (seqLen, pastLen)) in cases.enumerated() {
        let totalKVLen = pastLen + seqLen
        let qVals = makeFloatData(
          seqLen * numQHeads * headDim, seed: UInt64(9100 + idx), scale: 0.4)
        let kVals = makeFloatData(
          totalKVLen * numKVHeads * headDim, seed: UInt64(9200 + idx), scale: 0.35)
        let vVals = makeFloatData(
          totalKVLen * numKVHeads * headDim, seed: UInt64(9300 + idx), scale: 0.35)

        let qCPU = try cpu.uploadFloat32(
          qVals, shape: try TensorShape([seqLen, numQHeads, headDim]))
        let kCPU = try cpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let vCPU = try cpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let outCPU = try cpu.allocateTensor(shape: try TensorShape([seqLen, numQHeads, headDim]))
        defer {
          cpu.release(qCPU.buffer)
          cpu.release(kCPU.buffer)
          cpu.release(vCPU.buffer)
          cpu.release(outCPU.buffer)
        }
        try cpu.causalGQAAttention(
          q: qCPU, k: kCPU, v: vCPU, pastLen: pastLen, scale: scale, output: outCPU)
        let expected = try cpu.downloadFloat32(outCPU)

        let qGPU = try gpu.uploadFloat32(
          qVals, shape: try TensorShape([seqLen, numQHeads, headDim]))
        let outGPU = try gpu.allocateTensor(shape: try TensorShape([seqLen, numQHeads, headDim]))
        defer {
          gpu.release(qGPU.buffer)
          gpu.release(outGPU.buffer)
        }

        // FP16 KV
        let kF16Bytes = packF16(kVals)
        let vF16Bytes = packF16(vVals)
        let kF16Buf = try gpu.allocate(bytes: kF16Bytes.count, usage: .storage)
        let vF16Buf = try gpu.allocate(bytes: vF16Bytes.count, usage: .storage)
        defer {
          gpu.release(kF16Buf)
          gpu.release(vF16Buf)
        }
        try kF16Bytes.withUnsafeBytes { try gpu.upload($0, to: kF16Buf, offset: 0) }
        try vF16Bytes.withUnsafeBytes { try gpu.upload($0, to: vF16Buf, offset: 0) }
        let kF16View = try TensorView(
          buffer: kF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16
        )
        let vF16View = try TensorView(
          buffer: vF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16
        )
        try gpu.causalGQAAttention(
          q: qGPU, k: kF16View, v: vF16View, pastLen: pastLen, scale: scale, output: outGPU)
        let gotF16 = try gpu.downloadFloat32(outGPU)
        let errF16 = maxAbsDiff(gotF16, expected)
        #expect(
          errF16 < 2e-3,
          "Batch-\(seqLen) FP16 Dense Split-K pastLen=\(pastLen) maxAbsDiff=\(errF16)"
        )

        // Q8_0 KV
        let kQ8Bytes = packQ8KV(kVals, tokens: totalKVLen, kvHeads: numKVHeads, headDim: headDim)
        let vQ8Bytes = packQ8KV(vVals, tokens: totalKVLen, kvHeads: numKVHeads, headDim: headDim)
        let kQ8Buf = try gpu.allocate(bytes: kQ8Bytes.count, usage: .storage)
        let vQ8Buf = try gpu.allocate(bytes: vQ8Bytes.count, usage: .storage)
        defer {
          gpu.release(kQ8Buf)
          gpu.release(vQ8Buf)
        }
        try kQ8Bytes.withUnsafeBytes { try gpu.upload($0, to: kQ8Buf, offset: 0) }
        try vQ8Bytes.withUnsafeBytes { try gpu.upload($0, to: vQ8Buf, offset: 0) }
        let kQ8View = try TensorView(
          buffer: kQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]), dtype: .int8)
        let vQ8View = try TensorView(
          buffer: vQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]), dtype: .int8)
        try gpu.causalGQAAttention(
          q: qGPU, k: kQ8View, v: vQ8View, pastLen: pastLen, scale: scale, output: outGPU)
        let gotQ8 = try gpu.downloadFloat32(outGPU)
        let errQ8 = maxAbsDiff(gotQ8, expected)
        #expect(
          errQ8 < 2e-2,
          "Batch-\(seqLen) Q8_0 Dense Split-K pastLen=\(pastLen) maxAbsDiff=\(errQ8)"
        )
      }
    }

    @Test("Batch-4（seqLen=2..4）Sparse Split-K GQA-8（FP16 / Q8_0 KV・グループ境界跨ぎ）が CPU と一致する")
    func batch4SparseSplitKGQA8MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let numQHeads = 16
      let numKVHeads = 2
      let headDim = 256
      let idxNumHeads = 4
      let idxNumKVHeads = 1
      let idxHeadDim = 128
      let scale: Float = 1.0 / sqrtf(Float(headDim))

      // pastLen=638, seqLen=4 -> tokValidTokens = 639, 640, 641, 642
      // compressRatio=4 のグループ境界（640）をバッチ内で跨ぐケースを厳密検証する。
      typealias SparseBatchCase = (
        label: String, seqLen: Int, pastLen: Int, budget: Int, ratio: Int, kvQ8: Bool
      )
      let cases: [SparseBatchCase] = [
        ("seq2_f16_boundary", 2, 638, 512, 4, false),
        ("seq3_f16_boundary", 3, 638, 512, 4, false),
        ("seq4_f16_boundary", 4, 638, 512, 4, false),
        ("seq4_q8_boundary", 4, 638, 512, 4, true),
        ("seq3_f16_ratio3", 3, 660, 540, 3, false),
      ]

      for (ci, c) in cases.enumerated() {
        let totalKV = c.pastLen + c.seqLen
        let maxGroups = totalKV / c.ratio

        let qF = makeFloatData(c.seqLen * numQHeads * headDim, seed: UInt64(9400 + ci), scale: 0.4)
        let kF = makeFloatData(
          totalKV * numKVHeads * headDim, seed: UInt64(9500 + ci), scale: 0.25)
        let vF = makeFloatData(
          totalKV * numKVHeads * headDim, seed: UInt64(9600 + ci), scale: 0.25)
        let idxQF = makeFloatData(
          c.seqLen * idxNumHeads * idxHeadDim, seed: UInt64(9700 + ci), scale: 0.4)
        let idxGroupKF = makeFloatData(
          maxGroups * idxNumKVHeads * idxHeadDim, seed: UInt64(9800 + ci), scale: 0.3)

        let qG = try gpu.uploadFloat32(
          qF, shape: try TensorShape([c.seqLen, numQHeads, headDim]))
        let idxQG = try gpu.uploadFloat32(
          idxQF, shape: try TensorShape([c.seqLen, idxNumHeads, idxHeadDim]))
        let idxKG = try gpu.uploadFloat32(
          idxGroupKF, shape: try TensorShape([maxGroups, idxNumKVHeads, idxHeadDim]))
        let outG = try gpu.allocateTensor(shape: try TensorShape([c.seqLen, numQHeads, headDim]))
        defer {
          gpu.release(qG.buffer)
          gpu.release(idxQG.buffer)
          gpu.release(idxKG.buffer)
          gpu.release(outG.buffer)
        }

        let kG: TensorView
        let vG: TensorView
        if c.kvQ8 {
          let kBytes = packQ8KV(kF, tokens: totalKV, kvHeads: numKVHeads, headDim: headDim)
          let vBytes = packQ8KV(vF, tokens: totalKV, kvHeads: numKVHeads, headDim: headDim)
          let kBuf = try gpu.allocate(bytes: kBytes.count, usage: .storage)
          let vBuf = try gpu.allocate(bytes: vBytes.count, usage: .storage)
          try kBytes.withUnsafeBytes { try gpu.upload($0, to: kBuf, offset: 0) }
          try vBytes.withUnsafeBytes { try gpu.upload($0, to: vBuf, offset: 0) }
          kG = try TensorView(
            buffer: kBuf, shape: try TensorShape([totalKV, numKVHeads, headDim]), dtype: .int8)
          vG = try TensorView(
            buffer: vBuf, shape: try TensorShape([totalKV, numKVHeads, headDim]), dtype: .int8)
        } else {
          let kBytes = packF16(kF)
          let vBytes = packF16(vF)
          let kBuf = try gpu.allocate(bytes: kBytes.count, usage: .storage)
          let vBuf = try gpu.allocate(bytes: vBytes.count, usage: .storage)
          try kBytes.withUnsafeBytes { try gpu.upload($0, to: kBuf, offset: 0) }
          try vBytes.withUnsafeBytes { try gpu.upload($0, to: vBuf, offset: 0) }
          kG = try TensorView(
            buffer: kBuf, shape: try TensorShape([totalKV, numKVHeads, headDim]), dtype: .float16)
          vG = try TensorView(
            buffer: vBuf, shape: try TensorShape([totalKV, numKVHeads, headDim]), dtype: .float16)
        }
        defer {
          gpu.release(kG.buffer)
          gpu.release(vG.buffer)
        }

        try gpu.sparseCausalGQAAttention(
          q: qG,
          k: kG,
          v: vG,
          indexerQ: idxQG,
          indexerGroupK: idxKG,
          pastLen: c.pastLen,
          scale: scale,
          budget: c.budget,
          compressRatio: c.ratio,
          output: outG
        )
        let got = try gpu.downloadFloat32(outG)

        // CPU 参照計算（各トークン tok=0..<seqLen ごとに独立算出）
        let invScale = 1.0 / (Float(idxNumHeads) * sqrtf(Float(idxHeadDim)))
        let qTokStride = numQHeads * headDim
        let kvTokStride = numKVHeads * headDim
        let idxQTokStride = idxNumHeads * idxHeadDim
        for tok in 0..<c.seqLen {
          var groupScores = [Float](repeating: 0, count: maxGroups)
          let qIdxBase = tok * idxQTokStride
          for g in 0..<maxGroups {
            var sum: Float = 0
            for h in 0..<idxNumHeads {
              var dot: Float = 0
              for d in 0..<idxHeadDim {
                dot += idxQF[qIdxBase + h * idxHeadDim + d] * idxGroupKF[g * idxHeadDim + d]
              }
              if dot > 0 { sum += dot }
            }
            groupScores[g] = sum * invScale
          }
          let selected = LightningIndexerSelector.selectCausalTokenIndices(
            groupScores: groupScores,
            queryPosition: c.pastLen + tok,
            totalKVLen: totalKV,
            budget: c.budget,
            compressRatio: c.ratio
          )
          var sparseK = [Float](repeating: 0, count: selected.count * kvTokStride)
          var sparseV = [Float](repeating: 0, count: selected.count * kvTokStride)
          for (si, origIdx) in selected.enumerated() {
            let srcBase = origIdx * kvTokStride
            let dstBase = si * kvTokStride
            for j in 0..<kvTokStride {
              sparseK[dstBase + j] = kF[srcBase + j]
              sparseV[dstBase + j] = vF[srcBase + j]
            }
          }
          let tokQ = Array(qF[(tok * qTokStride)..<((tok + 1) * qTokStride)])
          let qC = try cpu.uploadFloat32(tokQ, shape: try TensorShape([1, numQHeads, headDim]))
          let kC = try cpu.uploadFloat32(
            sparseK, shape: try TensorShape([selected.count, numKVHeads, headDim]))
          let vC = try cpu.uploadFloat32(
            sparseV, shape: try TensorShape([selected.count, numKVHeads, headDim]))
          let oC = try cpu.allocateTensor(shape: try TensorShape([1, numQHeads, headDim]))
          defer {
            cpu.release(qC.buffer)
            cpu.release(kC.buffer)
            cpu.release(vC.buffer)
            cpu.release(oC.buffer)
          }
          try cpu.causalGQAAttention(
            q: qC, k: kC, v: vC, pastLen: selected.count - 1, scale: scale, output: oC)
          let expectedTok = try cpu.downloadFloat32(oC)
          let gotTok = Array(got[(tok * qTokStride)..<((tok + 1) * qTokStride)])
          let err = maxAbsDiff(gotTok, expectedTok)
          let tol: Float = c.kvQ8 ? 2e-2 : 2e-3
          #expect(err < tol, "\(c.label) tok=\(tok) maxAbsDiff=\(err)")
        }
      }
    }
  }
#endif
