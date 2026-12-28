import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 24-4 Long-Context Decode (d=4096), Stream-Compaction Select & BF16/F16 vec4 Tests")
  struct Phase24LongContextDecodeTests {
    private func makeFloatData(_ count: Int, seed: UInt64 = 42, scale: Float = 0.25) -> [Float] {
      var s = seed
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packBF16(_ floats: [Float]) -> [UInt8] {
      var out = [UInt8](repeating: 0, count: floats.count * 2)
      for i in 0..<floats.count {
        let bits = floats[i].bitPattern
        let bf16 = UInt16(truncatingIfNeeded: bits >> 16)
        out[i * 2] = UInt8(bf16 & 0xFF)
        out[i * 2 + 1] = UInt8(bf16 >> 8)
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

    @Test("linear_bf16_f16_vec4 が BF16/F16・rows=1..4・奇数出力次元で CPU と厳密一致する")
    func testLinearBF16F16Vec4Parity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      for dtype in [DType.bfloat16, DType.float16] {
        for (outF, inF) in [(127, 256), (640, 2048)] {
          let wFloats = makeFloatData(outF * inF, seed: UInt64(2900 + outF), scale: 0.3)
          let wBytes = (dtype == .bfloat16) ? packBF16(wFloats) : packF16(wFloats)
          let fmt: QuantFormat = .none(dtype)

          let wG = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          defer { gpu.release(wG) }
          try wBytes.withUnsafeBytes { try gpu.upload($0, to: wG, offset: 0) }
          let wViewG = try MatrixWeightView(
            buffer: wG, outFeatures: outF, inFeatures: inF, quantFormat: fmt)

          let wC = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          defer { cpu.release(wC) }
          try wBytes.withUnsafeBytes { try cpu.upload($0, to: wC, offset: 0) }
          let wViewC = try MatrixWeightView(
            buffer: wC, outFeatures: outF, inFeatures: inF, quantFormat: fmt)

          for rows in [1, 2, 4] {
            let xF = makeFloatData(rows * inF, seed: UInt64(2950 + rows * 7 + outF), scale: 0.5)
            let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
            defer { gpu.release(xG.buffer) }
            let yG = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
            defer { gpu.release(yG.buffer) }
            try gpu.linear(input: xG, weight: wViewG, output: yG)
            let got = try gpu.downloadFloat32(yG)

            let xC = try cpu.uploadFloat32(xF, shape: try TensorShape([rows, inF]))
            defer { cpu.release(xC.buffer) }
            let yC = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
            defer { cpu.release(yC.buffer) }
            try cpu.linear(input: xC, weight: wViewC, output: yC)
            let expected = try cpu.downloadFloat32(yC)

            var maxDiff: Float = 0
            for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
            #expect(
              maxDiff < 5e-4,
              "linear_bf16_f16_vec4 \(dtype) [\(rows)x\(outF)x\(inF)] maxDiff=\(maxDiff)"
            )
          }
        }
      }
    }

    @Test(
      "長コンテキスト（d=4096 及び d=4600 超）の Sparse Split-K（FP16/Q8 KV・4 グループスコア・ストリームコンパクション選択・vec4 Stage2）が CPU と一致する"
    )
    func testLongContextSparseDecodeParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let numQHeads = 16
      let numKVHeads = 2
      let headDim = 256
      let idxNumHeads = 4
      let idxNumKVHeads = 1
      let idxHeadDim = 128
      let scale: Float = 1.0 / sqrtf(Float(headDim))

      // ケース 1: d=4096 (causalCompleteGroups=1024, レジスタキャッシュ経路, FP16 KV)
      // ケース 2: d=4099 (未完末尾 3 トークン付き, Q8 KV)
      // ケース 3: d=4608 (causalCompleteGroups=1152 > 1024 マルチチャンク経路, FP16 KV)
      // ケース 4: d=2100 (compressRatio=3 非 2 冪フォールバック, FP16 KV)
      typealias SparseCase = (
        label: String, totalKV: Int, budget: Int, ratio: Int, kvQ8: Bool, tieMode: Bool
      )
      let cases: [SparseCase] = [
        ("d4096_f16", 4096, 2048, 4, false, false),
        ("d4099_q8_ties", 4099, 2048, 4, true, true),
        ("d4608_multichunk_f16", 4608, 2048, 4, false, true),
        ("d2100_ratio3_f16", 2100, 600, 3, false, false),
      ]

      for (ci, c) in cases.enumerated() {
        let pastLen = c.totalKV - 1
        let maxGroups = c.totalKV / c.ratio

        let qF = makeFloatData(numQHeads * headDim, seed: UInt64(3000 + ci), scale: 0.4)
        let kF = makeFloatData(
          c.totalKV * numKVHeads * headDim, seed: UInt64(3100 + ci), scale: 0.25)
        let vF = makeFloatData(
          c.totalKV * numKVHeads * headDim, seed: UInt64(3200 + ci), scale: 0.25)
        let idxQF = makeFloatData(idxNumHeads * idxHeadDim, seed: UInt64(3300 + ci), scale: 0.4)
        var idxGroupKF = makeFloatData(
          maxGroups * idxNumKVHeads * idxHeadDim, seed: UInt64(3400 + ci), scale: 0.3)
        if c.tieMode {
          // 大量の同点グループ（同一ベクトル）を混在させ、lhs < rhs 安定タイブレークを厳密検証する。
          let sharedVec = Array(idxGroupKF[0..<idxHeadDim])
          for g in stride(from: 0, to: maxGroups, by: 3) {
            for d in 0..<idxHeadDim {
              idxGroupKF[g * idxHeadDim + d] = sharedVec[d]
            }
          }
        }

        // GPU 入力準備
        let qG = try gpu.uploadFloat32(qF, shape: try TensorShape([1, numQHeads, headDim]))
        defer { gpu.release(qG.buffer) }
        let idxQG = try gpu.uploadFloat32(
          idxQF, shape: try TensorShape([1, idxNumHeads, idxHeadDim]))
        defer { gpu.release(idxQG.buffer) }
        let idxKG = try gpu.uploadFloat32(
          idxGroupKF, shape: try TensorShape([maxGroups, idxNumKVHeads, idxHeadDim]))
        defer { gpu.release(idxKG.buffer) }

        let kG: TensorView
        let vG: TensorView
        if c.kvQ8 {
          let kBytes = packQ8KV(kF, tokens: c.totalKV, kvHeads: numKVHeads, headDim: headDim)
          let vBytes = packQ8KV(vF, tokens: c.totalKV, kvHeads: numKVHeads, headDim: headDim)
          let kBuf = try gpu.allocate(bytes: kBytes.count, usage: .storage)
          let vBuf = try gpu.allocate(bytes: vBytes.count, usage: .storage)
          try kBytes.withUnsafeBytes { try gpu.upload($0, to: kBuf, offset: 0) }
          try vBytes.withUnsafeBytes { try gpu.upload($0, to: vBuf, offset: 0) }
          kG = try TensorView(
            buffer: kBuf, shape: try TensorShape([c.totalKV, numKVHeads, headDim]), dtype: .int8)
          vG = try TensorView(
            buffer: vBuf, shape: try TensorShape([c.totalKV, numKVHeads, headDim]), dtype: .int8)
        } else {
          let kBytes = packF16(kF)
          let vBytes = packF16(vF)
          let kBuf = try gpu.allocate(bytes: kBytes.count, usage: .storage)
          let vBuf = try gpu.allocate(bytes: vBytes.count, usage: .storage)
          try kBytes.withUnsafeBytes { try gpu.upload($0, to: kBuf, offset: 0) }
          try vBytes.withUnsafeBytes { try gpu.upload($0, to: vBuf, offset: 0) }
          kG = try TensorView(
            buffer: kBuf, shape: try TensorShape([c.totalKV, numKVHeads, headDim]), dtype: .float16)
          vG = try TensorView(
            buffer: vBuf, shape: try TensorShape([c.totalKV, numKVHeads, headDim]), dtype: .float16)
        }
        defer {
          gpu.release(kG.buffer)
          gpu.release(vG.buffer)
        }

        let outG = try gpu.allocateTensor(shape: try TensorShape([1, numQHeads, headDim]))
        defer { gpu.release(outG.buffer) }
        try gpu.sparseCausalGQAAttention(
          q: qG,
          k: kG,
          v: vG,
          indexerQ: idxQG,
          indexerGroupK: idxKG,
          pastLen: pastLen,
          scale: scale,
          budget: c.budget,
          compressRatio: c.ratio,
          output: outG
        )
        let got = try gpu.downloadFloat32(outG)

        // CPU 参照計算（LightningIndexerSelector + CPUBackend.causalGQAAttention）
        let invScale = 1.0 / (Float(idxNumHeads) * sqrtf(Float(idxHeadDim)))
        var groupScores = [Float](repeating: 0, count: maxGroups)
        for g in 0..<maxGroups {
          var sum: Float = 0
          for h in 0..<idxNumHeads {
            var dot: Float = 0
            for d in 0..<idxHeadDim {
              dot += idxQF[h * idxHeadDim + d] * idxGroupKF[g * idxHeadDim + d]
            }
            if dot > 0 { sum += dot }
          }
          groupScores[g] = sum * invScale
        }
        let selected = LightningIndexerSelector.selectCausalTokenIndices(
          groupScores: groupScores,
          queryPosition: pastLen,
          totalKVLen: c.totalKV,
          budget: c.budget,
          compressRatio: c.ratio
        )
        var sparseK = [Float](repeating: 0, count: selected.count * numKVHeads * headDim)
        var sparseV = [Float](repeating: 0, count: selected.count * numKVHeads * headDim)
        let strideKV = numKVHeads * headDim
        for (dstIdx, srcTok) in selected.enumerated() {
          for i in 0..<strideKV {
            sparseK[dstIdx * strideKV + i] = kF[srcTok * strideKV + i]
            sparseV[dstIdx * strideKV + i] = vF[srcTok * strideKV + i]
          }
        }

        let qC = try cpu.uploadFloat32(qF, shape: try TensorShape([1, numQHeads, headDim]))
        defer { cpu.release(qC.buffer) }
        let kC = try cpu.uploadFloat32(
          sparseK, shape: try TensorShape([selected.count, numKVHeads, headDim]))
        defer { cpu.release(kC.buffer) }
        let vC = try cpu.uploadFloat32(
          sparseV, shape: try TensorShape([selected.count, numKVHeads, headDim]))
        defer { cpu.release(vC.buffer) }
        let outC = try cpu.allocateTensor(shape: try TensorShape([1, numQHeads, headDim]))
        defer { cpu.release(outC.buffer) }
        try cpu.causalGQAAttention(
          q: qC, k: kC, v: vC, pastLen: selected.count - 1, scale: scale, output: outC)
        let expected = try cpu.downloadFloat32(outC)

        var maxDiff: Float = 0
        for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
        let tol: Float = c.kvQ8 ? 3e-2 : 3e-3
        #expect(maxDiff < tol, "Sparse Decode \(c.label) maxDiff=\(maxDiff) (tol=\(tol))")
      }
    }

    @Test("Dense Split-K Stage2 vec4（d=64/256/2048）が CPU と一致する")
    func testDenseSplitKStage2Vec4Parity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let numQHeads = 16
      let numKVHeads = 2
      let headDim = 256
      let scale: Float = 1.0 / sqrtf(Float(headDim))

      for totalKV in [64, 256, 2048] {
        let qF = makeFloatData(numQHeads * headDim, seed: UInt64(3500 + totalKV), scale: 0.35)
        let kF = makeFloatData(
          totalKV * numKVHeads * headDim, seed: UInt64(3600 + totalKV), scale: 0.25)
        let vF = makeFloatData(
          totalKV * numKVHeads * headDim, seed: UInt64(3700 + totalKV), scale: 0.25)

        let qG = try gpu.uploadFloat32(qF, shape: try TensorShape([1, numQHeads, headDim]))
        defer { gpu.release(qG.buffer) }
        let kBytes = packF16(kF)
        let vBytes = packF16(vF)
        let kBuf = try gpu.allocate(bytes: kBytes.count, usage: .storage)
        let vBuf = try gpu.allocate(bytes: vBytes.count, usage: .storage)
        defer {
          gpu.release(kBuf)
          gpu.release(vBuf)
        }
        try kBytes.withUnsafeBytes { try gpu.upload($0, to: kBuf, offset: 0) }
        try vBytes.withUnsafeBytes { try gpu.upload($0, to: vBuf, offset: 0) }
        let kG = try TensorView(
          buffer: kBuf, shape: try TensorShape([totalKV, numKVHeads, headDim]), dtype: .float16)
        let vG = try TensorView(
          buffer: vBuf, shape: try TensorShape([totalKV, numKVHeads, headDim]), dtype: .float16)
        let outG = try gpu.allocateTensor(shape: try TensorShape([1, numQHeads, headDim]))
        defer { gpu.release(outG.buffer) }
        try gpu.causalGQAAttention(
          q: qG, k: kG, v: vG, pastLen: totalKV - 1, scale: scale, output: outG)
        let got = try gpu.downloadFloat32(outG)

        let qC = try cpu.uploadFloat32(qF, shape: try TensorShape([1, numQHeads, headDim]))
        defer { cpu.release(qC.buffer) }
        let kC = try cpu.uploadFloat32(
          kF, shape: try TensorShape([totalKV, numKVHeads, headDim]))
        defer { cpu.release(kC.buffer) }
        let vC = try cpu.uploadFloat32(
          vF, shape: try TensorShape([totalKV, numKVHeads, headDim]))
        defer { cpu.release(vC.buffer) }
        let outC = try cpu.allocateTensor(shape: try TensorShape([1, numQHeads, headDim]))
        defer { cpu.release(outC.buffer) }
        try cpu.causalGQAAttention(
          q: qC, k: kC, v: vC, pastLen: totalKV - 1, scale: scale, output: outC)
        let expected = try cpu.downloadFloat32(outC)

        var maxDiff: Float = 0
        for i in 0..<expected.count { maxDiff = max(maxDiff, abs(got[i] - expected[i])) }
        #expect(maxDiff < 2e-3, "Dense Split-K vec4 d=\(totalKV) maxDiff=\(maxDiff)")
      }
    }
  }
#endif
