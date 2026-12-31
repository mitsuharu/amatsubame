import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

@testable import AmatsubameVulkan

private func isPhase22AttnVulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeAttnTestFloats(count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
  var state = seed ^ 0x9E37_79B9_7F4A_7C15
  var out = [Float](repeating: 0, count: count)
  for i in 0..<count {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let v = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
    out[i] = v * scale
  }
  return out
}

@Suite("Phase 22-1 CoopMat GQA-8 Prefill FlashAttention-2 (Dense & Sparse, FP16 & Q8_0) Tests")
struct Phase22CoopMatAttentionTests {
  #if canImport(CVulkan)
    @Test("gqa_attention_gqa8_coopmat 全 4 変種が Wave32 要求対象に含まれる")
    func shadersRequireWave32() {
      #expect(VulkanPipelineCache.requiresSubgroupSize32(named: "gqa_attention_gqa8_coopmat"))
      #expect(VulkanPipelineCache.requiresSubgroupSize32(named: "gqa_attention_gqa8_coopmat_q8"))
      #expect(
        VulkanPipelineCache.requiresSubgroupSize32(named: "gqa_attention_gqa8_coopmat_sparse"))
      #expect(
        VulkanPipelineCache.requiresSubgroupSize32(named: "gqa_attention_gqa8_coopmat_sparse_q8"))
    }

    @Test(
      "Dense CoopMat Prefill Attention（FP16 / Q8_0・奇数 seqLen=17・fresh/chunked・causal 境界）が CPU と一致する",
      .enabled(if: isPhase22AttnVulkanEnabled())
    )
    func denseCoopMatPrefillParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let numKVHeads = 2
      let numQHeads = 16
      let headDim = 256
      let scale = 1.0 / sqrtf(Float(headDim))

      let cases: [(seqLen: Int, pastLen: Int)] = [
        (16, 256),  // totalKVLen=272 (>256 境界) + ちょうど 16 トークン
        (17, 291),  // 奇数 seqLen（パディング行 8..15 検証）+ 非 32 倍数 pastLen
        (32, 320),  // チャンク Prefill（複数 Bc=32 タイル横断）
      ]

      for c in cases {
        let totalKVLen = c.pastLen + c.seqLen
        let qVals = makeAttnTestFloats(
          count: c.seqLen * numQHeads * headDim, seed: UInt64(c.seqLen * 31 + c.pastLen))
        let kVals = makeAttnTestFloats(
          count: totalKVLen * numKVHeads * headDim, seed: UInt64(totalKVLen * 17 + 7))
        let vVals = makeAttnTestFloats(
          count: totalKVLen * numKVHeads * headDim, seed: UInt64(totalKVLen * 23 + 11))

        let qCPU = try cpu.uploadFloat32(
          qVals, shape: try TensorShape([c.seqLen, numQHeads, headDim]))
        let kCPU = try cpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let vCPU = try cpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let outCPU = try cpu.allocateTensor(
          shape: try TensorShape([c.seqLen, numQHeads, headDim]))
        defer {
          cpu.release(qCPU.buffer)
          cpu.release(kCPU.buffer)
          cpu.release(vCPU.buffer)
          cpu.release(outCPU.buffer)
        }
        try cpu.causalGQAAttention(
          q: qCPU, k: kCPU, v: vCPU, pastLen: c.pastLen, scale: scale, output: outCPU)
        let expected = try cpu.downloadFloat32(outCPU)

        let qGPU = try gpu.uploadFloat32(
          qVals, shape: try TensorShape([c.seqLen, numQHeads, headDim]))
        let kF32GPU = try gpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let vF32GPU = try gpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let kF16Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * headDim * 2, usage: .storage)
        let vF16Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * headDim * 2, usage: .storage)
        let q8RowBytes = (headDim / 32) * 34
        let kQ8Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * q8RowBytes, usage: .storage)
        let vQ8Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * q8RowBytes, usage: .storage)
        let outGPU = try gpu.allocateTensor(
          shape: try TensorShape([c.seqLen, numQHeads, headDim]))
        defer {
          gpu.release(qGPU.buffer)
          gpu.release(kF32GPU.buffer)
          gpu.release(vF32GPU.buffer)
          gpu.release(kF16Buf)
          gpu.release(vF16Buf)
          gpu.release(kQ8Buf)
          gpu.release(vQ8Buf)
          gpu.release(outGPU.buffer)
        }

        // 1. FP16 KV (gqa_attention_gqa8_coopmat)
        try gpu.copyTensorSlice(
          srcK: kF32GPU, srcV: vF32GPU, dstK: kF16Buf, dstV: vF16Buf, dstElementOffset: 0,
          dstDType: .float16)
        let kF16 = try TensorView(
          buffer: kF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16)
        let vF16 = try TensorView(
          buffer: vF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16)
        try gpu.causalGQAAttention(
          q: qGPU, k: kF16, v: vF16, pastLen: c.pastLen, scale: scale, output: outGPU)
        let actualF16 = try gpu.downloadFloat32(outGPU)
        var maxErrF16: Float = 0
        for i in 0..<expected.count {
          maxErrF16 = max(maxErrF16, abs(actualF16[i] - expected[i]))
        }
        #expect(
          maxErrF16 < 3e-3,
          "Dense CoopMat FP16 mismatch seq=\(c.seqLen) past=\(c.pastLen): maxErr=\(maxErrF16)"
        )

        // 2. Q8_0 KV (gqa_attention_gqa8_coopmat_q8)
        try gpu.copyTensorSlice(
          srcK: kF32GPU, srcV: vF32GPU, dstK: kQ8Buf, dstV: vQ8Buf, dstElementOffset: 0,
          dstDType: .int8)
        let kQ8 = try TensorView(
          buffer: kQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .int8)
        let vQ8 = try TensorView(
          buffer: vQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .int8)
        try gpu.causalGQAAttention(
          q: qGPU, k: kQ8, v: vQ8, pastLen: c.pastLen, scale: scale, output: outGPU)
        let actualQ8 = try gpu.downloadFloat32(outGPU)
        var maxErrQ8: Float = 0
        for i in 0..<expected.count {
          maxErrQ8 = max(maxErrQ8, abs(actualQ8[i] - expected[i]))
        }
        #expect(
          maxErrQ8 < 2e-2,
          "Dense CoopMat Q8_0 mismatch seq=\(c.seqLen) past=\(c.pastLen): maxErr=\(maxErrQ8)"
        )
      }
    }

    @Test(
      "Sparse CoopMat Prefill Attention（FP16 / Q8_0・compressRatio=4 fastGroup4 / compressRatio=16 2冪シフト＋端数テール）が FP32 Sparse 経路と一致する",
      .enabled(if: isPhase22AttnVulkanEnabled())
    )
    func sparseCoopMatPrefillParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)

      let numKVHeads = 2
      let numQHeads = 16
      let headDim = 256
      let idxNumHeads = 4
      let idxNumKVHeads = 1
      let idxHeadDim = 32
      let rowDim = idxNumKVHeads * idxHeadDim
      let scale = 1.0 / sqrtf(Float(headDim))

      // compressRatio=4（Qwen4-35B-A3B 実モデル: fastGroup4 2 タイル + 端数 5 グループ + テール）および
      // compressRatio=16（2 冪シフト経路 + 端数グループ + テール）の双方を網羅する。
      let cases: [(compressRatio: Int, budget: Int, pastLen: Int, seqLen: Int)] = [
        (4, 84, 141, 18),
        (16, 80, 140, 18),
      ]
      for c in cases {
        let compressRatio = c.compressRatio
        let seqLen = c.seqLen
        let pastLen = c.pastLen
        let totalKVLen = pastLen + seqLen
        let budget = c.budget
        let completeGroups = totalKVLen / compressRatio

        let qVals = makeAttnTestFloats(
          count: seqLen * numQHeads * headDim, seed: UInt64(901 + compressRatio))
        let kVals = makeAttnTestFloats(
          count: totalKVLen * numKVHeads * headDim, seed: UInt64(902 + compressRatio))
        let vVals = makeAttnTestFloats(
          count: totalKVLen * numKVHeads * headDim, seed: UInt64(903 + compressRatio))
        let idxQVals = makeAttnTestFloats(
          count: seqLen * idxNumHeads * idxHeadDim, seed: UInt64(904 + compressRatio))
        let idxKVals = makeAttnTestFloats(
          count: totalKVLen * rowDim, seed: UInt64(905 + compressRatio))

        let gIdxRaw = try gpu.uploadFloat32(idxKVals, shape: try TensorShape([totalKVLen, rowDim]))
        let gIdxGrp = try gpu.allocateTensor(
          shape: try TensorShape([completeGroups, idxNumKVHeads, idxHeadDim]))
        let gIdxQ = try gpu.uploadFloat32(
          idxQVals, shape: try TensorShape([seqLen, idxNumHeads, idxHeadDim]))
        let gQ = try gpu.uploadFloat32(qVals, shape: try TensorShape([seqLen, numQHeads, headDim]))
        let gKF32 = try gpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let gVF32 = try gpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let kF16Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * headDim * 2, usage: .storage)
        let vF16Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * headDim * 2, usage: .storage)
        let q8RowBytes = (headDim / 32) * 34
        let kQ8Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * q8RowBytes, usage: .storage)
        let vQ8Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * q8RowBytes, usage: .storage)
        let gOutRef = try gpu.allocateTensor(shape: gQ.shape)
        let gOut = try gpu.allocateTensor(shape: gQ.shape)
        defer {
          for b in [
            gIdxRaw.buffer, gIdxGrp.buffer, gIdxQ.buffer, gQ.buffer, gKF32.buffer, gVF32.buffer,
            kF16Buf, vF16Buf, kQ8Buf, vQ8Buf, gOutRef.buffer, gOut.buffer,
          ] {
            gpu.release(b)
          }
        }

        try gpu.poolIndexerKeyGroups(
          rawKeys: gIdxRaw.buffer, groupKeys: gIdxGrp.buffer,
          startGroup: 0, groupCount: completeGroups,
          compressRatio: compressRatio, rowDim: rowDim)

        // 参照: FP32 KV は汎用 gqa_attention_sparse を通る
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: gKF32, v: gVF32, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: scale, budget: budget, compressRatio: compressRatio,
          output: gOutRef)
        let ref = try gpu.downloadFloat32(gOutRef)

        // 1. Sparse CoopMat FP16 KV (gqa_attention_gqa8_coopmat_sparse)
        try gpu.copyTensorSlice(
          srcK: gKF32, srcV: gVF32, dstK: kF16Buf, dstV: vF16Buf, dstElementOffset: 0,
          dstDType: .float16)
        let kF16 = try TensorView(
          buffer: kF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16)
        let vF16 = try TensorView(
          buffer: vF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16)
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: kF16, v: vF16, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: scale, budget: budget, compressRatio: compressRatio,
          output: gOut)
        let gotF16 = try gpu.downloadFloat32(gOut)
        var maxErrF16: Float = 0
        for i in 0..<ref.count {
          maxErrF16 = max(maxErrF16, abs(gotF16[i] - ref[i]))
        }
        #expect(
          maxErrF16 < 3e-3,
          "Sparse CoopMat FP16 mismatch ratio=\(compressRatio): maxErr=\(maxErrF16)"
        )

        // 2. Sparse CoopMat Q8_0 KV (gqa_attention_gqa8_coopmat_sparse_q8)
        try gpu.copyTensorSlice(
          srcK: gKF32, srcV: gVF32, dstK: kQ8Buf, dstV: vQ8Buf, dstElementOffset: 0,
          dstDType: .int8)
        let kQ8 = try TensorView(
          buffer: kQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .int8)
        let vQ8 = try TensorView(
          buffer: vQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .int8)
        try gpu.sparseCausalGQAAttention(
          q: gQ, k: kQ8, v: vQ8, indexerQ: gIdxQ, indexerGroupK: gIdxGrp,
          pastLen: pastLen, scale: scale, budget: budget, compressRatio: compressRatio,
          output: gOut)
        let gotQ8 = try gpu.downloadFloat32(gOut)
        var maxErrQ8: Float = 0
        for i in 0..<ref.count {
          maxErrQ8 = max(maxErrQ8, abs(gotQ8[i] - ref[i]))
        }
        #expect(
          maxErrQ8 < 2e-2,
          "Sparse CoopMat Q8_0 mismatch ratio=\(compressRatio): maxErr=\(maxErrQ8)"
        )
      }
    }
  #endif
}
