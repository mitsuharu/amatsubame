import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  private func isPhase29P3VulkanEnabled() -> Bool {
    ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
      && VulkanDevice.isSupportedPlatform
  }

  @Suite("Phase 29-3: moe_reduce_weighted_id_vec4 & GDN Chunk uvec4 Prefetch Tests")
  struct Phase29ReduceVec4AndGDNChunkPrefetchTests {
    private func makeFloats(_ count: Int, seed: UInt64, scale: Float = 0.5) -> [Float] {
      var s = seed ^ 0x9E37_79B9_7F4A_7C15
      return (0..<count).map { _ in
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 40) & 0xFFFFFF) / Float(0x100_0000)
        return (u - 0.5) * 2.0 * scale
      }
    }

    @Test(
      "moe_reduce_weighted_id_vec4 が k=8 全非ゼロ高速経路・ゼロ重み NaN スキップ・非4倍数フォールバックで厳密一致する",
      .enabled(if: isPhase29P3VulkanEnabled())
    )
    func moeReduceWeightedIDVec4AndZeroSkipParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)

      // ケース 1: k=8, width=2048 (vec4 高速経路 + 16B アライン非ゼロ byteOffset)
      // トークン 0..3 は全 8 重み非ゼロ（9-way 並列 fast path）、
      // トークン 4..7 は一部スロット重み 0.0 かつ出力バッファに NaN を埋めてスキップ保証を検証。
      let seqLen = 8
      let topK = 8
      let width = 2048
      let padElems = 4  // 16B aligned byteOffset
      let baseAccum = makeFloats(padElems + seqLen * width, seed: 29301)
      var expertOut = makeFloats(seqLen * topK * width, seed: 29302)
      var packed = [UInt32](repeating: 0, count: seqLen * 2 * topK)

      for t in 0..<seqLen {
        for i in 0..<topK {
          packed[t * 2 * topK + i] = UInt32(i)
          let isSkipped = (t >= 4) && (i == 3 || i == 6)
          let w: Float = isSkipped ? 0.0 : Float(i + 1) * 0.05
          packed[t * 2 * topK + topK + i] = w.bitPattern
          if isSkipped {
            let slotBase = (t * topK + i) * width
            for d in 0..<width { expertOut[slotBase + d] = Float.nan }
          }
        }
      }

      let accBuf = try gpu.allocate(bytes: baseAccum.count * 4, usage: .storage)
      let outBuf = try gpu.allocate(bytes: expertOut.count * 4, usage: .storage)
      let pkBuf = try gpu.allocate(bytes: packed.count * 4, usage: .storage)
      defer {
        gpu.release(accBuf)
        gpu.release(outBuf)
        gpu.release(pkBuf)
      }
      try baseAccum.withUnsafeBytes { try gpu.upload($0, to: accBuf, offset: 0) }
      try expertOut.withUnsafeBytes { try gpu.upload($0, to: outBuf, offset: 0) }
      try packed.withUnsafeBytes { try gpu.upload($0, to: pkBuf, offset: 0) }

      let accView = try TensorView(
        buffer: accBuf, shape: try TensorShape([seqLen, width]),
        dtype: .float32, byteOffset: padElems * 4)
      let outView = try TensorView(
        buffer: outBuf, shape: try TensorShape([seqLen * topK, width]),
        dtype: .float32, byteOffset: 0)

      try gpu.moeReduceWeightedDevice(
        accum: accView, expertOutputs: outView, topkPacked: pkBuf, topK: topK)
      let got = try gpu.downloadFloat32(accView)

      var maxErr: Float = 0
      for t in 0..<seqLen {
        for d in 0..<width {
          var expected = baseAccum[padElems + t * width + d]
          for i in 0..<topK {
            let w = Float(bitPattern: packed[t * 2 * topK + topK + i])
            if w != 0.0 {
              expected += expertOut[(t * topK + i) * width + d] * w
            }
          }
          let actual = got[t * width + d]
          #expect(!actual.isNaN, "NaN leaked at t=\(t), d=\(d)")
          maxErr = max(maxErr, abs(actual - expected))
        }
      }
      #expect(maxErr < 1e-5, "vec4 k=8 reduce maxErr=\(maxErr)")

      // ケース 2: 非4倍数幅 (width=13, k=4) でスカラーフォールバックが正確に動く
      let w2 = 13
      let k2 = 4
      let s2 = 3
      let base2 = makeFloats(s2 * w2, seed: 29310)
      let out2 = makeFloats(s2 * k2 * w2, seed: 29311)
      var pk2 = [UInt32](repeating: 0, count: s2 * 2 * k2)
      for t in 0..<s2 {
        for i in 0..<k2 {
          pk2[t * 2 * k2 + i] = UInt32(i)
          pk2[t * 2 * k2 + k2 + i] = (Float(i + 1) * 0.1).bitPattern
        }
      }
      let acc2 = try gpu.uploadFloat32(base2, shape: try TensorShape([s2, w2]))
      let exp2 = try gpu.uploadFloat32(out2, shape: try TensorShape([s2 * k2, w2]))
      let pk2Buf = try gpu.allocate(bytes: pk2.count * 4, usage: .storage)
      defer {
        gpu.release(acc2.buffer)
        gpu.release(exp2.buffer)
        gpu.release(pk2Buf)
      }
      try pk2.withUnsafeBytes { try gpu.upload($0, to: pk2Buf, offset: 0) }
      try gpu.moeReduceWeightedDevice(
        accum: acc2, expertOutputs: exp2, topkPacked: pk2Buf, topK: k2)
      let got2 = try gpu.downloadFloat32(acc2)
      var maxErr2: Float = 0
      for t in 0..<s2 {
        for d in 0..<w2 {
          var expected = base2[t * w2 + d]
          for i in 0..<k2 {
            let w = Float(bitPattern: pk2[t * 2 * k2 + k2 + i])
            expected += out2[(t * k2 + i) * w2 + d] * w
          }
          maxErr2 = max(maxErr2, abs(got2[t * w2 + d] - expected))
        }
      }
      #expect(maxErr2 < 1e-5, "scalar fallback reduce maxErr=\(maxErr2)")
    }

    @Test(
      "GDN Chunkwise Stage 2 の 128-bit uvec4 ロード＋W/M/Q/K 先発行が多チャンク・端数チャンクで CPU と一致する",
      .enabled(if: isPhase29P3VulkanEnabled())
    )
    func gdnChunkStateUvec4PrefetchParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let numKHeads = 2
      let numVHeads = 4
      let headKDim = 128
      let headVDim = 128
      let keyDim = numKHeads * headKDim
      let valueDim = numVHeads * headVDim
      let convDim = keyDim * 2 + valueDim

      // seqLen = 96 (3 フルチャンク) と 77 (2 フル + 13 端数トークン・非ゼロ初期状態)
      for (idx, (seqLen, nonZeroInit)) in [(96, false), (77, true)].enumerated() {
        let convData = makeFloats(seqLen * convDim, seed: UInt64(29320 + idx), scale: 0.6)
        let rawAData = makeFloats(seqLen * numVHeads, seed: UInt64(29330 + idx), scale: 1.2)
        let rawBData = makeFloats(seqLen * numVHeads, seed: UInt64(29340 + idx), scale: 1.2)
        let aLogData = makeFloats(numVHeads, seed: UInt64(29350 + idx), scale: 0.4)
        let dtBiasData = makeFloats(numVHeads, seed: UInt64(29360 + idx), scale: 0.4)
        let initState =
          nonZeroInit
          ? makeFloats(numVHeads * headKDim * headVDim, seed: UInt64(29370 + idx), scale: 0.15)
          : [Float](repeating: 0, count: numVHeads * headKDim * headVDim)

        let convG = try gpu.uploadFloat32(convData, shape: try TensorShape([seqLen, convDim]))
        let aG = try gpu.uploadFloat32(rawAData, shape: try TensorShape([seqLen, numVHeads]))
        let bG = try gpu.uploadFloat32(rawBData, shape: try TensorShape([seqLen, numVHeads]))
        let aLogG = try gpu.uploadFloat32(aLogData, shape: try TensorShape([numVHeads]))
        let dtG = try gpu.uploadFloat32(dtBiasData, shape: try TensorShape([numVHeads]))
        let stateG = try gpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        let outG = try gpu.allocateTensor(shape: try TensorShape([seqLen, valueDim]))
        defer {
          gpu.release(convG.buffer)
          gpu.release(aG.buffer)
          gpu.release(bG.buffer)
          gpu.release(aLogG.buffer)
          gpu.release(dtG.buffer)
          gpu.release(stateG.buffer)
          gpu.release(outG.buffer)
        }

        try gpu.gatedDeltaNetRecurrence(
          convOut: convG, rawA: aG, rawB: bG, aLog: aLogG, dtBias: dtG,
          numKHeads: numKHeads, numVHeads: numVHeads,
          headKDim: headKDim, headVDim: headVDim,
          tiledKeyHeads: false, state: stateG, output: outG)
        let gotOut = try gpu.downloadFloat32(outG)
        let gotState = try gpu.downloadFloat32(stateG)

        let convC = try cpu.uploadFloat32(convData, shape: try TensorShape([seqLen, convDim]))
        let aC = try cpu.uploadFloat32(rawAData, shape: try TensorShape([seqLen, numVHeads]))
        let bC = try cpu.uploadFloat32(rawBData, shape: try TensorShape([seqLen, numVHeads]))
        let aLogC = try cpu.uploadFloat32(aLogData, shape: try TensorShape([numVHeads]))
        let dtC = try cpu.uploadFloat32(dtBiasData, shape: try TensorShape([numVHeads]))
        let stateC = try cpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        let outC = try cpu.allocateTensor(shape: try TensorShape([seqLen, valueDim]))
        defer {
          cpu.release(convC.buffer)
          cpu.release(aC.buffer)
          cpu.release(bC.buffer)
          cpu.release(aLogC.buffer)
          cpu.release(dtC.buffer)
          cpu.release(stateC.buffer)
          cpu.release(outC.buffer)
        }

        try cpu.gatedDeltaNetRecurrence(
          convOut: convC, rawA: aC, rawB: bC, aLog: aLogC, dtBias: dtC,
          numKHeads: numKHeads, numVHeads: numVHeads,
          headKDim: headKDim, headVDim: headVDim,
          tiledKeyHeads: false, state: stateC, output: outC)
        let expOut = try cpu.downloadFloat32(outC)
        let expState = try cpu.downloadFloat32(stateC)

        var maxOutDiff: Float = 0
        for i in 0..<gotOut.count { maxOutDiff = max(maxOutDiff, abs(gotOut[i] - expOut[i])) }
        var maxStateDiff: Float = 0
        for i in 0..<gotState.count {
          maxStateDiff = max(maxStateDiff, abs(gotState[i] - expState[i]))
        }
        #expect(maxOutDiff < 5e-3, "GDN seq=\(seqLen) outDiff=\(maxOutDiff)")
        #expect(maxStateDiff < 5e-3, "GDN seq=\(seqLen) stateDiff=\(maxStateDiff)")
      }
    }
  }
#endif
