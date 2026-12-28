import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

@testable import AmatsubameVulkan

private func isPhase21VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func cpuReferenceMoETopK(
  logits: [Float],
  seqLen: Int,
  numExperts: Int,
  topK: Int,
  normalizeWeights: Bool
) -> (indices: [UInt32], weights: [Float]) {
  var allIndices: [UInt32] = []
  var allWeights: [Float] = []
  allIndices.reserveCapacity(seqLen * topK)
  allWeights.reserveCapacity(seqLen * topK)

  for row in 0..<seqLen {
    let base = row * numExperts
    let slice = Array(logits[base..<(base + numExperts)])
    var maxVal: Float = -Float.greatestFiniteMagnitude
    for v in slice where !v.isNaN {
      if v > maxVal { maxVal = v }
    }
    var sumExp: Float = 0
    for v in slice where !v.isNaN {
      sumExp += expf(v - maxVal)
    }
    let invSum: Float = sumExp > 0 ? (1.0 / sumExp) : 0.0

    var pickedIdx: [Int] = []
    var pickedProb: [Float] = []
    for _ in 0..<topK {
      var bestIdx = -1
      var bestVal: Float = -Float.greatestFiniteMagnitude
      for e in 0..<numExperts {
        if pickedIdx.contains(e) { continue }
        let v = slice[e]
        if v.isNaN { continue }
        if bestIdx == -1 || v > bestVal || (v == bestVal && e < bestIdx) {
          bestVal = v
          bestIdx = e
        }
      }
      if bestIdx == -1 {
        let fallback = (0..<numExperts).first { !pickedIdx.contains($0) } ?? 0
        pickedIdx.append(fallback)
        pickedProb.append(0.0)
      } else {
        pickedIdx.append(bestIdx)
        pickedProb.append(expf(bestVal - maxVal) * invSum)
      }
    }
    var normScale: Float = 1.0
    if normalizeWeights {
      let s = pickedProb.reduce(0, +)
      if s > 0 { normScale = 1.0 / s }
    }
    for k in 0..<topK {
      allIndices.append(UInt32(pickedIdx[k]))
      allWeights.append(pickedProb[k] * normScale)
    }
  }
  return (allIndices, allWeights)
}

@Suite("Phase 21-1 Fast Wave32 moe_topk_warp & linear_f32_vec4 Tests")
struct Phase21MoERouterAndTopKTests {
  #if canImport(CVulkan)
    @Test("moe_topk_warp と linear_f32_vec4 / _dual が Wave32 要求対象に含まれる")
    func shadersRequireWave32() {
      #expect(VulkanPipelineCache.requiresSubgroupSize32(named: "moe_topk_warp"))
      #expect(VulkanPipelineCache.requiresSubgroupSize32(named: "linear_f32_vec4"))
      #expect(VulkanPipelineCache.requiresSubgroupSize32(named: "linear_f32_vec4_dual"))
    }

    @Test(
      "moe_topk_warp が通常・同値タイブレーク・部分/全 NaN・境界サイズで CPU 参照と一致する",
      .enabled(if: isPhase21VulkanEnabled())
    )
    func moeTopKWarpParityAndEdgeCases() throws {
      let gpu = try VulkanBackend(enableValidation: true)

      // 1. 通常ケース（Qwen4-35B-A3B 256 experts Top-8、非 32 倍数 13 experts、>256 フォールバック 300 experts）
      let cases: [(seqLen: Int, numExperts: Int, topK: Int, normalize: Bool)] = [
        (1, 256, 8, true),
        (4, 256, 8, true),
        (16, 256, 8, false),
        (3, 13, 4, true),
        (2, 300, 8, true),
      ]
      for c in cases {
        let logits: [Float] = (0..<(c.seqLen * c.numExperts)).map { i in
          sin(Float(i) * 0.173) * 2.5 + cos(Float(i) * 0.071) * 1.1
        }
        let ref = cpuReferenceMoETopK(
          logits: logits, seqLen: c.seqLen, numExperts: c.numExperts,
          topK: c.topK, normalizeWeights: c.normalize)

        let gLogits = try gpu.uploadFloat32(logits, shape: TensorShape([c.seqLen, c.numExperts]))
        let outBuf = try gpu.allocate(bytes: c.seqLen * c.topK * 8, usage: .storage)
        defer {
          gpu.release(gLogits.buffer)
          gpu.release(outBuf)
        }
        try gpu.moeRouterTopKDevice(
          logits: gLogits, topK: c.topK, normalizeWeights: c.normalize, outPacked: outBuf)
        var words = [UInt32](repeating: 0, count: c.seqLen * c.topK * 2)
        try words.withUnsafeMutableBytes { dst in
          try gpu.download(from: outBuf, offset: 0, into: dst)
        }

        for row in 0..<c.seqLen {
          let base = row * 2 * c.topK
          for k in 0..<c.topK {
            let gotIdx = words[base + k]
            let gotW = Float(bitPattern: words[base + c.topK + k])
            let refIdx = ref.indices[row * c.topK + k]
            let refW = ref.weights[row * c.topK + k]
            #expect(
              gotIdx == refIdx,
              "moeTopK idx mismatch seq=\(c.seqLen) E=\(c.numExperts) row=\(row) k=\(k): got=\(gotIdx) ref=\(refIdx)"
            )
            #expect(
              abs(gotW - refW) < 1e-5,
              "moeTopK weight mismatch seq=\(c.seqLen) E=\(c.numExperts) row=\(row) k=\(k): got=\(gotW) ref=\(refW)"
            )
          }
        }
      }

      // 2. 境界・異常系（完全同値タイブレーク、部分 NaN、全 NaN フォールバック）
      do {
        let numExperts = 256
        let topK = 8
        let seqLen = 3
        var logits = [Float](repeating: -1.0, count: seqLen * numExperts)
        // Row 0: 複数インデックスで完全同値（10, 42, 74, 106, 138, 170, 202, 234, 5 が同じ値 3.0 -> 小さい index 優先）
        for e in [5, 10, 42, 74, 106, 138, 170, 202, 234] {
          logits[0 * numExperts + e] = 3.0
        }
        // Row 1: 3 要素のみ有限で残りはすべて NaN（上位 3 つは有限値、残り 5 つは未選択最小 index & 重み 0）
        for e in 0..<numExperts {
          logits[1 * numExperts + e] = Float.nan
        }
        logits[1 * numExperts + 7] = 1.5
        logits[1 * numExperts + 100] = 2.0
        logits[1 * numExperts + 2] = 0.5
        // Row 2: 全要素 NaN -> 0..7 が重み 0 で選択される
        for e in 0..<numExperts {
          logits[2 * numExperts + e] = Float.nan
        }

        let ref = cpuReferenceMoETopK(
          logits: logits, seqLen: seqLen, numExperts: numExperts,
          topK: topK, normalizeWeights: true)
        let gLogits = try gpu.uploadFloat32(logits, shape: TensorShape([seqLen, numExperts]))
        let outBuf = try gpu.allocate(bytes: seqLen * topK * 8, usage: .storage)
        defer {
          gpu.release(gLogits.buffer)
          gpu.release(outBuf)
        }
        try gpu.moeRouterTopKDevice(
          logits: gLogits, topK: topK, normalizeWeights: true, outPacked: outBuf)
        var words = [UInt32](repeating: 0, count: seqLen * topK * 2)
        try words.withUnsafeMutableBytes { dst in
          try gpu.download(from: outBuf, offset: 0, into: dst)
        }

        for row in 0..<seqLen {
          let base = row * 2 * topK
          for k in 0..<topK {
            let gotIdx = words[base + k]
            let gotW = Float(bitPattern: words[base + topK + k])
            let refIdx = ref.indices[row * topK + k]
            let refW = ref.weights[row * topK + k]
            #expect(
              gotIdx == refIdx,
              "Edge moeTopK idx mismatch row=\(row) k=\(k): got=\(gotIdx) ref=\(refIdx)"
            )
            #expect(
              abs(gotW - refW) < 1e-5,
              "Edge moeTopK weight mismatch row=\(row) k=\(k): got=\(gotW) ref=\(refW)"
            )
          }
        }
      }
    }

    @Test(
      "linear_f32_vec4（Decode・MTP 2..4 行共有・outFeatures<4・奇数境界・オフセット）が CPUBackend と一致する",
      .enabled(if: isPhase21VulkanEnabled())
    )
    func linearF32Vec4Parity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let cases: [(rows: Int, outDim: Int, inDim: Int, wPadBytes: Int)] = [
        (1, 1, 2048, 0),  // shared_expert_gate Decode
        (3, 1, 2048, 16),  // shared_expert_gate MTP + 16B offset
        (2, 3, 256, 0),  // outFeatures < 4 境界
        (1, 256, 2048, 0),  // MoE routerGate Decode
        (2, 256, 2048, 0),  // MTP draft=1
        (3, 256, 2048, 0),  // MTP draft=2
        (4, 256, 2048, 16),  // MTP draft=3 + 16B offset
        (7, 257, 512, 0),  // 奇数 outFeatures + 複数 4 行ブロック
        (1, 64, 128, 4),  // 非 16B アライン（既存 linear_f32 フォールバック確認）
      ]

      for c in cases {
        let xVals: [Float] = (0..<(c.rows * c.inDim)).map {
          sin(Float($0) * 0.037) * 0.5 + cos(Float($0) * 0.019) * 0.25
        }
        let wVals: [Float] = (0..<(c.outDim * c.inDim)).map {
          cos(Float($0) * 0.023) * 0.35 - sin(Float($0) * 0.013) * 0.15
        }
        var wBytes = [UInt8](repeating: 0, count: c.wPadBytes)
        wVals.withUnsafeBytes { wBytes.append(contentsOf: $0) }

        let gX = try gpu.uploadFloat32(xVals, shape: TensorShape([c.rows, c.inDim]))
        let cX = try cpu.uploadFloat32(xVals, shape: TensorShape([c.rows, c.inDim]))
        let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        let gY = try gpu.allocateTensor(shape: TensorShape([c.rows, c.outDim]))
        let cY = try cpu.allocateTensor(shape: TensorShape([c.rows, c.outDim]))
        defer {
          gpu.release(gX.buffer)
          cpu.release(cX.buffer)
          gpu.release(gWBuf)
          cpu.release(cWBuf)
          gpu.release(gY.buffer)
          cpu.release(cY.buffer)
        }
        try wBytes.withUnsafeBytes {
          try gpu.upload($0, to: gWBuf, offset: 0)
          try cpu.upload($0, to: cWBuf, offset: 0)
        }
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: c.outDim, inFeatures: c.inDim,
          quantFormat: .none(.float32), byteOffset: c.wPadBytes)
        let cW = try MatrixWeightView(
          buffer: cWBuf, outFeatures: c.outDim, inFeatures: c.inDim,
          quantFormat: .none(.float32), byteOffset: c.wPadBytes)

        try gpu.linear(input: gX, weight: gW, output: gY)
        try cpu.linear(input: cX, weight: cW, output: cY)

        let got = try gpu.downloadFloat32(gY)
        let ref = try cpu.downloadFloat32(cY)
        var maxErr: Float = 0
        var maxRef: Float = 1e-6
        for i in 0..<ref.count {
          maxErr = max(maxErr, abs(got[i] - ref[i]))
          maxRef = max(maxRef, abs(ref[i]))
        }
        let relErr = maxErr / maxRef
        #expect(
          relErr < 1e-5,
          "linear_f32_vec4 mismatch rows=\(c.rows) out=\(c.outDim) in=\(c.inDim) pad=\(c.wPadBytes): relErr=\(relErr)"
        )
      }
    }
  #endif
}
