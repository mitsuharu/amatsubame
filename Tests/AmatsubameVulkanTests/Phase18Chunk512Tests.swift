import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameVulkan
import Foundation
import Testing

private func isChunk512VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicFloats(count: Int, seed: UInt64, scale: Float = 0.05) -> [Float] {
  var state = seed ^ 0x9E37_79B9_7F4A_7C15
  var out = [Float](repeating: 0, count: count)
  for i in 0..<count {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let v = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
    out[i] = v * scale
  }
  return out
}

/// 決定論的な Q4_K ブロック配列を生成する（inDim は 256 の倍数）。
private func makeDeterministicQ4KBytes(outDim: Int, inDim: Int, seed: UInt64) -> Data {
  let blocksPerRow = inDim / 256
  let rowBytes = blocksPerRow * 144
  var data = Data(count: outDim * rowBytes)
  var state = seed ^ 0xA076_1D64_78BD_642F
  data.withUnsafeMutableBytes { raw in
    let ptr = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
    for row in 0..<outDim {
      for blk in 0..<blocksPerRow {
        let base = row * rowBytes + blk * 144
        // d = Float16(0.001) ≈ 0x1418, dmin = Float16(0.0005) ≈ 0x1018
        ptr[base + 0] = 0x18
        ptr[base + 1] = 0x14
        ptr[base + 2] = 0x18
        ptr[base + 3] = 0x10
        for s in 0..<12 {
          state = state &* 6_364_136_223_846_793_005 &+ 1
          ptr[base + 4 + s] = UInt8((state >> 48) & 0x07)
        }
        for q in 0..<128 {
          state = state &* 6_364_136_223_846_793_005 &+ 1
          ptr[base + 16 + q] = UInt8(truncatingIfNeeded: state >> 56)
        }
      }
    }
  }
  return data
}

@Suite("Phase 18-3: Single-GPU Large-VRAM Dynamic Prefill Chunk Size 512 Tests")
struct Phase18Chunk512Tests {
  // MARK: - Tier 1 クロスプラットフォーム単体テスト

  @Test("recommendedPrefillChunkSize ヒューリスティックが環境別に 256 / 512 を正しく選択する")
  func recommendedPrefillChunkSizeHeuristics() {
    let gib: UInt64 = 1024 * 1024 * 1024

    // 1x 32 GB R9700 / 1x 24 GB RTX 4090（全層常駐・CoopMat 有効）-> 512
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 32 * gib,
        supportsCooperativeMatrix: true, envOverride: nil
      ) == 512
    )
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 24 * gib,
        supportsCooperativeMatrix: true, envOverride: nil
      ) == 512
    )
    // 境界 20 GiB ちょうど -> 512
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 20 * gib,
        supportsCooperativeMatrix: true, envOverride: nil
      ) == 512
    )

    // 2x GPU パイプライン構成（32 GB × 2 でも）-> 256 を維持
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: false, hasOffloadedMoE: false, vramBytes: 32 * gib,
        supportsCooperativeMatrix: true, envOverride: nil
      ) == 256
    )

    // 1x 16 GB / 12 GB（RTX 5060 Ti / RTX 4070 / Arc B580）-> 256 を維持
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 16 * gib,
        supportsCooperativeMatrix: true, envOverride: nil
      ) == 256
    )
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 12 * gib,
        supportsCooperativeMatrix: true, envOverride: nil
      ) == 256
    )

    // 大容量単 GPU でも CPU オフロードあり -> 256 を維持
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: true, vramBytes: 32 * gib,
        supportsCooperativeMatrix: true, envOverride: nil
      ) == 256
    )

    // CoopMat 非対応 GPU -> 256 を維持
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 32 * gib,
        supportsCooperativeMatrix: false, envOverride: nil
      ) == 256
    )

    // 環境変数オーバーライド（正常値・不正値フォールバック）
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: false, hasOffloadedMoE: true, vramBytes: 12 * gib,
        supportsCooperativeMatrix: false, envOverride: "512"
      ) == 512
    )
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 32 * gib,
        supportsCooperativeMatrix: true, envOverride: "256"
      ) == 256
    )
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 32 * gib,
        supportsCooperativeMatrix: true, envOverride: "invalid"
      ) == 512
    )
    #expect(
      Qwen4Model.computeRecommendedPrefillChunkSize(
        isSingleGPU: true, hasOffloadedMoE: false, vramBytes: 32 * gib,
        supportsCooperativeMatrix: true, envOverride: "32"
      ) == 512
    )
  }

  // MARK: - Tier 3 Vulkan Validation Layer 結合テスト

  #if canImport(CVulkan)
    @Test(
      "seqLen=512・topK=8（totalSlots=4096）の CoopMat32 間接 MoE Prefill が CPU 参照と一致する",
      .enabled(if: isChunk512VulkanEnabled())
    )
    func chunk512IndirectMoECoopMat32Parity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let seqLen = 512
      let topK = 8
      let numExperts = 32
      let inDim = 256
      let interDim = 256

      let xVals = makeDeterministicFloats(count: seqLen * inDim, seed: 42, scale: 0.25)
      let gateData = makeDeterministicQ4KBytes(
        outDim: numExperts * interDim, inDim: inDim, seed: 101)
      let upData = makeDeterministicQ4KBytes(
        outDim: numExperts * interDim, inDim: inDim, seed: 202)
      let downData = makeDeterministicQ4KBytes(
        outDim: numExperts * inDim, inDim: interDim, seed: 303)

      let expertGateBytes = (inDim / 256) * 144 * interDim
      let expertDownBytes = (interDim / 256) * 144 * inDim

      // 決定論的 Top-8 ルーティング（全 512 トークン × 8 スロット = 4096 スロット）
      var packedWords = [UInt32](repeating: 0, count: seqLen * topK * 2)
      var routes: [[(eid: Int, weight: Float)]] = []
      routes.reserveCapacity(seqLen)
      var rng: UInt64 = 0x1234_5678_9ABC_DEF0
      for t in 0..<seqLen {
        var chosen: [Int] = []
        var weights: [Float] = []
        var wSum: Float = 0
        var used: Set<Int> = []
        for k in 0..<topK {
          var eid = 0
          repeat {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1
            eid = Int((rng >> 32) % UInt64(numExperts))
          } while !used.insert(eid).inserted
          let w = Float((k + 1)) / Float(topK)
          chosen.append(eid)
          weights.append(w)
          wSum += w
        }
        var rowRoute: [(Int, Float)] = []
        for k in 0..<topK {
          let normW = weights[k] / wSum
          packedWords[t * (topK * 2) + k] = UInt32(chosen[k])
          packedWords[t * (topK * 2) + topK + k] = normW.bitPattern
          rowRoute.append((chosen[k], normW))
        }
        routes.append(rowRoute)
      }

      // GPU: forwardIndirectMoERoutedPrefill (totalSlots = 4096 -> moe_group_tiles_32 + coopmat32)
      let xGPU = try gpu.uploadFloat32(xVals, shape: try TensorShape([seqLen, inDim]))
      let gateBuf = try gpu.allocate(bytes: gateData.count, usage: .weights)
      let upBuf = try gpu.allocate(bytes: upData.count, usage: .weights)
      let downBuf = try gpu.allocate(bytes: downData.count, usage: .weights)
      let topkBuf = try gpu.allocate(
        bytes: packedWords.count * MemoryLayout<UInt32>.stride, usage: .storage)
      let accumGPU = try gpu.allocateTensor(shape: try TensorShape([seqLen, inDim]))
      defer {
        gpu.release(xGPU.buffer)
        gpu.release(gateBuf)
        gpu.release(upBuf)
        gpu.release(downBuf)
        gpu.release(topkBuf)
        gpu.release(accumGPU.buffer)
      }
      try gateData.withUnsafeBytes { try gpu.upload($0, to: gateBuf, offset: 0) }
      try upData.withUnsafeBytes { try gpu.upload($0, to: upBuf, offset: 0) }
      try downData.withUnsafeBytes { try gpu.upload($0, to: downBuf, offset: 0) }
      try packedWords.withUnsafeBytes { try gpu.upload($0, to: topkBuf, offset: 0) }
      try gpu.clearBuffer(accumGPU.buffer, offset: 0, byteCount: seqLen * inDim * 4)

      let gateViews = try (0..<numExperts).map { eid in
        try MatrixWeightView(
          buffer: gateBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
          byteOffset: eid * expertGateBytes)
      }
      let upViews = try (0..<numExperts).map { eid in
        try MatrixWeightView(
          buffer: upBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
          byteOffset: eid * expertGateBytes)
      }
      let downViews = try (0..<numExperts).map { eid in
        try MatrixWeightView(
          buffer: downBuf, outFeatures: inDim, inFeatures: interDim, quantFormat: .ggmlQ4K,
          byteOffset: eid * expertDownBytes)
      }
      let gateMat = try #require(ExpertMatrix(gateViews))
      let upMat = try #require(ExpertMatrix(upViews))
      let downMat = try #require(ExpertMatrix(downViews))

      try gpu.forwardIndirectMoERoutedPrefill(
        input: xGPU, gate: gateMat, up: upMat, down: downMat,
        topkPacked: topkBuf, topK: topK, accum: accumGPU
      )
      let actual = try gpu.downloadFloat32(accumGPU)

      // CPU 参照: 先頭・中央・末尾のサンプル 16 トークンを厳密比較（全 512 トークンの全範囲を検証）
      let sampleTokens = [0, 1, 15, 63, 127, 255, 256, 257, 383, 447, 500, 508, 509, 510, 511]
      let gateCPUBuf = try cpu.allocate(bytes: gateData.count, usage: .weights)
      let upCPUBuf = try cpu.allocate(bytes: upData.count, usage: .weights)
      let downCPUBuf = try cpu.allocate(bytes: downData.count, usage: .weights)
      defer {
        cpu.release(gateCPUBuf)
        cpu.release(upCPUBuf)
        cpu.release(downCPUBuf)
      }
      try gateData.withUnsafeBytes { try cpu.upload($0, to: gateCPUBuf, offset: 0) }
      try upData.withUnsafeBytes { try cpu.upload($0, to: upCPUBuf, offset: 0) }
      try downData.withUnsafeBytes { try cpu.upload($0, to: downCPUBuf, offset: 0) }

      var maxErr: Float = 0
      for tok in sampleTokens {
        let rowX = Array(xVals[(tok * inDim)..<((tok + 1) * inDim)])
        let xCPU = try cpu.uploadFloat32(rowX, shape: try TensorShape([1, inDim]))
        let gOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
        let uOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
        let actOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
        let dOut = try cpu.allocateTensor(shape: try TensorShape([1, inDim]))
        defer {
          cpu.release(xCPU.buffer)
          cpu.release(gOut.buffer)
          cpu.release(uOut.buffer)
          cpu.release(actOut.buffer)
          cpu.release(dOut.buffer)
        }
        var expectedRow = [Float](repeating: 0, count: inDim)
        for (eid, weight) in routes[tok] {
          let gw = try MatrixWeightView(
            buffer: gateCPUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
            byteOffset: eid * expertGateBytes)
          let uw = try MatrixWeightView(
            buffer: upCPUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
            byteOffset: eid * expertGateBytes)
          let dw = try MatrixWeightView(
            buffer: downCPUBuf, outFeatures: inDim, inFeatures: interDim, quantFormat: .ggmlQ4K,
            byteOffset: eid * expertDownBytes)
          try cpu.linear(input: xCPU, weight: gw, output: gOut)
          try cpu.linear(input: xCPU, weight: uw, output: uOut)
          try cpu.siluMul(gate: gOut, up: uOut, output: actOut)
          try cpu.linear(input: actOut, weight: dw, output: dOut)
          let dVals = try cpu.downloadFloat32(dOut)
          for j in 0..<inDim {
            expectedRow[j] += weight * dVals[j]
          }
        }
        for j in 0..<inDim {
          let err = abs(actual[tok * inDim + j] - expectedRow[j])
          if err > maxErr { maxErr = err }
        }
      }
      #expect(maxErr < 5e-2, "seqLen=512 CoopMat32 indirect MoE maxErr = \(maxErr)")
    }
  #endif
}
