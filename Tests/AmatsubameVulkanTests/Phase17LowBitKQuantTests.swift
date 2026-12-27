import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import AmatsubameWeights
import Foundation
import Testing

private func isPhase17VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicLowBitKQuantBytes(
  outFeatures: Int,
  inFeatures: Int,
  format: QuantFormat,
  seed: Int
) throws -> [UInt8] {
  let rowBytes = try format.byteCount(forElementCount: inFeatures)
  let blocksPerRow = inFeatures / 256
  let blockBytes = format.bytesPerBlock
  var bytes = [UInt8](repeating: 0, count: outFeatures * rowBytes)
  var state: UInt64 = UInt64(bitPattern: Int64(seed &* 0x9E37_79B9)) ^ 0xA5A5_5A5A_1234_5678
  func nextByte() -> UInt8 {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    return UInt8((state >> 56) & 0xFF)
  }
  for i in 0..<bytes.count {
    bytes[i] = nextByte()
  }
  for r in 0..<outFeatures {
    for b in 0..<blocksPerRow {
      let base = r * rowBytes + b * blockBytes
      let dVal = Float(0.015625 + Float((r + b + seed) % 7) * 0.00390625)
      let dMinVal = Float(0.0078125 + Float((r * 3 + b + seed) % 5) * 0.001953125)
      let dBits = Float16Bits(dVal).bitPattern
      let dMinBits = Float16Bits(dMinVal).bitPattern
      switch format {
      case .ggmlQ2K:
        bytes[base + 80] = UInt8(dBits & 0xFF)
        bytes[base + 81] = UInt8(dBits >> 8)
        bytes[base + 82] = UInt8(dMinBits & 0xFF)
        bytes[base + 83] = UInt8(dMinBits >> 8)
      case .ggmlQ3K:
        bytes[base + 108] = UInt8(dBits & 0xFF)
        bytes[base + 109] = UInt8(dBits >> 8)
      default:
        break
      }
    }
  }
  return bytes
}

private func maxRelativeError(_ actual: [Float], _ expected: [Float]) -> Float {
  guard actual.count == expected.count else { return .infinity }
  var maxErr: Float = 0
  var maxRef: Float = 1e-6
  for i in 0..<actual.count {
    let e = abs(actual[i] - expected[i])
    if e > maxErr { maxErr = e }
    let r = abs(expected[i])
    if r > maxRef { maxRef = r }
  }
  return maxErr / maxRef
}

@Suite("Phase 17-1 Q2_K & Q3_K Quantization Parity Tests")
struct Phase17LowBitKQuantTests {
  @Test("GGUFFile の型コードマッピングが Q2_K(10) / Q3_K(11) と往復一致する")
  func ggufTypeCodeMapping() throws {
    #expect(QuantFormat.ggmlQ2K.elementsPerBlock == 256)
    #expect(QuantFormat.ggmlQ2K.bytesPerBlock == 84)
    #expect(QuantFormat.ggmlQ3K.elementsPerBlock == 256)
    #expect(QuantFormat.ggmlQ3K.bytesPerBlock == 110)
    #expect(try GGUFFile.ggmlTypeCode(for: .ggmlQ2K) == 10)
    #expect(try GGUFFile.ggmlTypeCode(for: .ggmlQ3K) == 11)
    #expect(try GGUFFile.mapGGMLType(10, tensorName: "test_q2k") == .ggmlQ2K)
    #expect(try GGUFFile.mapGGMLType(11, tensorName: "test_q3k") == .ggmlQ3K)
  }

  #if canImport(CVulkan)
    @Test(
      "Q2_K / Q3_K の Baseline・dp4a・Embedding・非4Bオフセット境界が CPU 参照実装と一致する",
      .enabled(if: isPhase17VulkanEnabled())
    )
    func linearAndEmbeddingParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let inDim = 512
      let step: Float = 1.0 / 65536.0
      let x1Data: [Float] = (0..<inDim).map { idx in
        let lane = idx & 31
        let q = lane == 0 ? 127 : ((idx * 17) % 255) - 127
        return Float(q) * step
      }
      let x5Data: [Float] = (0..<(5 * inDim)).map { idx in
        let lane = idx & 31
        let q = lane == 0 ? 127 : ((idx * 23) % 255) - 127
        return Float(q) * step
      }

      let cpuX1 = try cpu.uploadFloat32(x1Data, shape: TensorShape([1, inDim]))
      let cpuX5 = try cpu.uploadFloat32(x5Data, shape: TensorShape([5, inDim]))
      let gpuX1 = try gpu.uploadFloat32(x1Data, shape: TensorShape([1, inDim]))
      let gpuX5 = try gpu.uploadFloat32(x5Data, shape: TensorShape([5, inDim]))
      defer {
        cpu.release(cpuX1.buffer)
        cpu.release(cpuX5.buffer)
        gpu.release(gpuX1.buffer)
        gpu.release(gpuX5.buffer)
      }

      for format: QuantFormat in [.ggmlQ2K, .ggmlQ3K] {
        // 1. Baseline 経路（outDim = 32 < 64 で dp4a 非選択）: rows=1 & rows=5
        for outDim in [32, 512] {
          // Q3_K は 110B ブロックのため 2B 非 4B アライン（byteOffset = 2）でも正常動作することを検証
          let leadPad = (format == .ggmlQ3K && outDim == 32) ? 2 : 0
          let rawWeights = try makeDeterministicLowBitKQuantBytes(
            outFeatures: outDim, inFeatures: inDim, format: format, seed: outDim + 11)
          let padded = [UInt8](repeating: 0, count: leadPad) + rawWeights
          let cpuWBuf = try cpu.allocate(bytes: padded.count, usage: .weights)
          let gpuWBuf = try gpu.allocate(bytes: padded.count, usage: .weights)
          defer {
            cpu.release(cpuWBuf)
            gpu.release(gpuWBuf)
          }
          try padded.withUnsafeBytes {
            try cpu.upload($0, to: cpuWBuf, offset: 0)
            try gpu.upload($0, to: gpuWBuf, offset: 0)
          }
          let cpuW = try MatrixWeightView(
            buffer: cpuWBuf, outFeatures: outDim, inFeatures: inDim,
            quantFormat: format, byteOffset: leadPad)
          let gpuW = try MatrixWeightView(
            buffer: gpuWBuf, outFeatures: outDim, inFeatures: inDim,
            quantFormat: format, byteOffset: leadPad)

          for (rows, cX, gX) in [(1, cpuX1, gpuX1), (5, cpuX5, gpuX5)] {
            let cY = try cpu.allocateTensor(shape: TensorShape([rows, outDim]))
            let gY = try gpu.allocateTensor(shape: TensorShape([rows, outDim]))
            defer {
              cpu.release(cY.buffer)
              gpu.release(gY.buffer)
            }
            try cpu.linear(input: cX, weight: cpuW, output: cY)
            try gpu.linear(input: gX, weight: gpuW, output: gY)
            let ref = try cpu.downloadFloat32(cY)
            let got = try gpu.downloadFloat32(gY)
            let relErr = maxRelativeError(got, ref)
            #expect(
              relErr < 1e-3,
              "linear format=\(format.displayName) outDim=\(outDim) rows=\(rows) relErr=\(relErr)"
            )
          }

          // 2. GPU Embedding Lookup パリティ（mode 9 = Q2_K, mode 10 = Q3_K）
          if outDim == 32 {
            let tokenIds = [0, 3, 17, 31, 5]
            let cEmb = try cpu.allocateTensor(shape: TensorShape([tokenIds.count, inDim]))
            let gEmb = try gpu.allocateTensor(shape: TensorShape([tokenIds.count, inDim]))
            defer {
              cpu.release(cEmb.buffer)
              gpu.release(gEmb.buffer)
            }
            try cpu.quantizedEmbeddingLookup(table: cpuW, tokenIds: tokenIds, output: cEmb)
            try gpu.quantizedEmbeddingLookup(table: gpuW, tokenIds: tokenIds, output: gEmb)
            let refEmb = try cpu.downloadFloat32(cEmb)
            let gotEmb = try gpu.downloadFloat32(gEmb)
            let embErr = maxRelativeError(gotEmb, refEmb)
            #expect(
              embErr < 1e-4,
              "embedding format=\(format.displayName) relErr=\(embErr)"
            )
          }
        }
      }
    }

    @Test(
      "Q2_K / Q3_K の Indirect MoE（Decode 直接 Q8_1・MTP グルーピング・Prefill CoopMat16/32・Streamed MiniBatch）が CPU 参照と一致する",
      .enabled(if: isPhase17VulkanEnabled())
    )
    func indirectMoEDecodeAndPrefillParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let hiddenDim = 256
      let interDim = 256
      let numExperts = 4
      let topK = 2

      for format: QuantFormat in [.ggmlQ2K, .ggmlQ3K] {
        let gateSliceBytes = try TensorShape([interDim, hiddenDim]).byteCount(quantFormat: format)
        let downSliceBytes = try TensorShape([hiddenDim, interDim]).byteCount(quantFormat: format)

        var gateAll: [UInt8] = []
        var upAll: [UInt8] = []
        var downAll: [UInt8] = []
        for e in 0..<numExperts {
          gateAll += try makeDeterministicLowBitKQuantBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 100 + e)
          upAll += try makeDeterministicLowBitKQuantBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 200 + e)
          downAll += try makeDeterministicLowBitKQuantBytes(
            outFeatures: hiddenDim, inFeatures: interDim, format: format, seed: 300 + e)
        }

        let gGateBuf = try gpu.allocate(bytes: gateAll.count, usage: .weights)
        let gUpBuf = try gpu.allocate(bytes: upAll.count, usage: .weights)
        let gDownBuf = try gpu.allocate(bytes: downAll.count, usage: .weights)
        let cGateBuf = try cpu.allocate(bytes: gateAll.count, usage: .weights)
        let cUpBuf = try cpu.allocate(bytes: upAll.count, usage: .weights)
        let cDownBuf = try cpu.allocate(bytes: downAll.count, usage: .weights)
        defer {
          gpu.release(gGateBuf)
          gpu.release(gUpBuf)
          gpu.release(gDownBuf)
          cpu.release(cGateBuf)
          cpu.release(cUpBuf)
          cpu.release(cDownBuf)
        }
        try gateAll.withUnsafeBytes {
          try gpu.upload($0, to: gGateBuf, offset: 0)
          try cpu.upload($0, to: cGateBuf, offset: 0)
        }
        try upAll.withUnsafeBytes {
          try gpu.upload($0, to: gUpBuf, offset: 0)
          try cpu.upload($0, to: cUpBuf, offset: 0)
        }
        try downAll.withUnsafeBytes {
          try gpu.upload($0, to: gDownBuf, offset: 0)
          try cpu.upload($0, to: cDownBuf, offset: 0)
        }

        let gGateViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gGateBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let gUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gUpBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let gDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gDownBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: format, byteOffset: $0 * downSliceBytes)
        }
        let cGateViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cGateBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let cUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cUpBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: $0 * gateSliceBytes)
        }
        let cDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cDownBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: format, byteOffset: $0 * downSliceBytes)
        }

        let gGateMat = try #require(ExpertMatrix(gGateViews))
        let gUpMat = try #require(ExpertMatrix(gUpViews))
        let gDownMat = try #require(ExpertMatrix(gDownViews))

        // Helper: CPU reference for MoE routed output given router logits
        func cpuReferenceMoE(
          xData: [Float],
          seqLen: Int,
          routerLogits: [Float],
          sharedOut: [Float]?,
          sharedGateRaw: Float?
        ) throws -> [Float] {
          var out = [Float](repeating: 0, count: seqLen * hiddenDim)
          if let sOut = sharedOut, let sGate = sharedGateRaw {
            let gScale = 1.0 / (1.0 + expf(-sGate))
            for i in 0..<out.count { out[i] = gScale * sOut[i] }
          }
          for t in 0..<seqLen {
            let rowX = Array(xData[(t * hiddenDim)..<((t + 1) * hiddenDim)])
            let cX = try cpu.uploadFloat32(rowX, shape: TensorShape([1, hiddenDim]))
            defer { cpu.release(cX.buffer) }
            let rowLogits = Array(routerLogits[(t * numExperts)..<((t + 1) * numExperts)])
            let maxL = rowLogits.max() ?? 0
            let exps = rowLogits.map { expf($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let probs = exps.map { $0 / sumE }
            let ranked = probs.enumerated().sorted { $0.element > $1.element }.prefix(topK)
            let wSum = ranked.reduce(Float(0)) { $0 + $1.element }
            for item in ranked {
              let e = item.offset
              let w = item.element / wSum
              let cG = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
              let cU = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
              let cD = try cpu.allocateTensor(shape: TensorShape([1, hiddenDim]))
              defer {
                cpu.release(cG.buffer)
                cpu.release(cU.buffer)
                cpu.release(cD.buffer)
              }
              try cpu.linear(input: cX, weight: cGateViews[e], output: cG)
              try cpu.linear(input: cX, weight: cUpViews[e], output: cU)
              let gF = try cpu.downloadFloat32(cG)
              let uF = try cpu.downloadFloat32(cU)
              let actF = zip(gF, uF).map { ($0 / (1.0 + expf(-$0))) * $1 }
              let cAct = try cpu.uploadFloat32(actF, shape: TensorShape([1, interDim]))
              defer { cpu.release(cAct.buffer) }
              try cpu.linear(input: cAct, weight: cDownViews[e], output: cD)
              let dF = try cpu.downloadFloat32(cD)
              for d in 0..<hiddenDim {
                out[t * hiddenDim + d] += w * dF[d]
              }
            }
          }
          return out
        }

        // 1. Decode (seqLen = 1):
        //    1a) linearIndirectGateUpDownQ81Decode (gate_up_q81_dp4a + dp4a_id)
        //    1b) forwardIndirectMoEDecode (gate_up_q81_dp4a + down_reduce_dp4a + shared expert)
        do {
          let x1: [Float] = (0..<hiddenDim).map { sin(Float($0) * 0.05) * 0.5 }
          let logits1: [Float] = [0.1, 1.4, -0.3, 0.8]
          let gX1 = try gpu.uploadFloat32(x1, shape: TensorShape([1, hiddenDim]))
          let gLogits = try gpu.uploadFloat32(logits1, shape: TensorShape([1, numExperts]))
          let gPacked = try gpu.allocate(bytes: 8 * topK, usage: .storage)
          let gPerSlotOut = try gpu.allocateTensor(shape: TensorShape([topK, hiddenDim]))
          let gAccum = try gpu.uploadFloat32(
            [Float](repeating: 0, count: hiddenDim), shape: TensorShape([1, hiddenDim]))
          defer {
            gpu.release(gX1.buffer)
            gpu.release(gLogits.buffer)
            gpu.release(gPacked)
            gpu.release(gPerSlotOut.buffer)
            gpu.release(gAccum.buffer)
          }
          try gpu.moeRouterTopKDevice(
            logits: gLogits, topK: topK, normalizeWeights: true, outPacked: gPacked)
          let q81OK = try gpu.linearIndirectGateUpDownQ81Decode(
            input: gX1, gate: gGateMat, up: gUpMat, down: gDownMat,
            topkPacked: gPacked, topK: topK, output: gPerSlotOut)
          #expect(q81OK == (gpu.device.integerDotProduct4x8Enabled && gpu.device.supportsWave32))
          if q81OK {
            try gpu.moeReduceWeightedDevice(
              accum: gAccum, expertOutputs: gPerSlotOut, topkPacked: gPacked, topK: topK)
            let ref = try cpuReferenceMoE(
              xData: x1, seqLen: 1, routerLogits: logits1,
              sharedOut: nil, sharedGateRaw: nil)
            let got = try gpu.downloadFloat32(gAccum)
            let relErr = maxRelativeError(got, ref)
            #expect(relErr < 0.02, "Decode Q8_1 MoE format=\(format.displayName) relErr=\(relErr)")
          }

          // 1b) forwardIndirectMoEDecode（down_reduce_dp4a を含む完全 Decode パイプライン）
          let routerWData: [Float] = (0..<(numExperts * hiddenDim)).map { idx in
            let e = idx / hiddenDim
            let k = idx % hiddenDim
            return (k == 0) ? (logits1[e] / x1[0]) : 0.0
          }
          // x1[0] == 0 なので k == 1 を使う（sin(0.05) != 0）
          let routerWDataSafe: [Float] = (0..<(numExperts * hiddenDim)).map { idx in
            let e = idx / hiddenDim
            let k = idx % hiddenDim
            return (k == 1) ? (logits1[e] / x1[1]) : 0.0
          }
          _ = routerWData
          let sharedGateW = try makeDeterministicLowBitKQuantBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 401)
          let sharedUpW = try makeDeterministicLowBitKQuantBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 402)
          let sharedDownW = try makeDeterministicLowBitKQuantBytes(
            outFeatures: hiddenDim, inFeatures: interDim, format: format, seed: 403)
          let sharedExpertGateData: [Float] = (0..<hiddenDim).map { $0 == 1 ? (0.65 / x1[1]) : 0.0 }

          let gRouterBuf = try gpu.uploadFloat32(
            routerWDataSafe, shape: TensorShape([numExperts, hiddenDim]))
          let gSEGateBuf = try gpu.uploadFloat32(
            sharedExpertGateData, shape: TensorShape([1, hiddenDim]))
          let gSGBuf = try gpu.allocate(bytes: sharedGateW.count, usage: .weights)
          let gSUBuf = try gpu.allocate(bytes: sharedUpW.count, usage: .weights)
          let gSDBuf = try gpu.allocate(bytes: sharedDownW.count, usage: .weights)
          let cSGBuf = try cpu.allocate(bytes: sharedGateW.count, usage: .weights)
          let cSUBuf = try cpu.allocate(bytes: sharedUpW.count, usage: .weights)
          let cSDBuf = try cpu.allocate(bytes: sharedDownW.count, usage: .weights)
          defer {
            gpu.release(gRouterBuf.buffer)
            gpu.release(gSEGateBuf.buffer)
            gpu.release(gSGBuf)
            gpu.release(gSUBuf)
            gpu.release(gSDBuf)
            cpu.release(cSGBuf)
            cpu.release(cSUBuf)
            cpu.release(cSDBuf)
          }
          try sharedGateW.withUnsafeBytes {
            try gpu.upload($0, to: gSGBuf, offset: 0)
            try cpu.upload($0, to: cSGBuf, offset: 0)
          }
          try sharedUpW.withUnsafeBytes {
            try gpu.upload($0, to: gSUBuf, offset: 0)
            try cpu.upload($0, to: cSUBuf, offset: 0)
          }
          try sharedDownW.withUnsafeBytes {
            try gpu.upload($0, to: gSDBuf, offset: 0)
            try cpu.upload($0, to: cSDBuf, offset: 0)
          }

          let gRouterMat = try MatrixWeightView(
            buffer: gRouterBuf.buffer, outFeatures: numExperts, inFeatures: hiddenDim,
            quantFormat: .none(.float32))
          let gSEGateMat = try MatrixWeightView(
            buffer: gSEGateBuf.buffer, outFeatures: 1, inFeatures: hiddenDim,
            quantFormat: .none(.float32))
          let gSGMat = try MatrixWeightView(
            buffer: gSGBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: format)
          let gSUMat = try MatrixWeightView(
            buffer: gSUBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: format)
          let gSDMat = try MatrixWeightView(
            buffer: gSDBuf, outFeatures: hiddenDim, inFeatures: interDim, quantFormat: format)

          if let fullOut = try gpu.forwardIndirectMoEDecode(
            hiddenStates: gX1,
            routerGate: gRouterMat,
            sharedGateProj: gSGMat,
            sharedUpProj: gSUMat,
            sharedDownProj: gSDMat,
            sharedExpertGate: gSEGateMat,
            routedGate: gGateMat,
            routedUp: gUpMat,
            routedDown: gDownMat,
            topK: topK,
            normalizeWeights: true
          ) {
            defer { gpu.release(fullOut.buffer) }
            let cX1 = try cpu.uploadFloat32(x1, shape: TensorShape([1, hiddenDim]))
            let cSG = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
            let cSU = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
            let cSD = try cpu.allocateTensor(shape: TensorShape([1, hiddenDim]))
            defer {
              cpu.release(cX1.buffer)
              cpu.release(cSG.buffer)
              cpu.release(cSU.buffer)
              cpu.release(cSD.buffer)
            }
            try cpu.linear(
              input: cX1,
              weight: try MatrixWeightView(
                buffer: cSGBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: format),
              output: cSG)
            try cpu.linear(
              input: cX1,
              weight: try MatrixWeightView(
                buffer: cSUBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: format),
              output: cSU)
            let sgF = try cpu.downloadFloat32(cSG)
            let suF = try cpu.downloadFloat32(cSU)
            let sActF = zip(sgF, suF).map { ($0 / (1.0 + expf(-$0))) * $1 }
            let cSAct = try cpu.uploadFloat32(sActF, shape: TensorShape([1, interDim]))
            defer { cpu.release(cSAct.buffer) }
            try cpu.linear(
              input: cSAct,
              weight: try MatrixWeightView(
                buffer: cSDBuf, outFeatures: hiddenDim, inFeatures: interDim, quantFormat: format),
              output: cSD)
            let sOutF = try cpu.downloadFloat32(cSD)
            let ref = try cpuReferenceMoE(
              xData: x1, seqLen: 1, routerLogits: logits1,
              sharedOut: sOutF, sharedGateRaw: 0.65)
            let got = try gpu.downloadFloat32(fullOut)
            let relErr = maxRelativeError(got, ref)
            #expect(
              relErr < 0.02,
              "forwardIndirectMoEDecode format=\(format.displayName) relErr=\(relErr)"
            )
          }
        }

        // 2. Prefill (seqLen = 4 [dp4a grouped], 20 [CoopMat16], 128 [CoopMat32])
        for seqLen in [4, 20, 128] {
          let xSeq: [Float] = (0..<(seqLen * hiddenDim)).map {
            sin(Float($0) * 0.037) * 0.4 + cos(Float($0) * 0.019) * 0.2
          }
          let logitsSeq: [Float] = (0..<(seqLen * numExperts)).map { idx in
            let t = idx / numExperts
            let e = idx % numExperts
            return sin(Float(t * 7 + e * 3 + 1)) * 1.5
          }
          let gX = try gpu.uploadFloat32(xSeq, shape: TensorShape([seqLen, hiddenDim]))
          let gLogits = try gpu.uploadFloat32(logitsSeq, shape: TensorShape([seqLen, numExperts]))
          let gPacked = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
          let gAccum = try gpu.uploadFloat32(
            [Float](repeating: 0, count: seqLen * hiddenDim),
            shape: TensorShape([seqLen, hiddenDim]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gLogits.buffer)
            gpu.release(gPacked)
            gpu.release(gAccum.buffer)
          }
          try gpu.moeRouterTopKDevice(
            logits: gLogits, topK: topK, normalizeWeights: true, outPacked: gPacked)
          try gpu.forwardIndirectMoERoutedPrefill(
            input: gX, gate: gGateMat, up: gUpMat, down: gDownMat,
            topkPacked: gPacked, topK: topK, accum: gAccum)
          let ref = try cpuReferenceMoE(
            xData: xSeq, seqLen: seqLen, routerLogits: logitsSeq,
            sharedOut: nil, sharedGateRaw: nil)
          let got = try gpu.downloadFloat32(gAccum)
          let relErr = maxRelativeError(got, ref)
          #expect(
            relErr < 0.025,
            "Prefill MoE format=\(format.displayName) seqLen=\(seqLen) relErr=\(relErr)"
          )
        }

        // 3. Streamed MoE MiniBatch (CoopMat16)
        if gpu.supportsFastMoEStreaming {
          let seqLen = 20
          let xSeq: [Float] = (0..<(seqLen * hiddenDim)).map { sin(Float($0) * 0.031) * 0.5 }
          let gX = try gpu.uploadFloat32(xSeq, shape: TensorShape([seqLen, hiddenDim]))
          let gAccum = try gpu.uploadFloat32(
            [Float](repeating: 0, count: seqLen * hiddenDim),
            shape: TensorShape([seqLen, hiddenDim]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gAccum.buffer)
          }
          var assignments: [[(token: Int, weight: Float)]] = Array(
            repeating: [], count: numExperts)
          var logitsSeq = [Float](repeating: -100, count: seqLen * numExperts)
          for t in 0..<seqLen {
            let e0 = t % numExperts
            let e1 = (t + 1) % numExperts
            assignments[e0].append((token: t, weight: 0.7))
            assignments[e1].append((token: t, weight: 0.3))
            logitsSeq[t * numExperts + e0] = logf(0.7)
            logitsSeq[t * numExperts + e1] = logf(0.3)
          }
          let ok = try gpu.forwardStreamedMoEMiniBatch(
            input: gX, gate: gGateMat, up: gUpMat, down: gDownMat,
            assignmentsByLocalExpert: assignments, accum: gAccum)
          #expect(ok)
          let ref = try cpuReferenceMoE(
            xData: xSeq, seqLen: seqLen, routerLogits: logitsSeq,
            sharedOut: nil, sharedGateRaw: nil)
          let got = try gpu.downloadFloat32(gAccum)
          let relErr = maxRelativeError(got, ref)
          #expect(
            relErr < 0.025,
            "Streamed MoE format=\(format.displayName) relErr=\(relErr)"
          )
        }
      }
    }
  #endif
}
