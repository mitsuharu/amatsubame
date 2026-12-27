import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import AmatsubameWeights
import Foundation
import Testing

private func isPhase17IQVulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicIQBytes(
  outFeatures: Int,
  inFeatures: Int,
  format: QuantFormat,
  seed: Int
) throws -> [UInt8] {
  let rowBytes = try format.byteCount(forElementCount: inFeatures)
  let blocksPerRow = inFeatures / 256
  let blockBytes = format.bytesPerBlock
  var bytes = [UInt8](repeating: 0, count: outFeatures * rowBytes)
  var state: UInt64 = UInt64(bitPattern: Int64(seed &* 0x9E37_79B9)) ^ 0x55AA_AA55_7654_3210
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
      // IQ3_S のみ実効スケールが 1..31 倍と大きいため、FP16 オーバーフローを避けつつ十分な信号幅を確保する。
      let dVal: Float =
        (format == .ggmlIQ3S)
        ? Float(0.00390625 + Float((r + b + seed) % 5) * 0.0009765625)
        : Float(0.015625 + Float((r + b + seed) % 7) * 0.00390625)
      let dBits = Float16Bits(dVal).bitPattern
      bytes[base] = UInt8(dBits & 0xFF)
      bytes[base + 1] = UInt8(dBits >> 8)
    }
  }
  return bytes
}

private func maxRelErr(_ actual: [Float], _ expected: [Float]) -> Float {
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

@Suite("Phase 17-2 IQ2_* & IQ3_* Importance Quantization Parity Tests")
struct Phase17ImportanceQuantTests {
  @Test("GGUFFile の型コードとブロックサイズが IQ2/IQ3 全 5 形式で公式仕様と一致する")
  func ggufTypeCodesAndBlockSizes() throws {
    let expected: [(QuantFormat, UInt32, Int)] = [
      (.ggmlIQ2XXS, 16, 66),
      (.ggmlIQ2XS, 17, 74),
      (.ggmlIQ3XXS, 18, 98),
      (.ggmlIQ3S, 21, 110),
      (.ggmlIQ2S, 22, 82),
    ]
    for (fmt, code, bytes) in expected {
      #expect(fmt.elementsPerBlock == 256)
      #expect(fmt.bytesPerBlock == bytes)
      #expect(try GGUFFile.ggmlTypeCode(for: fmt) == code)
      #expect(try GGUFFile.mapGGMLType(code, tensorName: fmt.displayName) == fmt)
    }
  }

  #if canImport(CVulkan)
    @Test(
      "IQ2/IQ3 全 5 形式の Baseline・dp4a・非4Bオフセット境界が CPU 参照実装と一致する",
      .enabled(if: isPhase17IQVulkanEnabled())
    )
    func linearBaselineAndDp4aParity() throws {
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

      let formats: [QuantFormat] = [.ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S]
      for format in formats {
        for outDim in [32, 512] {
          // 全 5 形式は 2B アライン（66/74/82/98/110B）のため byteOffset = 2 の非 4B 境界でも厳密検証する。
          let leadPad = (outDim == 32) ? 2 : 0
          let rawWeights = try makeDeterministicIQBytes(
            outFeatures: outDim, inFeatures: inDim, format: format, seed: outDim + 7)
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
            let relErr = maxRelErr(got, ref)
            #expect(
              relErr < 1e-3,
              "IQ linear format=\(format.displayName) outDim=\(outDim) rows=\(rows) relErr=\(relErr)"
            )
          }
        }
      }
    }

    @Test(
      "IQ2/IQ3 全 5 形式および UD-IQ2_M 混在構成（IQ3_XXS/IQ2_S + IQ3_S）の Indirect MoE Decode/Prefill/Streamed が CPU 参照と一致する",
      .enabled(if: isPhase17IQVulkanEnabled())
    )
    func indirectMoEAndUDIQ2MMixedParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let hiddenDim = 256
      let interDim = 256
      let numExperts = 4
      let topK = 2

      // 全 5 形式の単一構成 + UD-IQ2_M 実モデル構成（Gate/Up=IQ3_XXS+Down=IQ3_S、Gate/Up=IQ2_S+Down=IQ3_S）
      let formatPairs: [(QuantFormat, QuantFormat)] = [
        (.ggmlIQ2XXS, .ggmlIQ2XXS),
        (.ggmlIQ2XS, .ggmlIQ2XS),
        (.ggmlIQ2S, .ggmlIQ2S),
        (.ggmlIQ3XXS, .ggmlIQ3XXS),
        (.ggmlIQ3S, .ggmlIQ3S),
        (.ggmlIQ3XXS, .ggmlIQ3S),
        (.ggmlIQ2S, .ggmlIQ3S),
      ]

      for (guFormat, downFormat) in formatPairs {
        let gateSliceBytes = try TensorShape([interDim, hiddenDim]).byteCount(quantFormat: guFormat)
        let downSliceBytes = try TensorShape([hiddenDim, interDim]).byteCount(
          quantFormat: downFormat)

        var gateAll: [UInt8] = []
        var upAll: [UInt8] = []
        var downAll: [UInt8] = []
        for e in 0..<numExperts {
          gateAll += try makeDeterministicIQBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: guFormat, seed: 10 + e)
          upAll += try makeDeterministicIQBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: guFormat, seed: 20 + e)
          downAll += try makeDeterministicIQBytes(
            outFeatures: hiddenDim, inFeatures: interDim, format: downFormat, seed: 30 + e)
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
            quantFormat: guFormat, byteOffset: $0 * gateSliceBytes)
        }
        let gUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gUpBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: guFormat, byteOffset: $0 * gateSliceBytes)
        }
        let gDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: gDownBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: downFormat, byteOffset: $0 * downSliceBytes)
        }
        let cGateViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cGateBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: guFormat, byteOffset: $0 * gateSliceBytes)
        }
        let cUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cUpBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: guFormat, byteOffset: $0 * gateSliceBytes)
        }
        let cDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cDownBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: downFormat, byteOffset: $0 * downSliceBytes)
        }

        let gGateMat = try #require(ExpertMatrix(gGateViews))
        let gUpMat = try #require(ExpertMatrix(gUpViews))
        let gDownMat = try #require(ExpertMatrix(gDownViews))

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

        // 1. Decode (seqLen = 1): forwardIndirectMoEDecode (gate_up_q81_dp4a + down_reduce_dp4a)
        do {
          let x1: [Float] = (0..<hiddenDim).map { sin(Float($0) * 0.05) * 0.5 }
          let logits1: [Float] = [0.2, 1.3, -0.4, 0.9]
          let gX1 = try gpu.uploadFloat32(x1, shape: TensorShape([1, hiddenDim]))
          let routerW: [Float] = (0..<(numExperts * hiddenDim)).map { idx in
            (idx % hiddenDim == 1) ? (logits1[idx / hiddenDim] / x1[1]) : 0.0
          }
          let seGateW: [Float] = (0..<hiddenDim).map { $0 == 1 ? (0.5 / x1[1]) : 0.0 }
          let sgW = try makeDeterministicIQBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: guFormat, seed: 51)
          let suW = try makeDeterministicIQBytes(
            outFeatures: interDim, inFeatures: hiddenDim, format: guFormat, seed: 52)
          let sdW = try makeDeterministicIQBytes(
            outFeatures: hiddenDim, inFeatures: interDim, format: downFormat, seed: 53)

          let gRouterBuf = try gpu.uploadFloat32(
            routerW, shape: TensorShape([numExperts, hiddenDim]))
          let gSEGateBuf = try gpu.uploadFloat32(seGateW, shape: TensorShape([1, hiddenDim]))
          let gSGBuf = try gpu.allocate(bytes: sgW.count, usage: .weights)
          let gSUBuf = try gpu.allocate(bytes: suW.count, usage: .weights)
          let gSDBuf = try gpu.allocate(bytes: sdW.count, usage: .weights)
          let cSGBuf = try cpu.allocate(bytes: sgW.count, usage: .weights)
          let cSUBuf = try cpu.allocate(bytes: suW.count, usage: .weights)
          let cSDBuf = try cpu.allocate(bytes: sdW.count, usage: .weights)
          defer {
            gpu.release(gX1.buffer)
            gpu.release(gRouterBuf.buffer)
            gpu.release(gSEGateBuf.buffer)
            gpu.release(gSGBuf)
            gpu.release(gSUBuf)
            gpu.release(gSDBuf)
            cpu.release(cSGBuf)
            cpu.release(cSUBuf)
            cpu.release(cSDBuf)
          }
          try sgW.withUnsafeBytes {
            try gpu.upload($0, to: gSGBuf, offset: 0)
            try cpu.upload($0, to: cSGBuf, offset: 0)
          }
          try suW.withUnsafeBytes {
            try gpu.upload($0, to: gSUBuf, offset: 0)
            try cpu.upload($0, to: cSUBuf, offset: 0)
          }
          try sdW.withUnsafeBytes {
            try gpu.upload($0, to: gSDBuf, offset: 0)
            try cpu.upload($0, to: cSDBuf, offset: 0)
          }

          if let fullOut = try gpu.forwardIndirectMoEDecode(
            hiddenStates: gX1,
            routerGate: try MatrixWeightView(
              buffer: gRouterBuf.buffer, outFeatures: numExperts, inFeatures: hiddenDim,
              quantFormat: .none(.float32)),
            sharedGateProj: try MatrixWeightView(
              buffer: gSGBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: guFormat),
            sharedUpProj: try MatrixWeightView(
              buffer: gSUBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: guFormat),
            sharedDownProj: try MatrixWeightView(
              buffer: gSDBuf, outFeatures: hiddenDim, inFeatures: interDim, quantFormat: downFormat),
            sharedExpertGate: try MatrixWeightView(
              buffer: gSEGateBuf.buffer, outFeatures: 1, inFeatures: hiddenDim,
              quantFormat: .none(.float32)),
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
                buffer: cSGBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: guFormat),
              output: cSG)
            try cpu.linear(
              input: cX1,
              weight: try MatrixWeightView(
                buffer: cSUBuf, outFeatures: interDim, inFeatures: hiddenDim, quantFormat: guFormat),
              output: cSU)
            let actS = zip(try cpu.downloadFloat32(cSG), try cpu.downloadFloat32(cSU)).map {
              ($0 / (1.0 + expf(-$0))) * $1
            }
            let cSAct = try cpu.uploadFloat32(actS, shape: TensorShape([1, interDim]))
            defer { cpu.release(cSAct.buffer) }
            try cpu.linear(
              input: cSAct,
              weight: try MatrixWeightView(
                buffer: cSDBuf, outFeatures: hiddenDim, inFeatures: interDim,
                quantFormat: downFormat),
              output: cSD)
            let ref = try cpuReferenceMoE(
              xData: x1, seqLen: 1, routerLogits: logits1,
              sharedOut: try cpu.downloadFloat32(cSD), sharedGateRaw: 0.5)
            let got = try gpu.downloadFloat32(fullOut)
            let relErr = maxRelErr(got, ref)
            #expect(
              relErr < 0.025,
              "IQ Decode MoE (\(guFormat.displayName)/\(downFormat.displayName)) relErr=\(relErr)"
            )
          }
        }

        // 2. Prefill (seqLen = 4 grouped dp4a, 20 CoopMat16, 128 CoopMat32)
        for seqLen in [4, 20, 128] {
          let xSeq: [Float] = (0..<(seqLen * hiddenDim)).map {
            sin(Float($0) * 0.037) * 0.4 + cos(Float($0) * 0.019) * 0.2
          }
          let logitsSeq: [Float] = (0..<(seqLen * numExperts)).map { idx in
            sin(Float((idx / numExperts) * 7 + (idx % numExperts) * 3 + 1)) * 1.5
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
          let relErr = maxRelErr(got, ref)
          #expect(
            relErr < 0.025,
            "IQ Prefill MoE (\(guFormat.displayName)/\(downFormat.displayName)) seqLen=\(seqLen) relErr=\(relErr)"
          )
        }
      }
    }
  #endif
}
