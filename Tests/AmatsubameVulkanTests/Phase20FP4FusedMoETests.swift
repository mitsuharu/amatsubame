import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameWeights
import Foundation
import Testing

@testable import AmatsubameVulkan

private func isPhase20FP4VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeFP4Weights(
  outFeatures: Int,
  inFeatures: Int,
  format: QuantFormat,
  seed: Int
) throws -> [UInt8] {
  let rowBytes = try format.byteCount(forElementCount: inFeatures)
  let blockElems = format.elementsPerBlock
  let blockBytes = format.bytesPerBlock
  let blocksPerRow = inFeatures / blockElems
  var bytes = [UInt8](repeating: 0, count: outFeatures * rowBytes)
  var state: UInt64 = UInt64(bitPattern: Int64(seed &* 0x9E37_79B9)) ^ 0x1357_9BDF_2468_ACE0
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
      if format == .ggmlMXFP4 {
        // E8M0: 120..126 -> 2^(-8)..2^(-2) (FP16/FP32 でオーバーフローしない安全域)
        bytes[base] = UInt8(120 + ((r + b + seed) % 7))
      } else if format == .ggmlNVFP4 {
        // UE4M3: exp=3..6, man=0..7
        for s in 0..<4 {
          let exp = UInt8(3 + ((r + b + s + seed) % 4))
          let man = UInt8((r * 5 + b + s + seed) % 8)
          bytes[base + s] = (exp << 3) | man
        }
      }
    }
  }
  return bytes
}

private func maxRelErrFP4MoE(_ actual: [Float], _ expected: [Float]) -> Float {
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

@Suite("Phase 20-4 FP4 Fused MoE Decode & CoopMat Prefill Tests")
struct Phase20FP4FusedMoETests {
  #if canImport(CVulkan)
    @Test("MXFP4 / NVFP4 MoE 新規 12 シェーダーがすべて Wave32 要求対象に含まれる")
    func fp4MoEShadersRequireWave32() {
      let names = [
        "linear_mxfp4_moe_coopmat",
        "linear_mxfp4_moe_gate_up_coopmat",
        "linear_mxfp4_moe_coopmat32",
        "linear_mxfp4_moe_gate_up_coopmat32",
        "linear_mxfp4_moe_gate_up_q81_dp4a",
        "linear_mxfp4_moe_down_reduce_dp4a",
        "linear_nvfp4_moe_coopmat",
        "linear_nvfp4_moe_gate_up_coopmat",
        "linear_nvfp4_moe_coopmat32",
        "linear_nvfp4_moe_gate_up_coopmat32",
        "linear_nvfp4_moe_gate_up_q81_dp4a",
        "linear_nvfp4_moe_down_reduce_dp4a",
      ]
      for name in names {
        #expect(
          VulkanPipelineCache.requiresSubgroupSize32(named: name),
          "Expected Wave32 subgroup requirement for \(name)"
        )
      }
    }

    @Test(
      "MXFP4 / NVFP4 の Decode 融合 MoE（4-Wave & Q8_1 直接接続）と Prefill CoopMat16/32・Streamed MiniBatch が CPUBackend と一致する",
      .enabled(if: isPhase20FP4VulkanEnabled())
    )
    func fp4FusedMoEDecodeAndPrefillParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let hiddenDim = 512
      let interDim = 256
      let sharedInter = 256
      let numExperts = 8
      let topK = 4

      for format in [QuantFormat.ggmlMXFP4, .ggmlNVFP4] {
        // 非 4B 境界オフセット（MXFP4 は 17B ブロックで任意のバイト境界になり得る）も含めて検証する。
        let leadPad = (format == .ggmlMXFP4) ? 1 : 0
        let gateSliceBytes = try TensorShape([interDim, hiddenDim]).byteCount(quantFormat: format)
        let downSliceBytes = try TensorShape([hiddenDim, interDim]).byteCount(quantFormat: format)

        var gateAll = [UInt8](repeating: 0, count: leadPad)
        var upAll = [UInt8](repeating: 0, count: leadPad)
        var downAll = [UInt8](repeating: 0, count: leadPad)
        for e in 0..<numExperts {
          gateAll += try makeFP4Weights(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 100 + e)
          upAll += try makeFP4Weights(
            outFeatures: interDim, inFeatures: hiddenDim, format: format, seed: 200 + e)
          downAll += try makeFP4Weights(
            outFeatures: hiddenDim, inFeatures: interDim, format: format, seed: 300 + e)
        }
        // readU32LE が末尾 1..3 バイト境界を跨ぐケースでも安全に読めるよう末尾に 4B パディングを付与
        gateAll += [0, 0, 0, 0]
        upAll += [0, 0, 0, 0]
        downAll += [0, 0, 0, 0]

        let gGBuf = try gpu.allocate(bytes: gateAll.count, usage: .weights)
        let gUBuf = try gpu.allocate(bytes: upAll.count, usage: .weights)
        let gDBuf = try gpu.allocate(bytes: downAll.count, usage: .weights)
        let cGBuf = try cpu.allocate(bytes: gateAll.count, usage: .weights)
        let cUBuf = try cpu.allocate(bytes: upAll.count, usage: .weights)
        let cDBuf = try cpu.allocate(bytes: downAll.count, usage: .weights)
        defer {
          gpu.release(gGBuf)
          gpu.release(gUBuf)
          gpu.release(gDBuf)
          cpu.release(cGBuf)
          cpu.release(cUBuf)
          cpu.release(cDBuf)
        }
        try gateAll.withUnsafeBytes {
          try gpu.upload($0, to: gGBuf, offset: 0)
          try cpu.upload($0, to: cGBuf, offset: 0)
        }
        try upAll.withUnsafeBytes {
          try gpu.upload($0, to: gUBuf, offset: 0)
          try cpu.upload($0, to: cUBuf, offset: 0)
        }
        try downAll.withUnsafeBytes {
          try gpu.upload($0, to: gDBuf, offset: 0)
          try cpu.upload($0, to: cDBuf, offset: 0)
        }

        let gGateMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map {
              try MatrixWeightView(
                buffer: gGBuf, outFeatures: interDim, inFeatures: hiddenDim,
                quantFormat: format, byteOffset: leadPad + $0 * gateSliceBytes)
            }))
        let gUpMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map {
              try MatrixWeightView(
                buffer: gUBuf, outFeatures: interDim, inFeatures: hiddenDim,
                quantFormat: format, byteOffset: leadPad + $0 * gateSliceBytes)
            }))
        let gDownMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map {
              try MatrixWeightView(
                buffer: gDBuf, outFeatures: hiddenDim, inFeatures: interDim,
                quantFormat: format, byteOffset: leadPad + $0 * downSliceBytes)
            }))

        let cGateViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cGBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: leadPad + $0 * gateSliceBytes)
        }
        let cUpViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cUBuf, outFeatures: interDim, inFeatures: hiddenDim,
            quantFormat: format, byteOffset: leadPad + $0 * gateSliceBytes)
        }
        let cDownViews = try (0..<numExperts).map {
          try MatrixWeightView(
            buffer: cDBuf, outFeatures: hiddenDim, inFeatures: interDim,
            quantFormat: format, byteOffset: leadPad + $0 * downSliceBytes)
        }

        // 1. Decode Q8_1 直接接続: linearIndirectGateUpDownQ81Decode
        do {
          let xData: [Float] = (0..<hiddenDim).map { sin(Float($0) * 0.041) * 0.45 }
          let logits: [Float] = [0.1, 0.9, -0.3, 1.4, 0.6, -0.8, 1.1, 0.2]
          let gX = try gpu.uploadFloat32(xData, shape: TensorShape([1, hiddenDim]))
          let gLogits = try gpu.uploadFloat32(logits, shape: TensorShape([1, numExperts]))
          let topkBuf = try gpu.allocate(bytes: topK * 8, usage: .storage)
          let gOut = try gpu.allocateTensor(shape: TensorShape([topK, hiddenDim]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gLogits.buffer)
            gpu.release(topkBuf)
            gpu.release(gOut.buffer)
          }
          try gpu.moeRouterTopKDevice(
            logits: gLogits, topK: topK, normalizeWeights: true, outPacked: topkBuf)
          let usedQ81 = try gpu.linearIndirectGateUpDownQ81Decode(
            input: gX, gate: gGateMat, up: gUpMat, down: gDownMat,
            topkPacked: topkBuf, topK: topK, output: gOut)
          if gpu.supportsOffloadedMoEDecodeBatch {
            #expect(
              usedQ81,
              "Expected linearIndirectGateUpDownQ81Decode to take fast path for \(format.displayName)"
            )
            let gotSlots = try gpu.downloadFloat32(gOut)

            let cX = try cpu.uploadFloat32(xData, shape: TensorShape([1, hiddenDim]))
            defer { cpu.release(cX.buffer) }
            let maxL = logits.max() ?? 0
            let exps = logits.map { expf($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let ranked = exps.map { $0 / sumE }.enumerated().sorted { $0.element > $1.element }
              .prefix(topK)
            var refSlots = [Float](repeating: 0, count: topK * hiddenDim)
            for (kIdx, item) in ranked.enumerated() {
              let e = item.offset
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
              for d in 0..<hiddenDim { refSlots[kIdx * hiddenDim + d] = dF[d] }
            }
            let relErr = maxRelErrFP4MoE(gotSlots, refSlots)
            #expect(
              relErr < 2e-2,
              "FP4 linearIndirectGateUpDownQ81Decode format=\(format.displayName) relErr=\(relErr)"
            )
          } else {
            // 非 Wave32 環境（Lavapipe 等）では安全にフォールバックすることを確認する。
            #expect(!usedQ81)
          }
        }

        // 2. Decode フル 4-Wave 融合: forwardIndirectMoEDecode (Shared + Routed + DownReduce)
        do {
          let xData: [Float] = (0..<hiddenDim).map { cos(Float($0) * 0.029) * 0.5 }
          let routerW: [Float] = (0..<(numExperts * hiddenDim)).map {
            sin(Float($0) * 0.013) * 0.12
          }
          let sGateW: [Float] = (0..<(sharedInter * hiddenDim)).map {
            cos(Float($0) * 0.019) * 0.08
          }
          let sUpW: [Float] = (0..<(sharedInter * hiddenDim)).map {
            sin(Float($0) * 0.023) * 0.08
          }
          let sDownW: [Float] = (0..<(hiddenDim * sharedInter)).map {
            cos(Float($0) * 0.017) * 0.08
          }
          let sExpGateW: [Float] = (0..<hiddenDim).map { sin(Float($0) * 0.031) * 0.1 }

          func uploadF32Weight(
            _ vals: [Float], outDim: Int, inDim: Int, backend: any ComputeBackend
          ) throws -> MatrixWeightView {
            let buf = try backend.allocate(bytes: vals.count * 4, usage: .weights)
            try vals.withUnsafeBytes { try backend.upload($0, to: buf, offset: 0) }
            return try MatrixWeightView(
              buffer: buf, outFeatures: outDim, inFeatures: inDim, quantFormat: .none(.float32))
          }

          let gX = try gpu.uploadFloat32(xData, shape: TensorShape([1, hiddenDim]))
          let gRouter = try uploadF32Weight(
            routerW, outDim: numExperts, inDim: hiddenDim, backend: gpu)
          let gSGate = try uploadF32Weight(
            sGateW, outDim: sharedInter, inDim: hiddenDim, backend: gpu)
          let gSUp = try uploadF32Weight(
            sUpW, outDim: sharedInter, inDim: hiddenDim, backend: gpu)
          let gSDown = try uploadF32Weight(
            sDownW, outDim: hiddenDim, inDim: sharedInter, backend: gpu)
          let gSExpGate = try uploadF32Weight(
            sExpGateW, outDim: 1, inDim: hiddenDim, backend: gpu)
          defer {
            gpu.release(gX.buffer)
            gpu.release(gRouter.buffer)
            gpu.release(gSGate.buffer)
            gpu.release(gSUp.buffer)
            gpu.release(gSDown.buffer)
            gpu.release(gSExpGate.buffer)
          }

          let maybeFusedOut = try gpu.forwardIndirectMoEDecode(
            hiddenStates: gX,
            routerGate: gRouter,
            sharedGateProj: gSGate,
            sharedUpProj: gSUp,
            sharedDownProj: gSDown,
            sharedExpertGate: gSExpGate,
            routedGate: gGateMat,
            routedUp: gUpMat,
            routedDown: gDownMat,
            topK: topK,
            normalizeWeights: true
          )
          if gpu.supportsOffloadedMoEDecodeBatch {
            let fusedOut = try #require(
              maybeFusedOut,
              "Expected forwardIndirectMoEDecode fast path for \(format.displayName)"
            )
            defer { gpu.release(fusedOut.buffer) }
            let got = try gpu.downloadFloat32(fusedOut)

            // CPU 参照計算
            let cX = try cpu.uploadFloat32(xData, shape: TensorShape([1, hiddenDim]))
            let cRouter = try uploadF32Weight(
              routerW, outDim: numExperts, inDim: hiddenDim, backend: cpu)
            let cSGate = try uploadF32Weight(
              sGateW, outDim: sharedInter, inDim: hiddenDim, backend: cpu)
            let cSUp = try uploadF32Weight(
              sUpW, outDim: sharedInter, inDim: hiddenDim, backend: cpu)
            let cSDown = try uploadF32Weight(
              sDownW, outDim: hiddenDim, inDim: sharedInter, backend: cpu)
            let cSExpGate = try uploadF32Weight(
              sExpGateW, outDim: 1, inDim: hiddenDim, backend: cpu)
            let cLogits = try cpu.allocateTensor(shape: TensorShape([1, numExperts]))
            let cSG = try cpu.allocateTensor(shape: TensorShape([1, sharedInter]))
            let cSU = try cpu.allocateTensor(shape: TensorShape([1, sharedInter]))
            let cSD = try cpu.allocateTensor(shape: TensorShape([1, hiddenDim]))
            let cSGRaw = try cpu.allocateTensor(shape: TensorShape([1, 1]))
            defer {
              cpu.release(cX.buffer)
              cpu.release(cRouter.buffer)
              cpu.release(cSGate.buffer)
              cpu.release(cSUp.buffer)
              cpu.release(cSDown.buffer)
              cpu.release(cSExpGate.buffer)
              cpu.release(cLogits.buffer)
              cpu.release(cSG.buffer)
              cpu.release(cSU.buffer)
              cpu.release(cSD.buffer)
              cpu.release(cSGRaw.buffer)
            }
            try cpu.linear(input: cX, weight: cRouter, output: cLogits)
            try cpu.linear(input: cX, weight: cSGate, output: cSG)
            try cpu.linear(input: cX, weight: cSUp, output: cSU)
            let sgF = try cpu.downloadFloat32(cSG)
            let suF = try cpu.downloadFloat32(cSU)
            let sActF = zip(sgF, suF).map { ($0 / (1.0 + expf(-$0))) * $1 }
            let cSAct = try cpu.uploadFloat32(sActF, shape: TensorShape([1, sharedInter]))
            defer { cpu.release(cSAct.buffer) }
            try cpu.linear(input: cSAct, weight: cSDown, output: cSD)
            try cpu.linear(input: cX, weight: cSExpGate, output: cSGRaw)

            let sOutF = try cpu.downloadFloat32(cSD)
            let sGateScalar = 1.0 / (1.0 + expf(-(try cpu.downloadFloat32(cSGRaw))[0]))
            var ref = sOutF.map { $0 * sGateScalar }

            let logitsF = try cpu.downloadFloat32(cLogits)
            let maxL = logitsF.max() ?? 0
            let exps = logitsF.map { expf($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let ranked = exps.map { $0 / sumE }.enumerated().sorted { $0.element > $1.element }
              .prefix(topK)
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
              for d in 0..<hiddenDim { ref[d] += w * dF[d] }
            }

            let relErr = maxRelErrFP4MoE(got, ref)
            #expect(
              relErr < 2e-2,
              "FP4 forwardIndirectMoEDecode format=\(format.displayName) relErr=\(relErr)"
            )
          } else {
            // 非 Wave32 環境（Lavapipe 等）では安全に nil を返すことを確認する。
            #expect(maybeFusedOut == nil)
          }
        }

        // 3. Prefill CoopMat16 (seqLen=16) & CoopMat32 (seqLen=128)
        for seqLen in [16, 128] {
          let xData: [Float] = (0..<(seqLen * hiddenDim)).map {
            sin(Float($0) * 0.037) * 0.35 + cos(Float($0) * 0.019) * 0.15
          }
          var logits = [Float](repeating: 0, count: seqLen * numExperts)
          for t in 0..<seqLen {
            for e in 0..<numExperts {
              logits[t * numExperts + e] = sin(Float(t * 7 + e * 13) * 0.25)
            }
          }
          let gX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, hiddenDim]))
          let gLogits = try gpu.uploadFloat32(logits, shape: TensorShape([seqLen, numExperts]))
          let topkBuf = try gpu.allocate(bytes: seqLen * topK * 8, usage: .storage)
          let gAccum = try gpu.uploadFloat32(
            [Float](repeating: 0, count: seqLen * hiddenDim),
            shape: TensorShape([seqLen, hiddenDim]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gLogits.buffer)
            gpu.release(topkBuf)
            gpu.release(gAccum.buffer)
          }
          try gpu.moeRouterTopKDevice(
            logits: gLogits, topK: topK, normalizeWeights: true, outPacked: topkBuf)
          try gpu.forwardIndirectMoERoutedPrefill(
            input: gX, gate: gGateMat, up: gUpMat, down: gDownMat,
            topkPacked: topkBuf, topK: topK, accum: gAccum)
          let got = try gpu.downloadFloat32(gAccum)

          // CPU 参照検証（全トークンすると時間がかかるため先頭・中間・末尾 8 トークンを厳密比較）
          let sampleTokens = Array(Set([0, 1, 7, seqLen / 2, seqLen - 2, seqLen - 1])).sorted()
          var gotSample: [Float] = []
          var refSample: [Float] = []
          for t in sampleTokens {
            let tokX = Array(xData[(t * hiddenDim)..<((t + 1) * hiddenDim)])
            let cX = try cpu.uploadFloat32(tokX, shape: TensorShape([1, hiddenDim]))
            defer { cpu.release(cX.buffer) }
            let rowLogits = Array(logits[(t * numExperts)..<((t + 1) * numExperts)])
            let maxL = rowLogits.max() ?? 0
            let exps = rowLogits.map { expf($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let ranked = exps.map { $0 / sumE }.enumerated().sorted { $0.element > $1.element }
              .prefix(topK)
            let wSum = ranked.reduce(Float(0)) { $0 + $1.element }
            var tokRef = [Float](repeating: 0, count: hiddenDim)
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
              for d in 0..<hiddenDim { tokRef[d] += w * dF[d] }
            }
            gotSample += got[(t * hiddenDim)..<((t + 1) * hiddenDim)]
            refSample += tokRef
          }
          let relErr = maxRelErrFP4MoE(gotSample, refSample)
          #expect(
            relErr < 1e-2,
            "FP4 forwardIndirectMoERoutedPrefill format=\(format.displayName) seqLen=\(seqLen) relErr=\(relErr)"
          )
        }

        // 4. Streamed MoE MiniBatch (Hybrid Offload Prefill)
        if gpu.supportsFastMoEStreaming {
          let seqLen = 20
          let xData: [Float] = (0..<(seqLen * hiddenDim)).map { sin(Float($0) * 0.021) * 0.4 }
          let gX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, hiddenDim]))
          let gAccum = try gpu.uploadFloat32(
            [Float](repeating: 0, count: seqLen * hiddenDim),
            shape: TensorShape([seqLen, hiddenDim]))
          defer {
            gpu.release(gX.buffer)
            gpu.release(gAccum.buffer)
          }
          var assignments = [[(token: Int, weight: Float)]](repeating: [], count: numExperts)
          for t in 0..<seqLen {
            let e0 = t % numExperts
            let e1 = (t + 3) % numExperts
            assignments[e0].append((token: t, weight: 0.6))
            assignments[e1].append((token: t, weight: 0.4))
          }
          let ran = try gpu.forwardStreamedMoEMiniBatch(
            input: gX, gate: gGateMat, up: gUpMat, down: gDownMat,
            assignmentsByLocalExpert: assignments, accum: gAccum)
          #expect(
            ran, "Expected forwardStreamedMoEMiniBatch CoopMat path for \(format.displayName)")
          let got = try gpu.downloadFloat32(gAccum)
          var ref = [Float](repeating: 0, count: seqLen * hiddenDim)
          for t in 0..<seqLen {
            let tokX = Array(xData[(t * hiddenDim)..<((t + 1) * hiddenDim)])
            let cX = try cpu.uploadFloat32(tokX, shape: TensorShape([1, hiddenDim]))
            defer { cpu.release(cX.buffer) }
            for (e, w) in [(t % numExperts, Float(0.6)), ((t + 3) % numExperts, Float(0.4))] {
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
              for d in 0..<hiddenDim { ref[t * hiddenDim + d] += w * dF[d] }
            }
          }
          let relErr = maxRelErrFP4MoE(got, ref)
          #expect(
            relErr < 1e-2,
            "FP4 forwardStreamedMoEMiniBatch format=\(format.displayName) relErr=\(relErr)"
          )
        }
      }
    }
  #endif
}
