import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 24-3 Low-Bit Dense K-Quant CoopMat, IQ3_XXS Prefetch & Shared dp4a Fusion Tests")
  struct Phase24LowBitOptimizationTests {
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

    private func packQ4K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 144)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 144
          let d16 = Float16Bits(0.0002).bitPattern
          let dmin16 = Float16Bits(0.0001).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<144 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packQ5K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 176)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 176
          let d16 = Float16Bits(0.00015).bitPattern
          let dmin16 = Float16Bits(0.00008).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<176 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packQ6K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 210)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 210
          for i in 0..<192 { bytes[base + i] = nextByte() }
          for i in 192..<208 {
            let sc = Int8(bitPattern: nextByte()) / 4
            bytes[base + i] = UInt8(bitPattern: sc)
          }
          let d16 = Float16Bits(0.0003).bitPattern
          bytes[base + 208] = UInt8(d16 & 0xFF)
          bytes[base + 209] = UInt8(d16 >> 8)
        }
      }
      return bytes
    }

    private func packIQ3XXS(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 98)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 98
          let d16 = Float16Bits(0.0001).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<98 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packIQ3S(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 110)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 110
          let d16 = Float16Bits(0.00008).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<110 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
      var dot: Double = 0
      var na: Double = 0
      var nb: Double = 0
      for i in 0..<a.count {
        dot += Double(a[i]) * Double(b[i])
        na += Double(a[i]) * Double(a[i])
        nb += Double(b[i]) * Double(b[i])
      }
      return Float(dot / max(1e-12, sqrt(na) * sqrt(nb)))
    }

    @Test(
      "Dense K-Quant CoopMat（Q6_K BK=64・Q4_K/Q5_K cachedQv）が 64x64 / 64x32・非 64 倍数境界で CPU と一致する"
    )
    func testDenseKQuantCoopMatBK64AndCachedQvParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let shapes: [(rows: Int, outF: Int, inF: Int)] = [
        (64, 512, 512),  // 64x32 タイル経路
        (128, 2048, 512),  // 64x64 タイル経路
        (71, 70, 512),  // 非 64 倍数境界（storeSubtile フォールバック）
      ]
      let formats: [QuantFormat] = [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K]

      for (fi, fmt) in formats.enumerated() {
        for (si, shape) in shapes.enumerated() {
          let wBytes: [UInt8]
          switch fmt {
          case .ggmlQ4K:
            wBytes = packQ4K(shape.outF, shape.inF, seed: UInt64(2600 + fi * 10 + si))
          case .ggmlQ5K:
            wBytes = packQ5K(shape.outF, shape.inF, seed: UInt64(2600 + fi * 10 + si))
          case .ggmlQ6K:
            wBytes = packQ6K(shape.outF, shape.inF, seed: UInt64(2600 + fi * 10 + si))
          default:
            fatalError("unexpected")
          }
          let xF = makeFloatData(
            shape.rows * shape.inF, seed: UInt64(2700 + fi * 10 + si), scale: 0.35)

          let wG = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          defer { gpu.release(wG) }
          try wBytes.withUnsafeBytes { try gpu.upload($0, to: wG, offset: 0) }
          let wViewG = try MatrixWeightView(
            buffer: wG, outFeatures: shape.outF, inFeatures: shape.inF, quantFormat: fmt)
          let xG = try gpu.uploadFloat32(xF, shape: try TensorShape([shape.rows, shape.inF]))
          defer { gpu.release(xG.buffer) }
          let yG = try gpu.allocateTensor(shape: try TensorShape([shape.rows, shape.outF]))
          defer { gpu.release(yG.buffer) }
          try gpu.linear(input: xG, weight: wViewG, output: yG)
          let got = try gpu.downloadFloat32(yG)

          let wC = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          defer { cpu.release(wC) }
          try wBytes.withUnsafeBytes { try cpu.upload($0, to: wC, offset: 0) }
          let wViewC = try MatrixWeightView(
            buffer: wC, outFeatures: shape.outF, inFeatures: shape.inF, quantFormat: fmt)
          let xC = try cpu.uploadFloat32(xF, shape: try TensorShape([shape.rows, shape.inF]))
          defer { cpu.release(xC.buffer) }
          let yC = try cpu.allocateTensor(shape: try TensorShape([shape.rows, shape.outF]))
          defer { cpu.release(yC.buffer) }
          try cpu.linear(input: xC, weight: wViewC, output: yC)
          let expected = try cpu.downloadFloat32(yC)

          let cos = cosineSimilarity(got, expected)
          #expect(
            cos > 0.9995,
            "Dense CoopMat \(fmt) \(shape) cos=\(cos)"
          )
        }
      }
    }

    @Test(
      "非 Q8_0 Shared Expert（Q4_K/Q5_K）融合 dp4a_gate_up と IQ3_XXS/IQ3_S が Decode(seq=1)・Batch4(seq=2..4)・Prefill(seq=64) で CPU と一致する"
    )
    func testFusedSharedKQuantDp4aAndIQ3MoEParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let hidden = 512
      let sharedInter = 512
      let routedInter = 512
      let numExperts = 8
      let topK = 4

      let routerF = makeFloatData(numExperts * hidden, seed: 2801, scale: 0.25)
      let sGateScalarF = makeFloatData(hidden, seed: 2802, scale: 0.25)

      let rGBuf = try gpu.uploadFloat32(routerF, shape: try TensorShape([numExperts, hidden]))
      defer { gpu.release(rGBuf.buffer) }
      let rGPU = try MatrixWeightView(
        buffer: rGBuf.buffer, outFeatures: numExperts, inFeatures: hidden,
        quantFormat: .none(.float32))
      let sgScalarGBuf = try gpu.uploadFloat32(sGateScalarF, shape: try TensorShape([1, hidden]))
      defer { gpu.release(sgScalarGBuf.buffer) }
      let sgScalarGPU = try MatrixWeightView(
        buffer: sgScalarGBuf.buffer, outFeatures: 1, inFeatures: hidden,
        quantFormat: .none(.float32))

      let rCBuf = try cpu.uploadFloat32(routerF, shape: try TensorShape([numExperts, hidden]))
      defer { cpu.release(rCBuf.buffer) }
      let rCPU = try MatrixWeightView(
        buffer: rCBuf.buffer, outFeatures: numExperts, inFeatures: hidden,
        quantFormat: .none(.float32))
      let sgScalarCBuf = try cpu.uploadFloat32(sGateScalarF, shape: try TensorShape([1, hidden]))
      defer { cpu.release(sgScalarCBuf.buffer) }
      let sgScalarCPU = try MatrixWeightView(
        buffer: sgScalarCBuf.buffer, outFeatures: 1, inFeatures: hidden,
        quantFormat: .none(.float32))

      // UD-IQ2_M 構成（Shared=Q5_K + Routed=IQ3_XXS/IQ3_S）および Q4_K Shared 構成の双方を検証
      let sharedFormats: [QuantFormat] = [.ggmlQ4K, .ggmlQ5K]
      for (idx, sFmt) in sharedFormats.enumerated() {
        func packShared(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
          sFmt == .ggmlQ4K
            ? packQ4K(rows, cols, seed: seed) : packQ5K(rows, cols, seed: seed)
        }
        let sGateBytes = packShared(sharedInter, hidden, seed: UInt64(2810 + idx * 10))
        let sUpBytes = packShared(sharedInter, hidden, seed: UInt64(2811 + idx * 10))
        let sDownBytes = packShared(hidden, sharedInter, seed: UInt64(2812 + idx * 10))

        let gBytes = packIQ3XXS(
          numExperts * routedInter, hidden, seed: UInt64(2813 + idx * 10))
        let uBytes = packIQ3XXS(
          numExperts * routedInter, hidden, seed: UInt64(2814 + idx * 10))
        let dBytes = packIQ3S(
          numExperts * hidden, routedInter, seed: UInt64(2815 + idx * 10))
        let guStride = gBytes.count / numExperts
        let dStride = dBytes.count / numExperts

        func uploadWeight(_ bytes: [UInt8], outF: Int, inF: Int, fmt: QuantFormat) throws -> (
          MatrixWeightView, MatrixWeightView
        ) {
          let gb = try gpu.allocate(bytes: bytes.count, usage: .weights)
          try bytes.withUnsafeBytes { try gpu.upload($0, to: gb, offset: 0) }
          let cb = try cpu.allocate(bytes: bytes.count, usage: .weights)
          try bytes.withUnsafeBytes { try cpu.upload($0, to: cb, offset: 0) }
          return (
            try MatrixWeightView(buffer: gb, outFeatures: outF, inFeatures: inF, quantFormat: fmt),
            try MatrixWeightView(buffer: cb, outFeatures: outF, inFeatures: inF, quantFormat: fmt)
          )
        }

        let (sGateG, sGateC) = try uploadWeight(
          sGateBytes, outF: sharedInter, inF: hidden, fmt: sFmt)
        defer {
          gpu.release(sGateG.buffer)
          cpu.release(sGateC.buffer)
        }
        let (sUpG, sUpC) = try uploadWeight(sUpBytes, outF: sharedInter, inF: hidden, fmt: sFmt)
        defer {
          gpu.release(sUpG.buffer)
          cpu.release(sUpC.buffer)
        }
        let (sDownG, sDownC) = try uploadWeight(
          sDownBytes, outF: hidden, inF: sharedInter, fmt: sFmt)
        defer {
          gpu.release(sDownG.buffer)
          cpu.release(sDownC.buffer)
        }
        let (gFirstG, gFirstC) = try uploadWeight(
          gBytes, outF: routedInter, inF: hidden, fmt: .ggmlIQ3XXS)
        defer {
          gpu.release(gFirstG.buffer)
          cpu.release(gFirstC.buffer)
        }
        let (uFirstG, uFirstC) = try uploadWeight(
          uBytes, outF: routedInter, inF: hidden, fmt: .ggmlIQ3XXS)
        defer {
          gpu.release(uFirstG.buffer)
          cpu.release(uFirstC.buffer)
        }
        let (dFirstG, dFirstC) = try uploadWeight(
          dBytes, outF: hidden, inF: routedInter, fmt: .ggmlIQ3S)
        defer {
          gpu.release(dFirstG.buffer)
          cpu.release(dFirstC.buffer)
        }

        let routedGateG = try #require(
          ExpertMatrix(first: gFirstG, stride: guStride, count: numExperts))
        let routedUpG = try #require(
          ExpertMatrix(first: uFirstG, stride: guStride, count: numExperts))
        let routedDownG = try #require(
          ExpertMatrix(first: dFirstG, stride: dStride, count: numExperts))

        // CPU 参照計算ヘルパ
        func runCPUReference(hF: [Float], seqLen: Int) throws -> [Float] {
          let hC = try cpu.uploadFloat32(hF, shape: try TensorShape([seqLen, hidden]))
          defer { cpu.release(hC.buffer) }
          let logitsC = try cpu.allocateTensor(shape: try TensorShape([seqLen, numExperts]))
          defer { cpu.release(logitsC.buffer) }
          try cpu.linear(input: hC, weight: rCPU, output: logitsC)
          let logits = try cpu.downloadFloat32(logitsC)

          let sGateRawC = try cpu.allocateTensor(shape: try TensorShape([seqLen, 1]))
          defer { cpu.release(sGateRawC.buffer) }
          try cpu.linear(input: hC, weight: sgScalarCPU, output: sGateRawC)
          let sGateRaw = try cpu.downloadFloat32(sGateRawC)

          let sGC = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          defer { cpu.release(sGC.buffer) }
          let sUC = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          defer { cpu.release(sUC.buffer) }
          let sAC = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          defer { cpu.release(sAC.buffer) }
          let sOC = try cpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
          defer { cpu.release(sOC.buffer) }
          try cpu.linear(input: hC, weight: sGateC, output: sGC)
          try cpu.linear(input: hC, weight: sUpC, output: sUC)
          try cpu.siluMul(gate: sGC, up: sUC, output: sAC)
          try cpu.linear(input: sAC, weight: sDownC, output: sOC)
          var out = try cpu.downloadFloat32(sOC)

          for t in 0..<seqLen {
            let sig = 1.0 / (1.0 + exp(-sGateRaw[t]))
            for d in 0..<hidden { out[t * hidden + d] *= sig }

            let rowLogits = Array(logits[(t * numExperts)..<((t + 1) * numExperts)])
            let maxL = rowLogits.max() ?? 0
            let exps = rowLogits.map { exp($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let probs = exps.map { $0 / sumE }
            let sorted = probs.enumerated().sorted {
              $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
            }
            let picked = Array(sorted.prefix(topK))
            let weightSum = picked.map(\.element).reduce(0, +)

            let xRowC = try cpu.uploadFloat32(
              Array(hF[(t * hidden)..<((t + 1) * hidden)]), shape: try TensorShape([1, hidden]))
            defer { cpu.release(xRowC.buffer) }
            for (eId, prob) in picked {
              let w = prob / weightSum
              let egW = try MatrixWeightView(
                buffer: gFirstC.buffer,
                outFeatures: routedInter, inFeatures: hidden, quantFormat: .ggmlIQ3XXS,
                byteOffset: eId * guStride)
              let euW = try MatrixWeightView(
                buffer: uFirstC.buffer,
                outFeatures: routedInter, inFeatures: hidden, quantFormat: .ggmlIQ3XXS,
                byteOffset: eId * guStride)
              let edW = try MatrixWeightView(
                buffer: dFirstC.buffer,
                outFeatures: hidden, inFeatures: routedInter, quantFormat: .ggmlIQ3S,
                byteOffset: eId * dStride)
              let g1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(g1.buffer) }
              let u1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(u1.buffer) }
              let a1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(a1.buffer) }
              let o1 = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
              defer { cpu.release(o1.buffer) }
              try cpu.linear(input: xRowC, weight: egW, output: g1)
              try cpu.linear(input: xRowC, weight: euW, output: u1)
              try cpu.siluMul(gate: g1, up: u1, output: a1)
              try cpu.linear(input: a1, weight: edW, output: o1)
              let eOut = try cpu.downloadFloat32(o1)
              for d in 0..<hidden { out[t * hidden + d] += w * eOut[d] }
            }
          }
          return out
        }

        // 1. Decode (seq=1) + Batch4 (seq=2, 4) の融合 Shared Q4_K/Q5_K dp4a_gate_up 検証
        for seqLen in [1, 2, 4] {
          let hF = makeFloatData(
            seqLen * hidden, seed: UInt64(2850 + idx * 10 + seqLen), scale: 0.4)
          let hG = try gpu.uploadFloat32(hF, shape: try TensorShape([seqLen, hidden]))
          defer { gpu.release(hG.buffer) }
          let gpuOutOpt: TensorView?
          if seqLen == 1 {
            gpuOutOpt = try gpu.forwardIndirectMoEDecode(
              hiddenStates: hG,
              routerGate: rGPU,
              sharedGateProj: sGateG,
              sharedUpProj: sUpG,
              sharedDownProj: sDownG,
              sharedExpertGate: sgScalarGPU,
              routedGate: routedGateG,
              routedUp: routedUpG,
              routedDown: routedDownG,
              topK: topK,
              normalizeWeights: true
            )
          } else {
            gpuOutOpt = try gpu.forwardIndirectMoEBatch4(
              hiddenStates: hG,
              routerGate: rGPU,
              sharedGateProj: sGateG,
              sharedUpProj: sUpG,
              sharedDownProj: sDownG,
              sharedExpertGate: sgScalarGPU,
              routedGate: routedGateG,
              routedUp: routedUpG,
              routedDown: routedDownG,
              topK: topK,
              normalizeWeights: true
            )
          }
          guard let gpuOut = gpuOutOpt else { continue }
          defer { gpu.release(gpuOut.buffer) }
          let got = try gpu.downloadFloat32(gpuOut)
          let expected = try runCPUReference(hF: hF, seqLen: seqLen)
          let cos = cosineSimilarity(got, expected)
          #expect(cos > 0.999, "Fused Shared \(sFmt) + IQ3 MoE seq=\(seqLen) cos=\(cos)")
        }

        // 2. Prefill (seq=64): IQ3_XXS read4U32LE 4 サブブロック先読み CoopMat 検証
        if idx == 0 {
          let seqLen = 64
          let hF = makeFloatData(seqLen * hidden, seed: 2899, scale: 0.35)
          let hG = try gpu.uploadFloat32(hF, shape: try TensorShape([seqLen, hidden]))
          defer { gpu.release(hG.buffer) }
          let logitsG = try gpu.allocateTensor(shape: try TensorShape([seqLen, numExperts]))
          defer { gpu.release(logitsG.buffer) }
          try gpu.linear(input: hG, weight: rGPU, output: logitsG)
          let packedG = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
          defer { gpu.release(packedG) }
          try gpu.moeRouterTopKDevice(
            logits: logitsG, topK: topK, normalizeWeights: true, outPacked: packedG)

          let prefillAccum = try gpu.uploadFloat32(
            [Float](repeating: 0, count: seqLen * hidden), shape: try TensorShape([seqLen, hidden]))
          defer { gpu.release(prefillAccum.buffer) }
          try gpu.forwardIndirectMoERoutedPrefill(
            input: hG,
            gate: routedGateG,
            up: routedUpG,
            down: routedDownG,
            topkPacked: packedG,
            topK: topK,
            accum: prefillAccum
          )
          let gotRouted = try gpu.downloadFloat32(prefillAccum)
          // CPU 参照から代表行を直接ルーティング照合
          let logits = try gpu.downloadFloat32(logitsG)
          for t in [0, 17, 63] {
            let rowLogits = Array(logits[(t * numExperts)..<((t + 1) * numExperts)])
            let maxL = rowLogits.max() ?? 0
            let exps = rowLogits.map { exp($0 - maxL) }
            let sumE = exps.reduce(0, +)
            let probs = exps.map { $0 / sumE }
            let picked = Array(
              probs.enumerated().sorted {
                $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
              }.prefix(topK))
            let weightSum = picked.map(\.element).reduce(0, +)
            var refRow = [Float](repeating: 0, count: hidden)
            let xRowC = try cpu.uploadFloat32(
              Array(hF[(t * hidden)..<((t + 1) * hidden)]), shape: try TensorShape([1, hidden]))
            defer { cpu.release(xRowC.buffer) }
            for (eId, prob) in picked {
              let w = prob / weightSum
              let egW = try MatrixWeightView(
                buffer: gFirstC.buffer,
                outFeatures: routedInter, inFeatures: hidden, quantFormat: .ggmlIQ3XXS,
                byteOffset: eId * guStride)
              let euW = try MatrixWeightView(
                buffer: uFirstC.buffer,
                outFeatures: routedInter, inFeatures: hidden, quantFormat: .ggmlIQ3XXS,
                byteOffset: eId * guStride)
              let edW = try MatrixWeightView(
                buffer: dFirstC.buffer,
                outFeatures: hidden, inFeatures: routedInter, quantFormat: .ggmlIQ3S,
                byteOffset: eId * dStride)
              let g1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(g1.buffer) }
              let u1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(u1.buffer) }
              let a1 = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
              defer { cpu.release(a1.buffer) }
              let o1 = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
              defer { cpu.release(o1.buffer) }
              try cpu.linear(input: xRowC, weight: egW, output: g1)
              try cpu.linear(input: xRowC, weight: euW, output: u1)
              try cpu.siluMul(gate: g1, up: u1, output: a1)
              try cpu.linear(input: a1, weight: edW, output: o1)
              let eOut = try cpu.downloadFloat32(o1)
              for d in 0..<hidden { refRow[d] += w * eOut[d] }
            }
            let gotRow = Array(gotRouted[(t * hidden)..<((t + 1) * hidden)])
            let cos = cosineSimilarity(gotRow, refRow)
            #expect(cos > 0.999, "IQ3_XXS Prefill CoopMat row=\(t) cos=\(cos)")
          }
        }
      }
    }
  }
#endif
