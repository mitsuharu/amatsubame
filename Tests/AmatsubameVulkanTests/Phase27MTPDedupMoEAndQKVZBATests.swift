import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 27-3 MTP Batch-4 Dedup MoE & 4-Way QKVZ+BA Split Tests")
  struct Phase27MTPDedupMoEAndQKVZBATests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
      var s = seed ^ 0x9E37_79B9_7F4A_7C15
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    private func packQ80(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 32
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 34)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.002).bitPattern
      for r in 0..<rows {
        for b in 0..<blocksPerRow {
          let base = (r * blocksPerRow + b) * 34
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<34 { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packFormat(_ fmt: QuantFormat, rows: Int, cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      switch fmt {
      case .ggmlQ4K:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 144)
        let d16 = Float16Bits(0.0002).bitPattern
        let dmin16 = Float16Bits(0.0001).bitPattern
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 144
            bytes[base + 0] = UInt8(d16 & 0xFF)
            bytes[base + 1] = UInt8(d16 >> 8)
            bytes[base + 2] = UInt8(dmin16 & 0xFF)
            bytes[base + 3] = UInt8(dmin16 >> 8)
            for i in 4..<144 { bytes[base + i] = nextByte() }
          }
        }
        return bytes
      case .ggmlQ5K:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 176)
        let d16 = Float16Bits(0.00015).bitPattern
        let dmin16 = Float16Bits(0.00008).bitPattern
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 176
            bytes[base + 0] = UInt8(d16 & 0xFF)
            bytes[base + 1] = UInt8(d16 >> 8)
            bytes[base + 2] = UInt8(dmin16 & 0xFF)
            bytes[base + 3] = UInt8(dmin16 >> 8)
            for i in 4..<176 { bytes[base + i] = nextByte() }
          }
        }
        return bytes
      case .ggmlQ6K:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 210)
        let d16 = Float16Bits(0.0003).bitPattern
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 210
            for i in 0..<192 { bytes[base + i] = nextByte() }
            for i in 192..<208 {
              let sc = Int8(bitPattern: nextByte()) / 4
              bytes[base + i] = UInt8(bitPattern: sc)
            }
            bytes[base + 208] = UInt8(d16 & 0xFF)
            bytes[base + 209] = UInt8(d16 >> 8)
          }
        }
        return bytes
      case .ggmlIQ4XS:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 136)
        let d16 = Float16Bits(0.0003).bitPattern
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 136
            bytes[base + 0] = UInt8(d16 & 0xFF)
            bytes[base + 1] = UInt8(d16 >> 8)
            for i in 2..<136 { bytes[base + i] = nextByte() }
          }
        }
        return bytes
      case .ggmlIQ3XXS:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 98)
        let d16 = Float16Bits(0.0003).bitPattern
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 98
            bytes[base + 0] = UInt8(d16 & 0xFF)
            bytes[base + 1] = UInt8(d16 >> 8)
            for i in 2..<98 { bytes[base + i] = nextByte() }
          }
        }
        return bytes
      case .ggmlIQ3S:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 110)
        let d16 = Float16Bits(0.0003).bitPattern
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 110
            bytes[base + 0] = UInt8(d16 & 0xFF)
            bytes[base + 1] = UInt8(d16 >> 8)
            for i in 2..<110 { bytes[base + i] = nextByte() }
          }
        }
        return bytes
      case .ggmlIQ2S:
        var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 82)
        let d16 = Float16Bits(0.0003).bitPattern
        for r in 0..<rows {
          for sb in 0..<sbPerRow {
            let base = (r * sbPerRow + sb) * 82
            bytes[base + 0] = UInt8(d16 & 0xFF)
            bytes[base + 1] = UInt8(d16 >> 8)
            for i in 2..<82 { bytes[base + i] = nextByte() }
          }
        }
        return bytes
      default:
        fatalError("Unsupported test format \(fmt)")
      }
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
      precondition(a.count == b.count)
      var m: Float = 0
      for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > m { m = d }
      }
      return m
    }

    @Test("splitLastDim4（128-bit vec4 経路 [4×12352] および非整列フォールバック [3×15]）が CPU と完全一致する")
    func testSplitLastDim4MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let cases: [(rows: Int, c0: Int, c1: Int, c2: Int, c3: Int)] = [
        (4, 8192, 4096, 32, 32),
        (2, 64, 32, 16, 16),
        (3, 5, 3, 4, 3),
      ]
      for (idx, tc) in cases.enumerated() {
        let total = tc.c0 + tc.c1 + tc.c2 + tc.c3
        let srcHost = makeFloatData(tc.rows * total, seed: UInt64(4100 + idx), scale: 2.0)

        let srcGpu = try gpu.uploadFloat32(srcHost, shape: try TensorShape([tc.rows, total]))
        let g0 = try gpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c0]))
        let g1 = try gpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c1]))
        let g2 = try gpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c2]))
        let g3 = try gpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c3]))
        defer {
          gpu.release(srcGpu.buffer)
          gpu.release(g0.buffer)
          gpu.release(g1.buffer)
          gpu.release(g2.buffer)
          gpu.release(g3.buffer)
        }
        try gpu.splitLastDim4(input: srcGpu, first: g0, second: g1, third: g2, fourth: g3)

        let srcCpu = try cpu.uploadFloat32(srcHost, shape: try TensorShape([tc.rows, total]))
        let c0 = try cpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c0]))
        let c1 = try cpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c1]))
        let c2 = try cpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c2]))
        let c3 = try cpu.allocateTensor(shape: try TensorShape([tc.rows, tc.c3]))
        defer {
          cpu.release(srcCpu.buffer)
          cpu.release(c0.buffer)
          cpu.release(c1.buffer)
          cpu.release(c2.buffer)
          cpu.release(c3.buffer)
        }
        try cpu.splitLastDim4(input: srcCpu, first: c0, second: c1, third: c2, fourth: c3)

        #expect(maxAbsDiff(try gpu.downloadFloat32(g0), try cpu.downloadFloat32(c0)) == 0)
        #expect(maxAbsDiff(try gpu.downloadFloat32(g1), try cpu.downloadFloat32(c1)) == 0)
        #expect(maxAbsDiff(try gpu.downloadFloat32(g2), try cpu.downloadFloat32(c2)) == 0)
        #expect(maxAbsDiff(try gpu.downloadFloat32(g3), try cpu.downloadFloat32(c3)) == 0)
      }
    }

    @Test(
      "forwardIndirectMoEBatch4 重複 Expert 1 回読込（Q4_K/Q5_K/Q6_K/IQ4_XS/IQ3_XXS/IQ3_S/IQ2_S・rCount=1..4）が CPU と一致する"
    )
    func testBatch4DedupMoEMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let hiddenSize = 512
      let sharedInter = 256
      let routedInter = 512
      let numExperts = 16
      let topK = 4

      let formatPairs: [(String, QuantFormat, QuantFormat)] = [
        ("Q4K+Q5K", .ggmlQ4K, .ggmlQ5K),
        ("Q5K+Q6K", .ggmlQ5K, .ggmlQ6K),
        ("IQ4XS+Q5K", .ggmlIQ4XS, .ggmlQ5K),
        ("IQ3XXS+IQ3S", .ggmlIQ3XXS, .ggmlIQ3S),
        ("IQ2S+Q6K", .ggmlIQ2S, .ggmlQ6K),
      ]

      for (fi, (label, guFmt, downFmt)) in formatPairs.enumerated() {
        for seqLen in [2, 4] {
          let seed = UInt64(5100 + fi * 100 + seqLen)
          // rCount = 1, 2, 3, 4 の重複 Expert が必ず出現するよう routerW を設計：
          // 入力の先頭 4 成分を one-hot 寄りにし、各トークンの選択 Expert を制御する。
          var hHost = makeFloatData(seqLen * hiddenSize, seed: seed, scale: 0.2)
          for t in 0..<seqLen {
            for k in 0..<4 { hHost[t * hiddenSize + k] = (k == t) ? 1.0 : 0.0 }
          }
          var routerW = [Float](repeating: 0, count: numExperts * hiddenSize)
          // Expert 0: 全トークン共通 (rCount = seqLen)
          // Expert 1: tok 0, 1, 2 (rCount = min(3, seqLen))
          // Expert 2: tok 0, 1 (rCount = 2)
          // Expert 3+t: tok t のみ固有 (rCount = 1)
          for t in 0..<seqLen {
            routerW[0 * hiddenSize + t] = 5.0
            if t < 3 { routerW[1 * hiddenSize + t] = 4.0 }
            if t < 2 { routerW[2 * hiddenSize + t] = 3.0 }
            routerW[(3 + t) * hiddenSize + t] = 2.5
            routerW[(8 + t) * hiddenSize + t] = 2.0
            routerW[(12 + t) * hiddenSize + t] = 1.5
          }

          let sharedGateW = makeFloatData(hiddenSize, seed: seed + 1, scale: 0.1)
          let sGateBytes = packQ80(sharedInter, hiddenSize, seed: seed + 2)
          let sUpBytes = packQ80(sharedInter, hiddenSize, seed: seed + 3)
          let sDownBytes = packQ80(hiddenSize, sharedInter, seed: seed + 4)
          let rGateBytes = packFormat(
            guFmt, rows: numExperts * routedInter, cols: hiddenSize, seed: seed + 5)
          let rUpBytes = packFormat(
            guFmt, rows: numExperts * routedInter, cols: hiddenSize, seed: seed + 6)
          let rDownBytes = packFormat(
            downFmt, rows: numExperts * hiddenSize, cols: routedInter, seed: seed + 7)

          let hGpu = try gpu.uploadFloat32(hHost, shape: try TensorShape([seqLen, hiddenSize]))
          let rGpu = try gpu.uploadFloat32(
            routerW, shape: try TensorShape([numExperts, hiddenSize]))
          let sgGpu = try gpu.uploadFloat32(sharedGateW, shape: try TensorShape([1, hiddenSize]))
          let sGBuf = try gpu.allocate(bytes: sGateBytes.count, usage: .weights)
          let sUBuf = try gpu.allocate(bytes: sUpBytes.count, usage: .weights)
          let sDBuf = try gpu.allocate(bytes: sDownBytes.count, usage: .weights)
          let rGBuf = try gpu.allocate(bytes: rGateBytes.count, usage: .weights)
          let rUBuf = try gpu.allocate(bytes: rUpBytes.count, usage: .weights)
          let rDBuf = try gpu.allocate(bytes: rDownBytes.count, usage: .weights)
          defer {
            gpu.release(hGpu.buffer)
            gpu.release(rGpu.buffer)
            gpu.release(sgGpu.buffer)
            gpu.release(sGBuf)
            gpu.release(sUBuf)
            gpu.release(sDBuf)
            gpu.release(rGBuf)
            gpu.release(rUBuf)
            gpu.release(rDBuf)
          }
          try sGateBytes.withUnsafeBytes { try gpu.upload($0, to: sGBuf, offset: 0) }
          try sUpBytes.withUnsafeBytes { try gpu.upload($0, to: sUBuf, offset: 0) }
          try sDownBytes.withUnsafeBytes { try gpu.upload($0, to: sDBuf, offset: 0) }
          try rGateBytes.withUnsafeBytes { try gpu.upload($0, to: rGBuf, offset: 0) }
          try rUpBytes.withUnsafeBytes { try gpu.upload($0, to: rUBuf, offset: 0) }
          try rDownBytes.withUnsafeBytes { try gpu.upload($0, to: rDBuf, offset: 0) }

          let rGStride = rGateBytes.count / numExperts
          let rUStride = rUpBytes.count / numExperts
          let rDStride = rDownBytes.count / numExperts

          let outGpuOpt = try gpu.forwardIndirectMoEBatch4(
            hiddenStates: hGpu,
            routerGate: try MatrixWeightView(
              buffer: rGpu.buffer, outFeatures: numExperts, inFeatures: hiddenSize,
              quantFormat: .none(.float32)),
            sharedGateProj: try MatrixWeightView(
              buffer: sGBuf, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80
            ),
            sharedUpProj: try MatrixWeightView(
              buffer: sUBuf, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80
            ),
            sharedDownProj: try MatrixWeightView(
              buffer: sDBuf, outFeatures: hiddenSize, inFeatures: sharedInter, quantFormat: .ggmlQ80
            ),
            sharedExpertGate: try MatrixWeightView(
              buffer: sgGpu.buffer, outFeatures: 1, inFeatures: hiddenSize,
              quantFormat: .none(.float32)),
            routedGate: try #require(
              ExpertMatrix(
                (0..<numExperts).map { e in
                  try MatrixWeightView(
                    buffer: rGBuf, outFeatures: routedInter, inFeatures: hiddenSize,
                    quantFormat: guFmt, byteOffset: e * rGStride)
                })),
            routedUp: try #require(
              ExpertMatrix(
                (0..<numExperts).map { e in
                  try MatrixWeightView(
                    buffer: rUBuf, outFeatures: routedInter, inFeatures: hiddenSize,
                    quantFormat: guFmt, byteOffset: e * rUStride)
                })),
            routedDown: try #require(
              ExpertMatrix(
                (0..<numExperts).map { e in
                  try MatrixWeightView(
                    buffer: rDBuf, outFeatures: hiddenSize, inFeatures: routedInter,
                    quantFormat: downFmt, byteOffset: e * rDStride)
                })),
            topK: topK,
            normalizeWeights: true,
            preQuantizedInputQ81: nil
          )
          guard gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled else {
            #expect(outGpuOpt == nil, "\(label) non-Wave32 should safely fall back to nil")
            return
          }
          let outGpuView = try #require(outGpuOpt)
          defer { gpu.release(outGpuView.buffer) }
          let yGpu = try gpu.downloadFloat32(outGpuView)

          // 1 トークンずつの seq=1 forwardIndirectMoEDecode と厳密一致（< 2e-5）することを検証
          var yGpuSeq1 = [Float](repeating: 0, count: seqLen * hiddenSize)
          let rGateMat = try #require(
            ExpertMatrix(
              (0..<numExperts).map { e in
                try MatrixWeightView(
                  buffer: rGBuf, outFeatures: routedInter, inFeatures: hiddenSize,
                  quantFormat: guFmt, byteOffset: e * rGStride)
              }))
          let rUpMat = try #require(
            ExpertMatrix(
              (0..<numExperts).map { e in
                try MatrixWeightView(
                  buffer: rUBuf, outFeatures: routedInter, inFeatures: hiddenSize,
                  quantFormat: guFmt, byteOffset: e * rUStride)
              }))
          let rDownMat = try #require(
            ExpertMatrix(
              (0..<numExperts).map { e in
                try MatrixWeightView(
                  buffer: rDBuf, outFeatures: hiddenSize, inFeatures: routedInter,
                  quantFormat: downFmt, byteOffset: e * rDStride)
              }))
          let routerMat = try MatrixWeightView(
            buffer: rGpu.buffer, outFeatures: numExperts, inFeatures: hiddenSize,
            quantFormat: .none(.float32))
          let sharedGateScalarMat = try MatrixWeightView(
            buffer: sgGpu.buffer, outFeatures: 1, inFeatures: hiddenSize,
            quantFormat: .none(.float32))
          let sGateMat = try MatrixWeightView(
            buffer: sGBuf, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80)
          let sUpMat = try MatrixWeightView(
            buffer: sUBuf, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80)
          let sDownMat = try MatrixWeightView(
            buffer: sDBuf, outFeatures: hiddenSize, inFeatures: sharedInter, quantFormat: .ggmlQ80)
          for t in 0..<seqLen {
            let rowSlice = Array(hHost[(t * hiddenSize)..<((t + 1) * hiddenSize)])
            let hRowGpu = try gpu.uploadFloat32(rowSlice, shape: try TensorShape([1, hiddenSize]))
            defer { gpu.release(hRowGpu.buffer) }
            let rowOut = try #require(
              try gpu.forwardIndirectMoEDecode(
                hiddenStates: hRowGpu,
                routerGate: routerMat,
                sharedGateProj: sGateMat,
                sharedUpProj: sUpMat,
                sharedDownProj: sDownMat,
                sharedExpertGate: sharedGateScalarMat,
                routedGate: rGateMat,
                routedUp: rUpMat,
                routedDown: rDownMat,
                topK: topK,
                normalizeWeights: true,
                preQuantizedInputQ81: nil
              ))
            defer { gpu.release(rowOut.buffer) }
            let rowVals = try gpu.downloadFloat32(rowOut)
            for c in 0..<hiddenSize { yGpuSeq1[t * hiddenSize + c] = rowVals[c] }
          }
          let seq1Diff = maxAbsDiff(yGpu, yGpuSeq1)
          #expect(
            seq1Diff < 1e-4, "\(label) seq=\(seqLen) Batch4 dedup vs seq=1 GPU maxDiff=\(seq1Diff)")

          // CPU 参照
          let hCpu = try cpu.uploadFloat32(hHost, shape: try TensorShape([seqLen, hiddenSize]))
          let rCpu = try cpu.uploadFloat32(
            routerW, shape: try TensorShape([numExperts, hiddenSize]))
          let sgCpu = try cpu.uploadFloat32(sharedGateW, shape: try TensorShape([1, hiddenSize]))
          let sGCpu = try cpu.allocate(bytes: sGateBytes.count, usage: .weights)
          let sUCpu = try cpu.allocate(bytes: sUpBytes.count, usage: .weights)
          let sDCpu = try cpu.allocate(bytes: sDownBytes.count, usage: .weights)
          let rGCpu = try cpu.allocate(bytes: rGateBytes.count, usage: .weights)
          let rUCpu = try cpu.allocate(bytes: rUpBytes.count, usage: .weights)
          let rDCpu = try cpu.allocate(bytes: rDownBytes.count, usage: .weights)
          defer {
            cpu.release(hCpu.buffer)
            cpu.release(rCpu.buffer)
            cpu.release(sgCpu.buffer)
            cpu.release(sGCpu)
            cpu.release(sUCpu)
            cpu.release(sDCpu)
            cpu.release(rGCpu)
            cpu.release(rUCpu)
            cpu.release(rDCpu)
          }
          try sGateBytes.withUnsafeBytes { try cpu.upload($0, to: sGCpu, offset: 0) }
          try sUpBytes.withUnsafeBytes { try cpu.upload($0, to: sUCpu, offset: 0) }
          try sDownBytes.withUnsafeBytes { try cpu.upload($0, to: sDCpu, offset: 0) }
          try rGateBytes.withUnsafeBytes { try cpu.upload($0, to: rGCpu, offset: 0) }
          try rUpBytes.withUnsafeBytes { try cpu.upload($0, to: rUCpu, offset: 0) }
          try rDownBytes.withUnsafeBytes { try cpu.upload($0, to: rDCpu, offset: 0) }

          let logitsCpu = try cpu.allocateTensor(shape: try TensorShape([seqLen, numExperts]))
          let sgOutCpu = try cpu.allocateTensor(shape: try TensorShape([seqLen, 1]))
          let sGOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          let sUOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          let sActOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
          let sDOut = try cpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
          defer {
            cpu.release(logitsCpu.buffer)
            cpu.release(sgOutCpu.buffer)
            cpu.release(sGOut.buffer)
            cpu.release(sUOut.buffer)
            cpu.release(sActOut.buffer)
            cpu.release(sDOut.buffer)
          }
          try cpu.linear(
            input: hCpu,
            weight: try MatrixWeightView(
              buffer: rCpu.buffer, outFeatures: numExperts, inFeatures: hiddenSize,
              quantFormat: .none(.float32)),
            output: logitsCpu)
          try cpu.linear(
            input: hCpu,
            weight: try MatrixWeightView(
              buffer: sgCpu.buffer, outFeatures: 1, inFeatures: hiddenSize,
              quantFormat: .none(.float32)),
            output: sgOutCpu)
          try cpu.linear(
            input: hCpu,
            weight: try MatrixWeightView(
              buffer: sGCpu, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80
            ),
            output: sGOut)
          try cpu.linear(
            input: hCpu,
            weight: try MatrixWeightView(
              buffer: sUCpu, outFeatures: sharedInter, inFeatures: hiddenSize, quantFormat: .ggmlQ80
            ),
            output: sUOut)
          try cpu.siluMul(gate: sGOut, up: sUOut, output: sActOut)
          try cpu.linear(
            input: sActOut,
            weight: try MatrixWeightView(
              buffer: sDCpu, outFeatures: hiddenSize, inFeatures: sharedInter, quantFormat: .ggmlQ80
            ),
            output: sDOut)

          let top = try cpu.moeRouterTopK(logits: logitsCpu, topK: topK, normalizeWeights: true)
          let sgVals = try cpu.downloadFloat32(sgOutCpu)
          var yCpu = try cpu.downloadFloat32(sDOut)
          for t in 0..<seqLen {
            let scale = 1.0 / (1.0 + exp(-sgVals[t]))
            for c in 0..<hiddenSize { yCpu[t * hiddenSize + c] *= scale }
          }

          let eGOut = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let eUOut = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let eAct = try cpu.allocateTensor(shape: try TensorShape([1, routedInter]))
          let eDOut = try cpu.allocateTensor(shape: try TensorShape([1, hiddenSize]))
          defer {
            cpu.release(eGOut.buffer)
            cpu.release(eUOut.buffer)
            cpu.release(eAct.buffer)
            cpu.release(eDOut.buffer)
          }
          for t in 0..<seqLen {
            let rowSlice = Array(hHost[(t * hiddenSize)..<((t + 1) * hiddenSize)])
            let hRow = try cpu.uploadFloat32(rowSlice, shape: try TensorShape([1, hiddenSize]))
            defer { cpu.release(hRow.buffer) }
            for k in 0..<topK {
              let e = top.indices[t * topK + k]
              let w = top.weights[t * topK + k]
              try cpu.linear(
                input: hRow,
                weight: try MatrixWeightView(
                  buffer: rGCpu, outFeatures: routedInter, inFeatures: hiddenSize,
                  quantFormat: guFmt, byteOffset: e * rGStride),
                output: eGOut)
              try cpu.linear(
                input: hRow,
                weight: try MatrixWeightView(
                  buffer: rUCpu, outFeatures: routedInter, inFeatures: hiddenSize,
                  quantFormat: guFmt, byteOffset: e * rUStride),
                output: eUOut)
              try cpu.siluMul(gate: eGOut, up: eUOut, output: eAct)
              try cpu.linear(
                input: eAct,
                weight: try MatrixWeightView(
                  buffer: rDCpu, outFeatures: hiddenSize, inFeatures: routedInter,
                  quantFormat: downFmt, byteOffset: e * rDStride),
                output: eDOut)
              let dOut = try cpu.downloadFloat32(eDOut)
              for c in 0..<hiddenSize { yCpu[t * hiddenSize + c] += dOut[c] * w }
            }
          }

          var dot: Double = 0
          var na: Double = 0
          var nb: Double = 0
          for i in 0..<yGpu.count {
            dot += Double(yGpu[i]) * Double(yCpu[i])
            na += Double(yGpu[i]) * Double(yGpu[i])
            nb += Double(yCpu[i]) * Double(yCpu[i])
          }
          let cosSim = Float(dot / max(1e-12, sqrt(na) * sqrt(nb)))
          #expect(cosSim > 0.999, "\(label) seq=\(seqLen) vs CPU cosSim=\(cosSim)")
        }
      }
    }
  }
#endif
