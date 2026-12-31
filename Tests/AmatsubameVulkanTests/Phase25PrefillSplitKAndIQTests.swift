import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 25-3 Prefill Split-K vec4, Small BF16 Saturation & IQ3/IQ2 Burst Shuffle Tests")
  struct Phase25PrefillSplitKAndIQTests {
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

    private func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
      var dot: Double = 0
      var na: Double = 0
      var nb: Double = 0
      for i in 0..<a.count {
        let av = Double(a[i])
        let bv = Double(b[i])
        dot += av * bv
        na += av * av
        nb += bv * bv
      }
      let denom = sqrt(na) * sqrt(nb)
      return denom > 0 ? Float(dot / denom) : 1.0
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

    private func packIQ(_ rows: Int, _ cols: Int, blockBytes: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * blockBytes)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * blockBytes
          let d16 = Float16Bits(0.00012).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 2..<blockBytes { bytes[base + i] = nextByte() }
        }
      }
      return bytes
    }

    private func packBF16(_ floats: [Float]) -> [UInt8] {
      var bytes = [UInt8](repeating: 0, count: floats.count * 2)
      for i in 0..<floats.count {
        let bits = floats[i].bitPattern
        let bf16 = UInt16(bits >> 16)
        bytes[i * 2 + 0] = UInt8(bf16 & 0xFF)
        bytes[i * 2 + 1] = UInt8(bf16 >> 8)
      }
      return bytes
    }

    @Test("Dense linear_kquant_coopmat Z 軸 Split-K ＆ reduce_splitk_f32_vec4 / スカラーフォールバック一致")
    func kQuantCoopMatSplitKAndReduceVec4MatchCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // outF = 512（16B 整列 vec4 reduce）/ 514（非 4 倍数スカラー reduce フォールバック）を
      // Q4_K / Q5_K / Q6_K の全 3 形式、rows = 64, inF = 2048（sk4 発動条件）で検証する。
      let formats: [(QuantFormat, (Int, Int, UInt64) -> [UInt8])] = [
        (.ggmlQ4K, packQ4K),
        (.ggmlQ5K, packQ5K),
        (.ggmlQ6K, packQ6K),
      ]
      for (fIdx, (fmt, packer)) in formats.enumerated() {
        for outF in [512, 514] {
          let rows = 64
          let inF = 2048
          let xVals = makeFloatData(rows * inF, seed: UInt64(1100 + fIdx * 10 + outF))
          let wBytes = packer(outF, inF, UInt64(1200 + fIdx * 10 + outF))

          let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
          let gpuWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          try wBytes.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
          let gpuW = try MatrixWeightView(
            buffer: gpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt
          )
          let gpuY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
          defer {
            gpu.release(gpuX.buffer)
            gpu.release(gpuWBuf)
            gpu.release(gpuY.buffer)
          }
          try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
          let gpuOut = try gpu.downloadFloat32(gpuY)

          let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
          let cpuWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          try wBytes.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
          let cpuW = try MatrixWeightView(
            buffer: cpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt
          )
          let cpuY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
          defer {
            cpu.release(cpuX.buffer)
            cpu.release(cpuWBuf)
            cpu.release(cpuY.buffer)
          }
          try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
          let cpuOut = try cpu.downloadFloat32(cpuY)

          let cos = cosineSimilarity(gpuOut, cpuOut)
          #expect(cos > 0.9999, "KQuant Split-K fmt=\(fmt) outF=\(outF) cos=\(cos)")
        }
      }
    }

    @Test("小 BF16 射影（tileCount64 < 8: pp64 [128x2048]）の vec4 切替と大 BF16 の CoopMat 維持")
    func smallBF16RoutingMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      for (idx, (rows, outF, inF)) in [(64, 128, 512), (256, 128, 512)].enumerated() {
        let xVals = makeFloatData(rows * inF, seed: UInt64(2100 + idx))
        let wFloats = makeFloatData(outF * inF, seed: UInt64(2200 + idx))
        let wBytes = packBF16(wFloats)

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gpuWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
        let gpuW = try MatrixWeightView(
          buffer: gpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .none(.bfloat16)
        )
        let gpuY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuWBuf)
          gpu.release(gpuY.buffer)
        }
        try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
        let gpuOut = try gpu.downloadFloat32(gpuY)

        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cpuWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
        let cpuW = try MatrixWeightView(
          buffer: cpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .none(.bfloat16)
        )
        let cpuY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuWBuf)
          cpu.release(cpuY.buffer)
        }
        try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
        let cpuOut = try cpu.downloadFloat32(cpuY)

        let cos = cosineSimilarity(gpuOut, cpuOut)
        #expect(cos > 0.9999, "BF16 rows=\(rows) outF=\(outF) cos=\(cos)")
      }
    }

    @Test("IQ3_XXS / IQ3_S / IQ2_S MoE CoopMat の read4U32LE + subgroupShuffleXor 連読が CPU と一致")
    func iq3AndIq2BurstShuffleMoECoopMatMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let hidden = 512
      let inter = 256
      let numExperts = 4
      let topK = 2
      let seqLen = 64

      let xVals = makeFloatData(seqLen * hidden, seed: 3100)
      var expertIds = [UInt32](repeating: 0, count: seqLen * topK)
      var expertWeights = [Float](repeating: 0, count: seqLen * topK)
      var topkPackedWords = [UInt32](repeating: 0, count: seqLen * topK * 2)
      for t in 0..<seqLen {
        let e0 = UInt32(t % numExperts)
        let e1 = UInt32((t + 1) % numExperts)
        expertIds[t * topK + 0] = e0
        expertIds[t * topK + 1] = e1
        expertWeights[t * topK + 0] = 0.65
        expertWeights[t * topK + 1] = 0.35
        let base = t * topK * 2
        topkPackedWords[base + 0] = e0
        topkPackedWords[base + 1] = e1
        topkPackedWords[base + 2] = Float(0.65).bitPattern
        topkPackedWords[base + 3] = Float(0.35).bitPattern
      }

      let combos: [(QuantFormat, Int, QuantFormat, Int)] = [
        (.ggmlIQ3XXS, 98, .ggmlIQ3S, 110),
        (.ggmlIQ2S, 82, .ggmlIQ2S, 82),
      ]
      for (cIdx, (guFmt, guBlock, dFmt, dBlock)) in combos.enumerated() {
        let gBytes = packIQ(
          numExperts * inter, hidden, blockBytes: guBlock, seed: UInt64(3200 + cIdx * 10))
        let uBytes = packIQ(
          numExperts * inter, hidden, blockBytes: guBlock, seed: UInt64(3201 + cIdx * 10))
        let dBytes = packIQ(
          numExperts * hidden, inter, blockBytes: dBlock, seed: UInt64(3202 + cIdx * 10))
        let guStride = gBytes.count / numExperts
        let dStride = dBytes.count / numExperts

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([seqLen, hidden]))
        let topkPackedBuf = try gpu.allocate(bytes: topkPackedWords.count * 4, usage: .storage)
        try topkPackedWords.withUnsafeBytes { try gpu.upload($0, to: topkPackedBuf, offset: 0) }

        let gBufG = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let uBufG = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        let dBufG = try gpu.allocate(bytes: dBytes.count, usage: .weights)
        try gBytes.withUnsafeBytes { try gpu.upload($0, to: gBufG, offset: 0) }
        try uBytes.withUnsafeBytes { try gpu.upload($0, to: uBufG, offset: 0) }
        try dBytes.withUnsafeBytes { try gpu.upload($0, to: dBufG, offset: 0) }
        let gViewG = try MatrixWeightView(
          buffer: gBufG, outFeatures: inter, inFeatures: hidden, quantFormat: guFmt)
        let uViewG = try MatrixWeightView(
          buffer: uBufG, outFeatures: inter, inFeatures: hidden, quantFormat: guFmt)
        let dViewG = try MatrixWeightView(
          buffer: dBufG, outFeatures: hidden, inFeatures: inter, quantFormat: dFmt)
        let packedG = try #require(
          ExpertMatrix(first: gViewG, stride: guStride, count: numExperts))
        let packedU = try #require(
          ExpertMatrix(first: uViewG, stride: guStride, count: numExperts))
        let packedD = try #require(
          ExpertMatrix(first: dViewG, stride: dStride, count: numExperts))

        let gpuOutView = try gpu.allocateZeroedTensor(shape: try TensorShape([seqLen, hidden]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(topkPackedBuf)
          gpu.release(gBufG)
          gpu.release(uBufG)
          gpu.release(dBufG)
          gpu.release(gpuOutView.buffer)
        }
        try gpu.forwardIndirectMoERoutedPrefill(
          input: gpuX,
          gate: packedG,
          up: packedU,
          down: packedD,
          topkPacked: topkPackedBuf,
          topK: topK,
          accum: gpuOutView
        )
        let gpuOut = try gpu.downloadFloat32(gpuOutView)

        // CPU 参照（1 トークン・1 エキスパートずつ厳密計算）
        let gBufC = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        let uBufC = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        let dBufC = try cpu.allocate(bytes: dBytes.count, usage: .weights)
        try gBytes.withUnsafeBytes { try cpu.upload($0, to: gBufC, offset: 0) }
        try uBytes.withUnsafeBytes { try cpu.upload($0, to: uBufC, offset: 0) }
        try dBytes.withUnsafeBytes { try cpu.upload($0, to: dBufC, offset: 0) }
        defer {
          cpu.release(gBufC)
          cpu.release(uBufC)
          cpu.release(dBufC)
        }

        var cpuOut = [Float](repeating: 0, count: seqLen * hidden)
        for t in 0..<seqLen {
          let rowSlice = Array(xVals[(t * hidden)..<((t + 1) * hidden)])
          let xRow = try cpu.uploadFloat32(rowSlice, shape: try TensorShape([1, hidden]))
          defer { cpu.release(xRow.buffer) }
          for k in 0..<topK {
            let e = Int(expertIds[t * topK + k])
            let w = expertWeights[t * topK + k]
            let gW = try MatrixWeightView(
              buffer: gBufC, outFeatures: inter, inFeatures: hidden,
              quantFormat: guFmt, byteOffset: e * guStride)
            let uW = try MatrixWeightView(
              buffer: uBufC, outFeatures: inter, inFeatures: hidden,
              quantFormat: guFmt, byteOffset: e * guStride)
            let dW = try MatrixWeightView(
              buffer: dBufC, outFeatures: hidden, inFeatures: inter,
              quantFormat: dFmt, byteOffset: e * dStride)
            let gOut = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
            let uOut = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
            let act = try cpu.allocateTensor(shape: try TensorShape([1, inter]))
            let dOut = try cpu.allocateTensor(shape: try TensorShape([1, hidden]))
            defer {
              cpu.release(gOut.buffer)
              cpu.release(uOut.buffer)
              cpu.release(act.buffer)
              cpu.release(dOut.buffer)
            }
            try cpu.linear(input: xRow, weight: gW, output: gOut)
            try cpu.linear(input: xRow, weight: uW, output: uOut)
            let gVals = try cpu.downloadFloat32(gOut)
            let uVals = try cpu.downloadFloat32(uOut)
            var aVals = [Float](repeating: 0, count: inter)
            for i in 0..<inter {
              aVals[i] = (gVals[i] / (1.0 + exp(-gVals[i]))) * uVals[i]
            }
            try aVals.withUnsafeBytes { try cpu.upload($0, to: act.buffer, offset: 0) }
            try cpu.linear(input: act, weight: dW, output: dOut)
            let dVals = try cpu.downloadFloat32(dOut)
            for h in 0..<hidden {
              cpuOut[t * hidden + h] += w * dVals[h]
            }
          }
        }

        let cos = cosineSimilarity(gpuOut, cpuOut)
        #expect(cos > 0.999, "IQ MoE CoopMat combo=\(cIdx) cos=\(cos)")
      }
    }

    private func packQ80(_ outF: Int, _ inF: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = inF / 32
      let rowBytes = blocksPerRow * 34
      var bytes = [UInt8](repeating: 0, count: outF * rowBytes)
      var state = seed
      func nextByte() -> UInt8 {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8(truncatingIfNeeded: state >> 56)
      }
      for r in 0..<outF {
        for b in 0..<blocksPerRow {
          let off = r * rowBytes + b * 34
          let scale = Float16Bits(0.02 + Float(b % 5) * 0.004).bitPattern
          bytes[off + 0] = UInt8(scale & 0xFF)
          bytes[off + 1] = UInt8(scale >> 8)
          for i in 0..<32 {
            bytes[off + 2 + i] = nextByte()
          }
        }
      }
      return bytes
    }

    @Test("Phase 35-2: linearSplitLastDim（reduce_splitk_split_f32_vec4）が非融合 GPU ＆ CPU と一致")
    func linearSplitLastDimFusedSplitKMatchesUnfusedAndCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // (1) Q8_0: HC [64x260] (sk8, 256+4, silu=0.25), BA [128x64] (sk8, 32+32, silu=0),
      //     HC [128x260] (sk4, 256+4, silu=0.25), 非 4 倍数フォールバック [64x32] (14+18)
      let q8Cases: [(Int, Int, Int, Int, Float)] = [
        (64, 2048, 256, 4, 0.25),
        (128, 2048, 32, 32, 0.0),
        (128, 4096, 256, 4, 0.25),
        (64, 2048, 14, 18, 0.25),
      ]
      for (idx, (rows, inF, firstCols, secondCols, siluScale)) in q8Cases.enumerated() {
        let outF = firstCols + secondCols
        let xVals = makeFloatData(rows * inF, seed: UInt64(8100 + idx * 10))
        let wBytes = packQ80(outF, inF, seed: UInt64(8200 + idx * 10))

        let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: gWBuf, offset: 0) }
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)
        let gFirst = try gpu.allocateTensor(shape: try TensorShape([rows, firstCols]))
        let gSecond = try gpu.allocateTensor(shape: try TensorShape([rows, secondCols]))
        let gComb = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        let gRefFirst = try gpu.allocateTensor(shape: try TensorShape([rows, firstCols]))
        let gRefSecond = try gpu.allocateTensor(shape: try TensorShape([rows, secondCols]))
        defer {
          gpu.release(gX.buffer)
          gpu.release(gWBuf)
          gpu.release(gFirst.buffer)
          gpu.release(gSecond.buffer)
          gpu.release(gComb.buffer)
          gpu.release(gRefFirst.buffer)
          gpu.release(gRefSecond.buffer)
        }
        try gpu.linearSplitLastDim(
          input: gX, weight: gW, firstCols: firstCols, firstSiluScale: siluScale,
          first: gFirst, second: gSecond)
        try gpu.linear(input: gX, weight: gW, output: gComb)
        try gpu.splitLastDim(
          input: gComb, firstCols: firstCols, firstSiluScale: siluScale,
          first: gRefFirst, second: gRefSecond)

        let fusedA = try gpu.downloadFloat32(gFirst)
        let fusedB = try gpu.downloadFloat32(gSecond)
        let refA = try gpu.downloadFloat32(gRefFirst)
        let refB = try gpu.downloadFloat32(gRefSecond)
        var maxDiffA: Float = 0
        var maxDiffB: Float = 0
        for i in 0..<fusedA.count { maxDiffA = max(maxDiffA, abs(fusedA[i] - refA[i])) }
        for i in 0..<fusedB.count { maxDiffB = max(maxDiffB, abs(fusedB[i] - refB[i])) }
        #expect(
          maxDiffA < 1e-5 && maxDiffB < 1e-5,
          "Q8_0 linearSplitLastDim case \(idx) vs unfused GPU: diffA=\(maxDiffA) diffB=\(maxDiffB)"
        )

        let cX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: cWBuf, offset: 0) }
        let cW = try MatrixWeightView(
          buffer: cWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80)
        let cFirst = try cpu.allocateTensor(shape: try TensorShape([rows, firstCols]))
        let cSecond = try cpu.allocateTensor(shape: try TensorShape([rows, secondCols]))
        defer {
          cpu.release(cX.buffer)
          cpu.release(cWBuf)
          cpu.release(cFirst.buffer)
          cpu.release(cSecond.buffer)
        }
        try cpu.linearSplitLastDim(
          input: cX, weight: cW, firstCols: firstCols, firstSiluScale: siluScale,
          first: cFirst, second: cSecond)
        let cpuA = try cpu.downloadFloat32(cFirst)
        let cpuB = try cpu.downloadFloat32(cSecond)
        #expect(cosineSimilarity(fusedA, cpuA) > 0.9999)
        #expect(cosineSimilarity(fusedB, cpuB) > 0.9999)
      }

      // (2) Q4_K マルチ WG グリッドストライド（totalCols4 = 128 > 96, groupCountX = 2）＋
      //     非ゼロ 16B 整列 byteOffset 検証
      do {
        let rows = 64
        let inF = 2048
        let firstCols = 384
        let secondCols = 128
        let outF = firstCols + secondCols
        let xVals = makeFloatData(rows * inF, seed: 8500)
        let wBytes = packQ4K(outF, inF, seed: 8510)

        let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: gWBuf, offset: 0) }
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ4K)
        let padBytes = 64  // 16B 整列の非ゼロオフセット
        let gABuf = try gpu.allocate(bytes: padBytes + rows * firstCols * 4, usage: .storage)
        let gBBuf = try gpu.allocate(bytes: padBytes + rows * secondCols * 4, usage: .storage)
        let gFirst = try TensorView(
          buffer: gABuf, shape: try TensorShape([rows, firstCols]),
          dtype: .float32, byteOffset: padBytes)
        let gSecond = try TensorView(
          buffer: gBBuf, shape: try TensorShape([rows, secondCols]),
          dtype: .float32, byteOffset: padBytes)
        let gComb = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        let gRefFirst = try gpu.allocateTensor(shape: try TensorShape([rows, firstCols]))
        let gRefSecond = try gpu.allocateTensor(shape: try TensorShape([rows, secondCols]))
        defer {
          gpu.release(gX.buffer)
          gpu.release(gWBuf)
          gpu.release(gABuf)
          gpu.release(gBBuf)
          gpu.release(gComb.buffer)
          gpu.release(gRefFirst.buffer)
          gpu.release(gRefSecond.buffer)
        }
        try gpu.linearSplitLastDim(
          input: gX, weight: gW, firstCols: firstCols, firstSiluScale: 0.5,
          first: gFirst, second: gSecond)
        try gpu.linear(input: gX, weight: gW, output: gComb)
        try gpu.splitLastDim(
          input: gComb, firstCols: firstCols, firstSiluScale: 0.5,
          first: gRefFirst, second: gRefSecond)

        let fusedA = try gpu.downloadFloat32(gFirst)
        let fusedB = try gpu.downloadFloat32(gSecond)
        let refA = try gpu.downloadFloat32(gRefFirst)
        let refB = try gpu.downloadFloat32(gRefSecond)
        var maxDiffA: Float = 0
        var maxDiffB: Float = 0
        for i in 0..<fusedA.count { maxDiffA = max(maxDiffA, abs(fusedA[i] - refA[i])) }
        for i in 0..<fusedB.count { maxDiffB = max(maxDiffB, abs(fusedB[i] - refB[i])) }
        #expect(
          maxDiffA < 1e-5 && maxDiffB < 1e-5,
          "Q4_K linearSplitLastDim offset mismatch: diffA=\(maxDiffA) diffB=\(maxDiffB)"
        )
      }
    }
  }
#endif
