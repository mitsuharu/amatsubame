import AmatsubameBackend

import AmatsubameCPU

import AmatsubameCore

import AmatsubameVulkan

import Foundation

import Testing

private func isKQuantVulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}
private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
  guard lhs.count == rhs.count else { return .infinity }
  var best: Float = 0
  for i in 0..<lhs.count {
    let d = abs(lhs[i] - rhs[i])
    if d > best { best = d }
  }
  return best
}
@Suite("Vulkan Q5_K, Q6_K & IQ4_XS Quant Linear Parity Tests (UD-Q4_K_M / XL)")
struct VulkanKQuantTests {
  #if canImport(CVulkan)
    @Test("GPU Top-K を全形式の間接 GEMV と合算で共有する", .enabled(if: isKQuantVulkanEnabled()))
    func indirectExpertParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let logits = try gpu.uploadFloat32([0, 1], shape: TensorShape([1, 2]))
      defer { gpu.release(logits.buffer) }
      let packed = try gpu.allocate(bytes: 16, usage: .storage)
      defer { gpu.release(packed) }
      try gpu.moeRouterTopKDevice(
        logits: logits, topK: 2, normalizeWeights: true, outPacked: packed)
      let x = try gpu.uploadFloat32(
        (0..<256).map { Float(($0 % 17) - 8) / 1024.0 }, shape: TensorShape([1, 256]))
      defer { gpu.release(x.buffer) }
      let perSlot = try gpu.uploadFloat32(
        (0..<256).map { Float(($0 % 17) - 8) / 1024.0 }
          + (0..<256).map { -Float(($0 % 17) - 8) / 1024.0 },
        shape: TensorShape([2, 256]))
      defer { gpu.release(perSlot.buffer) }
      let y = try gpu.allocateTensor(shape: TensorShape([2, 5]))
      defer { gpu.release(y.buffer) }
      let reference = try gpu.allocateTensor(shape: TensorShape([1, 5]))
      defer { gpu.release(reference.buffer) }
      for format: QuantFormat in [
        .none(.float32), .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ80, .ggmlIQ4NL, .ggmlIQ4XS,
      ] {
        let size = try TensorShape([5, 256]).byteCount(quantFormat: format)
        // FP16 スケール部が非 NaN かつブロック内ビット位置が多様になるよう生成する。
        func makeDeterministicBytes(seed: UInt8) -> [UInt8] {
          if format == .none(.float32) {
            let floats: [Float] = (0..<(5 * 256)).map { idx in
              Float(((idx &+ Int(seed) &* 13) % 19) - 9) * 0.03125
            }
            return floats.withUnsafeBytes { Array($0) }
          }
          return (0..<size).map { idx in
            // 0x38..0x3f 帯を中心に保ちつつ各位置で異なる下位ビットを割り当てる（FP16 指数部が 0x1F=NaN にならない）。
            let v = (idx &* 37 &+ Int(seed) &* 17) & 0xFF
            return UInt8((v & 0x0F) | 0x30)
          }
        }
        let bytes = makeDeterministicBytes(seed: 1) + makeDeterministicBytes(seed: 2)
        let w = try gpu.allocate(bytes: 2 * size, usage: .weights)
        defer { gpu.release(w) }
        try bytes.withUnsafeBytes { try gpu.upload($0, to: w, offset: 0) }
        let views = try [0, size].map {
          try MatrixWeightView(
            buffer: w, outFeatures: 5, inFeatures: 256, quantFormat: format, byteOffset: $0)
        }
        #expect(ExpertMatrix([views[0], views[0]]) == nil)
        let matrix = try #require(ExpertMatrix(views))
        let before = gpu.readProfileCounters()
        let beforeDispatches = gpu.dispatcher.dispatchStats().values.reduce(0, +)
        try gpu.linearIndirectExperts(
          input: x, perSlotInput: false, matrix: matrix, topkPacked: packed, topK: 2, output: y)
        #expect(gpu.dispatcher.dispatchStats().values.reduce(0, +) == beforeDispatches + 1)
        let accum = try gpu.uploadFloat32(
          [Float](repeating: 1, count: 5), shape: TensorShape([1, 5]))
        defer { gpu.release(accum.buffer) }
        try gpu.moeReduceWeightedDevice(accum: accum, expertOutputs: y, topkPacked: packed, topK: 2)
        #expect(gpu.readProfileCounters().hostDownloadBytes == before.hostDownloadBytes)
        var expected: [Float] = []
        for view in views.reversed() {
          try gpu.linear(input: x, weight: view, output: reference)
          expected += try gpu.downloadFloat32(reference)
        }
        let actual = try gpu.downloadFloat32(y)
        for (a, b) in zip(actual, expected) { #expect(abs(a - b) < 1e-4) }
        let result = try gpu.downloadFloat32(accum)
        for i in 0..<5 {
          let target = 1 + expected[i] * 0.7310586 + expected[i + 5] * 0.2689414
          #expect(abs(result[i] - target) < 1e-4)
        }
        try gpu.linearIndirectExperts(
          input: perSlot, perSlotInput: true, matrix: matrix, topkPacked: packed, topK: 2, output: y
        )
        let down = try gpu.downloadFloat32(y)
        for i in 0..<10 {
          let target = i < 5 ? expected[i] : -expected[i]
          #expect(abs(down[i] - target) < 1e-4)
        }
      }

      // 全要素 NaN のルーター logits でも有効な Expert ID へフォールバックし安全に完走する。
      let nanLogits = try gpu.uploadFloat32([.nan, .nan], shape: TensorShape([1, 2]))
      defer { gpu.release(nanLogits.buffer) }
      try gpu.moeRouterTopKDevice(
        logits: nanLogits, topK: 2, normalizeWeights: true, outPacked: packed)
      var rawPacked = [UInt32](repeating: 0, count: 4)
      try rawPacked.withUnsafeMutableBytes { dst in
        try gpu.download(from: packed, offset: 0, into: dst)
      }
      #expect(rawPacked[0] < 2 && rawPacked[1] < 2 && rawPacked[0] != rawPacked[1])
      #expect(Float(bitPattern: rawPacked[2]) == 0 && Float(bitPattern: rawPacked[3]) == 0)
    }

    @Test(
      "全 5 形式の dp4a 通常・間接・融合 Gate+Up+SiLU カーネルが CPU 参照実装と一致する",
      .enabled(if: isKQuantVulkanEnabled())
    )
    func dp4aLinearAndFusedGateUpParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let inDim = 512
      let outDim = 512
      // Q8_1 で量子化誤差ゼロとなる離散入力（各 32 要素ブロック内で maxAbs = 127 * step）を使うことで、
      // 全 5 形式のビット展開・スケール・min 項・融合 SiLU-Mul に 1 ビットの誤りもないことを厳密検証する。
      let step: Float = 1.0 / 65536.0
      let x1Data: [Float] = (0..<inDim).map { idx in
        let lane = idx & 31
        let q = lane == 0 ? 127 : ((idx * 17) % 255) - 127
        return Float(q) * step
      }
      let x4Data: [Float] = (0..<(4 * inDim)).map { idx in
        let lane = idx & 31
        let q = lane == 0 ? 127 : ((idx * 29) % 255) - 127
        return Float(q) * step
      }
      let cpuX1 = try cpu.uploadFloat32(x1Data, shape: TensorShape([1, inDim]))
      let cpuX4 = try cpu.uploadFloat32(x4Data, shape: TensorShape([4, inDim]))
      let gpuX1 = try gpu.uploadFloat32(x1Data, shape: TensorShape([1, inDim]))
      let gpuX4 = try gpu.uploadFloat32(x4Data, shape: TensorShape([4, inDim]))
      defer {
        cpu.release(cpuX1.buffer)
        cpu.release(cpuX4.buffer)
        gpu.release(gpuX1.buffer)
        gpu.release(gpuX4.buffer)
      }

      let logits = try gpu.uploadFloat32([0.2, 1.5], shape: TensorShape([1, 2]))
      let packed = try gpu.allocate(bytes: 16, usage: .storage)
      defer {
        gpu.release(logits.buffer)
        gpu.release(packed)
      }
      try gpu.moeRouterTopKDevice(
        logits: logits, topK: 2, normalizeWeights: true, outPacked: packed)

      for format: QuantFormat in [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ80, .ggmlIQ4XS] {
        let sliceBytes = try TensorShape([outDim, inDim]).byteCount(quantFormat: format)
        func makeQuantBytes(seed: Int) -> [UInt8] {
          (0..<sliceBytes).map { idx in
            let v = (idx &* 31 &+ seed &* 19) & 0xFF
            return UInt8((v & 0x0F) | 0x30)
          }
        }
        let gBytes = makeQuantBytes(seed: 1) + makeQuantBytes(seed: 2)
        let uBytes = makeQuantBytes(seed: 3) + makeQuantBytes(seed: 4)

        let cpuGBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        let cpuUBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        let gpuGBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let gpuUBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        defer {
          cpu.release(cpuGBuf)
          cpu.release(cpuUBuf)
          gpu.release(gpuGBuf)
          gpu.release(gpuUBuf)
        }
        try gBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuGBuf, offset: 0)
          try gpu.upload($0, to: gpuGBuf, offset: 0)
        }
        try uBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuUBuf, offset: 0)
          try gpu.upload($0, to: gpuUBuf, offset: 0)
        }

        // 1. 通常 linear（rows=1 Decode & rows=4 Prefill）の dp4a 厳密パリティ
        let cpuW = try MatrixWeightView(
          buffer: cpuGBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
          byteOffset: 0)
        let gpuW = try MatrixWeightView(
          buffer: gpuGBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
          byteOffset: 0)
        let cpuY1 = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
        let gpuY1 = try gpu.allocateTensor(shape: TensorShape([1, outDim]))
        let cpuY4 = try cpu.allocateTensor(shape: TensorShape([4, outDim]))
        let gpuY4 = try gpu.allocateTensor(shape: TensorShape([4, outDim]))
        defer {
          cpu.release(cpuY1.buffer)
          gpu.release(gpuY1.buffer)
          cpu.release(cpuY4.buffer)
          gpu.release(gpuY4.buffer)
        }
        try cpu.linear(input: cpuX1, weight: cpuW, output: cpuY1)
        try gpu.linear(input: gpuX1, weight: gpuW, output: gpuY1)
        try cpu.linear(input: cpuX4, weight: cpuW, output: cpuY4)
        try gpu.linear(input: gpuX4, weight: gpuW, output: gpuY4)
        let err1 = maxAbsDiff(try gpu.downloadFloat32(gpuY1), try cpu.downloadFloat32(cpuY1))
        let err4 = maxAbsDiff(try gpu.downloadFloat32(gpuY4), try cpu.downloadFloat32(cpuY4))
        #expect(err1 < 1e-3, "\(format) dp4a rows=1 maxAbsDiff=\(err1)")
        #expect(err4 < 1e-3, "\(format) dp4a rows=4 maxAbsDiff=\(err4)")

        // 2. 融合間接 Gate+Up+SiLU（topK=2: expert 1, expert 0 順）の CPU 参照厳密一致
        let gpuGViews = try [0, sliceBytes].map {
          try MatrixWeightView(
            buffer: gpuGBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: $0)
        }
        let gpuUViews = try [0, sliceBytes].map {
          try MatrixWeightView(
            buffer: gpuUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: $0)
        }
        let gMat = try #require(ExpertMatrix(gpuGViews))
        let uMat = try #require(ExpertMatrix(gpuUViews))
        let gpuAct = try gpu.allocateTensor(shape: TensorShape([2, outDim]))
        defer { gpu.release(gpuAct.buffer) }
        try gpu.linearIndirectGateUpSiLU(
          input: gpuX1, gate: gMat, up: uMat, topkPacked: packed, topK: 2, output: gpuAct)
        let actualAct = try gpu.downloadFloat32(gpuAct)

        var expectedAct: [Float] = []
        let cpuTmpG = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
        let cpuTmpU = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
        let cpuTmpA = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
        defer {
          cpu.release(cpuTmpG.buffer)
          cpu.release(cpuTmpU.buffer)
          cpu.release(cpuTmpA.buffer)
        }
        for off in [sliceBytes, 0] {
          let cg = try MatrixWeightView(
            buffer: cpuGBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: off)
          let cu = try MatrixWeightView(
            buffer: cpuUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: off)
          try cpu.linear(input: cpuX1, weight: cg, output: cpuTmpG)
          try cpu.linear(input: cpuX1, weight: cu, output: cpuTmpU)
          try cpu.siluMul(gate: cpuTmpG, up: cpuTmpU, output: cpuTmpA)
          expectedAct += try cpu.downloadFloat32(cpuTmpA)
        }
        let actErr = maxAbsDiff(actualAct, expectedAct)
        #expect(actErr < 1e-3, "\(format) fused gate_up_silu_id maxAbsDiff=\(actErr)")

        // 3. マルチトークン（seqLen=4, topK=2）一括間接 MoE（Gate+Up+SiLU -> Down -> Reduce）
        //    Prefill および MTP 検証で使う GPU 完結バッチ経路の厳密一致を全 5 形式で検証する。
        let batchLogitsData: [Float] = [
          0.2, 1.5,
          1.8, -0.3,
          -0.5, 0.9,
          0.7, 0.7,
        ]
        let gpuBatchLogits = try gpu.uploadFloat32(batchLogitsData, shape: TensorShape([4, 2]))
        let cpuBatchLogits = try cpu.uploadFloat32(batchLogitsData, shape: TensorShape([4, 2]))
        let batchPacked = try gpu.allocate(bytes: 4 * 16, usage: .storage)
        let gpuBatchAct = try gpu.allocateTensor(shape: TensorShape([8, outDim]))
        let gpuBatchOut = try gpu.allocateTensor(shape: TensorShape([8, inDim]))
        let initBatchAccum = (0..<(4 * inDim)).map { Float(sin(Double($0) * 0.03)) * 0.1 }
        let gpuBatchAccum = try gpu.uploadFloat32(initBatchAccum, shape: TensorShape([4, inDim]))
        defer {
          gpu.release(gpuBatchLogits.buffer)
          cpu.release(cpuBatchLogits.buffer)
          gpu.release(batchPacked)
          gpu.release(gpuBatchAct.buffer)
          gpu.release(gpuBatchOut.buffer)
          gpu.release(gpuBatchAccum.buffer)
        }
        try gpu.moeRouterTopKDevice(
          logits: gpuBatchLogits, topK: 2, normalizeWeights: true, outPacked: batchPacked)
        try gpu.linearIndirectGateUpSiLU(
          input: gpuX4, gate: gMat, up: uMat, topkPacked: batchPacked, topK: 2,
          output: gpuBatchAct)
        try gpu.linearIndirectExperts(
          input: gpuBatchAct, perSlotInput: true, matrix: gMat, topkPacked: batchPacked, topK: 2,
          output: gpuBatchOut)
        try gpu.moeReduceWeightedDevice(
          accum: gpuBatchAccum, expertOutputs: gpuBatchOut, topkPacked: batchPacked, topK: 2)
        let actualBatchAct = try gpu.downloadFloat32(gpuBatchAct)
        let actualBatchAccum = try gpu.downloadFloat32(gpuBatchAccum)

        let cpuBatchTopK = try cpu.moeRouterTopK(
          logits: cpuBatchLogits, topK: 2, normalizeWeights: true)
        var expectedBatchAct: [Float] = []
        var expectedBatchAccum = initBatchAccum
        let cpuTokOut = try cpu.allocateTensor(shape: TensorShape([1, inDim]))
        defer { cpu.release(cpuTokOut.buffer) }
        for t in 0..<4 {
          let tokX = try TensorView(
            buffer: cpuX4.buffer, shape: TensorShape([1, inDim]), dtype: .float32,
            byteOffset: t * inDim * 4)
          for s in 0..<2 {
            let eid = cpuBatchTopK.indices[t * 2 + s]
            let w = cpuBatchTopK.weights[t * 2 + s]
            let off = eid * sliceBytes
            let cg = try MatrixWeightView(
              buffer: cpuGBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
              byteOffset: off)
            let cu = try MatrixWeightView(
              buffer: cpuUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
              byteOffset: off)
            try cpu.linear(input: tokX, weight: cg, output: cpuTmpG)
            try cpu.linear(input: tokX, weight: cu, output: cpuTmpU)
            try cpu.siluMul(gate: cpuTmpG, up: cpuTmpU, output: cpuTmpA)
            expectedBatchAct += try cpu.downloadFloat32(cpuTmpA)
            try cpu.linear(input: cpuTmpA, weight: cg, output: cpuTokOut)
            let outVals = try cpu.downloadFloat32(cpuTokOut)
            for d in 0..<inDim {
              expectedBatchAccum[t * inDim + d] += outVals[d] * w
            }
          }
        }
        let batchActErr = maxAbsDiff(actualBatchAct, expectedBatchAct)
        #expect(batchActErr < 1e-3, "\(format) batched gate_up_id maxAbsDiff=\(batchActErr)")
        let batchScale = max(1.0, expectedBatchAccum.map { abs($0) }.max() ?? 1.0)
        let batchAccumRelErr = maxAbsDiff(actualBatchAccum, expectedBatchAccum) / batchScale
        #expect(
          batchAccumRelErr < 2e-2,
          "\(format) batched indirect MoE reduce relErr=\(batchAccumRelErr)")
      }
    }

    @Test(
      "Expert グループ 4 行タイリングが不均一な選択回数（0/1/2/3/5/7 回）でも CPU と全 5 形式で一致する",
      .enabled(if: isKQuantVulkanEnabled())
    )
    func groupedMoEUnevenTileParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let inDim = 512
      let outDim = 512
      let numExperts = 6
      let seqLen = 9
      let topK = 2
      let totalSlots = seqLen * topK

      // Q8_1 で量子化誤差ゼロの入力を生成し、各 Expert の割当数が [0, 1, 2, 3, 5, 7]（計 18 スロット）
      // となるようルーティング logits を設計して rCount=1,2,3,4・複数タイル分割・0 スロットスキップを網羅検証する。
      let step: Float = 1.0 / 65536.0
      let xData: [Float] = (0..<(seqLen * inDim)).map { idx in
        let lane = idx & 31
        let q = lane == 0 ? 127 : ((idx * 23 &+ 7) % 255) - 127
        return Float(q) * step
      }
      let targetPairs: [(Int, Int)] = [
        (5, 4),  // e5:1, e4:1
        (5, 4),  // e5:2, e4:2
        (5, 4),  // e5:3, e4:3
        (5, 4),  // e5:4, e4:4
        (5, 4),  // e5:5, e4:5
        (5, 3),  // e5:6, e3:1
        (5, 3),  // e5:7, e3:2
        (3, 2),  // e3:3, e2:1
        (2, 1),  // e2:2, e1:1 (e0:0)
      ]
      var logitsData = [Float](repeating: -5.0, count: seqLen * numExperts)
      for (t, pair) in targetPairs.enumerated() {
        logitsData[t * numExperts + pair.0] = 2.0
        logitsData[t * numExperts + pair.1] = 1.0
      }

      let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let cpuLogits = try cpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
      let gpuLogits = try gpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
      let packed = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
      let gpuAct = try gpu.allocateTensor(shape: TensorShape([totalSlots, outDim]))
      let gpuOut = try gpu.allocateTensor(shape: TensorShape([totalSlots, inDim]))
      let initAccum = (0..<(seqLen * inDim)).map { Float(cos(Double($0) * 0.02)) * 0.1 }
      let cpuTmpG = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
      let cpuTmpU = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
      let cpuTmpA = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
      let cpuTokOut = try cpu.allocateTensor(shape: TensorShape([1, inDim]))
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuLogits.buffer)
        gpu.release(gpuLogits.buffer)
        gpu.release(packed)
        gpu.release(gpuAct.buffer)
        gpu.release(gpuOut.buffer)
        cpu.release(cpuTmpG.buffer)
        cpu.release(cpuTmpU.buffer)
        cpu.release(cpuTmpA.buffer)
        cpu.release(cpuTokOut.buffer)
      }

      try gpu.moeRouterTopKDevice(
        logits: gpuLogits, topK: topK, normalizeWeights: true, outPacked: packed)
      let cpuTopK = try cpu.moeRouterTopK(logits: cpuLogits, topK: topK, normalizeWeights: true)

      for format: QuantFormat in [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ80, .ggmlIQ4XS] {
        let sliceBytes = try TensorShape([outDim, inDim]).byteCount(quantFormat: format)
        var gBytes: [UInt8] = []
        var uBytes: [UInt8] = []
        gBytes.reserveCapacity(numExperts * sliceBytes)
        uBytes.reserveCapacity(numExperts * sliceBytes)
        for e in 0..<numExperts {
          for idx in 0..<sliceBytes {
            let vg = (idx &* 29 &+ (e + 1) &* 17) & 0xFF
            let vu = (idx &* 43 &+ (e + 7) &* 13) & 0xFF
            gBytes.append(UInt8((vg & 0x0F) | 0x30))
            uBytes.append(UInt8((vu & 0x0F) | 0x30))
          }
        }
        let cpuGBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        let cpuUBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        let gpuGBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let gpuUBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        let gpuAccum = try gpu.uploadFloat32(initAccum, shape: TensorShape([seqLen, inDim]))
        defer {
          cpu.release(cpuGBuf)
          cpu.release(cpuUBuf)
          gpu.release(gpuGBuf)
          gpu.release(gpuUBuf)
          gpu.release(gpuAccum.buffer)
        }
        try gBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuGBuf, offset: 0)
          try gpu.upload($0, to: gpuGBuf, offset: 0)
        }
        try uBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuUBuf, offset: 0)
          try gpu.upload($0, to: gpuUBuf, offset: 0)
        }

        let gViews = try (0..<numExperts).map { e in
          try MatrixWeightView(
            buffer: gpuGBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: e * sliceBytes)
        }
        let uViews = try (0..<numExperts).map { e in
          try MatrixWeightView(
            buffer: gpuUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: e * sliceBytes)
        }
        let gMat = try #require(ExpertMatrix(gViews))
        let uMat = try #require(ExpertMatrix(uViews))

        try gpu.linearIndirectGateUpSiLU(
          input: gpuX, gate: gMat, up: uMat, topkPacked: packed, topK: topK, output: gpuAct)
        try gpu.linearIndirectExperts(
          input: gpuAct, perSlotInput: true, matrix: gMat, topkPacked: packed, topK: topK,
          output: gpuOut)
        try gpu.moeReduceWeightedDevice(
          accum: gpuAccum, expertOutputs: gpuOut, topkPacked: packed, topK: topK)

        let actualAct = try gpu.downloadFloat32(gpuAct)
        let actualAccum = try gpu.downloadFloat32(gpuAccum)

        var expectedAct: [Float] = []
        var expectedAccum = initAccum
        for t in 0..<seqLen {
          let tokX = try TensorView(
            buffer: cpuX.buffer, shape: TensorShape([1, inDim]), dtype: .float32,
            byteOffset: t * inDim * 4)
          for s in 0..<topK {
            let eid = cpuTopK.indices[t * topK + s]
            let w = cpuTopK.weights[t * topK + s]
            let off = eid * sliceBytes
            let cg = try MatrixWeightView(
              buffer: cpuGBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
              byteOffset: off)
            let cu = try MatrixWeightView(
              buffer: cpuUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
              byteOffset: off)
            try cpu.linear(input: tokX, weight: cg, output: cpuTmpG)
            try cpu.linear(input: tokX, weight: cu, output: cpuTmpU)
            try cpu.siluMul(gate: cpuTmpG, up: cpuTmpU, output: cpuTmpA)
            expectedAct += try cpu.downloadFloat32(cpuTmpA)
            try cpu.linear(input: cpuTmpA, weight: cg, output: cpuTokOut)
            let outVals = try cpu.downloadFloat32(cpuTokOut)
            for d in 0..<inDim {
              expectedAccum[t * inDim + d] += outVals[d] * w
            }
          }
        }

        let actErr = maxAbsDiff(actualAct, expectedAct)
        #expect(actErr < 1e-3, "\(format) grouped uneven gate_up maxAbsDiff=\(actErr)")
        let scale = max(1.0, expectedAccum.map { abs($0) }.max() ?? 1.0)
        let accumRelErr = maxAbsDiff(actualAccum, expectedAccum) / scale
        #expect(
          accumRelErr < 2e-2,
          "\(format) grouped uneven MoE reduce relErr=\(accumRelErr)")
      }
    }

    @Test(
      "256 Expert 構成（seqLen=12, topK=8）でグループ 4 行タイリングが連続ビット一致かつ非グループと一致する",
      .enabled(if: isKQuantVulkanEnabled())
    )
    func groupedMoERealScaleDeterminismAndParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let numExperts = 256
      let seqLen = 12
      let topK = 8
      let totalSlots = seqLen * topK
      // dp4a の最小出力幅（512）を満たしつつ、Ubuntu CI の Lavapipe でも数秒で完走する規模に抑える。
      let inDim = 512
      let interDim = 512

      let xData: [Float] = (0..<(seqLen * inDim)).map { idx in
        Float(((idx &* 37 &+ 11) % 255) - 127) / 1024.0
      }
      // 0..255 の両端を含む 16 個の Expert へ集中的にルーティングし、
      // 256 要素スキャン全域と rCount=1..4・複数タイル分割（5..9 スロット）を同時検証する。
      let activeExperts = [0, 1, 7, 15, 31, 63, 64, 95, 127, 128, 159, 191, 223, 240, 254, 255]
      var logitsData = [Float](repeating: -5.0, count: seqLen * numExperts)
      for t in 0..<seqLen {
        for (j, eid) in activeExperts.enumerated() {
          logitsData[t * numExperts + eid] = Float(sin(Double(t * 13 + j * 5))) * 2.0 + 1.0
        }
      }
      let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let gpuLogits = try gpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
      let packed = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
      let gpuAct = try gpu.allocateTensor(shape: TensorShape([totalSlots, interDim]))
      let gpuOut = try gpu.allocateTensor(shape: TensorShape([totalSlots, inDim]))
      defer {
        gpu.release(gpuX.buffer)
        gpu.release(gpuLogits.buffer)
        gpu.release(packed)
        gpu.release(gpuAct.buffer)
        gpu.release(gpuOut.buffer)
      }
      try gpu.moeRouterTopKDevice(
        logits: gpuLogits, topK: topK, normalizeWeights: true, outPacked: packed)

      for format: QuantFormat in [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ80, .ggmlIQ4XS] {
        let guSlice = try TensorShape([interDim, inDim]).byteCount(quantFormat: format)
        let downSlice = try TensorShape([inDim, interDim]).byteCount(quantFormat: format)
        var gBytes = [UInt8](repeating: 0x34, count: numExperts * guSlice)
        var uBytes = [UInt8](repeating: 0x36, count: numExperts * guSlice)
        var dBytes = [UInt8](repeating: 0x32, count: numExperts * downSlice)
        for eid in activeExperts {
          for idx in 0..<guSlice {
            gBytes[eid * guSlice + idx] = UInt8((((idx &* 31) &+ (eid &* 17)) & 0x0F) | 0x30)
            uBytes[eid * guSlice + idx] = UInt8((((idx &* 29) &+ (eid &* 13)) & 0x0F) | 0x30)
          }
          for idx in 0..<downSlice {
            dBytes[eid * downSlice + idx] = UInt8((((idx &* 37) &+ (eid &* 19)) & 0x0F) | 0x30)
          }
        }
        let gBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let uBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        let dBuf = try gpu.allocate(bytes: dBytes.count, usage: .weights)
        defer {
          gpu.release(gBuf)
          gpu.release(uBuf)
          gpu.release(dBuf)
        }
        try gBytes.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
        try uBytes.withUnsafeBytes { try gpu.upload($0, to: uBuf, offset: 0) }
        try dBytes.withUnsafeBytes { try gpu.upload($0, to: dBuf, offset: 0) }

        let gMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
                byteOffset: e * guSlice)
            }))
        let uMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: uBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
                byteOffset: e * guSlice)
            }))
        let dMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: dBuf, outFeatures: inDim, inFeatures: interDim, quantFormat: format,
                byteOffset: e * downSlice)
            }))

        // 非グループ（seqLen=1 トークン単位実行）との厳密比較
        var expectedAct: [Float] = []
        var expectedOut: [Float] = []
        expectedAct.reserveCapacity(totalSlots * interDim)
        expectedOut.reserveCapacity(totalSlots * inDim)
        let onePacked = try gpu.allocate(bytes: 8 * topK, usage: .storage)
        let oneAct = try gpu.allocateTensor(shape: TensorShape([topK, interDim]))
        let oneOut = try gpu.allocateTensor(shape: TensorShape([topK, inDim]))
        defer {
          gpu.release(onePacked)
          gpu.release(oneAct.buffer)
          gpu.release(oneOut.buffer)
        }
        for t in 0..<seqLen {
          let oneLogits = try TensorView(
            buffer: gpuLogits.buffer, shape: TensorShape([1, numExperts]), dtype: .float32,
            byteOffset: t * numExperts * 4)
          let oneX = try TensorView(
            buffer: gpuX.buffer, shape: TensorShape([1, inDim]), dtype: .float32,
            byteOffset: t * inDim * 4)
          try gpu.moeRouterTopKDevice(
            logits: oneLogits, topK: topK, normalizeWeights: true, outPacked: onePacked)
          try gpu.linearIndirectGateUpSiLU(
            input: oneX, gate: gMat, up: uMat, topkPacked: onePacked, topK: topK, output: oneAct)
          try gpu.linearIndirectExperts(
            input: oneAct, perSlotInput: true, matrix: dMat, topkPacked: onePacked, topK: topK,
            output: oneOut)
          expectedAct += try gpu.downloadFloat32(oneAct)
          expectedOut += try gpu.downloadFloat32(oneOut)
        }

        var refAct: [Float]?
        var refOut: [Float]?
        for iter in 0..<3 {
          try gpu.linearIndirectGateUpSiLU(
            input: gpuX, gate: gMat, up: uMat, topkPacked: packed, topK: topK, output: gpuAct)
          try gpu.linearIndirectExperts(
            input: gpuAct, perSlotInput: true, matrix: dMat, topkPacked: packed, topK: topK,
            output: gpuOut)
          let curAct = try gpu.downloadFloat32(gpuAct)
          let curOut = try gpu.downloadFloat32(gpuOut)
          let errAct = maxAbsDiff(curAct, expectedAct)
          let errOut = maxAbsDiff(curOut, expectedOut)
          #expect(errAct < 1e-4, "\(format) iter=\(iter) grouped vs seq1 gate_up err=\(errAct)")
          #expect(errOut < 1e-4, "\(format) iter=\(iter) grouped vs seq1 down err=\(errOut)")
          if let rAct = refAct, let rOut = refOut {
            let dAct = maxAbsDiff(curAct, rAct)
            let dOut = maxAbsDiff(curOut, rOut)
            #expect(dAct == 0, "\(format) iter=\(iter) gate_up non-deterministic diff=\(dAct)")
            #expect(dOut == 0, "\(format) iter=\(iter) down non-deterministic diff=\(dOut)")
          } else {
            refAct = curAct
            refOut = curOut
          }
        }
      }
    }
  #endif

  @Test(
    "Vulkan Q5_K, Q6_K and IQ4_XS Linear kernels match CPUBackend with non-zero byte offsets",
    .enabled(if: isKQuantVulkanEnabled())
  )
  func testQ5KAndQ6KLinearParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let rows = 2
    let inFeatures = 256
    let outFeatures = 17
    let xShape = try TensorShape([rows, inFeatures])
    let yShape = try TensorShape([rows, outFeatures])
    let xVals: [Float] = (0..<(rows * inFeatures)).map { sin(Float($0) * 0.11) * 0.5 }

    // 1. Q5_K（176 バイト / 256 要素）
    var q5kBytes = [UInt8](repeating: 0, count: outFeatures * 176)
    for o in 0..<outFeatures {
      let base = o * 176
      let dBits = Float16Bits(0.01 + Float(o % 3) * 0.005).bitPattern
      let dminBits = Float16Bits(0.004).bitPattern
      q5kBytes[base] = UInt8(dBits & 0xFF)
      q5kBytes[base + 1] = UInt8(dBits >> 8)
      q5kBytes[base + 2] = UInt8(dminBits & 0xFF)
      q5kBytes[base + 3] = UInt8(dminBits >> 8)
      for s in 0..<12 {
        q5kBytes[base + 4 + s] = UInt8((o * 5 + s * 11 + 3) & 0xFF)
      }
      for h in 0..<32 {
        q5kBytes[base + 16 + h] = UInt8((o * 13 + h * 7) & 0xFF)
      }
      for q in 0..<128 {
        q5kBytes[base + 48 + q] = UInt8((o * 9 + q * 5) & 0xFF)
      }
    }

    // 2. Q6_K（210 バイト / 256 要素）
    var q6kBytes = [UInt8](repeating: 0, count: outFeatures * 210)
    for o in 0..<outFeatures {
      let base = o * 210
      for l in 0..<128 {
        q6kBytes[base + l] = UInt8((o * 7 + l * 3) & 0xFF)
      }
      for h in 0..<64 {
        q6kBytes[base + 128 + h] = UInt8((o * 11 + h * 5) & 0xFF)
      }
      for s in 0..<16 {
        let signedScale = Int8((o + s) % 15 - 7)
        q6kBytes[base + 192 + s] = UInt8(bitPattern: signedScale)
      }
      let dBits = Float16Bits(0.012 + Float(o % 4) * 0.004).bitPattern
      q6kBytes[base + 208] = UInt8(dBits & 0xFF)
      q6kBytes[base + 209] = UInt8(dBits >> 8)
    }

    // 3. IQ4_XS（136 バイト / 256 要素）
    var iq4xsBytes = [UInt8](repeating: 0, count: outFeatures * 136)
    for o in 0..<outFeatures {
      let base = o * 136
      let dBits = Float16Bits(0.015 + Float(o % 4) * 0.004).bitPattern
      iq4xsBytes[base] = UInt8(dBits & 0xFF)
      iq4xsBytes[base + 1] = UInt8(dBits >> 8)
      iq4xsBytes[base + 2] = UInt8((o * 17 + 5) & 0xFF)
      iq4xsBytes[base + 3] = UInt8((o * 23 + 9) & 0xFF)
      for s in 0..<4 {
        iq4xsBytes[base + 4 + s] = UInt8((o * 11 + s * 19 + 3) & 0xFF)
      }
      for q in 0..<128 {
        iq4xsBytes[base + 8 + q] = UInt8((o * 13 + q * 7) & 0xFF)
      }
    }

    let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
    let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
    let cpuY = try cpu.allocateTensor(shape: yShape)
    let gpuY = try gpu.allocateTensor(shape: yShape)
    defer {
      cpu.release(cpuX.buffer)
      gpu.release(gpuX.buffer)
      cpu.release(cpuY.buffer)
      gpu.release(gpuY.buffer)
    }

    for (format, bytes): (QuantFormat, [UInt8]) in [
      (.ggmlQ5K, q5kBytes),
      (.ggmlQ6K, q6kBytes),
      (.ggmlIQ4XS, iq4xsBytes),
    ] {
      // 非アラインの任意オフセット（18 バイト）でも正確に動作することを確認
      let prefixPad = 18
      let padded = [UInt8](repeating: 0xCC, count: prefixPad) + bytes

      let cpuWBuf = try cpu.allocate(bytes: padded.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: padded.count, usage: .weights)
      defer {
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }
      try padded.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }

      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf,
        outFeatures: outFeatures,
        inFeatures: inFeatures,
        quantFormat: format,
        byteOffset: prefixPad
      )
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf,
        outFeatures: outFeatures,
        inFeatures: inFeatures,
        quantFormat: format,
        byteOffset: prefixPad
      )

      try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
      try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)

      let cpuOut = try cpu.downloadFloat32(cpuY)
      let gpuOut = try gpu.downloadFloat32(gpuY)
      let err = maxAbsDiff(cpuOut, gpuOut)
      let maxMag = max(cpuOut.map { abs($0) }.max() ?? 1.0, 1.0)
      let tol = max(Float(1e-4), maxMag * Float(1e-5))
      #expect(err < tol, "\(format.displayName) parity mismatch: err=\(err), maxMag=\(maxMag)")
    }

    let stats = gpu.dispatcher.dispatchStats()
    #expect((stats[.baselineQ5K] ?? 0) >= 1)
    #expect((stats[.baselineQ6K] ?? 0) >= 1)
    #expect((stats[.baselineIQ4XS] ?? 0) >= 1)
  }

  #if canImport(CVulkan)
    @Test(
      "CoopMat 16x64x32 グループ化 MoE K-Quant (Q4_K/Q5_K/Q6_K/IQ4_XS) が不均一割当(0/1/5/16/17/23)・非64倍数出力幅で CPU と一致する",
      .enabled(if: isKQuantVulkanEnabled())
    )
    func coopMatGroupedMoEKQuantParityAndBoundaries() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)
      let numExperts = 12
      let seqLen = 20
      let topK = 4
      let totalSlots = seqLen * topK
      let inDim = 512
      let interDim = 131  // 非64倍数境界（64*2 + 3）
      let outDim = 512

      let xData: [Float] = (0..<(seqLen * inDim)).map { idx in
        Float(sin(Double(idx) * 0.043)) * 0.45 + Float(cos(Double(idx) * 0.019)) * 0.2
      }
      // 各 Expert の割当回数が 0, 1, 5, 16, 17, 23 回等になるよう logits を設計し、
      // 0 スロットスキップ・rCount<16・ちょうど 16・複数 16 行タイル分割（17, 23）を網羅検証する。
      var logitsData = [Float](repeating: -6.0, count: seqLen * numExperts)
      for t in 0..<seqLen {
        let chosen: [Int]
        if t == 0 {
          chosen = [1, 2, 3, 4]  // e1:1
        } else if t < 5 {
          chosen = [2, 3, 4, 5]  // e2:5, e5:4
        } else if t < 16 {
          chosen = [3, 4, 6, 7]  // e6:11, e7:11
        } else if t == 16 {
          chosen = [3, 4, 6, 8]  // e3:17, e4:17, e6:12, e8:1
        } else {
          chosen = [4, 6, 7, 9]  // e4:20, e6:15, e7:14, e9:3 (e0/e10/e11:0)
        }
        for (rank, eid) in chosen.enumerated() {
          logitsData[t * numExperts + eid] = 4.0 - Float(rank) * 0.5
        }
      }

      let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let cpuLogits = try cpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
      let gpuLogits = try gpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
      let packed = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
      let gpuAct = try gpu.allocateTensor(shape: TensorShape([totalSlots, interDim]))
      let gpuOut = try gpu.allocateTensor(shape: TensorShape([totalSlots, outDim]))
      let cpuTmpG = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpU = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpA = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpD = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
      let initAccum = (0..<(seqLen * outDim)).map { Float(cos(Double($0) * 0.03)) * 0.15 }
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuLogits.buffer)
        gpu.release(gpuLogits.buffer)
        gpu.release(packed)
        gpu.release(gpuAct.buffer)
        gpu.release(gpuOut.buffer)
        cpu.release(cpuTmpG.buffer)
        cpu.release(cpuTmpU.buffer)
        cpu.release(cpuTmpA.buffer)
        cpu.release(cpuTmpD.buffer)
      }

      try gpu.moeRouterTopKDevice(
        logits: gpuLogits, topK: topK, normalizeWeights: true, outPacked: packed)
      let cpuTopK = try cpu.moeRouterTopK(logits: cpuLogits, topK: topK, normalizeWeights: true)

      let formats: [(QuantFormat, Int)] = [
        (.ggmlQ4K, 16),
        (.ggmlQ5K, 16),
        (.ggmlQ6K, 18),  // 非4バイト整列オフセット
        (.ggmlIQ4XS, 16),
      ]
      for (format, prefixPad) in formats {
        let guSlice = try TensorShape([interDim, inDim]).byteCount(quantFormat: format)
        let downSlice = try TensorShape([outDim, inDim]).byteCount(quantFormat: format)
        var gBytes = [UInt8](repeating: 0xAA, count: prefixPad)
        var uBytes = [UInt8](repeating: 0xBB, count: prefixPad)
        var dBytes = [UInt8](repeating: 0xCC, count: prefixPad)
        gBytes.reserveCapacity(prefixPad + numExperts * guSlice)
        uBytes.reserveCapacity(prefixPad + numExperts * guSlice)
        dBytes.reserveCapacity(prefixPad + numExperts * downSlice)
        for e in 0..<numExperts {
          for idx in 0..<guSlice {
            let vg = (idx &* 29 &+ (e + 1) &* 17) & 0xFF
            let vu = (idx &* 43 &+ (e + 5) &* 13) & 0xFF
            gBytes.append(UInt8((vg & 0x0F) | 0x30))
            uBytes.append(UInt8((vu & 0x0F) | 0x30))
          }
          for idx in 0..<downSlice {
            let vd = (idx &* 37 &+ (e + 3) &* 19) & 0xFF
            dBytes.append(UInt8((vd & 0x0F) | 0x30))
          }
        }

        let cpuGBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        let cpuUBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        let cpuDBuf = try cpu.allocate(bytes: dBytes.count, usage: .weights)
        let gpuGBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let gpuUBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        let gpuDBuf = try gpu.allocate(bytes: dBytes.count, usage: .weights)
        let gpuDownIn = try gpu.uploadFloat32(
          (0..<(totalSlots * inDim)).map { Float(sin(Double($0) * 0.031)) * 0.35 },
          shape: TensorShape([totalSlots, inDim])
        )
        let gpuAccum = try gpu.uploadFloat32(initAccum, shape: TensorShape([seqLen, outDim]))
        defer {
          cpu.release(cpuGBuf)
          cpu.release(cpuUBuf)
          cpu.release(cpuDBuf)
          gpu.release(gpuGBuf)
          gpu.release(gpuUBuf)
          gpu.release(gpuDBuf)
          gpu.release(gpuDownIn.buffer)
          gpu.release(gpuAccum.buffer)
        }
        try gBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuGBuf, offset: 0)
          try gpu.upload($0, to: gpuGBuf, offset: 0)
        }
        try uBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuUBuf, offset: 0)
          try gpu.upload($0, to: gpuUBuf, offset: 0)
        }
        try dBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuDBuf, offset: 0)
          try gpu.upload($0, to: gpuDBuf, offset: 0)
        }

        let gMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gpuGBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
                byteOffset: prefixPad + e * guSlice)
            }))
        let uMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gpuUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
                byteOffset: prefixPad + e * guSlice)
            }))
        let dMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gpuDBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
                byteOffset: prefixPad + e * downSlice)
            }))

        // 1. Fused Gate+Up+SiLU (トークン共有入力、非64倍数出力幅)
        try gpu.linearIndirectGateUpSiLU(
          input: gpuX, gate: gMat, up: uMat, topkPacked: packed, topK: topK, output: gpuAct)
        // 2. Down (perSlotInput=true) + Reduce
        try gpu.linearIndirectExperts(
          input: gpuDownIn, perSlotInput: true, matrix: dMat, topkPacked: packed, topK: topK,
          output: gpuOut)
        try gpu.moeReduceWeightedDevice(
          accum: gpuAccum, expertOutputs: gpuOut, topkPacked: packed, topK: topK)

        let actualAct = try gpu.downloadFloat32(gpuAct)
        let actualAccum = try gpu.downloadFloat32(gpuAccum)
        let downInHost = try gpu.downloadFloat32(gpuDownIn)

        var expectedAct: [Float] = []
        expectedAct.reserveCapacity(totalSlots * interDim)
        var expectedAccum = initAccum
        for t in 0..<seqLen {
          let tokX = try TensorView(
            buffer: cpuX.buffer, shape: TensorShape([1, inDim]), dtype: .float32,
            byteOffset: t * inDim * 4)
          for s in 0..<topK {
            let flatSlot = t * topK + s
            let eid = cpuTopK.indices[flatSlot]
            let w = cpuTopK.weights[flatSlot]
            let cg = try MatrixWeightView(
              buffer: cpuGBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
              byteOffset: prefixPad + eid * guSlice)
            let cu = try MatrixWeightView(
              buffer: cpuUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
              byteOffset: prefixPad + eid * guSlice)
            let cd = try MatrixWeightView(
              buffer: cpuDBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
              byteOffset: prefixPad + eid * downSlice)
            try cpu.linear(input: tokX, weight: cg, output: cpuTmpG)
            try cpu.linear(input: tokX, weight: cu, output: cpuTmpU)
            try cpu.siluMul(gate: cpuTmpG, up: cpuTmpU, output: cpuTmpA)
            expectedAct += try cpu.downloadFloat32(cpuTmpA)

            let slotSlice = Array(downInHost[(flatSlot * inDim)..<((flatSlot + 1) * inDim)])
            let cpuSlotX = try cpu.uploadFloat32(slotSlice, shape: TensorShape([1, inDim]))
            defer { cpu.release(cpuSlotX.buffer) }
            try cpu.linear(input: cpuSlotX, weight: cd, output: cpuTmpD)
            let outVals = try cpu.downloadFloat32(cpuTmpD)
            for d in 0..<outDim {
              expectedAccum[t * outDim + d] += outVals[d] * w
            }
          }
        }

        let actScale = max(Float(1.0), expectedAct.map { abs($0) }.max() ?? 1.0)
        let actRelErr = maxAbsDiff(actualAct, expectedAct) / actScale
        #expect(
          actRelErr < 1e-2,
          "\(format) CoopMat MoE gate_up relErr=\(actRelErr) (scale=\(actScale))"
        )
        let accScale = max(Float(1.0), expectedAccum.map { abs($0) }.max() ?? 1.0)
        let accRelErr = maxAbsDiff(actualAccum, expectedAccum) / accScale
        #expect(
          accRelErr < 1e-2,
          "\(format) CoopMat MoE down+reduce relErr=\(accRelErr) (scale=\(accScale))"
        )
      }
    }

    @Test(
      "Phase 11-1: forwardIndirectMoERoutedPrefill（tilesBuf 共有 + uvec4 128-bit Q4_K/Q5_K CoopMat + 非16B整列フォールバック）が CPU と一致する",
      .enabled(if: isKQuantVulkanEnabled())
    )
    func forwardIndirectMoERoutedPrefillParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)
      let numExperts = 8
      let seqLen = 24
      let topK = 4
      let inDim = 256
      let interDim = 256
      let outDim = 256

      let xData: [Float] = (0..<(seqLen * inDim)).map { idx in
        Float(sin(Double(idx) * 0.037)) * 0.4 + Float(cos(Double(idx) * 0.013)) * 0.15
      }
      var logitsData = [Float](repeating: -4.0, count: seqLen * numExperts)
      for t in 0..<seqLen {
        for rank in 0..<topK {
          let eid = (t * 3 + rank) % numExperts
          logitsData[t * numExperts + eid] = 3.5 - Float(rank) * 0.4
        }
      }
      let initAccum = (0..<(seqLen * outDim)).map { Float(cos(Double($0) * 0.021)) * 0.1 }

      let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let cpuLogits = try cpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
      let gpuLogits = try gpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
      let packed = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
      let cpuTmpG = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpU = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpA = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpD = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuLogits.buffer)
        gpu.release(gpuLogits.buffer)
        gpu.release(packed)
        cpu.release(cpuTmpG.buffer)
        cpu.release(cpuTmpU.buffer)
        cpu.release(cpuTmpA.buffer)
        cpu.release(cpuTmpD.buffer)
      }

      try gpu.moeRouterTopKDevice(
        logits: gpuLogits, topK: topK, normalizeWeights: true, outPacked: packed)
      let cpuTopK = try cpu.moeRouterTopK(logits: cpuLogits, topK: topK, normalizeWeights: true)

      // 16B 整列（uvec4 LDG.E.128 CoopMat 経路）と非16B整列（byteOffset=4 で dp4a へ安全フォールバック）を両方検証
      let cases: [(QuantFormat, Int)] = [
        (.ggmlQ4K, 16),
        (.ggmlQ5K, 16),
        (.ggmlQ4K, 4),
      ]
      for (format, prefixPad) in cases {
        let guSlice = try TensorShape([interDim, inDim]).byteCount(quantFormat: format)
        let downSlice = try TensorShape([outDim, interDim]).byteCount(quantFormat: format)
        var gBytes = [UInt8](repeating: 0xAA, count: prefixPad)
        var uBytes = [UInt8](repeating: 0xBB, count: prefixPad)
        var dBytes = [UInt8](repeating: 0xCC, count: prefixPad)
        let blockBytes = format == .ggmlQ4K ? 144 : 176
        let dBits = Float16Bits(0.0035).bitPattern
        let dminBits = Float16Bits(0.0015).bitPattern
        for e in 0..<numExperts {
          let gStart = gBytes.count
          let uStart = uBytes.count
          let dStart = dBytes.count
          for idx in 0..<guSlice {
            gBytes.append(UInt8((((idx &* 31 &+ (e + 1) &* 13) & 0x0F) | 0x30)))
            uBytes.append(UInt8((((idx &* 19 &+ (e + 3) &* 17) & 0x0F) | 0x30)))
          }
          for idx in 0..<downSlice {
            dBytes.append(UInt8((((idx &* 23 &+ (e + 2) &* 11) & 0x0F) | 0x30)))
          }
          // スーパーブロック先頭 4B（d, dmin）を実モデル相当の FP16 スケールに設定し、
          // silu(gate) * up の中間活性化が FP16 飽和域（65504）へ溢れないようにする。
          for blk in stride(from: 0, to: guSlice, by: blockBytes) {
            let gs = gStart + blk
            gBytes[gs] = UInt8(dBits & 0xFF)
            gBytes[gs + 1] = UInt8(dBits >> 8)
            gBytes[gs + 2] = UInt8(dminBits & 0xFF)
            gBytes[gs + 3] = UInt8(dminBits >> 8)
            let us = uStart + blk
            uBytes[us] = UInt8(dBits & 0xFF)
            uBytes[us + 1] = UInt8(dBits >> 8)
            uBytes[us + 2] = UInt8(dminBits & 0xFF)
            uBytes[us + 3] = UInt8(dminBits >> 8)
          }
          for blk in stride(from: 0, to: downSlice, by: blockBytes) {
            let start = dStart + blk
            dBytes[start] = UInt8(dBits & 0xFF)
            dBytes[start + 1] = UInt8(dBits >> 8)
            dBytes[start + 2] = UInt8(dminBits & 0xFF)
            dBytes[start + 3] = UInt8(dminBits >> 8)
          }
        }

        let cpuGBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
        let cpuUBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
        let cpuDBuf = try cpu.allocate(bytes: dBytes.count, usage: .weights)
        let gpuGBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let gpuUBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        let gpuDBuf = try gpu.allocate(bytes: dBytes.count, usage: .weights)
        let gpuAccum = try gpu.uploadFloat32(initAccum, shape: TensorShape([seqLen, outDim]))
        defer {
          cpu.release(cpuGBuf)
          cpu.release(cpuUBuf)
          cpu.release(cpuDBuf)
          gpu.release(gpuGBuf)
          gpu.release(gpuUBuf)
          gpu.release(gpuDBuf)
          gpu.release(gpuAccum.buffer)
        }
        try gBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuGBuf, offset: 0)
          try gpu.upload($0, to: gpuGBuf, offset: 0)
        }
        try uBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuUBuf, offset: 0)
          try gpu.upload($0, to: gpuUBuf, offset: 0)
        }
        try dBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuDBuf, offset: 0)
          try gpu.upload($0, to: gpuDBuf, offset: 0)
        }

        let gMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gpuGBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
                byteOffset: prefixPad + e * guSlice)
            }))
        let uMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gpuUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
                byteOffset: prefixPad + e * guSlice)
            }))
        let dMat = try #require(
          ExpertMatrix(
            try (0..<numExperts).map { e in
              try MatrixWeightView(
                buffer: gpuDBuf, outFeatures: outDim, inFeatures: interDim, quantFormat: format,
                byteOffset: prefixPad + e * downSlice)
            }))

        try gpu.forwardIndirectMoERoutedPrefill(
          input: gpuX, gate: gMat, up: uMat, down: dMat, topkPacked: packed, topK: topK,
          accum: gpuAccum)

        let actualAccum = try gpu.downloadFloat32(gpuAccum)
        var expectedAccum = initAccum
        for t in 0..<seqLen {
          let tokX = try TensorView(
            buffer: cpuX.buffer, shape: TensorShape([1, inDim]), dtype: .float32,
            byteOffset: t * inDim * 4)
          for s in 0..<topK {
            let flatSlot = t * topK + s
            let eid = cpuTopK.indices[flatSlot]
            let w = cpuTopK.weights[flatSlot]
            let cg = try MatrixWeightView(
              buffer: cpuGBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
              byteOffset: prefixPad + eid * guSlice)
            let cu = try MatrixWeightView(
              buffer: cpuUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
              byteOffset: prefixPad + eid * guSlice)
            let cd = try MatrixWeightView(
              buffer: cpuDBuf, outFeatures: outDim, inFeatures: interDim, quantFormat: format,
              byteOffset: prefixPad + eid * downSlice)
            try cpu.linear(input: tokX, weight: cg, output: cpuTmpG)
            try cpu.linear(input: tokX, weight: cu, output: cpuTmpU)
            try cpu.siluMul(gate: cpuTmpG, up: cpuTmpU, output: cpuTmpA)
            try cpu.linear(input: cpuTmpA, weight: cd, output: cpuTmpD)
            let outVals = try cpu.downloadFloat32(cpuTmpD)
            for d in 0..<outDim {
              expectedAccum[t * outDim + d] += outVals[d] * w
            }
          }
        }
        let scale = max(Float(1.0), expectedAccum.map { abs($0) }.max() ?? 1.0)
        let relErr = maxAbsDiff(actualAccum, expectedAccum) / scale
        #expect(
          relErr < 1.5e-2,
          "\(format) pad=\(prefixPad) forwardIndirectMoERoutedPrefill relErr=\(relErr)"
        )
      }
    }

    @Test(
      "Phase 11-2: forwardStreamedMoEMiniBatch（疎な部分ルーティング・TILE_M=16/32・w=0 スキップ・非整列フォールバック）が CPU と一致する",
      .enabled(if: isKQuantVulkanEnabled())
    )
    func forwardStreamedMoEMiniBatchParityAndSparseSlots() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)
      let seqLen = 48
      let inDim = 256
      let interDim = 256
      let outDim = 256
      let localExperts = 4

      let xData: [Float] = (0..<(seqLen * inDim)).map { idx in
        Float(sin(Double(idx) * 0.041)) * 0.35 + Float(cos(Double(idx) * 0.017)) * 0.15
      }
      let initAccum = (0..<(seqLen * outDim)).map { Float(cos(Double($0) * 0.023)) * 0.12 }

      // 不均一かつ疎なミニバッチ割当:
      // - localE 0: 35 トークン（TILE_M=32 で 2 タイル分割）
      // - localE 1: 0 トークン（空 Expert スキップ）
      // - localE 2: 18 トークン（一部トークンは localE 0 と重複 -> maxK=2、他トークンは 0 または 1 個）
      // - localE 3: 1 トークン（単独端数タイル）
      var assignments: [[(token: Int, weight: Float)]] = [[], [], [], []]
      for t in 0..<35 {
        assignments[0].append((token: t, weight: 0.25 + Float(t % 5) * 0.05))
      }
      for t in 10..<28 {
        assignments[2].append((token: t, weight: 0.30 + Float(t % 3) * 0.04))
      }
      assignments[3].append((token: 40, weight: 0.45))

      let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
      let cpuTmpG = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpU = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpA = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
      let cpuTmpD = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuTmpG.buffer)
        cpu.release(cpuTmpU.buffer)
        cpu.release(cpuTmpA.buffer)
        cpu.release(cpuTmpD.buffer)
      }

      let cases: [(QuantFormat, Int, Bool)] = [
        (.ggmlQ4K, 16, gpu.supportsFastMoEStreaming),
        (.ggmlQ5K, 16, gpu.supportsFastMoEStreaming),
        (.ggmlIQ4XS, 16, gpu.supportsFastMoEStreaming),
        (.ggmlQ4K, 4, false),  // 非16B整列は false を返して安全に CPU へフォールバックすること
      ]
      for (format, prefixPad, expectHandled) in cases {
        let guSlice = try TensorShape([interDim, inDim]).byteCount(quantFormat: format)
        let downSlice = try TensorShape([outDim, interDim]).byteCount(quantFormat: format)
        let blockBytes: Int
        switch format {
        case .ggmlQ4K: blockBytes = 144
        case .ggmlQ5K: blockBytes = 176
        case .ggmlIQ4XS: blockBytes = 136
        default: blockBytes = 144
        }
        let dBits = Float16Bits(0.0035).bitPattern
        let dminBits = Float16Bits(0.0015).bitPattern

        var gSlices: [[UInt8]] = []
        var uSlices: [[UInt8]] = []
        var dSlices: [[UInt8]] = []
        for e in 0..<localExperts {
          var g = [UInt8](repeating: 0, count: guSlice)
          var u = [UInt8](repeating: 0, count: guSlice)
          var d = [UInt8](repeating: 0, count: downSlice)
          for idx in 0..<guSlice {
            g[idx] = UInt8((((idx &* 29 &+ (e + 1) &* 13) & 0x0F) | 0x30))
            u[idx] = UInt8((((idx &* 17 &+ (e + 3) &* 19) & 0x0F) | 0x30))
          }
          for idx in 0..<downSlice {
            d[idx] = UInt8((((idx &* 23 &+ (e + 2) &* 11) & 0x0F) | 0x30))
          }
          for blk in stride(from: 0, to: guSlice, by: blockBytes) {
            g[blk] = UInt8(dBits & 0xFF)
            g[blk + 1] = UInt8(dBits >> 8)
            u[blk] = UInt8(dBits & 0xFF)
            u[blk + 1] = UInt8(dBits >> 8)
            if format != .ggmlIQ4XS {
              g[blk + 2] = UInt8(dminBits & 0xFF)
              g[blk + 3] = UInt8(dminBits >> 8)
              u[blk + 2] = UInt8(dminBits & 0xFF)
              u[blk + 3] = UInt8(dminBits >> 8)
            }
          }
          for blk in stride(from: 0, to: downSlice, by: blockBytes) {
            d[blk] = UInt8(dBits & 0xFF)
            d[blk + 1] = UInt8(dBits >> 8)
            if format != .ggmlIQ4XS {
              d[blk + 2] = UInt8(dminBits & 0xFF)
              d[blk + 3] = UInt8(dminBits >> 8)
            }
          }
          gSlices.append(g)
          uSlices.append(u)
          dSlices.append(d)
        }

        let totalBytes = prefixPad + localExperts * (guSlice * 2 + downSlice)
        let gpuBuf = try gpu.allocate(bytes: totalBytes, usage: .storage)
        let cpuBuf = try cpu.allocate(bytes: totalBytes, usage: .weights)
        let gpuAccum = try gpu.uploadFloat32(initAccum, shape: TensorShape([seqLen, outDim]))
        defer {
          gpu.release(gpuBuf)
          cpu.release(cpuBuf)
          gpu.release(gpuAccum.buffer)
        }

        var packedAll = [UInt8](repeating: 0xAA, count: prefixPad)
        for s in gSlices { packedAll += s }
        for s in uSlices { packedAll += s }
        for s in dSlices { packedAll += s }
        try packedAll.withUnsafeBytes { raw in
          try cpu.upload(raw, to: cpuBuf, offset: 0)
          // 連続セグメント一括アップロード経路を同時に検証する。
          let segs: [UnsafeRawBufferPointer] = [
            UnsafeRawBufferPointer(rebasing: raw[0..<prefixPad]),
            UnsafeRawBufferPointer(rebasing: raw[prefixPad..<(prefixPad + localExperts * guSlice)]),
            UnsafeRawBufferPointer(
              rebasing: raw[
                (prefixPad + localExperts * guSlice)..<(prefixPad + localExperts * guSlice * 2)]),
            UnsafeRawBufferPointer(
              rebasing: raw[(prefixPad + localExperts * guSlice * 2)..<totalBytes]),
          ]
          try gpu.uploadContiguousSegments(segs, to: gpuBuf, offset: 0)
        }

        let upBase = prefixPad + localExperts * guSlice
        let downBase = upBase + localExperts * guSlice
        let gMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: gpuBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
              byteOffset: prefixPad),
            stride: guSlice,
            count: localExperts))
        let uMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: gpuBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
              byteOffset: upBase),
            stride: guSlice,
            count: localExperts))
        let dMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: gpuBuf, outFeatures: outDim, inFeatures: interDim, quantFormat: format,
              byteOffset: downBase),
            stride: downSlice,
            count: localExperts))

        let handled = try gpu.forwardStreamedMoEMiniBatch(
          input: gpuX,
          gate: gMat,
          up: uMat,
          down: dMat,
          assignmentsByLocalExpert: assignments,
          accum: gpuAccum
        )
        #expect(handled == expectHandled, "\(format) pad=\(prefixPad) handled=\(handled)")
        guard handled else { continue }

        let actualAccum = try gpu.downloadFloat32(gpuAccum)
        var expectedAccum = initAccum
        for (e, list) in assignments.enumerated() {
          let cg = try MatrixWeightView(
            buffer: cpuBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
            byteOffset: prefixPad + e * guSlice)
          let cu = try MatrixWeightView(
            buffer: cpuBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format,
            byteOffset: upBase + e * guSlice)
          let cd = try MatrixWeightView(
            buffer: cpuBuf, outFeatures: outDim, inFeatures: interDim, quantFormat: format,
            byteOffset: downBase + e * downSlice)
          for a in list {
            let tokX = try TensorView(
              buffer: cpuX.buffer, shape: TensorShape([1, inDim]), dtype: .float32,
              byteOffset: a.token * inDim * 4)
            try cpu.linear(input: tokX, weight: cg, output: cpuTmpG)
            try cpu.linear(input: tokX, weight: cu, output: cpuTmpU)
            try cpu.siluMul(gate: cpuTmpG, up: cpuTmpU, output: cpuTmpA)
            try cpu.linear(input: cpuTmpA, weight: cd, output: cpuTmpD)
            let outVals = try cpu.downloadFloat32(cpuTmpD)
            for d in 0..<outDim {
              expectedAccum[a.token * outDim + d] += outVals[d] * a.weight
            }
          }
        }
        let scale = max(Float(1.0), expectedAccum.map { abs($0) }.max() ?? 1.0)
        let relErr = maxAbsDiff(actualAccum, expectedAccum) / scale
        #expect(
          relErr < 1.5e-2,
          "\(format) pad=\(prefixPad) forwardStreamedMoEMiniBatch relErr=\(relErr)"
        )
      }
    }

    @Test(
      "Phase 11-4: MTP 検証バッチ (seq=2..4) forwardIndirectMoERoutedPrefill の dp4a_grouped_id tilesBuf 共有経路が CPU と一致する",
      .enabled(if: isKQuantVulkanEnabled())
    )
    func phase11_4MTPVerifyIndirectMoESharedTilesParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)
      let numExperts = 8
      let topK = 4
      let inDim = 256
      let interDim = 256
      let outDim = 256

      for seqLen in [2, 3, 4] {
        let xData = (0..<(seqLen * inDim)).map { idx in
          Float(sin(Double(idx) * 0.039)) * 0.45 + Float(cos(Double(idx) * 0.017)) * 0.2
        }
        var logitsData = [Float](repeating: -5.0, count: seqLen * numExperts)
        for t in 0..<seqLen {
          let chosen = [t % numExperts, (t + 1) % numExperts, 2, 5]
          for (rank, eid) in chosen.enumerated() {
            logitsData[t * numExperts + eid] = 4.0 - Float(rank) * 0.4
          }
        }
        let initAccum = (0..<(seqLen * outDim)).map { Float(cos(Double($0) * 0.02)) * 0.1 }

        let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
        let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([seqLen, inDim]))
        let cpuLogits = try cpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
        let gpuLogits = try gpu.uploadFloat32(logitsData, shape: TensorShape([seqLen, numExperts]))
        let packed = try gpu.allocate(bytes: seqLen * 8 * topK, usage: .storage)
        let cpuTmpG = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
        let cpuTmpU = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
        let cpuTmpA = try cpu.allocateTensor(shape: TensorShape([1, interDim]))
        let cpuTmpD = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
        defer {
          cpu.release(cpuX.buffer)
          gpu.release(gpuX.buffer)
          cpu.release(cpuLogits.buffer)
          gpu.release(gpuLogits.buffer)
          gpu.release(packed)
          cpu.release(cpuTmpG.buffer)
          cpu.release(cpuTmpU.buffer)
          cpu.release(cpuTmpA.buffer)
          cpu.release(cpuTmpD.buffer)
        }

        try gpu.moeRouterTopKDevice(
          logits: gpuLogits, topK: topK, normalizeWeights: true, outPacked: packed)
        let cpuTopK = try cpu.moeRouterTopK(logits: cpuLogits, topK: topK, normalizeWeights: true)

        for format in [QuantFormat.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlIQ4XS] {
          let guSlice = try TensorShape([interDim, inDim]).byteCount(quantFormat: format)
          let downSlice = try TensorShape([outDim, interDim]).byteCount(quantFormat: format)
          var gBytes = [UInt8]()
          var uBytes = [UInt8]()
          var dBytes = [UInt8]()
          gBytes.reserveCapacity(numExperts * guSlice)
          uBytes.reserveCapacity(numExperts * guSlice)
          dBytes.reserveCapacity(numExperts * downSlice)
          for e in 0..<numExperts {
            for idx in 0..<guSlice {
              gBytes.append(UInt8((((idx &* 29 &+ (e + 1) &* 17) & 0x0F) | 0x30)))
              uBytes.append(UInt8((((idx &* 43 &+ (e + 5) &* 13) & 0x0F) | 0x30)))
            }
            for idx in 0..<downSlice {
              dBytes.append(UInt8((((idx &* 37 &+ (e + 3) &* 19) & 0x0F) | 0x30)))
            }
          }
          let cpuGBuf = try cpu.allocate(bytes: gBytes.count, usage: .weights)
          let cpuUBuf = try cpu.allocate(bytes: uBytes.count, usage: .weights)
          let cpuDBuf = try cpu.allocate(bytes: dBytes.count, usage: .weights)
          let gpuGBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
          let gpuUBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
          let gpuDBuf = try gpu.allocate(bytes: dBytes.count, usage: .weights)
          let gpuAccum = try gpu.uploadFloat32(initAccum, shape: TensorShape([seqLen, outDim]))
          defer {
            cpu.release(cpuGBuf)
            cpu.release(cpuUBuf)
            cpu.release(cpuDBuf)
            gpu.release(gpuGBuf)
            gpu.release(gpuUBuf)
            gpu.release(gpuDBuf)
            gpu.release(gpuAccum.buffer)
          }
          try gBytes.withUnsafeBytes {
            try cpu.upload($0, to: cpuGBuf, offset: 0)
            try gpu.upload($0, to: gpuGBuf, offset: 0)
          }
          try uBytes.withUnsafeBytes {
            try cpu.upload($0, to: cpuUBuf, offset: 0)
            try gpu.upload($0, to: gpuUBuf, offset: 0)
          }
          try dBytes.withUnsafeBytes {
            try cpu.upload($0, to: cpuDBuf, offset: 0)
            try gpu.upload($0, to: gpuDBuf, offset: 0)
          }
          let gMat = try #require(
            ExpertMatrix(
              first: try MatrixWeightView(
                buffer: gpuGBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format),
              stride: guSlice, count: numExperts))
          let uMat = try #require(
            ExpertMatrix(
              first: try MatrixWeightView(
                buffer: gpuUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: format),
              stride: guSlice, count: numExperts))
          let dMat = try #require(
            ExpertMatrix(
              first: try MatrixWeightView(
                buffer: gpuDBuf, outFeatures: outDim, inFeatures: interDim, quantFormat: format),
              stride: downSlice, count: numExperts))

          try gpu.forwardIndirectMoERoutedPrefill(
            input: gpuX, gate: gMat, up: uMat, down: dMat,
            topkPacked: packed, topK: topK, accum: gpuAccum)

          let actualAccum = try gpu.downloadFloat32(gpuAccum)
          var expectedAccum = initAccum
          for t in 0..<seqLen {
            let tokX = try TensorView(
              buffer: cpuX.buffer, shape: TensorShape([1, inDim]), dtype: .float32,
              byteOffset: t * inDim * 4)
            for k in 0..<topK {
              let eid = cpuTopK.indices[t * topK + k]
              let weight = cpuTopK.weights[t * topK + k]
              let cg = try MatrixWeightView(
                buffer: cpuGBuf, outFeatures: interDim, inFeatures: inDim,
                quantFormat: format, byteOffset: eid * guSlice)
              let cu = try MatrixWeightView(
                buffer: cpuUBuf, outFeatures: interDim, inFeatures: inDim,
                quantFormat: format, byteOffset: eid * guSlice)
              let cd = try MatrixWeightView(
                buffer: cpuDBuf, outFeatures: outDim, inFeatures: interDim,
                quantFormat: format, byteOffset: eid * downSlice)
              try cpu.linear(input: tokX, weight: cg, output: cpuTmpG)
              try cpu.linear(input: tokX, weight: cu, output: cpuTmpU)
              try cpu.siluMul(gate: cpuTmpG, up: cpuTmpU, output: cpuTmpA)
              try cpu.linear(input: cpuTmpA, weight: cd, output: cpuTmpD)
              let outVals = try cpu.downloadFloat32(cpuTmpD)
              for d in 0..<outDim { expectedAccum[t * outDim + d] += outVals[d] * weight }
            }
          }
          let scale = max(Float(1.0), expectedAccum.map { abs($0) }.max() ?? 1.0)
          let relErr = maxAbsDiff(actualAccum, expectedAccum) / scale
          #expect(relErr < 1.5e-2, "\(format) seq=\(seqLen) relErr=\(relErr)")
        }
      }
    }
  #endif
}
