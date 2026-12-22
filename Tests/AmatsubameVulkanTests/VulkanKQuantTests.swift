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
}
