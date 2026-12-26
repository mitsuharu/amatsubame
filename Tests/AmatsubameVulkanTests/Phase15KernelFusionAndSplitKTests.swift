import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameVulkan
import AmatsubameWeights
import Foundation
import Testing

@Suite("Phase 15-5: Prefill/MTP Kernel Fusions, Mid-Context Split-K & Quantized Embedding Tests")
struct Phase15KernelFusionAndSplitKTests {
  private var shouldRunVulkan: Bool {
    ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
  }

  private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
    guard a.count == b.count else { return .infinity }
    var m: Float = 0
    for i in 0..<a.count {
      let d = abs(a[i] - b[i])
      if d > m { m = d }
    }
    return m
  }

  @Test(
    "EngramHostLoader.gatherRowsBatch parallel zero-alloc path matches single-row gather & rejects invalid rows"
  )
  func engramParallelBatchGatherMatchesSingleRow() throws {
    let headDim = 64
    let rowCount = 96
    var table = [Float](repeating: 0, count: rowCount * headDim)
    for i in 0..<table.count {
      table[i] = sin(Float(i) * 0.037) * 1.25
    }
    var q8Bytes: [UInt8] = []
    q8Bytes.reserveCapacity(rowCount * 68)
    for r in 0..<rowCount {
      let rowSlice = Array(table[(r * headDim)..<((r + 1) * headDim)])
      q8Bytes.append(contentsOf: try GGMLDequantizer.quantizeQ80(rowSlice))
    }

    let tmpDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame_p15_5_engram_\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let ggufURL = tmpDir.appendingPathComponent("engram.gguf")
    let entry = try GGUFWriteEntry(
      name: "per_layer_token_embd.weight",
      shape: try TensorShape([rowCount, headDim]),
      quantFormat: .ggmlQ80,
      data: Data(q8Bytes)
    )
    try GGUFWriter.write(
      entries: [entry],
      metadata: [("general.architecture", .string("qwen4exp"))],
      to: ggufURL
    )

    let store = try GGUFWeightStore(urls: [ggufURL])
    let loader = try EngramHostLoader(from: store, layerIndex: 1, headDim: headDim, splitParts: 1)

    // 160 行（>= 64 で CPUWorkerPool 並列経路を発動）の gatherRowsBatch と 1 行 gatherRow の完全一致を検証
    let rowIds = (0..<160).map { ($0 * 13 + 7) % rowCount }
    var batchOut = [Float](repeating: -999, count: rowIds.count * headDim)
    try loader.gatherRowsBatch(rowIds, into: &batchOut)

    var refOut = [Float](repeating: 0, count: rowIds.count * headDim)
    for (idx, r) in rowIds.enumerated() {
      try loader.gatherRow(rowId: r, into: &refOut, offset: idx * headDim)
    }
    #expect(batchOut == refOut)

    #expect(throws: WeightsError.self) {
      var bad = [Float](repeating: 0, count: headDim)
      try loader.gatherRowsBatch([rowCount], into: &bad)
    }
  }

  @Test(
    "sigmoidMul, splitLastDim(firstSiluScale:), and causalConv1DSiLUWithSnapshots match CPUBackend")
  func fusedPrimitivesMatchCPUBackend() throws {
    guard shouldRunVulkan else { return }
    let vk = try VulkanBackend()
    let cpu = CPUBackend()

    // 1. sigmoidMul: vec4 aligned (1024) + scalar unaligned (77)
    for count in [1024, 77] {
      let lhsVals = (0..<count).map { Float($0 % 29 - 14) * 0.17 }
      let gateVals = (0..<count).map { Float(($0 * 7) % 31 - 15) * 0.23 }
      let shape = try TensorShape([count])

      let vkA = try vk.uploadFloat32(lhsVals, shape: shape)
      let vkG = try vk.uploadFloat32(gateVals, shape: shape)
      let vkY = try vk.allocateTensor(shape: shape)
      defer {
        vk.release(vkA.buffer)
        vk.release(vkG.buffer)
        vk.release(vkY.buffer)
      }
      try vk.sigmoidMul(lhs: vkA, gate: vkG, output: vkY)

      let cpuA = try cpu.uploadFloat32(lhsVals, shape: shape)
      let cpuG = try cpu.uploadFloat32(gateVals, shape: shape)
      let cpuY = try cpu.allocateTensor(shape: shape)
      defer {
        cpu.release(cpuA.buffer)
        cpu.release(cpuG.buffer)
        cpu.release(cpuY.buffer)
      }
      try cpu.sigmoidMul(lhs: cpuA, gate: cpuG, output: cpuY)

      let diff = maxAbsDiff(try vk.downloadFloat32(vkY), try cpu.downloadFloat32(cpuY))
      #expect(diff < 1e-5, "sigmoidMul count=\(count) diff=\(diff)")
    }

    // 2. splitLastDim(firstSiluScale:): 64x4 vec4 path ([256, 260] -> 256 + 4) & scalar path ([7, 19] -> 13 + 6)
    for (rows, firstCols, secondCols, scale) in [
      (256, 256, 4, Float(0.25)), (5, 256, 4, Float(0.25)), (7, 13, 6, Float(0.5)),
    ] {
      let totalCols = firstCols + secondCols
      let srcVals = (0..<(rows * totalCols)).map { sin(Float($0) * 0.031) * 2.1 }
      let inShape = try TensorShape([rows, totalCols])
      let aShape = try TensorShape([rows, firstCols])
      let bShape = try TensorShape([rows, secondCols])

      let vkIn = try vk.uploadFloat32(srcVals, shape: inShape)
      let vkA = try vk.allocateTensor(shape: aShape)
      let vkB = try vk.allocateTensor(shape: bShape)
      defer {
        vk.release(vkIn.buffer)
        vk.release(vkA.buffer)
        vk.release(vkB.buffer)
      }
      try vk.splitLastDim(
        input: vkIn, firstCols: firstCols, firstSiluScale: scale, first: vkA, second: vkB)

      let cpuIn = try cpu.uploadFloat32(srcVals, shape: inShape)
      let cpuA = try cpu.allocateTensor(shape: aShape)
      let cpuB = try cpu.allocateTensor(shape: bShape)
      defer {
        cpu.release(cpuIn.buffer)
        cpu.release(cpuA.buffer)
        cpu.release(cpuB.buffer)
      }
      try cpu.splitLastDim(
        input: cpuIn, firstCols: firstCols, firstSiluScale: scale, first: cpuA, second: cpuB)

      #expect(maxAbsDiff(try vk.downloadFloat32(vkA), try cpu.downloadFloat32(cpuA)) < 1e-5)
      #expect(maxAbsDiff(try vk.downloadFloat32(vkB), try cpu.downloadFloat32(cpuB)) < 1e-6)
    }

    // 3. causalConv1DSiLUWithSnapshots: seqLen in [2, 3, 4], convDim = 320, kernelSize = 4 (histLen = 3)
    let convDim = 320
    let kernelSize = 4
    let histLen = 3
    let wVals = (0..<(convDim * kernelSize)).map { cos(Float($0) * 0.07) * 0.4 }
    let hInit = (0..<(convDim * histLen)).map { sin(Float($0) * 0.11) * 0.8 }
    let wShape = try TensorShape([convDim, kernelSize])
    let hShape = try TensorShape([convDim, histLen])

    for seqLen in [2, 3, 4] {
      let xVals = (0..<(seqLen * convDim)).map { sin(Float($0) * 0.05 + Float(seqLen)) * 1.3 }
      let xShape = try TensorShape([seqLen, convDim])

      let vkX = try vk.uploadFloat32(xVals, shape: xShape)
      let vkW = try vk.uploadFloat32(wVals, shape: wShape)
      let vkH = try vk.uploadFloat32(hInit, shape: hShape)
      let vkY = try vk.allocateTensor(shape: xShape)
      let vkSnaps = try (0..<(seqLen - 1)).map { _ in try vk.allocateTensor(shape: hShape) }
      defer {
        vk.release(vkX.buffer)
        vk.release(vkW.buffer)
        vk.release(vkH.buffer)
        vk.release(vkY.buffer)
        for s in vkSnaps { vk.release(s.buffer) }
      }
      try vk.causalConv1DSiLUWithSnapshots(
        input: vkX,
        weight: vkW,
        history: vkH,
        snapshotHistories: vkSnaps,
        kernelSize: kernelSize,
        updateHistory: true,
        output: vkY
      )

      let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
      let cpuW = try cpu.uploadFloat32(wVals, shape: wShape)
      let cpuH = try cpu.uploadFloat32(hInit, shape: hShape)
      let cpuY = try cpu.allocateTensor(shape: xShape)
      let cpuSnaps = try (0..<(seqLen - 1)).map { _ in try cpu.allocateTensor(shape: hShape) }
      defer {
        cpu.release(cpuX.buffer)
        cpu.release(cpuW.buffer)
        cpu.release(cpuH.buffer)
        cpu.release(cpuY.buffer)
        for s in cpuSnaps { cpu.release(s.buffer) }
      }
      try cpu.causalConv1DSiLUWithSnapshots(
        input: cpuX,
        weight: cpuW,
        history: cpuH,
        snapshotHistories: cpuSnaps,
        kernelSize: kernelSize,
        updateHistory: true,
        output: cpuY
      )

      #expect(maxAbsDiff(try vk.downloadFloat32(vkY), try cpu.downloadFloat32(cpuY)) < 1e-5)
      #expect(maxAbsDiff(try vk.downloadFloat32(vkH), try cpu.downloadFloat32(cpuH)) < 1e-6)
      for sIdx in 0..<(seqLen - 1) {
        #expect(
          maxAbsDiff(try vk.downloadFloat32(vkSnaps[sIdx]), try cpu.downloadFloat32(cpuSnaps[sIdx]))
            < 1e-6
        )
      }
    }
  }

  @Test("Mid-context Decode Split-K (d=128, 256, 319) matches CPUBackend for F32, F16, and Q8_0 KV")
  func midContextSplitKMatchesCPUBackend() throws {
    guard shouldRunVulkan else { return }
    let vk = try VulkanBackend()
    let cpu = CPUBackend()

    let numQHeads = 16
    let numKVHeads = 2
    let headDim = 256
    let scale: Float = 1.0 / sqrt(Float(headDim))
    let qShape = try TensorShape([1, numQHeads, headDim])
    let qVals = (0..<(numQHeads * headDim)).map { sin(Float($0) * 0.023) * 0.5 }

    for kvLen in [128, 256, 319] {
      let kvElemCount = kvLen * numKVHeads * headDim
      let kVals = (0..<kvElemCount).map { cos(Float($0) * 0.017) * 0.45 }
      let vVals = (0..<kvElemCount).map { sin(Float($0) * 0.019 + 0.3) * 0.55 }
      let kvShape = try TensorShape([kvLen, numKVHeads, headDim])

      // CPU 参照出力
      let cpuQ = try cpu.uploadFloat32(qVals, shape: qShape)
      let cpuK = try cpu.uploadFloat32(kVals, shape: kvShape)
      let cpuV = try cpu.uploadFloat32(vVals, shape: kvShape)
      let cpuOut = try cpu.allocateTensor(shape: qShape)
      defer {
        cpu.release(cpuQ.buffer)
        cpu.release(cpuK.buffer)
        cpu.release(cpuV.buffer)
        cpu.release(cpuOut.buffer)
      }
      try cpu.causalGQAAttention(
        q: cpuQ, k: cpuK, v: cpuV, pastLen: kvLen - 1, scale: scale, output: cpuOut
      )
      let ref = try cpu.downloadFloat32(cpuOut)

      // (a0) FP32 KV (non-GQA8 Split-K)
      let vkQ = try vk.uploadFloat32(qVals, shape: qShape)
      let vkKF32 = try vk.uploadFloat32(kVals, shape: kvShape)
      let vkVF32 = try vk.uploadFloat32(vVals, shape: kvShape)
      let vkOutF32 = try vk.allocateTensor(shape: qShape)
      defer {
        vk.release(vkQ.buffer)
        vk.release(vkKF32.buffer)
        vk.release(vkVF32.buffer)
        vk.release(vkOutF32.buffer)
      }
      try vk.causalGQAAttention(
        q: vkQ, k: vkKF32, v: vkVF32, pastLen: kvLen - 1, scale: scale, output: vkOutF32
      )
      let diffF32 = maxAbsDiff(try vk.downloadFloat32(vkOutF32), ref)
      #expect(diffF32 < 1e-4, "FP32 Split-K kvLen=\(kvLen) diff=\(diffF32)")

      // (a) FP16 KV (GQA-8 Split-K)
      let kF16 = kVals.map { Float16Bits($0).bitPattern }
      let vF16 = vVals.map { Float16Bits($0).bitPattern }
      let vkKF16Buf = try vk.allocate(bytes: kF16.count * 2, usage: .state)
      let vkVF16Buf = try vk.allocate(bytes: vF16.count * 2, usage: .state)
      let vkOutF16 = try vk.allocateTensor(shape: qShape)
      defer {
        vk.release(vkKF16Buf)
        vk.release(vkVF16Buf)
        vk.release(vkOutF16.buffer)
      }
      try kF16.withUnsafeBytes { try vk.upload($0, to: vkKF16Buf, offset: 0) }
      try vF16.withUnsafeBytes { try vk.upload($0, to: vkVF16Buf, offset: 0) }
      let vkKF16View = try TensorView(buffer: vkKF16Buf, shape: kvShape, dtype: .float16)
      let vkVF16View = try TensorView(buffer: vkVF16Buf, shape: kvShape, dtype: .float16)
      try vk.causalGQAAttention(
        q: vkQ, k: vkKF16View, v: vkVF16View, pastLen: kvLen - 1, scale: scale, output: vkOutF16
      )
      let diffF16 = maxAbsDiff(try vk.downloadFloat32(vkOutF16), ref)
      #expect(diffF16 < 1.5e-3, "FP16 Split-K kvLen=\(kvLen) diff=\(diffF16)")

      // (b) Q8_0 KV (GQA-8 Q8 Split-K)
      let kQ8 = Q8KVBlockLayout.quantizeHeadRows(kVals, headDim: headDim)
      let vQ8 = Q8KVBlockLayout.quantizeHeadRows(vVals, headDim: headDim)
      let vkKQ8Buf = try vk.allocate(bytes: kQ8.count * MemoryLayout<UInt32>.stride, usage: .state)
      let vkVQ8Buf = try vk.allocate(bytes: vQ8.count * MemoryLayout<UInt32>.stride, usage: .state)
      let vkOutQ8 = try vk.allocateTensor(shape: qShape)
      defer {
        vk.release(vkKQ8Buf)
        vk.release(vkVQ8Buf)
        vk.release(vkOutQ8.buffer)
      }
      try kQ8.withUnsafeBytes { try vk.upload($0, to: vkKQ8Buf, offset: 0) }
      try vQ8.withUnsafeBytes { try vk.upload($0, to: vkVQ8Buf, offset: 0) }
      let vkKQ8View = try TensorView(buffer: vkKQ8Buf, shape: kvShape, dtype: .int8)
      let vkVQ8View = try TensorView(buffer: vkVQ8Buf, shape: kvShape, dtype: .int8)
      try vk.causalGQAAttention(
        q: vkQ, k: vkKQ8View, v: vkVQ8View, pastLen: kvLen - 1, scale: scale, output: vkOutQ8
      )
      let diffQ8 = maxAbsDiff(try vk.downloadFloat32(vkOutQ8), ref)
      #expect(diffQ8 < 8e-3, "Q8_0 Split-K kvLen=\(kvLen) diff=\(diffQ8)")
    }
  }

  @Test(
    "GPU quantizedEmbeddingLookup matches GGMLDequantizer across Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS"
  )
  func quantizedEmbeddingLookupMatchesDequantizer() throws {
    guard shouldRunVulkan else { return }
    let vk = try VulkanBackend()

    let vocabSize = 6
    let dim = 512
    let queryIds = [4, 0, 5, 2, 1]
    let outShape = try TensorShape([queryIds.count, dim])

    func buildSyntheticQuantBytes(format: QuantFormat) throws -> [UInt8] {
      let rowBytes = try format.byteCount(forElementCount: dim)
      var all = [UInt8](repeating: 0, count: vocabSize * rowBytes)
      for r in 0..<vocabSize {
        let base = r * rowBytes
        switch format {
        case .ggmlQ80:
          let rowFloats = (0..<dim).map { sin(Float(r * 97 + $0) * 0.05) * 1.4 }
          let encoded = try GGMLDequantizer.quantizeQ80(rowFloats)
          for i in 0..<rowBytes { all[base + i] = encoded[i] }
        case .ggmlIQ4NL:
          let rowFloats = (0..<dim).map { cos(Float(r * 83 + $0) * 0.04) * 1.2 }
          let encoded = try GGMLDequantizer.quantizeIQ4NL(rowFloats)
          for i in 0..<rowBytes { all[base + i] = encoded[i] }
        case .ggmlQ4K, .ggmlQ5K:
          let sbBytes = (format == .ggmlQ4K) ? 144 : 176
          for sb in 0..<(dim / 256) {
            let bOff = base + sb * sbBytes
            // FP16 d (~0.015), dmin (~0.008)
            all[bOff + 0] = UInt8(0x30 + r)
            all[bOff + 1] = 0x24
            all[bOff + 2] = UInt8(0x10 + sb)
            all[bOff + 3] = 0x20
            for i in 4..<sbBytes {
              all[bOff + i] = UInt8((r * 37 + sb * 53 + i * 19) & 0xFF)
            }
          }
        case .ggmlQ6K:
          for sb in 0..<(dim / 256) {
            let bOff = base + sb * 210
            for i in 0..<192 {
              all[bOff + i] = UInt8((r * 29 + sb * 41 + i * 17) & 0xFF)
            }
            for i in 192..<208 {
              all[bOff + i] = UInt8(bitPattern: Int8(((r * 7 + i * 5) % 15) - 7))
            }
            all[bOff + 208] = UInt8(0x20 + r)
            all[bOff + 209] = 0x24
          }
        case .ggmlIQ4XS:
          for sb in 0..<(dim / 256) {
            let bOff = base + sb * 136
            all[bOff + 0] = UInt8(0x18 + r)
            all[bOff + 1] = 0x22
            all[bOff + 2] = UInt8((r * 43 + sb * 11) & 0xFF)
            all[bOff + 3] = UInt8((r * 19 + sb * 23) & 0xFF)
            for i in 4..<136 {
              all[bOff + i] = UInt8((r * 31 + sb * 61 + i * 13) & 0xFF)
            }
          }
        default:
          break
        }
      }
      return all
    }

    let formats: [QuantFormat] = [
      .ggmlQ80, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlIQ4NL, .ggmlIQ4XS,
    ]

    for fmt in formats {
      let rowBytes = try fmt.byteCount(forElementCount: dim)
      let rawBytes = try buildSyntheticQuantBytes(format: fmt)
      let buf = try vk.allocate(bytes: rawBytes.count, usage: .weights)
      defer { vk.release(buf) }
      try rawBytes.withUnsafeBytes { try vk.upload($0, to: buf, offset: 0) }
      let table = try MatrixWeightView(
        buffer: buf,
        outFeatures: vocabSize,
        inFeatures: dim,
        quantFormat: fmt
      )

      let outView = try vk.allocateTensor(shape: outShape)
      defer { vk.release(outView.buffer) }
      try vk.quantizedEmbeddingLookup(table: table, tokenIds: queryIds, output: outView)
      let gpuVals = try vk.downloadFloat32(outView)

      var refVals = [Float](repeating: 0, count: queryIds.count * dim)
      try rawBytes.withUnsafeBytes { raw in
        for (idx, tok) in queryIds.enumerated() {
          let start = tok * rowBytes
          let slice = UnsafeRawBufferPointer(rebasing: raw[start..<(start + rowBytes)])
          let row = try GGMLDequantizer.dequantizeRow(bytes: slice, elementCount: dim, format: fmt)
          for d in 0..<dim {
            refVals[idx * dim + d] = row[d]
          }
        }
      }

      let diff = maxAbsDiff(gpuVals, refVals)
      #expect(diff < 1e-5, "quantizedEmbeddingLookup format=\(fmt.displayName) diff=\(diff)")
    }
  }
}
