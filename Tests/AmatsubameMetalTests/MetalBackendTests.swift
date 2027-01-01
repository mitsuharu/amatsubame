import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@testable import AmatsubameMetal

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

private var shouldRunMetalTests: Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_METAL_TESTS"] == "1"
    && MetalDevice.isSupportedPlatform
    && MetalDevice.isAvailable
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

@Suite("Metal Backend Core, Quantization, Attention, Sampling, Vision & Tiny Qwen4 Parity Tests")
struct MetalBackendTests {
  @Test("MetalDevice platform flag and telemetry API behave cleanly on every OS")
  func platformMetadataCheck() {
    #if os(macOS)
      #expect(MetalDevice.isSupportedPlatform == true)
    #else
      #expect(MetalDevice.isSupportedPlatform == false)
      #expect(MetalTelemetry.enumerateDevices().isEmpty)
    #endif
  }

  #if os(macOS) && canImport(Metal)
    @Test(
      "MetalPipelineCache resolves Shaders from macOS .app Contents/Resources without Bundle.module"
    )
    func appBundleShaderResolution() throws {
      let fm = FileManager.default
      let tmpRoot = fm.temporaryDirectory.appendingPathComponent(
        "amatsubame-metal-shader-locator-\(UUID().uuidString)", isDirectory: true)
      try fm.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
      defer { try? fm.removeItem(at: tmpRoot) }

      // 1. macOS .app 構造 (Contents/Resources/amatsubame_AmatsubameMetal.bundle/Shaders)
      let appResources =
        tmpRoot
        .appendingPathComponent("Amatsubame.app", isDirectory: true)
        .appendingPathComponent("Contents", isDirectory: true)
        .appendingPathComponent("Resources", isDirectory: true)
      let appShaders =
        appResources
        .appendingPathComponent("amatsubame_AmatsubameMetal.bundle", isDirectory: true)
        .appendingPathComponent("Shaders", isDirectory: true)
      try fm.createDirectory(at: appShaders, withIntermediateDirectories: true)
      try Data("// metal_common\n".utf8).write(
        to: appShaders.appendingPathComponent("metal_common.h"))

      let resolvedApp = MetalPipelineCache.resolveShaderDirectoryURL(
        searchRoots: [appResources], allowModuleBundleFallback: false)
      #expect(resolvedApp?.standardizedFileURL == appShaders.standardizedFileURL)

      // 2. metal_common.h を持たない別 Shaders/（例: Vulkan GLSL 用）を誤検出しないこと
      let dummyRoot = tmpRoot.appendingPathComponent("DummyRoot", isDirectory: true)
      let dummyShaders = dummyRoot.appendingPathComponent("Shaders", isDirectory: true)
      try fm.createDirectory(at: dummyShaders, withIntermediateDirectories: true)
      try Data("// glsl\n".utf8).write(to: dummyShaders.appendingPathComponent("linear.comp"))

      let resolvedDummy = MetalPipelineCache.resolveShaderDirectoryURL(
        searchRoots: [dummyRoot], allowModuleBundleFallback: false)
      #expect(resolvedDummy == nil)

      // 3. 候補が複数ある場合、誤った Shaders/ を飛ばして本物の .bundle/Shaders を解決すること
      let resolvedSecond = MetalPipelineCache.resolveShaderDirectoryURL(
        searchRoots: [dummyRoot, appResources], allowModuleBundleFallback: false)
      #expect(resolvedSecond?.standardizedFileURL == appShaders.standardizedFileURL)
    }
  #endif

  @Test("Metal core primitives (RMSNorm, Softmax, SiLU-Mul, RoPE, HC Inject+RMSNorm) match CPU")
  func corePrimitivesParity() throws {
    guard shouldRunMetalTests else { return }
    let cpu = CPUBackend()
    let gpu = try MetalBackend()
    #expect(gpu.capabilities.vramBytes > 0)
    #expect(gpu.capabilities.subgroupSize == 32)

    // 1. RMSNorm (Qwen4 1+w, grouped)
    let rows = 3
    let cols = 64
    let xData: [Float] = (0..<(rows * cols)).map { Float(sin(Double($0) * 0.13)) * 1.2 }
    let wData: [Float] = (0..<cols).map { Float(cos(Double($0) * 0.09)) * 0.3 }
    let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([rows, cols]))
    let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([rows, cols]))
    let cpuW = try cpu.uploadFloat32(wData, shape: TensorShape([cols]))
    let gpuW = try gpu.uploadFloat32(wData, shape: TensorShape([cols]))
    let cpuY = try cpu.allocateTensor(shape: TensorShape([rows, cols]))
    let gpuY = try gpu.allocateTensor(shape: TensorShape([rows, cols]))
    defer {
      cpu.release(cpuX.buffer)
      gpu.release(gpuX.buffer)
      cpu.release(cpuW.buffer)
      gpu.release(gpuW.buffer)
      cpu.release(cpuY.buffer)
      gpu.release(gpuY.buffer)
    }
    try cpu.rmsNorm(
      input: cpuX, weight: cpuW, eps: 1e-6, weightOffset: 1.0, groupSize: 32, output: cpuY)
    try gpu.rmsNorm(
      input: gpuX, weight: gpuW, eps: 1e-6, weightOffset: 1.0, groupSize: 32, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-4)

    // 2. Softmax
    try cpu.softmax(input: cpuX, output: cpuY)
    try gpu.softmax(input: gpuX, output: gpuY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY), try gpu.downloadFloat32(gpuY)) < 1e-5)

    // 3. SiLU-Mul
    let cpuY2 = try cpu.allocateTensor(shape: TensorShape([rows, cols]))
    let gpuY2 = try gpu.allocateTensor(shape: TensorShape([rows, cols]))
    defer {
      cpu.release(cpuY2.buffer)
      gpu.release(gpuY2.buffer)
    }
    try cpu.siluMul(gate: cpuX, up: cpuY, output: cpuY2)
    try gpu.siluMul(gate: gpuX, up: gpuY, output: gpuY2)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuY2), try gpu.downloadFloat32(gpuY2)) < 1e-5)

    // 4. Partial RoPE [seq=3, heads=4, headDim=32, rotary=16]
    let rShape = try TensorShape([3, 4, 32])
    let rData: [Float] = (0..<rShape.elementCount).map { Float(sin(Double($0) * 0.07)) }
    let cpuRX = try cpu.uploadFloat32(rData, shape: rShape)
    let gpuRX = try gpu.uploadFloat32(rData, shape: rShape)
    let cpuRY = try cpu.allocateTensor(shape: rShape)
    let gpuRY = try gpu.allocateTensor(shape: rShape)
    defer {
      cpu.release(cpuRX.buffer)
      gpu.release(gpuRX.buffer)
      cpu.release(cpuRY.buffer)
      gpu.release(gpuRY.buffer)
    }
    try cpu.applyPartialRoPE(
      tensor: cpuRX, positions: [5, 6, 7], rotaryDim: 16, ropeTheta: 10_000_000, output: cpuRY)
    try gpu.applyPartialRoPE(
      tensor: gpuRX, positions: [5, 6, 7], rotaryDim: 16, ropeTheta: 10_000_000, output: gpuRY)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuRY), try gpu.downloadFloat32(gpuRY)) < 1e-4)

    // 5. In-place HyperConnection Inject + per-stream RMSNorm
    // (+ F16->F16 copyTensorSlice KV resize check)
    let kvElemCount = 2 * 64
    let kvSrcData: [Float] = (0..<kvElemCount).map { Float(sin(Double($0) * 0.17)) }
    let gpuKvF32 = try gpu.uploadFloat32(kvSrcData, shape: TensorShape([2, 64]))
    let gpuKvF16A = try gpu.allocate(bytes: kvElemCount * 2, usage: .storage)
    let gpuKvF16B = try gpu.allocate(bytes: kvElemCount * 2, usage: .storage)
    defer {
      gpu.release(gpuKvF32.buffer)
      gpu.release(gpuKvF16A)
      gpu.release(gpuKvF16B)
    }
    try gpu.copyTensorSlice(
      srcK: gpuKvF32, srcV: nil, dstK: gpuKvF16A, dstV: nil, dstElementOffset: 0, dstDType: .float16
    )
    let f16ViewA = try TensorView(
      buffer: gpuKvF16A, shape: TensorShape([2, 64]), dtype: .float16)
    try gpu.copyTensorSlice(
      srcK: f16ViewA, srcV: nil, dstK: gpuKvF16B, dstV: nil, dstElementOffset: 0, dstDType: .float16
    )
    var f16BytesA = [UInt8](repeating: 0, count: kvElemCount * 2)
    var f16BytesB = [UInt8](repeating: 0, count: kvElemCount * 2)
    try f16BytesA.withUnsafeMutableBytes { try gpu.download(from: gpuKvF16A, offset: 0, into: $0) }
    try f16BytesB.withUnsafeMutableBytes { try gpu.download(from: gpuKvF16B, offset: 0, into: $0) }
    #expect(f16BytesA == f16BytesB)
    let hcCount = 4
    let hidden = 32
    let hcWidth = hcCount * hidden
    let resData: [Float] = (0..<(rows * hcWidth)).map { Float(sin(Double($0) * 0.05)) }
    let blkData: [Float] = (0..<(rows * hidden)).map { Float(cos(Double($0) * 0.11)) * 0.7 }
    let injData: [Float] = (0..<(rows * hcCount)).map { Float(sin(Double($0) * 0.23)) * 0.8 }
    let nwData: [Float] = (0..<hcWidth).map { Float(cos(Double($0) * 0.06)) * 0.2 }

    let cpuRes = try cpu.uploadFloat32(resData, shape: TensorShape([rows, hcWidth]))
    let gpuRes = try gpu.uploadFloat32(resData, shape: TensorShape([rows, hcWidth]))
    let cpuBlk = try cpu.uploadFloat32(blkData, shape: TensorShape([rows, hidden]))
    let gpuBlk = try gpu.uploadFloat32(blkData, shape: TensorShape([rows, hidden]))
    let cpuInj = try cpu.uploadFloat32(injData, shape: TensorShape([rows, hcCount]))
    let gpuInj = try gpu.uploadFloat32(injData, shape: TensorShape([rows, hcCount]))
    let cpuNW = try cpu.uploadFloat32(nwData, shape: TensorShape([hcWidth]))
    let gpuNW = try gpu.uploadFloat32(nwData, shape: TensorShape([hcWidth]))
    let cpuNorm = try cpu.allocateTensor(shape: TensorShape([rows, hcWidth]))
    let gpuNorm = try gpu.allocateTensor(shape: TensorShape([rows, hcWidth]))
    defer {
      cpu.release(cpuRes.buffer)
      gpu.release(gpuRes.buffer)
      cpu.release(cpuBlk.buffer)
      gpu.release(gpuBlk.buffer)
      cpu.release(cpuInj.buffer)
      gpu.release(gpuInj.buffer)
      cpu.release(cpuNW.buffer)
      gpu.release(gpuNW.buffer)
      cpu.release(cpuNorm.buffer)
      gpu.release(gpuNorm.buffer)
    }
    try cpu.hyperConnectionStreamInjectAndRMSNorm(
      residual: cpuRes, blockOutput: cpuBlk, injectionWeights: cpuInj,
      preScale: 0.25, postScale: 2.0, normWeight: cpuNW, eps: 1e-6, weightOffset: 1.0,
      outResidual: cpuRes, outNormed: cpuNorm)
    try gpu.hyperConnectionStreamInjectAndRMSNorm(
      residual: gpuRes, blockOutput: gpuBlk, injectionWeights: gpuInj,
      preScale: 0.25, postScale: 2.0, normWeight: gpuNW, eps: 1e-6, weightOffset: 1.0,
      outResidual: gpuRes, outNormed: gpuNorm)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuRes), try gpu.downloadFloat32(gpuRes)) < 1e-4)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuNorm), try gpu.downloadFloat32(gpuNorm)) < 1e-4)
  }

  @Test("Metal Linear matches CPUBackend across F32, BF16, F16, Q8_0, K-Quants, and IQ formats")
  func quantizedLinearParity() throws {
    guard shouldRunMetalTests else { return }
    let cpu = CPUBackend()
    let gpu = try MetalBackend()
    let inF = 256
    let outF = 70
    let testRowCounts = [1, 5, 35]

    let formats: [QuantFormat] = [
      .none(.float32), .none(.float16), .none(.bfloat16),
      .ggmlQ80, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ2K, .ggmlQ3K,
      .ggmlIQ4NL, .ggmlIQ4XS,
      .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlMXFP4, .ggmlNVFP4,
    ]

    for fmt in formats {
      let totalBytes = try TensorShape([outF, inF]).byteCount(quantFormat: fmt)
      var rawBytes = [UInt8](repeating: 0, count: totalBytes)
      if case .none(.float32) = fmt {
        let floats: [Float] = (0..<(outF * inF)).map { Float(cos(Double($0) * 0.017)) * 0.4 }
        rawBytes = floats.withUnsafeBytes { Array($0) }
      } else if case .none(.float16) = fmt {
        for i in 0..<(outF * inF) {
          let bits = Float16Bits(Float(cos(Double(i) * 0.017)) * 0.4).bitPattern
          rawBytes[i * 2] = UInt8(bits & 0xFF)
          rawBytes[i * 2 + 1] = UInt8(bits >> 8)
        }
      } else if case .none(.bfloat16) = fmt {
        for i in 0..<(outF * inF) {
          let bits = BFloat16Bits(Float(cos(Double(i) * 0.017)) * 0.4).bitPattern
          rawBytes[i * 2] = UInt8(bits & 0xFF)
          rawBytes[i * 2 + 1] = UInt8(bits >> 8)
        }
      } else {
        let blkBytes = fmt.bytesPerBlock
        let blocksPerRow = inF / fmt.elementsPerBlock
        let totalBlocks = outF * blocksPerRow
        for b in 0..<totalBlocks {
          let base = b * blkBytes
          for j in 0..<blkBytes {
            rawBytes[base + j] = UInt8((b * 37 + j * 13 + 7) & 0xFF)
          }
          func setF16(_ off: Int, _ val: UInt16 = 0x3400) {
            rawBytes[base + off] = UInt8(val & 0xFF)
            rawBytes[base + off + 1] = UInt8(val >> 8)
          }
          switch fmt {
          case .ggmlQ80, .ggmlIQ4NL, .ggmlIQ4XS, .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S,
            .ggmlIQ3XXS, .ggmlIQ3S:
            setF16(0, 0x2C00)
          case .ggmlQ4K, .ggmlQ5K:
            setF16(0, 0x2C00)
            setF16(2, 0x2800)
          case .ggmlQ6K:
            setF16(208, 0x2C00)
          case .ggmlQ2K:
            setF16(80, 0x2C00)
            setF16(82, 0x2800)
          case .ggmlQ3K:
            setF16(108, 0x2C00)
          case .ggmlMXFP4:
            rawBytes[base] = 124
          case .ggmlNVFP4:
            for sb in 0..<4 { rawBytes[base + sb] = 0x38 }
          default:
            break
          }
        }
      }

      let cpuWBuf = try cpu.allocate(bytes: totalBytes, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: totalBytes, usage: .weights)
      defer {
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
      }
      try rawBytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }
      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt)
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt)
      for rows in testRowCounts {
        let xData: [Float] = (0..<(rows * inF)).map { Float(sin(Double($0) * 0.031)) * 0.5 }
        let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([rows, inF]))
        let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([rows, inF]))
        let cpuY = try cpu.allocateTensor(shape: TensorShape([rows, outF]))
        let gpuY = try gpu.allocateTensor(shape: TensorShape([rows, outF]))
        defer {
          cpu.release(cpuX.buffer)
          gpu.release(gpuX.buffer)
          cpu.release(cpuY.buffer)
          gpu.release(gpuY.buffer)
        }
        try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
        try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
        let cpuOut = try cpu.downloadFloat32(cpuY)
        let gpuOut = try gpu.downloadFloat32(gpuY)
        let diff = maxAbsDiff(cpuOut, gpuOut)
        let maxMag = max(Float(1.0), cpuOut.map { abs($0) }.max() ?? 1.0)
        let relDiff = diff / maxMag
        let tol: Float = (rows >= 8) ? 2e-3 : 1e-3
        #expect(
          relDiff < tol,
          "Format \(fmt.displayName) rows=\(rows) absDiff=\(diff) relDiff=\(relDiff) exceeded tolerance"
        )
      }
    }
  }

  @Test("Metal Split-K GQA Attention and Sparse Lightning Indexer Attention match reference")
  func attentionSplitKAndSparseParity() throws {
    guard shouldRunMetalTests else { return }
    let cpu = CPUBackend()
    let gpu = try MetalBackend()

    let seqLen = 2
    let kvLen = 192
    let pastLen = kvLen - seqLen
    let numQHeads = 8
    let numKVHeads = 2
    let headDim = 64
    let scale = 1.0 / sqrtf(Float(headDim))

    let qData: [Float] = (0..<(seqLen * numQHeads * headDim)).map {
      Float(sin(Double($0) * 0.043)) * 0.5
    }
    let kData: [Float] = (0..<(kvLen * numKVHeads * headDim)).map {
      Float(cos(Double($0) * 0.029)) * 0.5
    }
    let vData: [Float] = (0..<(kvLen * numKVHeads * headDim)).map {
      Float(sin(Double($0) * 0.019 + 0.3)) * 0.5
    }

    let qShape = try TensorShape([seqLen, numQHeads, headDim])
    let kvShape = try TensorShape([kvLen, numKVHeads, headDim])
    let cpuQ = try cpu.uploadFloat32(qData, shape: qShape)
    let gpuQ = try gpu.uploadFloat32(qData, shape: qShape)
    let cpuK = try cpu.uploadFloat32(kData, shape: kvShape)
    let gpuK = try gpu.uploadFloat32(kData, shape: kvShape)
    let cpuV = try cpu.uploadFloat32(vData, shape: kvShape)
    let gpuV = try gpu.uploadFloat32(vData, shape: kvShape)
    let cpuOut = try cpu.allocateTensor(shape: qShape)
    let gpuOut = try gpu.allocateTensor(shape: qShape)
    defer {
      cpu.release(cpuQ.buffer)
      gpu.release(gpuQ.buffer)
      cpu.release(cpuK.buffer)
      gpu.release(gpuK.buffer)
      cpu.release(cpuV.buffer)
      gpu.release(gpuV.buffer)
      cpu.release(cpuOut.buffer)
      gpu.release(gpuOut.buffer)
    }

    // 1. Dense Split-K Attention (seqLen <= 4 && kvLen >= 128)
    try cpu.causalGQAAttention(
      q: cpuQ, k: cpuK, v: cpuV, pastLen: pastLen, scale: scale, output: cpuOut)
    try gpu.causalGQAAttention(
      q: gpuQ, k: gpuK, v: gpuV, pastLen: pastLen, scale: scale, output: gpuOut)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuOut), try gpu.downloadFloat32(gpuOut)) < 1e-4)

    // 2. Sparse Lightning Indexer pooling + sparse GQA (budget < kvLen)
    let compressRatio = 4
    let numGroups = kvLen / compressRatio
    let idxQHeads = 4
    let idxKVHeads = 1
    let idxHeadDim = 32
    let idxQData: [Float] = (0..<(seqLen * idxQHeads * idxHeadDim)).map {
      Float(sin(Double($0) * 0.07))
    }
    let idxRawKData: [Float] = (0..<(kvLen * idxKVHeads * idxHeadDim)).map {
      Float(cos(Double($0) * 0.05))
    }
    let gpuIdxQ = try gpu.uploadFloat32(
      idxQData, shape: TensorShape([seqLen, idxQHeads, idxHeadDim]))
    let gpuIdxRawK = try gpu.uploadFloat32(
      idxRawKData, shape: TensorShape([kvLen, idxKVHeads, idxHeadDim]))
    let gpuIdxGrpK = try gpu.allocateTensor(
      shape: TensorShape([numGroups, idxKVHeads, idxHeadDim]))
    let gpuSparseOut = try gpu.allocateTensor(shape: qShape)
    defer {
      gpu.release(gpuIdxQ.buffer)
      gpu.release(gpuIdxRawK.buffer)
      gpu.release(gpuIdxGrpK.buffer)
      gpu.release(gpuSparseOut.buffer)
    }

    let anyGPU: any ComputeBackend = gpu
    guard let sparse = anyGPU as? any DeviceSparseAttentionBackend else {
      Issue.record("MetalBackend must conform to DeviceSparseAttentionBackend on macOS")
      return
    }
    try sparse.poolIndexerKeyGroups(
      rawKeys: gpuIdxRawK.buffer,
      groupKeys: gpuIdxGrpK.buffer,
      startGroup: 0,
      groupCount: numGroups,
      compressRatio: compressRatio,
      rowDim: idxKVHeads * idxHeadDim
    )
    let pooledGPU = try gpu.downloadFloat32(gpuIdxGrpK)
    // ホスト参照プーリングと比較
    let rowDim = idxKVHeads * idxHeadDim
    var pooledRef = [Float](repeating: 0, count: numGroups * rowDim)
    for g in 0..<numGroups {
      for d in 0..<rowDim {
        var s: Float = 0
        for r in 0..<compressRatio {
          s += idxRawKData[(g * compressRatio + r) * rowDim + d]
        }
        pooledRef[g * rowDim + d] = s / Float(compressRatio)
      }
    }
    #expect(maxAbsDiff(pooledGPU, pooledRef) < 1e-5)

    // budget = 32 (8 groups < 48 groups): 実行成功と有限値出力を検証
    try sparse.sparseCausalGQAAttention(
      q: gpuQ,
      k: gpuK,
      v: gpuV,
      indexerQ: gpuIdxQ,
      indexerGroupK: gpuIdxGrpK,
      pastLen: pastLen,
      scale: scale,
      budget: 32,
      compressRatio: compressRatio,
      output: gpuSparseOut
    )
    let sparseVals = try gpu.downloadFloat32(gpuSparseOut)
    #expect(sparseVals.allSatisfy { $0.isFinite })
    #expect(sparseVals.contains { abs($0) > 1e-5 })
  }

  @Test("Metal GPU Sampling (Argmax, Top-K, Penalties, Bitmask) and Vision ops match CPUBackend")
  func samplingAndVisionParity() throws {
    guard shouldRunMetalTests else { return }
    let cpu = CPUBackend()
    let gpu = try MetalBackend()

    // 1. Argmax & Top-K & Logit Penalties & Bitmask
    let rows = 2
    let vocab = 2500
    let logitsData: [Float] = (0..<(rows * vocab)).map {
      Float(sin(Double($0) * 0.013)) * 5.0 + Float(($0 % 97) == 41 ? 8.0 : 0.0)
    }
    let cpuL = try cpu.uploadFloat32(logitsData, shape: TensorShape([rows, vocab]))
    let gpuL = try gpu.uploadFloat32(logitsData, shape: TensorShape([rows, vocab]))
    defer {
      cpu.release(cpuL.buffer)
      gpu.release(gpuL.buffer)
    }

    let cpuArgmax = try cpu.argmaxRows(logits: cpuL)
    let gpuArgmax = try gpu.argmaxRows(logits: gpuL)
    #expect(cpuArgmax == gpuArgmax)

    let cpuTopK = try cpu.topKRows(logits: cpuL, k: 16, temperature: 0.7)
    let gpuTopK = try gpu.topKRows(logits: gpuL, k: 16, temperature: 0.7)
    #expect(cpuTopK.count == gpuTopK.count)
    for r in 0..<rows {
      #expect(cpuTopK[r].tokenIds == gpuTopK[r].tokenIds)
      #expect(abs(cpuTopK[r].maxScaled - gpuTopK[r].maxScaled) < 1e-4)
      #expect(abs(cpuTopK[r].sumExp - gpuTopK[r].sumExp) / max(1.0, cpuTopK[r].sumExp) < 1e-3)
    }

    let penCfg = LogitPenaltyConfig(
      presencePenalty: 0.3, frequencyPenalty: 0.1, repetitionPenalty: 1.15)
    let tokenIds: [UInt32] = [10, 41, 138, 999]
    let tokenCounts: [UInt32] = [1, 3, 2, 1]
    let rowAdded: [UInt32] = [41]
    try cpu.applyLogitPenalties(
      logits: cpuL, tokenIds: tokenIds, tokenCounts: tokenCounts, rowAddedTokens: rowAdded,
      config: penCfg)
    try gpu.applyLogitPenalties(
      logits: gpuL, tokenIds: tokenIds, tokenCounts: tokenCounts, rowAddedTokens: rowAdded,
      config: penCfg)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuL), try gpu.downloadFloat32(gpuL)) < 1e-4)

    let wordCount = (vocab + 31) / 32
    var bitmask = [UInt32](repeating: 0xAAAA_AAAA, count: wordCount)
    bitmask[0] |= 1
    try cpu.applyLogitBitmask(logits: cpuL, allowedBitmask: bitmask)
    try gpu.applyLogitBitmask(logits: gpuL, allowedBitmask: bitmask)
    let cpuMasked = try cpu.downloadFloat32(cpuL)
    let gpuMasked = try gpu.downloadFloat32(gpuL)
    for i in 0..<cpuMasked.count {
      if cpuMasked[i].isInfinite {
        #expect(gpuMasked[i] == -.infinity)
      } else {
        #expect(abs(cpuMasked[i] - gpuMasked[i]) < 1e-4)
      }
    }

    // 2. Vision ops: LayerNorm, addBiasPostLinear, visionRoPE2D, visionBidirectionalAttention
    let tokens = 4
    let heads = 3
    let headDim = 16
    let dim = heads * headDim
    let vInData: [Float] = (0..<(tokens * dim)).map { Float(sin(Double($0) * 0.08)) }
    let lnWData: [Float] = (0..<dim).map { 1.0 + Float(cos(Double($0) * 0.1)) * 0.2 }
    let lnBData: [Float] = (0..<dim).map { Float(sin(Double($0) * 0.15)) * 0.1 }

    let cpuVIn = try cpu.uploadFloat32(vInData, shape: TensorShape([tokens, dim]))
    let gpuVIn = try gpu.uploadFloat32(vInData, shape: TensorShape([tokens, dim]))
    let cpuLNW = try cpu.uploadFloat32(lnWData, shape: TensorShape([dim]))
    let gpuLNW = try gpu.uploadFloat32(lnWData, shape: TensorShape([dim]))
    let cpuLNB = try cpu.uploadFloat32(lnBData, shape: TensorShape([dim]))
    let gpuLNB = try gpu.uploadFloat32(lnBData, shape: TensorShape([dim]))
    let cpuLNOut = try cpu.allocateTensor(shape: TensorShape([tokens, dim]))
    let gpuLNOut = try gpu.allocateTensor(shape: TensorShape([tokens, dim]))
    defer {
      cpu.release(cpuVIn.buffer)
      gpu.release(gpuVIn.buffer)
      cpu.release(cpuLNW.buffer)
      gpu.release(gpuLNW.buffer)
      cpu.release(cpuLNB.buffer)
      gpu.release(gpuLNB.buffer)
      cpu.release(cpuLNOut.buffer)
      gpu.release(gpuLNOut.buffer)
    }
    try cpu.layerNorm(input: cpuVIn, weight: cpuLNW, bias: cpuLNB, eps: 1e-6, output: cpuLNOut)
    try gpu.layerNorm(input: gpuVIn, weight: gpuLNW, bias: gpuLNB, eps: 1e-6, output: gpuLNOut)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuLNOut), try gpu.downloadFloat32(gpuLNOut)) < 1e-4)

    try cpu.addBiasPostLinear(data: cpuLNOut, bias: cpuLNB, residual: nil, applyGELU: true)
    try gpu.addBiasPostLinear(data: gpuLNOut, bias: gpuLNB, residual: nil, applyGELU: true)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuLNOut), try gpu.downloadFloat32(gpuLNOut)) < 1e-4)

    try cpu.addBiasPostLinear(data: cpuLNOut, bias: cpuLNB, residual: cpuVIn, applyGELU: false)
    try gpu.addBiasPostLinear(data: gpuLNOut, bias: gpuLNB, residual: gpuVIn, applyGELU: false)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuLNOut), try gpu.downloadFloat32(gpuLNOut)) < 1e-4)

    let qkvData: [Float] = (0..<(tokens * 3 * dim)).map { Float(sin(Double($0) * 0.03)) }
    let cosData: [Float] = (0..<(tokens * headDim / 2)).map { Float(cos(Double($0) * 0.11)) }
    let sinData: [Float] = (0..<(tokens * headDim / 2)).map { Float(sin(Double($0) * 0.11)) }
    let cpuQKV = try cpu.uploadFloat32(qkvData, shape: TensorShape([tokens, 3 * dim]))
    let gpuQKV = try gpu.uploadFloat32(qkvData, shape: TensorShape([tokens, 3 * dim]))
    let cpuCos = try cpu.uploadFloat32(cosData, shape: TensorShape([tokens, headDim / 2]))
    let gpuCos = try gpu.uploadFloat32(cosData, shape: TensorShape([tokens, headDim / 2]))
    let cpuSin = try cpu.uploadFloat32(sinData, shape: TensorShape([tokens, headDim / 2]))
    let gpuSin = try gpu.uploadFloat32(sinData, shape: TensorShape([tokens, headDim / 2]))
    let cpuAttnOut = try cpu.allocateTensor(shape: TensorShape([tokens, dim]))
    let gpuAttnOut = try gpu.allocateTensor(shape: TensorShape([tokens, dim]))
    defer {
      cpu.release(cpuQKV.buffer)
      gpu.release(gpuQKV.buffer)
      cpu.release(cpuCos.buffer)
      gpu.release(gpuCos.buffer)
      cpu.release(cpuSin.buffer)
      gpu.release(gpuSin.buffer)
      cpu.release(cpuAttnOut.buffer)
      gpu.release(gpuAttnOut.buffer)
    }
    try cpu.visionRoPE2D(
      qkv: cpuQKV, cosTable: cpuCos, sinTable: cpuSin, numHeads: heads, headDim: headDim)
    try gpu.visionRoPE2D(
      qkv: gpuQKV, cosTable: gpuCos, sinTable: gpuSin, numHeads: heads, headDim: headDim)
    #expect(maxAbsDiff(try cpu.downloadFloat32(cpuQKV), try gpu.downloadFloat32(gpuQKV)) < 1e-4)

    let vScale = 1.0 / sqrtf(Float(headDim))
    try cpu.visionBidirectionalAttention(
      qkv: cpuQKV, output: cpuAttnOut, numHeads: heads, headDim: headDim, scale: vScale)
    try gpu.visionBidirectionalAttention(
      qkv: gpuQKV, output: gpuAttnOut, numHeads: heads, headDim: headDim, scale: vScale)
    #expect(
      maxAbsDiff(try cpu.downloadFloat32(cpuAttnOut), try gpu.downloadFloat32(gpuAttnOut)) < 1e-4)
  }

  @Test("Metal Tiny Qwen4 End-to-End forward + generation + MTP + Sparse KV matches CPUBackend")
  func tinyQwen4EndToEndParity() throws {
    guard shouldRunMetalTests else { return }
    let fixturesURL = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("AmatsubameModelTests/Fixtures/tiny-qwen4")
    let modelURL = fixturesURL.appendingPathComponent("model.safetensors")
    guard FileManager.default.fileExists(atPath: modelURL.path) else {
      Issue.record("Missing Tiny Qwen4 fixture at \(modelURL.path)")
      return
    }
    let config = Qwen4Config.tinyReference()
    let store = try SafetensorsWeightStore(url: modelURL)

    let cpu = CPUBackend()
    let gpu = try MetalBackend()

    let cpuModel = try Qwen4Model(config: config, from: store, backend: cpu)
    let gpuModel = try Qwen4Model(config: config, from: store, backend: gpu)

    for kvPrec in [KVStoragePrecision.float32, .float16, .int8Block32] {
      var cpuCache: Qwen4Cache? = cpuModel.makeCache(kvPrecision: kvPrec)
      var gpuCache: Qwen4Cache? = gpuModel.makeCache(kvPrecision: kvPrec)
      let prompt = [1, 5, 12, 3, 9, 21]
      let cpuLogits = try cpuModel.forward(inputIds: prompt, cache: &cpuCache)
      let gpuLogits = try gpuModel.forward(inputIds: prompt, cache: &gpuCache)
      let diffPrefill = maxAbsDiff(cpuLogits, gpuLogits)
      let tol: Float = (kvPrec == .int8Block32) ? 5e-2 : 5e-3
      #expect(diffPrefill < tol, "Prefill \(kvPrec) diff=\(diffPrefill)")

      let cpuNext = try cpuModel.forward(inputIds: [7], cache: &cpuCache)
      let gpuNext = try gpuModel.forward(inputIds: [7], cache: &gpuCache)
      let diffDecode = maxAbsDiff(cpuNext, gpuNext)
      #expect(diffDecode < tol, "Decode \(kvPrec) diff=\(diffDecode)")
    }

    // Greedy generation parity
    let cpuGen = try cpuModel.generate(
      promptTokens: [1, 5, 12, 3],
      maxNewTokens: 8,
      parameters: SamplingParameters(temperature: 0)
    )
    let gpuGen = try gpuModel.generate(
      promptTokens: [1, 5, 12, 3],
      maxNewTokens: 8,
      parameters: SamplingParameters(temperature: 0)
    )
    #expect(cpuGen == gpuGen)

    // MTP Speculative decoding parity (must match Greedy bit-exact!)
    let specResult = try gpuModel.generateSpeculative(
      promptTokens: [1, 5, 12, 3],
      maxNewTokens: 8,
      parameters: SamplingParameters(temperature: 0),
      speculativeConfig: SpeculativeConfig(draftTokens: 3)
    )
    #expect(specResult.tokens == cpuGen)
  }

  @Test(
    "Metal 4 matmul2d Prefill (BM=32/64, Fused HC-Up, GDN dv8, 32-lane Router Top-K) matches CPUBackend"
  )
  func metal4OptimizedKernelsParity() throws {
    #if os(macOS) && canImport(Metal)
      guard shouldRunMetalTests else { return }
      let cpu = CPUBackend()
      let gpu = try MetalBackend()

      // 1. Dense GEMM BM=64 境界タイル (rows=70, outF=70, inF=256) + FP16 入力キャッシュ再利用
      let rows64 = 70
      let inF = 256
      let outF = 70
      let xData: [Float] = (0..<(rows64 * inF)).map { Float(sin(Double($0) * 0.031)) * 0.35 }
      let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([rows64, inF]))
      let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([rows64, inF]))
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
      }

      func makeSyntheticQuantBytes(fmt: QuantFormat, rows: Int, cols: Int, seed: Int) throws
        -> [UInt8]
      {
        let totalBytes = try TensorShape([rows, cols]).byteCount(quantFormat: fmt)
        var raw = [UInt8](repeating: 0, count: totalBytes)
        let blkBytes = fmt.bytesPerBlock
        let blocks = rows * (cols / fmt.elementsPerBlock)
        for b in 0..<blocks {
          let base = b * blkBytes
          for j in 0..<blkBytes {
            raw[base + j] = UInt8((b * 41 + j * 17 + seed) & 0xFF)
          }
          func setF16(_ off: Int, _ val: UInt16 = 0x3400) {
            raw[base + off] = UInt8(val & 0xFF)
            raw[base + off + 1] = UInt8(val >> 8)
          }
          switch fmt {
          case .ggmlQ80, .ggmlIQ4XS, .ggmlIQ3XXS, .ggmlIQ3S, .ggmlIQ2S:
            setF16(0, 0x3400)
          case .ggmlQ4K, .ggmlQ5K:
            setF16(0, 0x3400)
            setF16(2, 0x3000)
          case .ggmlQ6K:
            setF16(208, 0x3400)
          default:
            break
          }
        }
        return raw
      }

      for (idx, fmt) in [QuantFormat.ggmlQ80, .ggmlQ4K, .ggmlQ6K, .ggmlIQ4XS].enumerated() {
        let wBytes = try makeSyntheticQuantBytes(
          fmt: fmt, rows: outF, cols: inF, seed: idx * 19 + 3)
        let cpuWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        let gpuWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuWBuf, offset: 0)
          try gpu.upload($0, to: gpuWBuf, offset: 0)
        }
        let cpuW = try MatrixWeightView(
          buffer: cpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt, byteOffset: 0)
        let gpuW = try MatrixWeightView(
          buffer: gpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: fmt, byteOffset: 0)
        let cpuY = try cpu.allocateTensor(shape: TensorShape([rows64, outF]))
        let gpuY = try gpu.allocateTensor(shape: TensorShape([rows64, outF]))
        defer {
          cpu.release(cpuWBuf)
          gpu.release(gpuWBuf)
          cpu.release(cpuY.buffer)
          gpu.release(gpuY.buffer)
        }
        try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
        try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
        let cpuArr = try cpu.downloadFloat32(cpuY)
        let gpuArr = try gpu.downloadFloat32(gpuY)
        let diff = maxAbsDiff(cpuArr, gpuArr)
        let maxMag = max(Float(1.0), cpuArr.map { abs($0) }.max() ?? 1.0)
        let rel = diff / maxMag
        #expect(rel < 3e-3, "Metal 4 BM=64 \(fmt) diff=\(diff) maxMag=\(maxMag) rel=\(rel)")
      }

      // 2. Fused Hyper-Connections Up + scaledSilu + Sigmoid*Normed + Mean:
      // Decode (seq=1: ゼロバリア経路), Prefill BM=32 (seq=35), Prefill BM=64 (seq=70), stride=260
      let hcCount = 4
      let hidden = 70
      let strideDown = 260
      for fmt in [QuantFormat.ggmlQ80, .ggmlQ6K] {
        let upBytes = try makeSyntheticQuantBytes(
          fmt: fmt, rows: hcCount * hidden, cols: inF, seed: 77)
        let cpuUBuf = try cpu.allocate(bytes: upBytes.count, usage: .weights)
        let gpuUBuf = try gpu.allocate(bytes: upBytes.count, usage: .weights)
        try upBytes.withUnsafeBytes {
          try cpu.upload($0, to: cpuUBuf, offset: 0)
          try gpu.upload($0, to: gpuUBuf, offset: 0)
        }
        let cpuUW = try MatrixWeightView(
          buffer: cpuUBuf, outFeatures: hcCount * hidden, inFeatures: inF, quantFormat: fmt,
          byteOffset: 0)
        let gpuUW = try MatrixWeightView(
          buffer: gpuUBuf, outFeatures: hcCount * hidden, inFeatures: inF, quantFormat: fmt,
          byteOffset: 0)
        defer {
          cpu.release(cpuUBuf)
          gpu.release(gpuUBuf)
        }

        for seqLen in [1, 35, 70] {
          let downFull: [Float] = (0..<(seqLen * strideDown)).map {
            Float(cos(Double($0) * 0.043)) * 0.5
          }
          var downTight = [Float](repeating: 0, count: seqLen * inF)
          for r in 0..<seqLen {
            for c in 0..<inF {
              downTight[r * inF + c] = downFull[r * strideDown + c]
            }
          }
          let normData: [Float] = (0..<(seqLen * hcCount * hidden)).map {
            Float(sin(Double($0) * 0.029)) * 0.6
          }
          let cpuDown = try cpu.uploadFloat32(downTight, shape: TensorShape([seqLen, inF]))
          let gpuDownStrided = try gpu.uploadFloat32(
            downFull, shape: TensorShape([seqLen, strideDown]))
          let cpuNorm = try cpu.uploadFloat32(
            normData, shape: TensorShape([seqLen, hcCount * hidden]))
          let gpuNorm = try gpu.uploadFloat32(
            normData, shape: TensorShape([seqLen, hcCount * hidden]))
          let cpuOut = try cpu.allocateTensor(shape: TensorShape([seqLen, hidden]))
          let gpuOut = try gpu.allocateTensor(shape: TensorShape([seqLen, hidden]))
          defer {
            cpu.release(cpuDown.buffer)
            gpu.release(gpuDownStrided.buffer)
            cpu.release(cpuNorm.buffer)
            gpu.release(gpuNorm.buffer)
            cpu.release(cpuOut.buffer)
            gpu.release(gpuOut.buffer)
          }
          try cpu.hyperConnectionUpSigmoidMulMean(
            downInput: cpuDown, downScale: 0.25, upWeight: cpuUW, normed: cpuNorm,
            hcCount: hcCount, output: cpuOut)
          let handled = try gpu.tryHyperConnectionUpSigmoidMulMeanStrided(
            combinedInput: gpuDownStrided, inFeatures: inF, downScale: 0.25, upWeight: gpuUW,
            normed: gpuNorm, hcCount: hcCount, output: gpuOut)
          #expect(handled || !gpu.device.supportsMetal4TensorOps || seqLen == 1)
          if !handled {
            let gpuDownTight = try gpu.uploadFloat32(downTight, shape: TensorShape([seqLen, inF]))
            defer { gpu.release(gpuDownTight.buffer) }
            try gpu.hyperConnectionUpSigmoidMulMean(
              downInput: gpuDownTight, downScale: 0.25, upWeight: gpuUW, normed: gpuNorm,
              hcCount: hcCount, output: gpuOut)
          }
          let diff = maxAbsDiff(try cpu.downloadFloat32(cpuOut), try gpu.downloadFloat32(gpuOut))
          let tol: Float = (seqLen == 1) ? 1e-4 : 3e-2
          #expect(diff < tol, "HC-Up \(fmt) seq=\(seqLen) diff=\(diff)")
        }
      }

      // 3. GDN Prefill (seqLen=20 >= 16 -> gdn_prep_qk_ab_f32 + dv8 gated_deltanet_prefill_f32)
      let gdnSeq = 20
      let numKH = 2
      let numVH = 4
      let hkDim = 32
      let hvDim = 24  // 8 の倍数かつ headVDim 境界チェック
      let convDim = numKH * hkDim * 2 + numVH * hvDim
      let convData: [Float] = (0..<(gdnSeq * convDim)).map { Float(sin(Double($0) * 0.07)) * 0.4 }
      let rawAData: [Float] = (0..<(gdnSeq * numVH)).map { Float(cos(Double($0) * 0.13)) * 0.5 }
      let rawBData: [Float] = (0..<(gdnSeq * numVH)).map { Float(sin(Double($0) * 0.19)) * 0.5 }
      let aLogData: [Float] = [-1.2, -0.8, -1.5, -0.5]
      let dtBiasData: [Float] = [0.1, -0.2, 0.3, 0.0]
      let initState: [Float] = (0..<(numVH * hkDim * hvDim)).map {
        Float(cos(Double($0) * 0.05)) * 0.1
      }
      let cpuConv = try cpu.uploadFloat32(convData, shape: TensorShape([gdnSeq, convDim]))
      let gpuConv = try gpu.uploadFloat32(convData, shape: TensorShape([gdnSeq, convDim]))
      let cpuRawA = try cpu.uploadFloat32(rawAData, shape: TensorShape([gdnSeq, numVH]))
      let gpuRawA = try gpu.uploadFloat32(rawAData, shape: TensorShape([gdnSeq, numVH]))
      let cpuRawB = try cpu.uploadFloat32(rawBData, shape: TensorShape([gdnSeq, numVH]))
      let gpuRawB = try gpu.uploadFloat32(rawBData, shape: TensorShape([gdnSeq, numVH]))
      let cpuALog = try cpu.uploadFloat32(aLogData, shape: TensorShape([numVH]))
      let gpuALog = try gpu.uploadFloat32(aLogData, shape: TensorShape([numVH]))
      let cpuDtB = try cpu.uploadFloat32(dtBiasData, shape: TensorShape([numVH]))
      let gpuDtB = try gpu.uploadFloat32(dtBiasData, shape: TensorShape([numVH]))
      let cpuSt = try cpu.uploadFloat32(initState, shape: TensorShape([numVH, hkDim, hvDim]))
      let gpuSt = try gpu.uploadFloat32(initState, shape: TensorShape([numVH, hkDim, hvDim]))
      let cpuGDNOut = try cpu.allocateTensor(shape: TensorShape([gdnSeq, numVH * hvDim]))
      let gpuGDNOut = try gpu.allocateTensor(shape: TensorShape([gdnSeq, numVH * hvDim]))
      defer {
        for b in [
          cpuConv.buffer, gpuConv.buffer, cpuRawA.buffer, gpuRawA.buffer, cpuRawB.buffer,
          gpuRawB.buffer, cpuALog.buffer, gpuALog.buffer, cpuDtB.buffer, gpuDtB.buffer,
          cpuSt.buffer, gpuSt.buffer, cpuGDNOut.buffer, gpuGDNOut.buffer,
        ] {
          if b.backendTag == CPUBackend.backendTag { cpu.release(b) } else { gpu.release(b) }
        }
      }
      try cpu.gatedDeltaNetRecurrence(
        convOut: cpuConv, rawA: cpuRawA, rawB: cpuRawB, aLog: cpuALog, dtBias: cpuDtB,
        numKHeads: numKH, numVHeads: numVH, headKDim: hkDim, headVDim: hvDim,
        tiledKeyHeads: false, state: cpuSt, output: cpuGDNOut)
      try gpu.gatedDeltaNetRecurrence(
        convOut: gpuConv, rawA: gpuRawA, rawB: gpuRawB, aLog: gpuALog, dtBias: gpuDtB,
        numKHeads: numKH, numVHeads: numVH, headKDim: hkDim, headVDim: hvDim,
        tiledKeyHeads: false, state: gpuSt, output: gpuGDNOut)
      #expect(
        maxAbsDiff(try cpu.downloadFloat32(cpuGDNOut), try gpu.downloadFloat32(gpuGDNOut)) < 1e-4)
      #expect(maxAbsDiff(try cpu.downloadFloat32(cpuSt), try gpu.downloadFloat32(gpuSt)) < 1e-4)

      // 4. 32-lane ゼロバリア MoE Router Top-K (numExperts=256, topK=8)
      let rSeq = 4
      let numExp = 256
      let logitsData: [Float] = (0..<(rSeq * numExp)).map { Float(sin(Double($0) * 0.37)) * 3.0 }
      let cpuLogits = try cpu.uploadFloat32(logitsData, shape: TensorShape([rSeq, numExp]))
      let gpuLogits = try gpu.uploadFloat32(logitsData, shape: TensorShape([rSeq, numExp]))
      defer {
        cpu.release(cpuLogits.buffer)
        gpu.release(gpuLogits.buffer)
      }
      let cpuTopK = try cpu.moeRouterTopK(logits: cpuLogits, topK: 8, normalizeWeights: true)
      let gpuTopK = try gpu.moeRouterTopK(logits: gpuLogits, topK: 8, normalizeWeights: true)
      #expect(cpuTopK.indices == gpuTopK.indices)
      #expect(maxAbsDiff(cpuTopK.weights, gpuTopK.weights) < 1e-5)

      // 5. Metal 4 Chunkwise Parallel WY GDN Prefill (seqLen=45 [非32倍数], headKDim=128, headVDim=128)
      do {
        let wySeq = 45
        let wyKH = 2
        let wyVH = 4
        let wyDim = 128
        let wyConvDim = wyKH * wyDim * 2 + wyVH * wyDim
        let wyConv: [Float] = (0..<(wySeq * wyConvDim)).map {
          Float(sin(Double($0) * 0.031)) * 0.5
        }
        let wyRawA: [Float] = (0..<(wySeq * wyVH)).map { Float(cos(Double($0) * 0.17)) * 0.6 }
        let wyRawB: [Float] = (0..<(wySeq * wyVH)).map { Float(sin(Double($0) * 0.23)) * 0.8 }
        let wyALog: [Float] = [-1.1, -0.7, -1.4, -0.6]
        let wyDtB: [Float] = [0.1, -0.2, 0.3, -0.1]
        let wyInitSt: [Float] = (0..<(wyVH * wyDim * wyDim)).map {
          Float(cos(Double($0) * 0.019)) * 0.05
        }
        let cConv = try cpu.uploadFloat32(wyConv, shape: TensorShape([wySeq, wyConvDim]))
        let gConv = try gpu.uploadFloat32(wyConv, shape: TensorShape([wySeq, wyConvDim]))
        let cA = try cpu.uploadFloat32(wyRawA, shape: TensorShape([wySeq, wyVH]))
        let gA = try gpu.uploadFloat32(wyRawA, shape: TensorShape([wySeq, wyVH]))
        let cB = try cpu.uploadFloat32(wyRawB, shape: TensorShape([wySeq, wyVH]))
        let gB = try gpu.uploadFloat32(wyRawB, shape: TensorShape([wySeq, wyVH]))
        let cAL = try cpu.uploadFloat32(wyALog, shape: TensorShape([wyVH]))
        let gAL = try gpu.uploadFloat32(wyALog, shape: TensorShape([wyVH]))
        let cDT = try cpu.uploadFloat32(wyDtB, shape: TensorShape([wyVH]))
        let gDT = try gpu.uploadFloat32(wyDtB, shape: TensorShape([wyVH]))
        let cS = try cpu.uploadFloat32(wyInitSt, shape: TensorShape([wyVH, wyDim, wyDim]))
        let gS = try gpu.uploadFloat32(wyInitSt, shape: TensorShape([wyVH, wyDim, wyDim]))
        let cO = try cpu.allocateTensor(shape: TensorShape([wySeq, wyVH * wyDim]))
        let gO = try gpu.allocateTensor(shape: TensorShape([wySeq, wyVH * wyDim]))
        defer {
          for b in [
            cConv.buffer, gConv.buffer, cA.buffer, gA.buffer, cB.buffer, gB.buffer,
            cAL.buffer, gAL.buffer, cDT.buffer, gDT.buffer, cS.buffer, gS.buffer,
            cO.buffer, gO.buffer,
          ] {
            if b.backendTag == CPUBackend.backendTag { cpu.release(b) } else { gpu.release(b) }
          }
        }
        try cpu.gatedDeltaNetRecurrence(
          convOut: cConv, rawA: cA, rawB: cB, aLog: cAL, dtBias: cDT,
          numKHeads: wyKH, numVHeads: wyVH, headKDim: wyDim, headVDim: wyDim,
          tiledKeyHeads: false, state: cS, output: cO)
        try gpu.gatedDeltaNetRecurrence(
          convOut: gConv, rawA: gA, rawB: gB, aLog: gAL, dtBias: gDT,
          numKHeads: wyKH, numVHeads: wyVH, headKDim: wyDim, headVDim: wyDim,
          tiledKeyHeads: false, state: gS, output: gO)
        let outDiff = maxAbsDiff(try cpu.downloadFloat32(cO), try gpu.downloadFloat32(gO))
        let stDiff = maxAbsDiff(try cpu.downloadFloat32(cS), try gpu.downloadFloat32(gS))
        #expect(outDiff < 5e-3, "WY GDN outDiff=\(outDiff)")
        #expect(stDiff < 5e-3, "WY GDN stDiff=\(stDiff)")
      }

      // 6. Metal 4 Tiled FlashAttention (FP16 KV, headDim=256, GQA 16/2, seqLen=19, pastLen=17)
      do {
        let faSeq = 19
        let faPast = 17
        let faTotal = faPast + faSeq
        let nQH = 16
        let nKVH = 2
        let hDim = 256
        let qArr: [Float] = (0..<(faSeq * nQH * hDim)).map { Float(sin(Double($0) * 0.017)) * 0.4 }
        let kArr: [Float] = (0..<(faTotal * nKVH * hDim)).map {
          Float(cos(Double($0) * 0.023)) * 0.4
        }
        let vArr: [Float] = (0..<(faTotal * nKVH * hDim)).map {
          Float(sin(Double($0) * 0.029)) * 0.4
        }
        let kF16 = kArr.map { Float16($0) }
        let vF16 = vArr.map { Float16($0) }
        let kF32FromF16 = kF16.map { Float($0) }
        let vF32FromF16 = vF16.map { Float($0) }
        let cQ = try cpu.uploadFloat32(qArr, shape: TensorShape([faSeq, nQH, hDim]))
        let gQ = try gpu.uploadFloat32(qArr, shape: TensorShape([faSeq, nQH, hDim]))
        let cK = try cpu.uploadFloat32(kF32FromF16, shape: TensorShape([faTotal, nKVH, hDim]))
        let cV = try cpu.uploadFloat32(vF32FromF16, shape: TensorShape([faTotal, nKVH, hDim]))
        let gKBuf = try gpu.allocate(bytes: kF16.count * 2, usage: .storage)
        let gVBuf = try gpu.allocate(bytes: vF16.count * 2, usage: .storage)
        try kF16.withUnsafeBytes { try gpu.upload($0, to: gKBuf, offset: 0) }
        try vF16.withUnsafeBytes { try gpu.upload($0, to: gVBuf, offset: 0) }
        let gK = try TensorView(
          buffer: gKBuf, shape: TensorShape([faTotal, nKVH, hDim]), dtype: .float16)
        let gV = try TensorView(
          buffer: gVBuf, shape: TensorShape([faTotal, nKVH, hDim]), dtype: .float16)
        let cO = try cpu.allocateTensor(shape: TensorShape([faSeq, nQH, hDim]))
        let gO = try gpu.allocateTensor(shape: TensorShape([faSeq, nQH, hDim]))
        defer {
          for b in [cQ.buffer, cK.buffer, cV.buffer, cO.buffer] { cpu.release(b) }
          for b in [gQ.buffer, gKBuf, gVBuf, gO.buffer] { gpu.release(b) }
        }
        let sc = 1.0 / sqrtf(Float(hDim))
        try cpu.causalGQAAttention(
          q: cQ, k: cK, v: cV, pastLen: faPast, scale: sc, output: cO)
        try gpu.causalGQAAttention(
          q: gQ, k: gK, v: gV, pastLen: faPast, scale: sc, output: gO)
        let faDiff = maxAbsDiff(try cpu.downloadFloat32(cO), try gpu.downloadFloat32(gO))
        #expect(faDiff < 3e-3, "Metal 4 FlashAttention faDiff=\(faDiff)")
      }

      // 7. Narrow-N Metal 4 gemm_m4_32x32 (outFeatures=260 非32倍数端数, inFeatures=2048, Q8_0 / Q5_K)
      do {
        let narrowRows = 35
        let narrowOut = 260
        let narrowIn = 2048
        let xNarrow: [Float] = (0..<(narrowRows * narrowIn)).map {
          Float(sin(Double($0) * 0.013)) * 0.25
        }
        let cXN = try cpu.uploadFloat32(xNarrow, shape: TensorShape([narrowRows, narrowIn]))
        let gXN = try gpu.uploadFloat32(xNarrow, shape: TensorShape([narrowRows, narrowIn]))
        defer {
          cpu.release(cXN.buffer)
          gpu.release(gXN.buffer)
        }
        for (idx, fmt) in [QuantFormat.ggmlQ80, .ggmlQ5K].enumerated() {
          let wBytes = try makeSyntheticQuantBytes(
            fmt: fmt, rows: narrowOut, cols: narrowIn, seed: 301 + idx * 17)
          let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          try wBytes.withUnsafeBytes {
            try cpu.upload($0, to: cWBuf, offset: 0)
            try gpu.upload($0, to: gWBuf, offset: 0)
          }
          let cW = try MatrixWeightView(
            buffer: cWBuf, outFeatures: narrowOut, inFeatures: narrowIn, quantFormat: fmt,
            byteOffset: 0)
          let gW = try MatrixWeightView(
            buffer: gWBuf, outFeatures: narrowOut, inFeatures: narrowIn, quantFormat: fmt,
            byteOffset: 0)
          let cY = try cpu.allocateTensor(shape: TensorShape([narrowRows, narrowOut]))
          let gY = try gpu.allocateTensor(shape: TensorShape([narrowRows, narrowOut]))
          defer {
            cpu.release(cWBuf)
            gpu.release(gWBuf)
            cpu.release(cY.buffer)
            gpu.release(gY.buffer)
          }
          try cpu.linear(input: cXN, weight: cW, output: cY)
          try gpu.linear(input: gXN, weight: gW, output: gY)
          let cArr = try cpu.downloadFloat32(cY)
          let gArr = try gpu.downloadFloat32(gY)
          let diff = maxAbsDiff(cArr, gArr)
          let maxMag = max(Float(1.0), cArr.map { abs($0) }.max() ?? 1.0)
          #expect(diff / maxMag < 3e-3, "gemm_m4_32x32 \(fmt) rel=\(diff / maxMag)")
        }
      }

      // 8. Decode Q8_0 (4-col/SG 端数 259x2048 + Split-K 128-thread 260x4096) & BF16 Decode (131x256)
      do {
        for (outDim, inDim) in [(259, 2048), (260, 4096)] {
          let xVec: [Float] = (0..<inDim).map { Float(cos(Double($0) * 0.019)) * 0.3 }
          let wBytes = try makeSyntheticQuantBytes(
            fmt: .ggmlQ80, rows: outDim, cols: inDim, seed: outDim + inDim)
          let cX = try cpu.uploadFloat32(xVec, shape: TensorShape([1, inDim]))
          let gX = try gpu.uploadFloat32(xVec, shape: TensorShape([1, inDim]))
          let cWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          let gWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          try wBytes.withUnsafeBytes {
            try cpu.upload($0, to: cWBuf, offset: 0)
            try gpu.upload($0, to: gWBuf, offset: 0)
          }
          let cW = try MatrixWeightView(
            buffer: cWBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: .ggmlQ80,
            byteOffset: 0)
          let gW = try MatrixWeightView(
            buffer: gWBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: .ggmlQ80,
            byteOffset: 0)
          let cY = try cpu.allocateTensor(shape: TensorShape([1, outDim]))
          let gY = try gpu.allocateTensor(shape: TensorShape([1, outDim]))
          defer {
            cpu.release(cX.buffer)
            gpu.release(gX.buffer)
            cpu.release(cWBuf)
            gpu.release(gWBuf)
            cpu.release(cY.buffer)
            gpu.release(gY.buffer)
          }
          try cpu.linear(input: cX, weight: cW, output: cY)
          try gpu.linear(input: gX, weight: gW, output: gY)
          let diff = maxAbsDiff(try cpu.downloadFloat32(cY), try gpu.downloadFloat32(gY))
          #expect(diff < 2e-3, "Q8_0 decode [\(outDim)x\(inDim)] diff=\(diff)")
        }

        // BF16 Decode (linear_bf16_decode_f32)
        let bfOut = 131
        let bfIn = 256
        let xBF: [Float] = (0..<bfIn).map { Float(sin(Double($0) * 0.031)) * 0.5 }
        var wBF = [UInt16](repeating: 0, count: bfOut * bfIn)
        for i in 0..<wBF.count {
          let v = Float(cos(Double(i) * 0.017)) * 0.4
          wBF[i] = UInt16(truncatingIfNeeded: v.bitPattern >> 16)
        }
        let cX = try cpu.uploadFloat32(xBF, shape: TensorShape([1, bfIn]))
        let gX = try gpu.uploadFloat32(xBF, shape: TensorShape([1, bfIn]))
        let cWBuf = try cpu.allocate(bytes: wBF.count * 2, usage: .weights)
        let gWBuf = try gpu.allocate(bytes: wBF.count * 2, usage: .weights)
        try wBF.withUnsafeBytes {
          try cpu.upload($0, to: cWBuf, offset: 0)
          try gpu.upload($0, to: gWBuf, offset: 0)
        }
        let cW = try MatrixWeightView(
          buffer: cWBuf, outFeatures: bfOut, inFeatures: bfIn, quantFormat: .none(.bfloat16),
          byteOffset: 0)
        let gW = try MatrixWeightView(
          buffer: gWBuf, outFeatures: bfOut, inFeatures: bfIn, quantFormat: .none(.bfloat16),
          byteOffset: 0)
        let cY = try cpu.allocateTensor(shape: TensorShape([1, bfOut]))
        let gY = try gpu.allocateTensor(shape: TensorShape([1, bfOut]))
        defer {
          cpu.release(cX.buffer)
          gpu.release(gX.buffer)
          cpu.release(cWBuf)
          gpu.release(gWBuf)
          cpu.release(cY.buffer)
          gpu.release(gY.buffer)
        }
        try cpu.linear(input: cX, weight: cW, output: cY)
        try gpu.linear(input: gX, weight: gW, output: gY)
        let bfDiff = maxAbsDiff(try cpu.downloadFloat32(cY), try gpu.downloadFloat32(gY))
        #expect(bfDiff < 1e-4, "BF16 decode diff=\(bfDiff)")
      }

      // 9. Metal 4 FP16/Atomic Grouped MoE Prefill (Q4_K / Q5_K) + Fused MoE Decode (Router+SGate+Down)
      do {
        let numExp = 4
        let topK = 2
        let hid = 256
        let inter = 512
        let mSeq = 18
        let gateExpBytes = try makeSyntheticQuantBytes(
          fmt: .ggmlQ4K, rows: numExp * inter, cols: hid, seed: 501)
        let upExpBytes = try makeSyntheticQuantBytes(
          fmt: .ggmlQ4K, rows: numExp * inter, cols: hid, seed: 502)
        let downExpBytes = try makeSyntheticQuantBytes(
          fmt: .ggmlQ5K, rows: numExp * hid, cols: inter, seed: 503)
        let gateStride = gateExpBytes.count / numExp
        let upStride = upExpBytes.count / numExp
        let downStride = downExpBytes.count / numExp

        let cGBuf = try cpu.allocate(bytes: gateExpBytes.count, usage: .weights)
        let gGBuf = try gpu.allocate(bytes: gateExpBytes.count, usage: .weights)
        let cUBuf = try cpu.allocate(bytes: upExpBytes.count, usage: .weights)
        let gUBuf = try gpu.allocate(bytes: upExpBytes.count, usage: .weights)
        let cDBuf = try cpu.allocate(bytes: downExpBytes.count, usage: .weights)
        let gDBuf = try gpu.allocate(bytes: downExpBytes.count, usage: .weights)
        try gateExpBytes.withUnsafeBytes {
          try cpu.upload($0, to: cGBuf, offset: 0)
          try gpu.upload($0, to: gGBuf, offset: 0)
        }
        try upExpBytes.withUnsafeBytes {
          try cpu.upload($0, to: cUBuf, offset: 0)
          try gpu.upload($0, to: gUBuf, offset: 0)
        }
        try downExpBytes.withUnsafeBytes {
          try cpu.upload($0, to: cDBuf, offset: 0)
          try gpu.upload($0, to: gDBuf, offset: 0)
        }
        defer {
          for b in [cGBuf, cUBuf, cDBuf] { cpu.release(b) }
          for b in [gGBuf, gUBuf, gDBuf] { gpu.release(b) }
        }

        let gGateMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: gGBuf, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ4K,
              byteOffset: 0),
            stride: gateStride, count: numExp))
        let gUpMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: gUBuf, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ4K,
              byteOffset: 0),
            stride: upStride, count: numExp))
        let gDownMat = try #require(
          ExpertMatrix(
            first: try MatrixWeightView(
              buffer: gDBuf, outFeatures: hid, inFeatures: inter, quantFormat: .ggmlQ5K,
              byteOffset: 0),
            stride: downStride, count: numExp))

        // Prefill Metal 4 Atomic MoE (合成重み d=0.25 でも活性化が FP16 表現域に収まる振幅を使用)
        let xPref: [Float] = (0..<(mSeq * hid)).map { Float(sin(Double($0) * 0.023)) * 0.005 }
        let logitsPref: [Float] = (0..<(mSeq * numExp)).map { Float(cos(Double($0) * 0.37)) }
        let gXP = try gpu.uploadFloat32(xPref, shape: TensorShape([mSeq, hid]))
        let gLP = try gpu.uploadFloat32(logitsPref, shape: TensorShape([mSeq, numExp]))
        let gTopkP = try gpu.allocate(bytes: mSeq * 2 * topK * 4, usage: .storage)
        let initAcc = [Float](repeating: 0.125, count: mSeq * hid)
        let gAccP = try gpu.uploadFloat32(initAcc, shape: TensorShape([mSeq, hid]))
        defer {
          for b in [gXP.buffer, gLP.buffer, gTopkP, gAccP.buffer] { gpu.release(b) }
        }
        try gpu.moeRouterTopKDevice(
          logits: gLP, topK: topK, normalizeWeights: true, outPacked: gTopkP)
        try gpu.forwardIndirectMoERoutedPrefill(
          input: gXP, gate: gGateMat, up: gUpMat, down: gDownMat, topkPacked: gTopkP, topK: topK,
          accum: gAccP)
        let gpuMoEPref = try gpu.downloadFloat32(gAccP)

        // CPU 参照計算
        let cLP = try cpu.uploadFloat32(logitsPref, shape: TensorShape([mSeq, numExp]))
        defer { cpu.release(cLP.buffer) }
        let routed = try cpu.moeRouterTopK(logits: cLP, topK: topK, normalizeWeights: true)
        var cpuMoEPref = initAcc
        for t in 0..<mSeq {
          let xRow = Array(xPref[(t * hid)..<((t + 1) * hid)])
          let cXRow = try cpu.uploadFloat32(xRow, shape: TensorShape([1, hid]))
          defer { cpu.release(cXRow.buffer) }
          for k in 0..<topK {
            let e = routed.indices[t * topK + k]
            let w = routed.weights[t * topK + k]
            let cGW = try MatrixWeightView(
              buffer: cGBuf, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ4K,
              byteOffset: e * gateStride)
            let cUW = try MatrixWeightView(
              buffer: cUBuf, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ4K,
              byteOffset: e * upStride)
            let cDW = try MatrixWeightView(
              buffer: cDBuf, outFeatures: hid, inFeatures: inter, quantFormat: .ggmlQ5K,
              byteOffset: e * downStride)
            let cG = try cpu.allocateTensor(shape: TensorShape([1, inter]))
            let cU = try cpu.allocateTensor(shape: TensorShape([1, inter]))
            let cA = try cpu.allocateTensor(shape: TensorShape([1, inter]))
            let cO = try cpu.allocateTensor(shape: TensorShape([1, hid]))
            defer {
              for b in [cG.buffer, cU.buffer, cA.buffer, cO.buffer] { cpu.release(b) }
            }
            try cpu.linear(input: cXRow, weight: cGW, output: cG)
            try cpu.linear(input: cXRow, weight: cUW, output: cU)
            try cpu.siluMul(gate: cG, up: cU, output: cA)
            try cpu.linear(input: cA, weight: cDW, output: cO)
            let outArr = try cpu.downloadFloat32(cO)
            for d in 0..<hid { cpuMoEPref[t * hid + d] += w * outArr[d] }
          }
        }
        let moePrefDiff = maxAbsDiff(cpuMoEPref, gpuMoEPref)
        let moePrefMag = max(Float(1.0), cpuMoEPref.map { abs($0) }.max() ?? 1.0)
        #expect(
          moePrefDiff / moePrefMag < 5e-3,
          "Metal 4 Atomic MoE Prefill rel=\(moePrefDiff / moePrefMag)")

        // Fused MoE Decode (linear_f32_decode_router_sgate_f32 + parallel-expert Q5_K down)
        let routerW: [Float] = (0..<(numExp * hid)).map { Float(sin(Double($0) * 0.041)) * 0.2 }
        let sGateW: [Float] = (0..<hid).map { Float(cos(Double($0) * 0.029)) * 0.2 }
        let sGateBytes = try makeSyntheticQuantBytes(
          fmt: .ggmlQ80, rows: inter, cols: hid, seed: 504)
        let sUpBytes = try makeSyntheticQuantBytes(
          fmt: .ggmlQ80, rows: inter, cols: hid, seed: 505)
        let sDownBytes = try makeSyntheticQuantBytes(
          fmt: .ggmlQ80, rows: hid, cols: inter, seed: 506)
        let gRWB = try gpu.uploadFloat32(routerW, shape: TensorShape([numExp, hid])).buffer
        let gSGWB = try gpu.uploadFloat32(sGateW, shape: TensorShape([1, hid])).buffer
        let gSGB = try gpu.allocate(bytes: sGateBytes.count, usage: .weights)
        let gSUB = try gpu.allocate(bytes: sUpBytes.count, usage: .weights)
        let gSDB = try gpu.allocate(bytes: sDownBytes.count, usage: .weights)
        try sGateBytes.withUnsafeBytes { try gpu.upload($0, to: gSGB, offset: 0) }
        try sUpBytes.withUnsafeBytes { try gpu.upload($0, to: gSUB, offset: 0) }
        try sDownBytes.withUnsafeBytes { try gpu.upload($0, to: gSDB, offset: 0) }
        let xDec = Array(xPref[0..<hid])
        let gXDec = try gpu.uploadFloat32(xDec, shape: TensorShape([1, hid]))
        defer {
          for b in [gRWB, gSGWB, gSGB, gSUB, gSDB, gXDec.buffer] { gpu.release(b) }
        }
        let gOutDec = try gpu.forwardIndirectMoEDecode(
          hiddenStates: gXDec,
          routerGate: try MatrixWeightView(
            buffer: gRWB, outFeatures: numExp, inFeatures: hid, quantFormat: .none(.float32),
            byteOffset: 0),
          sharedGateProj: try MatrixWeightView(
            buffer: gSGB, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ80, byteOffset: 0
          ),
          sharedUpProj: try MatrixWeightView(
            buffer: gSUB, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ80, byteOffset: 0
          ),
          sharedDownProj: try MatrixWeightView(
            buffer: gSDB, outFeatures: hid, inFeatures: inter, quantFormat: .ggmlQ80, byteOffset: 0
          ),
          sharedExpertGate: try MatrixWeightView(
            buffer: gSGWB, outFeatures: 1, inFeatures: hid, quantFormat: .none(.float32),
            byteOffset: 0),
          routedGate: gGateMat, routedUp: gUpMat, routedDown: gDownMat,
          topK: topK, normalizeWeights: true, preQuantizedInputQ81: nil)
        #expect(gOutDec != nil)
        if let gOutDec {
          defer { gpu.release(gOutDec.buffer) }
          let gpuDecArr = try gpu.downloadFloat32(gOutDec)
          #expect(gpuDecArr.allSatisfy { $0.isFinite })
          // CPU 参照 (routed + shared)
          let cXDec = try cpu.uploadFloat32(xDec, shape: TensorShape([1, hid]))
          let cRWB = try cpu.uploadFloat32(routerW, shape: TensorShape([numExp, hid])).buffer
          let cSGWB = try cpu.uploadFloat32(sGateW, shape: TensorShape([1, hid])).buffer
          let cSGB = try cpu.allocate(bytes: sGateBytes.count, usage: .weights)
          let cSUB = try cpu.allocate(bytes: sUpBytes.count, usage: .weights)
          let cSDB = try cpu.allocate(bytes: sDownBytes.count, usage: .weights)
          try sGateBytes.withUnsafeBytes { try cpu.upload($0, to: cSGB, offset: 0) }
          try sUpBytes.withUnsafeBytes { try cpu.upload($0, to: cSUB, offset: 0) }
          try sDownBytes.withUnsafeBytes { try cpu.upload($0, to: cSDB, offset: 0) }
          let cRL = try cpu.allocateTensor(shape: TensorShape([1, numExp]))
          let cSL = try cpu.allocateTensor(shape: TensorShape([1, 1]))
          let cSG = try cpu.allocateTensor(shape: TensorShape([1, inter]))
          let cSU = try cpu.allocateTensor(shape: TensorShape([1, inter]))
          let cSA = try cpu.allocateTensor(shape: TensorShape([1, inter]))
          let cSO = try cpu.allocateTensor(shape: TensorShape([1, hid]))
          defer {
            for b in [
              cXDec.buffer, cRWB, cSGWB, cSGB, cSUB, cSDB,
              cRL.buffer, cSL.buffer, cSG.buffer, cSU.buffer, cSA.buffer, cSO.buffer,
            ] { cpu.release(b) }
          }
          try cpu.linear(
            input: cXDec,
            weight: try MatrixWeightView(
              buffer: cRWB, outFeatures: numExp, inFeatures: hid, quantFormat: .none(.float32),
              byteOffset: 0), output: cRL)
          try cpu.linear(
            input: cXDec,
            weight: try MatrixWeightView(
              buffer: cSGWB, outFeatures: 1, inFeatures: hid, quantFormat: .none(.float32),
              byteOffset: 0), output: cSL)
          let decRouted = try cpu.moeRouterTopK(logits: cRL, topK: topK, normalizeWeights: true)
          try cpu.linear(
            input: cXDec,
            weight: try MatrixWeightView(
              buffer: cSGB, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ80,
              byteOffset: 0), output: cSG)
          try cpu.linear(
            input: cXDec,
            weight: try MatrixWeightView(
              buffer: cSUB, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ80,
              byteOffset: 0), output: cSU)
          try cpu.siluMul(gate: cSG, up: cSU, output: cSA)
          try cpu.linear(
            input: cSA,
            weight: try MatrixWeightView(
              buffer: cSDB, outFeatures: hid, inFeatures: inter, quantFormat: .ggmlQ80,
              byteOffset: 0), output: cSO)
          let sLogit = try cpu.downloadFloat32(cSL)[0]
          let sGateScale = 1.0 / (1.0 + exp(-sLogit))
          let sOutArr = try cpu.downloadFloat32(cSO)
          var cpuDecArr = sOutArr.map { $0 * sGateScale }
          for k in 0..<topK {
            let e = decRouted.indices[k]
            let w = decRouted.weights[k]
            let cG = try cpu.allocateTensor(shape: TensorShape([1, inter]))
            let cU = try cpu.allocateTensor(shape: TensorShape([1, inter]))
            let cA = try cpu.allocateTensor(shape: TensorShape([1, inter]))
            let cO = try cpu.allocateTensor(shape: TensorShape([1, hid]))
            defer { for b in [cG.buffer, cU.buffer, cA.buffer, cO.buffer] { cpu.release(b) } }
            try cpu.linear(
              input: cXDec,
              weight: try MatrixWeightView(
                buffer: cGBuf, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ4K,
                byteOffset: e * gateStride), output: cG)
            try cpu.linear(
              input: cXDec,
              weight: try MatrixWeightView(
                buffer: cUBuf, outFeatures: inter, inFeatures: hid, quantFormat: .ggmlQ4K,
                byteOffset: e * upStride), output: cU)
            try cpu.siluMul(gate: cG, up: cU, output: cA)
            try cpu.linear(
              input: cA,
              weight: try MatrixWeightView(
                buffer: cDBuf, outFeatures: hid, inFeatures: inter, quantFormat: .ggmlQ5K,
                byteOffset: e * downStride), output: cO)
            let outArr = try cpu.downloadFloat32(cO)
            for d in 0..<hid { cpuDecArr[d] += w * outArr[d] }
          }
          let decDiff = maxAbsDiff(cpuDecArr, gpuDecArr)
          let decMag = max(Float(1.0), cpuDecArr.map { abs($0) }.max() ?? 1.0)
          #expect(decDiff / decMag < 5e-3, "Fused MoE Decode rel=\(decDiff / decMag)")
        }
      }

      // 10. Zero-barrier Split-K GQA Stage 1 + 1-SG float4 Stage 2 (seq=1, pastLen=95, headDim=256, FP16 KV)
      do {
        let decPast = 95
        let decTotal = decPast + 1
        let nQH = 8
        let nKVH = 2
        let hDim = 256
        let qArr: [Float] = (0..<(nQH * hDim)).map { Float(sin(Double($0) * 0.013)) * 0.35 }
        let kArr: [Float] = (0..<(decTotal * nKVH * hDim)).map {
          Float(cos(Double($0) * 0.019)) * 0.35
        }
        let vArr: [Float] = (0..<(decTotal * nKVH * hDim)).map {
          Float(sin(Double($0) * 0.027)) * 0.35
        }
        let kF16 = kArr.map { Float16($0) }
        let vF16 = vArr.map { Float16($0) }
        let cQ = try cpu.uploadFloat32(qArr, shape: TensorShape([1, nQH, hDim]))
        let gQ = try gpu.uploadFloat32(qArr, shape: TensorShape([1, nQH, hDim]))
        let cK = try cpu.uploadFloat32(
          kF16.map { Float($0) }, shape: TensorShape([decTotal, nKVH, hDim]))
        let cV = try cpu.uploadFloat32(
          vF16.map { Float($0) }, shape: TensorShape([decTotal, nKVH, hDim]))
        let gKBuf = try gpu.allocate(bytes: kF16.count * 2, usage: .storage)
        let gVBuf = try gpu.allocate(bytes: vF16.count * 2, usage: .storage)
        try kF16.withUnsafeBytes { try gpu.upload($0, to: gKBuf, offset: 0) }
        try vF16.withUnsafeBytes { try gpu.upload($0, to: gVBuf, offset: 0) }
        let gK = try TensorView(
          buffer: gKBuf, shape: TensorShape([decTotal, nKVH, hDim]), dtype: .float16)
        let gV = try TensorView(
          buffer: gVBuf, shape: TensorShape([decTotal, nKVH, hDim]), dtype: .float16)
        let cO = try cpu.allocateTensor(shape: TensorShape([1, nQH, hDim]))
        let gO = try gpu.allocateTensor(shape: TensorShape([1, nQH, hDim]))
        defer {
          for b in [cQ.buffer, cK.buffer, cV.buffer, cO.buffer] { cpu.release(b) }
          for b in [gQ.buffer, gKBuf, gVBuf, gO.buffer] { gpu.release(b) }
        }
        let sc = 1.0 / sqrtf(Float(hDim))
        try cpu.causalGQAAttention(
          q: cQ, k: cK, v: cV, pastLen: decPast, scale: sc, output: cO)
        try gpu.causalGQAAttention(
          q: gQ, k: gK, v: gV, pastLen: decPast, scale: sc, output: gO)
        let skDiff = maxAbsDiff(try cpu.downloadFloat32(cO), try gpu.downloadFloat32(gO))
        #expect(skDiff < 1e-3, "Split-K GQA 1-SG Stage1+Stage2 skDiff=\(skDiff)")
      }
    #endif
  }
}
