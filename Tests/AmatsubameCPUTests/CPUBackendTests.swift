import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

@Suite("ComputeBackend と CPUBackend 基本演算")
struct CPUBackendTests {
  private func assertClose(_ actual: [Float], _ expected: [Float], tolerance: Float = 1e-5) {
    #expect(actual.count == expected.count)
    for i in 0..<min(actual.count, expected.count) {
      #expect(abs(actual[i] - expected[i]) <= tolerance)
    }
  }

  @Test("バッファの確保・転送・解放と不正ハンドル・範囲外エラーを検証する")
  func bufferLifecycleAndBounds() throws {
    let backend = CPUBackend()
    #expect(backend.capabilities.maxKernelTier == .baselineCompute)

    let shape = try TensorShape([4])
    let view = try backend.uploadFloat32([1.0, -2.5, 3.25, 0.0], shape: shape)
    #expect(try backend.downloadFloat32(view) == [1.0, -2.5, 3.25, 0.0])

    // 範囲外オフセットは拒否される
    #expect(throws: BackendError.self) {
      _ = try TensorView(buffer: view.buffer, shape: shape, dtype: .float32, byteOffset: 4)
    }

    // 解放済みバッファへのアクセスはエラーになる
    backend.release(view.buffer)
    #expect(throws: BackendError.self) {
      _ = try backend.downloadFloat32(view)
    }
  }

  @Test("RMSNorm が標準・Qwen4 (1+weight)・グループ分割モードで正確である")
  func rmsNormVariants() throws {
    let backend = CPUBackend()

    // x = [3, 4], rms = sqrt((9+16)/2) = sqrt(12.5)
    let x = try backend.uploadFloat32([3.0, 4.0], shape: try TensorShape([1, 2]))
    let w = try backend.uploadFloat32([0.5, -0.25], shape: try TensorShape([2]))
    let out = try backend.allocateTensor(shape: try TensorShape([1, 2]))

    // Qwen4 モード: weightOffset = 1.0 -> scale = [1.5, 0.75]
    try backend.rmsNorm(
      input: x,
      weight: w,
      eps: 1e-6,
      weightOffset: 1.0,
      groupSize: nil,
      output: out
    )
    let invRms = 1.0 / sqrtf(12.5 + 1e-6)
    assertClose(
      try backend.downloadFloat32(out),
      [3.0 * invRms * 1.5, 4.0 * invRms * 0.75]
    )

    // グループ分割モード（hc_norm 相当: 2 ストリーム x 2 次元）
    let gx = try backend.uploadFloat32([1.0, 1.0, 2.0, 2.0], shape: try TensorShape([1, 4]))
    let gw = try backend.uploadFloat32([0.0, 0.0, 0.0, 0.0], shape: try TensorShape([4]))
    let gout = try backend.allocateTensor(shape: try TensorShape([1, 4]))
    try backend.rmsNorm(
      input: gx,
      weight: gw,
      eps: 1e-6,
      weightOffset: 1.0,
      groupSize: 2,
      output: gout
    )
    // 各グループが独立に正規化されるため全要素が 1.0 になる
    assertClose(try backend.downloadFloat32(gout), [1.0, 1.0, 1.0, 1.0], tolerance: 1e-4)
  }

  @Test("Linear が F32・BF16・FP16 重みで GEMV/GEMM を正確に計算する")
  func linearAcrossFloatDTypes() throws {
    let backend = CPUBackend()
    // X: [2, 3], W: [2, 3] -> Y = X * W^T: [2, 2]
    let x = try backend.uploadFloat32(
      [1.0, 2.0, 3.0, -1.0, 0.5, 2.0],
      shape: try TensorShape([2, 3])
    )
    let wFloats: [Float] = [1.0, 0.0, -1.0, 2.0, 4.0, 0.5]
    let expected: [Float] = [-2.0, 11.5, -3.0, 1.0]

    // F32 重み
    let wf32 = try backend.uploadFloat32(wFloats, shape: try TensorShape([2, 3]), usage: .weights)
    let matF32 = try MatrixWeightView(
      buffer: wf32.buffer,
      outFeatures: 2,
      inFeatures: 3,
      quantFormat: .none(.float32)
    )
    let y = try backend.allocateTensor(shape: try TensorShape([2, 2]))
    try backend.linear(input: x, weight: matF32, output: y)
    assertClose(try backend.downloadFloat32(y), expected)

    // BF16 重み
    let bf16Bytes = wFloats.flatMap { value -> [UInt8] in
      let bits = BFloat16Bits(value).bitPattern.littleEndian
      return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
    }
    let bf16Buf = try backend.allocate(bytes: bf16Bytes.count, usage: .weights)
    try bf16Bytes.withUnsafeBytes { try backend.upload($0, to: bf16Buf, offset: 0) }
    let matBF16 = try MatrixWeightView(
      buffer: bf16Buf,
      outFeatures: 2,
      inFeatures: 3,
      quantFormat: .none(.bfloat16)
    )
    try backend.linear(input: x, weight: matBF16, output: y)
    assertClose(try backend.downloadFloat32(y), expected)

    // FP16 重み
    let f16Bytes = wFloats.flatMap { value -> [UInt8] in
      let bits = Float16Bits(value).bitPattern.littleEndian
      return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
    }
    let f16Buf = try backend.allocate(bytes: f16Bytes.count, usage: .weights)
    try f16Bytes.withUnsafeBytes { try backend.upload($0, to: f16Buf, offset: 0) }
    let matF16 = try MatrixWeightView(
      buffer: f16Buf,
      outFeatures: 2,
      inFeatures: 3,
      quantFormat: .none(.float16)
    )
    try backend.linear(input: x, weight: matF16, output: y)
    assertClose(try backend.downloadFloat32(y), expected)
  }

  @Test("Linear が量子化重み（Q8_0・IQ4_NL）をオンザフライ展開して GEMV 計算できる")
  func linearWithQuantizedWeights() throws {
    let backend = CPUBackend()
    // X: [1, 32], W: [2, 32]
    let xValues: [Float] = (0..<32).map { Float($0 + 1) * 0.1 }
    let wRow0: [Float] = (0..<32).map { Float($0 - 16) * 0.25 }
    let wRow1: [Float] = (0..<32).map { Float(16 - $0) * 0.125 }
    let wAll = wRow0 + wRow1

    var expected0: Float = 0
    var expected1: Float = 0
    for i in 0..<32 {
      expected0 += xValues[i] * wRow0[i]
      expected1 += xValues[i] * wRow1[i]
    }

    let x = try backend.uploadFloat32(xValues, shape: try TensorShape([1, 32]))
    let y = try backend.allocateTensor(shape: try TensorShape([1, 2]))

    // Q8_0
    let q8Bytes = try GGMLDequantizer.quantizeQ80(wAll)
    let q8Buf = try backend.allocate(bytes: q8Bytes.count, usage: .weights)
    try q8Bytes.withUnsafeBytes { try backend.upload($0, to: q8Buf, offset: 0) }
    let q8Mat = try MatrixWeightView(
      buffer: q8Buf,
      outFeatures: 2,
      inFeatures: 32,
      quantFormat: .ggmlQ80
    )
    try backend.linear(input: x, weight: q8Mat, output: y)
    let q8Out = try backend.downloadFloat32(y)
    #expect(abs(q8Out[0] - expected0) < 0.5)
    #expect(abs(q8Out[1] - expected1) < 0.5)

    // IQ4_NL
    let iq4Bytes = try GGMLDequantizer.quantizeIQ4NL(wAll)
    let iq4Buf = try backend.allocate(bytes: iq4Bytes.count, usage: .weights)
    try iq4Bytes.withUnsafeBytes { try backend.upload($0, to: iq4Buf, offset: 0) }
    let iq4Mat = try MatrixWeightView(
      buffer: iq4Buf,
      outFeatures: 2,
      inFeatures: 32,
      quantFormat: .ggmlIQ4NL
    )
    try backend.linear(input: x, weight: iq4Mat, output: y)
    let iq4Out = try backend.downloadFloat32(y)
    #expect(abs(iq4Out[0] - expected0) < 3.0)
    #expect(abs(iq4Out[1] - expected1) < 3.0)
  }

  @Test("Softmax・SiLU・Sigmoid・SwiGLU・要素演算と数値安定性を検証する")
  func activationsAndElementwiseOps() throws {
    let backend = CPUBackend()
    let shape = try TensorShape([1, 3])

    // 極端に大きいロジットでもオーバーフローせず合計 1.0 になる
    let logits = try backend.uploadFloat32([1000.0, 1001.0, 999.0], shape: shape)
    let probs = try backend.allocateTensor(shape: shape)
    try backend.softmax(input: logits, output: probs)
    let p = try backend.downloadFloat32(probs)
    #expect(p.allSatisfy { $0.isFinite && $0 > 0 })
    #expect(abs(p.reduce(0, +) - 1.0) < 1e-6)
    #expect(p[1] > p[0] && p[0] > p[2])

    // SwiGLU: silu(0) * 5 = 0, silu(2) * 3 = (2 / (1 + exp(-2))) * 3
    let gate = try backend.uploadFloat32([0.0, 2.0, -1.0], shape: shape)
    let up = try backend.uploadFloat32([5.0, 3.0, 4.0], shape: shape)
    let swiglu = try backend.allocateTensor(shape: shape)
    try backend.siluMul(gate: gate, up: up, output: swiglu)
    let expectedSwiGLU: [Float] = [
      0.0,
      (2.0 / (1.0 + expf(-2.0))) * 3.0,
      (-1.0 / (1.0 + expf(1.0))) * 4.0,
    ]
    assertClose(try backend.downloadFloat32(swiglu), expectedSwiGLU)

    // Add / Mul / Sigmoid
    let out = try backend.allocateTensor(shape: shape)
    try backend.elementwiseAdd(lhs: gate, rhs: up, output: out)
    assertClose(try backend.downloadFloat32(out), [5.0, 5.0, 3.0])

    try backend.elementwiseMul(lhs: gate, rhs: up, output: out)
    assertClose(try backend.downloadFloat32(out), [0.0, 6.0, -4.0])

    try backend.sigmoid(input: gate, output: out)
    assertClose(
      try backend.downloadFloat32(out),
      [0.5, 1.0 / (1.0 + expf(-2.0)), 1.0 / (1.0 + expf(1.0))]
    )
  }

  @Test("EmbeddingLookup と Partial RoPE の幾何学的不変条件を検証する")
  func embeddingAndPartialRoPE() throws {
    let backend = CPUBackend()

    let table = try backend.uploadFloat32(
      [10, 11, 20, 21, 30, 31],
      shape: try TensorShape([3, 2]),
      usage: .weights
    )
    let embOut = try backend.allocateTensor(shape: try TensorShape([2, 2]))
    try backend.embeddingLookup(table: table, tokenIds: [2, 0], output: embOut)
    assertClose(try backend.downloadFloat32(embOut), [30, 31, 10, 11])

    #expect(throws: BackendError.tokenIndexOutOfRange(tokenId: 3, vocabSize: 3)) {
      try backend.embeddingLookup(table: table, tokenIds: [3, 0], output: embOut)
    }

    // Partial RoPE: [seqLen=2, numHeads=1, headDim=4], rotaryDim=2
    // pos=0 は恒等変換、pos=1 は先頭 2 次元だけ回転し、末尾 2 次元は不変かつノルム保存
    let q = try backend.uploadFloat32(
      [1.0, 0.0, 7.0, -3.0, 1.0, 0.0, 7.0, -3.0],
      shape: try TensorShape([2, 1, 4])
    )
    let rotated = try backend.allocateTensor(shape: try TensorShape([2, 1, 4]))
    try backend.applyPartialRoPE(
      tensor: q,
      positions: [0, 1],
      rotaryDim: 2,
      ropeTheta: 10_000.0,
      output: rotated
    )
    let r = try backend.downloadFloat32(rotated)
    assertClose(Array(r[0..<4]), [1.0, 0.0, 7.0, -3.0])
    assertClose(Array(r[4..<8]), [cosf(1.0), sinf(1.0), 7.0, -3.0])
  }

  @Test("複数タスクから同時に CPUBackend 演算を実行してもデータ競合しない")
  func concurrentBackendExecution() async throws {
    let backend = CPUBackend()
    let weight = try backend.uploadFloat32(
      [1.0, 2.0, 3.0, 4.0],
      shape: try TensorShape([2, 2]),
      usage: .weights
    )
    let mat = try MatrixWeightView(
      buffer: weight.buffer,
      outFeatures: 2,
      inFeatures: 2,
      quantFormat: .none(.float32)
    )

    try await withThrowingTaskGroup(of: [Float].self) { group in
      for taskIndex in 0..<8 {
        let scale = Float(taskIndex + 1)
        group.addTask {
          let x = try backend.uploadFloat32([scale, scale], shape: try TensorShape([1, 2]))
          let y = try backend.allocateTensor(shape: try TensorShape([1, 2]))
          try backend.linear(input: x, weight: mat, output: y)
          let result = try backend.downloadFloat32(y)
          backend.release(x.buffer)
          backend.release(y.buffer)
          return result
        }
      }
      var sumFirst: Float = 0
      for try await values in group {
        #expect(values.count == 2)
        sumFirst += values[0]
      }
      // sum_{k=1..8} 3k = 3 * 36 = 108
      #expect(abs(sumFirst - 108.0) < 1e-4)
    }
  }
}
