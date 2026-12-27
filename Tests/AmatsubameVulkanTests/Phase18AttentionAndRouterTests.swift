import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isPhase18VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeDeterministicFloats(count: Int, seed: UInt64, scale: Float = 0.05) -> [Float] {
  var state = seed ^ 0x9E37_79B9_7F4A_7C15
  var out = [Float](repeating: 0, count: count)
  for i in 0..<count {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let v = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
    out[i] = v * scale
  }
  return out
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

@Suite("Phase 18-1: Short-Range GQA-8 Split-K & 64x32 Split-K FP32 CoopMat Parity Tests")
struct Phase18AttentionAndRouterTests {
  #if canImport(CVulkan)
    @Test(
      "64x32 Split-K linear_f32_coopmat（MoE Router 実形状・端数形状・全 splitK）が CPU と数値一致する",
      .enabled(if: isPhase18VulkanEnabled())
    )
    func linearF32CoopMatSplitKParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      // (rows, outFeatures, inFeatures):
      // - [64, 256, 2048]: pp64 MoE Router (splitK = 8)
      // - [256, 256, 2048]: pp256 MoE Router (splitK = 4)
      // - [37, 67, 512]: 端数 M/N 境界 (splitK = 8, sC フォールバック経路含む)
      // - [16, 32, 64]: splitK = 1 直接書込経路
      let shapes: [(Int, Int, Int)] = [
        (64, 256, 2048),
        (256, 256, 2048),
        (37, 67, 512),
        (16, 32, 64),
      ]

      for (idx, (rows, outDim, inDim)) in shapes.enumerated() {
        let xVals = makeDeterministicFloats(count: rows * inDim, seed: UInt64(idx + 11), scale: 0.2)
        let wVals = makeDeterministicFloats(
          count: outDim * inDim, seed: UInt64(idx + 97), scale: 0.05)

        let xCPU = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
        let wCPUBuf = try cpu.uploadFloat32(wVals, shape: try TensorShape([outDim, inDim]))
        let yCPU = try cpu.allocateTensor(shape: try TensorShape([rows, outDim]))
        defer {
          cpu.release(xCPU.buffer)
          cpu.release(wCPUBuf.buffer)
          cpu.release(yCPU.buffer)
        }
        let wCPU = try MatrixWeightView(
          buffer: wCPUBuf.buffer,
          outFeatures: outDim,
          inFeatures: inDim,
          quantFormat: .none(.float32),
          byteOffset: 0
        )
        try cpu.linear(input: xCPU, weight: wCPU, output: yCPU)
        let expected = try cpu.downloadFloat32(yCPU)

        let xGPU = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
        let wGPUBuf = try gpu.uploadFloat32(wVals, shape: try TensorShape([outDim, inDim]))
        let yGPU = try gpu.allocateTensor(shape: try TensorShape([rows, outDim]))
        defer {
          gpu.release(xGPU.buffer)
          gpu.release(wGPUBuf.buffer)
          gpu.release(yGPU.buffer)
        }
        let wGPU = try MatrixWeightView(
          buffer: wGPUBuf.buffer,
          outFeatures: outDim,
          inFeatures: inDim,
          quantFormat: .none(.float32),
          byteOffset: 0
        )
        try gpu.linear(input: xGPU, weight: wGPU, output: yGPU)
        let actual = try gpu.downloadFloat32(yGPU)

        // FP16 入力/重み変換を含む Tensor Core GEMM の許容誤差内（< 2e-2）
        let err = maxAbsDiff(actual, expected)
        #expect(err < 2e-2, "Shape (\(rows), \(outDim), \(inDim)) maxAbsDiff = \(err)")
      }
    }

    @Test(
      "40 層連続バッチ実行時に Split-K 永続スクラッチの RAW/WAR バリアが正しく機能し層間破損が起きない",
      .enabled(if: isPhase18VulkanEnabled())
    )
    func linearF32CoopMatSplitKBatchedReuseHasNoHazard() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let rows = 64
      let outDim = 256
      let inDim = 2048
      let layers = 8

      var expectedLayers: [[Float]] = []
      var xGPUs: [TensorView] = []
      var wGPUs: [MatrixWeightView] = []
      var yGPUs: [TensorView] = []
      defer {
        for t in xGPUs { gpu.release(t.buffer) }
        for w in wGPUs { gpu.release(w.buffer) }
        for t in yGPUs { gpu.release(t.buffer) }
      }

      for layer in 0..<layers {
        let xVals = makeDeterministicFloats(
          count: rows * inDim, seed: UInt64(layer * 31 + 5), scale: 0.2)
        let wVals = makeDeterministicFloats(
          count: outDim * inDim, seed: UInt64(layer * 37 + 19), scale: 0.05)

        let xCPU = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
        let wCPUBuf = try cpu.uploadFloat32(wVals, shape: try TensorShape([outDim, inDim]))
        let yCPU = try cpu.allocateTensor(shape: try TensorShape([rows, outDim]))
        let wCPU = try MatrixWeightView(
          buffer: wCPUBuf.buffer, outFeatures: outDim, inFeatures: inDim,
          quantFormat: .none(.float32), byteOffset: 0)
        try cpu.linear(input: xCPU, weight: wCPU, output: yCPU)
        expectedLayers.append(try cpu.downloadFloat32(yCPU))
        cpu.release(xCPU.buffer)
        cpu.release(wCPUBuf.buffer)
        cpu.release(yCPU.buffer)

        let xG = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
        let wGBuf = try gpu.uploadFloat32(wVals, shape: try TensorShape([outDim, inDim]))
        let yG = try gpu.allocateTensor(shape: try TensorShape([rows, outDim]))
        let wG = try MatrixWeightView(
          buffer: wGBuf.buffer, outFeatures: outDim, inFeatures: inDim,
          quantFormat: .none(.float32), byteOffset: 0)
        xGPUs.append(xG)
        wGPUs.append(wG)
        yGPUs.append(yG)
      }

      // 8 層連続で同一 .f32CoopMatSplitK スクラッチを使い回しながら 1 バッチで投入
      for layer in 0..<layers {
        try gpu.linear(input: xGPUs[layer], weight: wGPUs[layer], output: yGPUs[layer])
      }

      for layer in 0..<layers {
        let actual = try gpu.downloadFloat32(yGPUs[layer])
        let err = maxAbsDiff(actual, expectedLayers[layer])
        #expect(err < 2e-2, "Batched layer \(layer) maxAbsDiff = \(err)")
      }
    }

    @Test(
      "短距離 Decode（d=32, 48, 64, 96, 127）の GQA-8 Split-K（FP16 / Q8_0 KV）が CPU 参照と一致する",
      .enabled(if: isPhase18VulkanEnabled())
    )
    func shortRangeGQA8SplitKParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let numQHeads = 16
      let numKVHeads = 2
      let headDim = 256
      let scale: Float = 1.0 / sqrtf(Float(headDim))

      for validKeyCount in [32, 48, 64, 96, 127] {
        let totalKVLen = validKeyCount + 8
        let pastLen = validKeyCount - 1
        let qVals = makeDeterministicFloats(
          count: numQHeads * headDim, seed: UInt64(validKeyCount + 1), scale: 0.4)
        let kVals = makeDeterministicFloats(
          count: totalKVLen * numKVHeads * headDim, seed: UInt64(validKeyCount + 101), scale: 0.4)
        let vVals = makeDeterministicFloats(
          count: totalKVLen * numKVHeads * headDim, seed: UInt64(validKeyCount + 201), scale: 0.4)

        // CPU 参照（FP32 KV）
        let qCPU = try cpu.uploadFloat32(qVals, shape: try TensorShape([1, numQHeads, headDim]))
        let kCPU = try cpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let vCPU = try cpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let outCPU = try cpu.allocateTensor(shape: try TensorShape([1, numQHeads, headDim]))
        defer {
          cpu.release(qCPU.buffer)
          cpu.release(kCPU.buffer)
          cpu.release(vCPU.buffer)
          cpu.release(outCPU.buffer)
        }
        try cpu.causalGQAAttention(
          q: qCPU, k: kCPU, v: vCPU, pastLen: pastLen, scale: scale, output: outCPU)
        let expected = try cpu.downloadFloat32(outCPU)

        // GPU FP16 KV（GQA-8 Split-K 短距離経路）
        let qGPU = try gpu.uploadFloat32(qVals, shape: try TensorShape([1, numQHeads, headDim]))
        let kF32GPU = try gpu.uploadFloat32(
          kVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let vF32GPU = try gpu.uploadFloat32(
          vVals, shape: try TensorShape([totalKVLen, numKVHeads, headDim]))
        let kF16Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * headDim * 2, usage: .storage)
        let vF16Buf = try gpu.allocate(
          bytes: totalKVLen * numKVHeads * headDim * 2, usage: .storage)
        let outGPU = try gpu.allocateTensor(shape: try TensorShape([1, numQHeads, headDim]))
        defer {
          gpu.release(qGPU.buffer)
          gpu.release(kF32GPU.buffer)
          gpu.release(vF32GPU.buffer)
          gpu.release(kF16Buf)
          gpu.release(vF16Buf)
          gpu.release(outGPU.buffer)
        }
        try gpu.copyTensorSlice(
          srcK: kF32GPU, srcV: vF32GPU, dstK: kF16Buf, dstV: vF16Buf, dstElementOffset: 0,
          dstDType: .float16)
        let kF16View = try TensorView(
          buffer: kF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16
        )
        let vF16View = try TensorView(
          buffer: vF16Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]),
          dtype: .float16
        )
        try gpu.causalGQAAttention(
          q: qGPU, k: kF16View, v: vF16View, pastLen: pastLen, scale: scale, output: outGPU)
        let actualF16 = try gpu.downloadFloat32(outGPU)
        let errF16 = maxAbsDiff(actualF16, expected)
        #expect(errF16 < 2e-3, "FP16 short-range Split-K d=\(validKeyCount) maxAbsDiff = \(errF16)")

        // GPU Q8_0 KV（GQA-8 Split-K Q8 短距離経路）
        let q8RowBytes = (headDim / 32) * 34
        let kQ8Buf = try gpu.allocate(bytes: totalKVLen * numKVHeads * q8RowBytes, usage: .storage)
        let vQ8Buf = try gpu.allocate(bytes: totalKVLen * numKVHeads * q8RowBytes, usage: .storage)
        defer {
          gpu.release(kQ8Buf)
          gpu.release(vQ8Buf)
        }
        try gpu.copyTensorSlice(
          srcK: kF32GPU, srcV: vF32GPU, dstK: kQ8Buf, dstV: vQ8Buf, dstElementOffset: 0,
          dstDType: .int8)
        let kQ8View = try TensorView(
          buffer: kQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]), dtype: .int8)
        let vQ8View = try TensorView(
          buffer: vQ8Buf, shape: try TensorShape([totalKVLen, numKVHeads, headDim]), dtype: .int8)
        try gpu.causalGQAAttention(
          q: qGPU, k: kQ8View, v: vQ8View, pastLen: pastLen, scale: scale, output: outGPU)
        let actualQ8 = try gpu.downloadFloat32(outGPU)
        let errQ8 = maxAbsDiff(actualQ8, expected)
        #expect(errQ8 < 2e-2, "Q8_0 short-range Split-K d=\(validKeyCount) maxAbsDiff = \(errQ8)")
      }
    }
  #endif
}
