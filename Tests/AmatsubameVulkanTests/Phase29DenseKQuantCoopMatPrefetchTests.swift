import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isPhase29VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makePhase29Floats(count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
  var state = seed ^ 0x9E37_79B9_7F4A_7C15
  var out = [Float](repeating: 0, count: count)
  for i in 0..<count {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let v = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
    out[i] = v * scale
  }
  return out
}

private func makePhase29KQuantBytes(
  format: QuantFormat, outDim: Int, inDim: Int, seed: UInt64, leadingPadding: Int = 0
) -> Data {
  let blocksPerRow = inDim / 256
  let blockBytes: Int
  switch format {
  case .ggmlQ4K: blockBytes = 144
  case .ggmlQ5K: blockBytes = 176
  case .ggmlQ6K: blockBytes = 210
  default: fatalError("Unsupported format")
  }
  let rowBytes = blocksPerRow * blockBytes
  var data = Data(count: leadingPadding + outDim * rowBytes)
  var state = seed ^ 0xD1B5_4A32_D192_ED03
  data.withUnsafeMutableBytes { raw in
    let ptr = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
    for row in 0..<outDim {
      for blk in 0..<blocksPerRow {
        let base = leadingPadding + row * rowBytes + blk * blockBytes
        switch format {
        case .ggmlQ4K:
          // d = Float16(0.002), dmin = Float16(0.001)
          ptr[base + 0] = 0x18
          ptr[base + 1] = 0x18
          ptr[base + 2] = 0x18
          ptr[base + 3] = 0x14
          for s in 0..<12 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            // 上位 2 bit (0xC0) も含めて subPair >= 2 の 6-bit スケール復元を検証する。
            ptr[base + 4 + s] = UInt8(truncatingIfNeeded: state >> 56)
          }
          for q in 0..<128 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 16 + q] = UInt8(truncatingIfNeeded: state >> 56)
          }
        case .ggmlQ5K:
          ptr[base + 0] = 0x18
          ptr[base + 1] = 0x18
          ptr[base + 2] = 0x18
          ptr[base + 3] = 0x14
          for s in 0..<12 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 4 + s] = UInt8(truncatingIfNeeded: state >> 56)
          }
          for qh in 0..<32 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 16 + qh] = UInt8(truncatingIfNeeded: state >> 56)
          }
          for qs in 0..<128 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + 48 + qs] = UInt8(truncatingIfNeeded: state >> 56)
          }
        case .ggmlQ6K:
          for i in 0..<192 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            ptr[base + i] = UInt8(truncatingIfNeeded: state >> 56)
          }
          for sc in 0..<16 {
            state = state &* 6_364_136_223_846_793_005 &+ 1
            let v = Int8(bitPattern: UInt8((state >> 48) & 0x1F)) &- 16
            ptr[base + 192 + sc] = UInt8(bitPattern: v)
          }
          ptr[base + 208] = 0x18
          ptr[base + 209] = 0x14
        default:
          break
        }
      }
    }
  }
  return data
}

@Suite("Phase 29-1: Dense K-Quant CoopMat BK=64 & MMA Prefetch Tests")
struct Phase29DenseKQuantCoopMatPrefetchTests {
  #if canImport(CVulkan)
    @Test(
      "Dense Q4_K/Q5_K/Q6_K BK=64 + TILE_N=32 4スレッド/行 + MMA 先読が多スーパーブロック・端数・非ゼロオフセットで CPU と一致する",
      .enabled(if: isPhase29VulkanEnabled())
    )
    func multiSuperBlockAndOffsetParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let formats: [QuantFormat] = [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K]
      // (rows, outDim, inDim, q6kByteOffset, k4k5ByteOffset):
      // - (256, 512, 1024): 4 SB = 16 prefetch steps, TILE_N=32 (tileCount64 = 4*8 = 32 < 64)
      // - (128, 2048, 1024): 4 SB = 16 prefetch steps, TILE_N=64 (tileCount64 = 2*32 = 64 >= 64)
      // - (65, 97, 256): 1 SB = 4 steps, 端数 M/N (validN=false 混在) + 非ゼロオフセット
      // - (19, 512, 2048): 8 SB + Split-K 経路 (rows=19 で小タイル) + Q6_K 非4B境界オフセット
      let cases: [(Int, Int, Int, Int, Int)] = [
        (256, 512, 1024, 2, 16),
        (128, 2048, 1024, 0, 0),
        (65, 97, 256, 6, 32),
        (19, 512, 2048, 2, 16),
      ]

      for (fIdx, format) in formats.enumerated() {
        for (cIdx, (rows, outDim, inDim, q6Off, k45Off)) in cases.enumerated() {
          let byteOffset = (format == .ggmlQ6K) ? q6Off : k45Off
          let seed = UInt64(2900 + fIdx * 100 + cIdx * 17)
          let xVals = makePhase29Floats(count: rows * inDim, seed: seed, scale: 0.25)
          let wBytes = makePhase29KQuantBytes(
            format: format, outDim: outDim, inDim: inDim, seed: seed + 555,
            leadingPadding: byteOffset)

          let xCPU = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
          let wCPUBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
          let yCPU = try cpu.allocateTensor(shape: try TensorShape([rows, outDim]))
          defer {
            cpu.release(xCPU.buffer)
            cpu.release(wCPUBuf)
            cpu.release(yCPU.buffer)
          }
          try wBytes.withUnsafeBytes { try cpu.upload($0, to: wCPUBuf, offset: 0) }
          let wCPU = try MatrixWeightView(
            buffer: wCPUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: byteOffset)
          try cpu.linear(input: xCPU, weight: wCPU, output: yCPU)
          let expected = try cpu.downloadFloat32(yCPU)

          let xGPU = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inDim]))
          let wGPUBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
          let yGPU = try gpu.allocateTensor(shape: try TensorShape([rows, outDim]))
          defer {
            gpu.release(xGPU.buffer)
            gpu.release(wGPUBuf)
            gpu.release(yGPU.buffer)
          }
          try wBytes.withUnsafeBytes { try gpu.upload($0, to: wGPUBuf, offset: 0) }
          let wGPU = try MatrixWeightView(
            buffer: wGPUBuf, outFeatures: outDim, inFeatures: inDim, quantFormat: format,
            byteOffset: byteOffset)
          try gpu.linear(input: xGPU, weight: wGPU, output: yGPU)
          let actual = try gpu.downloadFloat32(yGPU)

          var maxErr: Float = 0
          for i in 0..<expected.count {
            let d = abs(actual[i] - expected[i])
            if d > maxErr { maxErr = d }
          }
          #expect(
            maxErr < 4e-2,
            "\(format.displayName) case (\(rows), \(outDim), \(inDim), off=\(byteOffset)) maxErr = \(maxErr)"
          )
        }
      }
    }
  #endif
}
