import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 28-2 MTP seq=2..4 HC Up Q8_1 & Shared sX Fusion Tests")
  struct Phase28MTPHCUpQ81FusionTests {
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

    private func packQ6K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 210)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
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

    @Test("hyperConnectionUpSigmoidMulMeanWithQ81（Q8_0/Q6_K・seqLen=2..4）の FP32 と Q8_1 が参照実装と一致する")
    func testHCUpWithQ81Batch4MatchesReference() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)

      let hcCount = 4
      let inDim = 256
      let hiddenSize = 512
      let hcWidth = hcCount * hiddenSize
      let expectWave32Fused = gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled

      let formats: [(String, QuantFormat)] = [
        ("Q8_0", .ggmlQ80),
        ("Q6_K", .ggmlQ6K),
      ]
      for (fi, (label, fmt)) in formats.enumerated() {
        let wBytes =
          (fmt == .ggmlQ80)
          ? packQ80(hcWidth, inDim, seed: UInt64(28200 + fi))
          : packQ6K(hcWidth, inDim, seed: UInt64(28200 + fi))
        let wBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        defer { gpu.release(wBuf) }
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: wBuf, offset: 0) }
        let upWeight = try MatrixWeightView(
          buffer: wBuf, outFeatures: hcWidth, inFeatures: inDim, quantFormat: fmt, byteOffset: 0)

        for seqLen in [2, 3, 4] {
          for downScale in [Float(0.0), Float(0.25)] {
            let downHost = makeFloatData(
              seqLen * inDim, seed: UInt64(28210 + fi * 100 + seqLen), scale: 0.4)
            let normedHost = makeFloatData(
              seqLen * hcWidth, seed: UInt64(28220 + fi * 100 + seqLen), scale: 0.5)

            let downView = try gpu.uploadFloat32(
              downHost, shape: try TensorShape([seqLen, inDim]))
            let normedView = try gpu.uploadFloat32(
              normedHost, shape: try TensorShape([seqLen, hcWidth]))
            let refOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
            let fusedOut = try gpu.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
            defer {
              gpu.release(downView.buffer)
              gpu.release(normedView.buffer)
              gpu.release(refOut.buffer)
              gpu.release(fusedOut.buffer)
            }

            try gpu.hyperConnectionUpSigmoidMulMean(
              downInput: downView, downScale: downScale, upWeight: upWeight,
              normed: normedView, hcCount: hcCount, output: refOut)
            let qBufOpt = try gpu.hyperConnectionUpSigmoidMulMeanWithQ81(
              downInput: downView, downScale: downScale, upWeight: upWeight,
              normed: normedView, hcCount: hcCount, output: fusedOut)

            if !expectWave32Fused {
              #expect(qBufOpt == nil, "Non-Wave32 Lavapipe must fall back cleanly to nil")
              continue
            }
            let qBuf = try #require(qBufOpt)
            defer { gpu.release(qBuf) }

            let refFP32 = try gpu.downloadFloat32(refOut)
            let fusedFP32 = try gpu.downloadFloat32(fusedOut)
            let fp32Diff = maxAbsDiff(refFP32, fusedFP32)
            #expect(
              fp32Diff < 1e-4,
              "\(label) seq=\(seqLen) scale=\(downScale) FP32 diff=\(fp32Diff)")

            // 同時出力 Q8_1 が quantizeInputQ81 とビット完全一致することを検証する。
            let refQ81 = try gpu.quantizeInputQ81(
              input: fusedOut, rows: seqLen, inDim: hiddenSize)
            defer { gpu.release(refQ81) }
            var fusedQBytes = [UInt8](repeating: 0, count: seqLen * (hiddenSize / 32) * 40)
            var refQBytes = [UInt8](repeating: 0, count: seqLen * (hiddenSize / 32) * 40)
            try fusedQBytes.withUnsafeMutableBytes {
              try gpu.download(from: qBuf, offset: 0, into: $0)
            }
            try refQBytes.withUnsafeMutableBytes {
              try gpu.download(from: refQ81, offset: 0, into: $0)
            }
            #expect(
              fusedQBytes == refQBytes,
              "\(label) seq=\(seqLen) scale=\(downScale) Q8_1 must match quantizeInputQ81 bit-exact"
            )
          }
        }
      }
    }
  }
#endif
