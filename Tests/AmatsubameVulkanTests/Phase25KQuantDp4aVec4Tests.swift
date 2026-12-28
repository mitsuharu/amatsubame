import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 25-4 K-Quant dp4a 128-bit uvec4 2-Col GEMV Tests")
  struct Phase25KQuantDp4aVec4Tests {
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

    @Test("linear_q4_k/q5_k_dp4a_2col（rows=1..4・奇数末尾列・16B境界＆非16Bフォールバック）が CPU と一致")
    func kQuantDp4a2ColVec4MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let formats: [(QuantFormat, (Int, Int, UInt64) -> [UInt8])] = [
        (.ggmlQ4K, packQ4K),
        (.ggmlQ5K, packQ5K),
      ]
      // rows = 1（Decode）, 3（MTP d=2）, 4（MTP d=3）、奇数末尾列 outF = 1025、
      // byteOffset = 16（uvec4 2col 経路）および 4（1col フォールバック経路）を網羅検証する。
      let cases: [(Int, Int, Int, Int)] = [
        (1, 1025, 512, 0),
        (1, 1025, 768, 16),
        (3, 1025, 512, 16),
        (4, 1024, 512, 0),
        (1, 1024, 512, 4),
      ]
      for (fIdx, (fmt, packer)) in formats.enumerated() {
        for (cIdx, (rows, outF, inF, padBytes)) in cases.enumerated() {
          let xVals = makeFloatData(rows * inF, seed: UInt64(5100 + fIdx * 100 + cIdx))
          let rawW = packer(outF, inF, UInt64(5200 + fIdx * 100 + cIdx))
          var paddedW = [UInt8](repeating: 0, count: padBytes)
          paddedW.append(contentsOf: rawW)

          let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
          let gpuWBuf = try gpu.allocate(bytes: paddedW.count, usage: .weights)
          try paddedW.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
          let gpuW = try MatrixWeightView(
            buffer: gpuWBuf, outFeatures: outF, inFeatures: inF,
            quantFormat: fmt, byteOffset: padBytes)
          let gpuY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
          defer {
            gpu.release(gpuX.buffer)
            gpu.release(gpuWBuf)
            gpu.release(gpuY.buffer)
          }
          try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
          let gpuOut = try gpu.downloadFloat32(gpuY)

          let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
          let cpuWBuf = try cpu.allocate(bytes: paddedW.count, usage: .weights)
          try paddedW.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
          let cpuW = try MatrixWeightView(
            buffer: cpuWBuf, outFeatures: outF, inFeatures: inF,
            quantFormat: fmt, byteOffset: padBytes)
          let cpuY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
          defer {
            cpu.release(cpuX.buffer)
            cpu.release(cpuWBuf)
            cpu.release(cpuY.buffer)
          }
          try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
          let cpuOut = try cpu.downloadFloat32(cpuY)

          let cos = cosineSimilarity(gpuOut, cpuOut)
          #expect(
            cos > 0.999,
            "KQuant dp4a_2col fmt=\(fmt) rows=\(rows) outF=\(outF) inF=\(inF) pad=\(padBytes) cos=\(cos)"
          )
        }
      }
    }
  }
#endif
