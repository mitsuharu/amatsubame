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
