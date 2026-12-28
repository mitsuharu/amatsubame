import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 25-2 GPU 0 Single-Wait Multi-Slot & Large Q8_0 GEMV Optimization Tests")
  struct Phase25GPU0SyncAndQ80GEMVTests {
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

    private func packQ80(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let blocksPerRow = cols / 32
      var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 34)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      for r in 0..<rows {
        for b in 0..<blocksPerRow {
          let base = (r * blocksPerRow + b) * 34
          let d16 = Float16Bits(0.015).bitPattern
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          for i in 0..<32 {
            bytes[base + 2 + i] = nextByte()
          }
        }
      }
      return bytes
    }

    @Test("linear_q8_0_2col_vec4 大行列（outFeatures > 4096・奇数末尾列）と 1 ステップ先読みループ一致")
    func largeQ80TwoColPrefetchMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      // inFeatures = 256（1 反復）/ 512（2 反復）/ 768（3 反復）および
      // outFeatures = 4097（奇数末尾列）/ 9216（Attention QKV 実形状）を検証する。
      let cases: [(Int, Int, Int)] = [
        (1, 4097, 256),
        (1, 4097, 768),
        (1, 9216, 512),
      ]
      for (idx, (rows, outF, inF)) in cases.enumerated() {
        let xVals = makeFloatData(rows * inF, seed: UInt64(100 + idx))
        let wBytes = packQ80(outF, inF, seed: UInt64(200 + idx))

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gpuWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
        let gpuW = try MatrixWeightView(
          buffer: gpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
        )
        let gpuY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuWBuf)
          gpu.release(gpuY.buffer)
        }
        try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
        let gpuOut = try gpu.downloadFloat32(gpuY)

        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cpuWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
        let cpuW = try MatrixWeightView(
          buffer: cpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
        )
        let cpuY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuWBuf)
          cpu.release(cpuY.buffer)
        }
        try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
        let cpuOut = try cpu.downloadFloat32(cpuY)

        var maxDiff: Float = 0
        for i in 0..<cpuOut.count {
          maxDiff = max(maxDiff, abs(gpuOut[i] - cpuOut[i]))
        }
        #expect(
          maxDiff < 1e-3,
          "rows=\(rows), outF=\(outF), inF=\(inF) で誤差超過: \(maxDiff)"
        )
      }
    }

    @Test("linear_q8_0_vec1_2col_vec4（rows=1 / rows=3・奇数末尾列）2 列同時ロード先発行の一致")
    func vec1TwoColHoistedLoadMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      for (idx, (rows, outF, inF)) in [(1, 259, 512), (3, 259, 512), (4, 260, 1024)].enumerated() {
        let xVals = makeFloatData(rows * inF, seed: UInt64(300 + idx))
        let wBytes = packQ80(outF, inF, seed: UInt64(400 + idx))

        let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let gpuWBuf = try gpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try gpu.upload($0, to: gpuWBuf, offset: 0) }
        let gpuW = try MatrixWeightView(
          buffer: gpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
        )
        let gpuY = try gpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          gpu.release(gpuX.buffer)
          gpu.release(gpuWBuf)
          gpu.release(gpuY.buffer)
        }
        try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
        let gpuOut = try gpu.downloadFloat32(gpuY)

        let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([rows, inF]))
        let cpuWBuf = try cpu.allocate(bytes: wBytes.count, usage: .weights)
        try wBytes.withUnsafeBytes { try cpu.upload($0, to: cpuWBuf, offset: 0) }
        let cpuW = try MatrixWeightView(
          buffer: cpuWBuf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
        )
        let cpuY = try cpu.allocateTensor(shape: try TensorShape([rows, outF]))
        defer {
          cpu.release(cpuX.buffer)
          cpu.release(cpuWBuf)
          cpu.release(cpuY.buffer)
        }
        try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
        let cpuOut = try cpu.downloadFloat32(cpuY)

        var maxDiff: Float = 0
        for i in 0..<cpuOut.count {
          maxDiff = max(maxDiff, abs(gpuOut[i] - cpuOut[i]))
        }
        #expect(
          maxDiff < 1e-3,
          "vec1_2col rows=\(rows), outF=\(outF), inF=\(inF) で誤差超過: \(maxDiff)"
        )
      }
    }

    @Test("2 スロット同時飛行時の単一 vkWaitForFences（waitSlotsLocked）と非同期ステージダウンロード整合")
    func multiSlotSingleWaitAsyncDownload() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let outF = 256
      let inF = 256
      let xVals = makeFloatData(inF, seed: 501)
      let w1Bytes = packQ80(outF, inF, seed: 502)
      let w2Bytes = packQ80(outF, inF, seed: 503)

      let gpuX = try gpu.uploadFloat32(xVals, shape: try TensorShape([1, inF]))
      let gpuW1Buf = try gpu.allocate(bytes: w1Bytes.count, usage: .weights)
      let gpuW2Buf = try gpu.allocate(bytes: w2Bytes.count, usage: .weights)
      try w1Bytes.withUnsafeBytes { try gpu.upload($0, to: gpuW1Buf, offset: 0) }
      try w2Bytes.withUnsafeBytes { try gpu.upload($0, to: gpuW2Buf, offset: 0) }
      let gpuW1 = try MatrixWeightView(
        buffer: gpuW1Buf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
      )
      let gpuW2 = try MatrixWeightView(
        buffer: gpuW2Buf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
      )
      let gpuMid = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
      let gpuOutView = try gpu.allocateTensor(shape: try TensorShape([1, outF]))
      defer {
        gpu.release(gpuX.buffer)
        gpu.release(gpuW1Buf)
        gpu.release(gpuW2Buf)
        gpu.release(gpuMid.buffer)
        gpu.release(gpuOutView.buffer)
      }

      // Slot 0 を先行 kickPendingWork() で投入し、Slot 1 に後続演算を積んで
      // 2 スロット同時飛行状態から単一 2-fence 待機（finishAsyncStageDownload または HOST_VISIBLE 環境の
      // flushBatchLocked）経由で結果を受け取る。
      try gpu.linear(input: gpuX, weight: gpuW1, output: gpuMid)
      try gpu.kickPendingWork()
      try gpu.linear(input: gpuMid, weight: gpuW2, output: gpuOutView)

      var gpuOut = [Float](repeating: 0, count: outF)
      if let token = try gpu.beginAsyncStageDownload(from: gpuOutView) {
        try gpuOut.withUnsafeMutableBytes { raw in
          try gpu.finishAsyncStageDownload(token, into: raw)
        }
      } else {
        gpuOut = try gpu.downloadFloat32(gpuOutView)
      }

      // CPU 参照計算と比較して 2 スロット間のバリア・メモリ可視性に欠損がないことを保証する。
      let cpuX = try cpu.uploadFloat32(xVals, shape: try TensorShape([1, inF]))
      let cpuW1Buf = try cpu.allocate(bytes: w1Bytes.count, usage: .weights)
      let cpuW2Buf = try cpu.allocate(bytes: w2Bytes.count, usage: .weights)
      try w1Bytes.withUnsafeBytes { try cpu.upload($0, to: cpuW1Buf, offset: 0) }
      try w2Bytes.withUnsafeBytes { try cpu.upload($0, to: cpuW2Buf, offset: 0) }
      let cpuW1 = try MatrixWeightView(
        buffer: cpuW1Buf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
      )
      let cpuW2 = try MatrixWeightView(
        buffer: cpuW2Buf, outFeatures: outF, inFeatures: inF, quantFormat: .ggmlQ80
      )
      let cpuMid = try cpu.allocateTensor(shape: try TensorShape([1, outF]))
      let cpuOutView = try cpu.allocateTensor(shape: try TensorShape([1, outF]))
      defer {
        cpu.release(cpuX.buffer)
        cpu.release(cpuW1Buf)
        cpu.release(cpuW2Buf)
        cpu.release(cpuMid.buffer)
        cpu.release(cpuOutView.buffer)
      }
      try cpu.linear(input: cpuX, weight: cpuW1, output: cpuMid)
      try cpu.linear(input: cpuMid, weight: cpuW2, output: cpuOutView)
      let cpuOut = try cpu.downloadFloat32(cpuOutView)

      var maxDiff: Float = 0
      for i in 0..<outF {
        maxDiff = max(maxDiff, abs(gpuOut[i] - cpuOut[i]))
      }
      #expect(maxDiff < 1e-3, "2 スロット同時飛行後の非同期ダウンロード結果に誤差超過: \(maxDiff)")
    }
  }
#endif
