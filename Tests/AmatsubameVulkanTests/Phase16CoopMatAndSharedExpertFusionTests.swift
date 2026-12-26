import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isVulkanPhase16FusionTestEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

@Suite("Phase 16-4: 64x32 Q8_0 CoopMat・vec4 インプレース行乗算・GPU タイムスタンプ計測テスト")
struct Phase16CoopMatAndSharedExpertFusionTests {
  private func makeDeterministicQ80Weights(
    outFeatures: Int,
    inFeatures: Int,
    seed: Int,
    prefixPadBytes: Int = 0
  ) -> [UInt8] {
    precondition(inFeatures.isMultiple(of: 32))
    let blocksPerRow = inFeatures / 32
    let totalBlocks = outFeatures * blocksPerRow
    var bytes = [UInt8](repeating: 0, count: prefixPadBytes + totalBlocks * 34)
    for blk in 0..<totalBlocks {
      let scale = Float(1 + ((blk + seed) % 5)) * 0.0078125
      let scaleBits = Float16Bits(scale).bitPattern.littleEndian
      let base = prefixPadBytes + blk * 34
      bytes[base] = UInt8(truncatingIfNeeded: scaleBits)
      bytes[base + 1] = UInt8(truncatingIfNeeded: scaleBits >> 8)
      for j in 0..<32 {
        let q = Int8(((blk * 19 + j * 11 + seed * 7) % 33) - 16)
        bytes[base + 2 + j] = UInt8(bitPattern: q)
      }
    }
    return bytes
  }

  @Test("CPUBackend のインプレース sigmoidScaleRows・scaleRows が別バッファ出力とビット一致する")
  func cpuInPlaceSigmoidAndScaleRowsExact() throws {
    let cpu = CPUBackend()
    let rows = 6
    let cols = 64
    let vals: [Float] = (0..<(rows * cols)).map { sin(Float($0) * 0.13) }
    let logitsVals: [Float] = [-1.4, -0.5, 0.0, 0.4, 1.1, 2.2]

    let inPlace = try cpu.uploadFloat32(vals, shape: TensorShape([rows, cols]))
    let src = try cpu.uploadFloat32(vals, shape: TensorShape([rows, cols]))
    let tmp = try cpu.allocateTensor(shape: TensorShape([rows, cols]))
    let ref = try cpu.allocateTensor(shape: TensorShape([rows, cols]))
    let logits = try cpu.uploadFloat32(logitsVals, shape: TensorShape([rows, 1]))
    defer {
      cpu.release(inPlace.buffer)
      cpu.release(src.buffer)
      cpu.release(tmp.buffer)
      cpu.release(ref.buffer)
      cpu.release(logits.buffer)
    }

    try cpu.sigmoidScaleRows(src: inPlace, rowLogits: logits, dst: inPlace)
    try cpu.scaleRows(src: inPlace, rowWeights: logits, dst: inPlace)

    try cpu.sigmoidScaleRows(src: src, rowLogits: logits, dst: tmp)
    try cpu.scaleRows(src: tmp, rowWeights: logits, dst: ref)
    #expect(try cpu.downloadFloat32(inPlace) == cpu.downloadFloat32(ref))
  }

  @Test(
    "Vulkan 64x32 Q8_0 CoopMat（linear_q8_0_coopmat32_m64）が端数境界・非4Bアラインオフセット込みで CPUBackend と一致する",
    .enabled(if: isVulkanPhase16FusionTestEnabled())
  )
  func vulkan64x32Q80CoopMatMatchesCPUAnd32x32() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // rows=256 / out=512 (tileCount64=32<64, tileCount64x32=64>=64) および
    // rows=69 / out=1028 (tileCount64=2*17=34<64, tileCount64x32=2*33=66>=64) -> 64x32 経路
    for (rows, outFeatures, inFeatures, padBytes) in [
      (256, 512, 256, 0),
      (69, 1028, 96, 34),
    ] {
      if gpu.dispatcher.cooperativeMatrixTile16Enabled {
        let selected = try gpu.dispatcher.selectLinearKernel(
          rows: rows,
          outFeatures: outFeatures,
          inFeatures: inFeatures,
          format: .ggmlQ80,
          byteOffset: padBytes
        )
        #expect(selected == .cooperativeMatrixQ80Tile64x32)
      }

      let xVals: [Float] = (0..<(rows * inFeatures)).map {
        Float((($0 * 23 + padBytes) % 37) - 18) * 0.04
      }
      let q8 = makeDeterministicQ80Weights(
        outFeatures: outFeatures,
        inFeatures: inFeatures,
        seed: 19 + padBytes,
        prefixPadBytes: padBytes
      )

      let cX = try cpu.uploadFloat32(xVals, shape: TensorShape([rows, inFeatures]))
      let gX = try gpu.uploadFloat32(xVals, shape: TensorShape([rows, inFeatures]))
      let cWBuf = try cpu.allocate(bytes: q8.count, usage: .weights)
      let gWBuf = try gpu.allocate(bytes: q8.count, usage: .weights)
      try q8.withUnsafeBytes {
        try cpu.upload($0, to: cWBuf, offset: 0)
        try gpu.upload($0, to: gWBuf, offset: 0)
      }
      let cW = try MatrixWeightView(
        buffer: cWBuf, outFeatures: outFeatures, inFeatures: inFeatures,
        quantFormat: .ggmlQ80, byteOffset: padBytes)
      let gW = try MatrixWeightView(
        buffer: gWBuf, outFeatures: outFeatures, inFeatures: inFeatures,
        quantFormat: .ggmlQ80, byteOffset: padBytes)

      let cY = try cpu.allocateTensor(shape: TensorShape([rows, outFeatures]))
      let gY = try gpu.allocateTensor(shape: TensorShape([rows, outFeatures]))
      defer {
        cpu.release(cX.buffer)
        cpu.release(cWBuf)
        cpu.release(cY.buffer)
        gpu.release(gX.buffer)
        gpu.release(gWBuf)
        gpu.release(gY.buffer)
      }

      try cpu.linear(input: cX, weight: cW, output: cY)
      try gpu.linear(input: gX, weight: gW, output: gY)

      let ref = try cpu.downloadFloat32(cY)
      let got = try gpu.downloadFloat32(gY)
      #expect(ref.count == got.count)
      var maxDiff: Float = 0
      for i in 0..<ref.count {
        maxDiff = max(maxDiff, abs(ref[i] - got[i]))
      }
      #expect(maxDiff < 5e-2)
    }

    // 非16Bアライン input.byteOffset (= 4B) でも baselineQ80 へ安全フォールバックして CPU と一致すること
    do {
      let rows = 64
      let outFeatures = 512
      let inFeatures = 64
      let rawX: [Float] = (0..<(1 + rows * inFeatures)).map { Float(($0 % 19) - 9) * 0.05 }
      let q8 = makeDeterministicQ80Weights(
        outFeatures: outFeatures, inFeatures: inFeatures, seed: 7)
      let cXFull = try cpu.uploadFloat32(rawX, shape: TensorShape([rawX.count]))
      let gXFull = try gpu.uploadFloat32(rawX, shape: TensorShape([rawX.count]))
      let cX = try TensorView(
        buffer: cXFull.buffer, shape: TensorShape([rows, inFeatures]), dtype: .float32,
        byteOffset: 4)
      let gX = try TensorView(
        buffer: gXFull.buffer, shape: TensorShape([rows, inFeatures]), dtype: .float32,
        byteOffset: 4)
      let cWBuf = try cpu.allocate(bytes: q8.count, usage: .weights)
      let gWBuf = try gpu.allocate(bytes: q8.count, usage: .weights)
      try q8.withUnsafeBytes {
        try cpu.upload($0, to: cWBuf, offset: 0)
        try gpu.upload($0, to: gWBuf, offset: 0)
      }
      let cW = try MatrixWeightView(
        buffer: cWBuf, outFeatures: outFeatures, inFeatures: inFeatures, quantFormat: .ggmlQ80)
      let gW = try MatrixWeightView(
        buffer: gWBuf, outFeatures: outFeatures, inFeatures: inFeatures, quantFormat: .ggmlQ80)
      let cY = try cpu.allocateTensor(shape: TensorShape([rows, outFeatures]))
      let gY = try gpu.allocateTensor(shape: TensorShape([rows, outFeatures]))
      defer {
        cpu.release(cXFull.buffer)
        cpu.release(cWBuf)
        cpu.release(cY.buffer)
        gpu.release(gXFull.buffer)
        gpu.release(gWBuf)
        gpu.release(gY.buffer)
      }
      try cpu.linear(input: cX, weight: cW, output: cY)
      try gpu.linear(input: gX, weight: gW, output: gY)
      let ref = try cpu.downloadFloat32(cY)
      let got = try gpu.downloadFloat32(gY)
      for i in 0..<ref.count {
        #expect(abs(ref[i] - got[i]) < 5e-2)
      }
    }
  }

  @Test(
    "Vulkan gather_scatter_rows_vec4 が非ゼロ byteOffset および同一バッチ内インプレース更新で CPUBackend と一致する",
    .enabled(if: isVulkanPhase16FusionTestEnabled())
  )
  func vulkanGatherScatterRowsVec4InPlaceAndOffsetsMatchCPU() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let rows = 64
    let cols = 516  // 4 の倍数かつ 256*4=1024 未満/境界を跨ぐ幅
    let totalFloats = 4 + rows * cols
    let srcVals: [Float] = (0..<totalFloats).map { cos(Float($0) * 0.11) * 1.8 }
    let logitVals: [Float] = (0..<(rows + 3)).map { sin(Float($0) * 0.29) * 1.4 }

    let cBuf = try cpu.uploadFloat32(srcVals, shape: TensorShape([totalFloats]))
    let gBuf = try gpu.uploadFloat32(srcVals, shape: TensorShape([totalFloats]))
    let cLogitsBuf = try cpu.uploadFloat32(logitVals, shape: TensorShape([logitVals.count]))
    let gLogitsBuf = try gpu.uploadFloat32(logitVals, shape: TensorShape([logitVals.count]))
    defer {
      cpu.release(cBuf.buffer)
      cpu.release(cLogitsBuf.buffer)
      gpu.release(gBuf.buffer)
      gpu.release(gLogitsBuf.buffer)
    }

    let cSub = try TensorView(
      buffer: cBuf.buffer, shape: TensorShape([rows, cols]), dtype: .float32, byteOffset: 16)
    let gSub = try TensorView(
      buffer: gBuf.buffer, shape: TensorShape([rows, cols]), dtype: .float32, byteOffset: 16)
    let cLogits = try TensorView(
      buffer: cLogitsBuf.buffer, shape: TensorShape([rows, 1]), dtype: .float32, byteOffset: 8)
    let gLogits = try TensorView(
      buffer: gLogitsBuf.buffer, shape: TensorShape([rows, 1]), dtype: .float32, byteOffset: 8)

    // 同一バッチ内で Compute -> インプレース sigmoidScaleRows -> インプレース scaleRows を連続実行
    try cpu.elementwiseScale(input: cSub, scale: 1.5, output: cSub)
    try cpu.sigmoidScaleRows(src: cSub, rowLogits: cLogits, dst: cSub)
    try cpu.scaleRows(src: cSub, rowWeights: cLogits, dst: cSub)

    try gpu.elementwiseScale(input: gSub, scale: 1.5, output: gSub)
    try gpu.sigmoidScaleRows(src: gSub, rowLogits: gLogits, dst: gSub)
    try gpu.scaleRows(src: gSub, rowWeights: gLogits, dst: gSub)

    let ref = try cpu.downloadFloat32(cBuf)
    let got = try gpu.downloadFloat32(gBuf)
    // 先頭パディング 4 要素が破壊されていないことも含めて検証
    for i in 0..<4 {
      #expect(ref[i] == got[i])
    }
    var maxDiff: Float = 0
    for i in 4..<ref.count {
      maxDiff = max(maxDiff, abs(ref[i] - got[i]))
    }
    #expect(maxDiff < 1e-5)
  }
}
