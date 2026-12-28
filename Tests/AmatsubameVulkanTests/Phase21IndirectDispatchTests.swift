import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

@testable import AmatsubameVulkan

private func isPhase21IndirectVulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func makeIndirectTestFloats(count: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
  var state = seed ^ 0x9E37_79B9_7F4A_7C15
  var out = [Float](repeating: 0, count: count)
  for i in 0..<count {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let v = Float(Int64(bitPattern: state) >> 40) / Float(1 << 23)
    out[i] = v * scale
  }
  return out
}

private func makeIndirectTestQ4KBytes(outDim: Int, inDim: Int, seed: UInt64) -> Data {
  let blocksPerRow = inDim / 256
  let rowBytes = blocksPerRow * 144
  var data = Data(count: outDim * rowBytes)
  var state = seed ^ 0xA076_1D64_78BD_642F
  data.withUnsafeMutableBytes { raw in
    let ptr = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
    for row in 0..<outDim {
      for blk in 0..<blocksPerRow {
        let base = row * rowBytes + blk * 144
        ptr[base + 0] = 0x18
        ptr[base + 1] = 0x14
        ptr[base + 2] = 0x18
        ptr[base + 3] = 0x10
        for s in 0..<12 {
          state = state &* 6_364_136_223_846_793_005 &+ 1
          ptr[base + 4 + s] = UInt8((state >> 48) & 0x07)
        }
        for q in 0..<128 {
          state = state &* 6_364_136_223_846_793_005 &+ 1
          ptr[base + 16 + q] = UInt8(truncatingIfNeeded: state >> 56)
        }
      }
    }
  }
  return data
}

@Suite("Phase 21-3 MoE CoopMat vkCmdDispatchIndirect & Direct-Scatter Tile Grouping Tests")
struct Phase21IndirectDispatchTests {
  #if canImport(CVulkan)
    @Test(
      "moe_group_tiles_16 / 32 が VkDispatchIndirectCommand と直接スキャッタ（2048 スロット超含む）を正しく生成する",
      .enabled(if: isPhase21IndirectVulkanEnabled())
    )
    func moeGroupTilesIndirectHeaderAndDirectScatter() throws {
      let gpu = try VulkanBackend(enableValidation: true)

      struct GroupPC {
        let seqLen: UInt32
        let topK: UInt32
        let numExperts: UInt32
        let gateGroupsX: UInt32
        let downGroupsX: UInt32
      }

      // 1. moe_group_tiles_16: 300 トークン × Top-8 = 2400 スロット（旧 2048 SMEM 上限超）を
      //    極端な偏り（3 エキスパートのみ活性: eid=7 に 1500、eid=128 に 899、eid=255 に 1）でテスト
      do {
        let seqLen = 300
        let topK = 8
        let numExperts = 256
        let totalSlots = seqLen * topK
        var packed = [UInt32](repeating: 0, count: totalSlots * 2)
        for s in 0..<totalSlots {
          let tok = s / topK
          let k = s % topK
          let eid: UInt32
          if s < 1500 {
            eid = 7
          } else if s < 2399 {
            eid = 128
          } else {
            eid = 255
          }
          packed[tok * (topK * 2) + k] = eid
          packed[tok * (topK * 2) + topK + k] = Float(1.0 / Float(topK)).bitPattern
        }

        let expectedTiles =
          ((1500 + 15) / 16) + ((899 + 15) / 16) + ((1 + 15) / 16)  // 94 + 57 + 1 = 152
        let maxTiles = min(totalSlots, (totalSlots + 15 * numExperts) / 16)
        let topkBuf = try gpu.allocate(bytes: packed.count * 4, usage: .storage)
        let tilesBuf = try gpu.allocate(bytes: (maxTiles + 1) * 80, usage: .storage)
        defer {
          gpu.release(topkBuf)
          gpu.release(tilesBuf)
        }
        try packed.withUnsafeBytes { try gpu.upload($0, to: topkBuf, offset: 0) }

        let (pBuf, tBuf) = try gpu.device.lookupBuffers(topkBuf, tilesBuf)
        let pipe = try gpu.pipelines.pipeline(
          named: "moe_group_tiles_16",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<GroupPC>.size
        )
        try pipe.dispatch2(
          pBuf,
          tBuf,
          pushConstants: GroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts),
            gateGroupsX: 8,
            downGroupsX: 32
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1)
        )

        var words = [UInt32](repeating: 0, count: (expectedTiles + 1) * 20)
        try words.withUnsafeMutableBytes { dst in
          try gpu.download(from: tilesBuf, offset: 0, into: dst)
        }

        // ヘッダ検証: tiles[0] = totalTiles, [1..3] = Gate Indirect (X, 1, Z), [4..6] = Down Indirect (X, 1, Z)
        #expect(words[0] == UInt32(expectedTiles))
        #expect(words[1] == 8)
        #expect(words[2] == 1)
        #expect(words[3] == UInt32(expectedTiles))
        #expect(words[4] == 32)
        #expect(words[5] == 1)
        #expect(words[6] == UInt32(expectedTiles))

        // 全 2400 スロットが重複・欠損なく正しい Expert タイルへ直接スキャッタされたことを検証
        var seen = [Bool](repeating: false, count: totalSlots)
        var countByExpert: [UInt32: Int] = [:]
        for tileIdx in 0..<expectedTiles {
          let base = (tileIdx + 1) * 20
          let eid = words[base]
          let cnt = Int(words[base + 1])
          #expect(cnt >= 1 && cnt <= 16)
          countByExpert[eid, default: 0] += cnt
          for i in 0..<cnt {
            let slot = Int(words[base + 2 + i])
            #expect(slot >= 0 && slot < totalSlots)
            #expect(!seen[slot], "duplicate slot \(slot) in tile \(tileIdx)")
            seen[slot] = true
          }
        }
        #expect(seen.allSatisfy { $0 })
        #expect(countByExpert[7] == 1500)
        #expect(countByExpert[128] == 899)
        #expect(countByExpert[255] == 1)
      }

      // 2. moe_group_tiles_32: 128 トークン × Top-8 = 1024 スロットを 2 エキスパートへ集中
      do {
        let seqLen = 128
        let topK = 8
        let numExperts = 256
        let totalSlots = seqLen * topK
        var packed = [UInt32](repeating: 0, count: totalSlots * 2)
        for s in 0..<totalSlots {
          let tok = s / topK
          let k = s % topK
          let eid: UInt32 = (s < 1000) ? 3 : 200
          packed[tok * (topK * 2) + k] = eid
          packed[tok * (topK * 2) + topK + k] = Float(1.0 / Float(topK)).bitPattern
        }
        let expectedTiles = ((1000 + 31) / 32) + ((24 + 31) / 32)  // 32 + 1 = 33
        let maxTiles = min(totalSlots, (totalSlots + 31 * numExperts) / 32)
        let topkBuf = try gpu.allocate(bytes: packed.count * 4, usage: .storage)
        let tilesBuf = try gpu.allocate(bytes: (maxTiles + 1) * 144, usage: .storage)
        defer {
          gpu.release(topkBuf)
          gpu.release(tilesBuf)
        }
        try packed.withUnsafeBytes { try gpu.upload($0, to: topkBuf, offset: 0) }

        let (pBuf, tBuf) = try gpu.device.lookupBuffers(topkBuf, tilesBuf)
        let pipe = try gpu.pipelines.pipeline(
          named: "moe_group_tiles_32",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<GroupPC>.size
        )
        try pipe.dispatch2(
          pBuf,
          tBuf,
          pushConstants: GroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts),
            gateGroupsX: 8,
            downGroupsX: 32
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1)
        )

        var header = [UInt32](repeating: 0, count: 8)
        try header.withUnsafeMutableBytes { dst in
          try gpu.download(from: tilesBuf, offset: 0, into: dst)
        }
        #expect(header[0] == UInt32(expectedTiles))
        #expect(header[1] == 8)
        #expect(header[2] == 1)
        #expect(header[3] == UInt32(expectedTiles))
        #expect(header[4] == 32)
        #expect(header[5] == 1)
        #expect(header[6] == UInt32(expectedTiles))
      }
    }

    @Test(
      "vkCmdDispatchIndirect 経由の極端偏り MoE Prefill（Tile16 seq=16 / Tile32 seq=128）が CPU と一致する",
      .enabled(if: isPhase21IndirectVulkanEnabled())
    )
    func skewedRoutingIndirectDispatchParity() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let numExperts = 64
      let topK = 4
      let inDim = 256
      let interDim = 256
      let expertGateBytes = (inDim / 256) * 144 * interDim
      let expertDownBytes = (interDim / 256) * 144 * inDim

      let gateData = makeIndirectTestQ4KBytes(
        outDim: numExperts * interDim, inDim: inDim, seed: 501)
      let upData = makeIndirectTestQ4KBytes(
        outDim: numExperts * interDim, inDim: inDim, seed: 602)
      let downData = makeIndirectTestQ4KBytes(
        outDim: numExperts * inDim, inDim: interDim, seed: 703)

      let gateBuf = try gpu.allocate(bytes: gateData.count, usage: .weights)
      let upBuf = try gpu.allocate(bytes: upData.count, usage: .weights)
      let downBuf = try gpu.allocate(bytes: downData.count, usage: .weights)
      let gateCPUBuf = try cpu.allocate(bytes: gateData.count, usage: .weights)
      let upCPUBuf = try cpu.allocate(bytes: upData.count, usage: .weights)
      let downCPUBuf = try cpu.allocate(bytes: downData.count, usage: .weights)
      defer {
        gpu.release(gateBuf)
        gpu.release(upBuf)
        gpu.release(downBuf)
        cpu.release(gateCPUBuf)
        cpu.release(upCPUBuf)
        cpu.release(downCPUBuf)
      }
      try gateData.withUnsafeBytes {
        try gpu.upload($0, to: gateBuf, offset: 0)
        try cpu.upload($0, to: gateCPUBuf, offset: 0)
      }
      try upData.withUnsafeBytes {
        try gpu.upload($0, to: upBuf, offset: 0)
        try cpu.upload($0, to: upCPUBuf, offset: 0)
      }
      try downData.withUnsafeBytes {
        try gpu.upload($0, to: downBuf, offset: 0)
        try cpu.upload($0, to: downCPUBuf, offset: 0)
      }

      let gateMat = try #require(
        ExpertMatrix(
          try (0..<numExperts).map { eid in
            try MatrixWeightView(
              buffer: gateBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
              byteOffset: eid * expertGateBytes)
          }))
      let upMat = try #require(
        ExpertMatrix(
          try (0..<numExperts).map { eid in
            try MatrixWeightView(
              buffer: upBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
              byteOffset: eid * expertGateBytes)
          }))
      let downMat = try #require(
        ExpertMatrix(
          try (0..<numExperts).map { eid in
            try MatrixWeightView(
              buffer: downBuf, outFeatures: inDim, inFeatures: interDim, quantFormat: .ggmlQ4K,
              byteOffset: eid * expertDownBytes)
          }))

      // seq=16（Tile16 経路）と seq=128（Tile32 経路）の双方で極端偏り（4 エキスパートのみ活性・totalTiles << maxTiles）を検証
      for seqLen in [16, 128] {
        let xVals = makeIndirectTestFloats(count: seqLen * inDim, seed: UInt64(seqLen) * 17)
        var packed = [UInt32](repeating: 0, count: seqLen * topK * 2)
        let activeExperts = [2, 17, 41, 63]
        let weights: [Float] = [0.4, 0.3, 0.2, 0.1]
        for t in 0..<seqLen {
          for k in 0..<topK {
            packed[t * (topK * 2) + k] = UInt32(activeExperts[k])
            packed[t * (topK * 2) + topK + k] = weights[k].bitPattern
          }
        }

        let xGPU = try gpu.uploadFloat32(xVals, shape: try TensorShape([seqLen, inDim]))
        let topkBuf = try gpu.allocate(bytes: packed.count * 4, usage: .storage)
        let accumGPU = try gpu.allocateTensor(shape: try TensorShape([seqLen, inDim]))
        defer {
          gpu.release(xGPU.buffer)
          gpu.release(topkBuf)
          gpu.release(accumGPU.buffer)
        }
        try packed.withUnsafeBytes { try gpu.upload($0, to: topkBuf, offset: 0) }
        try gpu.clearBuffer(accumGPU.buffer, offset: 0, byteCount: seqLen * inDim * 4)

        try gpu.forwardIndirectMoERoutedPrefill(
          input: xGPU, gate: gateMat, up: upMat, down: downMat,
          topkPacked: topkBuf, topK: topK, accum: accumGPU
        )
        let actual = try gpu.downloadFloat32(accumGPU)

        // 先頭・中央・末尾トークンを CPU と比較
        let checkRows = [0, 1, seqLen / 2, seqLen - 1]
        var maxErr: Float = 0
        for row in checkRows {
          let rowX = Array(xVals[(row * inDim)..<((row + 1) * inDim)])
          let xCPU = try cpu.uploadFloat32(rowX, shape: try TensorShape([1, inDim]))
          let gOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
          let uOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
          let actOut = try cpu.allocateTensor(shape: try TensorShape([1, interDim]))
          let dOut = try cpu.allocateTensor(shape: try TensorShape([1, inDim]))
          defer {
            cpu.release(xCPU.buffer)
            cpu.release(gOut.buffer)
            cpu.release(uOut.buffer)
            cpu.release(actOut.buffer)
            cpu.release(dOut.buffer)
          }
          var expected = [Float](repeating: 0, count: inDim)
          for k in 0..<topK {
            let eid = activeExperts[k]
            let gw = try MatrixWeightView(
              buffer: gateCPUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
              byteOffset: eid * expertGateBytes)
            let uw = try MatrixWeightView(
              buffer: upCPUBuf, outFeatures: interDim, inFeatures: inDim, quantFormat: .ggmlQ4K,
              byteOffset: eid * expertGateBytes)
            let dw = try MatrixWeightView(
              buffer: downCPUBuf, outFeatures: inDim, inFeatures: interDim, quantFormat: .ggmlQ4K,
              byteOffset: eid * expertDownBytes)
            try cpu.linear(input: xCPU, weight: gw, output: gOut)
            try cpu.linear(input: xCPU, weight: uw, output: uOut)
            try cpu.siluMul(gate: gOut, up: uOut, output: actOut)
            try cpu.linear(input: actOut, weight: dw, output: dOut)
            let dVals = try cpu.downloadFloat32(dOut)
            for j in 0..<inDim {
              expected[j] += weights[k] * dVals[j]
            }
          }
          for j in 0..<inDim {
            maxErr = max(maxErr, abs(actual[row * inDim + j] - expected[j]))
          }
        }
        #expect(maxErr < 5e-2, "seqLen=\(seqLen) skewed indirect MoE maxErr=\(maxErr)")
      }
    }
  #endif
}
