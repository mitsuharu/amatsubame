import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

#if canImport(CVulkan)
  @Suite("Phase 23-4 Chunkwise Parallel GatedDeltaNet Prefill Tests")
  struct Phase23ChunkwiseGDNTests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.5) -> [Float] {
      var s = seed
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
    }

    @Test("Chunkwise Parallel GDN（32・端数 33/95・256・初期状態非ゼロ・tiled/repeat）が CPU と厳密一致する")
    func testChunkwiseGDNParityAgainstCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()
      let cpu = CPUBackend()

      let numKHeads = 2
      let numVHeads = 4
      let headKDim = 128
      let headVDim = 128
      let keyDim = numKHeads * headKDim
      let valueDim = numVHeads * headVDim
      let convDim = keyDim * 2 + valueDim

      let cases: [(seqLen: Int, tiled: Bool, nonZeroInitState: Bool)] = [
        (32, false, false),
        (33, true, true),
        (95, false, true),
        (256, true, true),
      ]

      for (idx, c) in cases.enumerated() {
        let convData = makeFloatData(c.seqLen * convDim, seed: UInt64(1000 + idx), scale: 0.7)
        let rawAData = makeFloatData(c.seqLen * numVHeads, seed: UInt64(2000 + idx), scale: 1.5)
        let rawBData = makeFloatData(c.seqLen * numVHeads, seed: UInt64(3000 + idx), scale: 1.5)
        let aLogData = makeFloatData(numVHeads, seed: UInt64(4000 + idx), scale: 0.5)
        let dtBiasData = makeFloatData(numVHeads, seed: UInt64(5000 + idx), scale: 0.5)
        let initState =
          c.nonZeroInitState
          ? makeFloatData(numVHeads * headKDim * headVDim, seed: UInt64(6000 + idx), scale: 0.2)
          : [Float](repeating: 0, count: numVHeads * headKDim * headVDim)

        let convG = try gpu.uploadFloat32(convData, shape: try TensorShape([c.seqLen, convDim]))
        let aG = try gpu.uploadFloat32(rawAData, shape: try TensorShape([c.seqLen, numVHeads]))
        let bG = try gpu.uploadFloat32(rawBData, shape: try TensorShape([c.seqLen, numVHeads]))
        let aLogG = try gpu.uploadFloat32(aLogData, shape: try TensorShape([numVHeads]))
        let dtG = try gpu.uploadFloat32(dtBiasData, shape: try TensorShape([numVHeads]))
        let stateG = try gpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        let outG = try gpu.allocateTensor(shape: try TensorShape([c.seqLen, valueDim]))
        defer {
          gpu.release(convG.buffer)
          gpu.release(aG.buffer)
          gpu.release(bG.buffer)
          gpu.release(aLogG.buffer)
          gpu.release(dtG.buffer)
          gpu.release(stateG.buffer)
          gpu.release(outG.buffer)
        }

        try gpu.gatedDeltaNetRecurrence(
          convOut: convG, rawA: aG, rawB: bG, aLog: aLogG, dtBias: dtG,
          numKHeads: numKHeads, numVHeads: numVHeads,
          headKDim: headKDim, headVDim: headVDim,
          tiledKeyHeads: c.tiled, state: stateG, output: outG)
        let gotOut = try gpu.downloadFloat32(outG)
        let gotState = try gpu.downloadFloat32(stateG)

        let convC = try cpu.uploadFloat32(convData, shape: try TensorShape([c.seqLen, convDim]))
        let aC = try cpu.uploadFloat32(rawAData, shape: try TensorShape([c.seqLen, numVHeads]))
        let bC = try cpu.uploadFloat32(rawBData, shape: try TensorShape([c.seqLen, numVHeads]))
        let aLogC = try cpu.uploadFloat32(aLogData, shape: try TensorShape([numVHeads]))
        let dtC = try cpu.uploadFloat32(dtBiasData, shape: try TensorShape([numVHeads]))
        let stateC = try cpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        let outC = try cpu.allocateTensor(shape: try TensorShape([c.seqLen, valueDim]))
        defer {
          cpu.release(convC.buffer)
          cpu.release(aC.buffer)
          cpu.release(bC.buffer)
          cpu.release(aLogC.buffer)
          cpu.release(dtC.buffer)
          cpu.release(stateC.buffer)
          cpu.release(outC.buffer)
        }

        try cpu.gatedDeltaNetRecurrence(
          convOut: convC, rawA: aC, rawB: bC, aLog: aLogC, dtBias: dtC,
          numKHeads: numKHeads, numVHeads: numVHeads,
          headKDim: headKDim, headVDim: headVDim,
          tiledKeyHeads: c.tiled, state: stateC, output: outC)
        let expOut = try cpu.downloadFloat32(outC)
        let expState = try cpu.downloadFloat32(stateC)

        var maxOutDiff: Float = 0
        for i in 0..<gotOut.count { maxOutDiff = max(maxOutDiff, abs(gotOut[i] - expOut[i])) }
        var maxStateDiff: Float = 0
        for i in 0..<gotState.count {
          maxStateDiff = max(maxStateDiff, abs(gotState[i] - expState[i]))
        }
        #expect(
          maxOutDiff < 5e-3,
          "chunkwise GDN case \(idx) (seq=\(c.seqLen), tiled=\(c.tiled)) outDiff=\(maxOutDiff)"
        )
        #expect(
          maxStateDiff < 5e-3,
          "chunkwise GDN case \(idx) (seq=\(c.seqLen), tiled=\(c.tiled)) stateDiff=\(maxStateDiff)"
        )
      }
    }

    @Test("Chunkwise GDN の 2 チャンク連続呼び出し（[0..<70] + [70..<130]）が単一呼び出し（[0..<130]）と一致する")
    func testChunkwiseGDNMultiCallContinuity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend()

      let numKHeads = 2
      let numVHeads = 4
      let headKDim = 128
      let headVDim = 128
      let keyDim = numKHeads * headKDim
      let valueDim = numVHeads * headVDim
      let convDim = keyDim * 2 + valueDim
      let totalSeq = 130
      let splitAt = 70

      let convData = makeFloatData(totalSeq * convDim, seed: 7101, scale: 0.6)
      let rawAData = makeFloatData(totalSeq * numVHeads, seed: 7102, scale: 1.2)
      let rawBData = makeFloatData(totalSeq * numVHeads, seed: 7103, scale: 1.2)
      let aLogData = makeFloatData(numVHeads, seed: 7104, scale: 0.4)
      let dtBiasData = makeFloatData(numVHeads, seed: 7105, scale: 0.4)
      let initState = makeFloatData(numVHeads * headKDim * headVDim, seed: 7106, scale: 0.15)

      let aLogG = try gpu.uploadFloat32(aLogData, shape: try TensorShape([numVHeads]))
      let dtG = try gpu.uploadFloat32(dtBiasData, shape: try TensorShape([numVHeads]))
      defer {
        gpu.release(aLogG.buffer)
        gpu.release(dtG.buffer)
      }

      // 単一呼び出し（130 トークン）
      let convAll = try gpu.uploadFloat32(convData, shape: try TensorShape([totalSeq, convDim]))
      let aAll = try gpu.uploadFloat32(rawAData, shape: try TensorShape([totalSeq, numVHeads]))
      let bAll = try gpu.uploadFloat32(rawBData, shape: try TensorShape([totalSeq, numVHeads]))
      let stateAll = try gpu.uploadFloat32(
        initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
      let outAll = try gpu.allocateTensor(shape: try TensorShape([totalSeq, valueDim]))
      defer {
        gpu.release(convAll.buffer)
        gpu.release(aAll.buffer)
        gpu.release(bAll.buffer)
        gpu.release(stateAll.buffer)
        gpu.release(outAll.buffer)
      }
      try gpu.gatedDeltaNetRecurrence(
        convOut: convAll, rawA: aAll, rawB: bAll, aLog: aLogG, dtBias: dtG,
        numKHeads: numKHeads, numVHeads: numVHeads,
        headKDim: headKDim, headVDim: headVDim,
        tiledKeyHeads: true, state: stateAll, output: outAll)
      let refOut = try gpu.downloadFloat32(outAll)
      let refState = try gpu.downloadFloat32(stateAll)

      // 2 分割連続呼び出し（70 トークン + 60 トークン）
      let stateSplit = try gpu.uploadFloat32(
        initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
      defer { gpu.release(stateSplit.buffer) }

      let conv1 = try gpu.uploadFloat32(
        Array(convData[0..<(splitAt * convDim)]), shape: try TensorShape([splitAt, convDim]))
      let a1 = try gpu.uploadFloat32(
        Array(rawAData[0..<(splitAt * numVHeads)]), shape: try TensorShape([splitAt, numVHeads]))
      let b1 = try gpu.uploadFloat32(
        Array(rawBData[0..<(splitAt * numVHeads)]), shape: try TensorShape([splitAt, numVHeads]))
      let out1 = try gpu.allocateTensor(shape: try TensorShape([splitAt, valueDim]))
      defer {
        gpu.release(conv1.buffer)
        gpu.release(a1.buffer)
        gpu.release(b1.buffer)
        gpu.release(out1.buffer)
      }
      try gpu.gatedDeltaNetRecurrence(
        convOut: conv1, rawA: a1, rawB: b1, aLog: aLogG, dtBias: dtG,
        numKHeads: numKHeads, numVHeads: numVHeads,
        headKDim: headKDim, headVDim: headVDim,
        tiledKeyHeads: true, state: stateSplit, output: out1)

      let rem = totalSeq - splitAt
      let conv2 = try gpu.uploadFloat32(
        Array(convData[(splitAt * convDim)...]), shape: try TensorShape([rem, convDim]))
      let a2 = try gpu.uploadFloat32(
        Array(rawAData[(splitAt * numVHeads)...]), shape: try TensorShape([rem, numVHeads]))
      let b2 = try gpu.uploadFloat32(
        Array(rawBData[(splitAt * numVHeads)...]), shape: try TensorShape([rem, numVHeads]))
      let out2 = try gpu.allocateTensor(shape: try TensorShape([rem, valueDim]))
      defer {
        gpu.release(conv2.buffer)
        gpu.release(a2.buffer)
        gpu.release(b2.buffer)
        gpu.release(out2.buffer)
      }
      try gpu.gatedDeltaNetRecurrence(
        convOut: conv2, rawA: a2, rawB: b2, aLog: aLogG, dtBias: dtG,
        numKHeads: numKHeads, numVHeads: numVHeads,
        headKDim: headKDim, headVDim: headVDim,
        tiledKeyHeads: true, state: stateSplit, output: out2)

      let gotOut = try gpu.downloadFloat32(out1) + gpu.downloadFloat32(out2)
      let gotState = try gpu.downloadFloat32(stateSplit)

      var maxOutDiff: Float = 0
      for i in 0..<gotOut.count { maxOutDiff = max(maxOutDiff, abs(gotOut[i] - refOut[i])) }
      var maxStateDiff: Float = 0
      for i in 0..<gotState.count {
        maxStateDiff = max(maxStateDiff, abs(gotState[i] - refState[i]))
      }
      #expect(maxOutDiff < 5e-3, "continuity outDiff=\(maxOutDiff)")
      #expect(maxStateDiff < 5e-3, "continuity stateDiff=\(maxStateDiff)")
    }
  }
#endif
