import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 28-4 Seq1 Shared Q8_1 & GatedDeltaNet Vec4 Tests")
  struct Phase28DecodeSharedQ81AndGDNVec4Tests {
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

    private func packQ4K(_ rows: Int, _ cols: Int, seed: UInt64) -> [UInt8] {
      let sbPerRow = cols / 256
      var bytes = [UInt8](repeating: 0, count: rows * sbPerRow * 144)
      var s = seed
      func nextByte() -> UInt8 {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt8((s >> 56) & 0xFF)
      }
      let d16 = Float16Bits(0.0002).bitPattern
      let dmin16 = Float16Bits(0.0001).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 144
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
      let d16 = Float16Bits(0.00015).bitPattern
      let dmin16 = Float16Bits(0.00008).bitPattern
      for r in 0..<rows {
        for sb in 0..<sbPerRow {
          let base = (r * sbPerRow + sb) * 176
          bytes[base + 0] = UInt8(d16 & 0xFF)
          bytes[base + 1] = UInt8(d16 >> 8)
          bytes[base + 2] = UInt8(dmin16 & 0xFF)
          bytes[base + 3] = UInt8(dmin16 >> 8)
          for i in 4..<176 { bytes[base + i] = nextByte() }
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

    @Test("tryFusedSharedGateUpQ81Dp4a（rows == 1・Q4_K / Q5_K・512 出力列）が通常経路と一致する")
    func testSharedGateUpQ81Seq1MatchesStandard() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)

      let outN = 512
      let inK = 512
      let downBytes = packQ6K(inK, outN, seed: 28409)
      let downBuf = try gpu.allocate(bytes: downBytes.count, usage: .weights)
      defer { gpu.release(downBuf) }
      try downBytes.withUnsafeBytes { try gpu.upload($0, to: downBuf, offset: 0) }
      let downMat = try MatrixWeightView(
        buffer: downBuf, outFeatures: inK, inFeatures: outN, quantFormat: .ggmlQ6K)

      let formats: [(name: String, fmt: QuantFormat, pack: (Int, Int, UInt64) -> [UInt8])] = [
        ("Q4_K", .ggmlQ4K, packQ4K),
        ("Q5_K", .ggmlQ5K, packQ5K),
      ]
      for (fi, entry) in formats.enumerated() {
        let gBytes = entry.pack(outN, inK, UInt64(28410 + fi * 10 + 1))
        let uBytes = entry.pack(outN, inK, UInt64(28410 + fi * 10 + 2))
        let gBuf = try gpu.allocate(bytes: gBytes.count, usage: .weights)
        let uBuf = try gpu.allocate(bytes: uBytes.count, usage: .weights)
        defer {
          gpu.release(gBuf)
          gpu.release(uBuf)
        }
        try gBytes.withUnsafeBytes { try gpu.upload($0, to: gBuf, offset: 0) }
        try uBytes.withUnsafeBytes { try gpu.upload($0, to: uBuf, offset: 0) }
        let gMat = try MatrixWeightView(
          buffer: gBuf, outFeatures: outN, inFeatures: inK, quantFormat: entry.fmt)
        let uMat = try MatrixWeightView(
          buffer: uBuf, outFeatures: outN, inFeatures: inK, quantFormat: entry.fmt)

        let xHost = makeFloatData(inK, seed: UInt64(28450 + fi), scale: 0.35)
        let xView = try gpu.uploadFloat32(xHost, shape: try TensorShape([1, inK]))
        defer { gpu.release(xView.buffer) }

        let qIn = try gpu.quantizeInputQ81(input: xView, rows: 1, inDim: inK)
        defer { gpu.device.releaseBuffer(qIn) }

        let qActOpt = try gpu.tryFusedSharedGateUpQ81Dp4a(
          qBuf: qIn, rows: 1, gate: gMat, up: uMat, down: downMat)
        guard gpu.device.supportsWave32 && gpu.device.integerDotProduct4x8Enabled else {
          #expect(
            qActOpt == nil,
            "非 Wave32 / 非 dp4a 環境では tryFusedSharedGateUpQ81Dp4a は nil フォールバックすべき")
          continue
        }
        let qAct = try #require(qActOpt)
        defer { gpu.device.releaseBuffer(qAct) }

        let fpAct = try gpu.allocateTensor(shape: try TensorShape([1, outN]))
        defer { gpu.release(fpAct.buffer) }
        #expect(
          try gpu.tryFusedSharedGateUpDp4a(
            qBuf: qIn, rows: 1, gate: gMat, up: uMat, output: fpAct))
        let qRef = try gpu.quantizeInputQ81(input: fpAct, rows: 1, inDim: outN)
        defer { gpu.device.releaseBuffer(qRef) }

        let yFused = try gpu.allocateTensor(shape: try TensorShape([1, inK]))
        let yRef = try gpu.allocateTensor(shape: try TensorShape([1, inK]))
        defer {
          gpu.release(yFused.buffer)
          gpu.release(yRef.buffer)
        }
        #expect(
          try gpu.tryLinearPreQuantizedQ81(qBuf: qAct, rows: 1, weight: downMat, output: yFused))
        #expect(
          try gpu.tryLinearPreQuantizedQ81(qBuf: qRef, rows: 1, weight: downMat, output: yRef))

        let diff = maxAbsDiff(try gpu.downloadFloat32(yFused), try gpu.downloadFloat32(yRef))
        #expect(diff < 1e-4, "\(entry.name) seq=1 shared_gate_up_q81 maxDiff=\(diff)")
      }
    }

    @Test("gated_deltanet_step_vec4（seqLen = 1, 2, 4, 5・tiled/non-tiled）が出力・状態とも CPU と数値一致する")
    func testGatedDeltaNetStepVec4MatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let numKHeads = 2
      let numVHeads = 4
      let headKDim = 128
      let headVDim = 128
      let keyDim = numKHeads * headKDim
      let valueDim = numVHeads * headVDim
      let convDim = keyDim * 2 + valueDim

      let aLogHost = makeFloatData(numVHeads, seed: 28501, scale: 0.5)
      let dtBiasHost = makeFloatData(numVHeads, seed: 28502, scale: 0.5)

      for (ci, tc) in [(1, true), (2, false), (4, true), (5, true)].enumerated() {
        let seqLen = tc.0
        let tiled = tc.1
        let convHost = makeFloatData(seqLen * convDim, seed: UInt64(28510 + ci * 10), scale: 0.4)
        let rawAHost = makeFloatData(seqLen * numVHeads, seed: UInt64(28511 + ci * 10), scale: 0.5)
        let rawBHost = makeFloatData(seqLen * numVHeads, seed: UInt64(28512 + ci * 10), scale: 0.5)
        let initState = makeFloatData(
          numVHeads * headKDim * headVDim, seed: UInt64(28513 + ci * 10), scale: 0.15)

        let convGpu = try gpu.uploadFloat32(convHost, shape: try TensorShape([seqLen, convDim]))
        let aGpu = try gpu.uploadFloat32(rawAHost, shape: try TensorShape([seqLen, numVHeads]))
        let bGpu = try gpu.uploadFloat32(rawBHost, shape: try TensorShape([seqLen, numVHeads]))
        let aLogGpu = try gpu.uploadFloat32(aLogHost, shape: try TensorShape([numVHeads]))
        let dtGpu = try gpu.uploadFloat32(dtBiasHost, shape: try TensorShape([numVHeads]))
        let stateGpu = try gpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        let outGpu = try gpu.allocateTensor(shape: try TensorShape([seqLen, numVHeads, headVDim]))
        defer {
          gpu.release(convGpu.buffer)
          gpu.release(aGpu.buffer)
          gpu.release(bGpu.buffer)
          gpu.release(aLogGpu.buffer)
          gpu.release(dtGpu.buffer)
          gpu.release(stateGpu.buffer)
          gpu.release(outGpu.buffer)
        }
        try gpu.gatedDeltaNetRecurrence(
          convOut: convGpu, rawA: aGpu, rawB: bGpu, aLog: aLogGpu, dtBias: dtGpu,
          numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
          tiledKeyHeads: tiled, state: stateGpu, output: outGpu)

        let convCpu = try cpu.uploadFloat32(convHost, shape: try TensorShape([seqLen, convDim]))
        let aCpu = try cpu.uploadFloat32(rawAHost, shape: try TensorShape([seqLen, numVHeads]))
        let bCpu = try cpu.uploadFloat32(rawBHost, shape: try TensorShape([seqLen, numVHeads]))
        let aLogCpu = try cpu.uploadFloat32(aLogHost, shape: try TensorShape([numVHeads]))
        let dtCpu = try cpu.uploadFloat32(dtBiasHost, shape: try TensorShape([numVHeads]))
        let stateCpu = try cpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        let outCpu = try cpu.allocateTensor(shape: try TensorShape([seqLen, numVHeads, headVDim]))
        defer {
          cpu.release(convCpu.buffer)
          cpu.release(aCpu.buffer)
          cpu.release(bCpu.buffer)
          cpu.release(aLogCpu.buffer)
          cpu.release(dtCpu.buffer)
          cpu.release(stateCpu.buffer)
          cpu.release(outCpu.buffer)
        }
        try cpu.gatedDeltaNetRecurrence(
          convOut: convCpu, rawA: aCpu, rawB: bCpu, aLog: aLogCpu, dtBias: dtCpu,
          numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
          tiledKeyHeads: tiled, state: stateCpu, output: outCpu)

        let outDiff = maxAbsDiff(try gpu.downloadFloat32(outGpu), try cpu.downloadFloat32(outCpu))
        let stDiff = maxAbsDiff(
          try gpu.downloadFloat32(stateGpu), try cpu.downloadFloat32(stateCpu))
        #expect(outDiff < 1e-4, "GDN vec4 seq=\(seqLen) tiled=\(tiled) outDiff=\(outDiff)")
        #expect(stDiff < 1e-4, "GDN vec4 seq=\(seqLen) tiled=\(tiled) stateDiff=\(stDiff)")
      }
    }

    @Test("gated_deltanet_step_vec4_snap（seqLen = 2, 3, 4）の全中間スナップショットが CPU と数値一致する")
    func testGatedDeltaNetStepVec4SnapMatchesCPU() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let numKHeads = 2
      let numVHeads = 4
      let headKDim = 128
      let headVDim = 128
      let keyDim = numKHeads * headKDim
      let valueDim = numVHeads * headVDim
      let convDim = keyDim * 2 + valueDim

      let aLogHost = makeFloatData(numVHeads, seed: 28601, scale: 0.5)
      let dtBiasHost = makeFloatData(numVHeads, seed: 28602, scale: 0.5)

      for seqLen in [2, 3, 4] {
        let convHost = makeFloatData(seqLen * convDim, seed: UInt64(28610 + seqLen), scale: 0.4)
        let rawAHost = makeFloatData(seqLen * numVHeads, seed: UInt64(28620 + seqLen), scale: 0.5)
        let rawBHost = makeFloatData(seqLen * numVHeads, seed: UInt64(28630 + seqLen), scale: 0.5)
        let initState = makeFloatData(
          numVHeads * headKDim * headVDim, seed: UInt64(28640 + seqLen), scale: 0.15)

        let convGpu = try gpu.uploadFloat32(convHost, shape: try TensorShape([seqLen, convDim]))
        let aGpu = try gpu.uploadFloat32(rawAHost, shape: try TensorShape([seqLen, numVHeads]))
        let bGpu = try gpu.uploadFloat32(rawBHost, shape: try TensorShape([seqLen, numVHeads]))
        let aLogGpu = try gpu.uploadFloat32(aLogHost, shape: try TensorShape([numVHeads]))
        let dtGpu = try gpu.uploadFloat32(dtBiasHost, shape: try TensorShape([numVHeads]))
        let stateGpu = try gpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        let outGpu = try gpu.allocateTensor(shape: try TensorShape([seqLen, numVHeads, headVDim]))
        var snapsGpu: [TensorView] = []
        for _ in 0..<(seqLen - 1) {
          snapsGpu.append(
            try gpu.allocateTensor(shape: try TensorShape([numVHeads, headKDim, headVDim])))
        }
        defer {
          gpu.release(convGpu.buffer)
          gpu.release(aGpu.buffer)
          gpu.release(bGpu.buffer)
          gpu.release(aLogGpu.buffer)
          gpu.release(dtGpu.buffer)
          gpu.release(stateGpu.buffer)
          gpu.release(outGpu.buffer)
          for s in snapsGpu { gpu.release(s.buffer) }
        }
        try gpu.gatedDeltaNetRecurrenceWithSnapshots(
          convOut: convGpu, rawA: aGpu, rawB: bGpu, aLog: aLogGpu, dtBias: dtGpu,
          numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
          tiledKeyHeads: true, state: stateGpu, snapshotStates: snapsGpu, output: outGpu)

        // CPU 参照で 1 トークンずつ進めて中間スナップショットを収集
        let aLogCpu = try cpu.uploadFloat32(aLogHost, shape: try TensorShape([numVHeads]))
        let dtCpu = try cpu.uploadFloat32(dtBiasHost, shape: try TensorShape([numVHeads]))
        let stateCpu = try cpu.uploadFloat32(
          initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
        defer {
          cpu.release(aLogCpu.buffer)
          cpu.release(dtCpu.buffer)
          cpu.release(stateCpu.buffer)
        }
        var cpuOutAll: [Float] = []
        var cpuSnaps: [[Float]] = []
        for t in 0..<seqLen {
          let cRow = Array(convHost[(t * convDim)..<((t + 1) * convDim)])
          let aRow = Array(rawAHost[(t * numVHeads)..<((t + 1) * numVHeads)])
          let bRow = Array(rawBHost[(t * numVHeads)..<((t + 1) * numVHeads)])
          let cV = try cpu.uploadFloat32(cRow, shape: try TensorShape([1, convDim]))
          let aV = try cpu.uploadFloat32(aRow, shape: try TensorShape([1, numVHeads]))
          let bV = try cpu.uploadFloat32(bRow, shape: try TensorShape([1, numVHeads]))
          let oV = try cpu.allocateTensor(shape: try TensorShape([1, numVHeads, headVDim]))
          defer {
            cpu.release(cV.buffer)
            cpu.release(aV.buffer)
            cpu.release(bV.buffer)
            cpu.release(oV.buffer)
          }
          try cpu.gatedDeltaNetRecurrence(
            convOut: cV, rawA: aV, rawB: bV, aLog: aLogCpu, dtBias: dtCpu,
            numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
            tiledKeyHeads: true, state: stateCpu, output: oV)
          cpuOutAll.append(contentsOf: try cpu.downloadFloat32(oV))
          if t + 1 < seqLen {
            cpuSnaps.append(try cpu.downloadFloat32(stateCpu))
          }
        }

        let outDiff = maxAbsDiff(try gpu.downloadFloat32(outGpu), cpuOutAll)
        let stDiff = maxAbsDiff(
          try gpu.downloadFloat32(stateGpu), try cpu.downloadFloat32(stateCpu))
        #expect(outDiff < 1e-4, "GDN vec4 snap seq=\(seqLen) outDiff=\(outDiff)")
        #expect(stDiff < 1e-4, "GDN vec4 snap seq=\(seqLen) finalStateDiff=\(stDiff)")
        for i in 0..<snapsGpu.count {
          let snapDiff = maxAbsDiff(try gpu.downloadFloat32(snapsGpu[i]), cpuSnaps[i])
          #expect(snapDiff < 1e-4, "GDN vec4 snap seq=\(seqLen) snap[\(i)] diff=\(snapDiff)")
        }
      }
    }
  }
#endif
