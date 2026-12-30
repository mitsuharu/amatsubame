import AmatsubameBackend
import AmatsubameCore
import AmatsubameModel
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 32-3 GDN Conv1D + Step Fusion Tests")
  struct Phase32GDNConvStepFusionTests {
    private func makeFloatData(_ count: Int, seed: UInt64, scale: Float = 0.4) -> [Float] {
      var s = seed ^ 0x9E37_79B9_7F4A_7C15
      var out = [Float](repeating: 0, count: count)
      for i in 0..<count {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        let u = Float((s >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        out[i] = (u * 2.0 - 1.0) * scale
      }
      return out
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

    @Test("Fused Conv1D+Step seq=1..4 (both tiledKeyHeads modes) matches unfused path")
    func testFusedGDNConvStepParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let backend = try VulkanBackend(enableValidation: true)

      let numKHeads = 2
      let numVHeads = 4
      let headKDim = 128
      let headVDim = 128
      let keyDim = numKHeads * headKDim
      let valueDim = numVHeads * headVDim
      let convDim = keyDim * 2 + valueDim

      let convW = makeFloatData(convDim * 4, seed: 32301, scale: 0.35)
      let aLog = makeFloatData(numVHeads, seed: 32302, scale: 0.5)
      let dtBias = makeFloatData(numVHeads, seed: 32303, scale: 0.25)

      let wView = try backend.uploadFloat32(convW, shape: try TensorShape([convDim, 4]))
      let aLogView = try backend.uploadFloat32(aLog, shape: try TensorShape([numVHeads]))
      let dtBiasView = try backend.uploadFloat32(dtBias, shape: try TensorShape([numVHeads]))
      defer {
        backend.release(wView.buffer)
        backend.release(aLogView.buffer)
        backend.release(dtBiasView.buffer)
      }

      for tiledKeyHeads in [false, true] {
        for seqLen in [1, 2, 3, 4] {
          let seedBase: UInt64 = 32310 + UInt64(seqLen * 100) + (tiledKeyHeads ? 5000 : 0)
          let initHist = makeFloatData(convDim * 3, seed: seedBase + 1, scale: 0.3)
          let initState = makeFloatData(
            numVHeads * headKDim * headVDim, seed: seedBase + 2, scale: 0.15)
          let rawQKV = makeFloatData(seqLen * convDim, seed: seedBase + 3, scale: 0.35)
          let rawA = makeFloatData(seqLen * numVHeads, seed: seedBase + 4, scale: 0.3)
          let rawB = makeFloatData(seqLen * numVHeads, seed: seedBase + 5, scale: 0.3)

          let qkvView = try backend.uploadFloat32(
            rawQKV, shape: try TensorShape([seqLen, convDim]))
          let aView = try backend.uploadFloat32(rawA, shape: try TensorShape([seqLen, numVHeads]))
          let bView = try backend.uploadFloat32(rawB, shape: try TensorShape([seqLen, numVHeads]))
          defer {
            backend.release(qkvView.buffer)
            backend.release(aView.buffer)
            backend.release(bView.buffer)
          }

          // 参照（非融合 2 段階）
          let refHist = try backend.uploadFloat32(initHist, shape: try TensorShape([convDim, 3]))
          let refState = try backend.uploadFloat32(
            initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
          let refConvOut = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
          let refOut = try backend.allocateTensor(
            shape: try TensorShape([seqLen * numVHeads, headVDim]))
          defer {
            backend.release(refHist.buffer)
            backend.release(refState.buffer)
            backend.release(refConvOut.buffer)
            backend.release(refOut.buffer)
          }

          try backend.causalConv1DSiLU(
            input: qkvView,
            weight: wView,
            history: refHist,
            kernelSize: 4,
            updateHistory: true,
            output: refConvOut
          )
          try backend.gatedDeltaNetRecurrence(
            convOut: refConvOut,
            rawA: aView,
            rawB: bView,
            aLog: aLogView,
            dtBias: dtBiasView,
            numKHeads: numKHeads,
            numVHeads: numVHeads,
            headKDim: headKDim,
            headVDim: headVDim,
            tiledKeyHeads: tiledKeyHeads,
            state: refState,
            output: refOut
          )

          // 融合 1 段階（ダブルバッファ histIn -> histOut）
          let fusedHistIn = try backend.uploadFloat32(
            initHist, shape: try TensorShape([convDim, 3]))
          let fusedHistOut = try backend.allocateZeroedTensor(shape: try TensorShape([convDim, 3]))
          let fusedState = try backend.uploadFloat32(
            initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
          let fusedOut = try backend.allocateTensor(
            shape: try TensorShape([seqLen * numVHeads, headVDim]))
          defer {
            backend.release(fusedHistIn.buffer)
            backend.release(fusedHistOut.buffer)
            backend.release(fusedState.buffer)
            backend.release(fusedOut.buffer)
          }

          let used = try backend.tryGatedDeltaNetConvRecurrence(
            rawQKV: qkvView,
            qkvRowStride: convDim,
            convWeight: wView,
            histIn: fusedHistIn,
            histOut: fusedHistOut,
            rawA: aView,
            rawARowStride: numVHeads,
            rawB: bView,
            rawBRowStride: numVHeads,
            aLog: aLogView,
            dtBias: dtBiasView,
            numKHeads: numKHeads,
            numVHeads: numVHeads,
            headKDim: headKDim,
            headVDim: headVDim,
            tiledKeyHeads: tiledKeyHeads,
            state: fusedState,
            output: fusedOut
          )

          if !backend.device.supportsWave32 {
            #expect(!used)
            continue
          }
          #expect(used)

          let outDiff = maxAbsDiff(
            try backend.downloadFloat32(refOut), try backend.downloadFloat32(fusedOut))
          let histDiff = maxAbsDiff(
            try backend.downloadFloat32(refHist), try backend.downloadFloat32(fusedHistOut))
          let stateDiff = maxAbsDiff(
            try backend.downloadFloat32(refState), try backend.downloadFloat32(fusedState))
          let histInDiff = maxAbsDiff(initHist, try backend.downloadFloat32(fusedHistIn))

          #expect(outDiff <= 1e-6, "outDiff=\(outDiff) seq=\(seqLen) tiled=\(tiledKeyHeads)")
          #expect(histDiff == 0.0, "histDiff=\(histDiff) seq=\(seqLen) tiled=\(tiledKeyHeads)")
          #expect(
            stateDiff <= 1e-6, "stateDiff=\(stateDiff) seq=\(seqLen) tiled=\(tiledKeyHeads)")
          #expect(histInDiff == 0.0, "histIn must remain untouched")
        }
      }
    }

    @Test("Fused Conv1D+Step WithSnapshots seq=2..4 + strided QKVZ+BA matches unfused path")
    func testFusedGDNConvStepSnapshotsAndStridedParity() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let backend = try VulkanBackend(enableValidation: true)

      let numKHeads = 2
      let numVHeads = 4
      let headKDim = 128
      let headVDim = 128
      let keyDim = numKHeads * headKDim
      let valueDim = numVHeads * headVDim
      let convDim = keyDim * 2 + valueDim
      let combinedStride = convDim + valueDim + numVHeads * 2

      let convW = makeFloatData(convDim * 4, seed: 32341, scale: 0.35)
      let aLog = makeFloatData(numVHeads, seed: 32342, scale: 0.5)
      let dtBias = makeFloatData(numVHeads, seed: 32343, scale: 0.25)

      let wView = try backend.uploadFloat32(convW, shape: try TensorShape([convDim, 4]))
      let aLogView = try backend.uploadFloat32(aLog, shape: try TensorShape([numVHeads]))
      let dtBiasView = try backend.uploadFloat32(dtBias, shape: try TensorShape([numVHeads]))
      defer {
        backend.release(wView.buffer)
        backend.release(aLogView.buffer)
        backend.release(dtBiasView.buffer)
      }

      for tiledKeyHeads in [false, true] {
        for seqLen in [2, 3, 4] {
          let snapCount = seqLen - 1
          let seedBase: UInt64 = 32350 + UInt64(seqLen * 100) + (tiledKeyHeads ? 5000 : 0)
          let initHist = makeFloatData(convDim * 3, seed: seedBase + 1, scale: 0.3)
          let initState = makeFloatData(
            numVHeads * headKDim * headVDim, seed: seedBase + 2, scale: 0.15)
          let rawQKV = makeFloatData(seqLen * convDim, seed: seedBase + 3, scale: 0.35)
          let rawZ = makeFloatData(seqLen * valueDim, seed: seedBase + 4, scale: 0.2)
          let rawB = makeFloatData(seqLen * numVHeads, seed: seedBase + 5, scale: 0.3)
          let rawA = makeFloatData(seqLen * numVHeads, seed: seedBase + 6, scale: 0.3)

          // [seqLen, convDim + valueDim + numVHeads * 2] の結合バッファを構築してストライド読込も検証。
          var packed = [Float](repeating: 0, count: seqLen * combinedStride)
          for t in 0..<seqLen {
            let rowBase = t * combinedStride
            for c in 0..<convDim { packed[rowBase + c] = rawQKV[t * convDim + c] }
            for c in 0..<valueDim { packed[rowBase + convDim + c] = rawZ[t * valueDim + c] }
            let baBase = rowBase + convDim + valueDim
            for h in 0..<numVHeads { packed[baBase + h] = rawB[t * numVHeads + h] }
            for h in 0..<numVHeads { packed[baBase + numVHeads + h] = rawA[t * numVHeads + h] }
          }

          let qkvContig = try backend.uploadFloat32(
            rawQKV, shape: try TensorShape([seqLen, convDim]))
          let aContig = try backend.uploadFloat32(
            rawA, shape: try TensorShape([seqLen, numVHeads]))
          let bContig = try backend.uploadFloat32(
            rawB, shape: try TensorShape([seqLen, numVHeads]))
          let packedView = try backend.uploadFloat32(
            packed, shape: try TensorShape([seqLen, combinedStride]))
          defer {
            backend.release(qkvContig.buffer)
            backend.release(aContig.buffer)
            backend.release(bContig.buffer)
            backend.release(packedView.buffer)
          }

          let stridedQKV = try TensorView(
            buffer: packedView.buffer,
            shape: try TensorShape([seqLen, convDim]),
            dtype: .float32,
            byteOffset: packedView.byteOffset
          )
          let stridedB = try TensorView(
            buffer: packedView.buffer,
            shape: try TensorShape([seqLen, numVHeads]),
            dtype: .float32,
            byteOffset: packedView.byteOffset + (convDim + valueDim) * 4
          )
          let stridedA = try TensorView(
            buffer: packedView.buffer,
            shape: try TensorShape([seqLen, numVHeads]),
            dtype: .float32,
            byteOffset: packedView.byteOffset + (convDim + valueDim + numVHeads) * 4
          )

          // 参照（非融合 2 段階 WithSnapshots）
          let refHist = try backend.uploadFloat32(initHist, shape: try TensorShape([convDim, 3]))
          let refState = try backend.uploadFloat32(
            initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
          let refConvOut = try backend.allocateTensor(shape: try TensorShape([seqLen, convDim]))
          let refOut = try backend.allocateTensor(
            shape: try TensorShape([seqLen * numVHeads, headVDim]))
          var refSnapHists: [TensorView] = []
          var refSnapStates: [TensorView] = []
          for _ in 0..<snapCount {
            refSnapHists.append(
              try backend.allocateZeroedTensor(shape: try TensorShape([convDim, 3])))
            refSnapStates.append(
              try backend.allocateZeroedTensor(
                shape: try TensorShape([numVHeads, headKDim, headVDim])))
          }
          defer {
            backend.release(refHist.buffer)
            backend.release(refState.buffer)
            backend.release(refConvOut.buffer)
            backend.release(refOut.buffer)
            for t in refSnapHists { backend.release(t.buffer) }
            for t in refSnapStates { backend.release(t.buffer) }
          }

          try backend.causalConv1DSiLUWithSnapshots(
            input: qkvContig,
            weight: wView,
            history: refHist,
            snapshotHistories: refSnapHists,
            kernelSize: 4,
            updateHistory: true,
            output: refConvOut
          )
          try backend.gatedDeltaNetRecurrenceWithSnapshots(
            convOut: refConvOut,
            rawA: aContig,
            rawB: bContig,
            aLog: aLogView,
            dtBias: dtBiasView,
            numKHeads: numKHeads,
            numVHeads: numVHeads,
            headKDim: headKDim,
            headVDim: headVDim,
            tiledKeyHeads: tiledKeyHeads,
            state: refState,
            snapshotStates: refSnapStates,
            output: refOut
          )

          // 融合 1 段階 WithSnapshots（ストライド結合入力）
          let fusedHistIn = try backend.uploadFloat32(
            initHist, shape: try TensorShape([convDim, 3]))
          let fusedHistOut = try backend.allocateZeroedTensor(shape: try TensorShape([convDim, 3]))
          let fusedState = try backend.uploadFloat32(
            initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
          let fusedOut = try backend.allocateTensor(
            shape: try TensorShape([seqLen * numVHeads, headVDim]))
          var fusedSnapHists: [TensorView] = []
          var fusedSnapStates: [TensorView] = []
          for _ in 0..<snapCount {
            fusedSnapHists.append(
              try backend.allocateZeroedTensor(shape: try TensorShape([convDim, 3])))
            fusedSnapStates.append(
              try backend.allocateZeroedTensor(
                shape: try TensorShape([numVHeads, headKDim, headVDim])))
          }
          defer {
            backend.release(fusedHistIn.buffer)
            backend.release(fusedHistOut.buffer)
            backend.release(fusedState.buffer)
            backend.release(fusedOut.buffer)
            for t in fusedSnapHists { backend.release(t.buffer) }
            for t in fusedSnapStates { backend.release(t.buffer) }
          }

          let used = try backend.tryGatedDeltaNetConvRecurrenceWithSnapshots(
            rawQKV: stridedQKV,
            qkvRowStride: combinedStride,
            convWeight: wView,
            histIn: fusedHistIn,
            histOut: fusedHistOut,
            snapshotHistories: fusedSnapHists,
            rawA: stridedA,
            rawARowStride: combinedStride,
            rawB: stridedB,
            rawBRowStride: combinedStride,
            aLog: aLogView,
            dtBias: dtBiasView,
            numKHeads: numKHeads,
            numVHeads: numVHeads,
            headKDim: headKDim,
            headVDim: headVDim,
            tiledKeyHeads: tiledKeyHeads,
            state: fusedState,
            snapshotStates: fusedSnapStates,
            output: fusedOut
          )

          if !backend.device.supportsWave32 {
            #expect(!used)
            continue
          }
          #expect(used)

          #expect(
            maxAbsDiff(try backend.downloadFloat32(refOut), try backend.downloadFloat32(fusedOut))
              <= 1e-6)
          #expect(
            maxAbsDiff(
              try backend.downloadFloat32(refHist), try backend.downloadFloat32(fusedHistOut))
              == 0.0)
          #expect(
            maxAbsDiff(
              try backend.downloadFloat32(refState), try backend.downloadFloat32(fusedState))
              <= 1e-6)
          for s in 0..<snapCount {
            let hDiff = maxAbsDiff(
              try backend.downloadFloat32(refSnapHists[s]),
              try backend.downloadFloat32(fusedSnapHists[s]))
            let sDiff = maxAbsDiff(
              try backend.downloadFloat32(refSnapStates[s]),
              try backend.downloadFloat32(fusedSnapStates[s]))
            #expect(hDiff == 0.0, "snapHist[\(s)] diff=\(hDiff)")
            #expect(sDiff <= 1e-6, "snapState[\(s)] diff=\(sDiff)")
          }
        }
      }
    }

    @Test("DeltaNetDeviceStateBox double-buffer swap and snapshot rollback preserve exact state")
    func testDeviceStateBoxSwapAndRollback() throws {
      guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else {
        return
      }
      let backend = try VulkanBackend(enableValidation: true)
      let box = DeltaNetDeviceStateBox(backend: backend)
      defer { box.clear() }

      let convDim = 32
      let initial = GatedDeltaNetState(
        convDim: convDim,
        convKernelDim: 4,
        numVHeads: 2,
        headKDim: 4,
        headVDim: 4
      )
      let st0 = try box.getOrCreate(layerIndex: 0, initial: initial)
      let alt0 = try #require(try box.getOrCreateConvHistoryAlt(layerIndex: 0))
      #expect(st0.convHistory.buffer.id != alt0.buffer.id)

      // alt へ別値を書き込み swapConvHistoryWithAlt -> syncLayerToHost で反映を確認
      let marker = [Float](repeating: 3.5, count: convDim * 3)
      try marker.withUnsafeBytes { raw in
        try backend.upload(raw, to: alt0.buffer, offset: alt0.byteOffset)
      }
      box.swapConvHistoryWithAlt(layerIndex: 0)

      let st1 = try box.getOrCreate(layerIndex: 0, initial: initial)
      let alt1 = try #require(try box.getOrCreateConvHistoryAlt(layerIndex: 0))
      #expect(st1.convHistory.buffer.id == alt0.buffer.id)
      #expect(alt1.buffer.id == st0.convHistory.buffer.id)

      var hostCopy = initial
      try box.syncLayerToHost(layerIndex: 0, into: &hostCopy)
      #expect(hostCopy.convHistory == marker)

      // スナップショット復元後も alt が重複せず安全に利用可能であることを確認
      let snaps = try box.ensureSnapshotBuffers(layerIndex: 0, count: 1)
      let snapVal = [Float](repeating: 7.25, count: convDim * 3)
      try snapVal.withUnsafeBytes { raw in
        try backend.upload(raw, to: snaps[0].convHistory.buffer, offset: 0)
      }
      #expect(try box.restoreAllFromSnapshot(slotIndex: 0))
      try box.syncLayerToHost(layerIndex: 0, into: &hostCopy)
      #expect(hostCopy.convHistory == snapVal)
      let altAfterRestore = try #require(try box.getOrCreateConvHistoryAlt(layerIndex: 0))
      let stAfterRestore = try box.getOrCreate(layerIndex: 0, initial: initial)
      #expect(altAfterRestore.buffer.id != stAfterRestore.convHistory.buffer.id)

      box.invalidateLayer(0)
    }
  }
#endif
