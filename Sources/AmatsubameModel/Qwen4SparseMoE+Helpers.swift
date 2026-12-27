// Qwen4SparseMoE のエキスパート単体実行・DMA オフロード・CPU AVX2 ハイブリッド計算ヘルパ。
import AmatsubameBackend

import AmatsubameCore

import AmatsubameWeights

import Foundation

extension Qwen4SparseMoE {
  // MARK: - 内部エキスパート実行ヘルパ

  internal func provideExpertSegments(
    expertIndex: Int,
    source: OffloadedExpertSource,
    uploadSegment: (Int, UnsafeRawBufferPointer) throws -> Void
  ) throws {
    switch source.gateUpLayout {
    case .fused(let key, _, let sliceBytes):
      let start = expertIndex * sliceBytes
      try source.store.withTensorBytes(for: key) { raw in
        try uploadSegment(0, UnsafeRawBufferPointer(rebasing: raw[start..<(start + sliceBytes)]))
      }
    case .split(let gKey, let uKey, _, _, let gSlice, let uSlice):
      let gStart = expertIndex * gSlice
      try source.store.withTensorBytes(for: gKey) { raw in
        try uploadSegment(0, UnsafeRawBufferPointer(rebasing: raw[gStart..<(gStart + gSlice)]))
      }
      let uStart = expertIndex * uSlice
      try source.store.withTensorBytes(for: uKey) { raw in
        try uploadSegment(
          gSlice,
          UnsafeRawBufferPointer(rebasing: raw[uStart..<(uStart + uSlice)])
        )
      }
    }
    let downStart = expertIndex * source.downSliceBytes
    let downRelOffset = source.gateUpLayout.totalSliceBytes
    try source.store.withTensorBytes(for: source.downKey) { raw in
      try uploadSegment(
        downRelOffset,
        UnsafeRawBufferPointer(rebasing: raw[downStart..<(downStart + source.downSliceBytes)])
      )
    }
  }

  internal func executeExpertOnDevice(
    tokenInView: TensorView,
    slabBuffer: DeviceBuffer,
    slabOffset: Int,
    source: OffloadedExpertSource,
    gateUpOut: TensorView,
    gateHalfView: TensorView,
    upHalfView: TensorView,
    actView: TensorView,
    expertOutView: TensorView,
    backend: any ComputeBackend
  ) throws {
    let downView = try MatrixWeightView(
      buffer: slabBuffer,
      outFeatures: hiddenSize,
      inFeatures: moeIntermediateSize,
      quantFormat: source.downFormat,
      byteOffset: slabOffset + source.gateUpLayout.totalSliceBytes
    )
    switch source.gateUpLayout {
    case .fused(_, let format, _):
      let gateUpView = try MatrixWeightView(
        buffer: slabBuffer,
        outFeatures: 2 * moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: format,
        byteOffset: slabOffset
      )
      try runFusedExpertOnDevice(
        tokenInView: tokenInView,
        gateUpView: gateUpView,
        downView: downView,
        gateUpOut: gateUpOut,
        actView: actView,
        expertOutView: expertOutView,
        backend: backend
      )
    case .split(_, _, let gFormat, let uFormat, let gSlice, _):
      let gateView = try MatrixWeightView(
        buffer: slabBuffer,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: gFormat,
        byteOffset: slabOffset
      )
      let upView = try MatrixWeightView(
        buffer: slabBuffer,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: uFormat,
        byteOffset: slabOffset + gSlice
      )
      try runSplitExpertOnDevice(
        tokenInView: tokenInView,
        gateView: gateView,
        upView: upView,
        downView: downView,
        gateHalfView: gateHalfView,
        upHalfView: upHalfView,
        actView: actView,
        expertOutView: expertOutView,
        backend: backend
      )
    }
  }

  internal func runFusedExpertOnDevice(
    tokenInView: TensorView,
    gateUpView: MatrixWeightView,
    downView: MatrixWeightView,
    gateUpOut: TensorView,
    actView: TensorView,
    expertOutView: TensorView,
    backend: any ComputeBackend
  ) throws {
    let rows = tokenInView.shape.dimensions[0]
    try backend.linear(input: tokenInView, weight: gateUpView, output: gateUpOut)
    if rows == 1 {
      // seqLen == 1 時は gateUpOut[0..<I] と [I..<2I] をゼロコピービューで直接 siluMul へ渡す。
      let interShape = try TensorShape([1, moeIntermediateSize])
      let gateSliceView = try TensorView(
        buffer: gateUpOut.buffer,
        shape: interShape,
        dtype: .float32,
        byteOffset: gateUpOut.byteOffset
      )
      let upSliceView = try TensorView(
        buffer: gateUpOut.buffer,
        shape: interShape,
        dtype: .float32,
        byteOffset: gateUpOut.byteOffset + moeIntermediateSize * 4
      )
      try backend.siluMul(gate: gateSliceView, up: upSliceView, output: actView)
    } else {
      let gu = try backend.downloadFloat32(gateUpOut)
      let stride = 2 * moeIntermediateSize
      var gateBuf = [Float](repeating: 0, count: rows * moeIntermediateSize)
      var upBuf = [Float](repeating: 0, count: rows * moeIntermediateSize)
      for r in 0..<rows {
        let src = r * stride
        let dst = r * moeIntermediateSize
        for d in 0..<moeIntermediateSize {
          gateBuf[dst + d] = gu[src + d]
          upBuf[dst + d] = gu[src + moeIntermediateSize + d]
        }
      }
      let interShape = try TensorShape([rows, moeIntermediateSize])
      let gView = try backend.uploadFloat32(gateBuf, shape: interShape)
      defer { backend.release(gView.buffer) }
      let uView = try backend.uploadFloat32(upBuf, shape: interShape)
      defer { backend.release(uView.buffer) }
      try backend.siluMul(gate: gView, up: uView, output: actView)
    }
    try backend.linear(input: actView, weight: downView, output: expertOutView)
  }

  internal func runSplitExpertOnDevice(
    tokenInView: TensorView,
    gateView: MatrixWeightView,
    upView: MatrixWeightView,
    downView: MatrixWeightView,
    gateHalfView: TensorView,
    upHalfView: TensorView,
    actView: TensorView,
    expertOutView: TensorView,
    backend: any ComputeBackend
  ) throws {
    try backend.linear(input: tokenInView, weight: gateView, output: gateHalfView)
    try backend.linear(input: tokenInView, weight: upView, output: upHalfView)
    try backend.siluMul(gate: gateHalfView, up: upHalfView, output: actView)
    try backend.linear(input: actView, weight: downView, output: expertOutView)
  }

  internal func runExpertWithViews(
    tokenInView: TensorView,
    gateUpView: MatrixWeightView,
    downView: MatrixWeightView,
    gateUpOut: TensorView,
    gateHalfView: TensorView,
    upHalfView: TensorView,
    actView: TensorView,
    expertOutView: TensorView,
    backend: any ComputeBackend
  ) throws -> [Float] {
    try runFusedExpertOnDevice(
      tokenInView: tokenInView,
      gateUpView: gateUpView,
      downView: downView,
      gateUpOut: gateUpOut,
      actView: actView,
      expertOutView: expertOutView,
      backend: backend
    )
    return try backend.downloadFloat32(expertOutView)
  }

  internal func runSplitExpertWithViews(
    tokenInView: TensorView,
    gateView: MatrixWeightView,
    upView: MatrixWeightView,
    downView: MatrixWeightView,
    gateHalfView: TensorView,
    upHalfView: TensorView,
    actView: TensorView,
    expertOutView: TensorView,
    backend: any ComputeBackend
  ) throws -> [Float] {
    try runSplitExpertOnDevice(
      tokenInView: tokenInView,
      gateView: gateView,
      upView: upView,
      downView: downView,
      gateHalfView: gateHalfView,
      upHalfView: upHalfView,
      actView: actView,
      expertOutView: expertOutView,
      backend: backend
    )
    return try backend.downloadFloat32(expertOutView)
  }

  internal struct CPUFallbackItem {
    let expertIndex: Int
    let tokenIndices: [Int]
    let tokenWeights: [Float]
  }

  // mmap ポインタから直接ゼロコピーで 8 コア SIMD8 並列実行するハイブリッド CPU フォールバック。
  // 同一層内の全ミスエキスパートを 2 回のスレッドバリアのみでまとめて処理し、中間コピーをゼロにする。
  internal func runExpertsBatchOnCPUFallback(
    items: [CPUFallbackItem],
    hiddenStates: [Float],
    seqLen: Int,
    source: OffloadedExpertSource
  ) throws -> [Float] {
    var accum = [Float](repeating: 0, count: seqLen * hiddenSize)
    let downRowBytes = try source.downFormat.byteCount(forElementCount: moeIntermediateSize)

    var fastSucceeded = false
    switch source.gateUpLayout {
    case .split(let gKey, let uKey, let gFormat, let uFormat, let gSlice, let uSlice):
      let gateRowBytes = try gFormat.byteCount(forElementCount: hiddenSize)
      let upRowBytes = try uFormat.byteCount(forElementCount: hiddenSize)
      try source.store.withTensorBytes(for: gKey) { gRaw in
        try source.store.withTensorBytes(for: uKey) { uRaw in
          try source.store.withTensorBytes(for: source.downKey) { dRaw in
            guard
              let gBase = gRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
              let uBase = uRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
              let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt8.self)
            else { return }
            var jobs: [FastCPUQuantGEMM.ExpertJob] = []
            jobs.reserveCapacity(items.count)
            for item in items {
              let e = item.expertIndex
              jobs.append(
                FastCPUQuantGEMM.ExpertJob(
                  gatePtr: gBase.advanced(by: e * gSlice),
                  upPtr: uBase.advanced(by: e * uSlice),
                  downPtr: dBase.advanced(by: e * source.downSliceBytes),
                  gateFormat: gFormat,
                  upFormat: uFormat,
                  downFormat: source.downFormat,
                  gateRowBytes: gateRowBytes,
                  upRowBytes: upRowBytes,
                  downRowBytes: downRowBytes,
                  tokenIndices: item.tokenIndices,
                  tokenWeights: item.tokenWeights
                )
              )
            }
            fastSucceeded = FastCPUQuantGEMM.runMoEExpertsBatch(
              jobs: jobs,
              hiddenStates: hiddenStates,
              seqLen: seqLen,
              hiddenSize: hiddenSize,
              moeIntermediateSize: moeIntermediateSize,
              accum: &accum
            )
          }
        }
      }

    case .fused(let guKey, let guFormat, let guSlice):
      let rowBytes = try guFormat.byteCount(forElementCount: hiddenSize)
      let halfBytes = moeIntermediateSize * rowBytes
      try source.store.withTensorBytes(for: guKey) { guRaw in
        try source.store.withTensorBytes(for: source.downKey) { dRaw in
          guard
            let guBase = guRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
            let dBase = dRaw.baseAddress?.assumingMemoryBound(to: UInt8.self)
          else { return }
          var jobs: [FastCPUQuantGEMM.ExpertJob] = []
          jobs.reserveCapacity(items.count)
          for item in items {
            let e = item.expertIndex
            let eBase = guBase.advanced(by: e * guSlice)
            jobs.append(
              FastCPUQuantGEMM.ExpertJob(
                gatePtr: eBase,
                upPtr: eBase.advanced(by: halfBytes),
                downPtr: dBase.advanced(by: e * source.downSliceBytes),
                gateFormat: guFormat,
                upFormat: guFormat,
                downFormat: source.downFormat,
                gateRowBytes: rowBytes,
                upRowBytes: rowBytes,
                downRowBytes: downRowBytes,
                tokenIndices: item.tokenIndices,
                tokenWeights: item.tokenWeights
              )
            )
          }
          fastSucceeded = FastCPUQuantGEMM.runMoEExpertsBatch(
            jobs: jobs,
            hiddenStates: hiddenStates,
            seqLen: seqLen,
            hiddenSize: hiddenSize,
            moeIntermediateSize: moeIntermediateSize,
            accum: &accum
          )
        }
      }
    }

    if fastSucceeded {
      return accum
    }

    // 非対応フォーマット時は既存の CPUBackend 参照経路へフォールバックする。
    for item in items {
      for (idx, tok) in item.tokenIndices.enumerated() {
        let rowStart = tok * hiddenSize
        let row = Array(hiddenStates[rowStart..<(rowStart + hiddenSize)])
        let outRow = try runExpertOnCPUFallback(
          expertIndex: item.expertIndex,
          tokenRow: row,
          source: source
        )
        let w = item.tokenWeights[idx]
        for d in 0..<hiddenSize {
          accum[rowStart + d] += outRow[d] * w
        }
      }
    }
    return accum
  }

  internal func runExpertOnCPUFallback(
    expertIndex: Int,
    tokenRow: [Float],
    source: OffloadedExpertSource
  ) throws -> [Float] {
    let cpu = source.context.cpuFallbackBackend
    let packed = try packExpertBytes(expertIndex: expertIndex, source: source)
    let weightBuf = try cpu.allocate(bytes: packed.count, usage: .weights)
    defer { cpu.release(weightBuf) }
    try packed.withUnsafeBytes { raw in
      try cpu.upload(raw, to: weightBuf, offset: 0)
    }

    let downView = try MatrixWeightView(
      buffer: weightBuf,
      outFeatures: hiddenSize,
      inFeatures: moeIntermediateSize,
      quantFormat: source.downFormat,
      byteOffset: source.gateUpLayout.totalSliceBytes
    )

    let cpuIn = try cpu.uploadFloat32(tokenRow, shape: try TensorShape([1, hiddenSize]))
    defer { cpu.release(cpuIn.buffer) }
    let cpuGU = try cpu.allocateTensor(shape: try TensorShape([1, 2 * moeIntermediateSize]))
    defer { cpu.release(cpuGU.buffer) }
    let cpuGate = try cpu.allocateTensor(shape: try TensorShape([1, moeIntermediateSize]))
    defer { cpu.release(cpuGate.buffer) }
    let cpuUp = try cpu.allocateTensor(shape: try TensorShape([1, moeIntermediateSize]))
    defer { cpu.release(cpuUp.buffer) }
    let cpuAct = try cpu.allocateTensor(shape: try TensorShape([1, moeIntermediateSize]))
    defer { cpu.release(cpuAct.buffer) }
    let cpuOut = try cpu.allocateTensor(shape: try TensorShape([1, hiddenSize]))
    defer { cpu.release(cpuOut.buffer) }

    switch source.gateUpLayout {
    case .fused(_, let format, _):
      let gateUpView = try MatrixWeightView(
        buffer: weightBuf,
        outFeatures: 2 * moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: format,
        byteOffset: 0
      )
      return try runExpertWithViews(
        tokenInView: cpuIn,
        gateUpView: gateUpView,
        downView: downView,
        gateUpOut: cpuGU,
        gateHalfView: cpuGate,
        upHalfView: cpuUp,
        actView: cpuAct,
        expertOutView: cpuOut,
        backend: cpu
      )

    case .split(_, _, let gFormat, let uFormat, let gSlice, _):
      let gateView = try MatrixWeightView(
        buffer: weightBuf,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: gFormat,
        byteOffset: 0
      )
      let upView = try MatrixWeightView(
        buffer: weightBuf,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: uFormat,
        byteOffset: gSlice
      )
      return try runSplitExpertWithViews(
        tokenInView: cpuIn,
        gateView: gateView,
        upView: upView,
        downView: downView,
        gateHalfView: cpuGate,
        upHalfView: cpuUp,
        actView: cpuAct,
        expertOutView: cpuOut,
        backend: cpu
      )
    }
  }

  internal func packExpertBytes(
    expertIndex: Int,
    source: OffloadedExpertSource
  ) throws -> [UInt8] {
    var packed = [UInt8](repeating: 0, count: source.slabByteLength)
    switch source.gateUpLayout {
    case .fused(let key, _, let sliceBytes):
      let start = expertIndex * sliceBytes
      let end = start + sliceBytes
      try source.store.withTensorBytes(for: key) { raw in
        packed.withUnsafeMutableBytes { dst in
          let srcSlice = UnsafeRawBufferPointer(rebasing: raw[start..<end])
          UnsafeMutableRawBufferPointer(start: dst.baseAddress, count: sliceBytes)
            .copyMemory(from: srcSlice)
        }
      }

    case .split(let gKey, let uKey, _, _, let gSlice, let uSlice):
      let gStart = expertIndex * gSlice
      try source.store.withTensorBytes(for: gKey) { raw in
        packed.withUnsafeMutableBytes { dst in
          let srcSlice = UnsafeRawBufferPointer(rebasing: raw[gStart..<(gStart + gSlice)])
          UnsafeMutableRawBufferPointer(start: dst.baseAddress, count: gSlice)
            .copyMemory(from: srcSlice)
        }
      }
      let uStart = expertIndex * uSlice
      try source.store.withTensorBytes(for: uKey) { raw in
        packed.withUnsafeMutableBytes { dst in
          let srcSlice = UnsafeRawBufferPointer(rebasing: raw[uStart..<(uStart + uSlice)])
          let dstPtr = dst.baseAddress?.advanced(by: gSlice)
          UnsafeMutableRawBufferPointer(start: dstPtr, count: uSlice)
            .copyMemory(from: srcSlice)
        }
      }
    }

    let downStart = expertIndex * source.downSliceBytes
    let downEnd = downStart + source.downSliceBytes
    try source.store.withTensorBytes(for: source.downKey) { raw in
      packed.withUnsafeMutableBytes { dst in
        let srcSlice = UnsafeRawBufferPointer(rebasing: raw[downStart..<downEnd])
        let dstPtr = dst.baseAddress?.advanced(by: source.gateUpLayout.totalSliceBytes)
        UnsafeMutableRawBufferPointer(start: dstPtr, count: source.downSliceBytes)
          .copyMemory(from: srcSlice)
      }
    }
    return packed
  }

  // MARK: - 単 GPU ハイブリッドオフロード アリーナスラブ間接バッチヘルパ（Phase 15-4）

  internal static func isKQuantDecodeBatchFormat(_ format: QuantFormat) -> Bool {
    switch format {
    case .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ8K, .ggmlIQ4XS,
      .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20, .ggmlMXFP4, .ggmlNVFP4:
      return true
    default:
      return false
    }
  }

  internal func canUseOffloadedArenaDecodeBatch(
    source: OffloadedExpertSource,
    gpu: any IndirectMoEBackend
  ) -> Bool {
    let manager = source.context.offloadManager
    let stride = manager.slabStrideBytes
    guard manager.policy.expertSlabCount >= min(numExpertsPerTok, numExperts),
      stride > 0, stride.isMultiple(of: 16),
      hiddenSize >= 256, hiddenSize.isMultiple(of: 256),
      moeIntermediateSize >= 256, moeIntermediateSize.isMultiple(of: 256),
      Self.isKQuantDecodeBatchFormat(source.downFormat),
      source.gateUpLayout.totalSliceBytes.isMultiple(of: 4),
      gpu.supportsOffloadedMoEDecodeBatch
    else {
      return false
    }
    switch source.gateUpLayout {
    case .split(_, _, let gFormat, let uFormat, let gSlice, _):
      return gFormat == uFormat
        && Self.isKQuantDecodeBatchFormat(gFormat)
        && gSlice.isMultiple(of: 4)
    case .fused(_, let format, let sliceBytes):
      return Self.isKQuantDecodeBatchFormat(format)
        && sliceBytes.isMultiple(of: 8)
    }
  }

  internal func canUseOffloadedArenaPrefillCoopMat(
    source: OffloadedExpertSource,
    gpu: any IndirectMoEBackend
  ) -> Bool {
    let stride = source.context.offloadManager.slabStrideBytes
    guard gpu.supportsFastMoEStreaming,
      stride > 0, stride.isMultiple(of: 16),
      hiddenSize >= 256, hiddenSize.isMultiple(of: 256),
      moeIntermediateSize >= 256, moeIntermediateSize.isMultiple(of: 256),
      Self.isKQuantDecodeBatchFormat(source.downFormat),
      source.gateUpLayout.totalSliceBytes.isMultiple(of: 16)
    else {
      return false
    }
    switch source.gateUpLayout {
    case .split(_, _, let gFormat, let uFormat, let gSlice, _):
      return gFormat == uFormat
        && Self.isKQuantDecodeBatchFormat(gFormat)
        && gSlice.isMultiple(of: 16)
    case .fused(_, let format, let sliceBytes):
      return Self.isKQuantDecodeBatchFormat(format)
        && sliceBytes.isMultiple(of: 32)
    }
  }

  internal func makeArenaExpertMatrices(
    arenaBuffer: DeviceBuffer,
    minSlabIdx: Int,
    spanCount: Int,
    slabStride: Int,
    source: OffloadedExpertSource
  ) throws -> (gate: ExpertMatrix, up: ExpertMatrix, down: ExpertMatrix)? {
    guard spanCount > 0, spanCount <= 4096 else { return nil }
    let baseOffset = minSlabIdx * slabStride
    let gFirst: MatrixWeightView
    let uFirst: MatrixWeightView

    switch source.gateUpLayout {
    case .split(_, _, let gFormat, let uFormat, let gSlice, _):
      guard gFormat == uFormat else { return nil }
      gFirst = try MatrixWeightView(
        buffer: arenaBuffer,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: gFormat,
        byteOffset: baseOffset
      )
      uFirst = try MatrixWeightView(
        buffer: arenaBuffer,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: uFormat,
        byteOffset: baseOffset + gSlice
      )
    case .fused(_, let guFormat, let sliceBytes):
      guard sliceBytes.isMultiple(of: 2) else { return nil }
      let halfSlice = sliceBytes / 2
      gFirst = try MatrixWeightView(
        buffer: arenaBuffer,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: guFormat,
        byteOffset: baseOffset
      )
      guard gFirst.byteLength == halfSlice else { return nil }
      uFirst = try MatrixWeightView(
        buffer: arenaBuffer,
        outFeatures: moeIntermediateSize,
        inFeatures: hiddenSize,
        quantFormat: guFormat,
        byteOffset: baseOffset + halfSlice
      )
    }

    let dFirst = try MatrixWeightView(
      buffer: arenaBuffer,
      outFeatures: hiddenSize,
      inFeatures: moeIntermediateSize,
      quantFormat: source.downFormat,
      byteOffset: baseOffset + source.gateUpLayout.totalSliceBytes
    )

    guard
      let gMat = ExpertMatrix(first: gFirst, stride: slabStride, count: spanCount),
      let uMat = ExpertMatrix(first: uFirst, stride: slabStride, count: spanCount),
      let dMat = ExpertMatrix(first: dFirst, stride: slabStride, count: spanCount)
    else {
      return nil
    }
    return (gMat, uMat, dMat)
  }

  // 単 GPU オフロード層の Decode（seqLen == 1）高速経路:
  // 1. Shared Expert を router 同期の後に回すことで、Shared + スラブヒット GPU Expert 群全体を
  //    kickPendingWork() 経由で CPU AVX2 ミス Expert 群と 100% 並列重複させる。
  // 2. 同一 256 MiB アリーナ内のスラブヒット群を OffloadedArenaMoEGroup へまとめ、
  //    融合 Shared (gate_up_silu_vec4) + 単一 quantize_q8_1 + moe_gate_up_q81_dp4a + moe_down_reduce_dp4a で一括実行する。
  internal func tryForwardOffloadedDecodeFast(
    hiddenStates: TensorView,
    selections: [ExpertSelection],
    prefetchedHostInput: [Float]?,
    source: OffloadedExpertSource,
    gpu: any IndirectMoEBackend
  ) throws -> TensorView? {
    guard canUseOffloadedArenaDecodeBatch(source: source, gpu: gpu) else {
      return nil
    }
    let manager = source.context.offloadManager
    let slabStride = manager.slabStrideBytes

    var acquiredOffload: [OffloadManager.AcquiredExpert] = []
    acquiredOffload.reserveCapacity(selections.count)
    defer {
      for acq in acquiredOffload {
        try? manager.releaseExpert(acq)
      }
    }

    struct ArenaHit {
      let expertIndex: Int
      let slabIdx: Int
      let weight: Float
    }

    var arenaOrder: [DeviceBuffer] = []
    var hitsByArena: [UInt64: [ArenaHit]] = [:]
    var cpuFallbackItems: [CPUFallbackItem] = []

    for selection in selections {
      let e = selection.expertIndex
      let key = ExpertKey(layerIndex: layerIndex, expertIndex: e)
      let acq = try manager.acquireExpertSegmented(
        key: key,
        byteLength: source.slabByteLength,
        provideSegments: { uploadSegment in
          try provideExpertSegments(expertIndex: e, source: source, uploadSegment: uploadSegment)
        }
      )
      acquiredOffload.append(acq)
      switch acq {
      case .vramSlab(_, _, let slabBuffer, let slabOffset, _, _):
        if slabOffset >= 0 && slabOffset.isMultiple(of: slabStride) {
          if hitsByArena[slabBuffer.id] == nil {
            arenaOrder.append(slabBuffer)
            hitsByArena[slabBuffer.id] = []
          }
          hitsByArena[slabBuffer.id]?.append(
            ArenaHit(expertIndex: e, slabIdx: slabOffset / slabStride, weight: selection.weight)
          )
        } else {
          cpuFallbackItems.append(
            CPUFallbackItem(expertIndex: e, tokenIndices: [0], tokenWeights: [selection.weight])
          )
        }
      case .cpuFallback:
        cpuFallbackItems.append(
          CPUFallbackItem(expertIndex: e, tokenIndices: [0], tokenWeights: [selection.weight])
        )
      }
    }

    var arenaGroups: [OffloadedArenaMoEGroup] = []
    arenaGroups.reserveCapacity(arenaOrder.count)
    for arenaBuf in arenaOrder {
      guard let hits = hitsByArena[arenaBuf.id], !hits.isEmpty else { continue }
      let minIdx = hits.map(\.slabIdx).min()!
      let maxIdx = hits.map(\.slabIdx).max()!
      let span = maxIdx - minIdx + 1
      if let mats = try makeArenaExpertMatrices(
        arenaBuffer: arenaBuf,
        minSlabIdx: minIdx,
        spanCount: span,
        slabStride: slabStride,
        source: source
      ) {
        arenaGroups.append(
          OffloadedArenaMoEGroup(
            gate: mats.gate,
            up: mats.up,
            down: mats.down,
            localExpertIndices: hits.map { $0.slabIdx - minIdx },
            weights: hits.map(\.weight)
          )
        )
      } else {
        for hit in hits {
          cpuFallbackItems.append(
            CPUFallbackItem(
              expertIndex: hit.expertIndex, tokenIndices: [0], tokenWeights: [hit.weight])
          )
        }
      }
    }

    guard
      let accumView = try gpu.forwardOffloadedMoEDecode(
        hiddenStates: hiddenStates,
        sharedGateProj: sharedGateProj,
        sharedUpProj: sharedUpProj,
        sharedDownProj: sharedDownProj,
        sharedExpertGate: sharedExpertGate,
        arenaGroups: arenaGroups
      )
    else {
      return nil
    }

    do {
      if !cpuFallbackItems.isEmpty {
        try gpu.kickPendingWork()
        let hostInput: [Float]
        if let prefetchedHostInput {
          hostInput = prefetchedHostInput
        } else {
          hostInput = try gpu.downloadFloat32(hiddenStates)
        }
        let cpuAccum = try runExpertsBatchOnCPUFallback(
          items: cpuFallbackItems,
          hiddenStates: hostInput,
          seqLen: 1,
          source: source
        )
        let cpuView = try gpu.uploadFloat32(cpuAccum, shape: hiddenStates.shape)
        defer { gpu.release(cpuView.buffer) }
        try gpu.elementwiseAdd(lhs: accumView, rhs: cpuView, output: accumView)
      }
      return accumView
    } catch {
      gpu.release(accumView.buffer)
      throw error
    }
  }

  // 単 GPU オフロード層の Prefill（seqLen >= 16）高速経路:
  // すでに VRAM アリーナへ常駐しているスラブヒット Expert 群をアリーナごとにまとめ、
  // gatherRows / quantize_q8_1 / scatterAdd ゼロの CoopMat Tensor Core (forwardStreamedMoEMiniBatch) で一括処理する。
  internal func dispatchResidentArenaPrefillBatches(
    orderedExperts: [(key: Int, value: [(token: Int, weight: Float)])],
    hiddenStates: TensorView,
    accumView: TensorView,
    source: OffloadedExpertSource,
    gpu: any IndirectMoEBackend,
    cpuFallbackItems: inout [CPUFallbackItem]
  ) throws -> [(key: Int, value: [(token: Int, weight: Float)])] {
    let manager = source.context.offloadManager
    let maxPin = min(256, manager.policy.expertSlabCount)
    guard maxPin >= 4, canUseOffloadedArenaPrefillCoopMat(source: source, gpu: gpu) else {
      return orderedExperts
    }

    var residentBatch: [(key: Int, value: [(token: Int, weight: Float)])] = []
    var remaining: [(key: Int, value: [(token: Int, weight: Float)])] = []
    for entry in orderedExperts {
      let key = ExpertKey(layerIndex: layerIndex, expertIndex: entry.key)
      if residentBatch.count < maxPin && manager.isResidentInVRAM(key) {
        residentBatch.append(entry)
      } else {
        remaining.append(entry)
      }
    }
    guard !residentBatch.isEmpty else { return orderedExperts }

    let slabStride = manager.slabStrideBytes
    var acquiredOffload: [OffloadManager.AcquiredExpert] = []
    acquiredOffload.reserveCapacity(residentBatch.count)
    defer {
      for acq in acquiredOffload {
        try? manager.releaseExpert(acq)
      }
    }

    struct ArenaPrefillHit {
      let expertIndex: Int
      let slabIdx: Int
      let assignments: [(token: Int, weight: Float)]
    }

    var arenaOrder: [DeviceBuffer] = []
    var hitsByArena: [UInt64: [ArenaPrefillHit]] = [:]

    for (e, assignments) in residentBatch {
      let key = ExpertKey(layerIndex: layerIndex, expertIndex: e)
      let acq = try manager.acquireExpertSegmented(
        key: key,
        byteLength: source.slabByteLength,
        provideSegments: { uploadSegment in
          try provideExpertSegments(expertIndex: e, source: source, uploadSegment: uploadSegment)
        }
      )
      acquiredOffload.append(acq)
      switch acq {
      case .vramSlab(_, _, let slabBuffer, let slabOffset, _, _):
        if slabOffset >= 0 && slabOffset.isMultiple(of: slabStride) {
          if hitsByArena[slabBuffer.id] == nil {
            arenaOrder.append(slabBuffer)
            hitsByArena[slabBuffer.id] = []
          }
          hitsByArena[slabBuffer.id]?.append(
            ArenaPrefillHit(
              expertIndex: e,
              slabIdx: slabOffset / slabStride,
              assignments: assignments
            )
          )
        } else {
          cpuFallbackItems.append(
            CPUFallbackItem(
              expertIndex: e,
              tokenIndices: assignments.map(\.token),
              tokenWeights: assignments.map(\.weight)
            )
          )
        }
      case .cpuFallback:
        cpuFallbackItems.append(
          CPUFallbackItem(
            expertIndex: e,
            tokenIndices: assignments.map(\.token),
            tokenWeights: assignments.map(\.weight)
          )
        )
      }
    }

    for arenaBuf in arenaOrder {
      guard let hits = hitsByArena[arenaBuf.id], !hits.isEmpty else { continue }
      let minIdx = hits.map(\.slabIdx).min()!
      let maxIdx = hits.map(\.slabIdx).max()!
      let span = maxIdx - minIdx + 1
      var dispatched = false
      if let mats = try makeArenaExpertMatrices(
        arenaBuffer: arenaBuf,
        minSlabIdx: minIdx,
        spanCount: span,
        slabStride: slabStride,
        source: source
      ) {
        var localAssignments = Array(repeating: [(token: Int, weight: Float)](), count: span)
        for hit in hits {
          localAssignments[hit.slabIdx - minIdx] = hit.assignments
        }
        dispatched = try gpu.forwardStreamedMoEMiniBatch(
          input: hiddenStates,
          gate: mats.gate,
          up: mats.up,
          down: mats.down,
          assignmentsByLocalExpert: localAssignments,
          accum: accumView
        )
      }
      if !dispatched {
        for hit in hits {
          cpuFallbackItems.append(
            CPUFallbackItem(
              expertIndex: hit.expertIndex,
              tokenIndices: hit.assignments.map(\.token),
              tokenWeights: hit.assignments.map(\.weight)
            )
          )
        }
      }
    }

    return remaining
  }
}
