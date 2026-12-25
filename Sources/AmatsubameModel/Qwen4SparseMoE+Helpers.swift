import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights
import Foundation

// Qwen4SparseMoE のエキスパート単体実行・DMA オフロード・CPU AVX2 ハイブリッド計算ヘルパ。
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
}
