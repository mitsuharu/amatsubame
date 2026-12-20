import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

public struct ExpertSelection: Sendable, Equatable {
  public let expertIndex: Int
  public let weight: Float

  public init(expertIndex: Int, weight: Float) {
    self.expertIndex = expertIndex
    self.weight = weight
  }
}

public enum MoERouter {
  // Softmax 済み確率ベクトルから Top-K エキスパートを選び、必要に応じて重みを正規化する。
  public static func selectTopK(
    probabilities: [Float],
    topK: Int,
    normalizeWeights: Bool = true
  ) -> [ExpertSelection] {
    let k = min(topK, probabilities.count)
    guard k > 0 else { return [] }

    let ranked = probabilities.indices.sorted { lhs, rhs in
      if probabilities[lhs] != probabilities[rhs] {
        return probabilities[lhs] > probabilities[rhs]
      }
      return lhs < rhs
    }

    var selected = ranked.prefix(k).map { index in
      ExpertSelection(expertIndex: index, weight: probabilities[index])
    }

    if normalizeWeights {
      let sum = selected.reduce(Float(0)) { $0 + $1.weight }
      if sum > 0 {
        let invSum = 1.0 / sum
        selected = selected.map {
          ExpertSelection(expertIndex: $0.expertIndex, weight: $0.weight * invSum)
        }
      }
    }
    return selected
  }
}

// Qwen4 の Sparse MoE ブロック（256 Routed Experts Top-8 + Sigmoid ゲート付き Shared Expert）。
// offloadContext が nil の場合は全エキスパートを backend 常駐させ、
// 指定時は VRAM スラブ LRU キャッシュ（DMA）＋ CPU ハイブリッド実行を行う。
public struct Qwen4SparseMoE: Sendable {
  private enum ExpertGateUpLayout: Sendable {
    case fused(key: String, format: QuantFormat, sliceBytes: Int)
    case split(
      gateKey: String,
      upKey: String,
      gateFormat: QuantFormat,
      upFormat: QuantFormat,
      gateSliceBytes: Int,
      upSliceBytes: Int
    )

    var totalSliceBytes: Int {
      switch self {
      case .fused(_, _, let sliceBytes):
        return sliceBytes
      case .split(_, _, _, _, let gateSliceBytes, let upSliceBytes):
        return gateSliceBytes + upSliceBytes
      }
    }
  }

  private struct OffloadedExpertSource: Sendable {
    let store: any WeightStore
    let context: MoEOffloadContext
    let gateUpLayout: ExpertGateUpLayout
    let downKey: String
    let downFormat: QuantFormat
    let downSliceBytes: Int

    var slabByteLength: Int {
      gateUpLayout.totalSliceBytes + downSliceBytes
    }
  }

  public let layerIndex: Int
  public let hiddenSize: Int
  public let numExperts: Int
  public let numExpertsPerTok: Int
  public let moeIntermediateSize: Int
  public let sharedIntermediateSize: Int
  public let normTopKProb: Bool

  public let routerGate: MatrixWeightView
  // 常駐モード時のみ埋まるエキスパート単位ビュー（オフロード時は空にして VRAM を節約する）
  // Safetensors は fused（expertGateUpViews）、GGUF は split（expertGateViews / expertUpViews）を使用する。
  public let expertGateUpViews: [MatrixWeightView]
  public let expertGateViews: [MatrixWeightView]
  public let expertUpViews: [MatrixWeightView]
  public let expertDownViews: [MatrixWeightView]
  private let offloadedSource: OffloadedExpertSource?

  public let sharedGateProj: MatrixWeightView
  public let sharedUpProj: MatrixWeightView
  public let sharedDownProj: MatrixWeightView
  public let sharedExpertGate: MatrixWeightView

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    normTopKProb: Bool = true,
    offloadContext: MoEOffloadContext? = nil,
    prefix customPrefix: String? = nil
  ) throws {
    self.layerIndex = layerIndex
    self.hiddenSize = config.hiddenSize
    self.numExperts = config.numExperts
    self.numExpertsPerTok = config.numExpertsPerTok
    self.moeIntermediateSize = config.moeIntermediateSize
    self.sharedIntermediateSize = config.sharedExpertIntermediateSize
    self.normTopKProb = normTopKProb

    let prefix = customPrefix ?? "model.language_model.layers.\(layerIndex).mlp"
    self.routerGate = try WeightLoader.loadMatrix(
      named: "\(prefix).gate.weight",
      outFeatures: numExperts,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )

    let gateUpKey = "\(prefix).experts.gate_up_proj"
    let splitGateKey = "\(prefix).experts.gate_proj"
    let splitUpKey = "\(prefix).experts.up_proj"

    let gateUpLayout: ExpertGateUpLayout
    if let gateUpMeta = store.metadata(for: gateUpKey) {
      let expectedGateUp = [numExperts, 2 * moeIntermediateSize, hiddenSize]
      guard gateUpMeta.shape.dimensions == expectedGateUp else {
        throw ModelError.unexpectedTensorShape(
          tensor: gateUpKey,
          expected: expectedGateUp,
          actual: gateUpMeta.shape.dimensions
        )
      }
      gateUpLayout = .fused(
        key: gateUpKey,
        format: gateUpMeta.quantFormat,
        sliceBytes: gateUpMeta.byteLength / numExperts
      )
    } else if let gateMeta = store.metadata(for: splitGateKey),
      let upMeta = store.metadata(for: splitUpKey)
    {
      let expectedSplit = [numExperts, moeIntermediateSize, hiddenSize]
      guard gateMeta.shape.dimensions == expectedSplit else {
        throw ModelError.unexpectedTensorShape(
          tensor: splitGateKey,
          expected: expectedSplit,
          actual: gateMeta.shape.dimensions
        )
      }
      guard upMeta.shape.dimensions == expectedSplit else {
        throw ModelError.unexpectedTensorShape(
          tensor: splitUpKey,
          expected: expectedSplit,
          actual: upMeta.shape.dimensions
        )
      }
      gateUpLayout = .split(
        gateKey: splitGateKey,
        upKey: splitUpKey,
        gateFormat: gateMeta.quantFormat,
        upFormat: upMeta.quantFormat,
        gateSliceBytes: gateMeta.byteLength / numExperts,
        upSliceBytes: upMeta.byteLength / numExperts
      )
    } else {
      throw ModelError.missingTensor(gateUpKey)
    }

    let downKey = "\(prefix).experts.down_proj"
    guard let downMeta = store.metadata(for: downKey) else {
      throw ModelError.missingTensor(downKey)
    }
    let expectedDown = [numExperts, hiddenSize, moeIntermediateSize]
    guard downMeta.shape.dimensions == expectedDown else {
      throw ModelError.unexpectedTensorShape(
        tensor: downKey,
        expected: expectedDown,
        actual: downMeta.shape.dimensions
      )
    }
    let downSliceBytes = downMeta.byteLength / numExperts

    if let offloadContext {
      // オフロードモード: 全エキスパート重みはホスト RAM / mmap に留め、起動時 VRAM を消費しない。
      self.expertGateUpViews = []
      self.expertGateViews = []
      self.expertUpViews = []
      self.expertDownViews = []
      self.offloadedSource = OffloadedExpertSource(
        store: store,
        context: offloadContext,
        gateUpLayout: gateUpLayout,
        downKey: downKey,
        downFormat: downMeta.quantFormat,
        downSliceBytes: downSliceBytes
      )
    } else {
      switch gateUpLayout {
      case .fused(let key, let format, let sliceBytes):
        let totalBytes = sliceBytes * numExperts
        let gateUpBuf = try backend.allocate(bytes: totalBytes, usage: .weights)
        try store.withTensorBytes(for: key) { raw in
          try backend.upload(raw, to: gateUpBuf, offset: 0)
        }
        var gateUpViews: [MatrixWeightView] = []
        gateUpViews.reserveCapacity(numExperts)
        for e in 0..<numExperts {
          gateUpViews.append(
            try MatrixWeightView(
              buffer: gateUpBuf,
              outFeatures: 2 * moeIntermediateSize,
              inFeatures: hiddenSize,
              quantFormat: format,
              byteOffset: e * sliceBytes
            )
          )
        }
        self.expertGateUpViews = gateUpViews
        self.expertGateViews = []
        self.expertUpViews = []

      case .split(let gKey, let uKey, let gFormat, let uFormat, let gSlice, let uSlice):
        let gateBuf = try backend.allocate(bytes: gSlice * numExperts, usage: .weights)
        try store.withTensorBytes(for: gKey) { raw in
          try backend.upload(raw, to: gateBuf, offset: 0)
        }
        let upBuf = try backend.allocate(bytes: uSlice * numExperts, usage: .weights)
        try store.withTensorBytes(for: uKey) { raw in
          try backend.upload(raw, to: upBuf, offset: 0)
        }
        var gViews: [MatrixWeightView] = []
        var uViews: [MatrixWeightView] = []
        gViews.reserveCapacity(numExperts)
        uViews.reserveCapacity(numExperts)
        for e in 0..<numExperts {
          gViews.append(
            try MatrixWeightView(
              buffer: gateBuf,
              outFeatures: moeIntermediateSize,
              inFeatures: hiddenSize,
              quantFormat: gFormat,
              byteOffset: e * gSlice
            )
          )
          uViews.append(
            try MatrixWeightView(
              buffer: upBuf,
              outFeatures: moeIntermediateSize,
              inFeatures: hiddenSize,
              quantFormat: uFormat,
              byteOffset: e * uSlice
            )
          )
        }
        self.expertGateUpViews = []
        self.expertGateViews = gViews
        self.expertUpViews = uViews
      }

      let downBuf = try backend.allocate(bytes: downMeta.byteLength, usage: .weights)
      try store.withTensorBytes(for: downKey) { raw in
        try backend.upload(raw, to: downBuf, offset: 0)
      }
      var downViews: [MatrixWeightView] = []
      downViews.reserveCapacity(numExperts)
      for e in 0..<numExperts {
        downViews.append(
          try MatrixWeightView(
            buffer: downBuf,
            outFeatures: hiddenSize,
            inFeatures: moeIntermediateSize,
            quantFormat: downMeta.quantFormat,
            byteOffset: e * downSliceBytes
          )
        )
      }
      self.expertDownViews = downViews
      self.offloadedSource = nil
    }

    self.sharedGateProj = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert.gate_proj.weight",
      outFeatures: sharedIntermediateSize,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.sharedUpProj = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert.up_proj.weight",
      outFeatures: sharedIntermediateSize,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    self.sharedDownProj = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert.down_proj.weight",
      outFeatures: hiddenSize,
      inFeatures: sharedIntermediateSize,
      from: store,
      onto: backend
    )
    self.sharedExpertGate = try WeightLoader.loadMatrix(
      named: "\(prefix).shared_expert_gate.weight",
      outFeatures: 1,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
  }

  public func forward(
    hiddenStates: TensorView,
    backend: any ComputeBackend
  ) throws -> TensorView {
    guard hiddenStates.shape.rank == 2, hiddenStates.shape.dimensions[1] == hiddenSize else {
      throw ModelError.invalidInputShape(
        component: "Qwen4SparseMoE.forward",
        expected: "[seqLen, \(hiddenSize)]",
        actual: "\(hiddenStates.shape)"
      )
    }
    let seqLen = hiddenStates.shape.dimensions[0]

    // 1. Router: logits -> softmax -> Top-K 選択
    let routerShape = try TensorShape([seqLen, numExperts])
    let routerLogits = try backend.allocateTensor(shape: routerShape)
    defer { backend.release(routerLogits.buffer) }
    try backend.linear(input: hiddenStates, weight: routerGate, output: routerLogits)

    let routerProbsView = try backend.allocateTensor(shape: routerShape)
    defer { backend.release(routerProbsView.buffer) }
    try backend.softmax(input: routerLogits, output: routerProbsView)
    let routerProbs = try backend.downloadFloat32(routerProbsView)

    // 2. Routed Experts（各トークンごとに選ばれた Top-K のみ実行）
    let inputValues = try backend.downloadFloat32(hiddenStates)
    var routedOutput = [Float](repeating: 0, count: seqLen * hiddenSize)

    let singleInShape = try TensorShape([1, hiddenSize])
    let gateUpShape = try TensorShape([1, 2 * moeIntermediateSize])
    let interShape = try TensorShape([1, moeIntermediateSize])

    let tokenInView = try backend.allocateTensor(shape: singleInShape)
    defer { backend.release(tokenInView.buffer) }
    let gateUpOut = try backend.allocateTensor(shape: gateUpShape)
    defer { backend.release(gateUpOut.buffer) }
    let gateHalfView = try backend.allocateTensor(shape: interShape)
    defer { backend.release(gateHalfView.buffer) }
    let upHalfView = try backend.allocateTensor(shape: interShape)
    defer { backend.release(upHalfView.buffer) }
    let actView = try backend.allocateTensor(shape: interShape)
    defer { backend.release(actView.buffer) }
    let expertOutView = try backend.allocateTensor(shape: singleInShape)
    defer { backend.release(expertOutView.buffer) }

    for t in 0..<seqLen {
      let probStart = t * numExperts
      let tokenProbs = Array(routerProbs[probStart..<(probStart + numExperts)])
      let selections = MoERouter.selectTopK(
        probabilities: tokenProbs,
        topK: numExpertsPerTok,
        normalizeWeights: normTopKProb
      )

      let inStart = t * hiddenSize
      let tokenRow = Array(inputValues[inStart..<(inStart + hiddenSize)])
      try tokenRow.withUnsafeBytes { raw in
        try backend.upload(raw, to: tokenInView.buffer, offset: 0)
      }

      for selection in selections {
        let e = selection.expertIndex
        let expertValues: [Float]
        if let offloadedSource {
          expertValues = try runOffloadedExpert(
            expertIndex: e,
            tokenRow: tokenRow,
            tokenInView: tokenInView,
            gateUpOut: gateUpOut,
            gateHalfView: gateHalfView,
            upHalfView: upHalfView,
            actView: actView,
            expertOutView: expertOutView,
            source: offloadedSource,
            gpuBackend: backend
          )
        } else if !expertGateUpViews.isEmpty {
          expertValues = try runExpertWithViews(
            tokenInView: tokenInView,
            gateUpView: expertGateUpViews[e],
            downView: expertDownViews[e],
            gateUpOut: gateUpOut,
            gateHalfView: gateHalfView,
            upHalfView: upHalfView,
            actView: actView,
            expertOutView: expertOutView,
            backend: backend
          )
        } else {
          expertValues = try runSplitExpertWithViews(
            tokenInView: tokenInView,
            gateView: expertGateViews[e],
            upView: expertUpViews[e],
            downView: expertDownViews[e],
            gateHalfView: gateHalfView,
            upHalfView: upHalfView,
            actView: actView,
            expertOutView: expertOutView,
            backend: backend
          )
        }
        let weight = selection.weight
        for d in 0..<hiddenSize {
          routedOutput[inStart + d] += expertValues[d] * weight
        }
      }
    }

    // 3. Shared Expert + Sigmoid Gate
    let sharedInterShape = try TensorShape([seqLen, sharedIntermediateSize])
    let sGate = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sGate.buffer) }
    let sUp = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sUp.buffer) }
    let sAct = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sAct.buffer) }
    let sOut = try backend.allocateTensor(shape: hiddenStates.shape)
    defer { backend.release(sOut.buffer) }

    try backend.linear(input: hiddenStates, weight: sharedGateProj, output: sGate)
    try backend.linear(input: hiddenStates, weight: sharedUpProj, output: sUp)
    try backend.siluMul(gate: sGate, up: sUp, output: sAct)
    try backend.linear(input: sAct, weight: sharedDownProj, output: sOut)

    let sGateScalarShape = try TensorShape([seqLen, 1])
    let sGateRaw = try backend.allocateTensor(shape: sGateScalarShape)
    defer { backend.release(sGateRaw.buffer) }
    let sGateSig = try backend.allocateTensor(shape: sGateScalarShape)
    defer { backend.release(sGateSig.buffer) }
    try backend.linear(input: hiddenStates, weight: sharedExpertGate, output: sGateRaw)
    try backend.sigmoid(input: sGateRaw, output: sGateSig)

    let sharedValues = try backend.downloadFloat32(sOut)
    let sharedGateValues = try backend.downloadFloat32(sGateSig)

    // 4. Routed + Sigmoid-gated Shared 合算
    for t in 0..<seqLen {
      let gateScale = sharedGateValues[t]
      let base = t * hiddenSize
      for d in 0..<hiddenSize {
        routedOutput[base + d] += sharedValues[base + d] * gateScale
      }
    }

    return try backend.uploadFloat32(routedOutput, shape: hiddenStates.shape)
  }

  // ホットエキスパートを VRAM スラブへ事前ロードする（hybridCPUFallback 運用向け）。
  public func preloadExpert(expertIndex: Int) throws -> Bool {
    guard let source = offloadedSource else { return false }
    let key = ExpertKey(layerIndex: layerIndex, expertIndex: expertIndex)
    return try source.context.offloadManager.preloadExpert(
      key: key,
      byteLength: source.slabByteLength,
      provideBytes: { upload in
        let packed = try packExpertBytes(expertIndex: expertIndex, source: source)
        try packed.withUnsafeBytes(upload)
      }
    )
  }

  // MARK: - 内部エキスパート実行ヘルパ

  private func runExpertWithViews(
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
    try backend.linear(input: tokenInView, weight: gateUpView, output: gateUpOut)
    let gu = try backend.downloadFloat32(gateUpOut)
    let gateSlice = Array(gu[0..<moeIntermediateSize])
    let upSlice = Array(gu[moeIntermediateSize..<(2 * moeIntermediateSize)])

    try gateSlice.withUnsafeBytes { try backend.upload($0, to: gateHalfView.buffer, offset: 0) }
    try upSlice.withUnsafeBytes { try backend.upload($0, to: upHalfView.buffer, offset: 0) }
    try backend.siluMul(gate: gateHalfView, up: upHalfView, output: actView)
    try backend.linear(input: actView, weight: downView, output: expertOutView)
    return try backend.downloadFloat32(expertOutView)
  }

  private func runSplitExpertWithViews(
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
    try backend.linear(input: tokenInView, weight: gateView, output: gateHalfView)
    try backend.linear(input: tokenInView, weight: upView, output: upHalfView)
    try backend.siluMul(gate: gateHalfView, up: upHalfView, output: actView)
    try backend.linear(input: actView, weight: downView, output: expertOutView)
    return try backend.downloadFloat32(expertOutView)
  }

  private func runOffloadedExpert(
    expertIndex: Int,
    tokenRow: [Float],
    tokenInView: TensorView,
    gateUpOut: TensorView,
    gateHalfView: TensorView,
    upHalfView: TensorView,
    actView: TensorView,
    expertOutView: TensorView,
    source: OffloadedExpertSource,
    gpuBackend: any ComputeBackend
  ) throws -> [Float] {
    let key = ExpertKey(layerIndex: layerIndex, expertIndex: expertIndex)
    return try source.context.offloadManager.withExpert(
      key: key,
      byteLength: source.slabByteLength,
      provideBytes: { upload in
        let packed = try packExpertBytes(expertIndex: expertIndex, source: source)
        try packed.withUnsafeBytes(upload)
      },
      body: { acquired in
        switch acquired {
        case .vramSlab(_, _, let slabBuffer, _, _):
          let downView = try MatrixWeightView(
            buffer: slabBuffer,
            outFeatures: hiddenSize,
            inFeatures: moeIntermediateSize,
            quantFormat: source.downFormat,
            byteOffset: source.gateUpLayout.totalSliceBytes
          )
          switch source.gateUpLayout {
          case .fused(_, let format, _):
            let gateUpView = try MatrixWeightView(
              buffer: slabBuffer,
              outFeatures: 2 * moeIntermediateSize,
              inFeatures: hiddenSize,
              quantFormat: format,
              byteOffset: 0
            )
            return try runExpertWithViews(
              tokenInView: tokenInView,
              gateUpView: gateUpView,
              downView: downView,
              gateUpOut: gateUpOut,
              gateHalfView: gateHalfView,
              upHalfView: upHalfView,
              actView: actView,
              expertOutView: expertOutView,
              backend: gpuBackend
            )
          case .split(_, _, let gFormat, let uFormat, let gSlice, _):
            let gateView = try MatrixWeightView(
              buffer: slabBuffer,
              outFeatures: moeIntermediateSize,
              inFeatures: hiddenSize,
              quantFormat: gFormat,
              byteOffset: 0
            )
            let upView = try MatrixWeightView(
              buffer: slabBuffer,
              outFeatures: moeIntermediateSize,
              inFeatures: hiddenSize,
              quantFormat: uFormat,
              byteOffset: gSlice
            )
            return try runSplitExpertWithViews(
              tokenInView: tokenInView,
              gateView: gateView,
              upView: upView,
              downView: downView,
              gateHalfView: gateHalfView,
              upHalfView: upHalfView,
              actView: actView,
              expertOutView: expertOutView,
              backend: gpuBackend
            )
          }

        case .cpuFallback:
          // コールドエキスパートを PCIe 転送せずホスト CPU 上で直接計算し、
          // 結果ベクトル（[hiddenSize]）だけを返すハイブリッド実行パス。
          return try runExpertOnCPUFallback(
            expertIndex: expertIndex,
            tokenRow: tokenRow,
            source: source
          )
        }
      }
    )
  }

  private func runExpertOnCPUFallback(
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

  private func packExpertBytes(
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
