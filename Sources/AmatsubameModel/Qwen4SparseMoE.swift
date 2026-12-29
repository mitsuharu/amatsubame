import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights
import Foundation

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
  internal enum ExpertGateUpLayout: Sendable {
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

  internal struct OffloadedExpertSource: Sendable {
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
  internal let indirect: (gate: ExpertMatrix, up: ExpertMatrix, down: ExpertMatrix)?
  internal let offloadedSource: OffloadedExpertSource?

  /// この層の Routed Expert がオフロード（VRAM スラブ＋CPU フォールバック）経路で動作するか。
  public var isOffloaded: Bool {
    offloadedSource != nil
  }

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
        try WeightLoader.uploadTensor(
          named: key, byteLength: totalBytes, from: store, to: gateUpBuf, offset: 0, onto: backend)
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
        let gateBytes = gSlice * numExperts
        let gateBuf = try backend.allocate(bytes: gateBytes, usage: .weights)
        try WeightLoader.uploadTensor(
          named: gKey, byteLength: gateBytes, from: store, to: gateBuf, offset: 0, onto: backend)
        let upBytes = uSlice * numExperts
        let upBuf = try backend.allocate(bytes: upBytes, usage: .weights)
        try WeightLoader.uploadTensor(
          named: uKey, byteLength: upBytes, from: store, to: upBuf, offset: 0, onto: backend)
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
      try WeightLoader.uploadTensor(
        named: downKey, byteLength: downMeta.byteLength, from: store, to: downBuf, offset: 0,
        onto: backend)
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

    // 連続性と 32 bit オフセットはロード時だけ確認する。
    if backend.supportsGPUIndirectMoE,
      let gate = ExpertMatrix(expertGateViews) ?? ExpertMatrix(expertGateUpViews, half: 0),
      let up = ExpertMatrix(expertUpViews) ?? ExpertMatrix(expertGateUpViews, half: 1),
      let down = ExpertMatrix(expertDownViews)
    {
      indirect = (gate, up, down)
    } else {
      indirect = nil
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
    preQuantizedQ81: DeviceBuffer? = nil,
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
    let kCount = min(numExpertsPerTok, numExperts)

    // Decode（seqLen == 1）かつ全 Expert 常駐時は Shared Expert と Routed Expert を 5 ウェーブ並列化し、
    // gate_up 直接 Q8_1 出力＋既存高並列 dp4a_id down 射影で層あたりバリアを 8 → 4 へ半減する。
    if seqLen == 1, (1...16).contains(kCount), let indirect,
      let gpu = backend as? any IndirectMoEBackend,
      let fastOut = try gpu.forwardIndirectMoEDecode(
        hiddenStates: hiddenStates,
        routerGate: routerGate,
        sharedGateProj: sharedGateProj,
        sharedUpProj: sharedUpProj,
        sharedDownProj: sharedDownProj,
        sharedExpertGate: sharedExpertGate,
        routedGate: indirect.gate,
        routedUp: indirect.up,
        routedDown: indirect.down,
        topK: kCount,
        normalizeWeights: normTopKProb,
        preQuantizedInputQ81: preQuantizedQ81
      )
    {
      return fastOut
    }

    // MTP 検証バッチ（seqLen = 2..4）かつ全 Expert 常駐時は Dual Router＋融合 Shared Gate+Up+SiLU＋
    // vkCmdDispatchIndirect 4 行グルーピング dp4a を並列ウェーブ化し、層あたり 3 ディスパッチ・2 バッファを削減する。
    if (2...4).contains(seqLen), (1...16).contains(kCount), let indirect,
      let gpu = backend as? any IndirectMoEBackend,
      let fastBatchOut = try gpu.forwardIndirectMoEBatch4(
        hiddenStates: hiddenStates,
        routerGate: routerGate,
        sharedGateProj: sharedGateProj,
        sharedUpProj: sharedUpProj,
        sharedDownProj: sharedDownProj,
        sharedExpertGate: sharedExpertGate,
        routedGate: indirect.gate,
        routedUp: indirect.up,
        routedDown: indirect.down,
        topK: kCount,
        normalizeWeights: normTopKProb,
        preQuantizedInputQ81: preQuantizedQ81
      )
    {
      return fastBatchOut
    }

    let routerShape = try TensorShape([seqLen, numExperts])
    let routerLogits = try backend.allocateTensor(shape: routerShape)
    defer { backend.release(routerLogits.buffer) }
    try backend.linear(input: hiddenStates, weight: routerGate, output: routerLogits)

    // GPU 上で Softmax + Top-K + 射影 + 重み付き合算を完結させ、
    // Decode（seqLen == 1）・MTP 検証（seqLen = 2..4）・Prefill（seqLen >= 2）すべてで
    // 毎層の CPU Top-K 同期と 256 エキスパート個別ディスパッチ爆発を撤廃する。
    if seqLen >= 1, (1...16).contains(kCount), let indirect,
      let gpu = backend as? any IndirectMoEBackend
    {
      let sharedInterShape = try TensorShape([seqLen, sharedIntermediateSize])
      let sGate = try backend.allocateTensor(shape: sharedInterShape)
      defer { backend.release(sGate.buffer) }
      let sUp = try backend.allocateTensor(shape: sharedInterShape)
      defer { backend.release(sUp.buffer) }
      let sGateScalarShape = try TensorShape([seqLen, 1])
      let sGateRaw = try backend.allocateTensor(shape: sGateScalarShape)
      defer { backend.release(sGateRaw.buffer) }

      try backend.linear(input: hiddenStates, weight: sharedGateProj, output: sGate)
      try backend.linear(input: hiddenStates, weight: sharedUpProj, output: sUp)
      try backend.linear(input: hiddenStates, weight: sharedExpertGate, output: sGateRaw)

      let sAct = try backend.allocateTensor(shape: sharedInterShape)
      defer { backend.release(sAct.buffer) }
      try backend.siluMul(gate: sGate, up: sUp, output: sAct)

      let accumView = try backend.allocateTensor(shape: hiddenStates.shape)
      do {
        try backend.linear(input: sAct, weight: sharedDownProj, output: accumView)
        try backend.sigmoidScaleRows(src: accumView, rowLogits: sGateRaw, dst: accumView)

        // 長大プロンプトでも中間バッファ（[chunk * topK, hiddenSize]）の VRAM を抑えつつ、
        // 512 トークンチャンク時は 1 パスで 16 行/Expert の CoopMat32 グルーピングを完結させる。
        let maxChunkTokens = max(1, min(512, 65535 / kCount))
        var startToken = 0
        while startToken < seqLen {
          let chunkLen = min(maxChunkTokens, seqLen - startToken)
          let chunkLogits = try TensorView(
            buffer: routerLogits.buffer,
            shape: try TensorShape([chunkLen, numExperts]),
            dtype: .float32,
            byteOffset: routerLogits.byteOffset + startToken * numExperts * 4
          )
          let chunkHidden = try TensorView(
            buffer: hiddenStates.buffer,
            shape: try TensorShape([chunkLen, hiddenSize]),
            dtype: .float32,
            byteOffset: hiddenStates.byteOffset + startToken * hiddenSize * 4
          )
          let chunkAccum = try TensorView(
            buffer: accumView.buffer,
            shape: try TensorShape([chunkLen, hiddenSize]),
            dtype: .float32,
            byteOffset: accumView.byteOffset + startToken * hiddenSize * 4
          )
          let packed = try gpu.allocate(bytes: chunkLen * 8 * kCount, usage: .storage)
          defer { gpu.release(packed) }
          try gpu.moeRouterTopKDevice(
            logits: chunkLogits, topK: kCount, normalizeWeights: normTopKProb, outPacked: packed)
          try gpu.forwardIndirectMoERoutedPrefill(
            input: chunkHidden,
            gate: indirect.gate,
            up: indirect.up,
            down: indirect.down,
            topkPacked: packed,
            topK: kCount,
            accum: chunkAccum
          )
          startToken += chunkLen
        }
        return accumView
      } catch {
        backend.release(accumView.buffer)
        throw error
      }
    }

    // オフロード経路では routerLogits のみを先にフラッシュして (Top-K, hiddenStates) を CPU へ取得し、
    // Shared Expert とスラブヒット GPU Expert 群を後段の kickPendingWork() で CPU AVX2 と並列重複させる。
    let prefetchHiddenForCPU: Bool
    if let offloadedSource {
      let strat = offloadedSource.context.offloadManager.policy.missStrategy
      prefetchHiddenForCPU = (strat == .hybridCPUFallback || strat == .hybridWarmupCPU)
    } else {
      prefetchHiddenForCPU = false
    }

    let topKResult: (indices: [Int], weights: [Float])
    var prefetchedHostInput: [Float]?
    if prefetchHiddenForCPU {
      let combined = try backend.moeRouterTopKAndHidden(
        logits: routerLogits,
        hiddenStates: hiddenStates,
        topK: kCount,
        normalizeWeights: normTopKProb
      )
      topKResult = (combined.indices, combined.weights)
      prefetchedHostInput = combined.hidden
    } else {
      topKResult = try backend.moeRouterTopK(
        logits: routerLogits,
        topK: kCount,
        normalizeWeights: normTopKProb
      )
    }

    if seqLen == 1,
      let offloadedSource,
      let gpu = backend as? any IndirectMoEBackend
    {
      var selections: [ExpertSelection] = []
      selections.reserveCapacity(kCount)
      for j in 0..<kCount {
        selections.append(
          ExpertSelection(expertIndex: topKResult.indices[j], weight: topKResult.weights[j])
        )
      }
      if let fastOffloadOut = try tryForwardOffloadedDecodeFast(
        hiddenStates: hiddenStates,
        selections: selections,
        prefetchedHostInput: prefetchedHostInput,
        source: offloadedSource,
        gpu: gpu
      ) {
        return fastOffloadOut
      }
    }

    let sharedInterShape = try TensorShape([seqLen, sharedIntermediateSize])
    let sGate = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sGate.buffer) }
    let sUp = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sUp.buffer) }
    let sGateScalarShape = try TensorShape([seqLen, 1])
    let sGateRaw = try backend.allocateTensor(shape: sGateScalarShape)
    defer { backend.release(sGateRaw.buffer) }

    try backend.linear(input: hiddenStates, weight: sharedGateProj, output: sGate)
    try backend.linear(input: hiddenStates, weight: sharedUpProj, output: sUp)
    try backend.linear(input: hiddenStates, weight: sharedExpertGate, output: sGateRaw)

    let sAct = try backend.allocateTensor(shape: sharedInterShape)
    defer { backend.release(sAct.buffer) }
    try backend.siluMul(gate: sGate, up: sUp, output: sAct)

    let accumView = try backend.allocateTensor(shape: hiddenStates.shape)
    do {
      try backend.linear(input: sAct, weight: sharedDownProj, output: accumView)
      try backend.sigmoidScaleRows(src: accumView, rowLogits: sGateRaw, dst: accumView)
    } catch {
      backend.release(accumView.buffer)
      throw error
    }

    // 2A. Decode 高速経路（seqLen == 1）:
    //     全 Top-K エキスパートをウェーブ並列実行（全 gate+up -> 全 siluMul -> 全 down -> 合算）し、
    //     不要な GPU パイプライン停止を省いて RTX 4070 の全 SM を同時稼働させる。
    if seqLen == 1 {
      var selections: [ExpertSelection] = []
      selections.reserveCapacity(kCount)
      for j in 0..<kCount {
        selections.append(
          ExpertSelection(expertIndex: topKResult.indices[j], weight: topKResult.weights[j])
        )
      }

      let singleInShape = try TensorShape([1, hiddenSize])
      let gateUpShape = try TensorShape([1, 2 * moeIntermediateSize])
      let interShape = try TensorShape([1, moeIntermediateSize])

      let canWaveParallel =
        offloadedSource == nil
        || (offloadedSource!.context.offloadManager.policy.expertSlabCount >= selections.count)

      if canWaveParallel {
        struct WaveSlot {
          let expertIndex: Int
          let weight: Float
          let gateView: MatrixWeightView?
          let upView: MatrixWeightView?
          let gateUpView: MatrixWeightView?
          let downView: MatrixWeightView
          let gateBuf: TensorView?
          let upBuf: TensorView?
          let gateUpBuf: TensorView?
          let actBuf: TensorView
          let outBuf: TensorView
        }

        var acquiredOffload: [OffloadManager.AcquiredExpert] = []
        acquiredOffload.reserveCapacity(selections.count)
        defer {
          if let offloadedSource {
            for acq in acquiredOffload {
              try? offloadedSource.context.offloadManager.releaseExpert(acq)
            }
          }
        }

        var waveSlots: [WaveSlot] = []
        waveSlots.reserveCapacity(selections.count)
        defer {
          for slot in waveSlots {
            if let b = slot.gateBuf { backend.release(b.buffer) }
            if let b = slot.upBuf { backend.release(b.buffer) }
            if let b = slot.gateUpBuf { backend.release(b.buffer) }
            backend.release(slot.actBuf.buffer)
            backend.release(slot.outBuf.buffer)
          }
        }

        var lazyHostInput: [Float]? = prefetchedHostInput
        var cpuFallbackItems: [CPUFallbackItem] = []

        // スラブを一括ピン留めし、GPU 実行対象と CPU フォールバック対象を仕分ける
        for selection in selections {
          let e = selection.expertIndex
          let weight = selection.weight
          if let offloadedSource {
            let key = ExpertKey(layerIndex: layerIndex, expertIndex: e)
            let acq = try offloadedSource.context.offloadManager.acquireExpertSegmented(
              key: key,
              byteLength: offloadedSource.slabByteLength,
              provideSegments: { uploadSegment in
                try provideExpertSegments(
                  expertIndex: e,
                  source: offloadedSource,
                  uploadSegment: uploadSegment
                )
              }
            )
            acquiredOffload.append(acq)
            switch acq {
            case .vramSlab(_, _, let slabBuffer, let slabOffset, _, _):
              let downView = try MatrixWeightView(
                buffer: slabBuffer,
                outFeatures: hiddenSize,
                inFeatures: moeIntermediateSize,
                quantFormat: offloadedSource.downFormat,
                byteOffset: slabOffset + offloadedSource.gateUpLayout.totalSliceBytes
              )
              let actBuf = try backend.allocateTensor(shape: interShape)
              let outBuf = try backend.allocateTensor(shape: singleInShape)
              switch offloadedSource.gateUpLayout {
              case .fused(_, let format, _):
                let guView = try MatrixWeightView(
                  buffer: slabBuffer,
                  outFeatures: 2 * moeIntermediateSize,
                  inFeatures: hiddenSize,
                  quantFormat: format,
                  byteOffset: slabOffset
                )
                let guBuf = try backend.allocateTensor(shape: gateUpShape)
                waveSlots.append(
                  WaveSlot(
                    expertIndex: e,
                    weight: weight,
                    gateView: nil,
                    upView: nil,
                    gateUpView: guView,
                    downView: downView,
                    gateBuf: nil,
                    upBuf: nil,
                    gateUpBuf: guBuf,
                    actBuf: actBuf,
                    outBuf: outBuf
                  )
                )
              case .split(_, _, let gFormat, let uFormat, let gSlice, let uSlice):
                if gFormat == uFormat && gSlice == uSlice {
                  // スラブ上で gate と up は連続配置（[0..<gSlice] と [gSlice..<2*gSlice]）かつ同一量子化形式のため、
                  // 1 本の [2*I, H] 結合射影として実行し Wave 1 のディスパッチ数と一時バッファ数を半減する。
                  let guView = try MatrixWeightView(
                    buffer: slabBuffer,
                    outFeatures: 2 * moeIntermediateSize,
                    inFeatures: hiddenSize,
                    quantFormat: gFormat,
                    byteOffset: slabOffset
                  )
                  let guBuf = try backend.allocateTensor(shape: gateUpShape)
                  waveSlots.append(
                    WaveSlot(
                      expertIndex: e,
                      weight: weight,
                      gateView: nil,
                      upView: nil,
                      gateUpView: guView,
                      downView: downView,
                      gateBuf: nil,
                      upBuf: nil,
                      gateUpBuf: guBuf,
                      actBuf: actBuf,
                      outBuf: outBuf
                    )
                  )
                } else {
                  let gView = try MatrixWeightView(
                    buffer: slabBuffer,
                    outFeatures: moeIntermediateSize,
                    inFeatures: hiddenSize,
                    quantFormat: gFormat,
                    byteOffset: slabOffset
                  )
                  let uView = try MatrixWeightView(
                    buffer: slabBuffer,
                    outFeatures: moeIntermediateSize,
                    inFeatures: hiddenSize,
                    quantFormat: uFormat,
                    byteOffset: slabOffset + gSlice
                  )
                  let gBuf = try backend.allocateTensor(shape: interShape)
                  let uBuf = try backend.allocateTensor(shape: interShape)
                  waveSlots.append(
                    WaveSlot(
                      expertIndex: e,
                      weight: weight,
                      gateView: gView,
                      upView: uView,
                      gateUpView: nil,
                      downView: downView,
                      gateBuf: gBuf,
                      upBuf: uBuf,
                      gateUpBuf: nil,
                      actBuf: actBuf,
                      outBuf: outBuf
                    )
                  )
                }
              }
            case .cpuFallback:
              cpuFallbackItems.append(
                CPUFallbackItem(expertIndex: e, tokenIndices: [0], tokenWeights: [weight])
              )
            }
          } else if !expertGateUpViews.isEmpty {
            let guBuf = try backend.allocateTensor(shape: gateUpShape)
            let actBuf = try backend.allocateTensor(shape: interShape)
            let outBuf = try backend.allocateTensor(shape: singleInShape)
            waveSlots.append(
              WaveSlot(
                expertIndex: e,
                weight: weight,
                gateView: nil,
                upView: nil,
                gateUpView: expertGateUpViews[e],
                downView: expertDownViews[e],
                gateBuf: nil,
                upBuf: nil,
                gateUpBuf: guBuf,
                actBuf: actBuf,
                outBuf: outBuf
              )
            )
          } else {
            let gBuf = try backend.allocateTensor(shape: interShape)
            let uBuf = try backend.allocateTensor(shape: interShape)
            let actBuf = try backend.allocateTensor(shape: interShape)
            let outBuf = try backend.allocateTensor(shape: singleInShape)
            waveSlots.append(
              WaveSlot(
                expertIndex: e,
                weight: weight,
                gateView: expertGateViews[e],
                upView: expertUpViews[e],
                gateUpView: nil,
                downView: expertDownViews[e],
                gateBuf: gBuf,
                upBuf: uBuf,
                gateUpBuf: nil,
                actBuf: actBuf,
                outBuf: outBuf
              )
            )
          }
        }

        // Wave 1: 全エキスパートの gate / up 射影（互いに独立バッファのためバリアなしで全 SM 並列）
        for slot in waveSlots {
          if let guView = slot.gateUpView, let guBuf = slot.gateUpBuf {
            try backend.linear(input: hiddenStates, weight: guView, output: guBuf)
          } else if let gView = slot.gateView, let uView = slot.upView,
            let gBuf = slot.gateBuf, let uBuf = slot.upBuf
          {
            try backend.linear(input: hiddenStates, weight: gView, output: gBuf)
            try backend.linear(input: hiddenStates, weight: uView, output: uBuf)
          }
        }

        // Wave 2: 全エキスパートの SwiGLU（SiLU(gate) * up）
        for slot in waveSlots {
          if let guBuf = slot.gateUpBuf {
            let gSlice = try TensorView(
              buffer: guBuf.buffer,
              shape: interShape,
              dtype: .float32,
              byteOffset: guBuf.byteOffset
            )
            let uSlice = try TensorView(
              buffer: guBuf.buffer,
              shape: interShape,
              dtype: .float32,
              byteOffset: guBuf.byteOffset + moeIntermediateSize * 4
            )
            try backend.siluMul(gate: gSlice, up: uSlice, output: slot.actBuf)
          } else if let gBuf = slot.gateBuf, let uBuf = slot.upBuf {
            try backend.siluMul(gate: gBuf, up: uBuf, output: slot.actBuf)
          }
        }

        // Wave 3: 全エキスパートの down 射影（互いに独立バッファのためバリアなしで全 SM 並列）
        for slot in waveSlots {
          try backend.linear(input: slot.actBuf, weight: slot.downView, output: slot.outBuf)
        }

        // Wave 4: 全ヒットエキスパート出力を 1 パス融合リダクションで accumView へ合算（8 連続バリアを排除）
        if !waveSlots.isEmpty {
          try backend.moeReduceWeighted(
            accum: accumView,
            expertOutputs: waveSlots.map { $0.outBuf },
            weights: waveSlots.map { $0.weight }
          )
        }

        if !cpuFallbackItems.isEmpty, let offloadedSource {
          // GPU ヒットエキスパート（Wave 1-4）を非同期送信し、CPU ミスエキスパートと同時並列実行する。
          if !waveSlots.isEmpty {
            try backend.kickPendingWork()
          }
          if lazyHostInput == nil {
            lazyHostInput = try backend.downloadFloat32(hiddenStates)
          }
          let cpuAccum = try runExpertsBatchOnCPUFallback(
            items: cpuFallbackItems,
            hiddenStates: lazyHostInput!,
            seqLen: 1,
            source: offloadedSource
          )
          let cpuView = try backend.uploadFloat32(cpuAccum, shape: hiddenStates.shape)
          defer { backend.release(cpuView.buffer) }
          try backend.elementwiseAdd(lhs: accumView, rhs: cpuView, output: accumView)
        }
        return accumView
      }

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

      var lazyHostInput: [Float]? = prefetchedHostInput
      var cpuFallbackItems: [CPUFallbackItem] = []

      for selection in selections {
        let e = selection.expertIndex
        let weight = selection.weight
        if let offloadedSource {
          let key = ExpertKey(layerIndex: layerIndex, expertIndex: e)
          let fellBack: Bool = try offloadedSource.context.offloadManager
            .withExpertSegmented(
              key: key,
              byteLength: offloadedSource.slabByteLength,
              provideSegments: { uploadSegment in
                try provideExpertSegments(
                  expertIndex: e,
                  source: offloadedSource,
                  uploadSegment: uploadSegment
                )
              },
              body: { acquired in
                switch acquired {
                case .vramSlab(_, _, let slabBuffer, let slabOffset, _, _):
                  try executeExpertOnDevice(
                    tokenInView: hiddenStates,
                    slabBuffer: slabBuffer,
                    slabOffset: slabOffset,
                    source: offloadedSource,
                    gateUpOut: gateUpOut,
                    gateHalfView: gateHalfView,
                    upHalfView: upHalfView,
                    actView: actView,
                    expertOutView: expertOutView,
                    backend: backend
                  )
                  try backend.elementwiseAddScaled(
                    lhs: accumView,
                    rhs: expertOutView,
                    scale: weight,
                    output: accumView
                  )
                  return false

                case .cpuFallback:
                  return true
                }
              }
            )
          if fellBack {
            cpuFallbackItems.append(
              CPUFallbackItem(expertIndex: e, tokenIndices: [0], tokenWeights: [weight])
            )
          }
        } else if !expertGateUpViews.isEmpty {
          try runFusedExpertOnDevice(
            tokenInView: hiddenStates,
            gateUpView: expertGateUpViews[e],
            downView: expertDownViews[e],
            gateUpOut: gateUpOut,
            actView: actView,
            expertOutView: expertOutView,
            backend: backend
          )
          try backend.elementwiseAddScaled(
            lhs: accumView,
            rhs: expertOutView,
            scale: weight,
            output: accumView
          )
        } else {
          try runSplitExpertOnDevice(
            tokenInView: hiddenStates,
            gateView: expertGateViews[e],
            upView: expertUpViews[e],
            downView: expertDownViews[e],
            gateHalfView: gateHalfView,
            upHalfView: upHalfView,
            actView: actView,
            expertOutView: expertOutView,
            backend: backend
          )
          try backend.elementwiseAddScaled(
            lhs: accumView,
            rhs: expertOutView,
            scale: weight,
            output: accumView
          )
        }
      }

      if !cpuFallbackItems.isEmpty, let offloadedSource {
        if lazyHostInput == nil {
          lazyHostInput = try backend.downloadFloat32(hiddenStates)
        }
        let cpuAccum = try runExpertsBatchOnCPUFallback(
          items: cpuFallbackItems,
          hiddenStates: lazyHostInput!,
          seqLen: 1,
          source: offloadedSource
        )
        let cpuView = try backend.uploadFloat32(cpuAccum, shape: hiddenStates.shape)
        defer { backend.release(cpuView.buffer) }
        try backend.elementwiseAdd(lhs: accumView, rhs: cpuView, output: accumView)
      }
      return accumView
    }

    // 2B. Prefill バッチ経路（seqLen > 1）:
    //     同一エキスパートを選んだトークン群を GPU 上で gather -> バッチ GEMM -> scatterAdd し、
    //     VRAM 常駐ヒットを先に消化することで同一層内での自己追い出し（Self-Eviction）を防ぐ。
    var assignmentsByExpert: [Int: [(token: Int, weight: Float)]] = [:]
    assignmentsByExpert.reserveCapacity(min(numExperts, seqLen * kCount))
    for t in 0..<seqLen {
      let base = t * kCount
      for j in 0..<kCount {
        let e = topKResult.indices[base + j]
        let w = topKResult.weights[base + j]
        assignmentsByExpert[e, default: []].append((token: t, weight: w))
      }
    }

    var lazyHostInput: [Float]? = prefetchedHostInput
    var cpuFallbackItems: [CPUFallbackItem] = []

    var orderedExperts: [(key: Int, value: [(token: Int, weight: Float)])]
    if let offloadedSource {
      let manager = offloadedSource.context.offloadManager
      let layerIdx = self.layerIndex
      orderedExperts = assignmentsByExpert.sorted { lhs, rhs in
        let lHit = manager.isResidentInVRAM(ExpertKey(layerIndex: layerIdx, expertIndex: lhs.key))
        let rHit = manager.isResidentInVRAM(ExpertKey(layerIndex: layerIdx, expertIndex: rhs.key))
        if lHit != rHit {
          return lHit
        }
        return lhs.key < rhs.key
      }
      if seqLen >= 16, let gpu = backend as? any IndirectMoEBackend {
        orderedExperts = try dispatchResidentArenaPrefillBatches(
          orderedExperts: orderedExperts,
          hiddenStates: hiddenStates,
          accumView: accumView,
          source: offloadedSource,
          gpu: gpu,
          cpuFallbackItems: &cpuFallbackItems
        )
      }
    } else {
      orderedExperts = assignmentsByExpert.sorted(by: { $0.key < $1.key })
    }

    let waveSize: Int
    if let offloadedSource {
      waveSize = max(1, min(8, offloadedSource.context.offloadManager.policy.expertSlabCount))
    } else {
      waveSize = 8
    }

    struct BatchWaveSlot {
      let assignments: [(token: Int, weight: Float)]
      let tokenIndices: [UInt32]
      let tokenWeights: [Float]
      let isSingleToken: Bool
      let inputView: TensorView
      let ownsInputBuffer: Bool
      let gateView: MatrixWeightView?
      let upView: MatrixWeightView?
      let gateUpView: MatrixWeightView?
      let downView: MatrixWeightView
      let gateBuf: TensorView?
      let upBuf: TensorView?
      let gateUpBuf: TensorView?
      let actBuf: TensorView
      let outBuf: TensorView
    }

    let singleRowShape = try TensorShape([1, hiddenSize])
    var chunkStart = 0
    while chunkStart < orderedExperts.count {
      let chunkEnd = min(orderedExperts.count, chunkStart + waveSize)
      let chunk = orderedExperts[chunkStart..<chunkEnd]
      chunkStart = chunkEnd

      var acquiredOffload: [OffloadManager.AcquiredExpert] = []
      acquiredOffload.reserveCapacity(chunk.count)
      defer {
        if let offloadedSource {
          for acq in acquiredOffload {
            try? offloadedSource.context.offloadManager.releaseExpert(acq)
          }
        }
      }

      var waveSlots: [BatchWaveSlot] = []
      waveSlots.reserveCapacity(chunk.count)
      defer {
        for slot in waveSlots {
          if slot.ownsInputBuffer { backend.release(slot.inputView.buffer) }
          if let b = slot.gateBuf { backend.release(b.buffer) }
          if let b = slot.upBuf { backend.release(b.buffer) }
          if let b = slot.gateUpBuf { backend.release(b.buffer) }
          backend.release(slot.actBuf.buffer)
          backend.release(slot.outBuf.buffer)
        }
      }

      for (e, assignments) in chunk {
        let batchCount = assignments.count
        let isSingle = batchCount == 1
        let tokenIndices = assignments.map { UInt32($0.token) }
        let tokenWeights = assignments.map { $0.weight }

        let batchInShape = try TensorShape([batchCount, hiddenSize])
        let batchInterShape = try TensorShape([batchCount, moeIntermediateSize])
        let batchGateUpShape = try TensorShape([batchCount, 2 * moeIntermediateSize])

        func makeInputView() throws -> (TensorView, Bool) {
          if isSingle {
            let view = try TensorView(
              buffer: hiddenStates.buffer,
              shape: singleRowShape,
              dtype: .float32,
              byteOffset: hiddenStates.byteOffset + assignments[0].token * hiddenSize * 4
            )
            return (view, false)
          }
          let view = try backend.allocateTensor(shape: batchInShape)
          return (view, true)
        }

        if let offloadedSource {
          let key = ExpertKey(layerIndex: layerIndex, expertIndex: e)
          let acq = try offloadedSource.context.offloadManager.acquireExpertSegmented(
            key: key,
            byteLength: offloadedSource.slabByteLength,
            provideSegments: { uploadSegment in
              try provideExpertSegments(
                expertIndex: e,
                source: offloadedSource,
                uploadSegment: uploadSegment
              )
            }
          )
          acquiredOffload.append(acq)
          switch acq {
          case .vramSlab(_, _, let slabBuffer, let slabOffset, _, _):
            let (inView, ownsIn) = try makeInputView()
            let downView = try MatrixWeightView(
              buffer: slabBuffer,
              outFeatures: hiddenSize,
              inFeatures: moeIntermediateSize,
              quantFormat: offloadedSource.downFormat,
              byteOffset: slabOffset + offloadedSource.gateUpLayout.totalSliceBytes
            )
            let actBuf = try backend.allocateTensor(shape: batchInterShape)
            let outBuf = try backend.allocateTensor(shape: batchInShape)
            switch offloadedSource.gateUpLayout {
            case .fused(_, let format, _):
              let guView = try MatrixWeightView(
                buffer: slabBuffer,
                outFeatures: 2 * moeIntermediateSize,
                inFeatures: hiddenSize,
                quantFormat: format,
                byteOffset: slabOffset
              )
              let guBuf = try backend.allocateTensor(shape: batchGateUpShape)
              waveSlots.append(
                BatchWaveSlot(
                  assignments: assignments,
                  tokenIndices: tokenIndices,
                  tokenWeights: tokenWeights,
                  isSingleToken: isSingle,
                  inputView: inView,
                  ownsInputBuffer: ownsIn,
                  gateView: nil,
                  upView: nil,
                  gateUpView: guView,
                  downView: downView,
                  gateBuf: nil,
                  upBuf: nil,
                  gateUpBuf: guBuf,
                  actBuf: actBuf,
                  outBuf: outBuf
                )
              )
            case .split(_, _, let gFormat, let uFormat, let gSlice, let uSlice):
              if isSingle && gFormat == uFormat && gSlice == uSlice {
                let guView = try MatrixWeightView(
                  buffer: slabBuffer,
                  outFeatures: 2 * moeIntermediateSize,
                  inFeatures: hiddenSize,
                  quantFormat: gFormat,
                  byteOffset: slabOffset
                )
                let guBuf = try backend.allocateTensor(shape: batchGateUpShape)
                waveSlots.append(
                  BatchWaveSlot(
                    assignments: assignments,
                    tokenIndices: tokenIndices,
                    tokenWeights: tokenWeights,
                    isSingleToken: isSingle,
                    inputView: inView,
                    ownsInputBuffer: ownsIn,
                    gateView: nil,
                    upView: nil,
                    gateUpView: guView,
                    downView: downView,
                    gateBuf: nil,
                    upBuf: nil,
                    gateUpBuf: guBuf,
                    actBuf: actBuf,
                    outBuf: outBuf
                  )
                )
              } else {
                let gView = try MatrixWeightView(
                  buffer: slabBuffer,
                  outFeatures: moeIntermediateSize,
                  inFeatures: hiddenSize,
                  quantFormat: gFormat,
                  byteOffset: slabOffset
                )
                let uView = try MatrixWeightView(
                  buffer: slabBuffer,
                  outFeatures: moeIntermediateSize,
                  inFeatures: hiddenSize,
                  quantFormat: uFormat,
                  byteOffset: slabOffset + gSlice
                )
                let gBuf = try backend.allocateTensor(shape: batchInterShape)
                let uBuf = try backend.allocateTensor(shape: batchInterShape)
                waveSlots.append(
                  BatchWaveSlot(
                    assignments: assignments,
                    tokenIndices: tokenIndices,
                    tokenWeights: tokenWeights,
                    isSingleToken: isSingle,
                    inputView: inView,
                    ownsInputBuffer: ownsIn,
                    gateView: gView,
                    upView: uView,
                    gateUpView: nil,
                    downView: downView,
                    gateBuf: gBuf,
                    upBuf: uBuf,
                    gateUpBuf: nil,
                    actBuf: actBuf,
                    outBuf: outBuf
                  )
                )
              }
            }

          case .cpuFallback:
            cpuFallbackItems.append(
              CPUFallbackItem(
                expertIndex: e,
                tokenIndices: assignments.map { $0.token },
                tokenWeights: tokenWeights
              )
            )
          }
        } else if !expertGateUpViews.isEmpty {
          let (inView, ownsIn) = try makeInputView()
          let guBuf = try backend.allocateTensor(shape: batchGateUpShape)
          let actBuf = try backend.allocateTensor(shape: batchInterShape)
          let outBuf = try backend.allocateTensor(shape: batchInShape)
          waveSlots.append(
            BatchWaveSlot(
              assignments: assignments,
              tokenIndices: tokenIndices,
              tokenWeights: tokenWeights,
              isSingleToken: isSingle,
              inputView: inView,
              ownsInputBuffer: ownsIn,
              gateView: nil,
              upView: nil,
              gateUpView: expertGateUpViews[e],
              downView: expertDownViews[e],
              gateBuf: nil,
              upBuf: nil,
              gateUpBuf: guBuf,
              actBuf: actBuf,
              outBuf: outBuf
            )
          )
        } else {
          let (inView, ownsIn) = try makeInputView()
          let gBuf = try backend.allocateTensor(shape: batchInterShape)
          let uBuf = try backend.allocateTensor(shape: batchInterShape)
          let actBuf = try backend.allocateTensor(shape: batchInterShape)
          let outBuf = try backend.allocateTensor(shape: batchInShape)
          waveSlots.append(
            BatchWaveSlot(
              assignments: assignments,
              tokenIndices: tokenIndices,
              tokenWeights: tokenWeights,
              isSingleToken: isSingle,
              inputView: inView,
              ownsInputBuffer: ownsIn,
              gateView: expertGateViews[e],
              upView: expertUpViews[e],
              gateUpView: nil,
              downView: expertDownViews[e],
              gateBuf: gBuf,
              upBuf: uBuf,
              gateUpBuf: nil,
              actBuf: actBuf,
              outBuf: outBuf
            )
          )
        }
      }

      // Wave 0: 複数トークン担当エキスパートのみ gatherRows（単一トークンはゼロコピービューで省略）
      for slot in waveSlots where !slot.isSingleToken {
        try backend.gatherRows(
          src: hiddenStates, rowIndices: slot.tokenIndices, dst: slot.inputView)
      }

      // Wave 1: 全エキスパートの gate / up 射影（互いに独立バッファのためバリアなしで全 SM 並列）
      for slot in waveSlots {
        if let guView = slot.gateUpView, let guBuf = slot.gateUpBuf {
          try backend.linear(input: slot.inputView, weight: guView, output: guBuf)
        } else if let gView = slot.gateView, let uView = slot.upView,
          let gBuf = slot.gateBuf, let uBuf = slot.upBuf
        {
          try backend.linear(input: slot.inputView, weight: gView, output: gBuf)
          try backend.linear(input: slot.inputView, weight: uView, output: uBuf)
        }
      }

      // Wave 2: 全エキスパートの SwiGLU
      for slot in waveSlots {
        if let guBuf = slot.gateUpBuf {
          let rows = slot.assignments.count
          if rows == 1 {
            let interShape = try TensorShape([1, moeIntermediateSize])
            let gSlice = try TensorView(
              buffer: guBuf.buffer,
              shape: interShape,
              dtype: .float32,
              byteOffset: guBuf.byteOffset
            )
            let uSlice = try TensorView(
              buffer: guBuf.buffer,
              shape: interShape,
              dtype: .float32,
              byteOffset: guBuf.byteOffset + moeIntermediateSize * 4
            )
            try backend.siluMul(gate: gSlice, up: uSlice, output: slot.actBuf)
          } else {
            let interShape = try TensorShape([rows, moeIntermediateSize])
            let gView = try backend.allocateTensor(shape: interShape)
            defer { backend.release(gView.buffer) }
            let uView = try backend.allocateTensor(shape: interShape)
            defer { backend.release(uView.buffer) }
            try backend.splitQGate(
              qGate: guBuf,
              headDim: moeIntermediateSize,
              qOut: gView,
              gateOut: uView
            )
            try backend.siluMul(gate: gView, up: uView, output: slot.actBuf)
          }
        } else if let gBuf = slot.gateBuf, let uBuf = slot.upBuf {
          try backend.siluMul(gate: gBuf, up: uBuf, output: slot.actBuf)
        }
      }

      // Wave 3: 全エキスパートの down 射影（互いに独立バッファのためバリアなしで全 SM 並列）
      for slot in waveSlots {
        try backend.linear(input: slot.actBuf, weight: slot.downView, output: slot.outBuf)
      }

      // Wave 4: 重み付き合算（単一トークンはゼロコピー elementwiseAddScaled、複数トークンは scatterAdd）
      for slot in waveSlots {
        if slot.isSingleToken {
          let dstSlice = try TensorView(
            buffer: accumView.buffer,
            shape: singleRowShape,
            dtype: .float32,
            byteOffset: accumView.byteOffset + slot.assignments[0].token * hiddenSize * 4
          )
          try backend.elementwiseAddScaled(
            lhs: dstSlice,
            rhs: slot.outBuf,
            scale: slot.assignments[0].weight,
            output: dstSlice
          )
        } else {
          try backend.scatterAddWeightedRows(
            src: slot.outBuf,
            rowIndices: slot.tokenIndices,
            weights: slot.tokenWeights,
            dst: accumView
          )
        }
      }
    }

    if !cpuFallbackItems.isEmpty, let offloadedSource {
      // Phase 11-2: 長文 Prefill（seqLen >= 32）ではトークン集中度の高いコールド Expert を
      // 一時 GPU バッファ（ピンポン 2×<=16 MiB）へ動的ストリーミングして CoopMat Tensor Core 実行し、
      // 残りの軽量コールド Expert のみを CPU AVX2 と並列重複実行する（LRU 追い出し 0・定常 VRAM 増 0）。
      let remainingCPUItems = try streamColdExpertsOnGPUIfEligible(
        items: cpuFallbackItems,
        hiddenStates: hiddenStates,
        accumView: accumView,
        seqLen: seqLen,
        source: offloadedSource,
        backend: backend
      )
      if !remainingCPUItems.isEmpty {
        // 記録済み GPU ヒット＋ストリーミングウェーブを非同期送信し、CPU ミス実行と完全重複させる。
        try backend.kickPendingWork()
        if lazyHostInput == nil {
          lazyHostInput = try backend.downloadFloat32(hiddenStates)
        }
        let cpuAccum = try runExpertsBatchOnCPUFallback(
          items: remainingCPUItems,
          hiddenStates: lazyHostInput!,
          seqLen: seqLen,
          source: offloadedSource
        )
        let cpuView = try backend.uploadFloat32(cpuAccum, shape: hiddenStates.shape)
        defer { backend.release(cpuView.buffer) }
        try backend.elementwiseAdd(lhs: accumView, rhs: cpuView, output: accumView)
      }
    }
    return accumView
  }

  internal static let disableStreamingPrefill: Bool =
    ProcessInfo.processInfo.environment["AMATSUBAME_DISABLE_STREAMING_PREFILL"] == "1"

  internal static let streamingPrefillMinTokensOverride: Int? = {
    if let raw = ProcessInfo.processInfo.environment["AMATSUBAME_STREAM_PREFILL_MIN_TOKENS"],
      let v = Int(raw), v >= 1
    {
      return v
    }
    return nil
  }()

  internal static let streamingPrefillMiniBatchBytes: Int = {
    if let raw = ProcessInfo.processInfo.environment["AMATSUBAME_STREAM_PREFILL_BATCH_MB"],
      let mb = Int(raw), (4...32).contains(mb)
    {
      return mb * 1024 * 1024
    }
    // VulkanDevice の 64 MiB ダブルバッファステージング（32 MiB/スロット）に 1 ミニバッチを収めることで、
    // メガ Expert 群（最大 16 Expert ≈ 29.6 MiB）をフェンス待ちなしの単一非同期サブミットで GPU へ投入し、
    // 残りの軽量コールド Expert の CPU AVX2 並列実行と 100% 重複させる。
    return 30 * 1024 * 1024
  }()

  internal func streamColdExpertsOnGPUIfEligible(
    items: [CPUFallbackItem],
    hiddenStates: TensorView,
    accumView: TensorView,
    seqLen: Int,
    source: OffloadedExpertSource,
    backend: any ComputeBackend
  ) throws -> [CPUFallbackItem] {
    guard !Self.disableStreamingPrefill,
      seqLen >= 32,
      hiddenSize >= 256, hiddenSize.isMultiple(of: 256),
      moeIntermediateSize >= 256, moeIntermediateSize.isMultiple(of: 256),
      let gpu = backend as? any IndirectMoEBackend,
      gpu.supportsFastMoEStreaming
    else {
      return items
    }

    // Qwen4 MoE の Zipf 偏りにより、上位の集中 Expert（割当数 >= 3/16 * seqLen、例: seq=256 で >= 48、
    // seq=128 で >= 24）が CPU AVX2 の 1 スレッド/Expert 並列において深刻なストラグラーになる。
    // これら高集中コールド Expert のみを GPU CoopMat32 へ動的ストリーミングし、
    // 残りの均一な軽量 Expert 群を全 CPU コア並列実行と重複させることで PCIe 帯域と CPU を最適両立する。
    let minTokens = Self.streamingPrefillMinTokensOverride ?? max(16, (seqLen * 3) / 16)
    var streamCandidates: [CPUFallbackItem] = []
    var cpuTail: [CPUFallbackItem] = []
    streamCandidates.reserveCapacity(items.count)
    cpuTail.reserveCapacity(items.count)
    for item in items {
      if item.tokenIndices.count >= minTokens {
        streamCandidates.append(item)
      } else {
        cpuTail.append(item)
      }
    }
    guard !streamCandidates.isEmpty else { return items }

    // トークン集中度の高い重い Expert から順にストリームすることで、
    // 先行ミニバッチで CoopMat32（32 行タイル）の最大スループットを引き出す。
    streamCandidates.sort {
      if $0.tokenIndices.count != $1.tokenIndices.count {
        return $0.tokenIndices.count > $1.tokenIndices.count
      }
      return $0.expertIndex < $1.expertIndex
    }

    let slabBytes = source.slabByteLength
    guard slabBytes > 0 else { return items }
    let maxExpertsPerMiniBatch = max(
      1, min(16, Self.streamingPrefillMiniBatchBytes / slabBytes))
    let allocBytes = min(streamCandidates.count, maxExpertsPerMiniBatch) * slabBytes

    // 2 本のピンポン .storage バッファ（VulkanDevice プール再利用対象）を確保し、
    // 前ミニバッチの CoopMat 実行と次ミニバッチの DMA 転送のバッファ競合を防ぐ。
    // VRAM が極端に逼迫して確保失敗した場合は全件を安全に CPU へフォールバックする。
    let pingBuf: DeviceBuffer
    do {
      pingBuf = try gpu.allocate(bytes: allocBytes, usage: .storage)
    } catch {
      return items
    }
    defer { gpu.release(pingBuf) }

    let needsPong = streamCandidates.count > maxExpertsPerMiniBatch
    let pongBuf: DeviceBuffer? =
      needsPong ? (try? gpu.allocate(bytes: allocBytes, usage: .storage)) : nil
    defer {
      if let pongBuf { gpu.release(pongBuf) }
    }

    var batchIndex = 0
    var cursor = 0
    while cursor < streamCandidates.count {
      let end = min(streamCandidates.count, cursor + maxExpertsPerMiniBatch)
      let slice = streamCandidates[cursor..<end]
      cursor = end
      let count = slice.count
      let targetBuf = (batchIndex & 1 == 1 && pongBuf != nil) ? pongBuf! : pingBuf
      batchIndex += 1

      let gMat: ExpertMatrix?
      let uMat: ExpertMatrix?
      let dMat: ExpertMatrix?

      switch source.gateUpLayout {
      case .split(let gKey, let uKey, let gFormat, let uFormat, let gSlice, let uSlice):
        guard gFormat == uFormat else {
          cpuTail.append(contentsOf: slice)
          continue
        }
        let upBase = count * gSlice
        let downBase = upBase + count * uSlice
        // gate / up / down の全スライスを 1 回の単一 vkCmdCopyBuffer で連続転送し、
        // スライス間バリア（従来 23 回/ミニバッチ）と転送コマンド分割を完全に排除する。
        try source.store.withTensorBytes(for: gKey) { gRaw in
          try source.store.withTensorBytes(for: uKey) { uRaw in
            try source.store.withTensorBytes(for: source.downKey) { dRaw in
              var segments: [UnsafeRawBufferPointer] = []
              segments.reserveCapacity(count * 3)
              for item in slice {
                let s = item.expertIndex * gSlice
                segments.append(UnsafeRawBufferPointer(rebasing: gRaw[s..<(s + gSlice)]))
              }
              for item in slice {
                let s = item.expertIndex * uSlice
                segments.append(UnsafeRawBufferPointer(rebasing: uRaw[s..<(s + uSlice)]))
              }
              for item in slice {
                let s = item.expertIndex * source.downSliceBytes
                segments.append(
                  UnsafeRawBufferPointer(rebasing: dRaw[s..<(s + source.downSliceBytes)]))
              }
              try gpu.uploadContiguousSegments(segments, to: targetBuf, offset: 0)
            }
          }
        }
        let gFirst = try MatrixWeightView(
          buffer: targetBuf, outFeatures: moeIntermediateSize, inFeatures: hiddenSize,
          quantFormat: gFormat, byteOffset: 0)
        let uFirst = try MatrixWeightView(
          buffer: targetBuf, outFeatures: moeIntermediateSize, inFeatures: hiddenSize,
          quantFormat: uFormat, byteOffset: upBase)
        let dFirst = try MatrixWeightView(
          buffer: targetBuf, outFeatures: hiddenSize, inFeatures: moeIntermediateSize,
          quantFormat: source.downFormat, byteOffset: downBase)
        gMat = ExpertMatrix(first: gFirst, stride: gSlice, count: count)
        uMat = ExpertMatrix(first: uFirst, stride: uSlice, count: count)
        dMat = ExpertMatrix(first: dFirst, stride: source.downSliceBytes, count: count)

      case .fused(let guKey, let guFormat, let guSlice):
        let halfSlice = guSlice / 2
        let downBase = count * guSlice
        try source.store.withTensorBytes(for: guKey) { guRaw in
          try source.store.withTensorBytes(for: source.downKey) { dRaw in
            var segments: [UnsafeRawBufferPointer] = []
            segments.reserveCapacity(count * 2)
            for item in slice {
              let s = item.expertIndex * guSlice
              segments.append(UnsafeRawBufferPointer(rebasing: guRaw[s..<(s + guSlice)]))
            }
            for item in slice {
              let s = item.expertIndex * source.downSliceBytes
              segments.append(
                UnsafeRawBufferPointer(rebasing: dRaw[s..<(s + source.downSliceBytes)]))
            }
            try gpu.uploadContiguousSegments(segments, to: targetBuf, offset: 0)
          }
        }
        let gFirst = try MatrixWeightView(
          buffer: targetBuf, outFeatures: moeIntermediateSize, inFeatures: hiddenSize,
          quantFormat: guFormat, byteOffset: 0)
        let uFirst = try MatrixWeightView(
          buffer: targetBuf, outFeatures: moeIntermediateSize, inFeatures: hiddenSize,
          quantFormat: guFormat, byteOffset: halfSlice)
        let dFirst = try MatrixWeightView(
          buffer: targetBuf, outFeatures: hiddenSize, inFeatures: moeIntermediateSize,
          quantFormat: source.downFormat, byteOffset: downBase)
        gMat = ExpertMatrix(first: gFirst, stride: guSlice, count: count)
        uMat = ExpertMatrix(first: uFirst, stride: guSlice, count: count)
        dMat = ExpertMatrix(first: dFirst, stride: source.downSliceBytes, count: count)
      }

      guard let gMat, let uMat, let dMat else {
        cpuTail.append(contentsOf: slice)
        continue
      }

      let localAssignments: [[(token: Int, weight: Float)]] = slice.map { item in
        zip(item.tokenIndices, item.tokenWeights).map { (token: $0, weight: $1) }
      }
      let handled = try gpu.forwardStreamedMoEMiniBatch(
        input: hiddenStates,
        gate: gMat,
        up: uMat,
        down: dMat,
        assignmentsByLocalExpert: localAssignments,
        accum: accumView
      )
      if !handled {
        cpuTail.append(contentsOf: slice)
      }
    }

    return cpuTail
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

}
