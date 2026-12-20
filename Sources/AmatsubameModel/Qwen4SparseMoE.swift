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

    // 1. Router + Shared Expert + Shared Gate をすべて GPU バッチへ先に投入し、
    //    ルーター確率と共有ゲートのみダウンロードすることで 1 層あたりの GPU フラッシュを 1 回へ抑える。
    let routerShape = try TensorShape([seqLen, numExperts])
    let routerLogits = try backend.allocateTensor(shape: routerShape)
    defer { backend.release(routerLogits.buffer) }
    try backend.linear(input: hiddenStates, weight: routerGate, output: routerLogits)

    let routerProbsView = try backend.allocateTensor(shape: routerShape)
    defer { backend.release(routerProbsView.buffer) }
    try backend.softmax(input: routerLogits, output: routerProbsView)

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

    // ここで 1 回フラッシュし、直後の sGateSig 取得は完了済みバッファの軽量読み出しのみ。
    let routerProbs = try backend.downloadFloat32(routerProbsView)
    let sharedGateValues = try backend.downloadFloat32(sGateSig)

    // 2A. Decode 高速経路（seqLen == 1）:
    //     全 Top-K エキスパートをウェーブ並列実行（全 gate+up -> 全 siluMul -> 全 down -> 合算）し、
    //     不要な GPU パイプライン停止を省いて RTX 4070 の全 SM を同時稼働させる。
    if seqLen == 1 {
      let selections = MoERouter.selectTopK(
        probabilities: routerProbs,
        topK: numExpertsPerTok,
        normalizeWeights: normTopKProb
      )

      let accumView = try backend.allocateTensor(shape: hiddenStates.shape)
      try backend.elementwiseScale(input: sOut, scale: sharedGateValues[0], output: accumView)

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

        var lazyHostInput: [Float]?
        var cpuFallbackAccum: [Float]?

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
              case .split(_, _, let gFormat, let uFormat, let gSlice, _):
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
            case .cpuFallback:
              if lazyHostInput == nil {
                lazyHostInput = try backend.downloadFloat32(hiddenStates)
              }
              let fallbackResult = try runExpertOnCPUFallback(
                expertIndex: e,
                tokenRow: lazyHostInput!,
                source: offloadedSource
              )
              if cpuFallbackAccum == nil {
                cpuFallbackAccum = [Float](repeating: 0, count: hiddenSize)
              }
              for d in 0..<hiddenSize {
                cpuFallbackAccum![d] += fallbackResult[d] * weight
              }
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

        // Wave 4: 重み付き合算
        for slot in waveSlots {
          try backend.elementwiseAddScaled(
            lhs: accumView,
            rhs: slot.outBuf,
            scale: slot.weight,
            output: accumView
          )
        }

        if let cpuFallbackAccum {
          let cpuView = try backend.uploadFloat32(cpuFallbackAccum, shape: hiddenStates.shape)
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

      var lazyHostInput: [Float]?
      var cpuFallbackAccum: [Float]?

      for selection in selections {
        let e = selection.expertIndex
        let weight = selection.weight
        if let offloadedSource {
          let key = ExpertKey(layerIndex: layerIndex, expertIndex: e)
          let fallbackResult: [Float]? = try offloadedSource.context.offloadManager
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
                  return nil

                case .cpuFallback:
                  if lazyHostInput == nil {
                    lazyHostInput = try backend.downloadFloat32(hiddenStates)
                  }
                  return try runExpertOnCPUFallback(
                    expertIndex: e,
                    tokenRow: lazyHostInput!,
                    source: offloadedSource
                  )
                }
              }
            )
          if let fallbackResult {
            if cpuFallbackAccum == nil {
              cpuFallbackAccum = [Float](repeating: 0, count: hiddenSize)
            }
            for d in 0..<hiddenSize {
              cpuFallbackAccum![d] += fallbackResult[d] * weight
            }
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

      if let cpuFallbackAccum {
        let cpuView = try backend.uploadFloat32(cpuFallbackAccum, shape: hiddenStates.shape)
        defer { backend.release(cpuView.buffer) }
        try backend.elementwiseAdd(lhs: accumView, rhs: cpuView, output: accumView)
      }
      return accumView
    }

    // 2B. Prefill バッチ経路（seqLen > 1）:
    //     同一エキスパートを選んだトークン群を GPU 上で gather -> バッチ GEMM -> scatterAdd し、
    //     エキスパートごとのホストダウンロード（数千回のフラッシュ）を完全にゼロにする。
    let accumView = try backend.allocateTensor(shape: hiddenStates.shape)
    try backend.scaleRows(src: sOut, rowWeights: sharedGateValues, dst: accumView)

    var assignmentsByExpert: [Int: [(token: Int, weight: Float)]] = [:]
    assignmentsByExpert.reserveCapacity(min(numExperts, seqLen * numExpertsPerTok))
    for t in 0..<seqLen {
      let probStart = t * numExperts
      let tokenProbs = Array(routerProbs[probStart..<(probStart + numExperts)])
      let selections = MoERouter.selectTopK(
        probabilities: tokenProbs,
        topK: numExpertsPerTok,
        normalizeWeights: normTopKProb
      )
      for selection in selections {
        assignmentsByExpert[selection.expertIndex, default: []].append(
          (token: t, weight: selection.weight)
        )
      }
    }

    var lazyHostInput: [Float]?
    var cpuFallbackAccum: [Float]?

    for (e, assignments) in assignmentsByExpert.sorted(by: { $0.key < $1.key }) {
      let batchCount = assignments.count
      let tokenIndices = assignments.map { UInt32($0.token) }
      let tokenWeights = assignments.map { $0.weight }

      let batchInShape = try TensorShape([batchCount, hiddenSize])
      let batchInterShape = try TensorShape([batchCount, moeIntermediateSize])
      let batchGateUpShape = try TensorShape([batchCount, 2 * moeIntermediateSize])

      let batchInView = try backend.allocateTensor(shape: batchInShape)
      defer { backend.release(batchInView.buffer) }
      let batchGateUpOut = try backend.allocateTensor(shape: batchGateUpShape)
      defer { backend.release(batchGateUpOut.buffer) }
      let batchGateView = try backend.allocateTensor(shape: batchInterShape)
      defer { backend.release(batchGateView.buffer) }
      let batchUpView = try backend.allocateTensor(shape: batchInterShape)
      defer { backend.release(batchUpView.buffer) }
      let batchActView = try backend.allocateTensor(shape: batchInterShape)
      defer { backend.release(batchActView.buffer) }
      let batchOutView = try backend.allocateTensor(shape: batchInShape)
      defer { backend.release(batchOutView.buffer) }

      if let offloadedSource {
        let key = ExpertKey(layerIndex: layerIndex, expertIndex: e)
        try offloadedSource.context.offloadManager.withExpertSegmented(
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
              try backend.gatherRows(src: hiddenStates, rowIndices: tokenIndices, dst: batchInView)
              try executeExpertOnDevice(
                tokenInView: batchInView,
                slabBuffer: slabBuffer,
                slabOffset: slabOffset,
                source: offloadedSource,
                gateUpOut: batchGateUpOut,
                gateHalfView: batchGateView,
                upHalfView: batchUpView,
                actView: batchActView,
                expertOutView: batchOutView,
                backend: backend
              )
              try backend.scatterAddWeightedRows(
                src: batchOutView,
                rowIndices: tokenIndices,
                weights: tokenWeights,
                dst: accumView
              )

            case .cpuFallback:
              if lazyHostInput == nil {
                lazyHostInput = try backend.downloadFloat32(hiddenStates)
              }
              if cpuFallbackAccum == nil {
                cpuFallbackAccum = [Float](repeating: 0, count: seqLen * hiddenSize)
              }
              for assignment in assignments {
                let rowStart = assignment.token * hiddenSize
                let row = Array(lazyHostInput![rowStart..<(rowStart + hiddenSize)])
                let outRow = try runExpertOnCPUFallback(
                  expertIndex: e,
                  tokenRow: row,
                  source: offloadedSource
                )
                let w = assignment.weight
                for d in 0..<hiddenSize {
                  cpuFallbackAccum![rowStart + d] += outRow[d] * w
                }
              }
            }
          }
        )
      } else if !expertGateUpViews.isEmpty {
        try backend.gatherRows(src: hiddenStates, rowIndices: tokenIndices, dst: batchInView)
        try runFusedExpertOnDevice(
          tokenInView: batchInView,
          gateUpView: expertGateUpViews[e],
          downView: expertDownViews[e],
          gateUpOut: batchGateUpOut,
          actView: batchActView,
          expertOutView: batchOutView,
          backend: backend
        )
        try backend.scatterAddWeightedRows(
          src: batchOutView,
          rowIndices: tokenIndices,
          weights: tokenWeights,
          dst: accumView
        )
      } else {
        try backend.gatherRows(src: hiddenStates, rowIndices: tokenIndices, dst: batchInView)
        try runSplitExpertOnDevice(
          tokenInView: batchInView,
          gateView: expertGateViews[e],
          upView: expertUpViews[e],
          downView: expertDownViews[e],
          gateHalfView: batchGateView,
          upHalfView: batchUpView,
          actView: batchActView,
          expertOutView: batchOutView,
          backend: backend
        )
        try backend.scatterAddWeightedRows(
          src: batchOutView,
          rowIndices: tokenIndices,
          weights: tokenWeights,
          dst: accumView
        )
      }
    }

    if let cpuFallbackAccum {
      let cpuView = try backend.uploadFloat32(cpuFallbackAccum, shape: hiddenStates.shape)
      defer { backend.release(cpuView.buffer) }
      try backend.elementwiseAdd(lhs: accumView, rhs: cpuView, output: accumView)
    }
    return accumView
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

  private func provideExpertSegments(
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

  private func executeExpertOnDevice(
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

  private func runFusedExpertOnDevice(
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

  private func runSplitExpertOnDevice(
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
