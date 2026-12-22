import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights
import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

// Qwen4 Layer 1 の Engram / PLE（Per-Layer Embedding）。
// 巨大な N-gram 埋め込みテーブルは ComputeBackend（VRAM）へ載せず、
// WeightStore（RAM / mmap）からトークンごとに O(1) で必要行だけを引くゼロ VRAM 設計とする。
public struct Qwen4PLELayer: Sendable {
  public let layerIndex: Int
  public let hiddenSize: Int
  public let hcCount: Int
  public let hcWidth: Int
  public let pleEmbedDim: Int
  public let ngramSize: Int
  public let headsPerNgram: Int
  public let ngramHeads: Int
  public let headDimPerNgram: Int
  public let eosTokenId: Int
  public let convKernelSize: Int
  public let convDilation: Int
  public let rmsNormEps: Float
  public let normWeightOffset: Float

  public let layerMultipliers: [Int64]
  public let ngramHeadsVocabSizes: [Int64]
  public let ngramHeadsOffsets: [Int64]

  public let engramLoader: EngramHostLoader

  public let keyProj: MatrixWeightView
  public let valueProj: MatrixWeightView
  public let normKey: TensorView
  public let normQuery: TensorView
  public let normConv: TensorView
  public let conv1dWeight: [Float]
  public let conv1dWeightView: TensorView

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws {
    self.layerIndex = layerIndex
    self.hiddenSize = config.hiddenSize
    self.hcCount = config.hcCount
    self.hcWidth = config.hyperConnectionWidth
    self.pleEmbedDim = config.pleEmbedDim
    self.ngramSize = config.ngramSize
    self.headsPerNgram = config.headsPerNgram
    self.ngramHeads = (config.ngramSize - 1) * config.headsPerNgram
    self.headDimPerNgram = config.pleEmbedDim / self.ngramHeads
    self.eosTokenId = config.eosTokenId ?? 0
    self.convKernelSize = config.pleConvKernelSize
    self.convDilation = config.ngramSize
    self.rmsNormEps = Float(config.rmsNormEps)
    self.normWeightOffset = store.usesGGUFFoldedWeights ? 0.0 : 1.0

    let prefix = "model.language_model.layers.\(layerIndex).ple"
    let embPrefix = "\(prefix).ple_embedding"

    self.layerMultipliers = try WeightLoader.loadInt64Array(
      named: "\(embPrefix).layer_multipliers",
      from: store
    )
    self.ngramHeadsVocabSizes = try WeightLoader.loadInt64Array(
      named: "\(embPrefix).ngram_heads_vocab_sizes",
      from: store
    )
    self.ngramHeadsOffsets = try WeightLoader.loadInt64Array(
      named: "\(embPrefix).ngram_heads_offsets",
      from: store
    )

    // N-gram テーブル本体は VRAM へ一切載せず EngramHostLoader（RAM / mmap 専用）へ委譲する。
    self.engramLoader = try EngramHostLoader(
      from: store,
      layerIndex: layerIndex,
      headDim: headDimPerNgram,
      splitParts: config.splitNgramParts
    )

    self.keyProj = try WeightLoader.loadMatrix(
      named: "\(prefix).key_proj.weight",
      outFeatures: hcWidth,
      inFeatures: pleEmbedDim,
      from: store,
      onto: backend
    )
    self.valueProj = try WeightLoader.loadMatrix(
      named: "\(prefix).value_proj.weight",
      outFeatures: hiddenSize,
      inFeatures: pleEmbedDim,
      from: store,
      onto: backend
    )
    self.normKey = try WeightLoader.loadTensor(
      named: "\(prefix).norm_key.weight",
      expectedShape: [hcWidth],
      from: store,
      onto: backend
    )
    self.normQuery = try WeightLoader.loadTensor(
      named: "\(prefix).norm_query.weight",
      expectedShape: [hcWidth],
      from: store,
      onto: backend
    )
    self.normConv = try WeightLoader.loadTensor(
      named: "\(prefix).norm_conv.weight",
      expectedShape: [hcWidth],
      from: store,
      onto: backend
    )

    let convKey = "\(prefix).conv1d.weight"
    guard let convMeta = store.metadata(for: convKey) else {
      throw ModelError.missingTensor(convKey)
    }
    guard convMeta.shape.dimensions == [hcWidth, 1, convKernelSize] else {
      throw ModelError.unexpectedTensorShape(
        tensor: convKey,
        expected: [hcWidth, 1, convKernelSize],
        actual: convMeta.shape.dimensions
      )
    }
    self.conv1dWeight = try store.loadFloat32(for: convKey)
    self.conv1dWeightView = try backend.uploadFloat32(
      self.conv1dWeight,
      shape: try TensorShape([hcWidth, convKernelSize]),
      usage: .weights
    )
  }

  public func makeInitialState() -> PLEState {
    PLEState(
      ngramSize: ngramSize,
      eosTokenId: eosTokenId,
      hcWidth: hcWidth,
      convKernelSize: convKernelSize
    )
  }

  // N-gram ハッシュ計算と RAM/mmap からのスパース行 gather を行う（テストでも単体検証可能）。
  public func lookupNGramEmbeddings(
    inputIds: [Int],
    state: inout PLEState?
  ) throws -> [Float] {
    let seqLen = inputIds.count
    var localState = state ?? makeInitialState()
    let ctxLen = localState.contextLength

    let history = localState.previousTokens + inputIds
    if ctxLen > 0 {
      localState.previousTokens = Array(history.suffix(ctxLen))
    }

    // 公式 _shift_right_ignore_eos と同一のセグメント境界リセット処理
    let histCount = history.count
    var lastEOSBefore = [Int](repeating: -1, count: histCount)
    var currentLastEOS = -1
    for i in 0..<histCount {
      lastEOSBefore[i] = currentLastEOS
      if history[i] == eosTokenId {
        currentLastEOS = i
      }
    }

    var shifted: [[Int]] = []
    shifted.reserveCapacity(ngramSize)
    for shift in 0..<ngramSize {
      if shift == 0 {
        shifted.append(history)
      } else {
        var row = [Int](repeating: eosTokenId, count: histCount)
        for i in 0..<histCount {
          let segmentStart = lastEOSBefore[i] + 1
          let posInSeg = i - segmentStart
          let srcPos = i - shift
          if posInSeg >= shift && srcPos >= 0 {
            row[i] = history[srcPos]
          }
        }
        shifted.append(row)
      }
    }

    var output = [Float](repeating: 0, count: seqLen * pleEmbedDim)

    for t in 0..<seqLen {
      let histIndex = ctxLen + t
      let tokenOutBase = t * pleEmbedDim

      for ngram in 2...ngramSize {
        let startHead = (ngram - 2) * headsPerNgram
        // GGUF / PyTorch 双方でオーバーフロー時に符号ビットへ影響しないよう符号なし 64bit で混合・剰余を計算する。
        var mixed =
          UInt64(bitPattern: Int64(shifted[0][histIndex]))
          &* UInt64(bitPattern: layerMultipliers[0])
        for pos in 1..<ngram {
          mixed ^=
            UInt64(bitPattern: Int64(shifted[pos][histIndex]))
            &* UInt64(bitPattern: layerMultipliers[pos])
        }

        for headOffset in 0..<headsPerNgram {
          let headIdx = startHead + headOffset
          let vocabSize = UInt64(bitPattern: ngramHeadsVocabSizes[headIdx])
          let baseOffset = ngramHeadsOffsets[headIdx]
          let remainder = Int64(bitPattern: mixed % vocabSize)
          let rowId = Int(remainder + baseOffset)

          let dstBase = tokenOutBase + headIdx * headDimPerNgram
          try engramLoader.gatherRow(rowId: rowId, into: &output, offset: dstBase)
        }
      }
    }

    if state != nil {
      state = localState
    }
    return output
  }

  public func forward(
    hiddenStates: TensorView,
    inputIds: [Int],
    state: inout PLEState?,
    backend: any ComputeBackend
  ) throws -> TensorView {
    var unusedCheckpoints: [PLEState]? = nil
    return try forward(
      hiddenStates: hiddenStates,
      inputIds: inputIds,
      state: &state,
      stepCheckpoints: &unusedCheckpoints,
      backend: backend
    )
  }

  public func forward(
    hiddenStates: TensorView,
    inputIds: [Int],
    state: inout PLEState?,
    stepCheckpoints: inout [PLEState]?,
    deviceStateBox: PLEDeviceStateBox? = nil,
    backend: any ComputeBackend
  ) throws -> TensorView {
    let seqLen = inputIds.count
    guard hiddenStates.shape.dimensions == [seqLen, hcWidth] else {
      throw ModelError.invalidInputShape(
        component: "Qwen4PLELayer.forward",
        expected: "[\(seqLen), \(hcWidth)]",
        actual: "\(hiddenStates.shape)"
      )
    }

    var localState = state ?? makeInitialState()
    let histLen = localState.convHistoryLength
    let useDevicePath = deviceStateBox != nil && histLen > 0 && histLen <= 32
    if stepCheckpoints != nil, !useDevicePath, let deviceStateBox {
      // GPU 常駐経路を使えない場合のみホストへ conv 履歴を取り出してからチェックポイントを作成する。
      try deviceStateBox.syncLayerToHost(layerIndex: layerIndex, into: &localState)
    }
    let initialPreviousTokens = localState.previousTokens
    let initialConvHistory = localState.convHistory
    var lookupState: PLEState? = localState
    let embedValues = try lookupNGramEmbeddings(inputIds: inputIds, state: &lookupState)
    if let updated = lookupState {
      localState = updated
    }

    let embedView = try backend.uploadFloat32(
      embedValues,
      shape: try TensorShape([seqLen, pleEmbedDim])
    )
    defer { backend.release(embedView.buffer) }

    // 1. key_proj / value_proj とグループ RMSNorm（norm_key, norm_query）
    let keyRaw = try backend.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
    defer { backend.release(keyRaw.buffer) }
    try backend.linear(input: embedView, weight: keyProj, output: keyRaw)

    let keyNormed = try backend.allocateTensor(shape: keyRaw.shape)
    defer { backend.release(keyNormed.buffer) }
    try backend.rmsNorm(
      input: keyRaw,
      weight: normKey,
      eps: rmsNormEps,
      weightOffset: normWeightOffset,
      groupSize: hiddenSize,
      output: keyNormed
    )

    let queryNormed = try backend.allocateTensor(shape: hiddenStates.shape)
    defer { backend.release(queryNormed.buffer) }
    try backend.rmsNorm(
      input: hiddenStates,
      weight: normQuery,
      eps: rmsNormEps,
      weightOffset: normWeightOffset,
      groupSize: hiddenSize,
      output: queryNormed
    )

    let valueView = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
    defer { backend.release(valueView.buffer) }
    try backend.linear(input: embedView, weight: valueProj, output: valueView)

    if let deviceStateBox, useDevicePath {
      // GPU 完結高速経路: ストリーム別ゲート・norm_conv・Dilated Causal Conv1D + SiLU + 残差加算を
      // 一切ホストへ読み戻さずに完結させる。投機的検証時（stepCheckpoints != nil）も
      // 1 ステップずつゼロコピービューで更新し、GPU->GPU スナップショットで PCIe 往復をゼロにする。
      let gatedView = try backend.allocateTensor(shape: hiddenStates.shape)
      defer { backend.release(gatedView.buffer) }
      try backend.pleGatedValue(
        keyNormed: keyNormed,
        queryNormed: queryNormed,
        value: valueView,
        hcCount: hcCount,
        output: gatedView
      )

      let convNormedView = try backend.allocateTensor(shape: hiddenStates.shape)
      defer { backend.release(convNormedView.buffer) }
      try backend.rmsNorm(
        input: gatedView,
        weight: normConv,
        eps: rmsNormEps,
        weightOffset: normWeightOffset,
        groupSize: hiddenSize,
        output: convNormedView
      )

      let devHist = try deviceStateBox.getOrCreate(layerIndex: layerIndex, initial: localState)
      let outView = try backend.allocateTensor(shape: hiddenStates.shape)
      do {
        if stepCheckpoints == nil {
          try backend.pleDilatedConv1DSiLUAdd(
            input: convNormedView,
            weight: conv1dWeightView,
            history: devHist,
            residual: gatedView,
            kernelSize: convKernelSize,
            dilation: convDilation,
            updateHistory: state != nil,
            output: outView
          )
        } else {
          let rowShape = try TensorShape([1, hcWidth])
          let rowBytes = hcWidth * 4
          let ctxLen = localState.contextLength
          var checkpoints: [PLEState] = []
          checkpoints.reserveCapacity(seqLen)
          for t in 0..<seqLen {
            let offset = t * rowBytes
            let stepConv = try TensorView(
              buffer: convNormedView.buffer, shape: rowShape, dtype: .float32,
              byteOffset: convNormedView.byteOffset + offset)
            let stepRes = try TensorView(
              buffer: gatedView.buffer, shape: rowShape, dtype: .float32,
              byteOffset: gatedView.byteOffset + offset)
            let stepOut = try TensorView(
              buffer: outView.buffer, shape: rowShape, dtype: .float32,
              byteOffset: outView.byteOffset + offset)
            try backend.pleDilatedConv1DSiLUAdd(
              input: stepConv,
              weight: conv1dWeightView,
              history: devHist,
              residual: stepRes,
              kernelSize: convKernelSize,
              dilation: convDilation,
              updateHistory: state != nil,
              output: stepOut
            )
            if t + 1 < seqLen && state != nil {
              try deviceStateBox.captureSnapshot(layerIndex: layerIndex, slotIndex: t)
            }
            var snap = localState
            if ctxLen > 0 {
              snap.previousTokens = Array(
                (initialPreviousTokens + inputIds.prefix(t + 1)).suffix(ctxLen))
            }
            checkpoints.append(snap)
          }
          stepCheckpoints = checkpoints
        }
      } catch {
        backend.release(outView.buffer)
        throw error
      }
      if state != nil {
        state = localState
      }
      return outView
    }

    // 2. ホスト参照経路（CPUBackend または投機的デコードのステップ別スナップショット採取時）
    deviceStateBox?.invalidateLayer(layerIndex)
    let kVals = try backend.downloadFloat32(keyNormed)
    let qVals = try backend.downloadFloat32(queryNormed)
    let vVals = try backend.downloadFloat32(valueView)
    let invSqrtH: Float = 1.0 / sqrtf(Float(hiddenSize))
    var gatedValue = [Float](repeating: 0, count: seqLen * hcWidth)

    for t in 0..<seqLen {
      let vBase = t * hiddenSize
      for stream in 0..<hcCount {
        let base = (t * hcCount + stream) * hiddenSize
        var dot: Float = 0
        for d in 0..<hiddenSize {
          dot += kVals[base + d] * qVals[base + d]
        }
        let rawGate = dot * invSqrtH
        let absClamped = max(abs(rawGate), 1e-6)
        let sign: Float = rawGate > 0 ? 1.0 : (rawGate < 0 ? -1.0 : 0.0)
        let shapedGate = sqrtf(absClamped) * sign
        let sigGate = 1.0 / (1.0 + expf(-shapedGate))
        for d in 0..<hiddenSize {
          gatedValue[base + d] = sigGate * vVals[vBase + d]
        }
      }
    }

    // 3. norm_conv -> Dilated Causal Conv1D (dilation = ngramSize) + SiLU + 残差加算
    let gatedView = try backend.uploadFloat32(gatedValue, shape: hiddenStates.shape)
    defer { backend.release(gatedView.buffer) }
    let convNormedView = try backend.allocateTensor(shape: hiddenStates.shape)
    defer { backend.release(convNormedView.buffer) }
    try backend.rmsNorm(
      input: gatedView,
      weight: normConv,
      eps: rmsNormEps,
      weightOffset: normWeightOffset,
      groupSize: hiddenSize,
      output: convNormedView
    )
    let convInput = try backend.downloadFloat32(convNormedView)

    var output = gatedValue

    for c in 0..<hcWidth {
      let wBase = c * convKernelSize
      let hBase = c * histLen
      for t in 0..<seqLen {
        var acc: Float = 0
        for k in 0..<convKernelSize {
          let srcT = t - (convKernelSize - 1 - k) * convDilation
          let val: Float
          if srcT >= 0 {
            val = convInput[srcT * hcWidth + c]
          } else {
            let histIdx = histLen + srcT
            val = histIdx >= 0 ? initialConvHistory[hBase + histIdx] : 0
          }
          acc += val * conv1dWeight[wBase + k]
        }
        output[t * hcWidth + c] += acc / (1.0 + expf(-acc))
      }
    }

    localState.convHistory = Self.computeUpdatedConvHistory(
      initial: initialConvHistory,
      convInput: convInput,
      hcWidth: hcWidth,
      histLen: histLen,
      tokenCount: seqLen
    )

    if stepCheckpoints != nil {
      let ctxLen = localState.contextLength
      var checkpoints: [PLEState] = []
      checkpoints.reserveCapacity(seqLen)
      for t in 0..<seqLen {
        let count = t + 1
        var snap = localState
        if ctxLen > 0 {
          snap.previousTokens = Array(
            (initialPreviousTokens + inputIds.prefix(count)).suffix(ctxLen))
        }
        snap.convHistory = Self.computeUpdatedConvHistory(
          initial: initialConvHistory,
          convInput: convInput,
          hcWidth: hcWidth,
          histLen: histLen,
          tokenCount: count
        )
        checkpoints.append(snap)
      }
      stepCheckpoints = checkpoints
    }

    if state != nil {
      state = localState
    }
    return try backend.uploadFloat32(output, shape: hiddenStates.shape)
  }

  private static func computeUpdatedConvHistory(
    initial: [Float],
    convInput: [Float],
    hcWidth: Int,
    histLen: Int,
    tokenCount: Int
  ) -> [Float] {
    guard histLen > 0 else { return initial }
    var updated = initial
    for c in 0..<hcWidth {
      let hBase = c * histLen
      if tokenCount >= histLen {
        for i in 0..<histLen {
          updated[hBase + i] = convInput[(tokenCount - histLen + i) * hcWidth + c]
        }
      } else {
        let shift = tokenCount
        for i in 0..<(histLen - shift) {
          updated[hBase + i] = initial[hBase + i + shift]
        }
        for i in 0..<shift {
          updated[hBase + (histLen - shift) + i] = convInput[i * hcWidth + c]
        }
      }
    }
    return updated
  }
}
