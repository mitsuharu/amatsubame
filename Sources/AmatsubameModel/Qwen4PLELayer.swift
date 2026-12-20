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
  private struct ShardDescriptor: Sendable {
    let tensorName: String
    let startRow: Int
    let rowCount: Int
    let dtype: DType
  }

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

  public let layerMultipliers: [Int64]
  public let ngramHeadsVocabSizes: [Int64]
  public let ngramHeadsOffsets: [Int64]

  private let weightStore: any WeightStore
  private let shardDescriptors: [ShardDescriptor]

  public let keyProj: MatrixWeightView
  public let valueProj: MatrixWeightView
  public let normKey: TensorView
  public let normQuery: TensorView
  public let normConv: TensorView
  public let conv1dWeight: [Float]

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
    self.weightStore = store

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

    // シャード化された N-gram テーブルの行オフセット索引を構築する（重み本体はコピーしない）
    var descriptors: [ShardDescriptor] = []
    descriptors.reserveCapacity(config.splitNgramParts)
    var runningRow = 0
    for shardIdx in 0..<config.splitNgramParts {
      let shardTensor = "\(embPrefix).ngram_embedding.shard_\(shardIdx).weight"
      guard let meta = store.metadata(for: shardTensor) else {
        throw ModelError.missingTensor(shardTensor)
      }
      guard meta.shape.rank == 2, meta.shape.dimensions[1] == headDimPerNgram else {
        throw ModelError.unexpectedTensorShape(
          tensor: shardTensor,
          expected: [-1, headDimPerNgram],
          actual: meta.shape.dimensions
        )
      }
      guard case .none(let dtype) = meta.quantFormat else {
        throw WeightsError.unsupportedFloatConversion(
          tensor: shardTensor,
          format: meta.quantFormat
        )
      }
      let rows = meta.shape.dimensions[0]
      descriptors.append(
        ShardDescriptor(
          tensorName: shardTensor,
          startRow: runningRow,
          rowCount: rows,
          dtype: dtype
        )
      )
      runningRow += rows
    }
    self.shardDescriptors = descriptors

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
        var mixed = Int64(shifted[0][histIndex]) &* layerMultipliers[0]
        for pos in 1..<ngram {
          mixed ^= Int64(shifted[pos][histIndex]) &* layerMultipliers[pos]
        }

        for headOffset in 0..<headsPerNgram {
          let headIdx = startHead + headOffset
          let vocabSize = ngramHeadsVocabSizes[headIdx]
          let baseOffset = ngramHeadsOffsets[headIdx]
          let remainder = ((mixed % vocabSize) + vocabSize) % vocabSize
          let rowId = Int(remainder + baseOffset)

          let dstBase = tokenOutBase + headIdx * headDimPerNgram
          try gatherRow(rowId: rowId, into: &output, offset: dstBase)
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
    let seqLen = inputIds.count
    guard hiddenStates.shape.dimensions == [seqLen, hcWidth] else {
      throw ModelError.invalidInputShape(
        component: "Qwen4PLELayer.forward",
        expected: "[\(seqLen), \(hcWidth)]",
        actual: "\(hiddenStates.shape)"
      )
    }

    var localState = state ?? makeInitialState()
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
      weightOffset: 1.0,
      groupSize: hiddenSize,
      output: keyNormed
    )

    let queryNormed = try backend.allocateTensor(shape: hiddenStates.shape)
    defer { backend.release(queryNormed.buffer) }
    try backend.rmsNorm(
      input: hiddenStates,
      weight: normQuery,
      eps: rmsNormEps,
      weightOffset: 1.0,
      groupSize: hiddenSize,
      output: queryNormed
    )

    let valueView = try backend.allocateTensor(shape: try TensorShape([seqLen, hiddenSize]))
    defer { backend.release(valueView.buffer) }
    try backend.linear(input: embedView, weight: valueProj, output: valueView)

    // 2. ストリーム別ゲート: signed_sqrt((key_normed . query_normed) / sqrt(H)) -> sigmoid * value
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
      weightOffset: 1.0,
      groupSize: hiddenSize,
      output: convNormedView
    )
    let convInput = try backend.downloadFloat32(convNormedView)

    let histLen = localState.convHistoryLength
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
            val = histIdx >= 0 ? localState.convHistory[hBase + histIdx] : 0
          }
          acc += val * conv1dWeight[wBase + k]
        }
        output[t * hcWidth + c] += acc / (1.0 + expf(-acc))
      }

      if histLen > 0 {
        if seqLen >= histLen {
          for i in 0..<histLen {
            localState.convHistory[hBase + i] = convInput[(seqLen - histLen + i) * hcWidth + c]
          }
        } else {
          let shift = seqLen
          for i in 0..<(histLen - shift) {
            localState.convHistory[hBase + i] = localState.convHistory[hBase + i + shift]
          }
          for i in 0..<shift {
            localState.convHistory[hBase + (histLen - shift) + i] = convInput[i * hcWidth + c]
          }
        }
      }
    }

    if state != nil {
      state = localState
    }
    return try backend.uploadFloat32(output, shape: hiddenStates.shape)
  }

  // 単一行だけを mmap 済みシャードから読み出して FP32 へ展開する（O(1) 参照）。
  private func gatherRow(rowId: Int, into output: inout [Float], offset: Int) throws {
    let matchedShard = shardDescriptors.first {
      rowId >= $0.startRow && rowId < ($0.startRow + $0.rowCount)
    }
    guard let shard = matchedShard else {
      throw ModelError.invalidInputShape(
        component: "Qwen4PLELayer.gatherRow",
        expected: "valid ngram row index",
        actual: "\(rowId)"
      )
    }

    let localRow = rowId - shard.startRow
    let rowByteStart = localRow * headDimPerNgram * shard.dtype.byteSize

    try weightStore.withTensorBytes(for: shard.tensorName) { raw in
      switch shard.dtype {
      case .float32:
        for d in 0..<headDimPerNgram {
          let off = rowByteStart + d * 4
          let bits =
            UInt32(raw[off])
            | (UInt32(raw[off + 1]) << 8)
            | (UInt32(raw[off + 2]) << 16)
            | (UInt32(raw[off + 3]) << 24)
          output[offset + d] = Float(bitPattern: bits)
        }
      case .bfloat16:
        for d in 0..<headDimPerNgram {
          let off = rowByteStart + d * 2
          let bits = UInt16(raw[off]) | (UInt16(raw[off + 1]) << 8)
          output[offset + d] = BFloat16Bits(bitPattern: bits).floatValue
        }
      case .float16:
        for d in 0..<headDimPerNgram {
          let off = rowByteStart + d * 2
          let bits = UInt16(raw[off]) | (UInt16(raw[off + 1]) << 8)
          output[offset + d] = Float16Bits(bitPattern: bits).floatValue
        }
      default:
        throw WeightsError.unsupportedFloatConversion(
          tensor: shard.tensorName,
          format: .none(shard.dtype)
        )
      }
    }
  }
}
