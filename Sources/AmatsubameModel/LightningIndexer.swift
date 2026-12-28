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

// Qwen4 公式 Lightning Indexer モジュール（layers.L.self_attn.indexer.*）。
// Qwen/Qwen4-35B-A3B の実 Safetensors ヘッダで確認した 3 テンソル:
//   - index_qk_proj.weight: [(indexerNHeads + indexerKVHeads) * indexerHeadDim, hiddenSize]
//   - q_layernorm.weight:   [indexerHeadDim]
//   - k_layernorm.weight:   [indexerHeadDim]
// 長コンテキスト（totalKVLen > indexerBudget）時に圧縮グループキーとの軽量スコアを計算し、
// 上位グループのみを PagedKVCache からスパース gather させることで KV 読み込み量を削減する。
public struct Qwen4LightningIndexer: Sendable {
  public let hiddenSize: Int
  public let numHeads: Int
  public let numKVHeads: Int
  public let headDim: Int
  public let budget: Int
  public let compressRatio: Int
  public let rmsNormEps: Float
  public let normWeightOffset: Float

  public let indexQKProj: MatrixWeightView
  public let indexQProj: MatrixWeightView
  public let indexKProj: MatrixWeightView
  public let qLayerNorm: TensorView
  public let kLayerNorm: TensorView

  public static func hasWeights(prefix: String, in store: any WeightStore) -> Bool {
    store.metadata(for: "\(prefix).indexer.index_qk_proj.weight") != nil
      && store.metadata(for: "\(prefix).indexer.q_layernorm.weight") != nil
      && store.metadata(for: "\(prefix).indexer.k_layernorm.weight") != nil
  }

  public init(
    config: Qwen4Config,
    prefix: String,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws {
    self.hiddenSize = config.hiddenSize
    self.numHeads = config.indexerNHeads
    self.numKVHeads = config.indexerKVHeads
    self.headDim = config.indexerHeadDim
    self.budget = config.indexerBudget
    self.compressRatio = config.indexerCompressRatio
    self.rmsNormEps = Float(config.rmsNormEps)
    self.normWeightOffset = store.usesGGUFFoldedWeights ? 0.0 : 1.0

    let idxPrefix = "\(prefix).indexer"
    self.indexQKProj = try WeightLoader.loadMatrix(
      named: "\(idxPrefix).index_qk_proj.weight",
      outFeatures: (numHeads + numKVHeads) * headDim,
      inFeatures: hiddenSize,
      from: store,
      onto: backend
    )
    let qRows = numHeads * headDim
    let rowBytes = try self.indexQKProj.quantFormat.byteCount(forElementCount: hiddenSize)
    self.indexQProj = try MatrixWeightView(
      buffer: self.indexQKProj.buffer,
      outFeatures: qRows,
      inFeatures: hiddenSize,
      quantFormat: self.indexQKProj.quantFormat,
      byteOffset: self.indexQKProj.byteOffset
    )
    self.indexKProj = try MatrixWeightView(
      buffer: self.indexQKProj.buffer,
      outFeatures: numKVHeads * headDim,
      inFeatures: hiddenSize,
      quantFormat: self.indexQKProj.quantFormat,
      byteOffset: self.indexQKProj.byteOffset + qRows * rowBytes
    )
    self.qLayerNorm = try WeightLoader.loadTensor(
      named: "\(idxPrefix).q_layernorm.weight",
      expectedShape: [headDim],
      from: store,
      onto: backend
    )
    self.kLayerNorm = try WeightLoader.loadTensor(
      named: "\(idxPrefix).k_layernorm.weight",
      expectedShape: [headDim],
      from: store,
      onto: backend
    )
  }

  // 密アテンション範囲（totalKVLen <= budget）向け:
  // Q 射影とホスト往復を完全に省略し、K 行スライスのみを GPU 上で射影・正規化して返す。
  public func projectKOnlyOnDevice(
    hiddenStates: TensorView,
    backend: any ComputeBackend
  ) throws -> TensorView {
    let seqLen = hiddenStates.shape.dimensions[0]
    let kStride = numKVHeads * headDim
    let kRawView = try backend.allocateTensor(shape: try TensorShape([seqLen, kStride]))
    defer { backend.release(kRawView.buffer) }
    try backend.linear(input: hiddenStates, weight: indexKProj, output: kRawView)

    let k3DShape = try TensorShape([seqLen, numKVHeads, headDim])
    let k3D = try TensorView(buffer: kRawView.buffer, shape: k3DShape, dtype: .float32)
    let kNormedView = try backend.allocateTensor(shape: k3DShape)
    try backend.rmsNorm(
      input: k3D,
      weight: kLayerNorm,
      eps: rmsNormEps,
      weightOffset: normWeightOffset,
      groupSize: nil,
      output: kNormedView
    )
    return kNormedView
  }

  // GPU 完結スパースアテンション向け: Q 行スライスのみを GPU 上で射影・正規化して返す。
  public func projectQOnlyOnDevice(
    hiddenStates: TensorView,
    backend: any ComputeBackend
  ) throws -> TensorView {
    let seqLen = hiddenStates.shape.dimensions[0]
    let qStride = numHeads * headDim
    let qRawView = try backend.allocateTensor(shape: try TensorShape([seqLen, qStride]))
    defer { backend.release(qRawView.buffer) }
    try backend.linear(input: hiddenStates, weight: indexQProj, output: qRawView)

    let q3DShape = try TensorShape([seqLen, numHeads, headDim])
    let q3D = try TensorView(buffer: qRawView.buffer, shape: q3DShape, dtype: .float32)
    let qNormedView = try backend.allocateTensor(shape: q3DShape)
    try backend.rmsNorm(
      input: q3D,
      weight: qLayerNorm,
      eps: rmsNormEps,
      weightOffset: normWeightOffset,
      groupSize: nil,
      output: qNormedView
    )
    return qNormedView
  }

  // GPU 完結スパースアテンション向け（Decode seqLen == 1 融合最適化）:
  // 既に連続配置されている indexQKProj を 1 回の linear で射影し、ゼロコピー行スライスで
  // Q / K の RMSNorm を独立並列実行することで毎層 1 ディスパッチ＋1 バリア＋入力再読込を削減する。
  public func projectQKOnDevice(
    hiddenStates: TensorView,
    backend: any ComputeBackend
  ) throws -> (qNormed: TensorView, kNormed: TensorView) {
    let seqLen = hiddenStates.shape.dimensions[0]
    if seqLen != 1 {
      let kNormed = try projectKOnlyOnDevice(hiddenStates: hiddenStates, backend: backend)
      do {
        let qNormed = try projectQOnlyOnDevice(hiddenStates: hiddenStates, backend: backend)
        return (qNormed, kNormed)
      } catch {
        backend.release(kNormed.buffer)
        throw error
      }
    }

    let qStride = numHeads * headDim
    let kStride = numKVHeads * headDim
    let qkRawView = try backend.allocateTensor(
      shape: try TensorShape([1, qStride + kStride])
    )
    defer { backend.release(qkRawView.buffer) }
    try backend.linear(input: hiddenStates, weight: indexQKProj, output: qkRawView)

    let q3DShape = try TensorShape([1, numHeads, headDim])
    let k3DShape = try TensorShape([1, numKVHeads, headDim])
    let qRaw3D = try TensorView(
      buffer: qkRawView.buffer, shape: q3DShape, dtype: .float32, byteOffset: 0)
    let kRaw3D = try TensorView(
      buffer: qkRawView.buffer, shape: k3DShape, dtype: .float32, byteOffset: qStride * 4)

    let qNormedView = try backend.allocateTensor(shape: q3DShape)
    do {
      let kNormedView = try backend.allocateTensor(shape: k3DShape)
      do {
        try backend.rmsNorm(
          input: qRaw3D,
          weight: qLayerNorm,
          eps: rmsNormEps,
          weightOffset: normWeightOffset,
          groupSize: nil,
          output: qNormedView
        )
        try backend.rmsNorm(
          input: kRaw3D,
          weight: kLayerNorm,
          eps: rmsNormEps,
          weightOffset: normWeightOffset,
          groupSize: nil,
          output: kNormedView
        )
        return (qNormedView, kNormedView)
      } catch {
        backend.release(kNormedView.buffer)
        throw error
      }
    } catch {
      backend.release(qNormedView.buffer)
      throw error
    }
  }

  // hiddenStates: [seqLen, hiddenSize]
  // Indexer の Q/K を射影・正規化し、keyCache を更新して各クエリ位置の正規化済み Q を返す。
  public func projectAndUpdateCache(
    hiddenStates: TensorView,
    keyCache: inout IndexerKeyCache,
    backend: any ComputeBackend
  ) throws -> [Float] {
    let seqLen = hiddenStates.shape.dimensions[0]
    let totalHeadDim = (numHeads + numKVHeads) * headDim

    let qkRawView = try backend.allocateTensor(
      shape: try TensorShape([seqLen, totalHeadDim])
    )
    defer { backend.release(qkRawView.buffer) }
    try backend.linear(input: hiddenStates, weight: indexQKProj, output: qkRawView)

    let qkValues = try backend.downloadFloat32(qkRawView)
    let qStride = numHeads * headDim
    let kStride = numKVHeads * headDim
    var qRaw = [Float](repeating: 0, count: seqLen * qStride)
    var kRaw = [Float](repeating: 0, count: seqLen * kStride)

    for t in 0..<seqLen {
      let srcBase = t * totalHeadDim
      let qDst = t * qStride
      let kDst = t * kStride
      for i in 0..<qStride {
        qRaw[qDst + i] = qkValues[srcBase + i]
      }
      for i in 0..<kStride {
        kRaw[kDst + i] = qkValues[srcBase + qStride + i]
      }
    }

    let qShape = try TensorShape([seqLen, numHeads, headDim])
    let kShape = try TensorShape([seqLen, numKVHeads, headDim])

    let qView = try backend.uploadFloat32(qRaw, shape: qShape)
    defer { backend.release(qView.buffer) }
    let qNormedView = try backend.allocateTensor(shape: qShape)
    defer { backend.release(qNormedView.buffer) }
    try backend.rmsNorm(
      input: qView,
      weight: qLayerNorm,
      eps: rmsNormEps,
      weightOffset: normWeightOffset,
      groupSize: nil,
      output: qNormedView
    )

    let kView = try backend.uploadFloat32(kRaw, shape: kShape)
    defer { backend.release(kView.buffer) }
    let kNormedView = try backend.allocateTensor(shape: kShape)
    defer { backend.release(kNormedView.buffer) }
    try backend.rmsNorm(
      input: kView,
      weight: kLayerNorm,
      eps: rmsNormEps,
      weightOffset: normWeightOffset,
      groupSize: nil,
      output: kNormedView
    )

    let qNormed = try backend.downloadFloat32(qNormedView)
    let kNormed = try backend.downloadFloat32(kNormedView)
    try keyCache.append(keys: kNormed, tokenCount: seqLen)
    return qNormed
  }

  // 単一クエリ位置（queryIndex, 絶対位置 queryPosition）に対する全因果完了グループのスコアを計算する。
  // ReLU(q_h . k_group) のヘッド平均（1 / sqrt(d) スケール）で重要グループをスコアリングする。
  public func scoreCausalGroups(
    queryNormedAll: [Float],
    queryIndex: Int,
    queryPosition: Int,
    keyCache: IndexerKeyCache
  ) -> [Float] {
    let validTokens = min(queryPosition + 1, keyCache.seqLen)
    let causalCompleteGroups = min(validTokens / compressRatio, keyCache.completeGroupCount)
    guard causalCompleteGroups > 0 else { return [] }

    let qBase = queryIndex * numHeads * headDim
    let kGroupStride = numKVHeads * headDim
    let scale: Float = 1.0 / (Float(numHeads) * sqrtf(Float(headDim)))
    let groupKeys = keyCache.groupKeys

    var scores = [Float](repeating: 0, count: causalCompleteGroups)
    for g in 0..<causalCompleteGroups {
      let kBase = g * kGroupStride
      var headSum: Float = 0
      for h in 0..<numHeads {
        let kvH = h % numKVHeads
        let qOffset = qBase + h * headDim
        let kOffset = kBase + kvH * headDim
        var dot: Float = 0
        for d in 0..<headDim {
          dot += queryNormedAll[qOffset + d] * groupKeys[kOffset + d]
        }
        if dot > 0 {
          headSum += dot
        }
      }
      scores[g] = headSum * scale
    }
    return scores
  }
}
