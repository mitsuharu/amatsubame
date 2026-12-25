import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

// テスト用に Tiny Qwen4 の Layer 3（full_attention）へ公式 indexer.* 3 テンソルを合成オーバーレイする WeightStore。
private final class IndexerOverlayWeightStore: WeightStore {
  private let base: any WeightStore
  private let extraTensors: [String: (meta: TensorMetadata, data: Data)]
  let tensorNames: [String]

  init(base: any WeightStore, config: Qwen4Config) throws {
    self.base = base
    let prefix = "model.language_model.layers.3.self_attn.indexer"
    let qkOut = (config.indexerNHeads + config.indexerKVHeads) * config.indexerHeadDim
    let h = config.hiddenSize
    let headDim = config.indexerHeadDim

    // 決定論的かつ適度な分散を持つ射影行列と単位 RMSNorm 重みを生成する
    var qkWeight = [Float](repeating: 0, count: qkOut * h)
    for r in 0..<qkOut {
      for c in 0..<h {
        let phase = Float((r * 13 + c * 7) % 29) - 14.0
        qkWeight[r * h + c] = phase * 0.015
      }
    }

    func makeFloatTensor(name: String, shape: [Int], values: [Float]) throws -> (
      TensorMetadata, Data
    ) {
      let data = values.withUnsafeBytes { Data($0) }
      let meta = TensorMetadata(
        name: name,
        shape: try TensorShape(shape),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: data.count
      )
      return (meta, data)
    }

    var extras: [String: (TensorMetadata, Data)] = [:]
    extras["\(prefix).index_qk_proj.weight"] = try makeFloatTensor(
      name: "\(prefix).index_qk_proj.weight",
      shape: [qkOut, h],
      values: qkWeight
    )
    extras["\(prefix).q_layernorm.weight"] = try makeFloatTensor(
      name: "\(prefix).q_layernorm.weight",
      shape: [headDim],
      values: [Float](repeating: 0, count: headDim)
    )
    extras["\(prefix).k_layernorm.weight"] = try makeFloatTensor(
      name: "\(prefix).k_layernorm.weight",
      shape: [headDim],
      values: [Float](repeating: 0, count: headDim)
    )

    self.extraTensors = extras
    self.tensorNames = (base.tensorNames + extras.keys).sorted()
  }

  func metadata(for name: String) -> TensorMetadata? {
    extraTensors[name]?.meta ?? base.metadata(for: name)
  }

  func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R {
    if let extra = extraTensors[name] {
      return try extra.data.withUnsafeBytes(body)
    }
    return try base.withTensorBytes(for: name, body)
  }
}

@Suite("Tier 1: 長コンテキスト最適化（ページ化・量子化 KV キャッシュ & Lightning Indexer）")
struct LongContextOptimizationTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("Paged LayerKVCache の FP32/FP16/Q8 圧縮率・復元精度・スパース gather・ページ再利用を検証する")
  func pagedKVCachePrecisionsAndPageReuse() throws {
    let numKVHeads = 2
    let headDim = 32
    let stride = numKVHeads * headDim
    let tokenCount = 50
    let pageSize = 16

    var refKeys = [Float](repeating: 0, count: tokenCount * stride)
    var refValues = [Float](repeating: 0, count: tokenCount * stride)
    for t in 0..<tokenCount {
      for d in 0..<stride {
        let x = Float(((t * 19 + d * 5) % 41) - 20) * 0.075
        let y = Float(((t * 11 + d * 13) % 37) - 18) * 0.06
        refKeys[t * stride + d] = x
        refValues[t * stride + d] = y
      }
    }

    var kvF32 = LayerKVCache(
      numKVHeads: numKVHeads, headDim: headDim, pageSize: pageSize, precision: .float32)
    var kvF16 = LayerKVCache(
      numKVHeads: numKVHeads, headDim: headDim, pageSize: pageSize, precision: .float16)
    var kvQ8 = LayerKVCache(
      numKVHeads: numKVHeads, headDim: headDim, pageSize: pageSize, precision: .int8Block32)

    try kvF32.append(keys: refKeys, values: refValues, tokenCount: tokenCount)
    try kvF16.append(keys: refKeys, values: refValues, tokenCount: tokenCount)
    try kvQ8.append(keys: refKeys, values: refValues, tokenCount: tokenCount)

    // 50 トークン / pageSize 16 -> 4 ページ
    #expect(kvF32.activePageCount == 4)
    #expect(kvF16.activePageCount == 4)
    #expect(kvQ8.activePageCount == 4)

    // メモリ圧縮比の検証: FP16 は FP32 の 1/2、Q8 は FP32 の約 1/3.76
    #expect(kvF16.activeStorageBytes == kvF32.activeStorageBytes / 2)
    #expect(kvQ8.activeStorageBytes < kvF16.activeStorageBytes)
    let q8Ratio = Double(kvF32.activeStorageBytes) / Double(kvQ8.activeStorageBytes)
    #expect(q8Ratio > 3.7 && q8Ratio < 3.85)

    // 復元精度の検証
    #expect(GoldenParity.compare(kvF32.keys, refKeys).maxAbsError == 0)
    #expect(GoldenParity.compare(kvF16.keys, refKeys).maxAbsError < 1e-3)
    #expect(GoldenParity.compare(kvF16.values, refValues).cosineSimilarity > 0.99999)
    #expect(GoldenParity.compare(kvQ8.keys, refKeys).cosineSimilarity > 0.9999)
    #expect(GoldenParity.compare(kvQ8.values, refValues).cosineSimilarity > 0.9999)

    // スパース gather（任意ページ跨ぎのインデックス取得）の検証
    let sparseIndices = [0, 15, 16, 31, 32, 49]
    let gathered = kvF32.gather(indices: sparseIndices)
    #expect(gathered.keys.count == sparseIndices.count * stride)
    for (outIdx, tokPos) in sparseIndices.enumerated() {
      let actualSlice = Array(gathered.keys[(outIdx * stride)..<((outIdx + 1) * stride)])
      let expectedSlice = Array(refKeys[(tokPos * stride)..<((tokPos + 1) * stride)])
      #expect(actualSlice == expectedSlice)
    }

    // truncate によるページ回収と再 append でのページプール再利用を検証
    try kvQ8.truncate(to: 16)
    #expect(kvQ8.activePageCount == 1)
    #expect(kvQ8.allocatedPageCount == 4)

    let extraTokens = 20
    try kvQ8.append(
      keys: Array(refKeys.prefix(extraTokens * stride)),
      values: Array(refValues.prefix(extraTokens * stride)),
      tokenCount: extraTokens
    )
    #expect(kvQ8.seqLen == 36)
    #expect(kvQ8.activePageCount == 3)
    #expect(kvQ8.allocatedPageCount == 4)
    #expect(kvQ8.reusedPageCount == 2)
  }

  @Test("Qwen4-35B-A3B 128K コンテキストの KV メモリ見積もりが FP32 -> FP16 -> Q8 で段階圧縮される")
  func qwen4LongContextMemoryBudget() {
    // 10 full_attention layers, 2 KV heads, head_dim 256, 128K tokens
    let f32 = KVStoragePrecision.estimatedTotalBytes(
      numFullAttentionLayers: 10,
      numKVHeads: 2,
      headDim: 256,
      tokens: 131_072,
      precision: .float32
    )
    let f16 = KVStoragePrecision.estimatedTotalBytes(
      numFullAttentionLayers: 10,
      numKVHeads: 2,
      headDim: 256,
      tokens: 131_072,
      precision: .float16
    )
    let q8 = KVStoragePrecision.estimatedTotalBytes(
      numFullAttentionLayers: 10,
      numKVHeads: 2,
      headDim: 256,
      tokens: 131_072,
      precision: .int8Block32
    )
    #expect(f32 == 5_368_709_120)  // 5.0 GiB
    #expect(f16 == 2_684_354_560)  // 2.5 GiB
    #expect(q8 == 1_426_063_360)  // ~1.33 GiB (3.76x 圧縮)
  }

  @Test("IndexerKeyCache が compressRatio 単位でグループ圧縮し truncate 境界を正確に巻き戻せる")
  func indexerKeyCacheCompressionAndTruncate() throws {
    var cache = IndexerKeyCache(numKVHeads: 1, headDim: 4, compressRatio: 2)
    // 5 トークン投入 -> 2 完了グループ（[0,1], [2,3]）+ 1 未完末尾（[4]）
    let keys: [Float] = [
      1, 2, 3, 4,
      3, 4, 5, 6,
      10, 20, 30, 40,
      20, 30, 40, 50,
      99, 99, 99, 99,
    ]
    try cache.append(keys: keys, tokenCount: 5)
    #expect(cache.seqLen == 5)
    #expect(cache.completeGroupCount == 2)
    #expect(cache.groupKeys == [2, 3, 4, 5, 15, 25, 35, 45])

    // 長さ 3 へ巻き戻し -> 完了グループ 1 個のみ残る
    try cache.truncate(to: 3)
    #expect(cache.seqLen == 3)
    #expect(cache.completeGroupCount == 1)
    #expect(cache.groupKeys == [2, 3, 4, 5])

    // 4 番目のトークンを新値で追加 -> グループ 1 が新平均で再構築される
    try cache.append(keys: [30, 40, 50, 60], tokenCount: 1)
    #expect(cache.completeGroupCount == 2)
    #expect(cache.groupKeys == [2, 3, 4, 5, 20, 30, 40, 50])
  }

  @Test("Qwen4LightningIndexer が indexerBudget 超過時に自動スパース選択を発動し KV 読込量を削減する")
  func lightningIndexerActivatesAboveBudget() throws {
    let dir = try tinyFixtureDirectory()
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let baseStore = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let overlayStore = try IndexerOverlayWeightStore(base: baseStore, config: config)
    let backend = CPUBackend()

    let denseModel = try Qwen4Model(config: config, from: baseStore, backend: backend)
    let sparseModel = try Qwen4Model(config: config, from: overlayStore, backend: backend)

    // Layer 3（full_attention）に Lightning Indexer が読み込まれていることを確認
    if case .full(let attn) = sparseModel.layers[3].attention {
      #expect(attn.indexer != nil)
    } else {
      Issue.record("Layer 3 should be full_attention")
    }

    // 1. 短文（seqLen = 8 <= indexerBudget = 32）では密アテンションとロジット完全一致
    let shortPrompt = [1, 5, 12, 34, 7, 19, 42, 88]
    var denseCache: Qwen4Cache? = denseModel.makeCache()
    var sparseCache: Qwen4Cache? = sparseModel.makeCache()
    let denseShort = try denseModel.forward(inputIds: shortPrompt, cache: &denseCache)
    let sparseShort = try sparseModel.forward(inputIds: shortPrompt, cache: &sparseCache)
    #expect(GoldenParity.compare(sparseShort, denseShort).maxAbsError < 1e-5)
    #expect(sparseCache?.totalSparseAttentionStats.sparseQueries == 0)

    // 2. 長文（48 トークン > indexerBudget = 32）を投入してスパース経路を発動させる
    let longPrompt = (0..<48).map { i in (i * 13 + 3) % config.vocabSize }
    var longCache: Qwen4Cache? = sparseModel.makeCache(kvPrecision: .int8Block32, kvPageSize: 16)
    let longPrefillLogits = try sparseModel.forward(inputIds: longPrompt, cache: &longCache)
    #expect(longPrefillLogits.count == 48 * config.vocabSize)
    let prefillFinite = longPrefillLogits.allSatisfy(\.isFinite)
    #expect(prefillFinite)

    // さらに 1 トークンデコード（pos = 48 -> validTokens = 49 > budget 32）
    let decodeLogits = try sparseModel.forward(inputIds: [17], cache: &longCache)
    #expect(decodeLogits.count == config.vocabSize)
    let decodeFinite = decodeLogits.allSatisfy(\.isFinite)
    #expect(decodeFinite)

    let stats = try #require(longCache?.totalSparseAttentionStats)
    // 48 トークンのうち pos 0..31（32件）は密、pos 32..47（16件）+ decode 1 件 = 17 件がスパース実行
    #expect(stats.denseQueries == 32)
    #expect(stats.sparseQueries == 17)
    // スパース発動により総読み込み KV トークン数が候補総数より明確に削減されている
    #expect(stats.totalSelectedKVTokens < stats.totalCandidateKVTokens)
    #expect(stats.kvReadRatio < 0.90)
  }

  @Test("Tiny Qwen4 の E2E 推論が FP16 / Q8 ページ化 KV キャッシュで高精度一致かつ省メモリ動作する")
  func tinyQwen4EndToEndPagedKVQuantization() throws {
    let dir = try tinyFixtureDirectory()
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let weights = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let model = try Qwen4Model(config: config, from: weights, backend: CPUBackend())
    let prompt = [1, 17, 42, 7, 128, 2, 19, 88]

    var cF32: Qwen4Cache? = model.makeCache(kvPrecision: .float32, kvPageSize: 4)
    var cF16: Qwen4Cache? = model.makeCache(kvPrecision: .float16, kvPageSize: 4)
    var cQ8: Qwen4Cache? = model.makeCache(kvPrecision: .int8Block32, kvPageSize: 4)

    _ = try model.forward(inputIds: prompt, cache: &cF32)
    _ = try model.forward(inputIds: prompt, cache: &cF16)
    _ = try model.forward(inputIds: prompt, cache: &cQ8)

    let logitsF32 = try model.forward(inputIds: [45], cache: &cF32)
    let logitsF16 = try model.forward(inputIds: [45], cache: &cF16)
    let logitsQ8 = try model.forward(inputIds: [45], cache: &cQ8)

    #expect(GoldenParity.compare(logitsF16, logitsF32).cosineSimilarity > 0.99999)
    #expect(GoldenParity.compare(logitsQ8, logitsF32).cosineSimilarity > 0.9999)
    #expect(TokenSampler.argmax(logitsF16) == TokenSampler.argmax(logitsF32))
    #expect(TokenSampler.argmax(logitsQ8) == TokenSampler.argmax(logitsF32))

    #expect((cF16?.totalKVCacheBytes ?? 0) == (cF32?.totalKVCacheBytes ?? 0) / 2)
    #expect((cQ8?.totalKVCacheBytes ?? 0) < (cF16?.totalKVCacheBytes ?? 0))
  }

  @Test("Q8KVBlockLayout と AttentionDeviceKVBox(.int8) の量子化・復元・ディスク永続化が整合する")
  func q8DeviceKVBoxAndDiskStoreRoundTrip() throws {
    #expect(Q8KVBlockLayout.headRowBytes(headDim: 256) == 272)
    #expect(Q8KVBlockLayout.headRowBytes(headDim: 64) == 68)
    #expect(Q8KVBlockLayout.headRowBytes(headDim: 32) == 36)
    #expect(KVStoragePrecision.int8Block32.deviceStorageDType(headDim: 256) == .int8)
    #expect(KVStoragePrecision.int8Block32.deviceStorageDType(headDim: 16) == .float16)

    let cpu = CPUBackend()
    let box = AttentionDeviceKVBox(backend: cpu, storageDType: .int8)
    let numKVHeads = 2
    let headDim = 64
    let seqLen = 6
    let kVals: [Float] = (0..<(seqLen * numKVHeads * headDim)).map {
      sinf(Float($0) * 0.05) * 2.0
    }
    let vVals: [Float] = (0..<(seqLen * numKVHeads * headDim)).map {
      cosf(Float($0) * 0.07) * 1.5
    }
    let stepShape = try TensorShape([seqLen, numKVHeads, headDim])
    let kStep = try cpu.uploadFloat32(kVals, shape: stepShape)
    let vStep = try cpu.uploadFloat32(vVals, shape: stepShape)
    defer {
      cpu.release(kStep.buffer)
      cpu.release(vStep.buffer)
    }

    let appended = try box.appendKV(
      layerIndex: 3, kStep: kStep, vStep: vStep, numKVHeads: numKVHeads, headDim: headDim)
    #expect(appended.totalLen == seqLen)
    #expect(appended.kView.dtype == .int8)
    #expect(box.activeBytes == seqLen * numKVHeads * 68 * 2)

    let snap = try #require(try box.captureLayerRaw(layerIndex: 3))
    #expect(snap.storageDType == .int8)
    let fullSnap = Qwen4FullPrefixSnapshot(
      tokenCount: seqLen,
      kvPrecision: .int8Block32,
      kvLayers: [3: snap],
      stepState: Qwen4StepStateSnapshot(deltaNetStates: [:], pleStates: [:])
    )
    let encoded = PromptCacheDiskStore.encodeSnapshot(fullSnap)
    let decoded = try #require(PromptCacheDiskStore.decodeSnapshot(from: encoded))
    let decodedLayer = try #require(decoded.kvLayers[3])
    #expect(decodedLayer.storageDType == .int8)
    #expect(decodedLayer.kRawBytes == snap.kRawBytes)

    // ホスト移行（migrateLayerToHost）でも Q8_0 デクォンタイズ精度が保たれること
    var hostKV = LayerKVCache(numKVHeads: numKVHeads, headDim: headDim, precision: .float32)
    try box.migrateLayerToHost(layerIndex: 3, into: &hostKV)
    #expect(hostKV.seqLen == seqLen)
    #expect(GoldenParity.compare(hostKV.keys, kVals).cosineSimilarity > 0.9998)
    #expect(GoldenParity.compare(hostKV.values, vVals).cosineSimilarity > 0.9998)
  }
}
