import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("Tier 1 & 2: Tiny Qwen4 CPU End-to-End 推論とサンプラー")
struct Qwen4EndToEndTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("Tiny Qwen4 全 4 層の End-to-End 順伝播が PyTorch Golden ロジットと完全一致する")
  func fullModelForwardMatchesPyTorchGolden() throws {
    let dir = try tinyFixtureDirectory()
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let weights = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let golden = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("golden.safetensors")
    )

    let backend = CPUBackend()
    let model = try Qwen4Model(config: config, from: weights, backend: backend)

    let inputIds = try GoldenParity.loadInt64Tensor(from: golden, name: "input_ids")
    let expectedLogits = try golden.loadFloat32(for: "logits")
    let expectedNextToken = try GoldenParity.loadInt64Tensor(
      from: golden,
      name: "next_token_id"
    )[0]

    // 1. 一括 Prefill による End-to-End ロジットの PyTorch Golden Parity
    var fullCache: Qwen4Cache? = model.makeCache()
    let actualLogits = try model.forward(inputIds: inputIds, cache: &fullCache)
    let split = try Qwen4Model(
      config: config, from: weights, backend: CPUBackend(), secondaryMoEBackends: [1: CPUBackend()])
    var distributedCache: Qwen4Cache? = split.makeCache()
    let distributed = try split.forward(inputIds: inputIds, cache: &distributedCache)
    #expect(distributed == actualLogits)
    let worker = CPUBackend()
    let pipeline = try Qwen4Model(
      config: config, from: weights, backend: CPUBackend(), layerBackends: [2: worker, 3: worker])
    var pipelineCache: Qwen4Cache? = pipeline.makeCache()
    let initial = try pipeline.forward(inputIds: inputIds, cache: &pipelineCache)
    #expect(initial == actualLogits)
    for token in [expectedNextToken, 1, 2] {
      let result = try pipeline.forward(inputIds: [token], cache: &pipelineCache)
      let reference = try split.forward(inputIds: [token], cache: &distributedCache)
      #expect(result == reference)
    }
    var speculativeCache: Qwen4Cache?
    let speculative = try pipeline.generateSpeculative(
      promptTokens: inputIds, maxNewTokens: 8, finalCache: &speculativeCache)
    let baseline = try model.generate(promptTokens: inputIds, maxNewTokens: 8)
    #expect(speculative.tokens == baseline)
    #expect(fullCache?.processedTokens == inputIds.count)

    let logitsParity = GoldenParity.compare(actualLogits, expectedLogits)
    #expect(logitsParity.maxAbsError < 1e-4)
    #expect(logitsParity.cosineSimilarity > 0.99999)

    let lastStart = (inputIds.count - 1) * config.vocabSize
    let lastLogits = Array(actualLogits[lastStart..<(lastStart + config.vocabSize)])
    var rng = SeededGenerator(seed: 0)
    let greedyToken = try TokenSampler.sample(
      logits: lastLogits,
      parameters: .greedy,
      generator: &rng
    )
    #expect(greedyToken == expectedNextToken)

    // 2. 分割 Prefill（前半 4 トークン）+ 逐次 1 トークン Decode（後半 4 トークン）の等価性検証
    var splitCache: Qwen4Cache? = model.makeCache()
    _ = try model.forward(inputIds: Array(inputIds[0..<4]), cache: &splitCache)
    var lastSplitLogits: [Float] = []
    for t in 4..<inputIds.count {
      lastSplitLogits = try model.forwardLastTokenLogits(
        inputIds: [inputIds[t]],
        cache: &splitCache
      )
    }
    #expect(splitCache?.processedTokens == inputIds.count)

    let splitParity = GoldenParity.compare(lastSplitLogits, lastLogits)
    #expect(splitParity.maxAbsError < 1e-4)
    #expect(splitParity.cosineSimilarity > 0.999999)

    // 3. 自己回帰 generate() による複数トークン生成と決定論性検証
    var streamedTokens: [Int] = []
    let generated = try model.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy,
      stopTokenIds: [],
      onToken: { streamedTokens.append($0) }
    )
    #expect(generated.count == 4)
    #expect(generated == streamedTokens)
    #expect(generated[0] == expectedNextToken)

    // stopTokenIds に先頭トークンを指定すると 1 トークンで早期終了する
    let earlyStopped = try model.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy,
      stopTokenIds: [expectedNextToken]
    )
    #expect(earlyStopped == [expectedNextToken])
  }

  @Test("TokenSampler の Greedy・Top-K・Top-P・Min-P・決定論シード・不正パラメータを検証する")
  func samplerStrategiesAndValidation() throws {
    let logits: [Float] = [-2.0, 0.5, 3.0, 2.9, -5.0]

    // Greedy
    var g1 = SeededGenerator(seed: 123)
    let greedy = try TokenSampler.sample(logits: logits, parameters: .greedy, generator: &g1)
    #expect(greedy == 2)

    // 同一シードは同一結果を返す（Top-K=2 なので 2 または 3 のみ選ばれる）
    let stochastic = SamplingParameters(
      temperature: 0.8,
      topK: 2,
      topP: 0.95,
      minP: 0.05,
      seed: 999
    )
    var s1 = SeededGenerator(seed: stochastic.seed)
    var s2 = SeededGenerator(seed: stochastic.seed)
    let drawn1 = try (0..<16).map { _ in
      try TokenSampler.sample(logits: logits, parameters: stochastic, generator: &s1)
    }
    let drawn2 = try (0..<16).map { _ in
      try TokenSampler.sample(logits: logits, parameters: stochastic, generator: &s2)
    }
    #expect(drawn1 == drawn2)
    #expect(drawn1.allSatisfy { $0 == 2 || $0 == 3 })

    // 不正なパラメータはエラーを返す
    #expect(throws: ModelError.self) {
      _ = try TokenSampler.sample(
        logits: [],
        parameters: .greedy,
        generator: &g1
      )
    }
    #expect(throws: ModelError.self) {
      _ = try TokenSampler.sample(
        logits: logits,
        parameters: SamplingParameters(temperature: -0.1),
        generator: &g1
      )
    }
  }

  @Test("長文チャンク Prefill が非分割 Prefill とロジット・後続 Decode・MTP 投機的デコードまで完全一致する")
  func chunkedPrefillMatchesUnchunkedAcrossLogitsGreedyAndSpeculative() throws {
    let fixtureDir = try tinyFixtureDirectory()
    let config = try Qwen4Config.decode(
      from: try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    )
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let backend = CPUBackend()
    let model = try Qwen4Model(config: config, from: store, backend: backend)

    // チャンク長 4 / 5 で割り切れない 17 トークンプロンプト（EOS を含めて PLE 境界リセットも検証）
    let eosId = config.eosTokenId ?? 2
    let vocab = config.vocabSize
    let prompt: [Int] = (0..<17).map { i in
      i == 6 ? eosId : ((i * 11 + 3) % vocab)
    }

    // 1. forwardLastTokenLogits（チャンク長 4 vs 非分割）+ 後続 Decode 1 ステップ
    var refCache: Qwen4Cache? = model.makeCache()
    var chunkCache: Qwen4Cache? = model.makeCache()
    let refLogits = try model.forwardLastTokenLogits(
      inputIds: prompt, cache: &refCache, prefillChunkSize: .max)
    let chunkLogits = try model.forwardLastTokenLogits(
      inputIds: prompt, cache: &chunkCache, prefillChunkSize: 4)
    #expect(chunkCache?.processedTokens == prompt.count)
    let prefillDiff = zip(refLogits, chunkLogits).map { abs($0 - $1) }.max() ?? 0
    #expect(prefillDiff < 1e-4, "Chunked prefill logits diff: \(prefillDiff)")

    let nextTok = refLogits.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
    let refDec = try model.forwardLastTokenLogits(inputIds: [nextTok], cache: &refCache)
    let chunkDec = try model.forwardLastTokenLogits(inputIds: [nextTok], cache: &chunkCache)
    let decodeDiff = zip(refDec, chunkDec).map { abs($0 - $1) }.max() ?? 0
    #expect(decodeDiff < 1e-4, "Post-chunked decode logits diff: \(decodeDiff)")

    // 2. forwardLastTokenGreedy & generate（チャンク長 5 vs 非分割）
    var gRefCache: Qwen4Cache? = model.makeCache()
    var gChunkCache: Qwen4Cache? = model.makeCache()
    let gRef = try model.forwardLastTokenGreedy(
      inputIds: prompt, cache: &gRefCache, prefillChunkSize: .max)
    let gChunk = try model.forwardLastTokenGreedy(
      inputIds: prompt, cache: &gChunkCache, prefillChunkSize: 5)
    #expect(gRef == gChunk)

    let genRef = try model.generate(
      promptTokens: prompt, maxNewTokens: 5, parameters: .greedy, prefillChunkSize: .max)
    let genChunk = try model.generate(
      promptTokens: prompt, maxNewTokens: 5, parameters: .greedy, prefillChunkSize: 5)
    #expect(genRef == genChunk)

    // 3. MTP 投機的デコード（チャンク長 5 vs 非分割）
    var specRefCache: Qwen4Cache? = nil
    var specChunkCache: Qwen4Cache? = nil
    let (specRefToks, specRefMetrics) = try model.generateSpeculative(
      promptTokens: prompt, maxNewTokens: 5, parameters: .greedy,
      speculativeConfig: SpeculativeConfig(draftTokens: 2),
      prefillChunkSize: .max, finalCache: &specRefCache)
    let (specChunkToks, specChunkMetrics) = try model.generateSpeculative(
      promptTokens: prompt, maxNewTokens: 5, parameters: .greedy,
      speculativeConfig: SpeculativeConfig(draftTokens: 2),
      prefillChunkSize: 5, finalCache: &specChunkCache)
    #expect(specChunkToks == genRef)
    #expect(specChunkToks == specRefToks)
    #expect(specChunkMetrics.acceptedTokens == specRefMetrics.acceptedTokens)

    // 4. cache == nil のステートレス呼出しではチャンク分割せず全トークンを正しく評価する
    var nilCache: Qwen4Cache? = nil
    let statelessLogits = try model.forwardLastTokenLogits(
      inputIds: prompt, cache: &nilCache, prefillChunkSize: 4)
    let statelessDiff = zip(refLogits, statelessLogits).map { abs($0 - $1) }.max() ?? 0
    #expect(statelessDiff < 1e-4, "Stateless prefill logits diff: \(statelessDiff)")
  }

  @Test("マルチバックエンド並列ロードが単一バックエンドとロジット完全一致し進捗通知も完結する")
  func parallelMultiBackendModelLoadMatchesSingleBackend() throws {
    let fixtureDir = try tinyFixtureDirectory()
    let config = try Qwen4Config.decode(
      from: try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    )
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )

    let singleBackend = CPUBackend()
    let refModel = try Qwen4Model(config: config, from: store, backend: singleBackend)

    // 2 つの独立バックエンドへ前半・後半層を分割し、並列ロード経路を実行する。
    let b0 = CPUBackend()
    let b1 = CPUBackend()
    let split = max(1, config.numHiddenLayers / 2)
    var layerBackends: [Int: any ComputeBackend] = [:]
    for idx in 0..<config.numHiddenLayers {
      layerBackends[idx] = idx < split ? b0 : b1
    }

    final class ProgressTracker: @unchecked Sendable {
      let lock = NSLock()
      var events: [(Int, Int)] = []
    }
    let tracker = ProgressTracker()

    let parallelModel = try Qwen4Model(
      config: config,
      from: store,
      backend: b0,
      layerBackends: layerBackends,
      onProgress: { completed, total, _ in
        tracker.lock.lock()
        tracker.events.append((completed, total))
        tracker.lock.unlock()
      }
    )

    let prompt = [1, 3, 5, 7]
    var refCache: Qwen4Cache? = refModel.makeCache()
    var parCache: Qwen4Cache? = parallelModel.makeCache()
    let refLogits = try refModel.forwardLastTokenLogits(inputIds: prompt, cache: &refCache)
    let parLogits = try parallelModel.forwardLastTokenLogits(inputIds: prompt, cache: &parCache)
    let maxDiff = zip(refLogits, parLogits).map { abs($0 - $1) }.max() ?? 0
    #expect(maxDiff == 0, "Parallel multi-backend load logits diff: \(maxDiff)")

    tracker.lock.lock()
    let reportedCount = tracker.events.count
    let reachedAllLayers = tracker.events.contains { $0.0 == config.numHiddenLayers }
    tracker.lock.unlock()
    #expect(reportedCount >= config.numHiddenLayers + 1)
    #expect(reachedAllLayers)
  }

  @Test("Phase 12-1: TopKRowResult 経路・部分選択・疎分布・forwardLastTokenSampled が全語彙経路と一致する")
  func topKRowSamplingAndSparseDistributionMatchFullVocabPath() throws {
    let backend = CPUBackend()

    // 1. 同値・負値・NaN を含む 2 行に対して ComputeBackend.topKRows の既定 CPU 実装を検証
    let row0: [Float] = [-3.0, 2.5, Float.nan, 2.5, 1.0, -0.0, 0.0, 4.0]
    let row1: [Float] = [-10.0, -5.0, -5.0, -1.0, -8.0, -2.0, -9.0, -3.0]
    let logitsTensor = try backend.uploadFloat32(row0 + row1, shape: TensorShape([2, 8]))
    defer { backend.release(logitsTensor.buffer) }
    let topKResults = try backend.topKRows(logits: logitsTensor, k: 4, temperature: 0.8)
    #expect(topKResults.count == 2)
    // row0: 4.0(7), 2.5(1), 2.5(3), 1.0(4) — 同値は tokenId 昇順、NaN は除外
    #expect(topKResults[0].tokenIds == [7, 1, 3, 4])
    #expect(topKResults[0].logits == [4.0, 2.5, 2.5, 1.0])
    // row1: -1.0(3), -2.0(5), -3.0(7), -5.0(1)
    #expect(topKResults[1].tokenIds == [3, 5, 7, 1])

    // cols < k の境界ケース
    let smallTensor = try backend.uploadFloat32([0.2, 1.5, -0.4], shape: TensorShape([1, 3]))
    defer { backend.release(smallTensor.buffer) }
    let smallTopK = try backend.topKRows(logits: smallTensor, k: 8, temperature: 1.0)
    #expect(smallTopK[0].tokenIds == [1, 0, 2])

    // 2. TokenSampler.sample(topKResult:) と sample(logits:)、および filteredSparseDistribution の一致検証
    let cleanRow: [Float] = [-3.0, 2.5, -1.2, 2.4, 1.0, 0.2, 0.0, 4.0, -0.5, 1.8]
    let cleanTensor = try backend.uploadFloat32(cleanRow, shape: TensorShape([1, cleanRow.count]))
    defer { backend.release(cleanTensor.buffer) }
    let paramCases: [SamplingParameters] = [
      SamplingParameters(temperature: 0.6, topK: 4, topP: 0.95, minP: 0.0, seed: 42),
      SamplingParameters(temperature: 1.0, topK: 5, topP: 0.8, minP: 0.05, seed: 101),
      SamplingParameters(temperature: 0.7, topK: 0, topP: 0.9, minP: 0.05, seed: 777),
    ]
    for params in paramCases {
      let extractK = params.topK > 0 ? params.topK : 8
      let res = try backend.topKRows(
        logits: cleanTensor, k: extractK, temperature: params.temperature)[0]
      if params.topK == 0 {
        #expect(TokenSampler.coversFilterBounds(res, parameters: params))
      }
      var rngA = SeededGenerator(seed: params.seed)
      var rngB = SeededGenerator(seed: params.seed)
      for _ in 0..<24 {
        let tokFull = try TokenSampler.sample(
          logits: cleanRow, parameters: params, generator: &rngA)
        let tokTopK = try TokenSampler.sample(
          topKResult: res, parameters: params, generator: &rngB)
        #expect(tokTopK == tokFull)
      }

      let dense = try TokenSampler.filteredDistribution(logits: cleanRow, parameters: params)
      let sparse = try TokenSampler.filteredSparseDistribution(topKResult: res, parameters: params)
      var reconstructed = [Float](repeating: 0, count: cleanRow.count)
      for item in sparse {
        reconstructed[item.id] = item.prob
      }
      let maxDiff = zip(dense, reconstructed).map { abs($0 - $1) }.max() ?? 0
      #expect(maxDiff < 1e-5, "Sparse vs dense distribution diff: \(maxDiff)")
    }

    // 3. coversFilterBounds が未到達（フラット分布）では false を返すことを検証
    let flatLogits = [Float](repeating: 1.0, count: 16)
    let flatTensor = try backend.uploadFloat32(flatLogits, shape: TensorShape([1, 16]))
    defer { backend.release(flatTensor.buffer) }
    let flatTop4 = try backend.topKRows(logits: flatTensor, k: 4, temperature: 1.0)[0]
    #expect(
      !TokenSampler.coversFilterBounds(
        flatTop4,
        parameters: SamplingParameters(temperature: 1.0, topK: 0, topP: 0.95, minP: 0.5)
      )
    )

    // 4. Tiny Qwen4 での forwardLastTokenSampled が forwardLastTokenLogits + TokenSampler と完全一致する
    let fixtureDir = try tinyFixtureDirectory()
    let config = try Qwen4Config.decode(
      from: try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    )
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let model = try Qwen4Model(config: config, from: store, backend: backend)
    let prompt = [1, 3, 5, 7]

    for params in [
      SamplingParameters(temperature: 0.7, topK: 4, topP: 0.9, minP: 0.05, seed: 2026),
      SamplingParameters(temperature: 0.9, topK: 0, topP: 0.85, minP: 0.05, seed: 2027),
    ] {
      var refCache: Qwen4Cache? = model.makeCache()
      var fastCache: Qwen4Cache? = model.makeCache()
      var rngRef = SeededGenerator(seed: params.seed)
      var rngFast = SeededGenerator(seed: params.seed)

      var refTokens: [Int] = []
      var fastTokens: [Int] = []

      let prefillLogits = try model.forwardLastTokenLogits(inputIds: prompt, cache: &refCache)
      var tokRef = try TokenSampler.sample(
        logits: prefillLogits, parameters: params, generator: &rngRef)
      var tokFast = try model.forwardLastTokenSampled(
        inputIds: prompt,
        cache: &fastCache,
        parameters: params,
        generator: &rngFast
      )
      refTokens.append(tokRef)
      fastTokens.append(tokFast)

      for _ in 0..<5 {
        let decLogits = try model.forwardLastTokenLogits(inputIds: [tokRef], cache: &refCache)
        tokRef = try TokenSampler.sample(
          logits: decLogits, parameters: params, generator: &rngRef)
        tokFast = try model.forwardLastTokenSampled(
          inputIds: [tokFast],
          cache: &fastCache,
          parameters: params,
          generator: &rngFast
        )
        refTokens.append(tokRef)
        fastTokens.append(tokFast)
      }
      #expect(fastTokens == refTokens)
    }
  }
}
