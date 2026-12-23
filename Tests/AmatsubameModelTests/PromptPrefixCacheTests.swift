import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("Tier 1: Qwen4PromptCache（プレフィックス KV / SSM / PLE 再利用）")
struct PromptPrefixCacheTests {
  private func loadTinyModel() throws -> Qwen4Model {
    let base = try #require(Bundle.module.resourceURL)
    let dir = base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))
    return try Qwen4Model(config: config, from: store, backend: CPUBackend())
  }

  private func coldLogits(model: Qwen4Model, prompt: [Int]) throws -> [Float] {
    var fresh: Qwen4Cache? = model.makeCache(kvPrecision: .float32, kvPageSize: 4)
    return try model.forwardLastTokenLogits(inputIds: prompt, cache: &fresh)
  }

  private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
    guard lhs.count == rhs.count else { return .infinity }
    var best: Float = 0
    for i in 0..<lhs.count {
      let d = abs(lhs[i] - rhs[i])
      if d > best { best = d }
    }
    return best
  }

  @Test("ライブ追記ヒットとチェックポイントロールバック（pre-gen・system 境界・完全同一再試行）がコールド推論と厳密一致する")
  func liveAndCheckpointReuseMatchesColdPrefill() throws {
    let model = try loadTinyModel()
    let eosId = model.config.eosTokenId ?? 2
    let vocab = model.config.vocabSize

    let systemTokens = [3, 7, 11, 15, eosId, 19]
    let user1Tokens = [23, 29, 31, 37]
    let genHeader = [41, 43]
    let thinkOpen = [47]
    let turn1Prompt = systemTokens + user1Tokens + genHeader + thinkOpen
    let systemBoundary = systemTokens.count
    let preGenBoundary = systemTokens.count + user1Tokens.count + genHeader.count

    let promptCache = Qwen4PromptCache(
      config: Qwen4PromptCacheConfig(
        enabled: true,
        maxCheckpoints: 6,
        checkpointStride: 0,
        minCheckpointTokens: 2
      )
    )

    // Turn 1: コールド Prefill + 2 トークン Decode
    let (c1, lookup1, retained1) = try promptCache.prepare(
      promptTokens: turn1Prompt, model: model, kvPrecision: .float32, kvPageSize: 4)
    #expect(lookup1.mode == .miss)
    #expect(lookup1.reusedTokens == 0)
    var cache1: Qwen4Cache? = c1
    let targets1 = promptCache.planCheckpointTargets(
      reusedTokens: 0,
      totalPromptTokens: turn1Prompt.count,
      pinnedBoundary: systemBoundary,
      explicitBoundaries: [preGenBoundary]
    )
    #expect(targets1 == [systemBoundary, preGenBoundary])

    let out1 = try model.forwardPrefillSuffix(
      suffixTokens: turn1Prompt,
      cache: &cache1,
      checkpointAtAbsoluteTokenCounts: targets1,
      prefillChunkSize: 4
    )
    let cold1 = try coldLogits(model: model, prompt: turn1Prompt)
    #expect(maxAbsDiff(out1.lastTokenLogits, cold1) < 1e-5)
    #expect(out1.capturedCheckpoints.map(\.tokenCount) == [systemBoundary, preGenBoundary])

    let genTok1 =
      (out1.lastTokenLogits.indices.max(by: {
        out1.lastTokenLogits[$0] < out1.lastTokenLogits[$1]
      }) ?? 1) % vocab
    let step1Logits = try model.forwardLastTokenLogits(inputIds: [genTok1], cache: &cache1)
    let genTok2 =
      (step1Logits.indices.max(by: { step1Logits[$0] < step1Logits[$1] }) ?? 2) % vocab
    _ = try model.forwardLastTokenLogits(inputIds: [genTok2], cache: &cache1)

    let turn1History = turn1Prompt + [genTok1, genTok2]
    let cps1 =
      retained1
      + out1.capturedCheckpoints.map {
        PromptPrefixCheckpoint(
          tokenCount: $0.tokenCount,
          snapshot: $0.snapshot,
          isPinned: $0.tokenCount == systemBoundary
        )
      }
    promptCache.commit(
      cache: try #require(cache1),
      processedTokens: turn1History,
      checkpoints: cps1,
      kvPrecision: .float32,
      kvPageSize: 4
    )

    // Turn 2a: Turn 1 の全履歴へ直接追記（ライブ完全ヒット・復元コスト 0）
    let turn2LivePrompt = turn1History + [53, 59, 61]
    let (c2, lookup2, retained2) = try promptCache.prepare(
      promptTokens: turn2LivePrompt, model: model, kvPrecision: .float32, kvPageSize: 4)
    #expect(lookup2.mode == .liveExact)
    #expect(lookup2.reusedTokens == turn1History.count)
    var cache2: Qwen4Cache? = c2
    let out2 = try model.forwardPrefillSuffix(
      suffixTokens: Array(turn2LivePrompt[lookup2.reusedTokens...]),
      cache: &cache2,
      prefillChunkSize: 4
    )
    let cold2 = try coldLogits(model: model, prompt: turn2LivePrompt)
    #expect(maxAbsDiff(out2.lastTokenLogits, cold2) < 1e-5)
    promptCache.commit(
      cache: try #require(cache2),
      processedTokens: turn2LivePrompt,
      checkpoints: retained2,
      kvPrecision: .float32,
      kvPageSize: 4
    )

    // Turn 2b: <think> 省略を模擬し preGenBoundary から分岐（チェックポイントロールバック）
    let turn2BranchPrompt =
      Array(turn1Prompt.prefix(preGenBoundary)) + [67, 71, 73, 79]
    let (c3, lookup3, retained3) = try promptCache.prepare(
      promptTokens: turn2BranchPrompt, model: model, kvPrecision: .float32, kvPageSize: 4)
    #expect(lookup3.mode == .checkpointRollback)
    #expect(lookup3.reusedTokens == preGenBoundary)
    var cache3: Qwen4Cache? = c3
    let out3 = try model.forwardPrefillSuffix(
      suffixTokens: Array(turn2BranchPrompt[lookup3.reusedTokens...]),
      cache: &cache3,
      prefillChunkSize: 4
    )
    let cold3 = try coldLogits(model: model, prompt: turn2BranchPrompt)
    #expect(maxAbsDiff(out3.lastTokenLogits, cold3) < 1e-5)
    promptCache.commit(
      cache: try #require(cache3),
      processedTokens: turn2BranchPrompt,
      checkpoints: retained3,
      kvPrecision: .float32,
      kvPageSize: 4
    )

    // Turn 3: 別セッションだが system+tools が完全一致（pinned systemBoundary へロールバック）
    let turn3NewSessionPrompt = systemTokens + [83, 89, 97, 101]
    let (c4, lookup4, retained4) = try promptCache.prepare(
      promptTokens: turn3NewSessionPrompt, model: model, kvPrecision: .float32, kvPageSize: 4)
    #expect(lookup4.mode == .checkpointRollback)
    #expect(lookup4.reusedTokens == systemBoundary)
    var cache4: Qwen4Cache? = c4
    let out4 = try model.forwardPrefillSuffix(
      suffixTokens: Array(turn3NewSessionPrompt[lookup4.reusedTokens...]),
      cache: &cache4,
      checkpointAtAbsoluteTokenCounts: [turn3NewSessionPrompt.count - 1],
      prefillChunkSize: 4
    )
    let cold4 = try coldLogits(model: model, prompt: turn3NewSessionPrompt)
    #expect(maxAbsDiff(out4.lastTokenLogits, cold4) < 1e-5)
    let cps4 =
      retained4
      + out4.capturedCheckpoints.map {
        PromptPrefixCheckpoint(tokenCount: $0.tokenCount, snapshot: $0.snapshot)
      }
    promptCache.commit(
      cache: try #require(cache4),
      processedTokens: turn3NewSessionPrompt,
      checkpoints: cps4,
      kvPrecision: .float32,
      kvPageSize: 4
    )

    // Turn 4: 同一プロンプトの完全再試行（最低 1 トークンは必ずフォワードへ残す）
    let (c5, lookup5, _) = try promptCache.prepare(
      promptTokens: turn3NewSessionPrompt, model: model, kvPrecision: .float32, kvPageSize: 4)
    #expect(lookup5.mode == .checkpointRollback)
    #expect(lookup5.reusedTokens == turn3NewSessionPrompt.count - 1)
    var cache5: Qwen4Cache? = c5
    let out5 = try model.forwardPrefillSuffix(
      suffixTokens: Array(turn3NewSessionPrompt[lookup5.reusedTokens...]),
      cache: &cache5
    )
    #expect(maxAbsDiff(out5.lastTokenLogits, cold4) < 1e-5)

    let stats = promptCache.stats()
    #expect(stats.misses == 1)
    #expect(stats.hits == 4)
    #expect(stats.liveHits == 1)
    #expect(stats.checkpointHits == 3)
  }

  @Test("チェックポイント上限追い出しが pinned system 境界を保護し、KV 精度変更・未コミット例外時も安全にフォールバックする")
  func evictionPrecisionMismatchAndUncommittedErrorSafety() throws {
    let model = try loadTinyModel()
    let promptCache = Qwen4PromptCache(
      config: Qwen4PromptCacheConfig(
        enabled: true,
        maxCheckpoints: 2,
        checkpointStride: 4,
        minCheckpointTokens: 2
      )
    )

    let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    let targets = promptCache.planCheckpointTargets(
      reusedTokens: 0,
      totalPromptTokens: prompt.count,
      pinnedBoundary: 3,
      explicitBoundaries: [7, 11]
    )
    // maxCheckpoints == 2 のため pinned(3) と最新(11) に自動圧縮される
    #expect(targets == [3, 11])

    let (c1, _, _) = try promptCache.prepare(
      promptTokens: prompt, model: model, kvPrecision: .float32, kvPageSize: 4)
    var cache1: Qwen4Cache? = c1
    let out1 = try model.forwardPrefillSuffix(
      suffixTokens: prompt,
      cache: &cache1,
      checkpointAtAbsoluteTokenCounts: [3, 7, 11]
    )
    let rawCheckpoints = out1.capturedCheckpoints.map {
      PromptPrefixCheckpoint(
        tokenCount: $0.tokenCount, snapshot: $0.snapshot, isPinned: $0.tokenCount == 3)
    }
    promptCache.commit(
      cache: try #require(cache1),
      processedTokens: prompt,
      checkpoints: rawCheckpoints,
      kvPrecision: .float32,
      kvPageSize: 4
    )
    #expect(promptCache.stats().checkpointCount == 2)
    #expect(promptCache.stats().checkpointBytes > 0)

    // KV 精度を変更するとキャッシュミスになり、誤って異精度バッファを再利用しないこと
    let (cMismatch, lookupMismatch, _) = try promptCache.prepare(
      promptTokens: prompt + [13], model: model, kvPrecision: .float16, kvPageSize: 4)
    #expect(lookupMismatch.mode == .miss)
    #expect(cMismatch.processedTokens == 0)

    // prepare() 後に例外が発生して commit() されなかった場合、次回は破損状態を残さず .miss で安全復旧する
    let (_, lookupAfterAbort, _) = try promptCache.prepare(
      promptTokens: prompt + [13], model: model, kvPrecision: .float16, kvPageSize: 4)
    #expect(lookupAfterAbort.mode == .miss)
  }
}
