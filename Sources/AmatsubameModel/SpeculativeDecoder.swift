import AmatsubameBackend

// サーバー（Qwen4ChatEngine）の inferenceLock 配下で管理する MTP 投機的ストリーミング状態。
// GPU 常駐の 1 行隠れ状態（32 KB）と MTP KV キャッシュをマルチターン間で維持し、
// Greedy（argmaxRows）と確率的サンプリング（GPU topKRows + 疎 Leviathan 棄却サンプリング）の双方に対応する。
import AmatsubameCore

// 投機的デコードの検証カーネル（Greedy 完全一致検証 + Leviathan et al. 棄却サンプリング）。

// 投機的デコードのドラフター抽象。
// Qwen4MTPDrafter（公式 mtp.* 層）や NGramPromptDrafter（重み不要フォールバック）を差し替えられる。

// Qwen4 公式 MTP モジュール（mtp.*）を用いて 2〜3 トークンを自己回帰的に先読みするドラフター。

// mtp.* 重みが省略されたチェックポイント向けの軽量 N-gram フォールバックドラフター。
// プロンプト・生成履歴内の最長一致サフィックスから次トークン列を O(N) で先読みする。

// MARK: - ストリーミングサーバー（InferenceEngine）向け MTP 投機的デコードセッション

// ドラフト深度ごとの条件付き受諾率 EMA と実測ステップコスト比 C(K) から
// 期待スループット E(K) / C(K) を最大化する有効ドラフト長 K ∈ {0..maxK} を動的選択する制御器。

import Foundation

public struct SpeculativeConfig: Sendable, Equatable {
  public let draftTokens: Int
  public let adaptiveDraft: Bool
  public let minimumContinueConfidence: Float

  public init(
    draftTokens: Int = 3,
    adaptiveDraft: Bool = false,
    minimumContinueConfidence: Float = 0.35
  ) {
    self.draftTokens = draftTokens
    self.adaptiveDraft = adaptiveDraft
    self.minimumContinueConfidence = minimumContinueConfidence
  }

  public func validate() throws {
    guard draftTokens >= 1 && draftTokens <= 16 else {
      throw ModelError.invalidSamplingParameter(
        "Speculative draftTokens must be in 1...16, got \(draftTokens)."
      )
    }
    guard minimumContinueConfidence >= 0.0 && minimumContinueConfidence <= 1.0 else {
      throw ModelError.invalidSamplingParameter(
        "Speculative minimumContinueConfidence must be in 0.0...1.0, got \(minimumContinueConfidence)."
      )
    }
  }
}
public struct AdaptiveDraftController: Sendable, Equatable {
  private static let defaultInitialPriors: [Float] = [0.84, 0.78, 0.74, 0.68]
  private static let wakeupPriors: [Float] = [0.86, 0.80, 0.75, 0.68]

  public let smoothingFactor: Float
  public let probeInterval: Int
  public let baseVerifyOverhead: Float
  public let perDraftStepCost: Float
  public let wakeupTokenIds: Set<Int>

  public private(set) var conditionalAcceptanceEMA: [Float]
  public private(set) var stepsBelowMax: Int = 0

  public init(
    smoothingFactor: Float = 0.30,
    probeInterval: Int = 4,
    baseVerifyOverhead: Float = 1.13,
    perDraftStepCost: Float = 0.33,
    wakeupTokenIds: Set<Int> = []
  ) {
    self.smoothingFactor = min(max(smoothingFactor, 0.05), 0.95)
    self.probeInterval = max(1, probeInterval)
    self.baseVerifyOverhead = max(1.0, baseVerifyOverhead)
    self.perDraftStepCost = max(0.05, perDraftStepCost)
    self.wakeupTokenIds = wakeupTokenIds
    self.conditionalAcceptanceEMA = Self.makePriorArray(
      count: 16,
      template: Self.defaultInitialPriors
    )
  }

  private static func makePriorArray(count: Int, template: [Float]) -> [Float] {
    let n = max(4, count)
    return (0..<n).map { idx in
      idx < template.count ? template[idx] : (template.last ?? 0.55)
    }
  }

  private mutating func ensureCapacity(_ count: Int) {
    guard count > conditionalAcceptanceEMA.count else { return }
    let tail = Self.defaultInitialPriors.last ?? 0.55
    conditionalAcceptanceEMA.append(
      contentsOf: repeatElement(tail, count: count - conditionalAcceptanceEMA.count)
    )
  }

  public mutating func reset() {
    conditionalAcceptanceEMA = Self.makePriorArray(
      count: max(16, conditionalAcceptanceEMA.count),
      template: Self.defaultInitialPriors
    )
    stepsBelowMax = 0
  }

  public mutating func resetForStructuredWakeup() {
    conditionalAcceptanceEMA = Self.makePriorArray(
      count: max(16, conditionalAcceptanceEMA.count),
      template: Self.wakeupPriors
    )
    stepsBelowMax = 0
  }

  public mutating func selectDraftCount(maxDraftTokens: Int, currentToken: Int? = nil) -> Int {
    guard maxDraftTokens > 0 else { return 0 }
    let cap = min(maxDraftTokens, 16)
    ensureCapacity(cap)

    if let tok = currentToken, wakeupTokenIds.contains(tok) {
      resetForStructuredWakeup()
    }

    // K = 0（純粋 1 トークン Decode + GPU 1 裏 MTP KV 同期）を基準スコア 1.0 とし、
    // E(K) / C(K) が最大となる K* を選択する（同値時は大きい K を優先）。
    var bestK = 0
    var bestScore: Float = 1.0
    var expectedTokens: Float = 1.0
    var reachProb: Float = 1.0

    for k in 1...cap {
      reachProb *= conditionalAcceptanceEMA[k - 1]
      expectedTokens += reachProb
      let cost = baseVerifyOverhead + perDraftStepCost * Float(k)
      let score = expectedTokens / cost
      if score >= bestScore {
        bestScore = score
        bestK = k
      }
    }

    if bestK < cap {
      stepsBelowMax += 1
      if stepsBelowMax >= probeInterval {
        stepsBelowMax = 0
        return min(cap, bestK + 1)
      }
    } else {
      stepsBelowMax = 0
    }
    return bestK
  }

  public mutating func recordOutcome(
    requestedCount: Int,
    draftedCount k: Int,
    acceptedCount a: Int
  ) {
    guard k > 0 else { return }
    ensureCapacity(max(k, requestedCount) + 1)
    let clampedA = max(0, min(a, k))
    let beta = smoothingFactor

    for d in 0..<clampedA {
      conditionalAcceptanceEMA[d] = (1.0 - beta) * conditionalAcceptanceEMA[d] + beta
    }
    if clampedA < k {
      conditionalAcceptanceEMA[clampedA] = (1.0 - beta) * conditionalAcceptanceEMA[clampedA]
      // 棄却発生時は未到達の深い段の古い高スコアを中立値 (0.50) 側へ緩やかに減衰させる。
      if clampedA + 1 < conditionalAcceptanceEMA.count {
        for d in (clampedA + 1)..<conditionalAcceptanceEMA.count {
          conditionalAcceptanceEMA[d] = 0.90 * conditionalAcceptanceEMA[d] + 0.10 * 0.50
        }
      }
    } else if k == requestedCount && k < conditionalAcceptanceEMA.count {
      // 要求した全ドラフトが完全受諾された場合、次段を即座に試せるよう損益分岐点以上の事前値へ引き上げる。
      conditionalAcceptanceEMA[k] = max(conditionalAcceptanceEMA[k], 0.76)
      stepsBelowMax = 0
    }
  }
}
public struct SpeculativeMetrics: Sendable, Equatable {
  public let totalGeneratedTokens: Int
  public let verifySteps: Int
  public let draftedTokens: Int
  public let acceptedTokens: Int
  public let drafterName: String

  public init(
    totalGeneratedTokens: Int,
    verifySteps: Int,
    draftedTokens: Int,
    acceptedTokens: Int,
    drafterName: String
  ) {
    self.totalGeneratedTokens = totalGeneratedTokens
    self.verifySteps = verifySteps
    self.draftedTokens = draftedTokens
    self.acceptedTokens = acceptedTokens
    self.drafterName = drafterName
  }

  public var acceptanceRate: Double {
    guard draftedTokens > 0 else { return 0 }
    return Double(acceptedTokens) / Double(draftedTokens)
  }

  public var tokensPerVerifyStep: Double {
    guard verifySteps > 0 else { return 0 }
    return Double(totalGeneratedTokens) / Double(verifySteps)
  }
}
public struct DraftStep: Sendable {
  public let tokenId: Int
  // 確率的サンプリング（temperature > 0）時の棄却サンプリングに使うドラフト確率分布 q(x)。
  // Greedy 時や N-gram ドラフター時は nil でよい。
  public let draftProbabilities: [Float]?
  // GPU 2 段階 Top-K 経路向けの正規化疎ドラフト確率分布（上位 K 件のみ、全語彙転送・配列確保を回避）。
  public let sparseDraftProbabilities: [(id: Int, prob: Float)]?

  public init(
    tokenId: Int,
    draftProbabilities: [Float]? = nil,
    sparseDraftProbabilities: [(id: Int, prob: Float)]? = nil
  ) {
    self.tokenId = tokenId
    self.draftProbabilities = draftProbabilities
    self.sparseDraftProbabilities = sparseDraftProbabilities
  }
}
public struct SpeculativeVerificationResult: Sendable, Equatable {
  public let emittedTokens: [Int]
  public let acceptedDraftCount: Int

  public init(emittedTokens: [Int], acceptedDraftCount: Int) {
    self.emittedTokens = emittedTokens
    self.acceptedDraftCount = acceptedDraftCount
  }
}
public enum SpeculativeVerifier {
  public static func verify(
    draftSteps: [DraftStep],
    targetLogits: [Float],
    vocabSize: Int,
    parameters: SamplingParameters,
    generator: inout SeededGenerator
  ) throws -> SpeculativeVerificationResult {
    try parameters.validate()
    let k = draftSteps.count
    let expectedCount = (k + 1) * vocabSize
    guard targetLogits.count == expectedCount else {
      throw ModelError.invalidInputShape(
        component: "SpeculativeVerifier.verify",
        expected: "[\(k + 1), \(vocabSize)]",
        actual: "elements=\(targetLogits.count)"
      )
    }

    var emitted: [Int] = []
    emitted.reserveCapacity(k + 1)

    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    if isGreedy {
      var targetTokenIds: [Int] = []
      targetTokenIds.reserveCapacity(k + 1)
      for i in 0...k {
        let start = i * vocabSize
        var bestIdx = 0
        var bestVal = targetLogits[start]
        for c in 1..<vocabSize {
          let v = targetLogits[start + c]
          if v > bestVal {
            bestVal = v
            bestIdx = c
          }
        }
        targetTokenIds.append(bestIdx)
      }
      return verifyGreedyTokenIds(draftSteps: draftSteps, targetTokenIds: targetTokenIds)
    }

    // 確率的サンプリング（Leviathan et al. / Chen et al. の棄却サンプリング）
    var accepted = 0
    for i in 0..<k {
      let start = i * vocabSize
      let targetSlice = Array(targetLogits[start..<(start + vocabSize)])
      let targetProbs = try TokenSampler.filteredDistribution(
        logits: targetSlice,
        parameters: parameters
      )
      let draftToken = draftSteps[i].tokenId
      guard draftToken >= 0 && draftToken < vocabSize else {
        let corrected = sampleFromDistribution(targetProbs, generator: &generator)
        emitted.append(corrected)
        return SpeculativeVerificationResult(emittedTokens: emitted, acceptedDraftCount: accepted)
      }

      if let draftProbs = draftSteps[i].draftProbabilities, draftProbs.count == vocabSize {
        let p = targetProbs[draftToken]
        let q = draftProbs[draftToken]
        let acceptProb: Float = q > 0 ? min(1.0, p / q) : (p > 0 ? 1.0 : 0.0)
        if generator.nextUnitFloat() < acceptProb {
          emitted.append(draftToken)
          accepted += 1
        } else {
          // 残差分布 norm(max(0, p - q)) から補正トークンをサンプルする
          let corrected = sampleResidual(
            targetProbs: targetProbs,
            draftProbs: draftProbs,
            generator: &generator
          )
          emitted.append(corrected)
          return SpeculativeVerificationResult(
            emittedTokens: emitted,
            acceptedDraftCount: accepted
          )
        }
      } else {
        // ドラフト確率分布を持たないドラフター（N-gram 等）ではターゲット分布から直接サンプルして照合する
        let sampled = sampleFromDistribution(targetProbs, generator: &generator)
        emitted.append(sampled)
        if sampled == draftToken {
          accepted += 1
        } else {
          return SpeculativeVerificationResult(
            emittedTokens: emitted,
            acceptedDraftCount: accepted
          )
        }
      }
    }

    let bonusStart = k * vocabSize
    let bonusSlice = Array(targetLogits[bonusStart..<(bonusStart + vocabSize)])
    let bonusProbs = try TokenSampler.filteredDistribution(
      logits: bonusSlice,
      parameters: parameters
    )
    emitted.append(sampleFromDistribution(bonusProbs, generator: &generator))
    return SpeculativeVerificationResult(emittedTokens: emitted, acceptedDraftCount: accepted)
  }

  // GPU 2 段階 Top-K 結果（上位 K 件のみ）を使った O(K) 疎 Leviathan 棄却サンプリング。
  // 全語彙（248,320）の配列確保や PCIe 転送を一切行わず、id 昇順走査により密分布版 verify と数学的・決定論的に一致する。
  public static func verifySparse(
    draftSteps: [DraftStep],
    targetTopK: [TopKRowResult],
    parameters: SamplingParameters,
    generator: inout SeededGenerator
  ) throws -> SpeculativeVerificationResult {
    try parameters.validate()
    let k = draftSteps.count
    guard targetTopK.count == k + 1 else {
      throw ModelError.invalidInputShape(
        component: "SpeculativeVerifier.verifySparse",
        expected: "\(k + 1) TopKRowResult rows",
        actual: "\(targetTopK.count) rows"
      )
    }

    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    if isGreedy {
      let targetTokenIds = targetTopK.map { $0.tokenIds[0] }
      return verifyGreedyTokenIds(draftSteps: draftSteps, targetTokenIds: targetTokenIds)
    }

    var emitted: [Int] = []
    emitted.reserveCapacity(k + 1)
    var accepted = 0

    for i in 0..<k {
      let targetSparse = try TokenSampler.filteredSparseDistribution(
        topKResult: targetTopK[i],
        parameters: parameters
      )
      let draftToken = draftSteps[i].tokenId

      if let draftSparse = draftSteps[i].sparseDraftProbabilities {
        let p = sparseLookup(targetSparse, tokenId: draftToken)
        let q = sparseLookup(draftSparse, tokenId: draftToken)
        let acceptProb: Float = q > 0 ? min(1.0, p / q) : (p > 0 ? 1.0 : 0.0)
        if generator.nextUnitFloat() < acceptProb {
          emitted.append(draftToken)
          accepted += 1
        } else {
          let corrected = sampleSparseResidual(
            targetSparse: targetSparse,
            draftSparse: draftSparse,
            generator: &generator
          )
          emitted.append(corrected)
          return SpeculativeVerificationResult(
            emittedTokens: emitted,
            acceptedDraftCount: accepted
          )
        }
      } else {
        let sampled = sampleFromSparseDistribution(targetSparse, generator: &generator)
        emitted.append(sampled)
        if sampled == draftToken {
          accepted += 1
        } else {
          return SpeculativeVerificationResult(
            emittedTokens: emitted,
            acceptedDraftCount: accepted
          )
        }
      }
    }

    let bonusSparse = try TokenSampler.filteredSparseDistribution(
      topKResult: targetTopK[k],
      parameters: parameters
    )
    emitted.append(sampleFromSparseDistribution(bonusSparse, generator: &generator))
    return SpeculativeVerificationResult(emittedTokens: emitted, acceptedDraftCount: accepted)
  }

  private static func sparseLookup(_ dist: [(id: Int, prob: Float)], tokenId: Int) -> Float {
    for item in dist where item.id == tokenId {
      return item.prob
    }
    return 0
  }

  private static func sampleSparseResidual(
    targetSparse: [(id: Int, prob: Float)],
    draftSparse: [(id: Int, prob: Float)],
    generator: inout SeededGenerator
  ) -> Int {
    // supp(max(0, p - q)) は必ず supp(p) の部分集合となるため、targetSparse のみ走査すれば厳密。
    var residual: [(id: Int, prob: Float)] = []
    residual.reserveCapacity(targetSparse.count)
    var sum: Float = 0
    for item in targetSparse {
      let q = sparseLookup(draftSparse, tokenId: item.id)
      let diff = item.prob - q
      if diff > 0 {
        residual.append((id: item.id, prob: diff))
        sum += diff
      }
    }
    guard sum > 0 else {
      return sampleFromSparseDistribution(targetSparse, generator: &generator)
    }
    let invSum = 1.0 / sum
    for i in 0..<residual.count {
      residual[i].prob *= invSum
    }
    return sampleFromSparseDistribution(residual, generator: &generator)
  }

  private static func sampleFromSparseDistribution(
    _ dist: [(id: Int, prob: Float)],
    generator: inout SeededGenerator
  ) -> Int {
    // 密分布版 sampleFromDistribution と同じ tokenId 昇順で累積和を走査して完全一致を保つ。
    let sorted = dist.sorted { $0.id < $1.id }
    let draw = generator.nextUnitFloat()
    var running: Float = 0
    var lastNonZero = sorted.first?.id ?? 0
    for item in sorted where item.prob > 0 {
      lastNonZero = item.id
      running += item.prob
      if draw < running {
        return item.id
      }
    }
    return lastNonZero
  }

  internal static func verifyGreedyTokenIds(
    draftSteps: [DraftStep],
    targetTokenIds: [Int]
  ) -> SpeculativeVerificationResult {
    let k = draftSteps.count
    var emitted: [Int] = []
    emitted.reserveCapacity(k + 1)
    var accepted = 0
    for i in 0..<k {
      let targetToken = targetTokenIds[i]
      emitted.append(targetToken)
      if targetToken == draftSteps[i].tokenId {
        accepted += 1
      } else {
        return SpeculativeVerificationResult(
          emittedTokens: emitted,
          acceptedDraftCount: accepted
        )
      }
    }
    emitted.append(targetTokenIds[k])
    return SpeculativeVerificationResult(
      emittedTokens: emitted,
      acceptedDraftCount: accepted
    )
  }

  private static func sampleResidual(
    targetProbs: [Float],
    draftProbs: [Float],
    generator: inout SeededGenerator
  ) -> Int {
    var residual = [Float](repeating: 0, count: targetProbs.count)
    var sum: Float = 0
    for i in 0..<targetProbs.count {
      let diff = targetProbs[i] - draftProbs[i]
      if diff > 0 {
        residual[i] = diff
        sum += diff
      }
    }
    guard sum > 0 else {
      return sampleFromDistribution(targetProbs, generator: &generator)
    }
    let invSum = 1.0 / sum
    for i in 0..<residual.count {
      residual[i] *= invSum
    }
    return sampleFromDistribution(residual, generator: &generator)
  }

  private static func sampleFromDistribution(
    _ probs: [Float],
    generator: inout SeededGenerator
  ) -> Int {
    let draw = generator.nextUnitFloat()
    var running: Float = 0
    var lastNonZero = 0
    for i in 0..<probs.count where probs[i] > 0 {
      lastNonZero = i
      running += probs[i]
      if draw < running {
        return i
      }
    }
    return lastNonZero
  }
}
public protocol SpeculativeDrafter: Sendable {
  var name: String { get }

  mutating func reset()

  mutating func warmUp(
    promptTokens: [Int],
    promptHyperHidden: [Float],
    model: Qwen4Model
  ) throws

  mutating func propose(
    currentToken: Int,
    currentHyperHidden: [Float],
    historyTokens: [Int],
    count: Int,
    parameters: SamplingParameters,
    generator: inout SeededGenerator,
    model: Qwen4Model
  ) throws -> [DraftStep]

  mutating func commitAccepted(
    acceptedCount: Int,
    draftedCount: Int,
    finalAcceptedHidden: [Float]?,
    finalAcceptedToken: Int?,
    model: Qwen4Model
  ) throws
}
public struct Qwen4MTPDrafter: SpeculativeDrafter {
  public let name: String = "Qwen4MTP"
  private let mtp: Qwen4MTPModule
  private var cache: Qwen4MTPCache?
  private var committedCacheLength: Int = 0

  public init(
    mtp: Qwen4MTPModule,
    backend: (any ComputeBackend)? = nil,
    kvPrecision: KVStoragePrecision = .float32
  ) {
    self.mtp = mtp
    self.cache = mtp.makeCache(backend: backend, kvPrecision: kvPrecision)
  }

  public mutating func reset() {
    cache?.reset()
    committedCacheLength = 0
  }

  public mutating func warmUp(
    promptTokens: [Int],
    promptHyperHidden: [Float],
    model: Qwen4Model
  ) throws {
    // プロンプト長 P >= 2 の場合、(h_0..h_{P-2}, tok_1..tok_{P-1}) を MTP KV キャッシュへ事前充填する。
    let p = promptTokens.count
    guard p >= 2 else { return }
    let hcWidth = model.config.hyperConnectionWidth
    let prefixHidden = Array(promptHyperHidden[0..<((p - 1) * hcWidth)])
    let nextIds = Array(promptTokens[1..<p])
    _ = try mtp.forward(
      hyperHiddenStates: prefixHidden,
      nextTokenIds: nextIds,
      embedTokens: model.embedTokens,
      lmHead: model.lmHead,
      cache: &cache,
      backend: model.outputBackend,
      embedBackend: model.backend,
      skipLogits: true,
      captureFinalHyperHidden: false
    )
    committedCacheLength = cache?.processedTokens ?? 0
  }

  public mutating func propose(
    currentToken: Int,
    currentHyperHidden: [Float],
    historyTokens: [Int],
    count: Int,
    parameters: SamplingParameters,
    generator: inout SeededGenerator,
    model: Qwen4Model
  ) throws -> [DraftStep] {
    guard count > 0 else { return [] }
    committedCacheLength = cache?.processedTokens ?? 0

    var steps: [DraftStep] = []
    steps.reserveCapacity(count)

    var token = currentToken
    var hidden = currentHyperHidden
    let needProbs = !(parameters.temperature == 0 || parameters.topK == 1)

    for stepIdx in 0..<count {
      let out = try mtp.forward(
        hyperHiddenStates: hidden,
        nextTokenIds: [token],
        embedTokens: model.embedTokens,
        lmHead: model.mtpDraftLMHead ?? model.lmHead,
        cache: &cache,
        backend: model.outputBackend,
        embedBackend: model.backend,
        skipLogits: false,
        captureFinalHyperHidden: stepIdx + 1 < count
      )
      let nextTok = try TokenSampler.sample(
        logits: out.logits,
        parameters: parameters,
        generator: &generator
      )
      let probs: [Float]? =
        needProbs
        ? try TokenSampler.filteredDistribution(logits: out.logits, parameters: parameters)
        : nil
      steps.append(DraftStep(tokenId: nextTok, draftProbabilities: probs))
      token = nextTok
      hidden = out.finalHyperHidden
    }
    return steps
  }

  public mutating func commitAccepted(
    acceptedCount: Int,
    draftedCount: Int,
    finalAcceptedHidden: [Float]?,
    finalAcceptedToken: Int?,
    model: Qwen4Model
  ) throws {
    // 受理されたドラフト分の MTP KV エントリを残し、棄却分を切り詰める。
    let keep = min(cache?.processedTokens ?? 0, committedCacheLength + acceptedCount + 1)
    try cache?.truncate(to: keep)
    // 全ドラフト受理時は最後の受理ドラフト（draftedCount - 1 番目）を 1 ステップ補完し、
    // mtpCache.processedTokens == mainCache.processedTokens - 1 の位置整合を保つ。
    if acceptedCount == draftedCount, draftedCount > 0,
      let hidden = finalAcceptedHidden,
      let token = finalAcceptedToken
    {
      _ = try mtp.forward(
        hyperHiddenStates: hidden,
        nextTokenIds: [token],
        embedTokens: model.embedTokens,
        lmHead: model.lmHead,
        cache: &cache,
        backend: model.outputBackend,
        embedBackend: model.backend,
        skipLogits: true,
        captureFinalHyperHidden: false
      )
    }
    committedCacheLength = cache?.processedTokens ?? 0
  }

  // MARK: - GPU 常駐高速経路（finalHyper のホスト往復と全語彙ロジット転送をゼロ化）

  internal mutating func warmUpDevice(
    promptTokens: [Int],
    promptHyperHiddenView: TensorView,
    model: Qwen4Model
  ) throws {
    let p = promptTokens.count
    guard p >= 2 else { return }
    let hcWidth = model.config.hyperConnectionWidth
    let prefixView = try TensorView(
      buffer: promptHyperHiddenView.buffer,
      shape: try TensorShape([p - 1, hcWidth]),
      dtype: .float32,
      byteOffset: promptHyperHiddenView.byteOffset
    )
    let nextIds = Array(promptTokens[1..<p])
    _ = try mtp.forwardDevice(
      hyperHiddenView: prefixView,
      nextTokenIds: nextIds,
      embedTokens: model.embedTokens,
      lmHead: model.lmHead,
      cache: &cache,
      backend: model.outputBackend,
      embedBackend: model.backend,
      skipLogits: true,
      greedyArgmax: false,
      captureFinalHyperHidden: false
    )
    committedCacheLength = cache?.processedTokens ?? 0
  }

  // 長文チャンク Prefill 時に、各チャンクの hidden 状態と対応する次トークン列で
  // MTP KV キャッシュを逐次ウォームアップする（O(1) ピーク VRAM 維持用）。
  internal mutating func warmUpChunkDevice(
    chunkHiddenView: TensorView,
    nextTokenIds: [Int],
    model: Qwen4Model
  ) throws {
    guard !nextTokenIds.isEmpty else { return }
    _ = try mtp.forwardDevice(
      hyperHiddenView: chunkHiddenView,
      nextTokenIds: nextTokenIds,
      embedTokens: model.embedTokens,
      lmHead: model.lmHead,
      cache: &cache,
      backend: model.outputBackend,
      embedBackend: model.backend,
      skipLogits: true,
      greedyArgmax: false,
      captureFinalHyperHidden: false
    )
    committedCacheLength = cache?.processedTokens ?? 0
  }

  internal mutating func proposeDevice(
    currentToken: Int,
    currentHyperHiddenView: TensorView,
    count: Int,
    parameters: SamplingParameters,
    generator: inout SeededGenerator,
    penaltyTokenCounts: [Int: Int] = [:],
    minimumContinueConfidence: Float? = nil,
    model: Qwen4Model
  ) throws -> [DraftStep] {
    guard count > 0 else { return [] }
    committedCacheLength = cache?.processedTokens ?? 0

    var steps: [DraftStep] = []
    steps.reserveCapacity(count)

    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    let continueThreshold: Float? =
      if let c = minimumContinueConfidence, c > 0 { c } else { nil }
    let penaltyCfg = parameters.logitPenaltyConfig
    var runningCounts = penaltyCfg.isActive ? penaltyTokenCounts : [:]
    var token = currentToken
    var curView = currentHyperHiddenView
    var ownedView: TensorView? = nil
    defer {
      if let v = ownedView {
        model.outputBackend.release(v.buffer)
      }
    }

    for stepIdx in 0..<count {
      let hasNextDraft = (stepIdx + 1 < count)
      let wantGreedyConf = isGreedy && hasNextDraft && continueThreshold != nil
      let out = try mtp.forwardDevice(
        hyperHiddenView: curView,
        nextTokenIds: [token],
        embedTokens: model.embedTokens,
        lmHead: model.mtpDraftLMHead ?? model.lmHead,
        cache: &cache,
        backend: model.outputBackend,
        embedBackend: model.backend,
        skipLogits: false,
        greedyArgmax: isGreedy,
        extractGreedyConfidence: wantGreedyConf,
        topKRequest: isGreedy ? nil : parameters,
        penaltyConfig: penaltyCfg.isActive ? penaltyCfg : nil,
        penaltyTokenCounts: runningCounts,
        captureFinalHyperHidden: hasNextDraft
      )
      if let old = ownedView {
        model.outputBackend.release(old.buffer)
        ownedView = nil
      }
      if let nextView = out.finalHyperView {
        ownedView = nextView
        curView = nextView
      }

      let nextTok: Int
      let denseProbs: [Float]?
      let sparseProbs: [(id: Int, prob: Float)]?
      var stepTop1Confidence: Float? = nil
      if isGreedy {
        nextTok = out.greedyTokenIds[0]
        denseProbs = nil
        sparseProbs = nil
        if let topK = out.topKResults.first, !topK.logits.isEmpty, topK.sumExp > 0 {
          stepTop1Confidence = min(1.0, expf(topK.logits[0] - topK.maxScaled) / topK.sumExp)
        }
      } else if let topK = out.topKResults.first {
        nextTok = try TokenSampler.sample(
          topKResult: topK,
          parameters: parameters,
          generator: &generator
        )
        denseProbs = nil
        sparseProbs = try TokenSampler.filteredSparseDistribution(
          topKResult: topK,
          parameters: parameters
        )
        if !topK.logits.isEmpty, topK.sumExp > 0 {
          let invTemp: Float = parameters.temperature > 0 ? (1.0 / parameters.temperature) : 1.0
          stepTop1Confidence = min(
            1.0, expf(topK.logits[0] * invTemp - topK.maxScaled) / topK.sumExp)
        }
      } else {
        nextTok = try TokenSampler.sample(
          logits: out.logits,
          parameters: parameters,
          generator: &generator
        )
        let probs = try TokenSampler.filteredDistribution(
          logits: out.logits, parameters: parameters)
        denseProbs = probs
        sparseProbs = nil
        stepTop1Confidence = probs.max()
      }
      steps.append(
        DraftStep(
          tokenId: nextTok,
          draftProbabilities: denseProbs,
          sparseDraftProbabilities: sparseProbs
        )
      )
      if hasNextDraft,
        let threshold = continueThreshold,
        let conf = stepTop1Confidence,
        conf < threshold
      {
        break
      }
      if penaltyCfg.isActive {
        runningCounts[nextTok, default: 0] += 1
      }
      token = nextTok
    }
    return steps
  }

  internal mutating func commitAcceptedDevice(
    acceptedCount: Int,
    draftedCount: Int,
    finalAcceptedHiddenView: TensorView?,
    finalAcceptedToken: Int?,
    model: Qwen4Model
  ) throws {
    let keep = min(cache?.processedTokens ?? 0, committedCacheLength + acceptedCount + 1)
    try cache?.truncate(to: keep)
    if acceptedCount == draftedCount, draftedCount > 0,
      let hiddenView = finalAcceptedHiddenView,
      let token = finalAcceptedToken
    {
      _ = try mtp.forwardDevice(
        hyperHiddenView: hiddenView,
        nextTokenIds: [token],
        embedTokens: model.embedTokens,
        lmHead: model.lmHead,
        cache: &cache,
        backend: model.outputBackend,
        embedBackend: model.backend,
        skipLogits: true,
        greedyArgmax: false,
        captureFinalHyperHidden: false
      )
    }
    committedCacheLength = cache?.processedTokens ?? 0
  }
}
public struct NGramPromptDrafter: SpeculativeDrafter {
  public let name: String = "NGramPromptFallback"
  public let maxNGram: Int

  public init(maxNGram: Int = 3) {
    self.maxNGram = max(1, maxNGram)
  }

  public mutating func reset() {}

  public mutating func warmUp(
    promptTokens: [Int],
    promptHyperHidden: [Float],
    model: Qwen4Model
  ) throws {}

  public mutating func propose(
    currentToken: Int,
    currentHyperHidden: [Float],
    historyTokens: [Int],
    count: Int,
    parameters: SamplingParameters,
    generator: inout SeededGenerator,
    model: Qwen4Model
  ) throws -> [DraftStep] {
    guard count > 0, !historyTokens.isEmpty else { return [] }
    let full = historyTokens
    let len = full.count

    for n in stride(from: min(maxNGram, len - 1), through: 1, by: -1) {
      let suffixStart = len - n
      // 直近一致を優先して後方から探索する
      var matchStart = suffixStart - 1
      while matchStart >= 0 {
        var matched = true
        for offset in 0..<n {
          if full[matchStart + offset] != full[suffixStart + offset] {
            matched = false
            break
          }
        }
        if matched && matchStart + n < len {
          var steps: [DraftStep] = []
          steps.reserveCapacity(count)
          let available = min(count, len - (matchStart + n))
          for offset in 0..<available {
            steps.append(DraftStep(tokenId: full[matchStart + n + offset]))
          }
          if !steps.isEmpty {
            return steps
          }
        }
        matchStart -= 1
      }
    }
    return []
  }

  public mutating func commitAccepted(
    acceptedCount: Int,
    draftedCount: Int,
    finalAcceptedHidden: [Float]?,
    finalAcceptedToken: Int?,
    model: Qwen4Model
  ) throws {}
}
public struct SpeculativePrefillResult: Sendable {
  public let firstToken: Int
  public let capturedCheckpoints: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot)]

  public init(
    firstToken: Int,
    capturedCheckpoints: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot)]
  ) {
    self.firstToken = firstToken
    self.capturedCheckpoints = capturedCheckpoints
  }
}
public struct SpeculativeStepMetrics: Sendable {
  public let draftedCount: Int
  public let acceptedCount: Int
  public let emittedCount: Int
  public let processedTokensAdded: [Int]
  public let stoppedEarly: Bool

  public init(
    draftedCount: Int,
    acceptedCount: Int,
    emittedCount: Int,
    processedTokensAdded: [Int],
    stoppedEarly: Bool
  ) {
    self.draftedCount = draftedCount
    self.acceptedCount = acceptedCount
    self.emittedCount = emittedCount
    self.processedTokensAdded = processedTokensAdded
    self.stoppedEarly = stoppedEarly
  }
}
public final class Qwen4SpeculativeSession: @unchecked Sendable {
  private let model: Qwen4Model
  private var drafter: Qwen4MTPDrafter
  private var adaptiveController: AdaptiveDraftController
  private var currentHyperView: TensorView?
  private var currentToken: Int = 0
  private var isFullContextSynced: Bool = false
  private var trackedTokens: [Int] = []
  private var generatedTokenCounts: [Int: Int] = [:]

  public init?(
    model: Qwen4Model,
    kvPrecision: KVStoragePrecision = .float32,
    wakeupTokenIds: Set<Int> = []
  ) {
    guard let mtp = model.mtp else { return nil }
    self.model = model
    self.drafter = Qwen4MTPDrafter(
      mtp: mtp,
      backend: model.outputBackend,
      kvPrecision: kvPrecision
    )
    self.adaptiveController = AdaptiveDraftController(wakeupTokenIds: wakeupTokenIds)
  }

  deinit {
    if let v = currentHyperView {
      model.outputBackend.release(v.buffer)
    }
  }

  public func invalidate() {
    drafter.reset()
    adaptiveController.reset()
    if let v = currentHyperView {
      model.outputBackend.release(v.buffer)
      currentHyperView = nil
    }
    isFullContextSynced = false
    trackedTokens.removeAll(keepingCapacity: false)
    generatedTokenCounts.removeAll(keepingCapacity: false)
  }

  public func beginRequest(
    promptTokens: [Int],
    reusedTokens: Int,
    cache: inout Qwen4Cache?,
    checkpointAtAbsoluteTokenCounts: [Int] = [],
    pinnedBoundary: Int? = nil,
    deferCheckpointMaterialization: Bool = false,
    parameters: SamplingParameters,
    generator: inout SeededGenerator,
    prefillChunkSize: Int? = nil,
    embeddingInjections: [VisionEmbeddingInjection] = [],
    cancellationToken: InferenceCancellationToken? = nil
  ) throws -> SpeculativePrefillResult {
    try cancellationToken?.throwIfCancelled()
    try parameters.validate()
    guard reusedTokens >= 0 && reusedTokens < promptTokens.count else {
      throw ModelError.invalidInputShape(
        component: "Qwen4SpeculativeSession.beginRequest",
        expected: "0 <= reusedTokens < promptTokens.count",
        actual: "reusedTokens=\(reusedTokens), promptTokens=\(promptTokens.count)"
      )
    }
    let suffixTokens = Array(promptTokens[reusedTokens...])
    let hcWidth = model.config.hyperConnectionWidth
    let isGreedy = parameters.temperature == 0 || parameters.topK == 1

    return try model.withInferenceScope {
      // ライブキャッシュ完全一致（Turn N -> Turn N+1 の通常マルチターン）時は、
      // 前ターン末尾の 1 行隠れ状態と新サフィックス先頭トークンを MTP へ接続して全履歴 KV を引き継ぐ。
      let canReuseLiveMTP =
        embeddingInjections.isEmpty
        && isFullContextSynced
        && reusedTokens > 0
        && reusedTokens == trackedTokens.count
        && promptTokens.starts(with: trackedTokens)
        && currentHyperView != nil

      if canReuseLiveMTP, let prevHyper = currentHyperView {
        currentHyperView = nil
        defer { model.outputBackend.release(prevHyper.buffer) }
        try drafter.warmUpChunkDevice(
          chunkHiddenView: prevHyper,
          nextTokenIds: [suffixTokens[0]],
          model: model
        )
      } else {
        invalidate()
        // Vision Turn 1（reusedTokens == 0）でも全 40 層通過後の finalHyperHiddenView で
        // MTP KV を全域ウォームアップするため、続くテキスト追質問（Turn 2+）でライブ MTP KV を引き継げる。
        isFullContextSynced = (reusedTokens == 0)
      }

      let resolvedChunk = prefillChunkSize ?? model.recommendedPrefillChunkSize
      let baseProcessed = cache?.processedTokens ?? 0
      let totalEnd = baseProcessed + suffixTokens.count
      let targets = Array(
        Set(
          checkpointAtAbsoluteTokenCounts.filter {
            $0 > baseProcessed && $0 <= totalEnd
          }
        )
      ).sorted()

      let chunkLimit = (cache != nil && resolvedChunk > 0) ? resolvedChunk : suffixTokens.count
      var offset = 0
      var targetIdx = 0
      var captured: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot)] = []
      var lastOut: Qwen4Model.ForwardDetailedDeviceOutput? = nil

      while offset < suffixTokens.count {
        try cancellationToken?.throwIfCancelled()
        var end = min(offset + chunkLimit, suffixTokens.count)
        var captureAfterChunk = false
        if targetIdx < targets.count {
          let targetLocal = targets[targetIdx] - baseProcessed
          if targetLocal <= end {
            end = targetLocal
            captureAfterChunk = true
            targetIdx += 1
          }
        }
        let isLast = (end == suffixTokens.count)
        let chunkLen = end - offset
        let chunkInjections: [VisionEmbeddingInjection] = embeddingInjections.compactMap { inj in
          let injEnd = inj.startIndex + inj.tokenCount
          guard injEnd > offset && inj.startIndex < end else { return nil }
          return VisionEmbeddingInjection(
            startIndex: inj.startIndex - offset,
            tokenCount: inj.tokenCount,
            embeddings: inj.embeddings
          )
        }

        let chunkOut = try model.forwardDetailedInternal(
          inputIds: Array(suffixTokens[offset..<end]),
          cache: &cache,
          captureFinalHyperHidden: true,
          keepHiddenOnDevice: true,
          captureStepSnapshots: false,
          lastTokenOnly: true,
          greedyArgmaxOnly: isLast && isGreedy,
          topKRequest: (isLast && !isGreedy) ? parameters : nil,
          skipOutputHead: !isLast,
          hasInFlightPreviousChunk: offset > 0,
          embeddingInjections: chunkInjections,
          cancellationToken: cancellationToken
        )
        guard let chunkHiddenView = chunkOut.finalHyperHiddenView else {
          throw ModelError.invalidCacheState(
            "Missing finalHyperHiddenView from speculative prefill.")
        }
        if captureAfterChunk, cache != nil {
          let absPos = baseProcessed + end
          try cache!.captureDeferredCheckpoint(
            tokenCount: absPos,
            isPinned: pinnedBoundary == absPos
          )
        }

        if !isLast {
          do {
            defer { model.outputBackend.release(chunkHiddenView.buffer) }
            try drafter.warmUpChunkDevice(
              chunkHiddenView: chunkHiddenView,
              nextTokenIds: Array(suffixTokens[(offset + 1)...end]),
              model: model
            )
          }
          try model.outputBackend.kickPendingWork()
        } else {
          do {
            defer { model.outputBackend.release(chunkHiddenView.buffer) }
            if chunkLen >= 2 {
              let prefixView = try TensorView(
                buffer: chunkHiddenView.buffer,
                shape: try TensorShape([chunkLen - 1, hcWidth]),
                dtype: .float32,
                byteOffset: chunkHiddenView.byteOffset
              )
              try drafter.warmUpChunkDevice(
                chunkHiddenView: prefixView,
                nextTokenIds: Array(suffixTokens[(offset + 1)..<end]),
                model: model
              )
            }
            let lastRowShape = try TensorShape([1, hcWidth])
            let lastRowSrc = try TensorView(
              buffer: chunkHiddenView.buffer,
              shape: lastRowShape,
              dtype: .float32,
              byteOffset: chunkHiddenView.byteOffset + (chunkLen - 1) * hcWidth * 4
            )
            let savedLast = try model.outputBackend.allocateTensor(shape: lastRowShape)
            try model.outputBackend.copyTensorSlice(
              srcK: lastRowSrc,
              srcV: nil,
              dstK: savedLast.buffer,
              dstV: nil,
              dstElementOffset: 0
            )
            if let old = currentHyperView {
              model.outputBackend.release(old.buffer)
            }
            currentHyperView = savedLast
          }
          lastOut = chunkOut
        }
        offset = end
      }

      guard let prefillOut = lastOut else {
        throw ModelError.invalidCacheState("Speculative prefill did not produce output.")
      }
      let firstToken: Int
      if isGreedy {
        firstToken = prefillOut.greedyTokenIds[0]
      } else if let topK = prefillOut.topKResults.first {
        firstToken = try TokenSampler.sample(
          topKResult: topK,
          parameters: parameters,
          generator: &generator
        )
      } else {
        firstToken = try TokenSampler.sample(
          logits: prefillOut.logits,
          parameters: parameters,
          generator: &generator
        )
      }

      if !deferCheckpointMaterialization, cache != nil, cache!.hasDeferredCheckpoints {
        let materialized = try cache!.materializeDeferredCheckpoints()
        for item in materialized {
          captured.append((tokenCount: item.tokenCount, snapshot: item.snapshot))
        }
      }

      currentToken = firstToken
      adaptiveController.reset()
      generatedTokenCounts.removeAll(keepingCapacity: true)
      if parameters.logitPenaltyConfig.isActive {
        generatedTokenCounts[firstToken, default: 0] += 1
      }
      trackedTokens = isFullContextSynced ? promptTokens : []
      return SpeculativePrefillResult(
        firstToken: firstToken,
        capturedCheckpoints: captured
      )
    }
  }

  public func step(
    cache: inout Qwen4Cache?,
    draftTokens: Int,
    maxAdditionalTokens: Int,
    parameters: SamplingParameters,
    adaptiveDraft: Bool = false,
    minimumContinueConfidence: Float = 0.35,
    generator: inout SeededGenerator,
    draftGenerator: inout SeededGenerator,
    onEmittedToken: (Int) throws -> Bool
  ) throws -> SpeculativeStepMetrics {
    guard let curHyper = currentHyperView else {
      throw ModelError.invalidCacheState("Speculative session has no active hidden state.")
    }
    let hcWidth = model.config.hyperConnectionWidth
    let vocabSize = model.config.vocabSize
    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    let maxAllowedDraft = min(max(0, draftTokens), max(0, maxAdditionalTokens - 1))
    let draftCount =
      adaptiveDraft
      ? adaptiveController.selectDraftCount(
        maxDraftTokens: maxAllowedDraft,
        currentToken: currentToken
      )
      : maxAllowedDraft

    return try model.withInferenceScope {
      do {
        let penaltyCfg = parameters.logitPenaltyConfig
        let draftSteps: [DraftStep]
        if draftCount > 0 {
          draftSteps = try drafter.proposeDevice(
            currentToken: currentToken,
            currentHyperHiddenView: curHyper,
            count: draftCount,
            parameters: parameters,
            generator: &draftGenerator,
            penaltyTokenCounts: generatedTokenCounts,
            minimumContinueConfidence: adaptiveDraft ? minimumContinueConfidence : nil,
            model: model
          )
        } else {
          draftSteps = []
        }

        let k = draftSteps.count
        var syncedZeroDraftBeforeTarget = false
        if k == 0 && isFullContextSynced {
          // K = 0（低受諾時の単発 Decode 高速経路）では、GPU 0 が前半層を実行する前に
          // GPU 1 上で 1 トークンの MTP KV 同期（lm_head スキップ・~0.35 ms）を先行投入して完全に隠蔽する。
          try drafter.warmUpChunkDevice(
            chunkHiddenView: curHyper,
            nextTokenIds: [currentToken],
            model: model
          )
          if (model.backend as AnyObject) !== (model.outputBackend as AnyObject) {
            try model.outputBackend.kickPendingWork()
          }
          syncedZeroDraftBeforeTarget = true
        }

        var verifyBatch: [Int] = []
        verifyBatch.reserveCapacity(k + 1)
        verifyBatch.append(currentToken)
        for step in draftSteps {
          verifyBatch.append(step.tokenId)
        }

        let baseProcessed = cache?.processedTokens ?? 0
        let verifyOut = try model.forwardDetailedInternal(
          inputIds: verifyBatch,
          cache: &cache,
          captureFinalHyperHidden: true,
          keepHiddenOnDevice: true,
          captureStepSnapshots: k > 0,
          lastTokenOnly: false,
          greedyArgmaxOnly: isGreedy,
          topKRequest: isGreedy ? nil : parameters,
          penaltyConfig: penaltyCfg.isActive ? penaltyCfg : nil,
          penaltyTokenCounts: generatedTokenCounts,
          penaltyRowAddedTokens: draftSteps.map(\.tokenId)
        )
        guard let batchHyperView = verifyOut.finalHyperHiddenView else {
          throw ModelError.invalidCacheState("Missing finalHyperHiddenView from verification.")
        }
        defer { model.outputBackend.release(batchHyperView.buffer) }

        let verdict: SpeculativeVerificationResult
        if isGreedy {
          verdict = SpeculativeVerifier.verifyGreedyTokenIds(
            draftSteps: draftSteps,
            targetTokenIds: verifyOut.greedyTokenIds
          )
        } else if verifyOut.topKResults.count == k + 1,
          draftSteps.allSatisfy({ $0.sparseDraftProbabilities != nil })
        {
          verdict = try SpeculativeVerifier.verifySparse(
            draftSteps: draftSteps,
            targetTopK: verifyOut.topKResults,
            parameters: parameters,
            generator: &generator
          )
        } else {
          verdict = try SpeculativeVerifier.verify(
            draftSteps: draftSteps,
            targetLogits: verifyOut.logits,
            vocabSize: vocabSize,
            parameters: parameters,
            generator: &generator
          )
        }

        if adaptiveDraft && k > 0 {
          adaptiveController.recordOutcome(
            requestedCount: draftCount,
            draftedCount: k,
            acceptedCount: verdict.acceptedDraftCount
          )
        }

        var emittedCount = 0
        var stopIdx: Int? = nil
        for (idx, tok) in verdict.emittedTokens.enumerated() {
          emittedCount += 1
          if penaltyCfg.isActive {
            generatedTokenCounts[tok, default: 0] += 1
          }
          let keepGoing = try onEmittedToken(tok)
          if !keepGoing {
            stopIdx = idx
            break
          }
        }

        // 途中停止（stopIds / stopStrings / maxNewTokens / キャンセル）時は、
        // 実際に返却した位置（stopIdx）に合わせてキャッシュを巻き戻す。
        let keepIdx = stopIdx ?? verdict.acceptedDraftCount
        if k > 0 && keepIdx < k {
          try cache?.rollback(
            to: baseProcessed + keepIdx + 1,
            snapshot: verifyOut.stepSnapshots[keepIdx],
            snapshotIndex: keepIdx
          )
        }

        let rowShape = try TensorShape([1, hcWidth])
        let nextHyperSrc = try TensorView(
          buffer: batchHyperView.buffer,
          shape: rowShape,
          dtype: .float32,
          byteOffset: batchHyperView.byteOffset + keepIdx * hcWidth * 4
        )
        let savedNextHyper = try model.outputBackend.allocateTensor(shape: rowShape)
        try model.outputBackend.copyTensorSlice(
          srcK: nextHyperSrc,
          srcV: nil,
          dstK: savedNextHyper.buffer,
          dstV: nil,
          dstElementOffset: 0
        )

        if k == 0 {
          if isFullContextSynced && !syncedZeroDraftBeforeTarget {
            try drafter.warmUpChunkDevice(
              chunkHiddenView: curHyper,
              nextTokenIds: [currentToken],
              model: model
            )
          }
        } else {
          let bonusHiddenView: TensorView? =
            (keepIdx == k)
            ? try TensorView(
              buffer: batchHyperView.buffer,
              shape: rowShape,
              dtype: .float32,
              byteOffset: batchHyperView.byteOffset + (k - 1) * hcWidth * 4
            )
            : nil
          let bonusToken: Int? = (keepIdx == k) ? draftSteps[k - 1].tokenId : nil
          try drafter.commitAcceptedDevice(
            acceptedCount: keepIdx,
            draftedCount: k,
            finalAcceptedHiddenView: bonusHiddenView,
            finalAcceptedToken: bonusToken,
            model: model
          )
        }

        model.outputBackend.release(curHyper.buffer)
        currentHyperView = savedNextHyper

        let processedAdded = Array(verifyBatch[0...keepIdx])
        if isFullContextSynced {
          trackedTokens.append(contentsOf: processedAdded)
        }
        if stopIdx == nil {
          currentToken = verdict.emittedTokens[verdict.emittedTokens.count - 1]
        }

        return SpeculativeStepMetrics(
          draftedCount: k,
          acceptedCount: verdict.acceptedDraftCount,
          emittedCount: emittedCount,
          processedTokensAdded: processedAdded,
          stoppedEarly: stopIdx != nil
        )
      } catch {
        invalidate()
        throw error
      }
    }
  }
}
