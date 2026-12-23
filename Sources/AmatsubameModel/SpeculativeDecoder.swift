import AmatsubameBackend
import AmatsubameCore
import Foundation

public struct SpeculativeConfig: Sendable, Equatable {
  public let draftTokens: Int

  public init(draftTokens: Int = 3) {
    self.draftTokens = draftTokens
  }

  public func validate() throws {
    guard draftTokens >= 1 && draftTokens <= 16 else {
      throw ModelError.invalidSamplingParameter(
        "Speculative draftTokens must be in 1...16, got \(draftTokens)."
      )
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

  public init(tokenId: Int, draftProbabilities: [Float]? = nil) {
    self.tokenId = tokenId
    self.draftProbabilities = draftProbabilities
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

// 投機的デコードの検証カーネル（Greedy 完全一致検証 + Leviathan et al. 棄却サンプリング）。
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

// 投機的デコードのドラフター抽象。
// Qwen4MTPDrafter（公式 mtp.* 層）や NGramPromptDrafter（重み不要フォールバック）を差し替えられる。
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

// Qwen4 公式 MTP モジュール（mtp.*）を用いて 2〜3 トークンを自己回帰的に先読みするドラフター。
public struct Qwen4MTPDrafter: SpeculativeDrafter {
  public let name: String = "Qwen4MTP"
  private let mtp: Qwen4MTPModule
  private var cache: Qwen4MTPCache?
  private var committedCacheLength: Int = 0

  public init(mtp: Qwen4MTPModule, backend: (any ComputeBackend)? = nil) {
    self.mtp = mtp
    self.cache = mtp.makeCache(backend: backend)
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
        lmHead: model.lmHead,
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
    model: Qwen4Model
  ) throws -> [DraftStep] {
    guard count > 0 else { return [] }
    committedCacheLength = cache?.processedTokens ?? 0

    var steps: [DraftStep] = []
    steps.reserveCapacity(count)

    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    var token = currentToken
    var curView = currentHyperHiddenView
    var ownedView: TensorView? = nil
    defer {
      if let v = ownedView {
        model.outputBackend.release(v.buffer)
      }
    }

    for stepIdx in 0..<count {
      let out = try mtp.forwardDevice(
        hyperHiddenView: curView,
        nextTokenIds: [token],
        embedTokens: model.embedTokens,
        lmHead: model.lmHead,
        cache: &cache,
        backend: model.outputBackend,
        embedBackend: model.backend,
        skipLogits: false,
        greedyArgmax: isGreedy,
        captureFinalHyperHidden: stepIdx + 1 < count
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
      let probs: [Float]?
      if isGreedy {
        nextTok = out.greedyTokenIds[0]
        probs = nil
      } else {
        nextTok = try TokenSampler.sample(
          logits: out.logits,
          parameters: parameters,
          generator: &generator
        )
        probs = try TokenSampler.filteredDistribution(logits: out.logits, parameters: parameters)
      }
      steps.append(DraftStep(tokenId: nextTok, draftProbabilities: probs))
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

// mtp.* 重みが省略されたチェックポイント向けの軽量 N-gram フォールバックドラフター。
// プロンプト・生成履歴内の最長一致サフィックスから次トークン列を O(N) で先読みする。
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
