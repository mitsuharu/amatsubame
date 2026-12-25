import AmatsubameBackend
import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

public struct SamplingParameters: Sendable, Equatable {
  public let temperature: Float
  public let topK: Int
  public let topP: Float
  public let minP: Float
  public let presencePenalty: Float
  public let frequencyPenalty: Float
  public let repetitionPenalty: Float
  public let seed: UInt64

  public static let greedy = SamplingParameters(
    temperature: 0.0,
    topK: 1,
    topP: 1.0,
    minP: 0.0,
    presencePenalty: 0.0,
    frequencyPenalty: 0.0,
    repetitionPenalty: 1.0,
    seed: 0
  )

  public init(
    temperature: Float = 0.0,
    topK: Int = 20,
    topP: Float = 0.95,
    minP: Float = 0.0,
    presencePenalty: Float = 0.0,
    frequencyPenalty: Float = 0.0,
    repetitionPenalty: Float = 1.0,
    seed: UInt64 = 42
  ) {
    self.temperature = temperature
    self.topK = topK
    self.topP = topP
    self.minP = minP
    self.presencePenalty = presencePenalty
    self.frequencyPenalty = frequencyPenalty
    self.repetitionPenalty = repetitionPenalty
    self.seed = seed
  }

  public var logitPenaltyConfig: LogitPenaltyConfig {
    LogitPenaltyConfig(
      presencePenalty: presencePenalty,
      frequencyPenalty: frequencyPenalty,
      repetitionPenalty: repetitionPenalty
    )
  }

  public func validate() throws {
    guard temperature >= 0 else {
      throw ModelError.invalidSamplingParameter("temperature must be >= 0.")
    }
    guard topK >= 0 else {
      throw ModelError.invalidSamplingParameter("topK must be >= 0.")
    }
    guard topP > 0 && topP <= 1.0 else {
      throw ModelError.invalidSamplingParameter("topP must be in (0, 1].")
    }
    guard minP >= 0 && minP <= 1.0 else {
      throw ModelError.invalidSamplingParameter("minP must be in [0, 1].")
    }
    guard presencePenalty.isFinite && presencePenalty >= -2.0 && presencePenalty <= 2.0 else {
      throw ModelError.invalidSamplingParameter("presencePenalty must be in [-2.0, 2.0].")
    }
    guard frequencyPenalty.isFinite && frequencyPenalty >= -2.0 && frequencyPenalty <= 2.0 else {
      throw ModelError.invalidSamplingParameter("frequencyPenalty must be in [-2.0, 2.0].")
    }
    guard
      repetitionPenalty.isFinite
        && repetitionPenalty >= 0.01
        && repetitionPenalty <= 100.0
    else {
      throw ModelError.invalidSamplingParameter(
        "repetitionPenalty must be in [0.01, 100.0]."
      )
    }
  }
}

// プラットフォーム非依存で再現性のある SplitMix64 擬似乱数生成器。
public struct SeededGenerator: RandomNumberGenerator, Sendable {
  private var state: UInt64

  public init(seed: UInt64) {
    self.state = seed
  }

  public mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }

  public mutating func nextUnitFloat() -> Float {
    // 上位 24 ビットを用いて [0, 1) の一様乱数を生成する。
    let mantissa = next() >> 40
    return Float(mantissa) / Float(1 << 24)
  }
}

public enum TokenSampler {
  // 出現済みトークン回数辞書に対して repetition / frequency / presence ペナルティをインプレース適用する。
  public static func applyPenalties(
    logits: inout [Float],
    tokenCounts: [Int: Int],
    parameters: SamplingParameters
  ) {
    let cfg = parameters.logitPenaltyConfig
    guard cfg.isActive, !tokenCounts.isEmpty else { return }
    let vocabSize = logits.count
    for (tok, count) in tokenCounts where count > 0 && tok >= 0 && tok < vocabSize {
      var z = logits[tok]
      if cfg.repetitionPenalty != 1.0 {
        z = (z > 0) ? (z / cfg.repetitionPenalty) : (z * cfg.repetitionPenalty)
      }
      z -= cfg.frequencyPenalty * Float(count) + cfg.presencePenalty
      logits[tok] = z
    }
  }

  // GPU applyLogitPenalties カーネル向けの疎ペア配列とバッチ行追加トークン列を構築する。
  // rowAddedTokens のみに出現する新規トークンも baseCount = 0 で含めることで、
  // MTP 検証バッチ全行（K + 1 行）を 1 ディスパッチで正確に補正できる。
  public static func buildPenaltyPairs(
    baseCounts: [Int: Int],
    rowAddedTokens: [Int] = [],
    vocabSize: Int
  ) -> (tokenIds: [UInt32], tokenCounts: [UInt32], rowAdded: [UInt32]) {
    var merged = baseCounts
    for tok in rowAddedTokens where tok >= 0 && tok < vocabSize {
      if merged[tok] == nil {
        merged[tok] = 0
      }
    }
    var ids: [UInt32] = []
    var counts: [UInt32] = []
    ids.reserveCapacity(merged.count)
    counts.reserveCapacity(merged.count)
    for (tok, cnt) in merged where tok >= 0 && tok < vocabSize {
      if cnt > 0 || rowAddedTokens.contains(tok) {
        ids.append(UInt32(tok))
        counts.append(UInt32(max(0, cnt)))
      }
    }
    let addedU32: [UInt32] = rowAddedTokens.map { tok in
      (tok >= 0 && tok < vocabSize) ? UInt32(tok) : UInt32.max
    }
    return (ids, counts, addedU32)
  }

  public static func sample(
    logits: [Float],
    parameters: SamplingParameters,
    generator: inout SeededGenerator
  ) throws -> Int {
    guard !logits.isEmpty else {
      throw ModelError.invalidSamplingParameter("logits must not be empty.")
    }
    try parameters.validate()

    // Temperature == 0 または topK == 1 は決定論的 Greedy（argmax）。
    if parameters.temperature == 0 || parameters.topK == 1 {
      return argmax(logits)
    }

    let candidates = filteredCandidates(logits: logits, parameters: parameters)
    return drawFromCandidates(candidates, generator: &generator)
  }

  // GPU 2 段階 Top-K + Safe-Softmax 結果から直接サンプリングする（全語彙転送・CPU ソートを完全回避）。
  public static func sample(
    topKResult: TopKRowResult,
    parameters: SamplingParameters,
    generator: inout SeededGenerator
  ) throws -> Int {
    guard !topKResult.tokenIds.isEmpty else {
      throw ModelError.invalidSamplingParameter("topKResult must not be empty.")
    }
    try parameters.validate()
    if parameters.temperature == 0 || parameters.topK == 1 {
      return topKResult.tokenIds[0]
    }
    let candidates = filteredCandidates(topKResult: topKResult, parameters: parameters)
    return drawFromCandidates(candidates, generator: &generator)
  }

  // topK == 0（topP / minP のみ有効）時に、GPU Top-K 抽出結果（例: K=128）だけで
  // フィルタ境界を完全に満たしているかを判定する。満たせば全語彙ダウンロードを省略できる。
  public static func coversFilterBounds(
    _ topKResult: TopKRowResult,
    parameters: SamplingParameters
  ) -> Bool {
    guard !topKResult.logits.isEmpty, topKResult.sumExp > 0 else { return false }
    if parameters.topK > 0 && parameters.topK <= topKResult.logits.count {
      return true
    }
    let invTemp: Float = 1.0 / parameters.temperature
    let invSum: Float = 1.0 / topKResult.sumExp
    let topProb = expf(topKResult.logits[0] * invTemp - topKResult.maxScaled) * invSum
    if parameters.minP > 0 {
      let lastProb =
        expf(topKResult.logits[topKResult.logits.count - 1] * invTemp - topKResult.maxScaled)
        * invSum
      if lastProb < topProb * parameters.minP {
        return true
      }
    }
    if parameters.topP < 1.0 {
      var cum: Float = 0
      for v in topKResult.logits {
        cum += expf(v * invTemp - topKResult.maxScaled) * invSum
        if cum >= parameters.topP {
          return true
        }
      }
    }
    return false
  }

  public static func argmax(_ logits: [Float]) -> Int {
    var bestIdx = 0
    var bestVal = logits[0]
    for i in 1..<logits.count where logits[i] > bestVal {
      bestVal = logits[i]
      bestIdx = i
    }
    return bestIdx
  }

  // 投機的デコードの棄却サンプリング（Leviathan et al.）向けに、
  // temperature / top-K / min-P / top-P フィルタ適用後の正規化確率分布を返す。
  public static func filteredDistribution(
    logits: [Float],
    parameters: SamplingParameters
  ) throws -> [Float] {
    guard !logits.isEmpty else {
      throw ModelError.invalidSamplingParameter("logits must not be empty.")
    }
    try parameters.validate()

    var dist = [Float](repeating: 0, count: logits.count)
    if parameters.temperature == 0 || parameters.topK == 1 {
      dist[argmax(logits)] = 1.0
      return dist
    }

    let candidates = filteredCandidates(logits: logits, parameters: parameters)
    let totalProb = candidates.reduce(Float(0)) { $0 + $1.prob }
    guard totalProb > 0 else {
      dist[argmax(logits)] = 1.0
      return dist
    }
    let invTotal = 1.0 / totalProb
    for item in candidates {
      dist[item.id] = item.prob * invTotal
    }
    return dist
  }

  // GPU Top-K 結果から正規化疎分布（id, prob）を返す（PR 12-2 の MTP 棄却サンプリング向け）。
  public static func filteredSparseDistribution(
    topKResult: TopKRowResult,
    parameters: SamplingParameters
  ) throws -> [(id: Int, prob: Float)] {
    guard !topKResult.tokenIds.isEmpty else {
      throw ModelError.invalidSamplingParameter("topKResult must not be empty.")
    }
    try parameters.validate()
    if parameters.temperature == 0 || parameters.topK == 1 {
      return [(id: topKResult.tokenIds[0], prob: 1.0)]
    }
    let candidates = filteredCandidates(topKResult: topKResult, parameters: parameters)
    let totalProb = candidates.reduce(Float(0)) { $0 + $1.prob }
    guard totalProb > 0 else {
      return [(id: topKResult.tokenIds[0], prob: 1.0)]
    }
    let invTotal = 1.0 / totalProb
    return candidates.map { (id: $0.id, prob: $0.prob * invTotal) }
  }

  private static func drawFromCandidates(
    _ candidates: [(id: Int, prob: Float)],
    generator: inout SeededGenerator
  ) -> Int {
    let totalProb = candidates.reduce(Float(0)) { $0 + $1.prob }
    let draw = generator.nextUnitFloat() * totalProb
    var running: Float = 0
    for item in candidates {
      running += item.prob
      if draw < running {
        return item.id
      }
    }
    return candidates[candidates.count - 1].id
  }

  private static func filteredCandidates(
    topKResult: TopKRowResult,
    parameters: SamplingParameters
  ) -> [(id: Int, prob: Float)] {
    let invTemp: Float = 1.0 / parameters.temperature
    let invSum: Float = topKResult.sumExp > 0 ? (1.0 / topKResult.sumExp) : 1.0
    let limit =
      (parameters.topK > 0 && parameters.topK < topKResult.tokenIds.count)
      ? parameters.topK : topKResult.tokenIds.count
    var candidates: [(id: Int, prob: Float)] = []
    candidates.reserveCapacity(limit)
    for i in 0..<limit {
      let p = expf(topKResult.logits[i] * invTemp - topKResult.maxScaled) * invSum
      candidates.append((id: topKResult.tokenIds[i], prob: p))
    }
    return applyMinPAndTopP(candidates, parameters: parameters)
  }

  private static func applyMinPAndTopP(
    _ initial: [(id: Int, prob: Float)],
    parameters: SamplingParameters
  ) -> [(id: Int, prob: Float)] {
    var candidates = initial
    if parameters.minP > 0, let topProb = candidates.first?.prob {
      let threshold = topProb * parameters.minP
      let filtered = candidates.filter { $0.prob >= threshold }
      if !filtered.isEmpty {
        candidates = filtered
      }
    }

    if parameters.topP < 1.0 {
      var kept: [(id: Int, prob: Float)] = []
      var cumulative: Float = 0
      for item in candidates {
        kept.append(item)
        cumulative += item.prob
        if cumulative >= parameters.topP {
          break
        }
      }
      if !kept.isEmpty {
        candidates = kept
      }
    }

    return candidates
  }

  private static func filteredCandidates(
    logits: [Float],
    parameters: SamplingParameters
  ) -> [(id: Int, prob: Float)] {
    let invTemp: Float = 1.0 / parameters.temperature
    let count = logits.count

    // Top-K が語彙数より小さい場合、全語彙 248,320 件の完全ソート O(V log V) を避け、
    // 1 パス走査＋サイズ K の部分選択 O(V * K / V log K) のみで上位 K 件を抽出する。
    if parameters.topK > 0 && parameters.topK < count {
      let k = parameters.topK
      var maxScaled = -Float.infinity
      var sumExp: Float = 0
      let needFullSumExp = (parameters.topP < 1.0)
      var topVals = [Float]()
      var topIds = [Int]()
      topVals.reserveCapacity(k)
      topIds.reserveCapacity(k)

      for i in 0..<count {
        let v = logits[i]
        if v.isNaN { continue }
        let s = v * invTemp
        if needFullSumExp {
          if s > maxScaled {
            sumExp = maxScaled.isInfinite ? 1.0 : (sumExp * expf(maxScaled - s) + 1.0)
            maxScaled = s
          } else {
            sumExp += expf(s - maxScaled)
          }
        } else if s > maxScaled {
          maxScaled = s
        }

        if topVals.count < k {
          topVals.append(v)
          topIds.append(i)
          var p = topVals.count - 1
          while p > 0
            && (topVals[p] > topVals[p - 1]
              || (topVals[p] == topVals[p - 1] && topIds[p] < topIds[p - 1]))
          {
            topVals.swapAt(p, p - 1)
            topIds.swapAt(p, p - 1)
            p -= 1
          }
        } else {
          let last = k - 1
          if v > topVals[last] || (v == topVals[last] && i < topIds[last]) {
            topVals[last] = v
            topIds[last] = i
            var p = last
            while p > 0
              && (topVals[p] > topVals[p - 1]
                || (topVals[p] == topVals[p - 1] && topIds[p] < topIds[p - 1]))
            {
              topVals.swapAt(p, p - 1)
              topIds.swapAt(p, p - 1)
              p -= 1
            }
          }
        }
      }
      if !needFullSumExp {
        sumExp = 1.0
      }
      let result = TopKRowResult(
        tokenIds: topIds, logits: topVals, maxScaled: maxScaled, sumExp: sumExp)
      return filteredCandidates(topKResult: result, parameters: parameters)
    }

    var maxLogit = -Float.infinity
    for v in logits where !v.isNaN && v > maxLogit {
      maxLogit = v
    }
    let maxScaled = maxLogit * invTemp

    // minP > 0 時は閾値未満の語彙をソート前に除外し、248,320 件の完全ソートを回避する。
    let minLogitCut: Float =
      parameters.minP > 0
      ? (maxLogit + parameters.temperature * logf(parameters.minP) - 1e-4)
      : -Float.infinity

    var sumExp: Float = 0
    var survivors: [(id: Int, expVal: Float)] = []
    survivors.reserveCapacity(parameters.minP > 0 ? 256 : count)
    for i in 0..<count {
      let v = logits[i]
      if v.isNaN { continue }
      let e = expf(v * invTemp - maxScaled)
      sumExp += e
      if v >= minLogitCut {
        survivors.append((id: i, expVal: e))
      }
    }
    if survivors.isEmpty {
      return [(id: argmax(logits), prob: 1.0)]
    }
    let invSum = 1.0 / sumExp
    var candidates = survivors.map { (id: $0.id, prob: $0.expVal * invSum) }
    candidates.sort { lhs, rhs in
      if lhs.prob != rhs.prob { return lhs.prob > rhs.prob }
      return lhs.id < rhs.id
    }
    return applyMinPAndTopP(candidates, parameters: parameters)
  }
}
