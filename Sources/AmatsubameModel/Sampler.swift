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
  public let seed: UInt64

  public static let greedy = SamplingParameters(
    temperature: 0.0,
    topK: 1,
    topP: 1.0,
    minP: 0.0,
    seed: 0
  )

  public init(
    temperature: Float = 0.0,
    topK: Int = 20,
    topP: Float = 0.95,
    minP: Float = 0.0,
    seed: UInt64 = 42
  ) {
    self.temperature = temperature
    self.topK = topK
    self.topP = topP
    self.minP = minP
    self.seed = seed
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

  private static func filteredCandidates(
    logits: [Float],
    parameters: SamplingParameters
  ) -> [(id: Int, prob: Float)] {
    let invTemp: Float = 1.0 / parameters.temperature
    var maxScaled = -Float.infinity
    for v in logits {
      let s = v * invTemp
      if s > maxScaled { maxScaled = s }
    }

    var probs = [Float](repeating: 0, count: logits.count)
    var sumExp: Float = 0
    for i in 0..<logits.count {
      let e = expf(logits[i] * invTemp - maxScaled)
      probs[i] = e
      sumExp += e
    }
    let invSum = 1.0 / sumExp
    for i in 0..<probs.count {
      probs[i] *= invSum
    }

    // 確率降順（同率時はインデックス昇順）に並べてフィルタを適用する。
    var candidates = probs.indices.map { (id: $0, prob: probs[$0]) }
    candidates.sort { lhs, rhs in
      if lhs.prob != rhs.prob { return lhs.prob > rhs.prob }
      return lhs.id < rhs.id
    }

    if parameters.topK > 0 && parameters.topK < candidates.count {
      candidates = Array(candidates.prefix(parameters.topK))
    }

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
}
