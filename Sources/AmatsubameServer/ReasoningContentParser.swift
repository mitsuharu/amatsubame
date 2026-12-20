// ストリーミング生成テキストから Qwen4 の <think>...</think> 思考領域と
// 通常本文（content）をトークン境界を跨いで安全に分離する状態機械パーサ。
public struct ReasoningContentParser: Sendable {
  public struct OutputChunk: Sendable, Equatable {
    public let reasoning: String?
    public let content: String?

    public init(reasoning: String? = nil, content: String? = nil) {
      self.reasoning = reasoning
      self.content = content
    }
  }

  private static let openTag = "<think>"
  private static let closeTag = "</think>"

  private var insideThink: Bool
  private var pending: String = ""

  // Qwen4 のチャットテンプレートでプロンプト末尾に <think> をすでに付与している場合は
  // startsInsideThink = true で開始する。
  public init(startsInsideThink: Bool = false) {
    self.insideThink = startsInsideThink
  }

  public mutating func push(_ piece: String) -> [OutputChunk] {
    guard !piece.isEmpty else { return [] }
    pending += piece
    var emitted: [OutputChunk] = []

    while !pending.isEmpty {
      let targetTag = insideThink ? Self.closeTag : Self.openTag
      if let range = pending.range(of: targetTag) {
        let before = String(pending[..<range.lowerBound])
        if !before.isEmpty {
          emitted.append(
            insideThink ? OutputChunk(reasoning: before) : OutputChunk(content: before)
          )
        }
        pending = String(pending[range.upperBound...])
        insideThink.toggle()
        continue
      }

      // 末尾が対象タグの部分プレフィックスと一致している分だけ次回トークンへ保留する。
      let holdLen = trailingPartialPrefixLength(of: pending, matchingPrefixOf: targetTag)
      let safeCount = pending.count - holdLen
      if safeCount > 0 {
        let splitIndex = pending.index(pending.startIndex, offsetBy: safeCount)
        let safeText = String(pending[..<splitIndex])
        pending = String(pending[splitIndex...])
        emitted.append(
          insideThink ? OutputChunk(reasoning: safeText) : OutputChunk(content: safeText)
        )
      }
      break
    }
    return emitted
  }

  public mutating func flush() -> [OutputChunk] {
    guard !pending.isEmpty else { return [] }
    let remaining = pending
    pending = ""
    return [
      insideThink ? OutputChunk(reasoning: remaining) : OutputChunk(content: remaining)
    ]
  }

  public static func split(
    _ fullText: String,
    startsInsideThink: Bool = false
  ) -> (reasoning: String?, content: String) {
    var parser = ReasoningContentParser(startsInsideThink: startsInsideThink)
    var chunks = parser.push(fullText)
    chunks.append(contentsOf: parser.flush())

    var reasoning = ""
    var content = ""
    for chunk in chunks {
      if let r = chunk.reasoning { reasoning += r }
      if let c = chunk.content { content += c }
    }
    return (reasoning.isEmpty ? nil : reasoning, content)
  }

  private func trailingPartialPrefixLength(
    of text: String,
    matchingPrefixOf tag: String
  ) -> Int {
    let maxCheck = min(text.count, tag.count - 1)
    guard maxCheck > 0 else { return 0 }
    for len in stride(from: maxCheck, through: 1, by: -1) {
      let suffixStart = text.index(text.endIndex, offsetBy: -len)
      let prefixEnd = tag.index(tag.startIndex, offsetBy: len)
      if text[suffixStart...] == tag[..<prefixEnd] {
        return len
      }
    }
    return 0
  }
}
