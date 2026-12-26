import Foundation

// Qwen4 チャットエンコーダが依存する最小トークナイザ契約（公式 TokenizerProtocol と同等）。
public protocol SegmentTokenizer: Sendable {
  func tokenizeSegment(_ text: String, allowSpecial: Bool) -> [Int]
  func decode(_ tokenIds: [Int], skipSpecialTokens: Bool) -> String
}

// バイトレベル BPE（tiktoken.model および Hugging Face tokenizer.json 両対応）。
public final class BPETokenizer: SegmentTokenizer, @unchecked Sendable {
  // 公式 tokenization_qwen4.py（Qwen4Tokenizer.pat_str）から確認した前分割パターン。
  public static let qwen4PreTokenizationPattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    + "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    + "|\\p{N}"
    + "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    + "|\\s*[\\r\\n]+"
    + "|\\s+(?!\\S)"
    + "|\\s+"

  public let byteToRank: [[UInt8]: Int]
  public let rankToBytes: [Int: [UInt8]]
  public let specialTokens: [String: Int]
  public let specialTokenIds: [Int: String]
  public let vocabSize: Int

  private let sortedSpecialStrings: [String]
  private let preTokenizerRegex: NSRegularExpression?

  public init(
    mergeableRanks: [[UInt8]: Int],
    specialTokens: [String: Int] = [:],
    preTokenizationPattern: String? = BPETokenizer.qwen4PreTokenizationPattern
  ) throws {
    var reverse: [Int: [UInt8]] = [:]
    reverse.reserveCapacity(mergeableRanks.count)
    for (bytes, rank) in mergeableRanks {
      if reverse[rank] != nil {
        throw TokenizerError.duplicateTokenRank(rank)
      }
      reverse[rank] = bytes
    }

    var specialById: [Int: String] = [:]
    specialById.reserveCapacity(specialTokens.count)
    for (text, id) in specialTokens {
      if specialById[id] != nil || reverse[id] != nil {
        throw TokenizerError.duplicateTokenRank(id)
      }
      specialById[id] = text
    }

    if let pattern = preTokenizationPattern {
      do {
        self.preTokenizerRegex = try NSRegularExpression(pattern: pattern)
      } catch {
        throw TokenizerError.invalidRegexPattern(String(describing: error))
      }
    } else {
      self.preTokenizerRegex = nil
    }

    self.byteToRank = mergeableRanks
    self.rankToBytes = reverse
    self.specialTokens = specialTokens
    self.specialTokenIds = specialById
    // 最長一致で特殊トークンを分割するため、長い順に並べて保持する。
    self.sortedSpecialStrings = specialTokens.keys.sorted { lhs, rhs in
      if lhs.count != rhs.count { return lhs.count > rhs.count }
      return lhs < rhs
    }
    let maxBaseId = reverse.keys.max() ?? -1
    let maxSpecialId = specialById.keys.max() ?? -1
    self.vocabSize = max(maxBaseId, maxSpecialId) + 1
  }

  // MARK: - tiktoken.model ローダー

  public static func loadTiktoken(
    from text: String,
    specialTokens: [String: Int] = [:],
    preTokenizationPattern: String? = BPETokenizer.qwen4PreTokenizationPattern
  ) throws -> BPETokenizer {
    var ranks: [[UInt8]: Int] = [:]
    let lines = text.split(whereSeparator: \.isNewline)
    ranks.reserveCapacity(lines.count)

    for (index, rawLine) in lines.enumerated() {
      let lineNumber = index + 1
      let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
      if trimmed.isEmpty { continue }

      let parts = trimmed.split(separator: " ", omittingEmptySubsequences: true)
      guard parts.count == 2, let rank = Int(parts[1]) else {
        throw TokenizerError.invalidVocabLine(lineNumber: lineNumber, content: String(rawLine))
      }
      let base64 = String(parts[0])
      guard let decoded = Data(base64Encoded: base64) else {
        throw TokenizerError.invalidBase64Token(lineNumber: lineNumber, raw: base64)
      }
      let bytes = Array(decoded)
      if ranks[bytes] != nil {
        throw TokenizerError.duplicateTokenRank(rank)
      }
      ranks[bytes] = rank
    }

    return try BPETokenizer(
      mergeableRanks: ranks,
      specialTokens: specialTokens,
      preTokenizationPattern: preTokenizationPattern
    )
  }

  public static func loadTiktoken(
    contentsOf url: URL,
    specialTokens: [String: Int] = [:],
    preTokenizationPattern: String? = BPETokenizer.qwen4PreTokenizationPattern
  ) throws -> BPETokenizer {
    let text = try String(contentsOf: url, encoding: .utf8)
    return try loadTiktoken(
      from: text,
      specialTokens: specialTokens,
      preTokenizationPattern: preTokenizationPattern
    )
  }

  // MARK: - Hugging Face tokenizer.json ローダー（GPT-2 byte-to-unicode 形式）

  private struct HFTokenizerJSON: Decodable {
    struct AddedToken: Decodable {
      let id: Int
      let content: String
      let special: Bool?
    }

    struct Model: Decodable {
      let vocab: [String: Int]
    }

    let addedTokens: [AddedToken]?
    let model: Model

    enum CodingKeys: String, CodingKey {
      case addedTokens = "added_tokens"
      case model
    }
  }

  public static func loadHuggingFaceJSON(
    data: Data,
    preTokenizationPattern: String? = BPETokenizer.qwen4PreTokenizationPattern
  ) throws -> BPETokenizer {
    let decoded: HFTokenizerJSON
    do {
      decoded = try JSONDecoder().decode(HFTokenizerJSON.self, from: data)
    } catch {
      throw TokenizerError.invalidTokenizerJSON(String(describing: error))
    }

    let unicodeToByte = Self.gpt2UnicodeToByteTable()
    var ranks: [[UInt8]: Int] = [:]
    ranks.reserveCapacity(decoded.model.vocab.count)

    for (tokenStr, id) in decoded.model.vocab {
      var bytes: [UInt8] = []
      bytes.reserveCapacity(tokenStr.unicodeScalars.count)
      var allMapped = true
      for scalar in tokenStr.unicodeScalars {
        if let byte = unicodeToByte[scalar] {
          bytes.append(byte)
        } else {
          allMapped = false
          break
        }
      }
      if allMapped {
        ranks[bytes] = id
      }
    }

    var specials: [String: Int] = [:]
    var specialIds: Set<Int> = []
    for added in decoded.addedTokens ?? []
    where added.special == true || Self.isControlLikeTagToken(added.content) {
      specials[added.content] = added.id
      specialIds.insert(added.id)
    }
    if !specialIds.isEmpty {
      ranks = ranks.filter { !specialIds.contains($0.value) }
    }

    return try BPETokenizer(
      mergeableRanks: ranks,
      specialTokens: specials,
      preTokenizationPattern: preTokenizationPattern
    )
  }

  // 前分割正規表現で `<` と `>` に分断される `<think>` / `<tool_call>` / `<|...|>` 等の特殊タグ判定。
  private static func isControlLikeTagToken(_ text: String) -> Bool {
    guard text.count >= 3, text.hasPrefix("<"), text.hasSuffix(">") else { return false }
    return !text.contains(where: \.isWhitespace)
  }

  // MARK: - GGUF 埋め込み BPE ローダー（tokenizer.ggml.tokens / token_type）

  public static func loadGGUF(
    tokens: [String],
    tokenTypes: [Int64]? = nil,
    preTokenizationPattern: String? = BPETokenizer.qwen4PreTokenizationPattern
  ) throws -> BPETokenizer {
    let unicodeToByte = Self.gpt2UnicodeToByteTable()
    var ranks: [[UInt8]: Int] = [:]
    ranks.reserveCapacity(tokens.count)
    var specials: [String: Int] = [:]

    for (id, tokenStr) in tokens.enumerated() {
      let kind: Int64 =
        (tokenTypes != nil && id < tokenTypes!.count) ? tokenTypes![id] : 1
      // GGUF LLAMA_TOKEN_TYPE_CONTROL = 3、または USER_DEFINED = 4 の `<...>` 特殊タグは
      // 前分割正規表現によるリテラル分割を防ぐため特殊トークンとして登録する。
      let isSpecial =
        kind == 3
        || (kind == 4 && Self.isControlLikeTagToken(tokenStr))
      if isSpecial {
        specials[tokenStr] = id
        continue
      }

      var bytes: [UInt8] = []
      bytes.reserveCapacity(tokenStr.unicodeScalars.count)
      var allMapped = true
      for scalar in tokenStr.unicodeScalars {
        if let byte = unicodeToByte[scalar] {
          bytes.append(byte)
        } else {
          allMapped = false
          break
        }
      }
      if allMapped {
        if ranks[bytes] == nil {
          ranks[bytes] = id
        }
      } else if Self.isControlLikeTagToken(tokenStr) {
        specials[tokenStr] = id
      }
    }

    return try BPETokenizer(
      mergeableRanks: ranks,
      specialTokens: specials,
      preTokenizationPattern: preTokenizationPattern
    )
  }

  // MARK: - エンコード / デコード

  public func encode(_ text: String, allowSpecial: Bool = false) -> [Int] {
    tokenizeSegment(text, allowSpecial: allowSpecial)
  }

  public func tokenizeSegment(_ text: String, allowSpecial: Bool) -> [Int] {
    guard !text.isEmpty else { return [] }
    if !allowSpecial || sortedSpecialStrings.isEmpty {
      return encodeOrdinary(text)
    }

    var result: [Int] = []
    var cursor = text.startIndex
    var plainStart = cursor

    while cursor < text.endIndex {
      if let matched = matchSpecialToken(in: text, at: cursor) {
        if plainStart < cursor {
          result.append(contentsOf: encodeOrdinary(String(text[plainStart..<cursor])))
        }
        result.append(matched.id)
        cursor = matched.nextIndex
        plainStart = cursor
      } else {
        cursor = text.index(after: cursor)
      }
    }

    if plainStart < text.endIndex {
      result.append(contentsOf: encodeOrdinary(String(text[plainStart..<text.endIndex])))
    }
    return result
  }

  public func decode(_ tokenIds: [Int], skipSpecialTokens: Bool = false) -> String {
    var output = ""
    var pendingBytes: [UInt8] = []

    func flushBytes() {
      guard !pendingBytes.isEmpty else { return }
      output.append(String(decoding: pendingBytes, as: UTF8.self))
      pendingBytes.removeAll(keepingCapacity: true)
    }

    for tokenId in tokenIds {
      if let special = specialTokenIds[tokenId] {
        flushBytes()
        if !skipSpecialTokens {
          output.append(special)
        }
      } else if let bytes = rankToBytes[tokenId] {
        pendingBytes.append(contentsOf: bytes)
      }
    }
    flushBytes()
    return output
  }

  // MARK: - 内部 BPE アルゴリズム

  private func matchSpecialToken(
    in text: String,
    at index: String.Index
  ) -> (id: Int, nextIndex: String.Index)? {
    let tail = text[index...]
    for special in sortedSpecialStrings {
      if tail.hasPrefix(special), let id = specialTokens[special] {
        let next = text.index(index, offsetBy: special.count)
        return (id, next)
      }
    }
    return nil
  }

  private func encodeOrdinary(_ text: String) -> [Int] {
    guard !text.isEmpty else { return [] }
    guard let regex = preTokenizerRegex else {
      return encodeChunkBytes(Array(text.utf8))
    }

    let fullRange = NSRange(text.startIndex..., in: text)
    let matches = regex.matches(in: text, options: [], range: fullRange)
    guard !matches.isEmpty else {
      return encodeChunkBytes(Array(text.utf8))
    }

    var ids: [Int] = []
    for match in matches {
      guard let swiftRange = Range(match.range, in: text) else { continue }
      ids.append(contentsOf: encodeChunkBytes(Array(text[swiftRange].utf8)))
    }
    return ids
  }

  // tiktoken と同等のランク最小ペア反復マージを行う。
  private func encodeChunkBytes(_ bytes: [UInt8]) -> [Int] {
    guard !bytes.isEmpty else { return [] }
    if let direct = byteToRank[bytes] {
      return [direct]
    }
    if bytes.count == 1 {
      return byteToRank[bytes].map { [$0] } ?? []
    }

    // parts[i] は各トークン断片の開始オフセット。末尾に bytes.count を番兵として置く。
    var boundaries = Array(0...bytes.count)

    while boundaries.count > 2 {
      var bestRank = Int.max
      var bestPairIndex = -1

      for pairIndex in 0..<(boundaries.count - 2) {
        let start = boundaries[pairIndex]
        let end = boundaries[pairIndex + 2]
        let candidate = Array(bytes[start..<end])
        if let rank = byteToRank[candidate], rank < bestRank {
          bestRank = rank
          bestPairIndex = pairIndex
        }
      }

      if bestPairIndex < 0 {
        break
      }
      // 隣接 2 断片を結合する（中間の境界を 1 つ除去）。
      boundaries.remove(at: bestPairIndex + 1)
    }

    var tokens: [Int] = []
    tokens.reserveCapacity(boundaries.count - 1)
    for index in 0..<(boundaries.count - 1) {
      let piece = Array(bytes[boundaries[index]..<boundaries[index + 1]])
      if let rank = byteToRank[piece] {
        tokens.append(rank)
      }
    }
    return tokens
  }

  // GPT-2 / Hugging Face ByteLevel BPE の逆変換テーブル（Unicode scalar -> raw UInt8）。
  private static func gpt2UnicodeToByteTable() -> [UnicodeScalar: UInt8] {
    var directBytes: [UInt8] = []
    directBytes.append(contentsOf: UInt8(33)...UInt8(126))
    directBytes.append(contentsOf: UInt8(161)...UInt8(172))
    directBytes.append(contentsOf: UInt8(174)...UInt8(255))

    let directSet = Set(directBytes)
    var table: [UnicodeScalar: UInt8] = [:]
    table.reserveCapacity(256)

    for b in directBytes {
      if let scalar = UnicodeScalar(Int(b)) {
        table[scalar] = b
      }
    }
    var extraOffset = 0
    for value in 0..<256 {
      let b = UInt8(value)
      if !directSet.contains(b) {
        if let scalar = UnicodeScalar(256 + extraOffset) {
          table[scalar] = b
        }
        extraOffset += 1
      }
    }
    return table
  }
}
