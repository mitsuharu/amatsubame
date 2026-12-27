// Qwen4 チャットエンコーダが依存する最小トークナイザ契約（公式 TokenizerProtocol と同等）。
import Foundation

// バイトレベル BPE（tiktoken.model および Hugging Face tokenizer.json 両対応）。

// ゼロアロケーションのスライス検索を提供するフラット FNV-1a オープンアドレスハッシュ表。
// BPE マージ中の `Array(bytes[start..<end])` ヒープ確保を完全に排除する。
public protocol SegmentTokenizer: Sendable {
  func tokenizeSegment(_ text: String, allowSpecial: Bool) -> [Int]
  func decode(_ tokenIds: [Int], skipSpecialTokens: Bool) -> String
}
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

  private let rankTable: ByteSliceRankTable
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
    self.rankTable = ByteSliceRankTable(mergeableRanks: mergeableRanks)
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

  // tiktoken と完全に同一のランク最小（同ランク時は最左優先）ペア反復マージを
  // ゼロアロケーションハッシュ表＋双方向連結リスト＋最小ヒープ（O(N log N)）で実行する。
  private func encodeChunkBytes(_ bytes: [UInt8]) -> [Int] {
    let n = bytes.count
    guard n > 0 else { return [] }
    return bytes.withUnsafeBufferPointer { buf -> [Int] in
      if let direct = rankTable.lookup(buf, start: 0, end: n) {
        return [direct]
      }
      if n == 1 {
        return []
      }

      // 短い通常単語（<= 24 バイト）はヒープ構築を避け、ゼロアロケーション走査で最速処理する。
      if n <= 24 {
        var boundaries = [Int](repeating: 0, count: n + 1)
        for i in 0...n { boundaries[i] = i }
        var count = n + 1

        while count > 2 {
          var bestRank = Int.max
          var bestPairIndex = -1
          for pairIndex in 0..<(count - 2) {
            if let rank = rankTable.lookup(
              buf, start: boundaries[pairIndex], end: boundaries[pairIndex + 2]),
              rank < bestRank
            {
              bestRank = rank
              bestPairIndex = pairIndex
            }
          }
          if bestPairIndex < 0 { break }
          let removeIdx = bestPairIndex + 1
          for i in removeIdx..<(count - 1) {
            boundaries[i] = boundaries[i + 1]
          }
          count -= 1
        }

        var tokens: [Int] = []
        tokens.reserveCapacity(count - 1)
        for i in 0..<(count - 1) {
          if let rank = rankTable.lookup(buf, start: boundaries[i], end: boundaries[i + 1]) {
            tokens.append(rank)
          }
        }
        return tokens
      }

      // 長大チャンク（> 24 バイト）: 双方向連結リスト + (rank, start) 最小ヒープで O(N log N) マージ。
      // 同ランクの候補が複数位置にある場合は start が小さい方（最左）を優先することで、
      // 従来の O(N^2) 左から右走査と 100% ビット同一の結果を保証する。
      var prevNode = [Int](repeating: -1, count: n)
      var nextNode = [Int](repeating: -1, count: n)
      var endOffset = [Int](repeating: 0, count: n)
      var alive = [Bool](repeating: true, count: n)
      for i in 0..<n {
        prevNode[i] = i - 1
        nextNode[i] = (i + 1 < n) ? (i + 1) : -1
        endOffset[i] = i + 1
      }

      struct MergeCandidate {
        let rank: Int
        let start: Int
        let right: Int
        let leftEnd: Int
        let rightEnd: Int

        @inline(__always)
        static func isHigherPriority(_ lhs: MergeCandidate, _ rhs: MergeCandidate) -> Bool {
          if lhs.rank != rhs.rank { return lhs.rank < rhs.rank }
          return lhs.start < rhs.start
        }
      }

      var heap: [MergeCandidate] = []
      heap.reserveCapacity(n)

      @inline(__always)
      func heapPush(_ item: MergeCandidate) {
        heap.append(item)
        var idx = heap.count - 1
        while idx > 0 {
          let parent = (idx - 1) >> 1
          if MergeCandidate.isHigherPriority(heap[idx], heap[parent]) {
            heap.swapAt(idx, parent)
            idx = parent
          } else {
            break
          }
        }
      }

      @inline(__always)
      func heapPop() -> MergeCandidate {
        let top = heap[0]
        let last = heap.removeLast()
        if !heap.isEmpty {
          heap[0] = last
          var idx = 0
          let cnt = heap.count
          while true {
            let left = (idx << 1) + 1
            if left >= cnt { break }
            let right = left + 1
            var smallest = left
            if right < cnt && MergeCandidate.isHigherPriority(heap[right], heap[left]) {
              smallest = right
            }
            if MergeCandidate.isHigherPriority(heap[smallest], heap[idx]) {
              heap.swapAt(idx, smallest)
              idx = smallest
            } else {
              break
            }
          }
        }
        return top
      }

      for i in 0..<(n - 1) {
        if let rank = rankTable.lookup(buf, start: i, end: i + 2) {
          heapPush(
            MergeCandidate(rank: rank, start: i, right: i + 1, leftEnd: i + 1, rightEnd: i + 2))
        }
      }

      while !heap.isEmpty {
        let c = heapPop()
        // 遅延削除チェック: 既に結合済みまたは隣接関係が変化した古い候補を O(1) で棄却
        guard alive[c.start], alive[c.right],
          nextNode[c.start] == c.right,
          endOffset[c.start] == c.leftEnd,
          endOffset[c.right] == c.rightEnd
        else {
          continue
        }

        let after = nextNode[c.right]
        endOffset[c.start] = endOffset[c.right]
        nextNode[c.start] = after
        if after >= 0 {
          prevNode[after] = c.start
        }
        alive[c.right] = false

        let before = prevNode[c.start]
        if before >= 0,
          let r = rankTable.lookup(buf, start: before, end: endOffset[c.start])
        {
          heapPush(
            MergeCandidate(
              rank: r,
              start: before,
              right: c.start,
              leftEnd: endOffset[before],
              rightEnd: endOffset[c.start]
            )
          )
        }
        if after >= 0,
          let r = rankTable.lookup(buf, start: c.start, end: endOffset[after])
        {
          heapPush(
            MergeCandidate(
              rank: r,
              start: c.start,
              right: after,
              leftEnd: endOffset[c.start],
              rightEnd: endOffset[after]
            )
          )
        }
      }

      var tokens: [Int] = []
      tokens.reserveCapacity(n / 2 + 1)
      var cur = 0
      while cur >= 0 {
        if let rank = rankTable.lookup(buf, start: cur, end: endOffset[cur]) {
          tokens.append(rank)
        }
        cur = nextNode[cur]
      }
      return tokens
    }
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
private struct ByteSliceRankTable: Sendable {
  private struct Slot: Sendable {
    var hash: UInt64
    var offset: UInt32
    var length: UInt16
    var rank: Int32
  }

  private let blob: [UInt8]
  private let slots: [Slot]
  private let mask: Int

  init(mergeableRanks: [[UInt8]: Int]) {
    var totalBytes = 0
    for (bytes, _) in mergeableRanks {
      totalBytes += bytes.count
    }
    var packedBlob: [UInt8] = []
    packedBlob.reserveCapacity(totalBytes)

    var cap = 16
    let minCap = max(16, mergeableRanks.count * 2)
    while cap < minCap {
      cap <<= 1
    }
    let tableMask = cap - 1
    var table = [Slot](
      repeating: Slot(hash: 0, offset: 0, length: 0, rank: -1),
      count: cap
    )

    for (bytes, rank) in mergeableRanks {
      guard bytes.count <= Int(UInt16.max), packedBlob.count <= Int(UInt32.max),
        rank >= 0 && rank <= Int(Int32.max)
      else {
        continue
      }
      let off = UInt32(packedBlob.count)
      packedBlob.append(contentsOf: bytes)
      let h = Self.fnv1a(bytes)
      var idx = Int(truncatingIfNeeded: h) & tableMask
      while table[idx].rank >= 0 {
        idx = (idx + 1) & tableMask
      }
      table[idx] = Slot(
        hash: h,
        offset: off,
        length: UInt16(bytes.count),
        rank: Int32(rank)
      )
    }

    self.blob = packedBlob
    self.slots = table
    self.mask = tableMask
  }

  @inline(__always)
  private static func fnv1a(_ bytes: [UInt8]) -> UInt64 {
    var h: UInt64 = 14_695_981_039_346_656_037
    for b in bytes {
      h ^= UInt64(b)
      h = h &* 1_099_511_628_211
    }
    return h
  }

  @inline(__always)
  func lookup(_ buffer: UnsafeBufferPointer<UInt8>, start: Int, end: Int) -> Int? {
    let len = end - start
    guard len > 0, len <= Int(UInt16.max), let base = buffer.baseAddress else { return nil }
    var h: UInt64 = 14_695_981_039_346_656_037
    for i in start..<end {
      h ^= UInt64(base[i])
      h = h &* 1_099_511_628_211
    }
    var idx = Int(truncatingIfNeeded: h) & mask
    return blob.withUnsafeBufferPointer { blobBuf -> Int? in
      guard let blobBase = blobBuf.baseAddress else { return nil }
      while true {
        let slot = slots[idx]
        if slot.rank < 0 {
          return nil
        }
        if slot.hash == h && Int(slot.length) == len {
          let off = Int(slot.offset)
          var match = true
          for j in 0..<len {
            if blobBase[off + j] != base[start + j] {
              match = false
              break
            }
          }
          if match {
            return Int(slot.rank)
          }
        }
        idx = (idx + 1) & mask
      }
    }
  }
}
