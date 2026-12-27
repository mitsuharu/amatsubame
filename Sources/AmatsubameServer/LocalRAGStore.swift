import Foundation

// 外部依存ゼロの純 Swift ローカルフォルダ RAG エンジン。
// 対象フォルダを再帰走査して行番号付きチャンクへ分割し、ASCII 単語分割＋日本語/CJK バイグラムによる
// Okapi BM25 転置索引を構築して、チャット推論時のコンテキスト自動注入と引用カード生成を行う。

public struct LocalRAGSettings: Sendable, Codable, Equatable {
  public var enabled: Bool
  public var folders: [String]
  public var topK: Int
  public var maxContextChars: Int

  enum CodingKeys: String, CodingKey {
    case enabled
    case folders
    case topK = "top_k"
    case maxContextChars = "max_context_chars"
  }

  public init(
    enabled: Bool = false,
    folders: [String] = [],
    topK: Int = 4,
    maxContextChars: Int = 6000
  ) {
    self.enabled = enabled
    self.folders = AppSettings.deduplicatePaths(folders)
    self.topK = max(1, min(12, topK))
    self.maxContextChars = max(500, min(32000, maxContextChars))
  }

  public init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    let enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
    let folders = try c.decodeIfPresent([String].self, forKey: .folders) ?? []
    let topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 4
    let maxChars = try c.decodeIfPresent(Int.self, forKey: .maxContextChars) ?? 6000
    self.init(enabled: enabled, folders: folders, topK: topK, maxContextChars: maxChars)
  }
}

public struct RAGCitation: Sendable, Codable, Equatable {
  public let index: Int
  public let path: String
  public let absolutePath: String
  public let startLine: Int
  public let endLine: Int
  public let score: Double
  public let snippet: String

  enum CodingKeys: String, CodingKey {
    case index
    case path
    case absolutePath = "absolute_path"
    case startLine = "start_line"
    case endLine = "end_line"
    case score
    case snippet
  }

  public init(
    index: Int,
    path: String,
    absolutePath: String,
    startLine: Int,
    endLine: Int,
    score: Double,
    snippet: String
  ) {
    self.index = index
    self.path = path
    self.absolutePath = absolutePath
    self.startLine = startLine
    self.endLine = endLine
    self.score = score
    self.snippet = snippet
  }
}

public struct RAGIndexStatus: Sendable, Codable, Equatable {
  public let enabled: Bool
  public let folders: [String]
  public let topK: Int
  public let maxContextChars: Int
  public let fileCount: Int
  public let chunkCount: Int
  public let totalIndexedBytes: Int
  public let lastIndexedAt: Int?
  public let warnings: [String]

  enum CodingKeys: String, CodingKey {
    case enabled
    case folders
    case topK = "top_k"
    case maxContextChars = "max_context_chars"
    case fileCount = "file_count"
    case chunkCount = "chunk_count"
    case totalIndexedBytes = "total_indexed_bytes"
    case lastIndexedAt = "last_indexed_at"
    case warnings
  }
}

public struct RAGSearchRequest: Sendable, Codable, Equatable {
  public let query: String
  public let topK: Int?
  public let maxContextChars: Int?

  enum CodingKeys: String, CodingKey {
    case query
    case topK = "top_k"
    case maxContextChars = "max_context_chars"
  }

  public init(query: String, topK: Int? = nil, maxContextChars: Int? = nil) {
    self.query = query
    self.topK = topK
    self.maxContextChars = maxContextChars
  }
}

public struct RAGSearchResponse: Sendable, Codable, Equatable {
  public let query: String
  public let citations: [RAGCitation]
  public let fileCount: Int
  public let chunkCount: Int

  enum CodingKeys: String, CodingKey {
    case query
    case citations
    case fileCount = "file_count"
    case chunkCount = "chunk_count"
  }
}

// ASCII 単語（camelCase / snake_case 分割込み）と日本語/CJK バイグラムを抽出する軽量トークナイザ。
public enum LocalRAGTokenizer {
  public static func tokenize(_ text: String) -> [String] {
    var tokens: [String] = []
    var asciiRun: [UnicodeScalar] = []
    var cjkRun: [UnicodeScalar] = []

    func flushASCII() {
      guard !asciiRun.isEmpty else { return }
      let raw = String(String.UnicodeScalarView(asciiRun))
      asciiRun.removeAll(keepingCapacity: true)
      let lower = raw.lowercased()
      if lower.count >= 2 {
        tokens.append(lower)
      }
      // camelCase / snake_case サブトークンも索引化してコード検索の再現率を高める。
      let subParts = splitIdentifierParts(raw)
      if subParts.count > 1 {
        for part in subParts {
          let lp = part.lowercased()
          if lp.count >= 2 && lp != lower {
            tokens.append(lp)
          }
        }
      }
    }

    func flushCJK() {
      guard !cjkRun.isEmpty else { return }
      if cjkRun.count == 1 {
        tokens.append(String(cjkRun[0]))
      } else {
        for i in 0..<(cjkRun.count - 1) {
          var s = ""
          s.unicodeScalars.append(cjkRun[i])
          s.unicodeScalars.append(cjkRun[i + 1])
          tokens.append(s)
        }
      }
      cjkRun.removeAll(keepingCapacity: true)
    }

    for scalar in text.unicodeScalars {
      if isASCIIWordScalar(scalar) {
        flushCJK()
        asciiRun.append(scalar)
      } else if isCJKScalar(scalar) {
        flushASCII()
        cjkRun.append(scalar)
      } else {
        flushASCII()
        flushCJK()
      }
    }
    flushASCII()
    flushCJK()
    return tokens
  }

  private static func isASCIIWordScalar(_ s: UnicodeScalar) -> Bool {
    let v = s.value
    return (v >= 0x30 && v <= 0x39)
      || (v >= 0x41 && v <= 0x5A)
      || (v >= 0x61 && v <= 0x7A)
      || v == 0x5F
  }

  private static func isCJKScalar(_ s: UnicodeScalar) -> Bool {
    let v = s.value
    return (v >= 0x3040 && v <= 0x30FF)  // ひらがな・カタカナ
      || (v >= 0x3400 && v <= 0x4DBF)  // CJK 拡張 A
      || (v >= 0x4E00 && v <= 0x9FFF)  // CJK 統合漢字
      || (v >= 0xF900 && v <= 0xFAFF)  // CJK 互換漢字
      || (v >= 0xAC00 && v <= 0xD7AF)  // ハングル
      || (v >= 0xFF66 && v <= 0xFF9F)  // 半角カタカナ
  }

  private static func splitIdentifierParts(_ ident: String) -> [String] {
    var parts: [String] = []
    var current = ""
    var prevWasLower = false
    for ch in ident {
      if ch == "_" {
        if !current.isEmpty {
          parts.append(current)
          current.removeAll(keepingCapacity: true)
        }
        prevWasLower = false
        continue
      }
      let isUpper = ch.isASCII && ch.isUppercase
      let isLower = ch.isASCII && ch.isLowercase
      if isUpper && prevWasLower && !current.isEmpty {
        parts.append(current)
        current.removeAll(keepingCapacity: true)
      }
      current.append(ch)
      prevWasLower = isLower
    }
    if !current.isEmpty {
      parts.append(current)
    }
    return parts
  }
}

public final class LocalRAGStore: @unchecked Sendable {
  private struct IndexedChunk {
    let displayPath: String
    let absolutePath: String
    let startLine: Int
    let endLine: Int
    let content: String
    let tokenCount: Int
    let termFreqs: [String: Int]
  }

  private struct CachedFileEntry {
    let mtimeSec: Double
    let byteSize: Int
    let displayPath: String
    let chunks: [IndexedChunk]
  }

  private static let allowedExtensions: Set<String> = [
    "md", "markdown", "txt", "rst", "adoc", "org",
    "swift", "c", "cc", "cpp", "cxx", "h", "hh", "hpp",
    "glsl", "comp", "vert", "frag", "metal", "wgsl",
    "py", "js", "mjs", "cjs", "ts", "tsx", "jsx",
    "rs", "go", "java", "kt", "kts", "rb", "php", "cs", "scala",
    "html", "htm", "css", "scss", "less", "sql",
    "json", "yaml", "yml", "toml", "xml", "ini", "cfg", "conf",
    "sh", "bash", "zsh", "ps1", "bat", "cmd", "csv", "tsv", "log",
  ]

  private static let allowedBasenames: Set<String> = [
    "readme", "license", "makefile", "dockerfile", "agents.md", "changelog",
  ]

  private static let ignoredDirectoryNames: Set<String> = [
    ".git", ".hg", ".svn", ".build", ".swiftpm", ".vscode", ".idea",
    "node_modules", "target", "dist", "build", "__pycache__", ".venv", "venv",
    "deriveddata", "pods", ".gradle", ".cache",
  ]

  public let maxFileBytes: Int
  public let maxTotalChunks: Int
  public let maxChunkChars: Int
  public let chunkOverlapLines: Int

  private let lock = NSLock()
  private var settings: LocalRAGSettings
  private var fileCache: [String: CachedFileEntry] = [:]
  private var chunks: [IndexedChunk] = []
  private var postings: [String: [(chunkIndex: Int, tf: Int)]] = [:]
  private var avgDocLen: Double = 0
  private var totalIndexedBytes: Int = 0
  private var lastIndexedAt: Int? = nil
  private var lastWarnings: [String] = []
  private var indexedFoldersSnapshot: [String] = []

  // 単体テストで増分キャッシュヒット（再読み込みゼロ）を検証するためのカウンタ。
  internal var lastReindexReadFileCount: Int = 0

  public init(
    settings: LocalRAGSettings = LocalRAGSettings(),
    maxFileBytes: Int = 1024 * 1024,
    maxTotalChunks: Int = 20_000,
    maxChunkChars: Int = 1000,
    chunkOverlapLines: Int = 4
  ) {
    self.settings = settings
    self.maxFileBytes = max(4096, maxFileBytes)
    self.maxTotalChunks = max(100, maxTotalChunks)
    self.maxChunkChars = max(200, maxChunkChars)
    self.chunkOverlapLines = max(0, min(16, chunkOverlapLines))
  }

  public func currentSettings() -> LocalRAGSettings {
    lock.lock()
    defer { lock.unlock() }
    return settings
  }

  @discardableResult
  public func updateSettings(_ newSettings: LocalRAGSettings, reindexNow: Bool = true)
    -> RAGIndexStatus
  {
    lock.lock()
    self.settings = newSettings
    lock.unlock()
    if reindexNow {
      return reindex()
    }
    return status()
  }

  public func status() -> RAGIndexStatus {
    lock.lock()
    defer { lock.unlock() }
    return RAGIndexStatus(
      enabled: settings.enabled,
      folders: settings.folders,
      topK: settings.topK,
      maxContextChars: settings.maxContextChars,
      fileCount: fileCache.count,
      chunkCount: chunks.count,
      totalIndexedBytes: totalIndexedBytes,
      lastIndexedAt: lastIndexedAt,
      warnings: lastWarnings
    )
  }

  // 登録済みフォルダを増分スキャンし、BM25 転置索引を再構築する。
  @discardableResult
  public func reindex(folders overrideFolders: [String]? = nil) -> RAGIndexStatus {
    lock.lock()
    let activeSettings = settings
    let targetFolders = overrideFolders ?? activeSettings.folders
    let priorCache = fileCache
    lock.unlock()

    let fm = FileManager.default
    var nextCache: [String: CachedFileEntry] = [:]
    var warnings: [String] = []
    var totalBytes = 0
    var totalChunks = 0
    var readFilesCount = 0

    for rawFolder in targetFolders {
      let trimmed = rawFolder.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !trimmed.isEmpty else { continue }
      let expanded = (trimmed as NSString).expandingTildeInPath
      let rootURL = URL(fileURLWithPath: expanded, isDirectory: true)
        .standardizedFileURL.resolvingSymlinksInPath()
      var isDir: ObjCBool = false
      guard fm.fileExists(atPath: rootURL.path, isDirectory: &isDir), isDir.boolValue else {
        warnings.append("フォルダが見つかりません: \(trimmed)")
        continue
      }
      let rootPrefix = rootURL.path.hasSuffix("/") ? rootURL.path : rootURL.path + "/"
      let rootLabel = rootURL.lastPathComponent

      guard
        let enumerator = fm.enumerator(
          at: rootURL,
          includingPropertiesForKeys: [
            .isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey,
            .fileSizeKey, .contentModificationDateKey,
          ],
          options: [.skipsPackageDescendants]
        )
      else {
        warnings.append("フォルダの列挙に失敗しました: \(trimmed)")
        continue
      }

      while let item = enumerator.nextObject() as? URL {
        let name = item.lastPathComponent
        let lowerName = name.lowercased()
        let vals = try? item.resourceValues(forKeys: [
          .isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey,
          .fileSizeKey, .contentModificationDateKey,
        ])

        if vals?.isDirectory == true {
          if name.hasPrefix(".") || Self.ignoredDirectoryNames.contains(lowerName) {
            enumerator.skipDescendants()
          }
          continue
        }
        if name.hasPrefix(".") {
          continue
        }

        // シンボリックリンク経由のルート外ファイル脱出（パストラバーサル）を防止する。
        let resolvedURL = item.standardizedFileURL.resolvingSymlinksInPath()
        let resolvedPath = resolvedURL.path
        if resolvedPath != rootURL.path && !resolvedPath.hasPrefix(rootPrefix) {
          continue
        }

        guard vals?.isRegularFile == true || vals?.isSymbolicLink == true else { continue }
        guard Self.isSupportedTextFile(url: resolvedURL) else { continue }

        let fileSize = vals?.fileSize ?? 0
        if fileSize <= 0 || fileSize > maxFileBytes {
          continue
        }

        let canonicalKey = AppSettings.normalizePathKey(resolvedPath)
        if nextCache[canonicalKey] != nil {
          continue
        }

        let mtimeSec = vals?.contentModificationDate?.timeIntervalSince1970 ?? 0
        let relPath: String
        if resolvedPath.hasPrefix(rootPrefix) {
          let sub = String(resolvedPath.dropFirst(rootPrefix.count))
          relPath = targetFolders.count > 1 ? "\(rootLabel)/\(sub)" : sub
        } else {
          relPath = resolvedURL.lastPathComponent
        }

        if let cached = priorCache[canonicalKey],
          abs(cached.mtimeSec - mtimeSec) < 1e-6,
          cached.byteSize == fileSize,
          cached.displayPath == relPath
        {
          if totalChunks + cached.chunks.count <= maxTotalChunks {
            nextCache[canonicalKey] = cached
            totalChunks += cached.chunks.count
            totalBytes += fileSize
          }
          continue
        }

        guard let data = try? Data(contentsOf: resolvedURL) else { continue }
        if Self.looksBinary(data) { continue }
        guard let text = String(data: data, encoding: .utf8) else { continue }
        readFilesCount += 1

        let fileChunks = buildChunks(
          text: text,
          displayPath: relPath,
          absolutePath: resolvedPath
        )
        let allowed = max(0, maxTotalChunks - totalChunks)
        if allowed == 0 {
          if warnings.count < 8 {
            warnings.append("チャンク数上限（\(maxTotalChunks)）に達したため一部ファイルを省略しました。")
          }
          break
        }
        let keptChunks = Array(fileChunks.prefix(allowed))
        nextCache[canonicalKey] = CachedFileEntry(
          mtimeSec: mtimeSec,
          byteSize: fileSize,
          displayPath: relPath,
          chunks: keptChunks
        )
        totalChunks += keptChunks.count
        totalBytes += fileSize
      }
    }

    // 決定論的順序でフラットチャンク配列と転置索引を構築する。
    let sortedKeys = nextCache.keys.sorted()
    var flatChunks: [IndexedChunk] = []
    flatChunks.reserveCapacity(totalChunks)
    for key in sortedKeys {
      if let entry = nextCache[key] {
        flatChunks.append(contentsOf: entry.chunks)
      }
    }

    var newPostings: [String: [(chunkIndex: Int, tf: Int)]] = [:]
    var totalTokens = 0
    for (idx, chunk) in flatChunks.enumerated() {
      totalTokens += chunk.tokenCount
      for (term, tf) in chunk.termFreqs {
        newPostings[term, default: []].append((chunkIndex: idx, tf: tf))
      }
    }
    let avgDL = flatChunks.isEmpty ? 0.0 : Double(totalTokens) / Double(flatChunks.count)
    let now = Int(Date().timeIntervalSince1970)

    lock.lock()
    self.fileCache = nextCache
    self.chunks = flatChunks
    self.postings = newPostings
    self.avgDocLen = avgDL
    self.totalIndexedBytes = totalBytes
    self.lastIndexedAt = now
    self.lastWarnings = warnings
    self.indexedFoldersSnapshot = targetFolders
    self.lastReindexReadFileCount = readFilesCount
    let st = RAGIndexStatus(
      enabled: settings.enabled,
      folders: settings.folders,
      topK: settings.topK,
      maxContextChars: settings.maxContextChars,
      fileCount: nextCache.count,
      chunkCount: flatChunks.count,
      totalIndexedBytes: totalBytes,
      lastIndexedAt: now,
      warnings: warnings
    )
    lock.unlock()
    return st
  }

  // Okapi BM25（k1=1.5, b=0.75, 非負 IDF）で関連チャンク上位 K 件を検索する。
  public func search(
    query: String,
    topK: Int? = nil,
    maxContextChars: Int? = nil,
    autoReindexIfNeeded: Bool = true
  ) -> [RAGCitation] {
    let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return [] }

    lock.lock()
    let activeSettings = settings
    let needsIndex =
      autoReindexIfNeeded
      && !activeSettings.folders.isEmpty
      && (lastIndexedAt == nil || indexedFoldersSnapshot != activeSettings.folders)
    lock.unlock()
    if needsIndex {
      _ = reindex()
    }

    let queryTokens = LocalRAGTokenizer.tokenize(trimmed)
    guard !queryTokens.isEmpty else { return [] }
    // クエリ内重複語は重みを過度に膨らませないようユニーク化しつつ tf_q を小幅反映する。
    var queryTF: [String: Int] = [:]
    for tok in queryTokens {
      queryTF[tok, default: 0] += 1
    }

    lock.lock()
    let snapshotChunks = chunks
    let snapshotPostings = postings
    let avgDL = max(1.0, avgDocLen)
    let resolvedTopK = max(1, min(12, topK ?? settings.topK))
    let resolvedMaxChars = max(500, min(32000, maxContextChars ?? settings.maxContextChars))
    lock.unlock()

    guard !snapshotChunks.isEmpty else { return [] }
    let nDocs = Double(snapshotChunks.count)
    let k1 = 1.5
    let b = 0.75

    var scores: [Int: Double] = [:]
    for (term, qCount) in queryTF {
      guard let postingList = snapshotPostings[term], !postingList.isEmpty else { continue }
      let df = Double(postingList.count)
      // BM25+ 系非負 IDF: 小規模コーパス（1〜3 チャンク）でもスコアが 0 以下に潰れない。
      let idf = log((nDocs - df + 0.5) / (df + 0.5) + 1.0)
      let qWeight = 1.0 + log(Double(qCount))
      for item in postingList {
        let dl = Double(snapshotChunks[item.chunkIndex].tokenCount)
        let tf = Double(item.tf)
        let denom = tf + k1 * (1.0 - b + b * (dl / avgDL))
        let contribution = idf * qWeight * (tf * (k1 + 1.0)) / denom
        scores[item.chunkIndex, default: 0.0] += contribution
      }
    }

    guard !scores.isEmpty else { return [] }
    let ranked = scores.sorted { lhs, rhs in
      if abs(lhs.value - rhs.value) > 1e-9 {
        return lhs.value > rhs.value
      }
      let lc = snapshotChunks[lhs.key]
      let rc = snapshotChunks[rhs.key]
      if lc.displayPath != rc.displayPath {
        return lc.displayPath < rc.displayPath
      }
      return lc.startLine < rc.startLine
    }

    var results: [RAGCitation] = []
    var usedChars = 0
    for (chunkIdx, score) in ranked {
      guard results.count < resolvedTopK else { break }
      let ch = snapshotChunks[chunkIdx]
      let remaining = resolvedMaxChars - usedChars
      if remaining < 120 && !results.isEmpty {
        break
      }
      let trimmedBody =
        ch.content.count > remaining
        ? String(ch.content.prefix(max(120, remaining))) + "…"
        : ch.content
      usedChars += trimmedBody.count
      results.append(
        RAGCitation(
          index: results.count + 1,
          path: ch.displayPath,
          absolutePath: ch.absolutePath,
          startLine: ch.startLine,
          endLine: ch.endLine,
          score: (score * 1000.0).rounded() / 1000.0,
          snippet: trimmedBody
        )
      )
    }
    return results
  }

  // チャット要求にローカル RAG コンテキストを自動注入し、更新済みリクエストと引用一覧を返す。
  public func augmentChatRequest(
    _ request: ChatCompletionRequest,
    overrideSettings: LocalRAGSettings? = nil
  ) -> (request: ChatCompletionRequest, citations: [RAGCitation]) {
    let activeSettings = overrideSettings ?? currentSettings()
    let shouldUseRAG: Bool
    if let explicit = request.useRag {
      shouldUseRAG = explicit
    } else {
      shouldUseRAG = activeSettings.enabled && !activeSettings.folders.isEmpty
    }
    guard shouldUseRAG, !activeSettings.folders.isEmpty else {
      return (request, [])
    }

    // 最新のユーザー発言から検索クエリを抽出する。
    guard
      let latestUserText = request.messages.reversed()
        .first(where: { $0.role == "user" })?
        .content
        .trimmingCharacters(in: .whitespacesAndNewlines),
      !latestUserText.isEmpty
    else {
      return (request, [])
    }

    let citations = search(
      query: latestUserText,
      topK: request.ragTopK ?? activeSettings.topK,
      maxContextChars: activeSettings.maxContextChars,
      autoReindexIfNeeded: true
    )
    guard !citations.isEmpty else {
      return (request, [])
    }

    let contextBlock = Self.formatContextBlock(citations: citations)
    var updatedMessages = request.messages
    if let sysIdx = updatedMessages.firstIndex(where: { $0.role == "system" }) {
      let existing = updatedMessages[sysIdx].content.trimmingCharacters(
        in: .whitespacesAndNewlines
      )
      let merged = existing.isEmpty ? contextBlock : existing + "\n\n" + contextBlock
      updatedMessages[sysIdx] = OpenAIChatMessage(role: "system", content: merged)
    } else {
      updatedMessages.insert(OpenAIChatMessage(role: "system", content: contextBlock), at: 0)
    }

    let augmented = ChatCompletionRequest(
      model: request.model,
      messages: updatedMessages,
      temperature: request.temperature,
      topP: request.topP,
      topK: request.topK,
      minP: request.minP,
      presencePenalty: request.presencePenalty,
      frequencyPenalty: request.frequencyPenalty,
      repetitionPenalty: request.repetitionPenalty,
      maxTokens: request.maxTokens,
      maxCompletionTokens: request.maxCompletionTokens,
      stream: request.stream,
      streamOptions: request.streamOptions,
      stop: request.stop,
      seed: request.seed,
      reasoningEffort: request.reasoningEffort,
      enableThinking: request.enableThinking,
      tools: request.tools,
      toolChoice: request.toolChoice,
      responseFormat: request.responseFormat,
      useRag: request.useRag,
      ragTopK: request.ragTopK
    )
    return (augmented, citations)
  }

  public static func formatContextBlock(citations: [RAGCitation]) -> String {
    var lines: [String] = [
      "<local_context>",
      "以下はユーザーのローカルフォルダから検索された関連資料です。回答に該当箇所を利用する場合は、対応する参照番号（例: [1], [2]）を明記し、資料に記載のない事実を推測で補わないでください。",
    ]
    for c in citations {
      lines.append("")
      lines.append("[\(c.index)] \(c.path):\(c.startLine)-\(c.endLine)")
      lines.append(c.snippet)
    }
    lines.append("</local_context>")
    return lines.joined(separator: "\n")
  }

  private func buildChunks(
    text: String,
    displayPath: String,
    absolutePath: String
  ) -> [IndexedChunk] {
    let normalized = text.replacingOccurrences(of: "\r\n", with: "\n")
    let rawLines = normalized.components(separatedBy: "\n")
    guard !rawLines.isEmpty else { return [] }

    let pathTokens = LocalRAGTokenizer.tokenize(displayPath)
    var out: [IndexedChunk] = []
    var startIdx = 0

    while startIdx < rawLines.count {
      var endIdx = startIdx
      var charCount = 0
      var buf: [String] = []

      while endIdx < rawLines.count {
        let line = rawLines[endIdx]
        let added = line.count + (buf.isEmpty ? 0 : 1)
        if !buf.isEmpty && charCount + added > maxChunkChars {
          break
        }
        buf.append(line)
        charCount += added
        endIdx += 1
        if charCount >= maxChunkChars {
          break
        }
      }

      let chunkText = buf.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
      if !chunkText.isEmpty {
        let bodyTokens = LocalRAGTokenizer.tokenize(chunkText)
        var freqs: [String: Int] = [:]
        for t in bodyTokens {
          freqs[t, default: 0] += 1
        }
        // ファイル名・パス由来のトークンも軽く加点してファイル名検索を支援する。
        for t in pathTokens {
          freqs[t, default: 0] += 2
        }
        let tokCount = max(1, bodyTokens.count + pathTokens.count * 2)
        out.append(
          IndexedChunk(
            displayPath: displayPath,
            absolutePath: absolutePath,
            startLine: startIdx + 1,
            endLine: endIdx,
            content: chunkText,
            tokenCount: tokCount,
            termFreqs: freqs
          )
        )
      }

      if endIdx >= rawLines.count {
        break
      }
      let nextStart = max(startIdx + 1, endIdx - chunkOverlapLines)
      startIdx = nextStart
    }
    return out
  }

  private static func isSupportedTextFile(url: URL) -> Bool {
    let ext = url.pathExtension.lowercased()
    if !ext.isEmpty {
      return allowedExtensions.contains(ext)
    }
    let name = url.lastPathComponent.lowercased()
    return allowedBasenames.contains(name)
  }

  private static func looksBinary(_ data: Data) -> Bool {
    let inspectCount = min(data.count, 4096)
    for byte in data.prefix(inspectCount) {
      if byte == 0 { return true }
    }
    return false
  }
}
