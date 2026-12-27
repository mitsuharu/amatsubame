import AmatsubameCore
import AmatsubameModel
import Foundation
import Testing

@testable import AmatsubameServer

private final class RAGCaptureMockEngine: ChatInferenceBackend, @unchecked Sendable {
  let modelId: String = "mock-rag-qwen4"
  let backendDescription: String = "mock-cpu"
  let lock = NSLock()
  var lastCapturedMessages: [OpenAIChatMessage] = []

  func metricsSnapshot() -> ServerMetricsSnapshot {
    ServerMetricsSnapshot(model: modelId, backend: backendDescription)
  }

  func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    try streamChatCompletion(request: request, cancellationToken: nil, onEvent: onEvent)
  }

  func streamChatCompletion(
    request: ChatCompletionRequest,
    cancellationToken _: InferenceCancellationToken?,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    lock.lock()
    lastCapturedMessages = request.messages
    lock.unlock()

    let reply = "参照 [1] によると、Vulkan サブアロケーションは 64 MiB スラブです。"
    _ = try onEvent(GenerationEvent(contentDelta: reply))
    return GenerationSummary(
      promptTokens: 32,
      completionTokens: 16,
      finishReason: "stop",
      fullReasoning: nil,
      fullContent: reply,
      toolCalls: []
    )
  }
}

private func makeTempRAGDir(prefix: String) throws -> URL {
  let dir = FileManager.default.temporaryDirectory
    .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  return dir
}

private func parseHTTPJSONBody<T: Decodable>(_ rawResponse: Data, as type: T.Type) throws -> (
  statusLine: String, body: T
) {
  let sep = Data("\r\n\r\n".utf8)
  let range = try #require(rawResponse.range(of: sep))
  let headStr = String(decoding: rawResponse[..<range.lowerBound], as: UTF8.self)
  let statusLine = headStr.components(separatedBy: "\r\n").first ?? ""
  let bodyData = Data(rawResponse[range.upperBound...])
  let decoded = try JSONDecoder().decode(type, from: bodyData)
  return (statusLine, decoded)
}

@Suite("Phase 19-3 Lightweight Local Folder RAG (BM25 + Citations + API)")
struct Phase19LocalRAGTests {
  @Test("LocalRAGTokenizer が英語 camelCase/snake_case と日本語バイグラムを抽出する")
  func tokenizerEnglishAndJapanese() {
    let tokens = LocalRAGTokenizer.tokenize("VulkanBackend の state_arena_pool で状態バッファ管理")
    #expect(tokens.contains("vulkanbackend"))
    #expect(tokens.contains("vulkan"))
    #expect(tokens.contains("backend"))
    #expect(tokens.contains("state_arena_pool"))
    #expect(tokens.contains("state"))
    #expect(tokens.contains("arena"))
    #expect(tokens.contains("pool"))
    #expect(tokens.contains("状態"))
    #expect(tokens.contains("態バ"))
    #expect(tokens.contains("バッ"))
    #expect(tokens.contains("ッフ"))
    #expect(tokens.contains("ファ"))
    #expect(tokens.contains("ァ管"))
    #expect(tokens.contains("管理"))
  }

  @Test("日本語・英語混在コーパスで BM25 が関連文書を正しく上位ランクし、行番号付き引用を返す")
  func bm25RankingJapaneseAndEnglish() throws {
    let dir = try makeTempRAGDir(prefix: "amatsubame-rag-rank")
    defer { try? FileManager.default.removeItem(at: dir) }

    try """
    # Vulkan 状態バッファ管理
    初回 Prefill では GDN 30 層と KV 10 層の状態バッファを
    64 MiB の専用 VRAM スラブへサブアロケーションします。
    StateArenaFreeList は Best-Fit と隣接結合で断片化を防ぎます。
    """.write(to: dir.appendingPathComponent("state_arena.md"), atomically: false, encoding: .utf8)

    try """
    # ローカル HTTP サーバー設定
    amatsubame serve は OpenAI 互換 API と Keep-Alive に対応します。
    デフォルトポートは 8080 です。
    """.write(to: dir.appendingPathComponent("server_guide.md"), atomically: false, encoding: .utf8)

    let store = LocalRAGStore(
      settings: LocalRAGSettings(enabled: true, folders: [dir.path], topK: 2, maxContextChars: 4000)
    )
    let st = store.reindex()
    #expect(st.fileCount == 2)
    #expect(st.chunkCount >= 2)
    #expect(st.warnings.isEmpty)

    let jaHits = store.search(query: "状態バッファのサブアロケーションと断片化")
    #expect(!jaHits.isEmpty)
    #expect(jaHits[0].path == "state_arena.md")
    #expect(jaHits[0].startLine == 1)
    #expect(jaHits[0].endLine >= 4)
    #expect(jaHits[0].index == 1)
    #expect(jaHits[0].score > 0)

    let enHits = store.search(query: "Keep-Alive port 8080")
    #expect(!enHits.isEmpty)
    #expect(enHits[0].path == "server_guide.md")
  }

  @Test("増分 mtime キャッシュ・非対象ディレクトリ除外・バイナリ/サイズ制限・シンボリックリンク脱出防御が機能する")
  func incrementalCacheAndSecurityFilters() throws {
    let dir = try makeTempRAGDir(prefix: "amatsubame-rag-sec")
    let outsideDir = try makeTempRAGDir(prefix: "amatsubame-rag-outside")
    defer {
      try? FileManager.default.removeItem(at: dir)
      try? FileManager.default.removeItem(at: outsideDir)
    }

    let noteURL = dir.appendingPathComponent("notes.txt")
    try "Initial local note about Cooperative Matrix.\n".write(
      to: noteURL, atomically: false, encoding: .utf8
    )

    // .git / node_modules / hidden / binary / oversized はすべて除外されるべき。
    let gitDir = dir.appendingPathComponent(".git", isDirectory: true)
    let nmDir = dir.appendingPathComponent("node_modules", isDirectory: true)
    try FileManager.default.createDirectory(at: gitDir, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: nmDir, withIntermediateDirectories: true)
    try "secret git object".write(
      to: gitDir.appendingPathComponent("config.txt"), atomically: false, encoding: .utf8)
    try "ignored package".write(
      to: nmDir.appendingPathComponent("index.js"), atomically: false, encoding: .utf8)
    try "hidden secret".write(
      to: dir.appendingPathComponent(".hidden.txt"), atomically: false, encoding: .utf8)
    try Data([0x50, 0x4B, 0x00, 0x04, 0x41, 0x42]).write(
      to: dir.appendingPathComponent("fake.txt")
    )
    try String(repeating: "A", count: 8000).write(
      to: dir.appendingPathComponent("oversized.txt"), atomically: false, encoding: .utf8)

    // ルート外ファイルへのシンボリックリンク（作成権限がある環境でのみ検証）
    let secretOutside = outsideDir.appendingPathComponent("secret.txt")
    try "OUTSIDE_SECRET_TOKEN_XYZ".write(to: secretOutside, atomically: false, encoding: .utf8)
    let linkURL = dir.appendingPathComponent("escape_link.txt")
    _ = try? FileManager.default.createSymbolicLink(at: linkURL, withDestinationURL: secretOutside)

    let store = LocalRAGStore(
      settings: LocalRAGSettings(enabled: true, folders: [dir.path]),
      maxFileBytes: 4096
    )

    let st1 = store.reindex()
    #expect(st1.fileCount == 1)
    #expect(store.lastReindexReadFileCount == 1)
    #expect(store.search(query: "OUTSIDE_SECRET_TOKEN_XYZ").isEmpty)
    #expect(store.search(query: "secret git object").isEmpty)

    // 未変更時の再インデックスはファイル再読み込み 0（mtime + size キャッシュヒット）
    let st2 = store.reindex()
    #expect(st2.fileCount == 1)
    #expect(store.lastReindexReadFileCount == 0)

    // ファイル更新時は変更分のみ再読み込みして新キーワードがヒットする
    try "Updated note about Blackwell MXFP4 quantization.\n".write(
      to: noteURL, atomically: false, encoding: .utf8
    )
    let st3 = store.reindex()
    #expect(st3.fileCount == 1)
    #expect(store.lastReindexReadFileCount == 1)
    let hits = store.search(query: "Blackwell MXFP4")
    #expect(!hits.isEmpty)
    #expect(hits[0].path == "notes.txt")
  }

  @Test("OpenAIRouter の /api/rag/* と /v1/chat/completions（非ストリーム・SSE）がコンテキスト注入と引用返却を行う")
  func routerEndpointsAndChatInjection() throws {
    let dir = try makeTempRAGDir(prefix: "amatsubame-rag-http")
    defer { try? FileManager.default.removeItem(at: dir) }

    try """
    # SubAllocation Spec
    The Vulkan .state arena allocates 64 MiB slabs using StateArenaFreeList.
    """.write(to: dir.appendingPathComponent("spec.md"), atomically: false, encoding: .utf8)

    let engine = RAGCaptureMockEngine()
    let router = OpenAIRouter(engine: engine)

    // 1. POST /api/rag/settings
    let settingsPayload = try JSONEncoder().encode(
      LocalRAGSettings(enabled: true, folders: [dir.path], topK: 3, maxContextChars: 3000)
    )
    var settingsResp = Data()
    router.handle(
      request: HTTPRequest(method: "POST", path: "/api/rag/settings", body: settingsPayload)
    ) { chunk in
      settingsResp.append(chunk)
      return true
    }
    let parsedSettings = try parseHTTPJSONBody(settingsResp, as: RAGIndexStatus.self)
    #expect(parsedSettings.statusLine.contains("200 OK"))
    #expect(parsedSettings.body.enabled)
    #expect(parsedSettings.body.fileCount == 1)
    #expect(parsedSettings.body.chunkCount >= 1)

    // 2. POST /api/rag/search
    let searchPayload = try JSONEncoder().encode(RAGSearchRequest(query: "64 MiB slabs", topK: 2))
    var searchResp = Data()
    router.handle(
      request: HTTPRequest(method: "POST", path: "/api/rag/search", body: searchPayload)
    ) { chunk in
      searchResp.append(chunk)
      return true
    }
    let parsedSearch = try parseHTTPJSONBody(searchResp, as: RAGSearchResponse.self)
    #expect(parsedSearch.statusLine.contains("200 OK"))
    #expect(parsedSearch.body.citations.count == 1)
    #expect(parsedSearch.body.citations[0].path == "spec.md")

    // 3. POST /v1/chat/completions (non-streaming) -> システムコンテキスト注入＋citations 返却
    let chatPayload = try JSONEncoder().encode(
      ChatCompletionRequest(
        model: "mock-rag-qwen4",
        messages: [
          OpenAIChatMessage(role: "system", content: "親切に答えてください。"),
          OpenAIChatMessage(role: "user", content: "StateArenaFreeList のスラブサイズは？"),
        ],
        stream: false
      )
    )
    var chatResp = Data()
    router.handle(
      request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: chatPayload)
    ) { chunk in
      chatResp.append(chunk)
      return true
    }
    let parsedChat = try parseHTTPJSONBody(chatResp, as: ChatCompletionResponse.self)
    #expect(parsedChat.statusLine.contains("200 OK"))
    let citations = try #require(parsedChat.body.citations)
    #expect(citations.count == 1)
    #expect(citations[0].path == "spec.md")

    engine.lock.lock()
    let captured = engine.lastCapturedMessages
    engine.lock.unlock()
    #expect(captured.first?.role == "system")
    #expect(captured.first?.content.contains("<local_context>") == true)
    #expect(captured.first?.content.contains("64 MiB slabs") == true)

    // 4. POST /v1/chat/completions (SSE streaming) -> 最終チャンクに citations が含まれる
    let ssePayload = try JSONEncoder().encode(
      ChatCompletionRequest(
        model: "mock-rag-qwen4",
        messages: [OpenAIChatMessage(role: "user", content: "StateArenaFreeList とは")],
        stream: true
      )
    )
    var sseResp = Data()
    router.handle(
      request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: ssePayload)
    ) { chunk in
      sseResp.append(chunk)
      return true
    }
    let sseText = String(decoding: sseResp, as: UTF8.self)
    #expect(sseText.contains("\"citations\""))
    #expect(sseText.contains("spec.md"))
    #expect(sseText.contains("data: [DONE]"))

    // 5. use_rag: false 明示時は注入・引用とも無効化される
    let disabledPayload = try JSONEncoder().encode(
      ChatCompletionRequest(
        model: "mock-rag-qwen4",
        messages: [OpenAIChatMessage(role: "user", content: "StateArenaFreeList とは")],
        stream: false,
        useRag: false
      )
    )
    var disabledResp = Data()
    router.handle(
      request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: disabledPayload)
    ) { chunk in
      disabledResp.append(chunk)
      return true
    }
    let parsedDisabled = try parseHTTPJSONBody(disabledResp, as: ChatCompletionResponse.self)
    #expect(parsedDisabled.body.citations == nil)
    engine.lock.lock()
    let capturedDisabled = engine.lastCapturedMessages
    engine.lock.unlock()
    #expect(capturedDisabled.count == 1)
    #expect(capturedDisabled[0].role == "user")
  }
}
