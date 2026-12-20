import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameWeights
import Foundation
import Testing

private final class MockChatEngine: ChatInferenceBackend, @unchecked Sendable {
  let modelId: String
  let backendDescription: String
  let emittedPieces: [String]
  let startsInsideThink: Bool
  private let lock = NSLock()
  private(set) var eventsEmittedBeforeStop = 0

  init(
    modelId: String = "Qwen4-35B-A3B",
    backendDescription: String = "Mock Backend",
    emittedPieces: [String] = ["<th", "ink>", "Step 1.", "</thi", "nk>", "Hello", " world!"],
    startsInsideThink: Bool = false
  ) {
    self.modelId = modelId
    self.backendDescription = backendDescription
    self.emittedPieces = emittedPieces
    self.startsInsideThink = startsInsideThink
  }

  func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    var parser = ReasoningContentParser(startsInsideThink: startsInsideThink)
    var reasoning = ""
    var content = ""
    var count = 0
    var cancelled = false

    for piece in emittedPieces {
      let chunks = parser.push(piece)
      for chunk in chunks {
        if let r = chunk.reasoning { reasoning += r }
        if let c = chunk.content { content += c }
        count += 1
        let keepGoing = try onEvent(
          GenerationEvent(reasoningDelta: chunk.reasoning, contentDelta: chunk.content)
        )
        if !keepGoing {
          cancelled = true
          break
        }
      }
      if cancelled { break }
    }

    if !cancelled {
      for chunk in parser.flush() {
        if let r = chunk.reasoning { reasoning += r }
        if let c = chunk.content { content += c }
        count += 1
        _ = try onEvent(
          GenerationEvent(reasoningDelta: chunk.reasoning, contentDelta: chunk.content)
        )
      }
    }

    lock.lock()
    eventsEmittedBeforeStop = count
    lock.unlock()

    return GenerationSummary(
      promptTokens: 12,
      completionTokens: count,
      finishReason: cancelled ? "cancelled" : "stop",
      fullReasoning: reasoning.isEmpty ? nil : reasoning,
      fullContent: content
    )
  }
}

private func tinyQwen4FixtureDir() -> URL {
  let thisFile = URL(fileURLWithPath: #filePath)
  let testsDir = thisFile.deletingLastPathComponent().deletingLastPathComponent()
  return
    testsDir
    .appendingPathComponent("AmatsubameModelTests")
    .appendingPathComponent("Fixtures")
    .appendingPathComponent("tiny-qwen4")
}

private func splitHTTPResponse(_ raw: Data) -> (header: String, body: Data)? {
  let sep = Data("\r\n\r\n".utf8)
  guard let range = raw.range(of: sep) else { return nil }
  let head = String(data: raw[..<range.lowerBound], encoding: .utf8) ?? ""
  return (head, Data(raw[range.upperBound...]))
}

@Suite("OpenAI API Server, Reasoning Parser & SSE Streaming Tests")
struct OpenAIServerTests {
  // MARK: - ReasoningContentParser

  @Test("ReasoningContentParser splits <think>...</think> even when fragmented char-by-char")
  func testReasoningParserFragmentedStreaming() {
    let full = "<think>First thought.\nSecond.</think>Final answer!"
    var parser = ReasoningContentParser(startsInsideThink: false)
    var reasoning = ""
    var content = ""

    for ch in full {
      for chunk in parser.push(String(ch)) {
        if let r = chunk.reasoning { reasoning += r }
        if let c = chunk.content { content += c }
      }
    }
    for chunk in parser.flush() {
      if let r = chunk.reasoning { reasoning += r }
      if let c = chunk.content { content += c }
    }

    #expect(reasoning == "First thought.\nSecond.")
    #expect(content == "Final answer!")
  }

  @Test("ReasoningContentParser handles startsInsideThink=true and plain text without tags")
  func testReasoningParserStartsInsideAndPlain() {
    let withImplicitOpen = ReasoningContentParser.split(
      "plan A</think>Result A",
      startsInsideThink: true
    )
    #expect(withImplicitOpen.reasoning == "plan A")
    #expect(withImplicitOpen.content == "Result A")

    let plain = ReasoningContentParser.split("Just plain text <not-a-tag>.")
    #expect(plain.reasoning == nil)
    #expect(plain.content == "Just plain text <not-a-tag>.")
  }

  // MARK: - HTTPParser & OpenAIRouter

  @Test("OpenAIRouter serves /health, /v1/models, CORS, and proper 400/404/405 errors")
  func testRouterEndpointsAndErrorHandling() throws {
    let engine = MockChatEngine()
    let router = OpenAIRouter(engine: engine)

    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    let (healthHead, healthBody) = invoke(HTTPRequest(method: "GET", path: "/health"))
    #expect(healthHead.contains("200 OK"))
    let health = try JSONDecoder().decode(HealthResponse.self, from: healthBody)
    #expect(health.status == "ok")
    #expect(health.model == "Qwen4-35B-A3B")

    let (modelsHead, modelsBody) = invoke(HTTPRequest(method: "GET", path: "/v1/models"))
    #expect(modelsHead.contains("200 OK"))
    let models = try JSONDecoder().decode(ModelListResponse.self, from: modelsBody)
    #expect(models.data.first?.id == "Qwen4-35B-A3B")

    let (corsHead, _) = invoke(HTTPRequest(method: "OPTIONS", path: "/v1/chat/completions"))
    #expect(corsHead.contains("204 No Content"))
    #expect(corsHead.contains("Access-Control-Allow-Origin: *"))

    let (notFoundHead, _) = invoke(HTTPRequest(method: "GET", path: "/v1/unknown"))
    #expect(notFoundHead.contains("404 Not Found"))

    let (wrongMethodHead, _) = invoke(HTTPRequest(method: "GET", path: "/v1/chat/completions"))
    #expect(wrongMethodHead.contains("405 Method Not Allowed"))

    let (badJSONHead, _) = invoke(
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: Data("{bad".utf8))
    )
    #expect(badJSONHead.contains("400 Bad Request"))
  }

  @Test("OpenAIRouter handles non-streaming and SSE streaming chat completions with cancellation")
  func testChatCompletionsNonStreamSSEAndCancellation() throws {
    let engine = MockChatEngine()
    let router = OpenAIRouter(engine: engine)

    // 1. Non-streaming (stream: false)
    let nonStreamReq = ChatCompletionRequest(
      model: "Qwen4-35B-A3B",
      messages: [OpenAIChatMessage(role: "user", content: "Hi")],
      stream: false
    )
    var rawNonStream = Data()
    router.handle(
      request: HTTPRequest(
        method: "POST",
        path: "/v1/chat/completions",
        body: try JSONEncoder().encode(nonStreamReq)
      )
    ) { chunk in
      rawNonStream.append(chunk)
      return true
    }
    let (nsHead, nsBody) = try #require(splitHTTPResponse(rawNonStream))
    #expect(nsHead.contains("200 OK"))
    let resp = try JSONDecoder().decode(ChatCompletionResponse.self, from: nsBody)
    #expect(resp.choices.first?.message.reasoningContent == "Step 1.")
    #expect(resp.choices.first?.message.content == "Hello world!")
    #expect(resp.usage.promptTokens == 12)
    #expect(resp.usage.completionTokens > 0)

    // 2. SSE streaming (stream: true)
    let streamReq = ChatCompletionRequest(
      model: "Qwen4-35B-A3B",
      messages: [OpenAIChatMessage(role: "user", content: "Hi")],
      stream: true
    )
    var frames: [String] = []
    router.handle(
      request: HTTPRequest(
        method: "POST",
        path: "/v1/chat/completions",
        body: try JSONEncoder().encode(streamReq)
      )
    ) { chunk in
      frames.append(String(decoding: chunk, as: UTF8.self))
      return true
    }
    #expect(frames.first?.contains("text/event-stream") == true)
    #expect(frames.last == "data: [DONE]\n\n")

    var streamedReasoning = ""
    var streamedContent = ""
    var sawFinishStop = false
    for frame in frames.dropFirst() where frame.hasPrefix("data: ") && !frame.contains("[DONE]") {
      let jsonStr = String(frame.dropFirst(6)).trimmingCharacters(in: .whitespacesAndNewlines)
      let chunk = try JSONDecoder().decode(ChatCompletionChunk.self, from: Data(jsonStr.utf8))
      if let r = chunk.choices.first?.delta.reasoningContent { streamedReasoning += r }
      if let c = chunk.choices.first?.delta.content { streamedContent += c }
      if chunk.choices.first?.finishReason == "stop" { sawFinishStop = true }
    }
    #expect(streamedReasoning == "Step 1.")
    #expect(streamedContent == "Hello world!")
    #expect(sawFinishStop)

    // 3. クライアント切断キャンセル: 3 チャンク目で writeChunk が false を返したら即座に停止
    var writes = 0
    router.handle(
      request: HTTPRequest(
        method: "POST",
        path: "/v1/chat/completions",
        body: try JSONEncoder().encode(streamReq)
      )
    ) { _ in
      writes += 1
      return writes < 3
    }
    #expect(engine.eventsEmittedBeforeStop == 1)
  }

  // MARK: - 実 TCP ループバック結合テスト（Tiny Qwen4 + OpenAIHTTPServer）

  @Test("OpenAIHTTPServer serves live HTTP & SSE requests over TCP loopback with Tiny Qwen4")
  func testLiveTCPLoopbackWithTinyQwen4() throws {
    let fixtureDir = tinyQwen4FixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let model = try Qwen4Model(config: config, from: store, backend: CPUBackend())
    let engine = Qwen4ChatEngine(modelId: "tiny-qwen4", model: model, tokenizer: nil)
    let router = OpenAIRouter(engine: engine)

    // port = 0 で OS に空きエフェメラルポートを割り当てさせ、並列 CI でも衝突しないようにする。
    let server = try OpenAIHTTPServer(host: "127.0.0.1", port: 0, router: router)
    server.startInBackground()
    defer { server.stop() }
    #expect(server.actualPort > 0)

    // 1. GET /health
    let healthReq = Data("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n".utf8)
    let healthRaw = try OpenAIHTTPServer.sendRawHTTPRequest(
      port: server.actualPort,
      rawRequest: healthReq
    )
    let (healthHead, healthBody) = try #require(splitHTTPResponse(healthRaw))
    #expect(healthHead.contains("200 OK"))
    let health = try JSONDecoder().decode(HealthResponse.self, from: healthBody)
    #expect(health.model == "tiny-qwen4")

    // 2. POST /v1/chat/completions (stream: true SSE)
    let chatPayload = try JSONEncoder().encode(
      ChatCompletionRequest(
        model: "tiny-qwen4",
        messages: [OpenAIChatMessage(role: "user", content: "Hello")],
        temperature: 0.0,
        maxTokens: 3,
        stream: true
      )
    )
    let postHead =
      "POST /v1/chat/completions HTTP/1.1\r\n"
      + "Host: localhost\r\n"
      + "Content-Type: application/json\r\n"
      + "Content-Length: \(chatPayload.count)\r\n\r\n"
    var postRaw = Data(postHead.utf8)
    postRaw.append(chatPayload)

    let sseRaw = try OpenAIHTTPServer.sendRawHTTPRequest(
      port: server.actualPort,
      rawRequest: postRaw
    )
    let (sseHead, sseBody) = try #require(splitHTTPResponse(sseRaw))
    #expect(sseHead.contains("200 OK"))
    #expect(sseHead.contains("text/event-stream"))
    let sseText = String(decoding: sseBody, as: UTF8.self)
    #expect(sseText.contains("data: [DONE]"))
    #expect(sseText.contains("chat.completion.chunk"))
  }

  @Test("Web GUI (GET / and GET /index.html) and live GET /api/metrics telemetry work over HTTP")
  func testWebGUIAndLiveMetricsEndpoint() throws {
    let fixtureDir = tinyQwen4FixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let model = try Qwen4Model(config: config, from: store, backend: CPUBackend())
    let engine = Qwen4ChatEngine(
      modelId: "tiny-qwen4",
      model: model,
      tokenizer: nil,
      kvPrecision: .int8Block32,
      kvPageSize: 8
    )
    let router = OpenAIRouter(engine: engine)
    let server = try OpenAIHTTPServer(host: "127.0.0.1", port: 0, router: router)
    server.startInBackground()
    defer { server.stop() }

    // 1. GET / が HTML Web GUI を返すこと
    let rootRaw = try OpenAIHTTPServer.sendRawHTTPRequest(
      port: server.actualPort,
      rawRequest: Data("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n".utf8)
    )
    let (rootHead, rootBody) = try #require(splitHTTPResponse(rootRaw))
    #expect(rootHead.contains("200 OK"))
    #expect(rootHead.contains("text/html; charset=utf-8"))
    let html = String(decoding: rootBody, as: UTF8.self)
    #expect(html.contains("<!DOCTYPE html>"))
    #expect(html.contains("/api/metrics"))
    #expect(html.contains("/v1/chat/completions"))
    #expect(html.contains("reasoning_content"))

    // 2. POST / は 405 Method Not Allowed
    let postRootRaw = try OpenAIHTTPServer.sendRawHTTPRequest(
      port: server.actualPort,
      rawRequest: Data("POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n".utf8)
    )
    let (postRootHead, _) = try #require(splitHTTPResponse(postRootRaw))
    #expect(postRootHead.contains("405 Method Not Allowed"))

    // 3. 推論前の GET /api/metrics
    let mBeforeRaw = try OpenAIHTTPServer.sendRawHTTPRequest(
      port: server.actualPort,
      rawRequest: Data("GET /api/metrics HTTP/1.1\r\nHost: localhost\r\n\r\n".utf8)
    )
    let (mBeforeHead, mBeforeBody) = try #require(splitHTTPResponse(mBeforeRaw))
    #expect(mBeforeHead.contains("200 OK"))
    let before = try JSONDecoder().decode(ServerMetricsSnapshot.self, from: mBeforeBody)
    #expect(before.model == "tiny-qwen4")
    #expect(before.kvPrecision == "q8")
    #expect(before.totalRequests == 0)

    // 4. 推論リクエストを実行し、GET /api/metrics に速度・トークン数・KV バイト数が反映されること
    let chatPayload = try JSONEncoder().encode(
      ChatCompletionRequest(
        model: "tiny-qwen4",
        messages: [OpenAIChatMessage(role: "user", content: "Ping")],
        temperature: 0.0,
        maxTokens: 4,
        stream: false
      )
    )
    let postHead =
      "POST /v1/chat/completions HTTP/1.1\r\n"
      + "Host: localhost\r\n"
      + "Content-Type: application/json\r\n"
      + "Content-Length: \(chatPayload.count)\r\n\r\n"
    var postRaw = Data(postHead.utf8)
    postRaw.append(chatPayload)
    _ = try OpenAIHTTPServer.sendRawHTTPRequest(port: server.actualPort, rawRequest: postRaw)

    let mAfterRaw = try OpenAIHTTPServer.sendRawHTTPRequest(
      port: server.actualPort,
      rawRequest: Data("GET /api/metrics HTTP/1.1\r\nHost: localhost\r\n\r\n".utf8)
    )
    let (_, mAfterBody) = try #require(splitHTTPResponse(mAfterRaw))
    let after = try JSONDecoder().decode(ServerMetricsSnapshot.self, from: mAfterBody)
    #expect(after.totalRequests == 1)
    #expect(after.totalCompletionTokens > 0)
    #expect(after.totalPromptTokens > 0)
    #expect(after.lastKVCacheBytes > 0)
    #expect(after.lastDecodeTokensPerSec >= 0)
    #expect(after.sparse != nil)
  }
}
