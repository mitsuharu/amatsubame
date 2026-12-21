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
    let activeTools = (request.toolChoice == .string("none")) ? [] : (request.tools ?? [])
    var toolParser = ToolCallStreamParser(tools: activeTools)
    var reasoning = ""
    var content = ""
    var toolCalls: [OpenAIToolCall] = []
    var count = 0
    var cancelled = false

    func forwardContent(_ text: String) throws -> Bool {
      if !activeTools.isEmpty {
        for tc in toolParser.push(text) {
          if let c = tc.content {
            content += c
            count += 1
            if !(try onEvent(GenerationEvent(contentDelta: c))) { return false }
          }
          if let call = tc.toolCall {
            let idx = toolCalls.count
            toolCalls.append(call)
            count += 1
            let delta = OpenAIToolCallDelta(
              index: idx,
              id: call.id,
              type: call.type,
              function: OpenAIFunctionCallDelta(
                name: call.function.name,
                arguments: call.function.arguments
              )
            )
            if !(try onEvent(GenerationEvent(toolCallDelta: delta))) { return false }
          }
        }
        return true
      } else {
        content += text
        count += 1
        return try onEvent(GenerationEvent(contentDelta: text))
      }
    }

    for piece in emittedPieces {
      let chunks = parser.push(piece)
      for chunk in chunks {
        if let r = chunk.reasoning {
          reasoning += r
          count += 1
          if !(try onEvent(GenerationEvent(reasoningDelta: r))) {
            cancelled = true
            break
          }
        }
        if let c = chunk.content {
          if !(try forwardContent(c)) {
            cancelled = true
            break
          }
        }
      }
      if cancelled { break }
    }

    if !cancelled {
      for chunk in parser.flush() {
        if let r = chunk.reasoning {
          reasoning += r
          count += 1
          _ = try onEvent(GenerationEvent(reasoningDelta: r))
        }
        if let c = chunk.content {
          _ = try forwardContent(c)
        }
      }
      if !activeTools.isEmpty {
        for tc in toolParser.flush() {
          if let c = tc.content {
            content += c
            count += 1
            _ = try onEvent(GenerationEvent(contentDelta: c))
          }
          if let call = tc.toolCall {
            let idx = toolCalls.count
            toolCalls.append(call)
            count += 1
            let delta = OpenAIToolCallDelta(
              index: idx,
              id: call.id,
              type: call.type,
              function: OpenAIFunctionCallDelta(
                name: call.function.name,
                arguments: call.function.arguments
              )
            )
            _ = try onEvent(GenerationEvent(toolCallDelta: delta))
          }
        }
      }
    }

    lock.lock()
    eventsEmittedBeforeStop = count
    lock.unlock()

    let finishReason: String
    if cancelled {
      finishReason = "cancelled"
    } else if !toolCalls.isEmpty {
      finishReason = "tool_calls"
    } else {
      finishReason = "stop"
    }

    return GenerationSummary(
      promptTokens: 12,
      completionTokens: count,
      finishReason: finishReason,
      fullReasoning: reasoning.isEmpty ? nil : reasoning,
      fullContent: content,
      toolCalls: toolCalls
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

  // MARK: - DeepSeek Harness (`dsh`) & OpenAI Tool Calling

  @Test("ToolCallStreamParser parses both Qwen4 XML and JSON tool calls across char boundaries")
  func testToolCallStreamParserXMLAndJSON() throws {
    let weatherTool = OpenAITool(
      function: OpenAIFunctionDefinition(
        name: "run_shell",
        description: "Run command",
        parameters: .object([
          "type": .string("object"),
          "properties": .object([
            "cmd": .object(["type": .string("string")]),
            "timeout": .object(["type": .string("integer")]),
            "dry_run": .object(["type": .string("boolean")]),
          ]),
        ])
      )
    )

    let xmlStream = """
      Checking files.<tool_call>
      <function=run_shell>
      <parameter=cmd>
      0123
      </parameter>
      <parameter=timeout>
      30
      </parameter>
      <parameter=dry_run>
      false
      </parameter>
      </function>
      </tool_call>
      """

    var parser = ToolCallStreamParser(tools: [weatherTool])
    var content = ""
    var calls: [OpenAIToolCall] = []
    for ch in xmlStream {
      for chunk in parser.push(String(ch)) {
        if let c = chunk.content { content += c }
        if let tc = chunk.toolCall { calls.append(tc) }
      }
    }
    for chunk in parser.flush() {
      if let c = chunk.content { content += c }
      if let tc = chunk.toolCall { calls.append(tc) }
    }

    #expect(content == "Checking files.")
    #expect(calls.count == 1)
    #expect(calls[0].function.name == "run_shell")
    // schema で string 指定の "0123" は文字列のまま、timeout は整数 30、dry_run は false に変換される
    #expect(calls[0].function.arguments == #"{"cmd":"0123","dry_run":false,"timeout":30}"#)

    // Hermes / JSON 形式フォールバックも検証
    let jsonStream =
      #"<tool_call>{"name":"read_file","arguments":{"path":"/etc/hosts","lines":10}}</tool_call>"#
    let (jsonContent, jsonCalls) = ToolCallStreamParser.parseAll(jsonStream)
    #expect(jsonContent.isEmpty)
    #expect(jsonCalls.count == 1)
    #expect(jsonCalls[0].function.name == "read_file")
    #expect(jsonCalls[0].function.arguments == #"{"lines":10,"path":"/etc/hosts"}"#)
  }

  @Test("OpenAIChatMessage decodes null content, content-parts array, tool_calls, and reasoning")
  func testDeepSeekHarnessMessageDecodingAndRouterToolCalls() throws {
    let rawRequestJSON = """
      {
        "model": "Qwen4-35B-A3B",
        "max_completion_tokens": 128,
        "stream": false,
        "messages": [
          {"role": "developer", "content": [{"type": "text", "text": "You are an agent."}]},
          {"role": "user", "content": "List files"},
          {
            "role": "assistant",
            "content": null,
            "reasoning_content": "Let me inspect the directory.",
            "tool_calls": [
              {"id": "call_abc", "type": "function", "function": {"name": "list_dir", "arguments": "{\\"path\\":\\".\\"}"}}
            ]
          },
          {"role": "tool", "tool_call_id": "call_abc", "content": "README.md\\nPackage.swift"}
        ],
        "tools": [
          {
            "type": "function",
            "function": {
              "name": "list_dir",
              "description": "List directory entries",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
          }
        ],
        "tool_choice": "auto"
      }
      """

    let decoded = try JSONDecoder().decode(
      ChatCompletionRequest.self, from: Data(rawRequestJSON.utf8))
    #expect(decoded.resolvedMaxTokens == 128)
    #expect(decoded.messages.count == 4)
    #expect(decoded.messages[0].content == "You are an agent.")
    #expect(decoded.messages[2].content == "")
    #expect(decoded.messages[2].reasoningContent == "Let me inspect the directory.")
    #expect(decoded.messages[2].toolCalls?.first?.id == "call_abc")
    #expect(decoded.messages[3].toolCallId == "call_abc")
    #expect(decoded.tools?.first?.function.name == "list_dir")

    // ルーター経由でツール呼び出しを含む非ストリーム & SSE ストリーム応答を検証
    let toolPieces = [
      "<think>Need list_dir.</think>",
      "<tool_call>\n<function=list_dir>\n<parameter=path>\nSources\n</parameter>\n</function>\n</tool_call>",
    ]
    let engine = MockChatEngine(emittedPieces: toolPieces)
    let router = OpenAIRouter(engine: engine)

    // 1. 非ストリーム応答: finish_reason == "tool_calls" & message.tool_calls あり
    var nsRaw = Data()
    router.handle(
      request: HTTPRequest(
        method: "POST",
        path: "/v1/chat/completions",
        headers: ["authorization": "Bearer local"],
        body: Data(rawRequestJSON.utf8)
      )
    ) { chunk in
      nsRaw.append(chunk)
      return true
    }
    let (nsHead, nsBody) = try #require(splitHTTPResponse(nsRaw))
    #expect(nsHead.contains("200 OK"))
    let nsResp = try JSONDecoder().decode(ChatCompletionResponse.self, from: nsBody)
    #expect(nsResp.choices.first?.finishReason == "tool_calls")
    #expect(nsResp.choices.first?.message.reasoningContent == "Need list_dir.")
    #expect(nsResp.choices.first?.message.toolCalls?.first?.function.name == "list_dir")
    #expect(
      nsResp.choices.first?.message.toolCalls?.first?.function.arguments == #"{"path":"Sources"}"#)

    // 2. SSE ストリーム応答: delta.tool_calls と finish_reason == "tool_calls" が流れること
    let sseReqJSON = rawRequestJSON.replacingOccurrences(
      of: #""stream": false"#, with: #""stream": true"#)
    var sseFrames: [String] = []
    router.handle(
      request: HTTPRequest(
        method: "POST",
        path: "/v1/chat/completions",
        headers: ["authorization": "Bearer local"],
        body: Data(sseReqJSON.utf8)
      )
    ) { chunk in
      sseFrames.append(String(decoding: chunk, as: UTF8.self))
      return true
    }
    var sawToolDelta = false
    var sawToolFinish = false
    for frame in sseFrames.dropFirst() where frame.hasPrefix("data: ") && !frame.contains("[DONE]")
    {
      let jsonStr = String(frame.dropFirst(6)).trimmingCharacters(in: .whitespacesAndNewlines)
      let chunk = try JSONDecoder().decode(ChatCompletionChunk.self, from: Data(jsonStr.utf8))
      if let td = chunk.choices.first?.delta.toolCalls?.first {
        sawToolDelta = true
        #expect(td.function?.name == "list_dir")
        #expect(td.function?.arguments == #"{"path":"Sources"}"#)
      }
      if chunk.choices.first?.finishReason == "tool_calls" {
        sawToolFinish = true
      }
    }
    #expect(sawToolDelta)
    #expect(sawToolFinish)

    // 3. GET /api/harness/dsh-config が Host ヘッダに応じた YAML を返すこと
    var dshRaw = Data()
    router.handle(
      request: HTTPRequest(
        method: "GET",
        path: "/api/harness/dsh-config",
        headers: ["host": "192.168.1.42:8080"]
      )
    ) { chunk in
      dshRaw.append(chunk)
      return true
    }
    let (dshHead, dshBody) = try #require(splitHTTPResponse(dshRaw))
    #expect(dshHead.contains("200 OK"))
    let dshCfg = try JSONDecoder().decode(DeepSeekHarnessConfig.self, from: dshBody)
    #expect(dshCfg.baseURL == "http://192.168.1.42:8080/v1")
    #expect(dshCfg.yaml.contains("api: openai-completions"))
    #expect(dshCfg.yaml.contains("baseURL: \"http://192.168.1.42:8080/v1\""))
    #expect(dshCfg.yaml.contains("id: \"Qwen4-35B-A3B\""))
  }
}
