import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameTokenizer
import AmatsubameWeights
import Dispatch
import Foundation
import Testing

@testable import AmatsubameServer

#if canImport(Glibc)
  import Glibc
#endif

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

  // MARK: - Studio ModelSessionManager, AppSettingsStore & Mocked HF Downloader

  private final class MockHFTransport: HuggingFaceTransport, @unchecked Sendable {
    func searchGGUFModels(query: String, limit: Int) throws -> [HuggingFaceRepoSummary] {
      [
        HuggingFaceRepoSummary(
          id: "unsloth/Qwen4-35B-A3B-GGUF",
          downloads: 12345,
          likes: 321,
          lastModified: "2026-12-20T00:00:00Z"
        )
      ]
    }

    func listGGUFFiles(repoId: String) throws -> [HuggingFaceFileEntry] {
      guard HuggingFacePathHelper.isValidRepoId(repoId) else {
        throw ModelDownloadError.invalidRepoId(repoId)
      }
      return [
        HuggingFaceFileEntry(
          path: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
          sizeBytes: 64,
          groupName: "UD-Q4_K_M"
        ),
        HuggingFaceFileEntry(
          path: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
          sizeBytes: 64,
          groupName: "UD-Q4_K_M"
        ),
      ]
    }

    func downloadFile(
      repoId: String,
      remotePath: String,
      to destinationURL: URL,
      token: String?,
      shouldCancel: @Sendable @escaping () -> Bool,
      onProgress: @Sendable @escaping (UInt64, UInt64) -> Void
    ) throws {
      if shouldCancel() { throw ModelDownloadError.cancelled }
      let payload = Data(repeating: 0x41, count: 64)
      try FileManager.default.createDirectory(
        at: destinationURL.deletingLastPathComponent(),
        withIntermediateDirectories: true
      )
      try payload.write(to: destinationURL)
      onProgress(64, 64)
    }
  }

  @Test(
    "ModelSessionManager supports standby startup, local scan, dynamic load/unload, settings persistence, and mocked HF download"
  )
  func testStudioSessionManagerLifecycleAndDownloader() throws {
    let tmpRoot = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-studio-test-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmpRoot) }

    let modelsDir = tmpRoot.appendingPathComponent("models")
    let sampleModelDir = modelsDir.appendingPathComponent("Qwen4-35B-A3B-UD-Q4_K_M")
    try FileManager.default.createDirectory(at: sampleModelDir, withIntermediateDirectories: true)
    try Data(repeating: 0x01, count: 128).write(
      to: sampleModelDir.appendingPathComponent("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
    )

    let configURL = tmpRoot.appendingPathComponent("config.json")
    let settingsStore = AppSettingsStore(configURL: configURL, extraModelsDirs: [modelsDir.path])
    let manager = ModelSessionManager(
      initialBackend: nil,
      settingsStore: settingsStore,
      hfTransport: MockHFTransport(),
      serverHost: "127.0.0.1",
      serverPort: 18080,
      loader: { req, _ in
        let name = req.modelName ?? URL(fileURLWithPath: req.path).lastPathComponent
        return MockChatEngine(modelId: name, backendDescription: "Mock Vulkan")
      }
    )
    let router = OpenAIRouter(sessionManager: manager)

    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    // 1. 待機状態: /health は idle, /v1/models は空, /v1/chat/completions は 503
    let (hHead, hBody) = invoke(HTTPRequest(method: "GET", path: "/health"))
    #expect(hHead.contains("200 OK"))
    let healthIdle = try JSONDecoder().decode(HealthResponse.self, from: hBody)
    #expect(healthIdle.status == "idle")

    let (_, mBody) = invoke(HTTPRequest(method: "GET", path: "/v1/models"))
    let modelsIdle = try JSONDecoder().decode(ModelListResponse.self, from: mBody)
    #expect(modelsIdle.data.isEmpty)

    let chatReqBody = try JSONEncoder().encode(
      ChatCompletionRequest(messages: [OpenAIChatMessage(role: "user", content: "Hi")])
    )
    let (chat503Head, _) = invoke(
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: chatReqBody)
    )
    #expect(chat503Head.contains("503 Service Unavailable"))

    // 2. ローカルモデル一覧スキャン
    let (localHead, localBody) = invoke(HTTPRequest(method: "GET", path: "/api/models/local"))
    #expect(localHead.contains("200 OK"))
    let localModels = try JSONDecoder().decode([LocalModelEntry].self, from: localBody)
    #expect(localModels.count == 1)
    #expect(localModels[0].name == "Qwen4-35B-A3B-UD-Q4_K_M")
    #expect(localModels[0].quantHint == "UD-Q4_K_M")
    #expect(localModels[0].isLoaded == false)

    // 3. 動的モデル読み込み（?sync=1）→ チャット可能 → アンロード
    let loadBody = try JSONEncoder().encode(ModelLoadRequest(path: sampleModelDir.path))
    let (loadHead, loadRespBody) = invoke(
      HTTPRequest(method: "POST", path: "/api/models/load?sync=1", body: loadBody)
    )
    #expect(loadHead.contains("200 OK"))
    let loadedState = try JSONDecoder().decode(ModelSessionState.self, from: loadRespBody)
    #expect(loadedState.status == "ready")
    #expect(loadedState.loadedModelId == "Qwen4-35B-A3B-UD-Q4_K_M")

    let (chat200Head, _) = invoke(
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: chatReqBody)
    )
    #expect(chat200Head.contains("200 OK"))

    let (unloadHead, unloadBody) = invoke(HTTPRequest(method: "POST", path: "/api/models/unload"))
    #expect(unloadHead.contains("200 OK"))
    let unloadedState = try JSONDecoder().decode(ModelSessionState.self, from: unloadBody)
    #expect(unloadedState.status == "idle")

    // 4. 設定永続化（GET / POST /api/settings）
    var updatedSettings = settingsStore.current()
    updatedSettings.engine.kvPrecision = "q8"
    updatedSettings.sampling.maxTokens = 1024
    let (setHead, setBody) = invoke(
      HTTPRequest(
        method: "POST",
        path: "/api/settings",
        body: try JSONEncoder().encode(updatedSettings)
      )
    )
    #expect(setHead.contains("200 OK"))
    let savedSettings = try JSONDecoder().decode(AppSettings.self, from: setBody)
    #expect(savedSettings.engine.kvPrecision == "q8")
    #expect(savedSettings.sampling.maxTokens == 1024)
    #expect(FileManager.default.fileExists(atPath: configURL.path))

    // 5. Hugging Face 検索・ファイル一覧・ダウンロード・パストラバーサル拒否
    let (searchHead, searchBody) = invoke(
      HTTPRequest(method: "GET", path: "/api/models/hf/search?q=Qwen4")
    )
    #expect(searchHead.contains("200 OK"))
    let repos = try JSONDecoder().decode([HuggingFaceRepoSummary].self, from: searchBody)
    #expect(repos.first?.id == "unsloth/Qwen4-35B-A3B-GGUF")

    let (filesHead, filesBody) = invoke(
      HTTPRequest(method: "GET", path: "/api/models/hf/files?repo=unsloth/Qwen4-35B-A3B-GGUF")
    )
    #expect(filesHead.contains("200 OK"))
    let listing = try JSONDecoder().decode(HuggingFaceRepoFilesResponse.self, from: filesBody)
    #expect(listing.groups.first?.groupName == "UD-Q4_K_M")
    #expect(listing.groups.first?.files.count == 2)

    let dlReq = ModelDownloadRequest(
      repoId: "unsloth/Qwen4-35B-A3B-GGUF",
      files: listing.groups[0].files,
      folderName: "Downloaded-Qwen4-Q4",
      destinationDir: modelsDir.path
    )
    let (dlHead, dlBody) = invoke(
      HTTPRequest(
        method: "POST",
        path: "/api/models/download?sync=1",
        body: try JSONEncoder().encode(dlReq)
      )
    )
    #expect(dlHead.contains("200 OK"))
    let dlSnap = try JSONDecoder().decode(DownloadTaskSnapshot.self, from: dlBody)
    #expect(dlSnap.id.hasPrefix("dl-"))

    let (_, dlListBody) = invoke(HTTPRequest(method: "GET", path: "/api/models/downloads"))
    let dlList = try JSONDecoder().decode([DownloadTaskSnapshot].self, from: dlListBody)
    #expect(dlList.first?.status == "completed")
    #expect(dlList.first?.completedFiles == 2)

    // パストラバーサル拒否
    let badDlReq = ModelDownloadRequest(
      repoId: "unsloth/Qwen4-35B-A3B-GGUF",
      files: ["../etc/passwd"],
      folderName: "../escape"
    )
    let (badDlHead, _) = invoke(
      HTTPRequest(
        method: "POST",
        path: "/api/models/download",
        body: try JSONEncoder().encode(badDlReq)
      )
    )
    #expect(badDlHead.contains("400 Bad Request"))
  }

  @Test("Multi-harness config endpoint and GGUF architecture compatibility check work accurately")
  func testMultiHarnessConfigsAndGGUFArchitecturePeek() throws {
    let tmpRoot = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-arch-test-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmpRoot) }
    try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)

    func writeMinimalGGUFHeader(to url: URL, arch: String) throws {
      var data = Data("GGUF".utf8)
      var ver: UInt32 = 3
      var nTensors: UInt64 = 0
      var nKV: UInt64 = 1
      data.append(Data(bytes: &ver, count: 4))
      data.append(Data(bytes: &nTensors, count: 8))
      data.append(Data(bytes: &nKV, count: 8))
      let key = Data("general.architecture".utf8)
      var keyLen = UInt64(key.count)
      var vtype: UInt32 = 8
      let val = Data(arch.utf8)
      var valLen = UInt64(val.count)
      data.append(Data(bytes: &keyLen, count: 8))
      data.append(key)
      data.append(Data(bytes: &vtype, count: 4))
      data.append(Data(bytes: &valLen, count: 8))
      data.append(val)
      try data.write(to: url)
    }

    let qwenURL = tmpRoot.appendingPathComponent("qwen4.gguf")
    let dsURL = tmpRoot.appendingPathComponent("deepseek.gguf")
    try writeMinimalGGUFHeader(to: qwenURL, arch: "qwen4exp")
    try writeMinimalGGUFHeader(to: dsURL, arch: "deepseek41")

    let qwenArch = ModelSessionManager.peekGGUFArchitecture(at: qwenURL)
    let dsArch = ModelSessionManager.peekGGUFArchitecture(at: dsURL)
    #expect(qwenArch == "qwen4exp")
    #expect(dsArch == "deepseek41")
    #expect(ModelSessionManager.isSupportedArchitecture(qwenArch) == true)
    #expect(ModelSessionManager.isSupportedArchitecture(dsArch) == false)

    // GET /api/harness/configs が 5 種類のハーネス設定を返すこと
    let router = OpenAIRouter(engine: MockChatEngine(modelId: "Qwen4-35B-A3B-UD-Q4_K_M"))
    var raw = Data()
    router.handle(
      request: HTTPRequest(
        method: "GET",
        path: "/api/harness/configs",
        headers: ["host": "192.168.10.5:8080"]
      )
    ) { chunk in
      raw.append(chunk)
      return true
    }
    let (head, body) = try #require(splitHTTPResponse(raw))
    #expect(head.contains("200 OK"))
    let bundle = try JSONDecoder().decode(HarnessConfigBundle.self, from: body)
    #expect(bundle.baseURL == "http://192.168.10.5:8080/v1")
    #expect(
      bundle.harnesses.map(\.id) == ["dsh", "codex", "opencode", "continue", "aider", "cline"]
    )
    let oc = try #require(bundle.entry(for: "opencode"))
    #expect(oc.snippet.contains("https://opencode.ai/config.json"))
    #expect(oc.snippet.contains("@ai-sdk/openai-compatible"))
    #expect(oc.snippet.contains("reasoning_content"))
    #expect(oc.snippet.contains("http://192.168.10.5:8080/v1"))
  }

  @Test("同名 GPU の番号と欠損値をモニター履歴まで保持する")
  func multiGPUMonitor() throws {
    let devices = SystemTelemetryCollector.parseNvidiaDevices(
      """
      0, RTX, 0, 0, 16311, 26, 4, 180
      broken
      2, RTX, 61, 14590, 16311, 41, 62.5, 180
      3, RTX, N/A, -1, inf, , NaN, [Not Supported]
      """)
    #expect(devices.map(\.index) == [0, 2, 3])
    #expect(devices[1].utilizationPercent == 61)
    let used: UInt64 = 14590 * 1024 * 1024
    #expect(devices[1].vramUsedBytes == used)
    #expect(devices[1].powerWatts == 62.5)
    #expect(devices[1].temperatureC == 41)
    #expect(devices[2] == GPUHardwareMetrics(name: "RTX", index: 3))
    #expect(SystemTelemetryCollector.parseNvidiaDevices("").isEmpty)
    let snapshot = MonitorHistoryRecorder().record(
      metrics: ServerMetricsSnapshot(model: "test", backend: "RTX"),
      hardware: SystemHardwareSnapshot(gpus: devices))
    let data = try JSONEncoder().encode(snapshot)
    let decoded = try JSONDecoder().decode(MonitorDashboardSnapshot.self, from: data)
    #expect(decoded.hardware.gpu == devices.first)
    #expect(decoded.history.first?.gpus == devices)
  }

  @Test("CPU フォールバックの毎秒回数は初回、リセット、時間差ゼロを除外する")
  func fallbackRate() {
    #expect(MonitorHistoryRecorder.fallbackRate(previous: 5, current: 11, elapsed: 2) == 3)
    #expect(MonitorHistoryRecorder.fallbackRate(previous: 5, current: 5, elapsed: 1) == 0)
    #expect(MonitorHistoryRecorder.fallbackRate(previous: nil, current: 11, elapsed: 1) == nil)
    #expect(MonitorHistoryRecorder.fallbackRate(previous: 5, current: 0, elapsed: 1) == nil)
    #expect(MonitorHistoryRecorder.fallbackRate(previous: 5, current: 6, elapsed: 0) == nil)
  }

  @Test("SystemTelemetryCollector parsers and /api/monitor dashboard endpoint work accurately")
  func testSystemTelemetryParsersAndMonitorEndpoint() throws {
    // 1. nvidia-smi CSV パース検証
    let smiLine = "NVIDIA GeForce RTX 4070, 84, 11420, 12282, 62, 168.45, 200.00\n"
    let gpu = try #require(SystemTelemetryCollector.parseNvidiaSmiCSV(smiLine))
    #expect(gpu.name == "NVIDIA GeForce RTX 4070")
    #expect(gpu.utilizationPercent == 84)
    #expect(gpu.vramUsedBytes == UInt64(11420) * 1024 * 1024)
    #expect(gpu.vramTotalBytes == UInt64(12282) * 1024 * 1024)
    #expect(gpu.temperatureC == 62)
    #expect(gpu.powerWatts == 168.45)
    #expect(gpu.powerLimitWatts == 200.00)

    // 2. Linux /proc/stat & /proc/meminfo パース検証
    let prevStat = try #require(
      SystemTelemetryCollector.parseLinuxCPUStat("cpu  1000 0 500 8500 0 0 0 0 0 0\n")
    )
    let currStat = try #require(
      SystemTelemetryCollector.parseLinuxCPUStat("cpu  1400 0 700 8900 0 0 0 0 0 0\n")
    )
    // dTotal = 1000, dIdle = 400 -> 60% busy
    let cpuPct = try #require(
      SystemTelemetryCollector.computeCPUUsagePercent(previous: prevStat, current: currStat)
    )
    #expect(abs(cpuPct - 60.0) < 0.01)

    let memSample = """
      MemTotal:       65536000 kB
      MemFree:        10000000 kB
      MemAvailable:   32768000 kB
      """
    let mem = try #require(SystemTelemetryCollector.parseLinuxMemInfo(memSample))
    #expect(mem.totalBytes == 65_536_000 * 1024)
    #expect(mem.usedBytes == 32_768_000 * 1024)

    // 3. GET /api/monitor および POST /api/monitor/clear の HTTP 結合検証
    let recorder = MonitorHistoryRecorder(maxPoints: 30)
    let router = OpenAIRouter(
      engine: MockChatEngine(modelId: "Qwen4-35B-A3B"),
      monitorRecorder: recorder
    )

    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    let (monHead, monBody) = invoke(HTTPRequest(method: "GET", path: "/api/monitor"))
    #expect(monHead.contains("200 OK"))
    let dash = try JSONDecoder().decode(MonitorDashboardSnapshot.self, from: monBody)
    #expect(dash.metrics.model == "Qwen4-35B-A3B")
    #expect(dash.hardware.cpuCoreCount > 0)
    #expect(dash.history.count == 1)

    let (clrHead, clrBody) = invoke(HTTPRequest(method: "POST", path: "/api/monitor/clear"))
    #expect(clrHead.contains("200 OK"))
    let cleared = try JSONDecoder().decode(MonitorDashboardSnapshot.self, from: clrBody)
    #expect(cleared.history.count == 1)

    // 4. アプリアイコン (/icon.png, /favicon.ico) とライトテーマ対応 CSS の配信検証
    let (iconHead, iconBody) = invoke(HTTPRequest(method: "GET", path: "/icon.png"))
    #expect(iconHead.contains("200 OK"))
    #expect(iconHead.contains("image/png"))
    #expect(iconBody.starts(with: [0x89, 0x50, 0x4E, 0x47]))

    let (favHead, favBody) = invoke(HTTPRequest(method: "GET", path: "/favicon.ico"))
    #expect(favHead.contains("200 OK"))
    #expect(favBody == iconBody)
    #expect(WebUI.indexHTML.contains("data-theme=\"light\""))
    #expect(WebUI.indexHTML.contains("/icon.png"))
    #expect(WebUI.indexHTML.contains("tab-about"))
  }

  @Test func installedRevisionIsIndependentOfCheckout() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let exe = dir.appendingPathComponent("amatsubame")
    let marker = dir.appendingPathComponent("amatsubame.commit")
    let hash = String(repeating: "a", count: 40)
    let legacy = DefaultAppUpdateTransport(executable: exe)
    #expect(legacy.needsInstall(remote: hash))
    #expect(!legacy.needsInstall(remote: nil))
    try (hash + "\r\n").write(to: marker, atomically: false, encoding: .utf8)
    let installed = DefaultAppUpdateTransport(executable: exe)
    #expect(!installed.needsInstall(remote: hash))
    #expect(installed.needsInstall(remote: String(repeating: "b", count: 40)))
    try "invalid".write(to: marker, atomically: false, encoding: .utf8)
    #expect(installed.readCurrentCommit(repoRoot: dir.path) == hash)
    #expect(DefaultAppUpdateTransport(executable: exe).readCurrentCommit(repoRoot: dir.path) == nil)
    #expect(WebUI.indexHTML.contains(#"id="runUpdateBtn" class="ok" type="button" disabled"#))
  }

  private final class MockUpdateTransport: AppUpdateTransport, @unchecked Sendable {
    private let lock = NSLock()
    private(set) var lastCheckedChannel: UpdateChannel?
    private(set) var lastRunChannel: UpdateChannel?
    private(set) var lastRunTargetRef: String?

    func resolveInstallRepoRoot() -> String? { "/tmp/mock-amatsubame" }
    func readCurrentCommit(repoRoot: String) -> String? { "abc1234" }
    func checkForUpdate(repoRoot: String?, channel: UpdateChannel) -> UpdateCheckResult {
      lock.lock()
      lastCheckedChannel = channel
      lock.unlock()
      if channel == .nightly {
        return UpdateCheckResult(
          channel: .nightly,
          currentVersion: AmatsubameInfo.version,
          currentCommit: "abc1234",
          latestReleaseTag: "v0.2.0",
          latestCommit: "fed9876",
          targetRef: nil,
          updateAvailable: true,
          statusMessage: "Nightly 更新があります。origin/main (fed9876) をインストールできます。"
        )
      }
      return UpdateCheckResult(
        channel: .stable,
        currentVersion: AmatsubameInfo.version,
        currentCommit: "abc1234",
        latestReleaseTag: "v0.2.0",
        latestCommit: "def5678",
        targetRef: "v0.2.0",
        updateAvailable: true,
        statusMessage: "新しい安定版リリース v0.2.0 (def5678) をインストールできます。"
      )
    }
    func runUpdate(repoRoot: String, channel: UpdateChannel, targetRef: String?) -> (
      exitCode: Int32, log: String
    ) {
      lock.lock()
      lastRunChannel = channel
      lastRunTargetRef = targetRef
      lock.unlock()
      return (0, "Updated successfully (\(channel.rawValue) \(targetRef ?? "main"))\n")
    }
  }

  @Test(
    "About info, WebUI version embedding, update channels (stable/nightly), and self-update endpoints work cleanly"
  )
  func testAboutAndUpdateEndpoints() throws {
    // バージョンは AmatsubameInfo.version を唯一の定義元とし、SemVer 妥当性と WebUI への展開を検証する。
    #expect(DefaultAppUpdateTransport.isValidReleaseTag("v\(AmatsubameInfo.version)"))
    #expect(WebUI.indexHTML.contains("v\(AmatsubameInfo.version)"))
    #expect(!WebUI.indexHTML.contains("__AMATSUBAME_VERSION__"))
    #expect(DefaultAppUpdateTransport.compareSemVer("0.2.0", "0.1.0") > 0)
    #expect(DefaultAppUpdateTransport.compareSemVer("0.1.0", "0.1.0") == 0)
    #expect(DefaultAppUpdateTransport.isValidReleaseTag("v0.1.0"))
    #expect(!DefaultAppUpdateTransport.isValidReleaseTag("v0.2.0-rc.1"))
    #expect(!DefaultAppUpdateTransport.isValidReleaseTag("main"))
    #expect(
      DefaultAppUpdateTransport.selectLatestStableTag(from: [
        "v0.1.0", "v0.10.0", "v0.2.0", "v1.0.0-beta.1", "invalid",
      ]) == "v0.10.0"
    )
    #expect(UpdateChannel(parsing: "STABLE") == .stable)
    #expect(UpdateChannel(parsing: "nightly") == .nightly)
    #expect(UpdateChannel(parsing: "unknown") == nil)

    // 旧形式の config.json（update_channel / send_shortcut / sampling_presets なし）が既定値でデコードできることを検証する。
    let legacyJSON = Data(#"{"models_dirs":["/tmp/models"],"download_dir":"/tmp/models"}"#.utf8)
    let legacyDecoded = try JSONDecoder().decode(AppSettings.self, from: legacyJSON)
    #expect(legacyDecoded.updateChannel == .stable)
    #expect(legacyDecoded.sendShortcut == .ctrlEnter)
    #expect(legacyDecoded.sampling == DefaultSamplingSettings.recommended)
    #expect(legacyDecoded.sampling.temperature == 1.0)
    #expect(legacyDecoded.sampling.topP == 0.95)
    #expect(legacyDecoded.sampling.topK == 20)
    #expect(legacyDecoded.sampling.minP == 0.0)
    #expect(legacyDecoded.sampling.maxTokens == 4096)
    #expect(legacyDecoded.sampling.reasoningEffort == "high")
    #expect(legacyDecoded.samplingPresets.isEmpty)

    let shortcutJSON = Data(
      #"{"send_shortcut":"shift_enter","sampling_presets":[{"id":"p1","name":"Fast","sampling":{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0.0,"max_tokens":2048,"reasoning_effort":"off","system_prompt":"Be concise."}}]}"#
        .utf8
    )
    let shortcutDecoded = try JSONDecoder().decode(AppSettings.self, from: shortcutJSON)
    #expect(shortcutDecoded.sendShortcut == .shiftEnter)
    #expect(shortcutDecoded.samplingPresets.count == 1)
    #expect(shortcutDecoded.samplingPresets.first?.name == "Fast")
    #expect(shortcutDecoded.samplingPresets.first?.sampling.reasoningEffort == "off")

    let transport = MockUpdateTransport()
    let updater = AppUpdateManager(transport: transport)
    let router = OpenAIRouter(engine: MockChatEngine(), updateManager: updater)

    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    let (aboutHead, aboutBody) = invoke(HTTPRequest(method: "GET", path: "/api/about"))
    #expect(aboutHead.contains("200 OK"))
    let about = try JSONDecoder().decode(AppAboutInfo.self, from: aboutBody)
    #expect(about.version == AmatsubameInfo.version)
    #expect(about.repositoryURL == "https://github.com/mitsuharu/amatsubame")
    #expect(about.currentCommit == "abc1234")
    #expect(about.canSelfUpdate == true)
    #expect(about.updateChannel == .stable)

    let (chkHead, chkBody) = invoke(HTTPRequest(method: "GET", path: "/api/update/check"))
    #expect(chkHead.contains("200 OK"))
    let check = try JSONDecoder().decode(UpdateCheckResult.self, from: chkBody)
    #expect(check.channel == .stable)
    #expect(check.updateAvailable == true)
    #expect(check.latestReleaseTag == "v0.2.0")
    #expect(check.targetRef == "v0.2.0")
    #expect(transport.lastCheckedChannel == .stable)

    let (nightlyHead, nightlyBody) = invoke(
      HTTPRequest(method: "GET", path: "/api/update/check?channel=nightly")
    )
    #expect(nightlyHead.contains("200 OK"))
    let nightlyCheck = try JSONDecoder().decode(UpdateCheckResult.self, from: nightlyBody)
    #expect(nightlyCheck.channel == .nightly)
    #expect(nightlyCheck.latestCommit == "fed9876")
    #expect(transport.lastCheckedChannel == .nightly)

    let (badHead, _) = invoke(HTTPRequest(method: "GET", path: "/api/update/check?channel=canary"))
    #expect(badHead.contains("400 Bad Request"))

    let runPayload = Data(#"{"channel":"stable","target_ref":"v0.2.0"}"#.utf8)
    let (runHead, runBody) = invoke(
      HTTPRequest(method: "POST", path: "/api/update/run?sync=1", body: runPayload)
    )
    #expect(runHead.contains("200 OK"))
    let job = try JSONDecoder().decode(UpdateJobState.self, from: runBody)
    #expect(job.status == "succeeded")
    #expect(job.exitCode == 0)
    #expect(job.log.contains("Updated successfully (stable v0.2.0)"))
    #expect(transport.lastRunChannel == .stable)
    #expect(transport.lastRunTargetRef == "v0.2.0")
  }

  @Test(
    "Qwen4ChatEngine reuses prompt prefix across turns, reports cached_tokens, and stays thread-safe"
  )
  func testPromptPrefixCachingInChatEngineAndMetrics() async throws {
    let fixtureDir = tinyQwen4FixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let cachedModel = try Qwen4Model(config: config, from: store, backend: CPUBackend())
    let coldModel = try Qwen4Model(config: config, from: store, backend: CPUBackend())

    let cachedEngine = Qwen4ChatEngine(
      modelId: "tiny-qwen4",
      model: cachedModel,
      tokenizer: nil,
      promptCacheConfig: Qwen4PromptCacheConfig(
        enabled: true,
        maxCheckpoints: 4,
        checkpointStride: 0,
        minCheckpointTokens: 4
      )
    )
    let coldEngine = Qwen4ChatEngine(
      modelId: "tiny-qwen4",
      model: coldModel,
      tokenizer: nil,
      promptCacheConfig: Qwen4PromptCacheConfig(enabled: false)
    )
    let router = OpenAIRouter(engine: cachedEngine)

    func postChat(_ req: ChatCompletionRequest) throws -> ChatCompletionResponse {
      let body = try JSONEncoder().encode(req)
      var collected = Data()
      router.handle(
        request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: body)
      ) { chunk in
        collected.append(chunk)
        return true
      }
      let (head, respBody) = try #require(splitHTTPResponse(collected))
      #expect(head.contains("200 OK"))
      return try JSONDecoder().decode(ChatCompletionResponse.self, from: respBody)
    }

    let systemMsg = OpenAIChatMessage(
      role: "system",
      content: "You are a deterministic coding assistant with tools."
    )
    let req1 = ChatCompletionRequest(
      model: "tiny-qwen4",
      messages: [systemMsg, OpenAIChatMessage(role: "user", content: "First question")],
      temperature: 0.0,
      maxTokens: 4,
      stream: false
    )
    let resp1 = try postChat(req1)
    let cold1 = try coldEngine.streamChatCompletion(request: req1) { _ in true }
    #expect(resp1.choices.first?.message.content == cold1.fullContent)
    #expect(resp1.usage.promptTokensDetails?.cachedTokens == 0)

    // Turn 2: 同一 system プロンプトで別質問（systemBoundary チェックポイントヒット）
    let req2 = ChatCompletionRequest(
      model: "tiny-qwen4",
      messages: [systemMsg, OpenAIChatMessage(role: "user", content: "Second question here")],
      temperature: 0.0,
      maxTokens: 4,
      stream: false
    )
    let resp2 = try postChat(req2)
    let cold2 = try coldEngine.streamChatCompletion(request: req2) { _ in true }
    #expect(resp2.choices.first?.message.content == cold2.fullContent)
    #expect((resp2.usage.promptTokensDetails?.cachedTokens ?? 0) == systemMsg.content.utf8.count)

    // Turn 3: 完全同一リクエストの再試行（preGenerationBoundary ヒット）
    let resp3 = try postChat(req2)
    #expect(resp3.choices.first?.message.content == cold2.fullContent)
    #expect((resp3.usage.promptTokensDetails?.cachedTokens ?? 0) == resp2.usage.promptTokens - 1)

    // GET /api/metrics に prompt_cache 統計と recent_requests[].cached_prompt_tokens が反映されること
    var metricsRaw = Data()
    router.handle(request: HTTPRequest(method: "GET", path: "/api/metrics")) { chunk in
      metricsRaw.append(chunk)
      return true
    }
    let (_, metricsBody) = try #require(splitHTTPResponse(metricsRaw))
    let snapshot = try JSONDecoder().decode(ServerMetricsSnapshot.self, from: metricsBody)
    let pc = try #require(snapshot.promptCache)
    #expect(pc.hits == 2)
    #expect(pc.misses == 1)
    #expect(pc.totalReusedTokens > 0)
    #expect(snapshot.recentRequests.first?.cachedPromptTokens == resp2.usage.promptTokens - 1)

    // 並行リクエスト下でもキャッシュ競合・出力破損が起きないこと
    let results = try await withThrowingTaskGroup(of: String.self) { group in
      for idx in 0..<4 {
        let r = (idx % 2 == 0) ? req1 : req2
        group.addTask {
          let sum = try cachedEngine.streamChatCompletion(request: r) { _ in true }
          return "\(idx % 2):\(sum.fullContent)"
        }
      }
      var collected: [String] = []
      for try await item in group {
        collected.append(item)
      }
      return collected
    }
    #expect(results.count == 4)
    for item in results {
      if item.hasPrefix("0:") {
        #expect(item == "0:\(cold1.fullContent)")
      } else {
        #expect(item == "1:\(cold2.fullContent)")
      }
    }
  }

  @Test(
    "ChatSessionStore and /api/sessions support save, list, rename, export, delete, and traversal checks"
  )
  func testChatSessionsPersistenceAndEndpoints() throws {
    let tempDir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-sessions-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }

    let store = ChatSessionStore(directoryURL: tempDir)
    let router = OpenAIRouter(engine: MockChatEngine(), sessionStore: store)

    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    // 1. 初期一覧は空
    let (list0Head, list0Body) = invoke(HTTPRequest(method: "GET", path: "/api/sessions"))
    #expect(list0Head.contains("200 OK"))
    let list0 = try JSONDecoder().decode([ChatSessionSummary].self, from: list0Body)
    #expect(list0.isEmpty)

    // 2. POST /api/sessions（タイトル未指定時は先頭 user 発話から自動生成）
    let createPayload = ChatSessionRecord(
      id: "sess-demo-01",
      title: "",
      modelId: "Qwen4-35B-A3B",
      systemPrompt: "Be helpful.",
      reasoningEffort: "high",
      messages: [
        StoredChatMessage(role: "user", content: "Swift 6 の Sendable について教えて"),
        StoredChatMessage(
          role: "assistant",
          content: "Sendable は並行境界を安全に跨げる型を示すプロトコルです。",
          reasoningContent: "まず定義を簡潔にまとめる。"
        ),
      ]
    )
    let (postHead, postBody) = invoke(
      HTTPRequest(
        method: "POST",
        path: "/api/sessions",
        body: try JSONEncoder().encode(createPayload)
      )
    )
    #expect(postHead.contains("200 OK"))
    let saved = try JSONDecoder().decode(ChatSessionRecord.self, from: postBody)
    #expect(saved.id == "sess-demo-01")
    #expect(saved.title == "Swift 6 の Sendable について教えて")
    #expect(saved.messages.count == 2)

    // 3. GET /api/sessions/<id> で復元確認
    let (getHead, getBody) = invoke(HTTPRequest(method: "GET", path: "/api/sessions/sess-demo-01"))
    #expect(getHead.contains("200 OK"))
    let loaded = try JSONDecoder().decode(ChatSessionRecord.self, from: getBody)
    #expect(loaded.messages == saved.messages)
    #expect(loaded.systemPrompt == "Be helpful.")

    // 4. PUT /api/sessions/<id>（部分ペイロードでタイトルのみ変更）
    let renameBody = Data(#"{"title":"Swift 6 Concurrency メモ"}"#.utf8)
    let (putHead, putBody) = invoke(
      HTTPRequest(method: "PUT", path: "/api/sessions/sess-demo-01", body: renameBody)
    )
    #expect(putHead.contains("200 OK"))
    let renamed = try JSONDecoder().decode(ChatSessionRecord.self, from: putBody)
    #expect(renamed.title == "Swift 6 Concurrency メモ")
    #expect(renamed.messages.count == 2)

    // 5. GET /api/sessions/<id>/export で Markdown（思考プロセス details 含む）を返却
    let (expHead, expBody) = invoke(
      HTTPRequest(method: "GET", path: "/api/sessions/sess-demo-01/export")
    )
    #expect(expHead.contains("200 OK"))
    #expect(expHead.contains("text/markdown"))
    #expect(expHead.contains("attachment; filename="))
    let md = String(decoding: expBody, as: UTF8.self)
    #expect(md.contains("# Swift 6 Concurrency メモ"))
    #expect(md.contains("## System Prompt"))
    #expect(md.contains("## User"))
    #expect(md.contains("## Assistant"))
    #expect(md.contains("<summary>思考プロセス (reasoning_content)</summary>"))
    #expect(md.contains("まず定義を簡潔にまとめる。"))

    // 6. パストラバーサル ID は 400 Bad Request で拒否されること
    let (badHead, _) = invoke(HTTPRequest(method: "GET", path: "/api/sessions/..%2Fsecret"))
    #expect(badHead.contains("400 Bad Request"))
    #expect(!ChatSessionStore.isValidSessionId("../secret"))
    #expect(!ChatSessionStore.isValidSessionId(""))

    // 7. DELETE /api/sessions/<id> と削除後の 404
    let (delHead, _) = invoke(HTTPRequest(method: "DELETE", path: "/api/sessions/sess-demo-01"))
    #expect(delHead.contains("200 OK"))
    let (missingHead, _) = invoke(HTTPRequest(method: "GET", path: "/api/sessions/sess-demo-01"))
    #expect(missingHead.contains("404 Not Found"))

    // 8. Studio HTML にセッション管理・Markdown 出力・再生成・送信ショートカット・プリセット UI 要素が含まれること
    #expect(WebUI.indexHTML.contains("id=\"sessionList\""))
    #expect(WebUI.indexHTML.contains("id=\"exportMdBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"regenerateBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"sendShortcutSelect\""))
    #expect(WebUI.indexHTML.contains("data-shortcut-choice=\"shift_enter\""))
    #expect(WebUI.indexHTML.contains("id=\"samplingPresetSelect\""))
    #expect(WebUI.indexHTML.contains("id=\"savePresetBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"resetSamplingBtn\""))
  }

  @Test(
    "Monitor diagnostic report (/api/monitor/report) generates Markdown/JSON, redacts paths, and detects anomalies"
  )
  func testMonitorDiagnosticReportEndpointsAndAnalysis() throws {
    // 1. ホームパス自動マスク（Windows / Unix 双方）
    let redactedWin = DiagnosticReportBuilder.redactHomePaths(
      #"Failed to open C:\Users\alice\models\qwen4.gguf"#,
      homePath: #"C:\Users\alice"#
    )
    #expect(redactedWin == #"Failed to open ~\models\qwen4.gguf"#)
    let redactedUnix = DiagnosticReportBuilder.redactHomePaths(
      "Failed to open /home/alice/models/qwen4.gguf",
      homePath: "/home/alice"
    )
    #expect(redactedUnix == "Failed to open ~/models/qwen4.gguf")

    // 2. 自動診断メモ（CPU フォールバック・高温・VRAM 逼迫・直近エラー）
    let hotGpu = GPUHardwareMetrics(
      name: "RTX 5060 Ti",
      index: 0,
      utilizationPercent: 99,
      vramUsedBytes: 15_500_000_000,
      vramTotalBytes: 16_000_000_000,
      temperatureC: 87.0,
      powerWatts: 175.0,
      powerLimitWatts: 180.0
    )
    let hw = SystemHardwareSnapshot(
      cpuUsagePercent: 42.5,
      cpuCoreCount: 16,
      ramUsedBytes: 12_000_000_000,
      ramTotalBytes: 64_000_000_000,
      processRSSBytes: 2_500_000_000,
      gpus: [hotGpu]
    )
    let offloadStats = OffloadStats(
      cacheHits: 90,
      cacheMisses: 10,
      evictions: 4,
      cpuFallbacks: 12,
      bytesTransferredToVRAM: 128 * 1024 * 1024,
      currentResidentSlabs: 200,
      currentPinnedSlabs: 16,
      slabCapacity: 256
    )
    let sampleMetrics = ServerMetricsSnapshot(
      model: "Qwen4-35B-A3B",
      backend: "Vulkan RTX 5060 Ti",
      kernelTier: "cooperative_matrix",
      kvPrecision: "f16",
      lastKVCacheBytes: 52 * 1024 * 1024,
      totalRequests: 2,
      totalPromptTokens: 2200,
      totalCompletionTokens: 64,
      lastTTFTMs: 312.0,
      lastPrefillTokensPerSec: 1042.0,
      lastDecodeTokensPerSec: 66.8,
      peakDecodeTokensPerSec: 67.8,
      offload: ServerOffloadMetrics(from: offloadStats),
      promptCache: ServerPromptCacheMetrics(
        from: PromptCacheStats(
          hits: 1,
          misses: 1,
          liveHits: 1,
          checkpointHits: 0,
          totalReusedTokens: 2100,
          totalPromptTokens: 2200,
          cachedTokenCount: 2200,
          checkpointCount: 3,
          checkpointBytes: 190 * 1024 * 1024
        )
      ),
      recentRequests: [
        RequestTelemetryRecord(
          model: "Qwen4-35B-A3B",
          promptTokens: 2200,
          cachedPromptTokens: 2100,
          completionTokens: 32,
          ttftMs: 312.0,
          prefillTokensPerSec: 1042.0,
          decodeTokensPerSec: 66.8,
          finishReason: "stop"
        )
      ]
    )
    let notes = DiagnosticReportBuilder.analyzeDiagnostics(
      metrics: sampleMetrics,
      hardware: hw,
      lastError: "OOM near /home/alice/model.gguf"
    )
    #expect(notes.contains { $0.contains("CPU フォールバック") })
    #expect(notes.contains { $0.contains("温度が高め") })
    #expect(notes.contains { $0.contains("VRAM 使用率") })
    #expect(notes.contains { $0.contains("直近エラー") })

    let bundle = DiagnosticReportBundle(
      app: DiagnosticAppInfo(version: "0.1.2", commit: "abcdef123456"),
      session: nil,
      metrics: sampleMetrics,
      hardware: hw,
      dmaMBPerSec: 12.5,
      diagnostics: notes,
      history: []
    )
    let renderedMd = DiagnosticReportBuilder.renderMarkdown(bundle)
    #expect(renderedMd.contains("# amatsubame 診断レポート"))
    #expect(renderedMd.contains("RTX 5060 Ti"))
    #expect(renderedMd.contains("Prompt Cache"))
    #expect(renderedMd.contains("| Qwen4-35B-A3B | 2200 | 2100 | 32 |"))

    // 3. HTTP ルーター経由で Markdown / JSON 両形式を取得できること
    let router = OpenAIRouter(engine: MockChatEngine())
    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    let (mdHead, mdBody) = invoke(
      HTTPRequest(method: "GET", path: "/api/monitor/report?format=markdown&download=1")
    )
    #expect(mdHead.contains("200 OK"))
    #expect(mdHead.contains("text/markdown"))
    #expect(mdHead.contains("attachment; filename=\"amatsubame-diagnostic-"))
    let mdText = String(decoding: mdBody, as: UTF8.self)
    #expect(mdText.contains("# amatsubame 診断レポート"))

    let (jsonHead, jsonBody) = invoke(
      HTTPRequest(method: "GET", path: "/api/monitor/report?format=json&download=0")
    )
    #expect(jsonHead.contains("200 OK"))
    #expect(jsonHead.contains("application/json"))
    #expect(!jsonHead.contains("Content-Disposition"))
    let decoded = try JSONDecoder().decode(DiagnosticReportBundle.self, from: jsonBody)
    #expect(decoded.app.version == AmatsubameInfo.version)
    #expect(!decoded.diagnostics.isEmpty)

    // 4. モニタータブ UI に PNG / Issue コピー / MD / JSON 出力ボタンが存在すること
    #expect(WebUI.indexHTML.contains("id=\"monExportPngBtn\""))
    #expect(WebUI.indexHTML.contains(">PNG 保存</button>"))
    #expect(!WebUI.indexHTML.contains("PNG 保存 (X 用)"))
    #expect(WebUI.indexHTML.contains("saveExportBlob"))
    #expect(WebUI.indexHTML.contains("id=\"monCopyReportBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"monExportMdBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"monExportJsonBtn\""))

    // 5. モデル管理タブ UI に探索フォルダチップ・追加・保存先変更・詳細設定導線が存在すること
    #expect(WebUI.indexHTML.contains("id=\"modelsDirsChips\""))
    #expect(WebUI.indexHTML.contains("id=\"quickAddModelDirInput\""))
    #expect(WebUI.indexHTML.contains("id=\"quickAddModelDirBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"openFolderSettingsBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"editDownloadDirBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"quickSaveDownloadDirBtn\""))
  }

  private final class RecordingResponsesMockEngine: ChatInferenceBackend, @unchecked Sendable {
    let modelId = "Qwen4-35B-A3B"
    let backendDescription = "Mock Backend"
    private let lock = NSLock()
    private(set) var recordedRequests: [ChatCompletionRequest] = []
    private let nextPieces: [String]
    private let cachedTokens: Int

    init(
      pieces: [String] = ["<think>", "Plan.", "</think>", "Done!"],
      cachedTokens: Int = 8
    ) {
      self.nextPieces = pieces
      self.cachedTokens = cachedTokens
    }

    func streamChatCompletion(
      request: ChatCompletionRequest,
      onEvent: (GenerationEvent) throws -> Bool
    ) throws -> GenerationSummary {
      lock.lock()
      recordedRequests.append(request)
      lock.unlock()

      let activeTools = (request.toolChoice == .string("none")) ? [] : (request.tools ?? [])
      var parser = ReasoningContentParser(startsInsideThink: false)
      var toolParser = ToolCallStreamParser(tools: activeTools)
      var reasoning = ""
      var content = ""
      var toolCalls: [OpenAIToolCall] = []
      var emitted = 0

      func emitContent(_ text: String) throws {
        if !activeTools.isEmpty {
          for tc in toolParser.push(text) {
            if let c = tc.content {
              content += c
              emitted += 1
              _ = try onEvent(GenerationEvent(contentDelta: c))
            }
            if let call = tc.toolCall {
              let idx = toolCalls.count
              toolCalls.append(call)
              emitted += 1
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
        } else {
          content += text
          emitted += 1
          _ = try onEvent(GenerationEvent(contentDelta: text))
        }
      }

      for piece in nextPieces {
        for chunk in parser.push(piece) {
          if let r = chunk.reasoning {
            reasoning += r
            emitted += 1
            _ = try onEvent(GenerationEvent(reasoningDelta: r))
          }
          if let c = chunk.content {
            try emitContent(c)
          }
        }
      }
      for chunk in parser.flush() {
        if let r = chunk.reasoning {
          reasoning += r
          emitted += 1
          _ = try onEvent(GenerationEvent(reasoningDelta: r))
        }
        if let c = chunk.content {
          try emitContent(c)
        }
      }
      if !activeTools.isEmpty {
        for tc in toolParser.flush() {
          if let c = tc.content {
            content += c
            emitted += 1
            _ = try onEvent(GenerationEvent(contentDelta: c))
          }
          if let call = tc.toolCall {
            let idx = toolCalls.count
            toolCalls.append(call)
            emitted += 1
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

      return GenerationSummary(
        promptTokens: 20,
        cachedPromptTokens: cachedTokens,
        completionTokens: emitted,
        finishReason: toolCalls.isEmpty ? "stop" : "tool_calls",
        fullReasoning: reasoning.isEmpty ? nil : reasoning,
        fullContent: content,
        toolCalls: toolCalls
      )
    }
  }

  @Test(
    "OpenAI Responses API (/v1/responses) supports non-streaming, named SSE, tool calls, previous_response_id, and Codex config"
  )
  func testOpenAIResponsesAPIEndpoints() throws {
    // 1. ResponsesRequestConverter: developer role / input_text / function_call + output / flat tool / reasoning effort
    let convertJSON = Data(
      """
      {
        "model": "Qwen4-35B-A3B",
        "instructions": "You are a concise assistant.",
        "reasoning": {"effort": "none"},
        "max_output_tokens": 512,
        "tools": [
          {
            "type": "function",
            "name": "get_weather",
            "description": "Fetch weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
          }
        ],
        "tool_choice": {"type": "function", "name": "get_weather"},
        "input": [
          {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Use metric."}]},
          {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Tokyo?"}]},
          {"type": "function_call", "call_id": "call_w1", "name": "get_weather", "arguments": "{\\"city\\":\\"Tokyo\\"}"},
          {"type": "function_call_output", "call_id": "call_w1", "output": "{\\"temp_c\\":21}"}
        ]
      }
      """.utf8
    )
    let decodedReq = try JSONDecoder().decode(ResponsesRequest.self, from: convertJSON)
    let converted = ResponsesRequestConverter.convert(request: decodedReq)
    #expect(converted.messages.count == 5)
    #expect(converted.messages[0].role == "system")
    #expect(converted.messages[0].content == "You are a concise assistant.")
    #expect(converted.messages[1].role == "system")
    #expect(converted.messages[1].content == "Use metric.")
    #expect(converted.messages[2].role == "user")
    #expect(converted.messages[3].role == "assistant")
    #expect(converted.messages[3].toolCalls?.first?.id == "call_w1")
    #expect(converted.messages[4].role == "tool")
    #expect(converted.messages[4].toolCallId == "call_w1")
    #expect(converted.tools?.first?.function.name == "get_weather")
    #expect(converted.reasoningEffort == "off")
    #expect(converted.enableThinking == false)
    #expect(converted.resolvedMaxTokens == 512)

    // 2. Non-streaming POST /v1/responses + GET/DELETE + previous_response_id multi-turn chaining
    let engine = RecordingResponsesMockEngine(
      pieces: ["<think>", "Step 1.", "</think>", "Hello", " world!"],
      cachedTokens: 12
    )
    let router = OpenAIRouter(engine: engine)
    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    let turn1Body = Data(
      #"{"model":"Qwen4-35B-A3B","instructions":"Be brief.","input":"Say hi"}"#.utf8
    )
    let (h1, b1) = invoke(HTTPRequest(method: "POST", path: "/v1/responses", body: turn1Body))
    #expect(h1.contains("200 OK"))
    let resp1 = try JSONDecoder().decode(ResponsesObject.self, from: b1)
    #expect(resp1.id.hasPrefix("resp_"))
    #expect(resp1.object == "response")
    #expect(resp1.status == "completed")
    #expect(resp1.outputText == "Hello world!")
    #expect(resp1.output.count == 2)
    #expect(resp1.output[0].type == "reasoning")
    #expect(resp1.output[1].type == "message")
    #expect(resp1.usage?.inputTokens == 20)
    #expect(resp1.usage?.inputTokensDetails.cachedTokens == 12)

    // GET /v1/responses/<id>
    let (getHead, getBody) = invoke(
      HTTPRequest(method: "GET", path: "/v1/responses/\(resp1.id)")
    )
    #expect(getHead.contains("200 OK"))
    let fetched = try JSONDecoder().decode(ResponsesObject.self, from: getBody)
    #expect(fetched.id == resp1.id)
    #expect(fetched.outputText == "Hello world!")

    // Turn 2 with previous_response_id chains prior system + user + assistant messages
    let turn2Body = Data(
      """
      {"model":"Qwen4-35B-A3B","previous_response_id":"\(resp1.id)","input":"Follow up"}
      """.utf8
    )
    let (h2, b2) = invoke(HTTPRequest(method: "POST", path: "/v1/responses", body: turn2Body))
    #expect(h2.contains("200 OK"))
    let resp2 = try JSONDecoder().decode(ResponsesObject.self, from: b2)
    #expect(resp2.previousResponseId == resp1.id)
    #expect(engine.recordedRequests.count == 2)
    let turn2Msgs = engine.recordedRequests[1].messages
    #expect(turn2Msgs.count == 4)
    #expect(turn2Msgs[0].role == "system")
    #expect(turn2Msgs[1].content == "Say hi")
    #expect(turn2Msgs[2].role == "assistant")
    #expect(turn2Msgs[2].content == "Hello world!")
    #expect(turn2Msgs[3].content == "Follow up")

    // DELETE /v1/responses/<id> -> 200, then subsequent GET & previous_response_id -> 404
    let (delHead, delBody) = invoke(
      HTTPRequest(method: "DELETE", path: "/v1/responses/\(resp1.id)")
    )
    #expect(delHead.contains("200 OK"))
    let deleted = try JSONDecoder().decode(DeleteResponseObject.self, from: delBody)
    #expect(deleted.deleted)
    let (missingHead, _) = invoke(HTTPRequest(method: "GET", path: "/v1/responses/\(resp1.id)"))
    #expect(missingHead.contains("404 Not Found"))
    let (missingPrevHead, _) = invoke(
      HTTPRequest(method: "POST", path: "/v1/responses", body: turn2Body)
    )
    #expect(missingPrevHead.contains("404 Not Found"))

    // Error & method validation
    let (wrongMethodHead, _) = invoke(HTTPRequest(method: "GET", path: "/v1/responses"))
    #expect(wrongMethodHead.contains("405 Method Not Allowed"))
    let (emptyInputHead, _) = invoke(
      HTTPRequest(method: "POST", path: "/v1/responses", body: Data("{}".utf8))
    )
    #expect(emptyInputHead.contains("400 Bad Request"))

    // 3. Streaming SSE (stream: true) with reasoning + content + tool call
    let toolEngine = RecordingResponsesMockEngine(
      pieces: [
        "<think>", "Need weather.", "</think>",
        "Checking now.",
        "<tool_call>",
        "<function=get_weather><parameter=city>Tokyo</parameter></function>",
        "</tool_call>",
      ],
      cachedTokens: 6
    )
    let toolRouter = OpenAIRouter(engine: toolEngine)
    let streamReqBody = Data(
      """
      {
        "model": "Qwen4-35B-A3B",
        "stream": true,
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
        "input": "Weather in Tokyo?"
      }
      """.utf8
    )
    var rawStream = Data()
    toolRouter.handle(
      request: HTTPRequest(method: "POST", path: "/v1/responses", body: streamReqBody)
    ) { chunk in
      rawStream.append(chunk)
      return true
    }
    let (sHead, sBody) = try #require(splitHTTPResponse(rawStream))
    #expect(sHead.contains("text/event-stream"))
    let sseText = String(decoding: sBody, as: UTF8.self)
    #expect(sseText.contains("event: response.created\n"))
    #expect(sseText.contains("event: response.in_progress\n"))
    #expect(sseText.contains("event: response.reasoning_text.delta\n"))
    #expect(sseText.contains("event: response.output_text.delta\n"))
    #expect(sseText.contains("event: response.function_call_arguments.delta\n"))
    #expect(sseText.contains("event: response.function_call_arguments.done\n"))
    #expect(sseText.contains("event: response.output_item.done\n"))
    #expect(sseText.contains("event: response.completed\n"))

    // sequence_number が厳密に単調増加し、最終 response.completed に全出力が含まれること
    let frames = sseText.components(separatedBy: "\n\n").filter {
      !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
    var lastSeq = -1
    var completedResp: ResponsesObject? = nil
    for frame in frames {
      let lines = frame.components(separatedBy: "\n")
      guard let dataLine = lines.first(where: { $0.hasPrefix("data: ") }) else { continue }
      let payload = Data(dataLine.dropFirst(6).utf8)
      if let obj = try JSONSerialization.jsonObject(with: payload) as? [String: Any],
        let seq = obj["sequence_number"] as? Int
      {
        #expect(seq > lastSeq)
        lastSeq = seq
      }
      if lines.first == "event: response.completed" {
        let ev = try JSONDecoder().decode(ResponsesLifecycleEvent.self, from: payload)
        completedResp = ev.response
      }
    }
    let finalResp = try #require(completedResp)
    #expect(finalResp.status == "completed")
    #expect(finalResp.outputText == "Checking now.")
    #expect(finalResp.output.contains { $0.type == "reasoning" })
    #expect(finalResp.output.contains { $0.type == "message" })
    #expect(finalResp.output.contains { $0.type == "function_call" && $0.name == "get_weather" })
    #expect(finalResp.usage?.inputTokensDetails.cachedTokens == 6)

    // 4. OpenAI Codex CLI ハーネス設定（wire_api = "responses"）が含まれること
    let bundle = HarnessConfigBundle.generate(
      host: "127.0.0.1",
      port: 8080,
      modelId: "Qwen4-35B-A3B"
    )
    let codex = try #require(bundle.entry(for: "codex"))
    #expect(codex.snippet.contains(#"wire_api = "responses""#))
    #expect(codex.snippet.contains(#"base_url = "http://127.0.0.1:8080/v1""#))
  }

  @Test(
    "DesktopWindowLauncher detects platform backends, builds app window flags, and serves /manifest.json"
  )
  func testDesktopWindowLauncherAndManifest() throws {
    // 1. CLI 起動モード解決の優先順位
    #expect(
      StudioLaunchMode.resolve(
        defaultMode: .window, openWindowFlag: false, openBrowserFlag: false, noOpenFlag: false
      ) == .window
    )
    #expect(
      StudioLaunchMode.resolve(
        defaultMode: .window, openWindowFlag: false, openBrowserFlag: true, noOpenFlag: false
      ) == .browser
    )
    #expect(
      StudioLaunchMode.resolve(
        defaultMode: .window, openWindowFlag: true, openBrowserFlag: false, noOpenFlag: true
      ) == .headless
    )
    #expect(
      StudioLaunchMode.resolve(
        defaultMode: .headless, openWindowFlag: true, openBrowserFlag: false, noOpenFlag: false
      ) == .window
    )

    // 2. Windows: Edge 優先 → Chrome → 既定ブラウザ
    let edgePath = #"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"#
    let winEdge = DesktopWindowLauncher.detectBackend(
      platform: .windows,
      environment: ["ProgramFiles(x86)": #"C:\Program Files (x86)"#],
      fileExists: { $0 == edgePath },
      canLoadSharedLibrary: { _ in false }
    )
    #expect(winEdge == .chromiumAppWindow(executablePath: edgePath, displayName: "Microsoft Edge"))

    let winFallback = DesktopWindowLauncher.detectBackend(
      platform: .windows,
      environment: [:],
      fileExists: { _ in false },
      canLoadSharedLibrary: { _ in false }
    )
    #expect(winFallback == .defaultBrowser)

    // 3. Linux: DISPLAY あり＋WebKitGTK → Chromium → DISPLAY なしは既定ブラウザ
    let linuxWebKit = DesktopWindowLauncher.detectBackend(
      platform: .linux,
      environment: ["DISPLAY": ":0"],
      fileExists: { _ in false },
      canLoadSharedLibrary: { $0 == "libgtk-3.so.0" || $0 == "libwebkit2gtk-4.1.so.0" }
    )
    #expect(
      linuxWebKit
        == .linuxWebKitGTK(webkitLib: "libwebkit2gtk-4.1.so.0", gtkLib: "libgtk-3.so.0")
    )

    let linuxChromium = DesktopWindowLauncher.detectBackend(
      platform: .linux,
      environment: ["WAYLAND_DISPLAY": "wayland-0", "PATH": "/usr/bin"],
      fileExists: { $0 == "/usr/bin/chromium" },
      canLoadSharedLibrary: { _ in false }
    )
    #expect(
      linuxChromium
        == .chromiumAppWindow(executablePath: "/usr/bin/chromium", displayName: "Chromium")
    )

    let linuxHeadless = DesktopWindowLauncher.detectBackend(
      platform: .linux,
      environment: [:],
      fileExists: { _ in true },
      canLoadSharedLibrary: { _ in true }
    )
    #expect(linuxHeadless == .defaultBrowser)

    // 4. macOS: WKWebView
    #expect(DesktopWindowLauncher.detectBackend(platform: .macos) == .macOSWKWebView)

    // 5. Chromium 独立ウィンドウ引数と最小サイズ下限
    let cfg = DesktopWindowConfig(
      url: "http://127.0.0.1:8080/",
      width: 300,
      height: 200,
      profileDir: URL(fileURLWithPath: "/tmp/studio-profile")
    )
    #expect(cfg.width == 640)
    #expect(cfg.height == 480)
    let args = DesktopWindowLauncher.buildChromiumAppArguments(config: cfg)
    #expect(args.contains("--app=http://127.0.0.1:8080/"))
    #expect(args.contains("--window-size=640,480"))
    #expect(args.contains("--new-window"))

    // 6. GET /manifest.json と WebUI の manifest リンク
    let router = OpenAIRouter(engine: MockChatEngine())
    var collected = Data()
    router.handle(request: HTTPRequest(method: "GET", path: "/manifest.json")) { chunk in
      collected.append(chunk)
      return true
    }
    let (head, body) = try #require(splitHTTPResponse(collected))
    #expect(head.contains("200 OK"))
    #expect(head.contains("application/manifest+json"))
    let manifestObj = try JSONSerialization.jsonObject(with: body) as? [String: Any]
    #expect(manifestObj?["name"] as? String == "amatsubame Studio")
    #expect(manifestObj?["display"] as? String == "standalone")
    #expect(WebUI.indexHTML.contains(#"rel="manifest" href="/manifest.json""#))
  }

  @Test(
    "DesktopWindowLauncher retains Linux dynamic libraries with RTLD_NODELETE without dlclose"
  )
  func testPersistentDynamicLibraryCacheAndProbe() throws {
    #if os(Linux)
      final class MockLoaderState: @unchecked Sendable {
        let lock = NSLock()
        var calls: [(name: String, flags: Int32)] = []
        var failNext = false
        let fakeHandle = UnsafeMutableRawPointer(bitPattern: 0x1234_5678)!

        func open(_ name: String, _ flags: Int32) -> UnsafeMutableRawPointer? {
          lock.lock()
          defer { lock.unlock() }
          calls.append((name: name, flags: flags))
          if failNext {
            failNext = false
            return nil
          }
          return fakeHandle
        }

        func snapshotCalls() -> [(name: String, flags: Int32)] {
          lock.lock()
          defer { lock.unlock() }
          return calls
        }
      }

      // 1. 境界値（空文字）とエラー時（キャッシュしないこと）の検証
      let state = MockLoaderState()
      let cache = DesktopWindowLauncher.PersistentDynamicLibraryCache { name, flags in
        state.open(name, flags)
      }
      #expect(cache.retain("", resolveNow: false) == nil)
      #expect(state.snapshotCalls().isEmpty)

      state.failNext = true
      #expect(cache.retain("libwebkit2gtk-4.1.so.0", resolveNow: false) == nil)
      #expect(state.snapshotCalls().count == 1)

      // 2. 遅延解決（probe）→ キャッシュヒット → 即時解決（RTLD_NOW）昇格 → 再キャッシュヒット
      let lazy1 = cache.retain("libwebkit2gtk-4.1.so.0", resolveNow: false)
      let lazy2 = cache.retain("libwebkit2gtk-4.1.so.0", resolveNow: false)
      let now1 = cache.retain("libwebkit2gtk-4.1.so.0", resolveNow: true)
      let now2 = cache.retain("libwebkit2gtk-4.1.so.0", resolveNow: true)
      let lazyAfterNow = cache.retain("libwebkit2gtk-4.1.so.0", resolveNow: false)

      #expect(lazy1 == state.fakeHandle)
      #expect(lazy2 == state.fakeHandle)
      #expect(now1 == state.fakeHandle)
      #expect(now2 == state.fakeHandle)
      #expect(lazyAfterNow == state.fakeHandle)

      let calls = state.snapshotCalls()
      #expect(calls.count == 3)
      #expect(calls[1].flags == (RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE))
      #expect(calls[2].flags == (RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE))

      // 3. 並行アクセスでデータ競合なく全員同一ハンドルを取得できること
      final class HandleCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var items: [UnsafeMutableRawPointer?] = []

        func append(_ handle: UnsafeMutableRawPointer?) {
          lock.lock()
          items.append(handle)
          lock.unlock()
        }

        func snapshot() -> [UnsafeMutableRawPointer?] {
          lock.lock()
          defer { lock.unlock() }
          return items
        }
      }

      let group = DispatchGroup()
      let collector = HandleCollector()
      for idx in 0..<16 {
        group.enter()
        DispatchQueue.global().async {
          let handle = cache.retain("libgtk-3.so.0", resolveNow: idx.isMultiple(of: 2))
          collector.append(handle)
          group.leave()
        }
      }
      group.wait()
      let results = collector.snapshot()
      #expect(results.count == 16)
      #expect(results.allSatisfy { $0 == state.fakeHandle })

      // 4. 実環境検証: 存在しないライブラリは false/nil、libc.so.6 は永続保持され dlsym 可能
      #expect(!DesktopWindowLauncher.probeDynamicLibrary(""))
      #expect(!DesktopWindowLauncher.probeDynamicLibrary("libamatsubame_nonexistent_test.so.999"))
      #expect(
        DesktopWindowLauncher.retainDynamicLibrary(
          "libamatsubame_nonexistent_test.so.999",
          resolveNow: true
        ) == nil
      )
      #expect(DesktopWindowLauncher.probeDynamicLibrary("libc.so.6"))
      let libcHandle1 = try #require(
        DesktopWindowLauncher.retainDynamicLibrary("libc.so.6", resolveNow: true)
      )
      let libcHandle2 = try #require(
        DesktopWindowLauncher.retainDynamicLibrary("libc.so.6", resolveNow: true)
      )
      #expect(libcHandle1 == libcHandle2)
      #expect(dlsym(libcHandle1, "strlen") != nil)
    #else
      #expect(!DesktopWindowLauncher.probeDynamicLibrary("libc.so.6"))
    #endif
  }

  @Test(
    "Multimodal image_url/input_image API, Qwen4ChatEncoder vision ranges, Qwen4ChatEngine E2E, and Studio UI"
  )
  func testMultimodalInferenceAPIAndUI() throws {
    // 1. OpenAI Chat Completions の image_url マルチパートデコード
    let chatJSON = Data(
      """
      {
        "model": "qwen4",
        "messages": [
          {
            "role": "user",
            "content": [
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"}},
              {"type": "text", "text": "この画像は何ですか？"}
            ]
          }
        ]
      }
      """.utf8
    )
    let decodedChat = try JSONDecoder().decode(ChatCompletionRequest.self, from: chatJSON)
    #expect(decodedChat.messages.count == 1)
    #expect(decodedChat.messages[0].content == "この画像は何ですか？")
    #expect(decodedChat.messages[0].imageURLs == ["data:image/png;base64,AAAA"])

    // 2. OpenAI Responses API の input_image → OpenAIChatMessage.imageURLs 変換
    let respJSON = Data(
      """
      {
        "model": "qwen4",
        "input": [
          {
            "role": "user",
            "content": [
              {"type": "input_image", "image_url": "data:image/jpeg;base64,BBBB"},
              {"type": "input_text", "text": "説明して"}
            ]
          }
        ]
      }
      """.utf8
    )
    let decodedResp = try JSONDecoder().decode(ResponsesRequest.self, from: respJSON)
    let converted = ResponsesRequestConverter.convert(request: decodedResp)
    #expect(converted.messages.count == 1)
    #expect(converted.messages[0].content == "説明して")
    #expect(converted.messages[0].imageURLs == ["data:image/jpeg;base64,BBBB"])

    // 3. Qwen4ChatEncoder の <|vision_start|> + N×<|image_pad|> + <|vision_end|> と visionPadRanges
    struct TinyVisionMockTokenizer: SegmentTokenizer {
      func tokenizeSegment(_ text: String, allowSpecial: Bool) -> [Int] {
        if allowSpecial {
          switch text {
          case Qwen4ChatEncoder.visionStart: return [248053]
          case Qwen4ChatEncoder.visionEnd: return [248054]
          case Qwen4ChatEncoder.imagePad: return [248056]
          default: return [10]
          }
        }
        return Array(repeating: 20, count: max(1, text.utf8.count))
      }
      func decode(_ tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    }
    let chatEncoder = Qwen4ChatEncoder()
    let rendered = try chatEncoder.renderTokensWithBoundaries(
      messages: [ChatMessage(role: .user, content: "hi", imageTokenCounts: [4, 2])],
      using: TinyVisionMockTokenizer(),
      addGenerationPrompt: true,
      enableThinking: false
    )
    #expect(rendered.visionPadRanges.count == 2)
    #expect(rendered.visionPadRanges[0].count == 4)
    #expect(rendered.visionPadRanges[1].count == 2)
    #expect(rendered.tokens[rendered.visionPadRanges[0]] == [248056, 248056, 248056, 248056])
    #expect(rendered.tokens[rendered.visionPadRanges[0].lowerBound - 1] == 248053)
    #expect(rendered.tokens[rendered.visionPadRanges[0].upperBound] == 248054)

    // 4. Tiny Qwen4 + Tiny Vision Encoder での E2E マルチモーダル推論と安全性検証
    final class InMemoryTestStore: WeightStore, @unchecked Sendable {
      private let map: [String: (TensorMetadata, Data)]
      let tensorNames: [String]
      let totalWeightBytes: Int
      init(entries: [(String, [Int], [Float])]) throws {
        var dict: [String: (TensorMetadata, Data)] = [:]
        var total = 0
        for (name, shape, vals) in entries {
          var data = Data(count: vals.count * MemoryLayout<Float>.size)
          data.withUnsafeMutableBytes { dst in
            vals.withUnsafeBytes { src in dst.copyBytes(from: src) }
          }
          let meta = TensorMetadata(
            name: name,
            shape: try TensorShape(shape),
            quantFormat: .none(.float32),
            byteOffset: 0,
            byteLength: data.count,
            shardName: "mem"
          )
          dict[name] = (meta, data)
          total += data.count
        }
        self.map = dict
        self.tensorNames = dict.keys.sorted()
        self.totalWeightBytes = total
      }
      func metadata(for name: String) -> TensorMetadata? { map[name]?.0 }
      func withTensorBytes<R>(
        for name: String,
        _ body: (UnsafeRawBufferPointer) throws -> R
      ) throws -> R {
        guard let e = map[name] else { throw WeightsError.tensorNotFound(name) }
        return try e.1.withUnsafeBytes(body)
      }
    }

    let fixtureDir = tinyQwen4FixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let backend = CPUBackend()
    let model = try Qwen4Model(config: config, from: store, backend: backend)

    // 4a. Vision Encoder なし: supports_vision == false、画像付きリクエストは 400
    let textOnlyEngine = Qwen4ChatEngine(modelId: "tiny-text", model: model, tokenizer: nil)
    #expect(!textOnlyEngine.supportsVision)
    let textOnlyRouter = OpenAIRouter(engine: textOnlyEngine)
    func invoke(_ router: OpenAIRouter, _ req: HTTPRequest) -> (String, Data) {
      var out = Data()
      router.handle(request: req) { chunk in
        out.append(chunk)
        return true
      }
      return splitHTTPResponse(out) ?? ("", Data())
    }
    let (stHead0, stBody0) = invoke(textOnlyRouter, HTTPRequest(method: "GET", path: "/api/status"))
    #expect(stHead0.contains("200 OK"))
    let st0 = try JSONDecoder().decode(ModelSessionState.self, from: stBody0)
    #expect(!st0.supportsVision)

    // 最小の PPM (P6) 4×4 RGB Data URL を 2 種（赤・青）生成
    func makePPMDataURL(r: UInt8, g: UInt8, b: UInt8) -> String {
      var raw = Data("P6\n4 4\n255\n".utf8)
      for _ in 0..<(4 * 4) {
        raw.append(contentsOf: [r, g, b])
      }
      return "data:image/x-portable-pixmap;base64," + raw.base64EncodedString()
    }
    let redURL = makePPMDataURL(r: 240, g: 20, b: 20)
    let blueURL = makePPMDataURL(r: 20, g: 20, b: 240)

    let errReqBody = Data(
      """
      {
        "model": "tiny-text",
        "max_tokens": 2,
        "messages": [
          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "\(redURL)"}}, {"type": "text", "text": "Hi"}]}
        ]
      }
      """.utf8
    )
    let (errHead, _) = invoke(
      textOnlyRouter,
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: errReqBody)
    )
    #expect(errHead.contains("400 Bad Request"))

    // 4b. Tiny Vision Encoder 付き（projectionDim == config.hiddenSize）
    let dModel = 8
    let patchSize = 2
    let merge = 2
    let patchDim = patchSize * patchSize * 3
    let mergedDim = dModel * merge * merge
    let projDim = config.hiddenSize
    let ff = 16
    let vCfg = Qwen4VisionConfig(
      imageSize: 4,
      patchSize: patchSize,
      spatialMergeSize: merge,
      embeddingLength: dModel,
      feedForwardLength: ff,
      blockCount: 1,
      headCount: 2,
      projectionDim: projDim,
      layerNormEpsilon: 1e-6
    )
    let vStore = try InMemoryTestStore(entries: [
      (
        "v.patch_embd.weight",
        [dModel, 3, patchSize, patchSize],
        (0..<(dModel * patchDim)).map { Float(($0 % 5) - 2) * 0.05 }
      ),
      (
        "v.patch_embd.weight.1",
        [dModel, 3, patchSize, patchSize],
        (0..<(dModel * patchDim)).map { Float(($0 % 3) - 1) * 0.05 }
      ),
      ("v.patch_embd.bias", [dModel], [Float](repeating: 0, count: dModel)),
      ("v.position_embd.weight", [4, dModel], [Float](repeating: 0.01, count: 4 * dModel)),
      ("v.blk.0.ln1.weight", [dModel], [Float](repeating: 1, count: dModel)),
      ("v.blk.0.ln1.bias", [dModel], [Float](repeating: 0, count: dModel)),
      (
        "v.blk.0.attn_qkv.weight",
        [3 * dModel, dModel],
        (0..<(3 * dModel * dModel)).map { Float(($0 % 7) - 3) * 0.03 }
      ),
      ("v.blk.0.attn_qkv.bias", [3 * dModel], [Float](repeating: 0, count: 3 * dModel)),
      (
        "v.blk.0.attn_out.weight",
        [dModel, dModel],
        (0..<(dModel * dModel)).map { Float(($0 % 5) - 2) * 0.03 }
      ),
      ("v.blk.0.attn_out.bias", [dModel], [Float](repeating: 0, count: dModel)),
      ("v.blk.0.ln2.weight", [dModel], [Float](repeating: 1, count: dModel)),
      ("v.blk.0.ln2.bias", [dModel], [Float](repeating: 0, count: dModel)),
      (
        "v.blk.0.ffn_up.weight",
        [ff, dModel],
        (0..<(ff * dModel)).map { Float(($0 % 5) - 2) * 0.03 }
      ),
      ("v.blk.0.ffn_up.bias", [ff], [Float](repeating: 0, count: ff)),
      (
        "v.blk.0.ffn_down.weight",
        [dModel, ff],
        (0..<(dModel * ff)).map { Float(($0 % 5) - 2) * 0.03 }
      ),
      ("v.blk.0.ffn_down.bias", [dModel], [Float](repeating: 0, count: dModel)),
      ("v.post_ln.weight", [dModel], [Float](repeating: 1, count: dModel)),
      ("v.post_ln.bias", [dModel], [Float](repeating: 0, count: dModel)),
      (
        "mm.0.weight",
        [mergedDim, mergedDim],
        (0..<(mergedDim * mergedDim)).map { Float(($0 % 7) - 3) * 0.02 }
      ),
      ("mm.0.bias", [mergedDim], [Float](repeating: 0, count: mergedDim)),
      (
        "mm.2.weight",
        [projDim, mergedDim],
        (0..<(projDim * mergedDim)).map { Float(($0 % 9) - 4) * 0.02 }
      ),
      ("mm.2.bias", [projDim], [Float](repeating: 0, count: projDim)),
    ])
    let visionEncoder = try Qwen4VisionEncoder(from: vStore, config: vCfg, backend: backend)
    let mmEngine = Qwen4ChatEngine(
      modelId: "tiny-qwen4-vl",
      model: model,
      visionEncoder: visionEncoder,
      tokenizer: nil
    )
    #expect(mmEngine.supportsVision)
    let mmRouter = OpenAIRouter(engine: mmEngine)

    let (stHead1, stBody1) = invoke(mmRouter, HTTPRequest(method: "GET", path: "/api/status"))
    #expect(stHead1.contains("200 OK"))
    let st1 = try JSONDecoder().decode(ModelSessionState.self, from: stBody1)
    #expect(st1.supportsVision)

    // 画像付きチャット完了（非ストリーミング）が成功し、cached_tokens == 0 であること
    let mmReqRed = Data(
      """
      {
        "model": "tiny-qwen4-vl",
        "max_tokens": 3,
        "temperature": 0.0,
        "messages": [
          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "\(redURL)"}}, {"type": "text", "text": "Hi"}]}
        ]
      }
      """.utf8
    )
    let (okHead1, okBody1) = invoke(
      mmRouter,
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: mmReqRed)
    )
    #expect(okHead1.contains("200 OK"))
    let resp1 = try JSONDecoder().decode(ChatCompletionResponse.self, from: okBody1)
    #expect(resp1.usage.completionTokens == 3)
    #expect((resp1.usage.promptTokensDetails?.cachedTokens ?? 0) == 0)

    // 同解像度の別画像（青）でもテキストキャッシュ誤ヒットせず正常完了すること
    let mmReqBlue = Data(
      """
      {
        "model": "tiny-qwen4-vl",
        "max_tokens": 3,
        "temperature": 0.0,
        "messages": [
          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "\(blueURL)"}}, {"type": "text", "text": "Hi"}]}
        ]
      }
      """.utf8
    )
    let (okHead2, okBody2) = invoke(
      mmRouter,
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: mmReqBlue)
    )
    #expect(okHead2.contains("200 OK"))
    let resp2 = try JSONDecoder().decode(ChatCompletionResponse.self, from: okBody2)
    #expect(resp2.usage.completionTokens == 3)
    #expect((resp2.usage.promptTokensDetails?.cachedTokens ?? 0) == 0)

    // ローカルオフライン安全性: 非 data URL（http:// 等）は 400 で拒否されること
    let remoteURLReq = Data(
      """
      {
        "model": "tiny-qwen4-vl",
        "max_tokens": 2,
        "messages": [
          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://example.com/cat.png"}}]}
        ]
      }
      """.utf8
    )
    let (remoteHead, _) = invoke(
      mmRouter,
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: remoteURLReq)
    )
    #expect(remoteHead.contains("400 Bad Request"))

    // 5. Studio HTML に画像添付 UI 要素が含まれること
    #expect(WebUI.indexHTML.contains("id=\"visionBadge\""))
    #expect(WebUI.indexHTML.contains("id=\"attachImageBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"imageFileInput\""))
    #expect(WebUI.indexHTML.contains("id=\"imageAttachmentsBar\""))
  }

  @Test(
    "Studio UI polish: session image persistence, mmproj discovery in local scan, loading progress, and lightbox/sidebar HTML"
  )
  func testStudioUIPolishAndVisionUX() throws {
    let tmp = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-polish-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmp) }

    // 1. StoredChatMessage.images の永続化・復元・Markdown 出力・画像のみタイトル推定
    let sessionStore = ChatSessionStore(directoryURL: tmp.appendingPathComponent("sessions"))
    let imgDataURL = "data:image/png;base64,iVBORw0KGgo="
    let saved = try sessionStore.save(
      ChatSessionRecord(
        id: "sess-vision-01",
        title: "",
        messages: [
          StoredChatMessage(role: "user", content: "", images: [imgDataURL]),
          StoredChatMessage(role: "assistant", content: "赤い円が見えます。"),
        ]
      )
    )
    #expect(saved.title == "画像チャット (1 枚)")
    let reloaded = try #require(try sessionStore.load(id: "sess-vision-01"))
    #expect(reloaded.messages[0].images == [imgDataURL])
    #expect(reloaded.messages[1].images == nil)
    let md = ChatSessionStore.exportMarkdown(reloaded)
    #expect(md.contains("_[添付画像 × 1]_"))
    #expect(!md.contains("iVBORw0KGgo="))

    // 2. scanLocalModels が近傍の mmproj-*.gguf を自動検出し、単体 mmproj は LLM 一覧から除外すること
    let modelsRoot = tmp.appendingPathComponent("models", isDirectory: true)
    let modelSubdir = modelsRoot.appendingPathComponent("Qwen4-Test-Q4", isDirectory: true)
    try FileManager.default.createDirectory(at: modelSubdir, withIntermediateDirectories: true)
    let mainGGUF = modelSubdir.appendingPathComponent("Qwen4-Test-Q4.gguf")
    let mmprojGGUF = modelsRoot.appendingPathComponent("mmproj-F16.gguf")
    try Data(repeating: 0, count: 16).write(to: mainGGUF)
    try Data(repeating: 0, count: 16).write(to: mmprojGGUF)

    let settingsStore = AppSettingsStore(
      configURL: tmp.appendingPathComponent("config.json"),
      extraModelsDirs: [modelsRoot.path]
    )
    final class ProgressBox: @unchecked Sendable {
      let lock = NSLock()
      var value: Double? = nil
    }
    let progressBox = ProgressBox()
    let manager = ModelSessionManager(
      settingsStore: settingsStore,
      progressLoader: { _, _, reportProgress in
        reportProgress(0.45, "Layer 18/40 loaded")
        progressBox.lock.lock()
        progressBox.value = 0.45
        progressBox.lock.unlock()
        return MockChatEngine()
      }
    )
    let scanned = manager.scanLocalModels()
    #expect(scanned.count == 1)
    #expect(scanned[0].name == "Qwen4-Test-Q4")
    #expect(scanned[0].hasVision == true)
    #expect(scanned[0].mmprojPath?.hasSuffix("mmproj-F16.gguf") == true)

    // 3. progressLoader が loadingProgress を報告し完了後にクリアすること
    let loadedState = try manager.loadModel(
      request: ModelLoadRequest(path: modelSubdir.path),
      asyncLoad: false
    )
    #expect(loadedState.status == "ready")
    #expect(loadedState.loadingProgress == nil)
    progressBox.lock.lock()
    let seenProg = progressBox.value
    progressBox.lock.unlock()
    #expect(seenProg == 0.45)

    // 4. Studio HTML に UI ポリッシュ要素（ライトボックス・サイドバートグル・進捗バー・mmproj 入力欄・フェーズ表示）が含まれること
    #expect(WebUI.indexHTML.contains("id=\"imageLightbox\""))
    #expect(WebUI.indexHTML.contains("id=\"sidebarToggleBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"globalBannerProgressRow\""))
    #expect(WebUI.indexHTML.contains("id=\"manualMmprojPath\""))
    #expect(WebUI.indexHTML.contains("msg-phase-status"))
    #expect(WebUI.indexHTML.contains("white-space: nowrap;"))
  }

  @Test(
    "Studio productivity: session pinning sort order, reasoning_duration_sec, Markdown/context/template/file-attach UI"
  )
  func testStudioProductivityFeatures() throws {
    let tmp = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-prod-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmp) }

    let store = ChatSessionStore(directoryURL: tmp.appendingPathComponent("sessions"))
    let router = OpenAIRouter(engine: MockChatEngine(), sessionStore: store)
    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var collected = Data()
      router.handle(request: req) { chunk in
        collected.append(chunk)
        return true
      }
      return splitHTTPResponse(collected) ?? ("", Data())
    }

    // 1. 2 件保存し、古い方を PUT {"pinned": true} でピン留めすると一覧の先頭へ来ること
    _ = try store.save(
      ChatSessionRecord(
        id: "sess-old",
        title: "古い重要セッション",
        messages: [
          StoredChatMessage(role: "user", content: "hi"),
          StoredChatMessage(
            role: "assistant",
            content: "hello",
            reasoningContent: "step 1",
            reasoningDurationSec: 2.4
          ),
        ]
      )
    )
    _ = try store.save(
      ChatSessionRecord(
        id: "sess-new",
        title: "新しいセッション",
        messages: [StoredChatMessage(role: "user", content: "latest")],
        updatedAt: Int(Date().timeIntervalSince1970) + 10
      )
    )

    let (pinHead, pinBody) = invoke(
      HTTPRequest(
        method: "PUT",
        path: "/api/sessions/sess-old",
        body: Data(#"{"pinned":true}"#.utf8)
      )
    )
    #expect(pinHead.contains("200 OK"))
    let pinnedRecord = try JSONDecoder().decode(ChatSessionRecord.self, from: pinBody)
    #expect(pinnedRecord.pinned == true)
    #expect(pinnedRecord.messages[1].reasoningDurationSec == 2.4)

    let (listHead, listBody) = invoke(HTTPRequest(method: "GET", path: "/api/sessions"))
    #expect(listHead.contains("200 OK"))
    let summaries = try JSONDecoder().decode([ChatSessionSummary].self, from: listBody)
    #expect(summaries.count == 2)
    #expect(summaries[0].id == "sess-old")
    #expect(summaries[0].pinned == true)
    #expect(summaries[1].id == "sess-new")
    #expect(summaries[1].pinned == false)

    // 2. Studio HTML に Markdown 描画・コンテキストメーター・検索・ファイル添付・テンプレ要素が含まれること
    #expect(WebUI.indexHTML.contains("id=\"sessionSearchInput\""))
    #expect(WebUI.indexHTML.contains("id=\"systemPromptTemplateSelect\""))
    #expect(WebUI.indexHTML.contains("id=\"contextMeterBar\""))
    #expect(WebUI.indexHTML.contains("id=\"attachTextFileBtn\""))
    #expect(WebUI.indexHTML.contains("id=\"textAttachmentsBar\""))
    #expect(WebUI.indexHTML.contains("function renderMarkdownInto("))
    #expect(WebUI.indexHTML.contains("編集して再送信"))
  }

  @Test(
    "Studio developer logs (/api/debug/requests), model profile auto-memory, and image resolution mode"
  )
  func testStudioDeveloperLogsModelProfilesAndImageModes() throws {
    let tmp = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-devlogs-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmp) }

    // 1. OpenAIRouter が /v1/chat/completions と /v1/responses を APIDebugLogStore へ記録し取得/クリアできること
    let debugLogs = APIDebugLogStore(maxEntries: 50)
    let router = OpenAIRouter(engine: MockChatEngine(), apiDebugLogs: debugLogs)
    func invoke(_ req: HTTPRequest) -> (String, Data) {
      var out = Data()
      router.handle(request: req) { chunk in
        out.append(chunk)
        return true
      }
      return splitHTTPResponse(out) ?? ("", Data())
    }

    let chatBody = Data(
      #"{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hello Inspector"}],"stream":false}"#
        .utf8
    )
    let (cHead, _) = invoke(
      HTTPRequest(method: "POST", path: "/v1/chat/completions", body: chatBody)
    )
    #expect(cHead.contains("200 OK"))

    let respBody = Data(
      #"{"model":"Qwen4-35B-A3B","input":"Ping Responses API","stream":false}"#.utf8
    )
    let (rHead, _) = invoke(
      HTTPRequest(method: "POST", path: "/v1/responses", body: respBody)
    )
    #expect(rHead.contains("200 OK"))

    let (logHead, logBody) = invoke(HTTPRequest(method: "GET", path: "/api/debug/requests"))
    #expect(logHead.contains("200 OK"))
    let entries = try JSONDecoder().decode([APIDebugLogEntry].self, from: logBody)
    #expect(entries.count == 2)
    #expect(entries[0].endpoint == "/v1/responses")
    #expect(entries[0].statusCode == 200)
    #expect(entries[0].requestPreview.contains("Ping Responses API"))
    #expect(entries[1].endpoint == "/v1/chat/completions")
    #expect(entries[1].requestPreview.contains("Hello Inspector"))

    let (clrHead, clrBody) = invoke(
      HTTPRequest(method: "POST", path: "/api/debug/requests/clear")
    )
    #expect(clrHead.contains("200 OK"))
    let afterClear = try JSONDecoder().decode([APIDebugLogEntry].self, from: clrBody)
    #expect(afterClear.isEmpty)

    // 2. モデルごとの推奨設定自動記憶（ModelProfileSettings）がロード時に自動保存・自動復元されること
    let modelDir = tmp.appendingPathComponent("Qwen4-Profile-Test", isDirectory: true)
    try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
    let mmprojFile = tmp.appendingPathComponent("mmproj-F16.gguf")
    try Data(repeating: 0, count: 8).write(to: mmprojFile)

    let settingsStore = AppSettingsStore(configURL: tmp.appendingPathComponent("config.json"))
    var updated = settingsStore.current()
    updated.imageResizeMode = .high
    _ = try settingsStore.update(updated)
    #expect(settingsStore.current().imageResizeMode == .high)

    final class CapturedLoadBox: @unchecked Sendable {
      let lock = NSLock()
      var lastKV = ""
      var lastMMProj: String? = nil
    }
    let captured = CapturedLoadBox()
    let manager = ModelSessionManager(
      settingsStore: settingsStore,
      loader: { req, eng in
        captured.lock.lock()
        captured.lastKV = eng.kvPrecision
        captured.lastMMProj = req.mmprojPath
        captured.lock.unlock()
        return MockChatEngine()
      }
    )

    // 初回ロード: f16 KV + mmproj を明示指定 → modelProfiles へ自動保存される
    let firstEngine = EngineLoadSettings(backend: "cpu", kvPrecision: "f16")
    _ = try manager.loadModel(
      request: ModelLoadRequest(
        path: modelDir.path,
        mmprojPath: mmprojFile.path,
        engine: firstEngine
      ),
      asyncLoad: false
    )
    let canonicalKey = modelDir.standardizedFileURL.path
    #expect(settingsStore.current().modelProfiles[canonicalKey]?.engine.kvPrecision == "f16")
    #expect(settingsStore.current().modelProfiles[canonicalKey]?.mmprojPath == mmprojFile.path)

    // グローバル既定を f32 に変更したうえで engine/mmproj 未指定ロード → モデル別プロファイルから f16 & mmproj が自動復元されること
    var resetGlobal = settingsStore.current()
    resetGlobal.engine = EngineLoadSettings(backend: "cpu", kvPrecision: "f32")
    _ = try settingsStore.update(resetGlobal)

    _ = try manager.loadModel(
      request: ModelLoadRequest(path: modelDir.path),
      asyncLoad: false
    )
    captured.lock.lock()
    let restoredKV = captured.lastKV
    let restoredMM = captured.lastMMProj
    captured.lock.unlock()
    #expect(restoredKV == "f16")
    #expect(restoredMM == mmprojFile.path)

    // 3. Studio HTML に Developer Logs・解像度モード・入力概算バッジが含まれること
    #expect(WebUI.indexHTML.contains("id=\"devLogsCard\""))
    #expect(WebUI.indexHTML.contains("id=\"devLogsBody\""))
    #expect(WebUI.indexHTML.contains("id=\"devLogDetailBox\""))
    #expect(WebUI.indexHTML.contains("id=\"imageResolutionSelect\""))
    #expect(WebUI.indexHTML.contains("id=\"draftTokenEstimate\""))
  }

  @Test("Phase 12-2: Qwen4ChatEngine の MTP 投機的ストリーミングが通常生成と一致し動的切替・キャッシュ整合を保つ")
  func testChatEngineSpeculativeStreamingAndDynamicToggle() throws {
    let fixtureDir = tinyQwen4FixtureDir()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let baseStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )

    // Layer 3 重みを再利用して mtp.* 重みを合成する最小オーバーレイ（サーバー側 E2E 検証用）
    final class ServerMTPOverlayStore: WeightStore {
      let base: any WeightStore
      let aliases: [String: String]
      let extras: [String: (TensorMetadata, Data)]
      let tensorNames: [String]

      init(base: any WeightStore, config: Qwen4Config) throws {
        self.base = base
        let l3 = "model.language_model.layers.3"
        let m0 = "mtp.layers.0"
        let fm = "model.language_model.hyper_connection_mixer"
        let mfm = "mtp.hyper_connection_mixer"
        let suffixes = [
          "attn_hyper_connection.hc_norm.weight",
          "attn_hyper_connection.input_mix_weight_down.weight",
          "attn_hyper_connection.input_mix_weight_up.weight",
          "attn_hyper_connection.block_inject_weight.weight",
          "self_attn.q_proj.weight",
          "self_attn.k_proj.weight",
          "self_attn.v_proj.weight",
          "self_attn.o_proj.weight",
          "self_attn.q_norm.weight",
          "self_attn.k_norm.weight",
          "mlp_hyper_connection.hc_norm.weight",
          "mlp_hyper_connection.input_mix_weight_down.weight",
          "mlp_hyper_connection.input_mix_weight_up.weight",
          "mlp_hyper_connection.block_inject_weight.weight",
          "mlp.gate.weight",
          "mlp.experts.gate_up_proj",
          "mlp.experts.down_proj",
          "mlp.shared_expert.gate_proj.weight",
          "mlp.shared_expert.up_proj.weight",
          "mlp.shared_expert.down_proj.weight",
          "mlp.shared_expert_gate.weight",
        ]
        var a: [String: String] = [:]
        for s in suffixes { a["\(m0).\(s)"] = "\(l3).\(s)" }
        for s in [
          "hc_norm.weight",
          "input_mix_weight_down.weight",
          "input_mix_weight_up.weight",
        ] {
          a["\(mfm).\(s)"] = "\(fm).\(s)"
        }
        self.aliases = a

        func f32Data(_ vals: [Float]) -> Data {
          vals.withUnsafeBytes { Data($0) }
        }
        let h = config.hiddenSize
        let hcW = config.hyperConnectionWidth
        var ex: [String: (TensorMetadata, Data)] = [:]
        let embNorm = [Float](repeating: 0, count: h)
        ex["mtp.pre_fc_norm_embedding.weight"] = (
          TensorMetadata(
            name: "mtp.pre_fc_norm_embedding.weight",
            shape: try TensorShape([h]),
            quantFormat: .none(.float32),
            byteOffset: 0,
            byteLength: h * 4
          ),
          f32Data(embNorm)
        )
        let hidNorm = [Float](repeating: 0, count: hcW)
        ex["mtp.pre_fc_norm_hidden.weight"] = (
          TensorMetadata(
            name: "mtp.pre_fc_norm_hidden.weight",
            shape: try TensorShape([hcW]),
            quantFormat: .none(.float32),
            byteOffset: 0,
            byteLength: hcW * 4
          ),
          f32Data(hidNorm)
        )
        var eh = [Float](repeating: 0, count: h * h * 2)
        for r in 0..<h {
          eh[r * (h * 2) + r] = 0.5
          eh[r * (h * 2) + h + r] = 0.5
        }
        ex["mtp.eh_proj.weight"] = (
          TensorMetadata(
            name: "mtp.eh_proj.weight",
            shape: try TensorShape([h, h * 2]),
            quantFormat: .none(.float32),
            byteOffset: 0,
            byteLength: eh.count * 4
          ),
          f32Data(eh)
        )
        self.extras = ex
        self.tensorNames = Array(Set(base.tensorNames + a.keys + ex.keys)).sorted()
      }

      func metadata(for name: String) -> TensorMetadata? {
        if let e = extras[name] { return e.0 }
        if let src = aliases[name] { return base.metadata(for: src) }
        return base.metadata(for: name)
      }

      func withTensorBytes<R>(
        for name: String,
        _ body: (UnsafeRawBufferPointer) throws -> R
      ) throws -> R {
        if let e = extras[name] { return try e.1.withUnsafeBytes(body) }
        if let src = aliases[name] { return try base.withTensorBytes(for: src, body) }
        return try base.withTensorBytes(for: name, body)
      }
    }

    let mtpStore = try ServerMTPOverlayStore(base: baseStore, config: config)
    let baseModel = try Qwen4Model(config: config, from: mtpStore, backend: CPUBackend())
    let specModel = try Qwen4Model(config: config, from: mtpStore, backend: CPUBackend())
    #expect(specModel.hasMTP)

    final class ToggleBox: @unchecked Sendable {
      let lock = NSLock()
      var enabled = true
      var draftTokens = 3
    }
    let toggle = ToggleBox()

    let baseEngine = Qwen4ChatEngine(
      modelId: "tiny-qwen4",
      model: baseModel,
      tokenizer: nil,
      kvPrecision: .float16,
      speculative: false
    )
    let specEngine = Qwen4ChatEngine(
      modelId: "tiny-qwen4",
      model: specModel,
      tokenizer: nil,
      kvPrecision: .float16,
      speculative: true,
      draftTokens: 3,
      speculativeSettingsProvider: {
        toggle.lock.lock()
        defer { toggle.lock.unlock() }
        return (toggle.enabled, toggle.draftTokens)
      }
    )

    // 1. Greedy Turn 1 & Turn 2（Prompt Cache ヒット込み）で非投機エンジンと完全一致
    let req1 = ChatCompletionRequest(
      model: "tiny-qwen4",
      messages: [
        OpenAIChatMessage(role: "system", content: "SystemPromptABCDEF"),
        OpenAIChatMessage(role: "user", content: "HelloWorld1234"),
      ],
      temperature: 0.0,
      maxTokens: 8,
      stream: true
    )
    var baseStream1 = ""
    var specStream1 = ""
    let baseSum1 = try baseEngine.streamChatCompletion(request: req1) { ev in
      if let c = ev.contentDelta { baseStream1 += c }
      return true
    }
    let specSum1 = try specEngine.streamChatCompletion(request: req1) { ev in
      if let c = ev.contentDelta { specStream1 += c }
      return true
    }
    #expect(specSum1.fullContent == baseSum1.fullContent)
    #expect(specStream1 == baseStream1)
    #expect(specSum1.completionTokens == 8)

    // Turn 2: 同一プレフィックス + 追記メッセージ（Prompt Cache 再利用 + MTP キャッシュ同期）
    let req2 = ChatCompletionRequest(
      model: "tiny-qwen4",
      messages: [
        OpenAIChatMessage(role: "system", content: "SystemPromptABCDEF"),
        OpenAIChatMessage(role: "user", content: "HelloWorld1234"),
        OpenAIChatMessage(role: "assistant", content: "Reply"),
        OpenAIChatMessage(role: "user", content: "FollowUp"),
      ],
      temperature: 0.0,
      maxTokens: 6,
      stream: true
    )
    let baseSum2 = try baseEngine.streamChatCompletion(request: req2) { _ in true }
    let specSum2 = try specEngine.streamChatCompletion(request: req2) { _ in true }
    #expect(specSum2.fullContent == baseSum2.fullContent)
    #expect(specSum2.cachedPromptTokens > 0)

    // 2. クライアント途中キャンセル時でもキャッシュが壊れず後続リクエストが一致すること
    var cancelCount = 0
    let cancelSum = try specEngine.streamChatCompletion(request: req1) { _ in
      cancelCount += 1
      return cancelCount < 2
    }
    #expect(cancelSum.finishReason == "cancelled")

    // 3. 確率的サンプリング（temperature = 0.7, topK = 4）+ 動的 OFF -> ON 切替でも正常生成すること
    let stochReq = ChatCompletionRequest(
      model: "tiny-qwen4",
      messages: [OpenAIChatMessage(role: "user", content: "StochasticTest")],
      temperature: 0.7,
      topP: 0.9,
      topK: 4,
      maxTokens: 6,
      stream: true,
      seed: 123
    )
    let stochOn = try specEngine.streamChatCompletion(request: stochReq) { _ in true }
    #expect(stochOn.completionTokens == 6)

    toggle.lock.lock()
    toggle.enabled = false
    toggle.lock.unlock()
    let afterOff = try specEngine.streamChatCompletion(request: req1) { _ in true }
    #expect(afterOff.fullContent == baseSum1.fullContent)

    toggle.lock.lock()
    toggle.enabled = true
    toggle.lock.unlock()
    let afterReOn = try specEngine.streamChatCompletion(request: req1) { _ in true }
    #expect(afterReOn.fullContent == baseSum1.fullContent)
  }

  @Test("OpenAI Chat/Responses API・AppSettings 後方互換・Studio UI で反復ペナルティ 3 項目が透過連携する")
  func testRepetitionPenaltiesAPIAndSettingsWiring() throws {
    // 1. ChatCompletionRequest JSON デコード
    let chatJSON = Data(
      """
      {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.7,
        "presence_penalty": 1.5,
        "frequency_penalty": 0.25,
        "repetition_penalty": 1.1
      }
      """.utf8
    )
    let chatReq = try JSONDecoder().decode(ChatCompletionRequest.self, from: chatJSON)
    #expect(chatReq.presencePenalty == 1.5)
    #expect(chatReq.frequencyPenalty == 0.25)
    #expect(chatReq.repetitionPenalty == 1.1)

    // 2. ResponsesRequest -> ChatCompletionRequest 透過変換
    let respJSON = Data(
      """
      {
        "model": "qwen4",
        "input": "hello",
        "presence_penalty": 1.25,
        "frequency_penalty": 0.5,
        "repetition_penalty": 1.15
      }
      """.utf8
    )
    let respReq = try JSONDecoder().decode(ResponsesRequest.self, from: respJSON)
    let converted = ResponsesRequestConverter.convert(request: respReq)
    #expect(converted.presencePenalty == 1.25)
    #expect(converted.frequencyPenalty == 0.5)
    #expect(converted.repetitionPenalty == 1.15)

    // 3. 既存 config.json（ペナルティ項目未保存の旧形式）からの後方互換デコード
    let legacySamplingJSON = Data(
      """
      {
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "max_tokens": 2048,
        "reasoning_effort": "high",
        "system_prompt": "test"
      }
      """.utf8
    )
    let decodedLegacy = try JSONDecoder().decode(
      DefaultSamplingSettings.self, from: legacySamplingJSON)
    #expect(decodedLegacy.temperature == 0.8)
    #expect(decodedLegacy.presencePenalty == 0.0)
    #expect(decodedLegacy.frequencyPenalty == 0.0)
    #expect(decodedLegacy.repetitionPenalty == 1.0)

    // 4. Studio WebUI に反復ペナルティ入力欄と Qwen4 非思考推奨 presence_penalty: 1.5 が含まれること
    #expect(WebUI.indexHTML.contains("id=\"presencePenalty\""))
    #expect(WebUI.indexHTML.contains("id=\"frequencyPenalty\""))
    #expect(WebUI.indexHTML.contains("id=\"repetitionPenalty\""))
    #expect(WebUI.indexHTML.contains("presence_penalty: 1.5"))
  }

  @Test("Studio WebUI の全推論パラメータにホバー説明ツールチップが紐付いている")
  func testStudioParameterTooltipsWiring() {
    let html = WebUI.indexHTML
    #expect(html.contains("id=\"paramTooltip\""))
    #expect(html.contains("function initParamTooltips()"))
    let expectedTips = [
      "preset",
      "system_prompt_template",
      "system_prompt",
      "reasoning_effort",
      "max_tokens",
      "temperature",
      "top_p",
      "top_k",
      "min_p",
      "presence_penalty",
      "frequency_penalty",
      "repetition_penalty",
    ]
    for key in expectedTips {
      #expect(html.contains("data-param-tip=\"\(key)\""))
      #expect(html.contains("\(key): {"))
    }
  }
}
