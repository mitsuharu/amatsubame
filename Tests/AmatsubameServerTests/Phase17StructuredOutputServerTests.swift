import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameTokenizer
import AmatsubameWeights
import Foundation
import Testing

@Suite("Phase 17-3: Structured Outputs OpenAI Server & E2E Tests")
struct Phase17StructuredOutputServerTests {
  private func tinyFixtureDir() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("AmatsubameModelTests")
      .appendingPathComponent("Fixtures")
      .appendingPathComponent("tiny-qwen4")
  }

  private func makeTinyTokenizer() throws -> BPETokenizer {
    var ranks: [[UInt8]: Int] = [[0x0A]: 0]
    var nextId = 1
    for b in UInt8(0x20)...UInt8(0x7E) {
      ranks[[b]] = nextId
      nextId += 1
    }
    let specials: [String: Int] = [
      Qwen4ChatEncoder.imStart: nextId,
      Qwen4ChatEncoder.imEnd: nextId + 1,
      Qwen4ChatEncoder.thinkOpen: nextId + 2,
      Qwen4ChatEncoder.thinkClose: nextId + 3,
    ]
    return try BPETokenizer(
      mergeableRanks: ranks,
      specialTokens: specials,
      preTokenizationPattern: nil
    )
  }

  @Test("ChatCompletionRequest と ResponsesRequest の response_format / text.format をデコード・変換できる")
  func decodeChatAndResponsesFormats() throws {
    let chatJSON = """
      {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
          "type": "json_schema",
          "json_schema": {
            "name": "weather",
            "strict": true,
            "schema": {
              "type": "object",
              "properties": { "temp": { "type": "integer" } },
              "required": ["temp"],
              "additionalProperties": false
            }
          }
        }
      }
      """
    let chatReq = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(chatJSON.utf8))
    #expect(chatReq.responseFormat?.type == "json_schema")
    #expect(chatReq.responseFormat?.jsonSchema?.name == "weather")
    #expect(chatReq.responseFormat?.jsonSchema?.strict == true)
    #expect(chatReq.responseFormat?.jsonSchema?.schema != nil)

    // Responses API は text.format がフラット構造
    let respJSON = """
      {
        "model": "qwen4",
        "input": "hello",
        "text": {
          "format": {
            "type": "json_schema",
            "name": "person",
            "strict": true,
            "schema": {
              "type": "object",
              "properties": { "name": { "type": "string" } },
              "required": ["name"],
              "additionalProperties": false
            }
          }
        }
      }
      """
    let respReq = try JSONDecoder().decode(ResponsesRequest.self, from: Data(respJSON.utf8))
    let converted = ResponsesRequestConverter.convert(request: respReq)
    #expect(converted.responseFormat?.type == "json_schema")
    #expect(converted.responseFormat?.jsonSchema?.name == "person")
    #expect(converted.responseFormat?.jsonSchema?.schema != nil)
  }

  @Test("不正な response_format は SSE 開始前に HTTP 400 を返す")
  func invalidResponseFormatReturnsHTTP400() throws {
    let dir = tinyFixtureDir()
    let cfg = try Qwen4Config.decode(
      from: try Data(contentsOf: dir.appendingPathComponent("config.json")))
    let weights = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))
    let model = try Qwen4Model(config: cfg, from: weights, backend: CPUBackend())
    let tokenizer = try makeTinyTokenizer()
    let engine = Qwen4ChatEngine(modelId: "tiny", model: model, tokenizer: tokenizer)
    let router = OpenAIRouter(engine: engine)

    let badBodies = [
      """
      {"messages":[{"role":"user","content":"hi"}],"stream":true,"response_format":{"type":"xml"}}
      """,
      """
      {"messages":[{"role":"user","content":"hi"}],"stream":true,"response_format":{"type":"json_schema"}}
      """,
      """
      {"messages":[{"role":"user","content":"hi"}],"stream":false,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"$ref":"#/$defs/unknown"}}}}
      """,
    ]

    for body in badBodies {
      let req = HTTPRequest(
        method: "POST",
        path: "/v1/chat/completions",
        headers: ["content-type": "application/json"],
        body: Data(body.utf8)
      )
      var responseData = Data()
      router.handle(request: req) { chunk in
        responseData.append(chunk)
        return true
      }
      let responseText = String(decoding: responseData, as: UTF8.self)
      #expect(
        responseText.hasPrefix("HTTP/1.1 400 Bad Request"), "Expected 400, got: \(responseText)")
    }
  }

  @Test("Tiny Qwen4 E2E で response_format: json_schema が必ず有効なスキーマ準拠 JSON を生成する")
  func tinyQwen4StructuredOutputE2E() throws {
    let dir = tinyFixtureDir()
    let cfg = try Qwen4Config.decode(
      from: try Data(contentsOf: dir.appendingPathComponent("config.json")))
    let weights = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))
    let model = try Qwen4Model(config: cfg, from: weights, backend: CPUBackend())
    let tokenizer = try makeTinyTokenizer()
    let engine = Qwen4ChatEngine(modelId: "tiny", model: model, tokenizer: tokenizer)

    // 厳密スキーマ（ブール + enum のみで構成し、短い maxTokens でも必ず JSON 完結することを検証）
    let schema: JSONValue = .object([
      "type": .string("object"),
      "properties": .object([
        "ok": .object(["type": .string("boolean")]),
        "mode": .object(["enum": .array([.string("fast"), .string("safe")])]),
      ]),
      "required": .array([.string("ok"), .string("mode")]),
      "additionalProperties": .bool(false),
    ])

    let responseFormat = OpenAIResponseFormat(
      type: "json_schema",
      jsonSchema: OpenAIJSONSchemaConfig(name: "status", schema: schema, strict: true)
    )

    // Greedy（temperature = 0）と確率的 Top-K（temperature = 0.7）の両経路を検証
    for temp: Float in [0.0, 0.7] {
      let req = ChatCompletionRequest(
        model: "tiny",
        messages: [OpenAIChatMessage(role: "user", content: "status")],
        temperature: temp,
        topK: 20,
        maxTokens: 64,
        seed: 123,
        enableThinking: false,
        responseFormat: responseFormat
      )
      let summary = try engine.streamChatCompletion(request: req) { _ in true }
      let parsed =
        try JSONSerialization.jsonObject(with: Data(summary.fullContent.utf8))
        as? [String: Any]
      let dict = try #require(parsed, "temp=\(temp) produced invalid JSON: \(summary.fullContent)")
      #expect(dict["ok"] is Bool)
      let mode = try #require(dict["mode"] as? String)
      #expect(mode == "fast" || mode == "safe")
      #expect(dict.keys.count == 2)
    }
  }
}
