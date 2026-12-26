import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameWeights
import Foundation
import Testing

private final class FailingMidStreamBackend: ChatInferenceBackend, Sendable {
  let modelId: String = "failing-mock"
  let backendDescription: String = "CPU"

  struct MidStreamFailure: Error, CustomStringConvertible {
    var description: String { "simulated mid-stream device failure" }
  }

  func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    _ = try onEvent(GenerationEvent(contentDelta: "partial "))
    throw MidStreamFailure()
  }
}

@Suite("Phase 15-2: Pre-SSE Request Validation, Mid-Stream Error Frame & Context Limit Tests")
struct Phase15PromptAndSSETests {
  private func tinyFixtureDir() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("AmatsubameModelTests")
      .appendingPathComponent("Fixtures")
      .appendingPathComponent("tiny-qwen4")
  }

  @Test(
    "Streaming endpoints reject invalid reasoning_effort, thinking conflict, and standby 503 before SSE"
  )
  func streamingPreValidationCoversReasoningAndStandby() {
    let standbyManager = ModelSessionManager(initialBackend: nil)
    let standbyRouter = OpenAIRouter(engine: standbyManager)

    // モデル未ロード時の stream: true は SSE 200 ではなく HTTP 503 を返すこと。
    let standbyBody = Data(
      #"{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.utf8
    )
    var out503 = Data()
    standbyRouter.handle(
      request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: standbyBody)
    ) {
      out503.append($0)
      return true
    }
    let text503 = String(decoding: out503, as: UTF8.self)
    #expect(text503.hasPrefix("HTTP/1.1 503 Service Unavailable"))
    #expect(!text503.contains("text/event-stream"))

    let router = OpenAIRouter(engine: FailingMidStreamBackend())

    // 不正な reasoning_effort は SSE 開始前に HTTP 400 で弾くこと。
    let badEffort = Data(
      #"{"model":"qwen4","stream":true,"reasoning_effort":"invalid_level","messages":[{"role":"user","content":"hi"}]}"#
        .utf8
    )
    var outEffort = Data()
    router.handle(
      request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: badEffort)
    ) {
      outEffort.append($0)
      return true
    }
    let textEffort = String(decoding: outEffort, as: UTF8.self)
    #expect(textEffort.hasPrefix("HTTP/1.1 400 Bad Request"))
    #expect(!textEffort.contains("text/event-stream"))

    // enable_thinking: false と reasoning_effort: "high" の矛盾も SSE 開始前に HTTP 400 で弾くこと。
    let conflictBody = Data(
      #"{"model":"qwen4","stream":true,"enable_thinking":false,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}"#
        .utf8
    )
    var outConflict = Data()
    router.handle(
      request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: conflictBody)
    ) {
      outConflict.append($0)
      return true
    }
    let textConflict = String(decoding: outConflict, as: UTF8.self)
    #expect(textConflict.hasPrefix("HTTP/1.1 400 Bad Request"))
  }

  @Test("Mid-stream runtime failure emits SSE error JSON payload and WebUI handles parsed.error")
  func midStreamFailureEmitsErrorFrame() {
    let router = OpenAIRouter(engine: FailingMidStreamBackend())
    let body = Data(
      #"{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.utf8
    )
    var raw = Data()
    router.handle(request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: body)) {
      raw.append($0)
      return true
    }
    let text = String(decoding: raw, as: UTF8.self)
    #expect(text.hasPrefix("HTTP/1.1 200 OK"))
    #expect(text.contains("simulated mid-stream device failure"))
    #expect(text.contains("\"server_error\""))
    #expect(WebUI.indexHTML.contains("parsed && parsed.error && parsed.error.message"))
  }

  @Test(
    "Qwen4ChatEngine rejects image without visionEncoder and prompt exceeding maxPositionEmbeddings"
  )
  func chatEnginePreValidatesVisionAndContextLimit() throws {
    let dir = tinyFixtureDir()
    let rawCfgText = try String(
      contentsOf: dir.appendingPathComponent("config.json"),
      encoding: .utf8
    )
    let smallCtxJSON = Data(
      rawCfgText.replacingOccurrences(
        of: "\"max_position_embeddings\": 1024",
        with: "\"max_position_embeddings\": 8"
      ).utf8
    )
    let cfg = try Qwen4Config.decode(from: smallCtxJSON)
    #expect(cfg.maxPositionEmbeddings == 8)
    let store = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))
    let model = try Qwen4Model(config: cfg, from: store, backend: CPUBackend())
    let engine = Qwen4ChatEngine(modelId: "tiny-ctx8", model: model)
    let router = OpenAIRouter(engine: engine)

    // Vision 非対応エンジンへの画像付き stream: true は SSE 200 ではなく HTTP 400 を返すこと。
    let imgBody = Data(
      """
      {"model":"tiny-ctx8","stream":true,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"text","text":"hi"}]}]}
      """.utf8
    )
    var outImg = Data()
    router.handle(request: HTTPRequest(method: "POST", path: "/v1/chat/completions", body: imgBody))
    {
      outImg.append($0)
      return true
    }
    let textImg = String(decoding: outImg, as: UTF8.self)
    #expect(textImg.hasPrefix("HTTP/1.1 400 Bad Request"))
    #expect(!textImg.contains("text/event-stream"))

    // max_position_embeddings (8) 超過プロンプトがエラーになり、短いプロンプト + 大きい max_tokens は残り枠へクランプされること。
    #expect(throws: ModelError.self) {
      _ = try engine.streamChatCompletion(
        request: ChatCompletionRequest(
          messages: [OpenAIChatMessage(role: "user", content: "1234567890")]
        ),
        onEvent: { _ in true }
      )
    }
    let clamped = try engine.streamChatCompletion(
      request: ChatCompletionRequest(
        messages: [OpenAIChatMessage(role: "user", content: "hi")],
        maxTokens: 100
      ),
      onEvent: { _ in true }
    )
    #expect(clamped.completionTokens <= 6)
  }
}
