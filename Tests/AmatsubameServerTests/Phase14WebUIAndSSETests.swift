import AmatsubameModel
import AmatsubameServer
import Foundation
import Testing

private final class DummyChatBackend: ChatInferenceBackend, Sendable {
  let modelId: String = "dummy-qwen4"
  let backendDescription: String = "CPU"

  func metricsSnapshot() -> ServerMetricsSnapshot {
    ServerMetricsSnapshot(
      model: modelId,
      backend: backendDescription,
      kernelTier: "baseline",
      vramBytes: 0,
      hostRSSBytes: nil,
      kvPrecision: "f16",
      lastKVCacheBytes: 0,
      totalRequests: 0,
      totalPromptTokens: 0,
      totalCompletionTokens: 0,
      lastTTFTMs: 0,
      lastPrefillTokensPerSec: 0,
      lastDecodeTokensPerSec: 0,
      isGenerating: false,
      currentPhase: "idle",
      liveDecodeTokensPerSec: 0,
      activePromptTokens: 0,
      activeGeneratedTokens: 0,
      peakDecodeTokensPerSec: 0,
      offload: nil,
      sparse: nil,
      promptCache: nil,
      recentRequests: []
    )
  }

  func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    _ = try onEvent(GenerationEvent(contentDelta: "hello"))
    return GenerationSummary(
      promptTokens: 4,
      cachedPromptTokens: 0,
      completionTokens: 1,
      finishReason: "stop",
      fullReasoning: nil,
      fullContent: "hello",
      toolCalls: []
    )
  }
}

@Suite("Phase 14-5: SSE Pre-Validation, Developer Logs & Studio WebUI Tests")
struct Phase14WebUIAndSSETests {
  @Test("Streaming /v1/chat/completions rejects invalid top_p and repetition_penalty with HTTP 400")
  func ssePreValidatesSamplingParameters() {
    let router = OpenAIRouter(engine: DummyChatBackend())

    // top_p == 0.0 (stream: true) は SSE 200 を送る前に 400 Bad Request を返すこと。
    let badTopPBody = Data(
      """
      {"model":"dummy","stream":true,"top_p":0.0,"messages":[{"role":"user","content":"hi"}]}
      """.utf8
    )
    let req1 = HTTPRequest(
      method: "POST", path: "/v1/chat/completions", headers: [:], body: badTopPBody
    )
    var chunks1 = Data()
    router.handle(request: req1) { chunk in
      chunks1.append(chunk)
      return true
    }
    let text1 = String(decoding: chunks1, as: UTF8.self)
    #expect(text1.hasPrefix("HTTP/1.1 400 Bad Request"))
    #expect(!text1.contains("text/event-stream"))

    // repetition_penalty == 1e-38 (stream: true) も 400 Bad Request を返すこと。
    let badRepBody = Data(
      """
      {"model":"dummy","stream":true,"repetition_penalty":1e-38,"messages":[{"role":"user","content":"hi"}]}
      """.utf8
    )
    let req2 = HTTPRequest(
      method: "POST", path: "/v1/chat/completions", headers: [:], body: badRepBody
    )
    var chunks2 = Data()
    router.handle(request: req2) { chunk in
      chunks2.append(chunk)
      return true
    }
    let text2 = String(decoding: chunks2, as: UTF8.self)
    #expect(text2.hasPrefix("HTTP/1.1 400 Bad Request"))

    // /v1/responses (stream: true) も不正な top_p を HTTP 400 で弾くこと。
    let badRespBody = Data(
      """
      {"model":"dummy","stream":true,"top_p":0.0,"input":"hi"}
      """.utf8
    )
    let req3 = HTTPRequest(
      method: "POST", path: "/v1/responses", headers: [:], body: badRespBody
    )
    var chunks3 = Data()
    router.handle(request: req3) { chunk in
      chunks3.append(chunk)
      return true
    }
    let text3 = String(decoding: chunks3, as: UTF8.self)
    #expect(text3.hasPrefix("HTTP/1.1 400 Bad Request"))
    #expect(!text3.contains("text/event-stream"))
  }

  @Test("Developer Logs (/api/debug/requests) records sampling and repetition penalty fields")
  func developerLogsRecordPenalties() throws {
    let router = OpenAIRouter(engine: DummyChatBackend())
    let body = Data(
      """
      {"model":"dummy","stream":false,"temperature":0.7,"top_p":0.8,"top_k":20,"presence_penalty":1.5,"frequency_penalty":0.2,"repetition_penalty":1.1,"messages":[{"role":"user","content":"hi"}]}
      """.utf8
    )
    let req = HTTPRequest(method: "POST", path: "/v1/chat/completions", headers: [:], body: body)
    var out = Data()
    router.handle(request: req) { chunk in
      out.append(chunk)
      return true
    }
    let respText = String(decoding: out, as: UTF8.self)
    #expect(respText.hasPrefix("HTTP/1.1 200 OK"))

    let entries = router.apiDebugLogs.list()
    #expect(entries.count == 1)
    let first = try #require(entries.first)
    #expect(first.temperature == 0.7)
    #expect(first.topP == 0.8)
    #expect(first.topK == 20)
    #expect(first.presencePenalty == 1.5)
    #expect(first.frequencyPenalty == 0.2)
    #expect(first.repetitionPenalty == 1.1)
  }

  @Test("Studio WebUI HTML includes Phase 14-5 UX and Markdown list fixes")
  func webUIContainsPhase14Fixes() {
    let html = WebUI.indexHTML
    #expect(html.contains(#"id="topP" type="number" value="0.95" min="0.01""#))
    #expect(html.contains("0.01 〜 1.0"))
    #expect(html.contains("if (typeof hideParamTooltip === \"function\") hideParamTooltip();"))
    #expect(html.contains("ol.start = startNum;"))
    #expect(html.contains("activeAbort = null;\n            renderAllHistoryMessages();"))
    #expect(html.contains("bottom: 84px;"))
  }
}
