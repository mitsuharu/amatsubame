import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameTokenizer
import AmatsubameWeights
import Foundation
import Testing

// 任意の演算回数後にキャンセルを発火し、さらに全バッファのリークゼロを監視するスパイバックエンド。
private final class CancellingLeakCheckBackend: ComputeBackend, @unchecked Sendable {
  private let cpu = CPUBackend()
  private let lock = NSLock()
  private var liveBuffers: Set<UInt64> = []
  private var linearCount = 0
  private let cancelAfterLinears: Int?
  private let token: InferenceCancellationToken?

  var capabilities: DeviceCapabilities { cpu.capabilities }

  var liveBufferCount: Int {
    lock.lock()
    defer { lock.unlock() }
    return liveBuffers.count
  }

  var observedLinearCalls: Int {
    lock.lock()
    defer { lock.unlock() }
    return linearCount
  }

  init(cancelAfterLinears: Int? = nil, token: InferenceCancellationToken? = nil) {
    self.cancelAfterLinears = cancelAfterLinears
    self.token = token
  }

  func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
    let buf = try cpu.allocate(bytes: bytes, usage: usage)
    lock.lock()
    liveBuffers.insert(buf.id)
    lock.unlock()
    return buf
  }

  func release(_ buffer: DeviceBuffer) {
    lock.lock()
    liveBuffers.remove(buffer.id)
    lock.unlock()
    cpu.release(buffer)
  }

  func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws {
    try cpu.upload(data, to: buffer, offset: offset)
  }

  func download(
    from buffer: DeviceBuffer, offset: Int, into destination: UnsafeMutableRawBufferPointer
  )
    throws
  {
    try cpu.download(from: buffer, offset: offset, into: destination)
  }

  func rmsNorm(
    input: TensorView,
    weight: TensorView,
    eps: Float,
    weightOffset: Float,
    groupSize: Int?,
    output: TensorView
  ) throws {
    try cpu.rmsNorm(
      input: input,
      weight: weight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: groupSize,
      output: output
    )
  }

  func linear(input: TensorView, weight: MatrixWeightView, output: TensorView) throws {
    lock.lock()
    linearCount += 1
    let current = linearCount
    lock.unlock()
    if let limit = cancelAfterLinears, current == limit {
      token?.cancel()
    }
    try cpu.linear(input: input, weight: weight, output: output)
  }

  func silu(input: TensorView, output: TensorView) throws {
    try cpu.silu(input: input, output: output)
  }

  func sigmoid(input: TensorView, output: TensorView) throws {
    try cpu.sigmoid(input: input, output: output)
  }

  func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
    try cpu.siluMul(gate: gate, up: up, output: output)
  }

  func softmax(input: TensorView, output: TensorView) throws {
    try cpu.softmax(input: input, output: output)
  }

  func embeddingLookup(table: TensorView, tokenIds: [Int], output: TensorView) throws {
    try cpu.embeddingLookup(table: table, tokenIds: tokenIds, output: output)
  }

  func applyPartialRoPE(
    tensor: TensorView,
    positions: [Int],
    rotaryDim: Int,
    ropeTheta: Double,
    output: TensorView
  ) throws {
    try cpu.applyPartialRoPE(
      tensor: tensor,
      positions: positions,
      rotaryDim: rotaryDim,
      ropeTheta: ropeTheta,
      output: output
    )
  }

  func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try cpu.elementwiseAdd(lhs: lhs, rhs: rhs, output: output)
  }

  func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try cpu.elementwiseMul(lhs: lhs, rhs: rhs, output: output)
  }
}

private final class KeepAliveMockEngine: ChatInferenceBackend, @unchecked Sendable {
  let modelId = "mock-keepalive"
  let backendDescription = "Mock"

  func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    _ = try onEvent(GenerationEvent(contentDelta: "ok"))
    return GenerationSummary(
      promptTokens: 2,
      completionTokens: 1,
      finishReason: "stop",
      fullReasoning: nil,
      fullContent: "ok"
    )
  }
}

private final class VisionDummyStore: WeightStore, @unchecked Sendable {
  let entries: [String: (TensorMetadata, Data)]
  let tensorNames: [String]

  init(config: Qwen4VisionConfig) throws {
    let e = config.embeddingLength
    let f = config.feedForwardLength
    let pf = config.patchFeatureDim
    let md = config.mergedEmbeddingLength
    let pd = config.projectionDim
    var map: [String: (TensorMetadata, Data)] = [:]

    func add(_ name: String, shape: [Int], value: Float = 0.01) throws {
      let count = shape.reduce(1, *)
      let vals = [Float](repeating: value, count: count)
      let data = vals.withUnsafeBytes { Data($0) }
      let meta = TensorMetadata(
        name: name,
        shape: try TensorShape(shape),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: data.count,
        shardName: "mem"
      )
      map[name] = (meta, data)
    }

    try add("v.patch_embd.weight", shape: [e, pf])
    try add("v.patch_embd.bias", shape: [e], value: 0)
    try add("v.position_embd.weight", shape: [4, e], value: 0)
    for b in 0..<config.blockCount {
      try add("v.blk.\(b).ln1.weight", shape: [e], value: 1)
      try add("v.blk.\(b).ln1.bias", shape: [e], value: 0)
      try add("v.blk.\(b).attn_qkv.weight", shape: [e * 3, e])
      try add("v.blk.\(b).attn_qkv.bias", shape: [e * 3], value: 0)
      try add("v.blk.\(b).attn_out.weight", shape: [e, e])
      try add("v.blk.\(b).attn_out.bias", shape: [e], value: 0)
      try add("v.blk.\(b).ln2.weight", shape: [e], value: 1)
      try add("v.blk.\(b).ln2.bias", shape: [e], value: 0)
      try add("v.blk.\(b).ffn_up.weight", shape: [f, e])
      try add("v.blk.\(b).ffn_up.bias", shape: [f], value: 0)
      try add("v.blk.\(b).ffn_down.weight", shape: [e, f])
      try add("v.blk.\(b).ffn_down.bias", shape: [e], value: 0)
    }
    try add("v.post_ln.weight", shape: [e], value: 1)
    try add("v.post_ln.bias", shape: [e], value: 0)
    try add("mm.0.weight", shape: [md, md])
    try add("mm.0.bias", shape: [md], value: 0)
    try add("mm.2.weight", shape: [pd, md])
    try add("mm.2.bias", shape: [pd], value: 0)

    self.entries = map
    self.tensorNames = map.keys.sorted()
  }

  func metadata(for name: String) -> TensorMetadata? { entries[name]?.0 }
  func withTensorBytes<R>(for name: String, _ body: (UnsafeRawBufferPointer) throws -> R) throws
    -> R
  {
    guard let e = entries[name] else { throw WeightsError.tensorNotFound(name) }
    return try e.1.withUnsafeBytes(body)
  }
}

@Suite("Phase 17-4: HTTP/1.1 Keep-Alive & Prefill/Vision Immediate Cancellation Tests")
struct Phase17KeepAliveAndCancelTests {
  private func tinyFixtureDir() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("AmatsubameModelTests")
      .appendingPathComponent("Fixtures")
      .appendingPathComponent("tiny-qwen4")
  }

  @Test("HTTPRequest.wantsKeepAlive と HTTPParser.parseIncremental が RFC 9112 準拠で動作する")
  func keepAliveParsingAndPipelining() throws {
    let raw1 = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
    let raw2 = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    let combined = Data((raw1 + raw2).utf8)

    guard case .complete(let req1, let consumed1) = HTTPParser.parseIncremental(combined) else {
      Issue.record("Expected first pipelined request to parse.")
      return
    }
    #expect(req1.path == "/health")
    #expect(req1.wantsKeepAlive == true)
    #expect(consumed1 == raw1.utf8.count)

    let remaining = Data(combined.dropFirst(consumed1))
    guard case .complete(let req2, let consumed2) = HTTPParser.parseIncremental(remaining) else {
      Issue.record("Expected second pipelined request to parse.")
      return
    }
    #expect(req2.path == "/v1/models")
    #expect(req2.wantsKeepAlive == false)
    #expect(consumed2 == raw2.utf8.count)

    let http10 = HTTPRequest(method: "GET", path: "/health", httpVersion: "HTTP/1.0")
    #expect(http10.wantsKeepAlive == false)
    let http10KA = HTTPRequest(
      method: "GET", path: "/health", httpVersion: "HTTP/1.0",
      headers: ["connection": "keep-alive"]
    )
    #expect(http10KA.wantsKeepAlive == true)
  }

  @Test("OpenAIHTTPServer が 1 本の TCP 接続で複数 HTTP/1.1 Keep-Alive リクエストを連続処理し SSE は close を維持する")
  func singleConnectionKeepAliveAndSSEClose() throws {
    let router = OpenAIRouter(engine: KeepAliveMockEngine())
    let server = try OpenAIHTTPServer(host: "127.0.0.1", port: 0, router: router)
    server.startInBackground()
    defer { server.stop() }

    let chatBody = #"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#
    let reqs: [Data] = [
      Data("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".utf8),
      Data("GET /api/metrics HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".utf8),
      Data(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: \(chatBody.utf8.count)\r\n\r\n\(chatBody)"
          .utf8
      ),
      Data("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".utf8),
    ]

    let responses = try OpenAIHTTPServer.sendRawHTTPRequestsOnSingleConnection(
      host: "127.0.0.1",
      port: server.actualPort,
      rawRequests: reqs
    )
    #expect(responses.count == 4)
    for (idx, respData) in responses.enumerated() {
      let text = String(decoding: respData, as: UTF8.self)
      #expect(text.hasPrefix("HTTP/1.1 200 OK"), "Request \(idx) failed: \(text)")
      if idx < 3 {
        #expect(text.contains("Connection: keep-alive"), "Request \(idx) should keep-alive")
        #expect(text.contains("Keep-Alive: timeout="))
      } else {
        #expect(text.contains("Connection: close"), "Final request should close")
      }
    }

    // SSE ストリーミング要求は Connection: close を維持し [DONE] まで完結する
    let sseBody = #"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#
    let sseRaw = Data(
      "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: \(sseBody.utf8.count)\r\n\r\n\(sseBody)"
        .utf8
    )
    let sseResp = try OpenAIHTTPServer.sendRawHTTPRequest(
      host: "127.0.0.1",
      port: server.actualPort,
      rawRequest: sseRaw
    )
    let sseText = String(decoding: sseResp, as: UTF8.self)
    #expect(sseText.contains("Content-Type: text/event-stream"))
    #expect(sseText.contains("Connection: close"))
    #expect(sseText.contains("data: [DONE]"))
  }

  @Test("Prefill 途中のキャンセルが次層境界で即時中断しバッファをリークせず Prompt Cache を汚染しない")
  func prefillMidFlightCancellationFreesAllBuffers() throws {
    let dir = tinyFixtureDir()
    let cfg = try Qwen4Config.decode(
      from: try Data(contentsOf: dir.appendingPathComponent("config.json")))
    let weights = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))

    // 1. まずフル Prefill での linear 回数を基準測定する
    let baselineSpy = CancellingLeakCheckBackend()
    let baselineModel = try Qwen4Model(config: cfg, from: weights, backend: baselineSpy)
    let baselineBuffersAfterLoad = baselineSpy.liveBufferCount
    var baseCache: Qwen4Cache? = baselineModel.makeCache()
    _ = try baselineModel.forwardPrefillSuffix(
      suffixTokens: [1, 2, 3, 4, 5, 6, 7, 8],
      cache: &baseCache,
      prefillChunkSize: 4
    )
    let fullLinears = baselineSpy.observedLinearCalls
    baseCache = nil
    #expect(baselineSpy.liveBufferCount == baselineBuffersAfterLoad)

    // 2. 3 回目の linear（Layer 0 途中）でキャンセルを発火 -> Layer 1 入口で即座に ModelError.cancelled
    let token = InferenceCancellationToken()
    let cancelSpy = CancellingLeakCheckBackend(cancelAfterLinears: 3, token: token)
    let cancelModel = try Qwen4Model(config: cfg, from: weights, backend: cancelSpy)
    let buffersAfterLoad = cancelSpy.liveBufferCount

    var cache: Qwen4Cache? = cancelModel.makeCache()
    #expect(throws: ModelError.cancelled) {
      _ = try cancelModel.forwardPrefillSuffix(
        suffixTokens: [1, 2, 3, 4, 5, 6, 7, 8],
        cache: &cache,
        prefillChunkSize: 4,
        cancellationToken: token
      )
    }
    cache = nil
    #expect(cancelSpy.observedLinearCalls < fullLinears)
    #expect(cancelSpy.liveBufferCount == buffersAfterLoad)

    // 3. Qwen4ChatEngine 経由のキャンセルで cancelled を返し、Prompt Cache を汚染しない
    let engineToken = InferenceCancellationToken()
    let engineSpy = CancellingLeakCheckBackend(cancelAfterLinears: 2, token: engineToken)
    let engineModel = try Qwen4Model(config: cfg, from: weights, backend: engineSpy)
    let engine = Qwen4ChatEngine(modelId: "tiny", model: engineModel)
    let req = ChatCompletionRequest(
      model: "tiny",
      messages: [OpenAIChatMessage(role: "user", content: "hello cancellation test")],
      maxTokens: 4
    )
    let summary = try engine.streamChatCompletion(
      request: req,
      cancellationToken: engineToken
    ) { _ in true }
    #expect(summary.finishReason == "cancelled")
    #expect(summary.completionTokens == 0)
    #expect(engine.promptCacheStats().cachedTokenCount == 0)
    #expect(engine.promptCacheStats().radixNodeCount == 0)
  }

  @Test("Vision Encoder 途中のキャンセルが ViT ブロック境界で即時中断し全スクラッチを解放する")
  func visionMidFlightCancellationFreesAllScratch() throws {
    let vCfg = Qwen4VisionConfig(
      imageSize: 32,
      patchSize: 16,
      spatialMergeSize: 2,
      embeddingLength: 16,
      feedForwardLength: 32,
      blockCount: 6,
      headCount: 2,
      projectionDim: 16
    )
    let store = try VisionDummyStore(config: vCfg)
    let token = InferenceCancellationToken()
    let spy = CancellingLeakCheckBackend(cancelAfterLinears: 3, token: token)
    let encoder = try Qwen4VisionEncoder(from: store, config: vCfg, backend: spy)
    let buffersAfterLoad = spy.liveBufferCount

    let img = try RGBImage(
      width: 32, height: 32, pixels: [UInt8](repeating: 128, count: 32 * 32 * 3))
    #expect(throws: ModelError.cancelled) {
      _ = try encoder.encode(
        image: img, minPixels: 32 * 32, maxPixels: 32 * 32, cancellationToken: token)
    }
    // 6 ブロック全実行（1 + 6*4 + 2 = 27 linear）よりはるかに手前で中断され、全一時バッファが解放される
    #expect(spy.observedLinearCalls < 10)
    #expect(spy.liveBufferCount == buffersAfterLoad)
  }
}
