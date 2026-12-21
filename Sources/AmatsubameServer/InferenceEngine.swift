import AmatsubameBackend
import AmatsubameCore
import AmatsubameModel
import AmatsubameTokenizer
import Foundation

// ストリーミング生成の 1 ステップ分の出力イベント。
public struct GenerationEvent: Sendable, Equatable {
  public let reasoningDelta: String?
  public let contentDelta: String?
  public let toolCallDelta: OpenAIToolCallDelta?

  public init(
    reasoningDelta: String? = nil,
    contentDelta: String? = nil,
    toolCallDelta: OpenAIToolCallDelta? = nil
  ) {
    self.reasoningDelta = reasoningDelta
    self.contentDelta = contentDelta
    self.toolCallDelta = toolCallDelta
  }
}

public struct GenerationSummary: Sendable, Equatable {
  public let promptTokens: Int
  public let completionTokens: Int
  public let finishReason: String
  public let fullReasoning: String?
  public let fullContent: String
  public let toolCalls: [OpenAIToolCall]

  public init(
    promptTokens: Int,
    completionTokens: Int,
    finishReason: String,
    fullReasoning: String?,
    fullContent: String,
    toolCalls: [OpenAIToolCall] = []
  ) {
    self.promptTokens = promptTokens
    self.completionTokens = completionTokens
    self.finishReason = finishReason
    self.fullReasoning = fullReasoning
    self.fullContent = fullContent
    self.toolCalls = toolCalls
  }
}

// HTTP ルーターと推論モデルを疎結合にするプロトコル（テストでは Mock で差し替え可能）。
public protocol ChatInferenceBackend: Sendable {
  var modelId: String { get }
  var backendDescription: String { get }

  // onEvent が false を返した場合はクライアント切断・キャンセルとして即座に生成を打ち切る。
  func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary

  func metricsSnapshot() -> ServerMetricsSnapshot
}

extension ChatInferenceBackend {
  public func metricsSnapshot() -> ServerMetricsSnapshot {
    ServerMetricsSnapshot(model: modelId, backend: backendDescription)
  }
}

// Qwen4Model + BPETokenizer + Qwen4ChatEncoder を統合する本番チャット推論エンジン。
// 複数 HTTP 接続からの同時推論要求をロックで直列化し、KV / SSM キャッシュの競合を防ぐ。
public final class Qwen4ChatEngine: ChatInferenceBackend, @unchecked Sendable {
  public let modelId: String
  public let backendDescription: String

  private let model: Qwen4Model
  private let tokenizer: BPETokenizer?
  private let offloadManager: OffloadManager?
  private let kvPrecision: KVStoragePrecision
  private let kvPageSize: Int
  private let chatEncoder = Qwen4ChatEncoder()
  private let inferenceLock = NSLock()
  private let metricsLock = NSLock()

  private var totalRequests = 0
  private var totalPromptTokens = 0
  private var totalCompletionTokens = 0
  private var lastTTFTMs: Double = 0
  private var lastPrefillTokensPerSec: Double = 0
  private var lastDecodeTokensPerSec: Double = 0
  private var peakDecodeTokensPerSec: Double = 0
  private var isGenerating = false
  private var currentPhase = "idle"
  private var liveDecodeTokensPerSec: Double = 0
  private var activePromptTokens = 0
  private var activeGeneratedTokens = 0
  private var lastKVCacheBytes: UInt64 = 0
  private var lastSparseStats: SparseAttentionStats?
  private var recentRequests: [RequestTelemetryRecord] = []

  public init(
    modelId: String,
    model: Qwen4Model,
    deviceSummary: String? = nil,
    tokenizer: BPETokenizer? = nil,
    offloadManager: OffloadManager? = nil,
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16
  ) {
    self.modelId = modelId
    self.backendDescription = deviceSummary ?? model.backend.capabilities.deviceName
    self.model = model
    self.tokenizer = tokenizer
    self.offloadManager = offloadManager
    self.kvPrecision = kvPrecision
    self.kvPageSize = max(1, kvPageSize)
  }

  public func metricsSnapshot() -> ServerMetricsSnapshot {
    let caps = model.backend.capabilities
    let tier: String
    switch caps.maxKernelTier {
    case .baselineCompute: tier = "baseline_compute"
    case .cooperativeMatrix: tier = "cooperative_matrix"
    case .nativeFP8: tier = "native_fp8"
    case .nativeFP4: tier = "native_fp4"
    }

    metricsLock.lock()
    let reqs = totalRequests
    let pToks = totalPromptTokens
    let cToks = totalCompletionTokens
    let ttft = lastTTFTMs
    let prefillTPS = lastPrefillTokensPerSec
    let tps = lastDecodeTokensPerSec
    let peakTPS = peakDecodeTokensPerSec
    let genActive = isGenerating
    let phase = currentPhase
    let liveTPS = liveDecodeTokensPerSec
    let actPrompt = activePromptTokens
    let actGen = activeGeneratedTokens
    let kvBytes = lastKVCacheBytes
    let sparse = lastSparseStats
    let history = recentRequests
    metricsLock.unlock()

    return ServerMetricsSnapshot(
      model: modelId,
      backend: backendDescription,
      kernelTier: tier,
      vramBytes: caps.vramBytes,
      hostRSSBytes: ModelBenchmark.readHostRSSBytes(),
      kvPrecision: kvPrecision.rawValue,
      lastKVCacheBytes: kvBytes,
      totalRequests: reqs,
      totalPromptTokens: pToks,
      totalCompletionTokens: cToks,
      lastTTFTMs: ttft,
      lastPrefillTokensPerSec: prefillTPS,
      lastDecodeTokensPerSec: tps,
      isGenerating: genActive,
      currentPhase: phase,
      liveDecodeTokensPerSec: liveTPS,
      activePromptTokens: actPrompt,
      activeGeneratedTokens: actGen,
      peakDecodeTokensPerSec: peakTPS,
      offload: offloadManager.map { ServerOffloadMetrics(from: $0.stats()) },
      sparse: sparse.map { ServerSparseMetrics(from: $0) },
      recentRequests: history
    )
  }

  public func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    guard !request.messages.isEmpty else {
      throw ModelError.invalidSamplingParameter("messages must not be empty.")
    }

    let effort = try request.reasoningEffort.map { raw -> ReasoningEffort in
      let lowered = raw.lowercased()
      if lowered == "medium" {
        // OpenAI SDK / DeepSeek Harness が送る "medium" は Qwen4 の "high" へ互換マップする。
        return .high
      }
      guard let parsed = ReasoningEffort(rawValue: lowered) else {
        throw ModelError.invalidSamplingParameter("Invalid reasoning_effort '\(raw)'.")
      }
      return parsed
    }

    let toolsDisabled = (request.toolChoice == .string("none"))
    let activeTools: [OpenAITool] = toolsDisabled ? [] : (request.tools ?? [])
    let toolDefs: [ChatToolDefinition] = activeTools.map { tool in
      ChatToolDefinition(name: tool.function.name, schemaJSON: tool.compactJSONString())
    }

    let promptTokens: [Int]
    let startsInsideThink: Bool
    if let tokenizer {
      let messages: [ChatMessage] = request.messages.map { msg in
        let role = ChatRole(rawValue: msg.role.lowercased()) ?? .user
        let calls = msg.toolCalls?.map { tc in
          ChatToolCall(
            id: tc.id,
            name: tc.function.name,
            argumentsJSON: tc.function.arguments
          )
        }
        return ChatMessage(
          role: role,
          content: msg.content,
          reasoningContent: msg.reasoningContent,
          toolCalls: calls,
          toolCallId: msg.toolCallId,
          name: msg.name
        )
      }
      let resolvedEffort = try chatEncoder.resolveReasoningEffort(
        enableThinking: request.enableThinking,
        reasoningEffort: effort
      )
      startsInsideThink = (resolvedEffort != .off)
      promptTokens = try chatEncoder.renderTokens(
        messages: messages,
        tools: toolDefs,
        using: tokenizer,
        addGenerationPrompt: true,
        enableThinking: request.enableThinking,
        reasoningEffort: effort
      )
    } else {
      // トークナイザ未同梱の Tiny フィクスチャ等ではメッセージ文字列を安全にフォールバック ID 化
      startsInsideThink = false
      let joined = request.messages.map(\.content).joined(separator: "\n")
      let vocab = max(model.config.vocabSize, 1)
      let bytes = Array(joined.utf8)
      promptTokens = bytes.isEmpty ? [1] : bytes.map { Int($0) % vocab }
    }

    let maxNewTokens = max(1, request.resolvedMaxTokens ?? 256)
    let params = SamplingParameters(
      temperature: request.temperature ?? 0.0,
      topK: request.topK ?? 20,
      topP: request.topP ?? 0.95,
      minP: request.minP ?? 0.0,
      seed: request.seed ?? 42
    )
    try params.validate()

    var stopIds: Set<Int> = []
    if let eos = model.config.eosTokenId {
      stopIds.insert(eos)
    }
    if let tokenizer, let imEnd = tokenizer.specialTokens[Qwen4ChatEncoder.imEnd] {
      stopIds.insert(imEnd)
    }
    let stopStrings = request.stop ?? []

    inferenceLock.lock()
    defer { inferenceLock.unlock() }

    var cache: Qwen4Cache? = model.makeCache(kvPrecision: kvPrecision, kvPageSize: kvPageSize)
    var rng = SeededGenerator(seed: params.seed)
    var parser = ReasoningContentParser(startsInsideThink: startsInsideThink)
    let parseToolCalls = !activeTools.isEmpty
    var toolParser = ToolCallStreamParser(tools: activeTools)
    var pendingDecodeTokens: [Int] = []
    var fullReasoning = ""
    var fullContent = ""
    var collectedToolCalls: [OpenAIToolCall] = []
    var completionTokens = 0
    var finishReason = "length"
    var cancelled = false

    func emitContentChunk(_ text: String) throws -> Bool {
      if parseToolCalls {
        for tcChunk in toolParser.push(text) {
          if let c = tcChunk.content {
            fullContent += c
            if !(try onEvent(GenerationEvent(contentDelta: c))) { return false }
          }
          if let call = tcChunk.toolCall {
            let callIndex = collectedToolCalls.count
            collectedToolCalls.append(call)
            let delta = OpenAIToolCallDelta(
              index: callIndex,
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
        fullContent += text
        return try onEvent(GenerationEvent(contentDelta: text))
      }
    }

    metricsLock.lock()
    isGenerating = true
    currentPhase = "prefill"
    activePromptTokens = promptTokens.count
    activeGeneratedTokens = 0
    liveDecodeTokensPerSec = 0
    metricsLock.unlock()

    defer {
      metricsLock.lock()
      isGenerating = false
      currentPhase = "idle"
      metricsLock.unlock()
    }

    let prefillStart = ProcessInfo.processInfo.systemUptime
    let prefillLogits = try model.forward(inputIds: promptTokens, cache: &cache)
    let ttftMs = max(0, (ProcessInfo.processInfo.systemUptime - prefillStart) * 1000.0)
    let prefillTPS = ttftMs > 0 ? (Double(promptTokens.count) / (ttftMs / 1000.0)) : 0
    let vocab = model.config.vocabSize
    let lastStart = (promptTokens.count - 1) * vocab
    var nextToken = try TokenSampler.sample(
      logits: Array(prefillLogits[lastStart..<(lastStart + vocab)]),
      parameters: params,
      generator: &rng
    )

    metricsLock.lock()
    currentPhase = "decode"
    lastTTFTMs = ttftMs
    lastPrefillTokensPerSec = prefillTPS
    lastKVCacheBytes = UInt64(cache?.totalKVCacheBytes ?? 0)
    metricsLock.unlock()

    let decodeStart = ProcessInfo.processInfo.systemUptime
    var decodeStepCount = 0

    for step in 0..<maxNewTokens {
      if stopIds.contains(nextToken) {
        finishReason = "stop"
        break
      }
      completionTokens += 1

      let piece: String
      if let tokenizer {
        // 4 バイト UTF-8（絵文字や一部漢字）が複数 BPE トークンへ分割されるため、
        // 不完全な UTF-8 置換文字 (U+FFFD) が消えるまで最大 4 トークン分を結合してから送出する。
        pendingDecodeTokens.append(nextToken)
        let candidate = tokenizer.decode(pendingDecodeTokens, skipSpecialTokens: false)
        if candidate.contains("\u{FFFD}") && pendingDecodeTokens.count < 4 {
          piece = ""
        } else {
          piece = candidate
          pendingDecodeTokens.removeAll(keepingCapacity: true)
        }
      } else {
        piece = "[\(nextToken)]"
      }

      let chunks = parser.push(piece)
      for chunk in chunks {
        if let r = chunk.reasoning {
          fullReasoning += r
          let keepGoing = try onEvent(GenerationEvent(reasoningDelta: r))
          if !keepGoing {
            cancelled = true
            break
          }
        }
        if let c = chunk.content {
          let keepGoing = try emitContentChunk(c)
          if !keepGoing {
            cancelled = true
            break
          }
        }
      }
      if cancelled {
        finishReason = "cancelled"
        break
      }

      if !stopStrings.isEmpty, stopStrings.contains(where: { fullContent.contains($0) }) {
        finishReason = "stop"
        break
      }

      if step + 1 < maxNewTokens {
        let stepLogits = try model.forward(inputIds: [nextToken], cache: &cache)
        decodeStepCount += 1
        let nowElapsed = max(0.001, ProcessInfo.processInfo.systemUptime - decodeStart)
        let runningTPS = Double(decodeStepCount) / nowElapsed
        metricsLock.lock()
        activeGeneratedTokens = completionTokens
        liveDecodeTokensPerSec = runningTPS
        if runningTPS > peakDecodeTokensPerSec { peakDecodeTokensPerSec = runningTPS }
        lastKVCacheBytes = UInt64(cache?.totalKVCacheBytes ?? 0)
        metricsLock.unlock()
        nextToken = try TokenSampler.sample(
          logits: stepLogits,
          parameters: params,
          generator: &rng
        )
      }
    }

    let decodeElapsed = max(0, ProcessInfo.processInfo.systemUptime - decodeStart)
    let decodeTPS: Double =
      (decodeStepCount > 0 && decodeElapsed > 0)
      ? Double(decodeStepCount) / decodeElapsed
      : (completionTokens > 0 && ttftMs > 0 ? Double(completionTokens) / (ttftMs / 1000.0) : 0)

    let record = RequestTelemetryRecord(
      model: modelId,
      promptTokens: promptTokens.count,
      completionTokens: completionTokens,
      ttftMs: ttftMs,
      prefillTokensPerSec: prefillTPS,
      decodeTokensPerSec: decodeTPS,
      finishReason: cancelled ? "cancelled" : finishReason
    )

    metricsLock.lock()
    totalRequests += 1
    totalPromptTokens += promptTokens.count
    totalCompletionTokens += completionTokens
    lastTTFTMs = ttftMs
    lastPrefillTokensPerSec = prefillTPS
    lastDecodeTokensPerSec = decodeTPS
    liveDecodeTokensPerSec = decodeTPS
    activeGeneratedTokens = completionTokens
    if decodeTPS > peakDecodeTokensPerSec { peakDecodeTokensPerSec = decodeTPS }
    lastKVCacheBytes = UInt64(cache?.totalKVCacheBytes ?? 0)
    lastSparseStats = cache?.totalSparseAttentionStats
    recentRequests.insert(record, at: 0)
    if recentRequests.count > 20 {
      recentRequests.removeLast(recentRequests.count - 20)
    }
    metricsLock.unlock()

    if !cancelled {
      if let tokenizer, !pendingDecodeTokens.isEmpty {
        let trailing = tokenizer.decode(pendingDecodeTokens, skipSpecialTokens: false)
        pendingDecodeTokens.removeAll()
        for chunk in parser.push(trailing) {
          if let r = chunk.reasoning {
            fullReasoning += r
            _ = try onEvent(GenerationEvent(reasoningDelta: r))
          }
          if let c = chunk.content {
            _ = try emitContentChunk(c)
          }
        }
      }
      for chunk in parser.flush() {
        if let r = chunk.reasoning {
          fullReasoning += r
          _ = try onEvent(GenerationEvent(reasoningDelta: r))
        }
        if let c = chunk.content {
          _ = try emitContentChunk(c)
        }
      }
      if parseToolCalls {
        for tcChunk in toolParser.flush() {
          if let c = tcChunk.content {
            fullContent += c
            _ = try onEvent(GenerationEvent(contentDelta: c))
          }
          if let call = tcChunk.toolCall {
            let callIndex = collectedToolCalls.count
            collectedToolCalls.append(call)
            let delta = OpenAIToolCallDelta(
              index: callIndex,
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

    if !cancelled && !collectedToolCalls.isEmpty && finishReason == "stop" {
      finishReason = "tool_calls"
    }

    return GenerationSummary(
      promptTokens: promptTokens.count,
      completionTokens: completionTokens,
      finishReason: finishReason,
      fullReasoning: fullReasoning.isEmpty ? nil : fullReasoning,
      fullContent: fullContent,
      toolCalls: collectedToolCalls
    )
  }
}
