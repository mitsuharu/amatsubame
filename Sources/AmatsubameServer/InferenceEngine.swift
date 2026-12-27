import AmatsubameBackend

// ストリーミング生成の 1 ステップ分の出力イベント。
import AmatsubameCore

// HTTP ルーターと推論モデルを疎結合にするプロトコル（テストでは Mock で差し替え可能）。

// Qwen4Model + BPETokenizer + Qwen4ChatEncoder を統合する本番チャット推論エンジン。
// 複数 HTTP 接続からの同時推論要求をロックで直列化し、KV / SSM キャッシュの競合を防ぐ。
import AmatsubameModel

import AmatsubameTokenizer

import Foundation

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
  public let cachedPromptTokens: Int
  public let completionTokens: Int
  public let finishReason: String
  public let fullReasoning: String?
  public let fullContent: String
  public let toolCalls: [OpenAIToolCall]

  public init(
    promptTokens: Int,
    cachedPromptTokens: Int = 0,
    completionTokens: Int,
    finishReason: String,
    fullReasoning: String?,
    fullContent: String,
    toolCalls: [OpenAIToolCall] = []
  ) {
    self.promptTokens = promptTokens
    self.cachedPromptTokens = cachedPromptTokens
    self.completionTokens = completionTokens
    self.finishReason = finishReason
    self.fullReasoning = fullReasoning
    self.fullContent = fullContent
    self.toolCalls = toolCalls
  }
}
public protocol ChatInferenceBackend: Sendable {
  var modelId: String { get }
  var backendDescription: String { get }
  var supportsVision: Bool { get }

  // SSE 200 ヘッダ送出前に入力メッセージ・推論パラメータ・Vision 可否・コンテキスト上限を事前検証する。
  func validateChatRequest(_ request: ChatCompletionRequest) throws

  // onEvent が false を返した場合はクライアント切断・キャンセルとして即座に生成を打ち切る。
  func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary

  // Prefill / Vision 中の即時キャンセル通知トークンを受け取る拡張入口。
  func streamChatCompletion(
    request: ChatCompletionRequest,
    cancellationToken: InferenceCancellationToken?,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary

  func metricsSnapshot() -> ServerMetricsSnapshot
}
extension ChatInferenceBackend {
  public var supportsVision: Bool { false }

  public func streamChatCompletion(
    request: ChatCompletionRequest,
    cancellationToken: InferenceCancellationToken?,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    try streamChatCompletion(request: request, onEvent: onEvent)
  }

  public func validateChatRequest(_ request: ChatCompletionRequest) throws {
    _ = try Self.validateBaseChatRequest(request)
  }

  @discardableResult
  internal static func validateBaseChatRequest(
    _ request: ChatCompletionRequest
  ) throws -> ReasoningEffort? {
    guard !request.messages.isEmpty else {
      throw ModelError.invalidSamplingParameter("messages must not be empty.")
    }
    let effort = try request.reasoningEffort.map { raw -> ReasoningEffort in
      let lowered = raw.lowercased()
      if lowered == "medium" {
        return .high
      }
      guard let parsed = ReasoningEffort(rawValue: lowered) else {
        throw ModelError.invalidSamplingParameter("Invalid reasoning_effort '\(raw)'.")
      }
      return parsed
    }
    _ = try Qwen4ChatEncoder().resolveReasoningEffort(
      enableThinking: request.enableThinking,
      reasoningEffort: effort
    )
    try SamplingParameters(
      temperature: request.temperature ?? 0.0,
      topK: request.topK ?? 20,
      topP: request.topP ?? 0.95,
      minP: request.minP ?? 0.0,
      presencePenalty: request.presencePenalty ?? 0.0,
      frequencyPenalty: request.frequencyPenalty ?? 0.0,
      repetitionPenalty: request.repetitionPenalty ?? 1.0,
      seed: request.seed ?? 42
    ).validate()
    _ = try compileStructuredOutputConstraint(request.responseFormat)
    return effort
  }

  internal static func compileStructuredOutputConstraint(
    _ responseFormat: OpenAIResponseFormat?
  ) throws -> StructuredOutputConstraint? {
    guard let rf = responseFormat else { return nil }
    switch rf.type {
    case "text":
      return nil
    case "json_object":
      return .jsonObject
    case "json_schema":
      guard let schemaVal = rf.jsonSchema?.schema else {
        throw ModelError.invalidSamplingParameter(
          "response_format with type 'json_schema' requires 'json_schema.schema'."
        )
      }
      let data = try JSONEncoder().encode(schemaVal)
      let node = try JSONSchemaCompiler.compile(jsonData: data)
      return .jsonSchema(node)
    default:
      throw ModelError.invalidSamplingParameter(
        "Unsupported response_format.type '\(rf.type)'. Supported values: text, json_object, json_schema."
      )
    }
  }

  public func metricsSnapshot() -> ServerMetricsSnapshot {
    ServerMetricsSnapshot(model: modelId, backend: backendDescription)
  }
}
public final class Qwen4ChatEngine: ChatInferenceBackend, @unchecked Sendable {
  public let modelId: String
  public let backendDescription: String
  public var supportsVision: Bool { visionEncoder != nil }

  private let model: Qwen4Model
  private let visionEncoder: Qwen4VisionEncoder?
  private let tokenizer: BPETokenizer?
  private let offloadManager: OffloadManager?
  private let kvPrecision: KVStoragePrecision
  private let kvPageSize: Int
  private let promptCache: Qwen4PromptCache
  private let assistantTurnTokenCache = AssistantTurnTokenCache()
  private let visionInputCache = VisionInputCache()
  private let speculativeSettingsProvider: @Sendable () -> (enabled: Bool, draftTokens: Int)
  private var speculativeSession: Qwen4SpeculativeSession?
  private var cachedConstrainedVocabIndex: ConstrainedVocabIndex?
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
    visionEncoder: Qwen4VisionEncoder? = nil,
    deviceSummary: String? = nil,
    tokenizer: BPETokenizer? = nil,
    offloadManager: OffloadManager? = nil,
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16,
    promptCacheConfig: Qwen4PromptCacheConfig = Qwen4PromptCacheConfig(),
    speculative: Bool = false,
    draftTokens: Int = 3,
    speculativeSettingsProvider: (@Sendable () -> (enabled: Bool, draftTokens: Int))? = nil
  ) {
    self.modelId = modelId
    self.backendDescription = deviceSummary ?? model.backend.capabilities.deviceName
    self.model = model
    self.visionEncoder = visionEncoder
    self.tokenizer = tokenizer
    self.offloadManager = offloadManager
    self.kvPrecision = kvPrecision
    self.kvPageSize = max(1, kvPageSize)
    let staticSpeculative = speculative
    let staticDraftTokens = min(max(1, draftTokens), 16)
    self.speculativeSettingsProvider =
      speculativeSettingsProvider ?? { (staticSpeculative, staticDraftTokens) }
    var wakeupIds: Set<Int> = []
    if let thinkCloseId = tokenizer?.specialTokens[Qwen4ChatEncoder.thinkClose] {
      wakeupIds.insert(thinkCloseId)
    }
    self.speculativeSession =
      model.hasMTP
      ? Qwen4SpeculativeSession(
        model: model,
        kvPrecision: kvPrecision,
        wakeupTokenIds: wakeupIds
      )
      : nil
    let resolvedCacheConfig: Qwen4PromptCacheConfig
    if promptCacheConfig.modelFingerprint.isEmpty {
      let fp = PromptCacheDiskStore.makeModelFingerprint(
        modelId: modelId,
        config: model.config,
        kvPrecision: kvPrecision,
        kvPageSize: self.kvPageSize
      )
      resolvedCacheConfig = promptCacheConfig.withModelFingerprint(fp)
    } else {
      resolvedCacheConfig = promptCacheConfig
    }
    self.promptCache = Qwen4PromptCache(config: resolvedCacheConfig)
  }

  public func clearPromptCache(clearDisk: Bool = false) {
    inferenceLock.lock()
    defer { inferenceLock.unlock() }
    promptCache.invalidate(clearDisk: clearDisk)
    assistantTurnTokenCache.clear()
    if clearDisk {
      visionInputCache.clear()
    }
    speculativeSession?.invalidate()
  }

  public func flushPromptCacheToDisk() {
    promptCache.flushDiskWrites()
  }

  public func promptCacheStats() -> PromptCacheStats {
    promptCache.stats()
  }

  public func visionCacheStats() -> (hits: UInt64, misses: UInt64, entryCount: Int, byteCount: Int)
  {
    visionInputCache.stats()
  }

  // inferenceLock 内で初回のみ構築する語彙ビットマスク索引（248K 語彙でも数 ms・約 10 MB で再利用）。
  private func resolveConstrainedVocabIndex() -> ConstrainedVocabIndex {
    if let existing = cachedConstrainedVocabIndex {
      return existing
    }
    let index: ConstrainedVocabIndex
    if let tokenizer {
      let vocab = max(model.config.vocabSize, tokenizer.vocabSize)
      index = ConstrainedVocabIndex(
        vocabSize: vocab,
        specialTokenIds: Set(tokenizer.specialTokenIds.keys),
        bytesForToken: { id in tokenizer.rankToBytes[id] }
      )
    } else {
      let vocab = max(model.config.vocabSize, 1)
      index = ConstrainedVocabIndex(
        vocabSize: vocab,
        specialTokenIds: [],
        bytesForToken: { id in
          guard id >= 0 && id < 256 else { return nil }
          return [UInt8(id)]
        }
      )
    }
    cachedConstrainedVocabIndex = index
    return index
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
      promptCache: promptCache.config.enabled
        ? ServerPromptCacheMetrics(from: promptCache.stats()) : nil,
      recentRequests: history
    )
  }

  public func validateChatRequest(_ request: ChatCompletionRequest) throws {
    let effort = try Self.validateBaseChatRequest(request)
    let hasImages = request.messages.contains { !$0.imageURLs.isEmpty }
    var imageCountsByMessage: [[Int]] = Array(repeating: [], count: request.messages.count)
    if hasImages {
      guard let visionEncoder else {
        throw ModelError.invalidSamplingParameter(
          "Image input requires a vision encoder (mmproj GGUF). Place mmproj-*.gguf alongside the model or pass --mmproj."
        )
      }
      guard visionEncoder.config.projectionDim == model.config.hiddenSize else {
        throw ModelError.invalidSamplingParameter(
          "Vision projection dim (\(visionEncoder.config.projectionDim)) does not match model hidden_size (\(model.config.hiddenSize))."
        )
      }
      for (msgIdx, msg) in request.messages.enumerated() {
        var counts: [Int] = []
        counts.reserveCapacity(msg.imageURLs.count)
        for rawURL in msg.imageURLs {
          let estimated = try visionInputCache.validateAndEstimateTokenCount(
            dataURL: rawURL,
            config: visionEncoder.config
          )
          counts.append(estimated)
        }
        imageCountsByMessage[msgIdx] = counts
      }
    }
    if let tokenizer, model.config.maxPositionEmbeddings > 0 {
      let toolsDisabled = (request.toolChoice == .string("none"))
      let activeTools: [OpenAITool] = toolsDisabled ? [] : (request.tools ?? [])
      let toolDefs: [ChatToolDefinition] = activeTools.map { tool in
        ChatToolDefinition(name: tool.function.name, schemaJSON: tool.compactJSONString())
      }
      let messages: [ChatMessage] = request.messages.enumerated().map { idx, msg in
        let role = ChatRole(rawValue: msg.role.lowercased()) ?? .user
        let calls = msg.toolCalls?.map { tc in
          ChatToolCall(id: tc.id, name: tc.function.name, argumentsJSON: tc.function.arguments)
        }
        return ChatMessage(
          role: role,
          content: msg.content,
          reasoningContent: msg.reasoningContent,
          toolCalls: calls,
          toolCallId: msg.toolCallId,
          name: msg.name,
          imageTokenCounts: imageCountsByMessage[idx]
        )
      }
      let tokenCount = try chatEncoder.renderTokensWithBoundaries(
        messages: messages,
        tools: toolDefs,
        using: tokenizer,
        addGenerationPrompt: true,
        enableThinking: request.enableThinking,
        reasoningEffort: effort,
        assistantBodyTokensProvider: { [assistantTurnTokenCache] body in
          assistantTurnTokenCache.lookup(body)
        }
      ).tokens.count
      if tokenCount >= model.config.maxPositionEmbeddings {
        throw ModelError.invalidSamplingParameter(
          "Prompt length (\(tokenCount) tokens) reaches or exceeds model max_position_embeddings (\(model.config.maxPositionEmbeddings))."
        )
      }
    }
  }

  public func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    try streamChatCompletion(request: request, cancellationToken: nil, onEvent: onEvent)
  }

  public func streamChatCompletion(
    request: ChatCompletionRequest,
    cancellationToken: InferenceCancellationToken?,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    let effort = try Self.validateBaseChatRequest(request)
    let structuredConstraint = try Self.compileStructuredOutputConstraint(request.responseFormat)

    let toolsDisabled = (request.toolChoice == .string("none"))
    let activeTools: [OpenAITool] = toolsDisabled ? [] : (request.tools ?? [])
    let toolDefs: [ChatToolDefinition] = activeTools.map { tool in
      ChatToolDefinition(name: tool.function.name, schemaJSON: tool.compactJSONString())
    }

    let requestedMaxNewTokens = max(1, request.resolvedMaxTokens ?? 256)
    // seed 未指定時はリクエストごとに非決定論シードを生成し、Studio「再生成」等で自然なバリエーションを得る。
    let resolvedSeed = request.seed ?? UInt64.random(in: 1...UInt64.max)
    let params = SamplingParameters(
      temperature: request.temperature ?? 0.0,
      topK: request.topK ?? 20,
      topP: request.topP ?? 0.95,
      minP: request.minP ?? 0.0,
      presencePenalty: request.presencePenalty ?? 0.0,
      frequencyPenalty: request.frequencyPenalty ?? 0.0,
      repetitionPenalty: request.repetitionPenalty ?? 1.0,
      seed: resolvedSeed
    )
    try params.validate()

    let hasImages = request.messages.contains { !$0.imageURLs.isEmpty }
    if hasImages && visionEncoder == nil {
      throw ModelError.invalidSamplingParameter(
        "Image input requires a vision encoder (mmproj GGUF). Place mmproj-*.gguf alongside the model or pass --mmproj."
      )
    }

    // 事前準備: 画像フォーマット不正・非対応 URL はロック取得前に早期エラー化し、
    // すでに ViT 埋め込みが LRU キャッシュされている画像は Base64/PNG デコードもスキップする。
    var preparedImagesByMessage: [[VisionInputCache.PreparedImage]] = []
    var needsVisionEncode = false
    if hasImages {
      preparedImagesByMessage.reserveCapacity(request.messages.count)
      for msg in request.messages {
        var list: [VisionInputCache.PreparedImage] = []
        list.reserveCapacity(msg.imageURLs.count)
        for rawURL in msg.imageURLs {
          let prepared = try visionInputCache.prepareForStream(dataURL: rawURL)
          if case .needsEncode = prepared {
            needsVisionEncode = true
          }
          list.append(prepared)
        }
        preparedImagesByMessage.append(list)
      }
    }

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

    metricsLock.lock()
    isGenerating = true
    currentPhase = needsVisionEncode ? "vision" : "prefill"
    activePromptTokens = 0
    activeGeneratedTokens = 0
    liveDecodeTokensPerSec = 0
    metricsLock.unlock()

    defer {
      metricsLock.lock()
      isGenerating = false
      currentPhase = "idle"
      metricsLock.unlock()
    }

    if cancellationToken?.isCancelled == true {
      return GenerationSummary(
        promptTokens: 0,
        cachedPromptTokens: 0,
        completionTokens: 0,
        finishReason: "cancelled",
        fullReasoning: nil,
        fullContent: ""
      )
    }

    // Vision Encoder が GPU バックエンドを共有する可能性があるため inferenceLock 内で実行する。
    // Turn 2 以降で同一画像が再送された場合は VisionInputCache から即座に再利用し ViT をスキップする。
    var encodedImages: [(pixelDigest: VisionDigest128, encoded: EncodedVisionImage)] = []
    var imageCountsByMessage: [[Int]] = Array(repeating: [], count: request.messages.count)
    if hasImages, let visionEncoder {
      guard visionEncoder.config.projectionDim == model.config.hiddenSize else {
        throw ModelError.invalidSamplingParameter(
          "Vision projection dim (\(visionEncoder.config.projectionDim)) does not match model hidden_size (\(model.config.hiddenSize))."
        )
      }
      do {
        for (msgIdx, items) in preparedImagesByMessage.enumerated() {
          var counts: [Int] = []
          counts.reserveCapacity(items.count)
          for item in items {
            try cancellationToken?.throwIfCancelled()
            switch item {
            case .cached(let pixelDigest, let encoded):
              encodedImages.append((pixelDigest, encoded))
              counts.append(encoded.tokenCount)
            case .needsEncode(let urlDigest, let pixelDigest, let img):
              if let raced = visionInputCache.lookupEncodedByPixel(
                pixelDigest, urlDigest: urlDigest)
              {
                encodedImages.append((pixelDigest, raced))
                counts.append(raced.tokenCount)
              } else {
                let encoded = try visionEncoder.encode(
                  image: img,
                  cancellationToken: cancellationToken
                )
                visionInputCache.recordEncoded(
                  urlDigest: urlDigest,
                  pixelDigest: pixelDigest,
                  encoded: encoded
                )
                encodedImages.append((pixelDigest, encoded))
                counts.append(encoded.tokenCount)
              }
            }
          }
          imageCountsByMessage[msgIdx] = counts
        }
      } catch ModelError.cancelled {
        return GenerationSummary(
          promptTokens: 0,
          cachedPromptTokens: 0,
          completionTokens: 0,
          finishReason: "cancelled",
          fullReasoning: nil,
          fullContent: ""
        )
      }
    }

    let promptTokens: [Int]
    let systemBoundary: Int?
    let preGenerationBoundary: Int?
    let startsInsideThink: Bool
    var visionInjections: [VisionEmbeddingInjection] = []
    var visionPadRanges: [Range<Int>] = []
    if let tokenizer {
      let messages: [ChatMessage] = request.messages.enumerated().map { idx, msg in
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
          name: msg.name,
          imageTokenCounts: imageCountsByMessage[idx]
        )
      }
      let resolvedEffort = try chatEncoder.resolveReasoningEffort(
        enableThinking: request.enableThinking,
        reasoningEffort: effort
      )
      startsInsideThink = (resolvedEffort != .off)
      let rendered = try chatEncoder.renderTokensWithBoundaries(
        messages: messages,
        tools: toolDefs,
        using: tokenizer,
        addGenerationPrompt: true,
        enableThinking: request.enableThinking,
        reasoningEffort: effort,
        assistantBodyTokensProvider: { [assistantTurnTokenCache] body in
          assistantTurnTokenCache.lookup(body)
        }
      )
      promptTokens = rendered.tokens
      systemBoundary = rendered.systemBoundary
      preGenerationBoundary = rendered.preGenerationBoundary
      if !encodedImages.isEmpty {
        guard rendered.visionPadRanges.count == encodedImages.count else {
          throw ModelError.invalidSamplingParameter(
            "Vision pad range count (\(rendered.visionPadRanges.count)) mismatch with encoded images (\(encodedImages.count))."
          )
        }
        visionPadRanges = rendered.visionPadRanges
        for (range, item) in zip(rendered.visionPadRanges, encodedImages) {
          let encoded = item.encoded
          guard range.count == encoded.tokenCount else {
            throw ModelError.invalidSamplingParameter(
              "Tokenizer did not encode <|image_pad|> as a single special token (expected \(encoded.tokenCount) tokens, got \(range.count))."
            )
          }
          visionInjections.append(
            VisionEmbeddingInjection(
              startIndex: range.lowerBound,
              tokenCount: encoded.tokenCount,
              embeddings: encoded.embeddings
            )
          )
        }
      }
    } else {
      // トークナイザ未同梱の Tiny フィクスチャ等ではメッセージ文字列を安全にフォールバック ID 化
      startsInsideThink = false
      let joined = request.messages.map(\.content).joined(separator: "\n")
      let vocab = max(model.config.vocabSize, 1)
      let bytes = Array(joined.utf8)
      var fallbackTokens: [Int] = []
      if !encodedImages.isEmpty {
        for item in encodedImages {
          let encoded = item.encoded
          let start = fallbackTokens.count
          fallbackTokens.append(contentsOf: repeatElement(0, count: encoded.tokenCount))
          visionPadRanges.append(start..<(start + encoded.tokenCount))
          visionInjections.append(
            VisionEmbeddingInjection(
              startIndex: start,
              tokenCount: encoded.tokenCount,
              embeddings: encoded.embeddings
            )
          )
        }
      }
      if bytes.isEmpty {
        if fallbackTokens.isEmpty { fallbackTokens.append(1) }
      } else {
        fallbackTokens.append(contentsOf: bytes.map { Int($0) % vocab })
      }
      promptTokens = fallbackTokens
      if encodedImages.isEmpty,
        request.messages.count >= 2,
        let firstBytes = request.messages.first?.content.utf8.count,
        firstBytes > 0, firstBytes < promptTokens.count
      {
        systemBoundary = firstBytes
      } else {
        systemBoundary = nil
      }
      preGenerationBoundary =
        (encodedImages.isEmpty && promptTokens.count > 1) ? promptTokens.count - 1 : nil
    }

    let maxContext = model.config.maxPositionEmbeddings
    if maxContext > 0 && promptTokens.count >= maxContext {
      throw ModelError.invalidSamplingParameter(
        "Prompt length (\(promptTokens.count) tokens) reaches or exceeds model max_position_embeddings (\(maxContext))."
      )
    }
    let maxNewTokens =
      maxContext > 0
      ? min(requestedMaxNewTokens, max(1, maxContext - promptTokens.count))
      : requestedMaxNewTokens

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
    currentPhase = "prefill"
    activePromptTokens = promptTokens.count
    metricsLock.unlock()

    let isGreedy = (params.temperature == 0 || params.topK == 1)
    let prefillStart = ProcessInfo.processInfo.systemUptime
    // Prompt Cache 照合・保存用のトークン列では、各 `<|image_pad|>` 範囲を画像ピクセルの
    // 128-bit ダイジェストから導出した負の仮想トークン ID 列へ置換する。
    // これにより他セッションの Radix/Disk キャッシュを一切消去せず、同一画像のマルチターンでは
    // KV/GDN/PLE を完全再利用しつつ、同解像度の別画像に対する誤ヒットをゼロにする。
    var cacheKeyTokens = promptTokens
    if !visionPadRanges.isEmpty {
      for (range, item) in zip(visionPadRanges, encodedImages) {
        for offset in 0..<range.count {
          cacheKeyTokens[range.lowerBound + offset] =
            VisionDigest128.virtualVisionCacheTokenId(
              pixelDigest: item.pixelDigest,
              tokenOffset: offset
            )
        }
      }
    }

    var cache: Qwen4Cache?
    let (preparedCache, lookup, kept) = try promptCache.prepare(
      promptTokens: cacheKeyTokens,
      model: model,
      kvPrecision: kvPrecision,
      kvPageSize: kvPageSize
    )
    cache = preparedCache
    defer {
      // 推論途中の例外で commit() へ到達しなかった場合も、退避済み VRAM スロットを確実にプールへ戻す。
      cache?.discardDeferredCheckpoints()
    }
    let reusedTokens = lookup.reusedTokens
    let retainedCheckpoints = kept
    let suffixTokens = Array(promptTokens[reusedTokens...])
    let suffixVisionInjections: [VisionEmbeddingInjection] = visionInjections.compactMap { inj in
      let shiftedStart = inj.startIndex - reusedTokens
      let shiftedEnd = shiftedStart + inj.tokenCount
      guard shiftedEnd > 0 && shiftedStart < suffixTokens.count else { return nil }
      return VisionEmbeddingInjection(
        startIndex: shiftedStart,
        tokenCount: inj.tokenCount,
        embeddings: inj.embeddings
      )
    }
    let explicitBoundaries = preGenerationBoundary.map { [$0] } ?? []
    let rawCheckpointTargets = promptCache.planCheckpointTargets(
      reusedTokens: reusedTokens,
      totalPromptTokens: promptTokens.count,
      pinnedBoundary: systemBoundary,
      explicitBoundaries: explicitBoundaries
    )
    let checkpointTargets =
      visionPadRanges.isEmpty
      ? rawCheckpointTargets
      : rawCheckpointTargets.filter { target in
        !visionPadRanges.contains { range in
          target > range.lowerBound && target < range.upperBound
        }
      }
    let specConfig = speculativeSettingsProvider()
    let activeDraftTokens = min(max(1, specConfig.draftTokens), 16)
    // Structured Outputs（文法制約デコード）中は 1 トークンごとに FSA 状態とビットマスクを更新するため MTP を一時無効化する。
    let useSpeculative =
      specConfig.enabled
      && speculativeSession != nil
      && maxNewTokens > 1
      && structuredConstraint == nil

    var constraintSession: JSONConstraintSession? = nil
    if let structuredConstraint {
      let vocabIndex = resolveConstrainedVocabIndex()
      let thinkOpenId = tokenizer?.specialTokens[Qwen4ChatEncoder.thinkOpen]
      let thinkCloseId = tokenizer?.specialTokens[Qwen4ChatEncoder.thinkClose]
      constraintSession = JSONConstraintSession(
        constraint: structuredConstraint,
        vocabIndex: vocabIndex,
        stopTokenIds: stopIds,
        thinkOpenTokenId: thinkOpenId,
        thinkCloseTokenId: thinkCloseId,
        allowLeadingThinkBlock: !startsInsideThink && thinkOpenId != nil && thinkCloseId != nil,
        startsInsideThinkBlock: startsInsideThink
      )
    }

    let nextToken: Int
    let capturedPrefillCheckpoints: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot)]
    do {
      if useSpeculative, let specSession = speculativeSession {
        let specPrefill = try specSession.beginRequest(
          promptTokens: promptTokens,
          reusedTokens: reusedTokens,
          cache: &cache,
          checkpointAtAbsoluteTokenCounts: checkpointTargets,
          pinnedBoundary: systemBoundary,
          deferCheckpointMaterialization: true,
          parameters: params,
          generator: &rng,
          embeddingInjections: suffixVisionInjections,
          cancellationToken: cancellationToken
        )
        nextToken = specPrefill.firstToken
        capturedPrefillCheckpoints = specPrefill.capturedCheckpoints
      } else {
        speculativeSession?.invalidate()
        let firstBitmask = constraintSession?.allowedTokenBitmask()
        let prefillOut = try model.forwardPrefillSuffix(
          suffixTokens: suffixTokens,
          cache: &cache,
          checkpointAtAbsoluteTokenCounts: checkpointTargets,
          pinnedBoundary: systemBoundary,
          deferCheckpointMaterialization: true,
          greedyArgmaxOnly: isGreedy,
          samplingParameters: isGreedy ? nil : params,
          logitBitmask: firstBitmask,
          embeddingInjections: suffixVisionInjections,
          cancellationToken: cancellationToken
        )
        capturedPrefillCheckpoints = prefillOut.capturedCheckpoints
        if isGreedy, let greedyToken = prefillOut.greedyTokenId {
          nextToken = greedyToken
        } else if let topK = prefillOut.lastTokenTopK {
          nextToken = try TokenSampler.sample(
            topKResult: topK,
            parameters: params,
            generator: &rng
          )
        } else {
          nextToken = try TokenSampler.sample(
            logits: prefillOut.lastTokenLogits,
            parameters: params,
            generator: &rng
          )
        }
        constraintSession?.advance(tokenId: nextToken)
      }
    } catch ModelError.cancelled {
      // Prefill 途中で中断されたキャッシュは未完状態のため promptCache へ commit せず即座に破棄する。
      speculativeSession?.invalidate()
      return GenerationSummary(
        promptTokens: promptTokens.count,
        cachedPromptTokens: reusedTokens,
        completionTokens: 0,
        finishReason: "cancelled",
        fullReasoning: nil,
        fullContent: ""
      )
    }
    let ttftMs = max(0, (ProcessInfo.processInfo.systemUptime - prefillStart) * 1000.0)
    let prefillTPS = ttftMs > 0 ? (Double(suffixTokens.count) / (ttftMs / 1000.0)) : 0
    var processedTokenHistory = cacheKeyTokens
    var emittedTokenIds: [Int] = []
    var allCheckpoints = retainedCheckpoints
    for (tokenCount, snapshot) in capturedPrefillCheckpoints {
      allCheckpoints.append(
        PromptPrefixCheckpoint(
          tokenCount: tokenCount,
          snapshot: snapshot,
          isPinned: systemBoundary == tokenCount
        )
      )
    }

    let decodeCheckpointStride =
      (promptCache.config.enabled && promptCache.config.maxCheckpoints > 0)
      ? promptCache.config.checkpointStride
      : 0
    var nextDecodeCheckpointTarget =
      decodeCheckpointStride > 0
      ? ((processedTokenHistory.count / decodeCheckpointStride) + 1) * decodeCheckpointStride
      : Int.max

    metricsLock.lock()
    currentPhase = "decode"
    lastTTFTMs = ttftMs
    lastPrefillTokensPerSec = prefillTPS
    lastKVCacheBytes = UInt64(cache?.totalKVCacheBytes ?? 0)
    metricsLock.unlock()

    func consumeToken(_ tok: Int) throws -> Bool {
      if stopIds.contains(tok) {
        finishReason = "stop"
        return false
      }
      completionTokens += 1
      emittedTokenIds.append(tok)

      let piece: String
      if let tokenizer {
        // 4 バイト UTF-8（絵文字や一部漢字）が複数 BPE トークンへ分割されるため、
        // 不完全な UTF-8 置換文字 (U+FFFD) が消えるまで最大 4 トークン分を結合してから送出する。
        pendingDecodeTokens.append(tok)
        let candidate = tokenizer.decode(pendingDecodeTokens, skipSpecialTokens: false)
        if candidate.contains("\u{FFFD}") && pendingDecodeTokens.count < 4 {
          piece = ""
        } else {
          piece = candidate
          pendingDecodeTokens.removeAll(keepingCapacity: true)
        }
      } else {
        piece = "[\(tok)]"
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
        return false
      }

      if !stopStrings.isEmpty, stopStrings.contains(where: { fullContent.contains($0) }) {
        finishReason = "stop"
        return false
      }

      return completionTokens < maxNewTokens
    }

    let decodeStart = ProcessInfo.processInfo.systemUptime
    var decodeStepCount = 0

    if maxNewTokens > 0 {
      var keepGoing = try consumeToken(nextToken)
      if keepGoing {
        if useSpeculative, let specSession = speculativeSession {
          var draftRng = SeededGenerator(seed: params.seed ^ 0xA5A5_5A5A_1234_5678)
          while keepGoing && completionTokens < maxNewTokens {
            if cancellationToken?.isCancelled == true {
              cancelled = true
              finishReason = "cancelled"
              break
            }
            let remaining = maxNewTokens - completionTokens
            let stepMetrics = try specSession.step(
              cache: &cache,
              draftTokens: activeDraftTokens,
              maxAdditionalTokens: remaining,
              parameters: params,
              adaptiveDraft: true,
              generator: &rng,
              draftGenerator: &draftRng,
              onEmittedToken: consumeToken
            )
            processedTokenHistory.append(contentsOf: stepMetrics.processedTokensAdded)
            if decodeCheckpointStride > 0
              && processedTokenHistory.count >= nextDecodeCheckpointTarget
            {
              try cache?.captureDeferredCheckpoint(
                tokenCount: processedTokenHistory.count,
                isPinned: false
              )
              nextDecodeCheckpointTarget =
                ((processedTokenHistory.count / decodeCheckpointStride) + 1)
                * decodeCheckpointStride
            }
            decodeStepCount += stepMetrics.emittedCount
            let nowElapsed = max(0.001, ProcessInfo.processInfo.systemUptime - decodeStart)
            let runningTPS = Double(decodeStepCount) / nowElapsed
            metricsLock.lock()
            activeGeneratedTokens = completionTokens
            liveDecodeTokensPerSec = runningTPS
            if runningTPS > peakDecodeTokensPerSec { peakDecodeTokensPerSec = runningTPS }
            lastKVCacheBytes = UInt64(cache?.totalKVCacheBytes ?? 0)
            metricsLock.unlock()
            if stepMetrics.stoppedEarly {
              keepGoing = false
            }
          }
        } else {
          let hasPenalties = params.logitPenaltyConfig.isActive
          var generatedCounts: [Int: Int] = [:]
          if hasPenalties {
            generatedCounts[nextToken, default: 0] += 1
          }
          var currentToken = nextToken
          while keepGoing && completionTokens < maxNewTokens {
            if cancellationToken?.isCancelled == true {
              cancelled = true
              finishReason = "cancelled"
              break
            }
            let fedToken = currentToken
            let stepBitmask = constraintSession?.allowedTokenBitmask()
            if isGreedy && !hasPenalties && stepBitmask == nil {
              currentToken = try model.forwardLastTokenGreedy(inputIds: [fedToken], cache: &cache)
            } else {
              currentToken = try model.forwardLastTokenSampled(
                inputIds: [fedToken],
                cache: &cache,
                parameters: params,
                generator: &rng,
                penaltyTokenCounts: generatedCounts,
                logitBitmask: stepBitmask
              )
            }
            constraintSession?.advance(tokenId: currentToken)
            if hasPenalties {
              generatedCounts[currentToken, default: 0] += 1
            }
            processedTokenHistory.append(fedToken)
            if decodeCheckpointStride > 0
              && processedTokenHistory.count >= nextDecodeCheckpointTarget
            {
              try cache?.captureDeferredCheckpoint(
                tokenCount: processedTokenHistory.count,
                isPinned: false
              )
              nextDecodeCheckpointTarget =
                ((processedTokenHistory.count / decodeCheckpointStride) + 1)
                * decodeCheckpointStride
            }
            decodeStepCount += 1
            let nowElapsed = max(0.001, ProcessInfo.processInfo.systemUptime - decodeStart)
            let runningTPS = Double(decodeStepCount) / nowElapsed
            metricsLock.lock()
            activeGeneratedTokens = completionTokens
            liveDecodeTokensPerSec = runningTPS
            if runningTPS > peakDecodeTokensPerSec { peakDecodeTokensPerSec = runningTPS }
            lastKVCacheBytes = UInt64(cache?.totalKVCacheBytes ?? 0)
            metricsLock.unlock()
            keepGoing = try consumeToken(currentToken)
          }
        }
      }
    }

    let decodeElapsed = max(0, ProcessInfo.processInfo.systemUptime - decodeStart)
    let decodeTPS: Double =
      (decodeStepCount > 0 && decodeElapsed > 0)
      ? Double(decodeStepCount) / decodeElapsed
      : (completionTokens > 0 && ttftMs > 0 ? Double(completionTokens) / (ttftMs / 1000.0) : 0)

    let finalKVCacheBytes = UInt64(cache?.totalKVCacheBytes ?? 0)
    let finalSparseStats = cache?.totalSparseAttentionStats

    var flushError: (any Error)? = nil
    if !cancelled {
      do {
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
      } catch {
        flushError = error
      }
    }

    if let finalCache = cache {
      // 全 SSE トークンを送出した後に、遅延退避済みチェックポイントとリーフ状態を
      // 単一バッチで回収してプレフィックスキャッシュへ返却する。
      promptCache.commit(
        cache: finalCache,
        processedTokens: processedTokenHistory,
        checkpoints: allCheckpoints,
        kvPrecision: kvPrecision,
        kvPageSize: kvPageSize
      )
      cache = nil
    }

    let record = RequestTelemetryRecord(
      model: modelId,
      promptTokens: promptTokens.count,
      cachedPromptTokens: reusedTokens,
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
    lastKVCacheBytes = finalKVCacheBytes
    lastSparseStats = finalSparseStats
    recentRequests.insert(record, at: 0)
    if recentRequests.count > 20 {
      recentRequests.removeLast(recentRequests.count - 20)
    }
    metricsLock.unlock()

    if let flushError {
      throw flushError
    }

    if !cancelled && !collectedToolCalls.isEmpty && finishReason == "stop" {
      finishReason = "tool_calls"
    }

    // 正常完了ターンの正確な生成トークン ID 列（`<think>` 以降）をキャッシュし、
    // 次ターンでの BPE 再トークナイズ揺れによる `live_exact` / MTP ライブ引き継ぎ崩壊を防ぐ。
    if !cancelled,
      let tokenizer,
      let preGen = preGenerationBoundary,
      preGen <= promptTokens.count
    {
      let assistantBodyTokens = Array(promptTokens[preGen...]) + emittedTokenIds
      let chatCalls: [ChatToolCall]? =
        collectedToolCalls.isEmpty
        ? nil
        : collectedToolCalls.map { tc in
          ChatToolCall(id: tc.id, name: tc.function.name, argumentsJSON: tc.function.arguments)
        }
      let expectedBody = chatEncoder.renderAssistantTurnBodyString(
        content: fullContent,
        reasoning: fullReasoning.isEmpty ? nil : fullReasoning,
        toolCalls: chatCalls
      )
      if tokenizer.decode(assistantBodyTokens, skipSpecialTokens: false) == expectedBody {
        assistantTurnTokenCache.store(bodyText: expectedBody, tokenIds: assistantBodyTokens)
      }
    }

    // 初回ターン等でコンパイルされた新規パイプラインをディスクへマージ保存し、
    // Ctrl+C 終了時でも 2 回目以降の起動ウォームアップを高速化する（変更なし時は O(1) no-op）。
    model.flushPipelineCachesToDisk()
    visionEncoder?.backend.flushPipelineCacheToDisk()

    return GenerationSummary(
      promptTokens: promptTokens.count,
      cachedPromptTokens: reusedTokens,
      completionTokens: completionTokens,
      finishReason: finishReason,
      fullReasoning: fullReasoning.isEmpty ? nil : fullReasoning,
      fullContent: fullContent,
      toolCalls: collectedToolCalls
    )
  }
}
