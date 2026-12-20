import AmatsubameCore
import AmatsubameModel
import AmatsubameTokenizer
import Foundation

// ストリーミング生成の 1 ステップ分の出力イベント。
public struct GenerationEvent: Sendable, Equatable {
  public let reasoningDelta: String?
  public let contentDelta: String?

  public init(reasoningDelta: String? = nil, contentDelta: String? = nil) {
    self.reasoningDelta = reasoningDelta
    self.contentDelta = contentDelta
  }
}

public struct GenerationSummary: Sendable, Equatable {
  public let promptTokens: Int
  public let completionTokens: Int
  public let finishReason: String
  public let fullReasoning: String?
  public let fullContent: String

  public init(
    promptTokens: Int,
    completionTokens: Int,
    finishReason: String,
    fullReasoning: String?,
    fullContent: String
  ) {
    self.promptTokens = promptTokens
    self.completionTokens = completionTokens
    self.finishReason = finishReason
    self.fullReasoning = fullReasoning
    self.fullContent = fullContent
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
}

// Qwen4Model + BPETokenizer + Qwen4ChatEncoder を統合する本番チャット推論エンジン。
// 複数 HTTP 接続からの同時推論要求をロックで直列化し、KV / SSM キャッシュの競合を防ぐ。
public final class Qwen4ChatEngine: ChatInferenceBackend, @unchecked Sendable {
  public let modelId: String
  public let backendDescription: String

  private let model: Qwen4Model
  private let tokenizer: BPETokenizer?
  private let chatEncoder = Qwen4ChatEncoder()
  private let inferenceLock = NSLock()

  public init(
    modelId: String,
    model: Qwen4Model,
    tokenizer: BPETokenizer? = nil
  ) {
    self.modelId = modelId
    self.backendDescription = model.backend.capabilities.deviceName
    self.model = model
    self.tokenizer = tokenizer
  }

  public func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    guard !request.messages.isEmpty else {
      throw ModelError.invalidSamplingParameter("messages must not be empty.")
    }

    let effort = try request.reasoningEffort.map { raw -> ReasoningEffort in
      guard let parsed = ReasoningEffort(rawValue: raw.lowercased()) else {
        throw ModelError.invalidSamplingParameter("Invalid reasoning_effort '\(raw)'.")
      }
      return parsed
    }

    let promptTokens: [Int]
    let startsInsideThink: Bool
    if let tokenizer {
      let messages: [ChatMessage] = request.messages.map { msg in
        let role = ChatRole(rawValue: msg.role.lowercased()) ?? .user
        return ChatMessage(
          role: role,
          content: msg.content,
          reasoningContent: msg.reasoningContent
        )
      }
      let resolvedEffort = try chatEncoder.resolveReasoningEffort(
        enableThinking: request.enableThinking,
        reasoningEffort: effort
      )
      startsInsideThink = (resolvedEffort != .off)
      promptTokens = try chatEncoder.renderTokens(
        messages: messages,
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

    let maxNewTokens = max(1, request.maxTokens ?? 256)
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

    var cache: Qwen4Cache? = model.makeCache()
    var rng = SeededGenerator(seed: params.seed)
    var parser = ReasoningContentParser(startsInsideThink: startsInsideThink)
    var fullReasoning = ""
    var fullContent = ""
    var completionTokens = 0
    var finishReason = "length"
    var cancelled = false

    let prefillLogits = try model.forward(inputIds: promptTokens, cache: &cache)
    let vocab = model.config.vocabSize
    let lastStart = (promptTokens.count - 1) * vocab
    var nextToken = try TokenSampler.sample(
      logits: Array(prefillLogits[lastStart..<(lastStart + vocab)]),
      parameters: params,
      generator: &rng
    )

    for step in 0..<maxNewTokens {
      if stopIds.contains(nextToken) {
        finishReason = "stop"
        break
      }
      completionTokens += 1

      let piece: String
      if let tokenizer {
        piece = tokenizer.decode([nextToken], skipSpecialTokens: false)
      } else {
        piece = "[\(nextToken)]"
      }

      let chunks = parser.push(piece)
      for chunk in chunks {
        if let r = chunk.reasoning { fullReasoning += r }
        if let c = chunk.content { fullContent += c }
        let keepGoing = try onEvent(
          GenerationEvent(reasoningDelta: chunk.reasoning, contentDelta: chunk.content)
        )
        if !keepGoing {
          cancelled = true
          break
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
        nextToken = try TokenSampler.sample(
          logits: stepLogits,
          parameters: params,
          generator: &rng
        )
      }
    }

    if !cancelled {
      for chunk in parser.flush() {
        if let r = chunk.reasoning { fullReasoning += r }
        if let c = chunk.content { fullContent += c }
        _ = try onEvent(
          GenerationEvent(reasoningDelta: chunk.reasoning, contentDelta: chunk.content)
        )
      }
    }

    return GenerationSummary(
      promptTokens: promptTokens.count,
      completionTokens: completionTokens,
      finishReason: finishReason,
      fullReasoning: fullReasoning.isEmpty ? nil : fullReasoning,
      fullContent: fullContent
    )
  }
}
