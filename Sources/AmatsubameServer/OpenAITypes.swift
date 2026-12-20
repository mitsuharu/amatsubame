import Foundation

// OpenAI API 互換エンドポイント（/health, /v1/models, /v1/chat/completions）の
// リクエスト・レスポンス・SSE チャンクスキーマ。

public struct HealthResponse: Sendable, Codable, Equatable {
  public let status: String
  public let model: String
  public let backend: String

  public init(status: String = "ok", model: String, backend: String) {
    self.status = status
    self.model = model
    self.backend = backend
  }
}

public struct ModelCard: Sendable, Codable, Equatable {
  public let id: String
  public let object: String
  public let created: Int
  public let ownedBy: String

  enum CodingKeys: String, CodingKey {
    case id
    case object
    case created
    case ownedBy = "owned_by"
  }

  public init(
    id: String,
    object: String = "model",
    created: Int = Int(Date().timeIntervalSince1970),
    ownedBy: String = "amatsubame"
  ) {
    self.id = id
    self.object = object
    self.created = created
    self.ownedBy = ownedBy
  }
}

public struct ModelListResponse: Sendable, Codable, Equatable {
  public let object: String
  public let data: [ModelCard]

  public init(object: String = "list", data: [ModelCard]) {
    self.object = object
    self.data = data
  }
}

public struct OpenAIChatMessage: Sendable, Codable, Equatable {
  public let role: String
  public let content: String
  public let reasoningContent: String?

  enum CodingKeys: String, CodingKey {
    case role
    case content
    case reasoningContent = "reasoning_content"
  }

  public init(role: String, content: String, reasoningContent: String? = nil) {
    self.role = role
    self.content = content
    self.reasoningContent = reasoningContent
  }
}

public struct ChatCompletionRequest: Sendable, Codable, Equatable {
  public let model: String?
  public let messages: [OpenAIChatMessage]
  public let temperature: Float?
  public let topP: Float?
  public let topK: Int?
  public let minP: Float?
  public let maxTokens: Int?
  public let stream: Bool?
  public let stop: [String]?
  public let seed: UInt64?
  public let reasoningEffort: String?
  public let enableThinking: Bool?

  enum CodingKeys: String, CodingKey {
    case model
    case messages
    case temperature
    case topP = "top_p"
    case topK = "top_k"
    case minP = "min_p"
    case maxTokens = "max_tokens"
    case stream
    case stop
    case seed
    case reasoningEffort = "reasoning_effort"
    case enableThinking = "enable_thinking"
  }

  public init(
    model: String? = nil,
    messages: [OpenAIChatMessage],
    temperature: Float? = nil,
    topP: Float? = nil,
    topK: Int? = nil,
    minP: Float? = nil,
    maxTokens: Int? = nil,
    stream: Bool? = nil,
    stop: [String]? = nil,
    seed: UInt64? = nil,
    reasoningEffort: String? = nil,
    enableThinking: Bool? = nil
  ) {
    self.model = model
    self.messages = messages
    self.temperature = temperature
    self.topP = topP
    self.topK = topK
    self.minP = minP
    self.maxTokens = maxTokens
    self.stream = stream
    self.stop = stop
    self.seed = seed
    self.reasoningEffort = reasoningEffort
    self.enableThinking = enableThinking
  }
}

public struct TokenUsage: Sendable, Codable, Equatable {
  public let promptTokens: Int
  public let completionTokens: Int
  public let totalTokens: Int

  enum CodingKeys: String, CodingKey {
    case promptTokens = "prompt_tokens"
    case completionTokens = "completion_tokens"
    case totalTokens = "total_tokens"
  }

  public init(promptTokens: Int, completionTokens: Int) {
    self.promptTokens = promptTokens
    self.completionTokens = completionTokens
    self.totalTokens = promptTokens + completionTokens
  }
}

public struct ChatCompletionChoice: Sendable, Codable, Equatable {
  public let index: Int
  public let message: OpenAIChatMessage
  public let finishReason: String?

  enum CodingKeys: String, CodingKey {
    case index
    case message
    case finishReason = "finish_reason"
  }

  public init(index: Int = 0, message: OpenAIChatMessage, finishReason: String?) {
    self.index = index
    self.message = message
    self.finishReason = finishReason
  }
}

public struct ChatCompletionResponse: Sendable, Codable, Equatable {
  public let id: String
  public let object: String
  public let created: Int
  public let model: String
  public let choices: [ChatCompletionChoice]
  public let usage: TokenUsage

  public init(
    id: String,
    object: String = "chat.completion",
    created: Int = Int(Date().timeIntervalSince1970),
    model: String,
    choices: [ChatCompletionChoice],
    usage: TokenUsage
  ) {
    self.id = id
    self.object = object
    self.created = created
    self.model = model
    self.choices = choices
    self.usage = usage
  }
}

public struct ChatCompletionDelta: Sendable, Codable, Equatable {
  public let role: String?
  public let content: String?
  public let reasoningContent: String?

  enum CodingKeys: String, CodingKey {
    case role
    case content
    case reasoningContent = "reasoning_content"
  }

  public init(role: String? = nil, content: String? = nil, reasoningContent: String? = nil) {
    self.role = role
    self.content = content
    self.reasoningContent = reasoningContent
  }
}

public struct ChatCompletionChunkChoice: Sendable, Codable, Equatable {
  public let index: Int
  public let delta: ChatCompletionDelta
  public let finishReason: String?

  enum CodingKeys: String, CodingKey {
    case index
    case delta
    case finishReason = "finish_reason"
  }

  public init(index: Int = 0, delta: ChatCompletionDelta, finishReason: String? = nil) {
    self.index = index
    self.delta = delta
    self.finishReason = finishReason
  }
}

public struct ChatCompletionChunk: Sendable, Codable, Equatable {
  public let id: String
  public let object: String
  public let created: Int
  public let model: String
  public let choices: [ChatCompletionChunkChoice]
  public let usage: TokenUsage?

  public init(
    id: String,
    object: String = "chat.completion.chunk",
    created: Int = Int(Date().timeIntervalSince1970),
    model: String,
    choices: [ChatCompletionChunkChoice],
    usage: TokenUsage? = nil
  ) {
    self.id = id
    self.object = object
    self.created = created
    self.model = model
    self.choices = choices
    self.usage = usage
  }
}

public struct OpenAIErrorDetail: Sendable, Codable, Equatable {
  public let message: String
  public let type: String
  public let code: String?

  public init(message: String, type: String = "invalid_request_error", code: String? = nil) {
    self.message = message
    self.type = type
    self.code = code
  }
}

public struct OpenAIErrorResponse: Sendable, Codable, Equatable {
  public let error: OpenAIErrorDetail

  public init(message: String, type: String = "invalid_request_error", code: String? = nil) {
    self.error = OpenAIErrorDetail(message: message, type: type, code: code)
  }
}
