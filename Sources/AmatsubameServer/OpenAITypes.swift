// OpenAI API 互換エンドポイント（/health, /v1/models, /v1/chat/completions）および
// DeepSeek Harness (`dsh`) のツール呼び出し・マルチパートコンテンツ・思考履歴再生に対応した型定義。

// JSON Schema や tool_choice など任意構造の JSON を Sendable + Codable に扱う値型。

// MARK: - OpenAI Tools / Function Calling スキーマ

// MARK: - Structured Outputs（response_format: text / json_object / json_schema）

// MARK: - Chat Messages（String / null / マルチパート配列すべてを安全にデコード）

import Foundation

public enum JSONValue: Sendable, Equatable, Codable {
  case null
  case bool(Bool)
  case int(Int64)
  case double(Double)
  case string(String)
  case array([JSONValue])
  case object([String: JSONValue])

  public init(from decoder: any Decoder) throws {
    let container = try decoder.singleValueContainer()
    if container.decodeNil() {
      self = .null
    } else if let b = try? container.decode(Bool.self) {
      self = .bool(b)
    } else if let i = try? container.decode(Int64.self) {
      self = .int(i)
    } else if let d = try? container.decode(Double.self) {
      self = .double(d)
    } else if let s = try? container.decode(String.self) {
      self = .string(s)
    } else if let arr = try? container.decode([JSONValue].self) {
      self = .array(arr)
    } else if let obj = try? container.decode([String: JSONValue].self) {
      self = .object(obj)
    } else {
      throw DecodingError.dataCorruptedError(
        in: container,
        debugDescription: "Unsupported JSON value."
      )
    }
  }

  public func encode(to encoder: any Encoder) throws {
    var container = encoder.singleValueContainer()
    switch self {
    case .null:
      try container.encodeNil()
    case .bool(let b):
      try container.encode(b)
    case .int(let i):
      try container.encode(i)
    case .double(let d):
      try container.encode(d)
    case .string(let s):
      try container.encode(s)
    case .array(let arr):
      try container.encode(arr)
    case .object(let obj):
      try container.encode(obj)
    }
  }

  public func compactJSONString() -> String {
    let encoder = JSONEncoder()
    if #available(macOS 10.15, *) {
      encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    } else {
      encoder.outputFormatting = [.sortedKeys]
    }
    guard let data = try? encoder.encode(self), let text = String(data: data, encoding: .utf8)
    else {
      return "{}"
    }
    return text
  }
}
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
public struct OpenAIFunctionDefinition: Sendable, Codable, Equatable {
  public let name: String
  public let description: String?
  public let parameters: JSONValue?
  public let strict: Bool?

  public init(
    name: String,
    description: String? = nil,
    parameters: JSONValue? = nil,
    strict: Bool? = nil
  ) {
    self.name = name
    self.description = description
    self.parameters = parameters
    self.strict = strict
  }
}
public struct OpenAITool: Sendable, Codable, Equatable {
  public let type: String
  public let function: OpenAIFunctionDefinition

  public init(type: String = "function", function: OpenAIFunctionDefinition) {
    self.type = type
    self.function = function
  }

  // Qwen4 公式 <tools> ブロック向けの単一行 JSON へ変換する。
  public func compactJSONString() -> String {
    let encoder = JSONEncoder()
    if #available(macOS 10.15, *) {
      encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    } else {
      encoder.outputFormatting = [.sortedKeys]
    }
    guard let data = try? encoder.encode(self), let text = String(data: data, encoding: .utf8)
    else {
      return "{\"type\":\"function\",\"function\":{\"name\":\"\(function.name)\"}}"
    }
    return text
  }
}
public struct OpenAIFunctionCall: Sendable, Codable, Equatable {
  public let name: String
  public let arguments: String

  public init(name: String, arguments: String) {
    self.name = name
    self.arguments = arguments
  }
}
public struct OpenAIToolCall: Sendable, Codable, Equatable {
  public let id: String
  public let type: String
  public let function: OpenAIFunctionCall

  public init(id: String, type: String = "function", function: OpenAIFunctionCall) {
    self.id = id
    self.type = type
    self.function = function
  }
}
public struct OpenAIFunctionCallDelta: Sendable, Codable, Equatable {
  public let name: String?
  public let arguments: String?

  public init(name: String? = nil, arguments: String? = nil) {
    self.name = name
    self.arguments = arguments
  }
}
public struct OpenAIToolCallDelta: Sendable, Codable, Equatable {
  public let index: Int
  public let id: String?
  public let type: String?
  public let function: OpenAIFunctionCallDelta?

  public init(
    index: Int,
    id: String? = nil,
    type: String? = nil,
    function: OpenAIFunctionCallDelta? = nil
  ) {
    self.index = index
    self.id = id
    self.type = type
    self.function = function
  }
}
public struct OpenAIStreamOptions: Sendable, Codable, Equatable {
  public let includeUsage: Bool?

  enum CodingKeys: String, CodingKey {
    case includeUsage = "include_usage"
  }

  public init(includeUsage: Bool? = nil) {
    self.includeUsage = includeUsage
  }
}
public struct OpenAIJSONSchemaConfig: Sendable, Codable, Equatable {
  public let name: String?
  public let description: String?
  public let schema: JSONValue?
  public let strict: Bool?

  public init(
    name: String? = nil,
    description: String? = nil,
    schema: JSONValue? = nil,
    strict: Bool? = nil
  ) {
    self.name = name
    self.description = description
    self.schema = schema
    self.strict = strict
  }
}
public struct OpenAIResponseFormat: Sendable, Codable, Equatable {
  public let type: String
  public let jsonSchema: OpenAIJSONSchemaConfig?

  enum CodingKeys: String, CodingKey {
    case type
    case jsonSchema = "json_schema"
    // OpenAI Responses API の text.format はフラットに name/description/schema/strict を持つ。
    case name
    case description
    case schema
    case strict
  }

  public init(type: String, jsonSchema: OpenAIJSONSchemaConfig? = nil) {
    self.type = type
    self.jsonSchema = jsonSchema
  }

  public init(from decoder: any Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.type = try container.decode(String.self, forKey: .type)
    if let nested = try container.decodeIfPresent(OpenAIJSONSchemaConfig.self, forKey: .jsonSchema)
    {
      self.jsonSchema = nested
    } else if container.contains(.schema) || container.contains(.name) {
      let name = try container.decodeIfPresent(String.self, forKey: .name)
      let desc = try container.decodeIfPresent(String.self, forKey: .description)
      let schema = try container.decodeIfPresent(JSONValue.self, forKey: .schema)
      let strict = try container.decodeIfPresent(Bool.self, forKey: .strict)
      self.jsonSchema = OpenAIJSONSchemaConfig(
        name: name,
        description: desc,
        schema: schema,
        strict: strict
      )
    } else {
      self.jsonSchema = nil
    }
  }

  public func encode(to encoder: any Encoder) throws {
    var container = encoder.container(keyedBy: CodingKeys.self)
    try container.encode(type, forKey: .type)
    try container.encodeIfPresent(jsonSchema, forKey: .jsonSchema)
  }
}
private struct OpenAIImageURLObject: Decodable {
  let url: String?
}
private struct OpenAIContentPart: Decodable {
  let type: String?
  let text: String?
  let imageURL: String?

  enum CodingKeys: String, CodingKey {
    case type
    case text
    case imageURL = "image_url"
  }

  init(from decoder: any Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.type = try container.decodeIfPresent(String.self, forKey: .type)
    self.text = try container.decodeIfPresent(String.self, forKey: .text)
    if let obj = try? container.decodeIfPresent(OpenAIImageURLObject.self, forKey: .imageURL) {
      self.imageURL = obj.url
    } else if let str = try? container.decodeIfPresent(String.self, forKey: .imageURL) {
      self.imageURL = str
    } else {
      self.imageURL = nil
    }
  }
}
public struct OpenAIChatMessage: Sendable, Codable, Equatable {
  public let role: String
  public let content: String
  public let reasoningContent: String?
  public let toolCalls: [OpenAIToolCall]?
  public let toolCallId: String?
  public let name: String?
  public let imageURLs: [String]

  enum CodingKeys: String, CodingKey {
    case role
    case content
    case reasoningContent = "reasoning_content"
    case reasoning
    case toolCalls = "tool_calls"
    case toolCallId = "tool_call_id"
    case name
  }

  public init(
    role: String,
    content: String,
    reasoningContent: String? = nil,
    toolCalls: [OpenAIToolCall]? = nil,
    toolCallId: String? = nil,
    name: String? = nil,
    imageURLs: [String] = []
  ) {
    self.role = role
    self.content = content
    self.reasoningContent = reasoningContent
    self.toolCalls = toolCalls
    self.toolCallId = toolCallId
    self.name = name
    self.imageURLs = imageURLs
  }

  public init(from decoder: any Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.role = try container.decode(String.self, forKey: .role)

    // DeepSeek Harness (`dsh`) や OpenAI SDK は tool_calls 付き assistant メッセージで
    // content: null や content 省略、あるいは [{type:"text"}, {type:"image_url"}] 配列を送る。
    var collectedImages: [String] = []
    if !container.contains(.content) || (try? container.decodeNil(forKey: .content)) == true {
      self.content = ""
    } else if let str = try? container.decode(String.self, forKey: .content) {
      self.content = str
    } else if let parts = try? container.decode([OpenAIContentPart].self, forKey: .content) {
      var texts: [String] = []
      for part in parts {
        let kind = part.type ?? "text"
        if kind == "text" || kind == "input_text" {
          if let t = part.text { texts.append(t) }
        } else if kind == "image_url" || kind == "input_image" {
          if let u = part.imageURL, !u.isEmpty { collectedImages.append(u) }
        }
      }
      self.content = texts.joined()
    } else if let jsonVal = try? container.decode(JSONValue.self, forKey: .content) {
      self.content = jsonVal.compactJSONString()
    } else {
      self.content = ""
    }
    self.imageURLs = collectedImages

    let primaryReasoning = try container.decodeIfPresent(String.self, forKey: .reasoningContent)
    let fallbackReasoning = try container.decodeIfPresent(String.self, forKey: .reasoning)
    self.reasoningContent = primaryReasoning ?? fallbackReasoning
    self.toolCalls = try container.decodeIfPresent([OpenAIToolCall].self, forKey: .toolCalls)
    self.toolCallId = try container.decodeIfPresent(String.self, forKey: .toolCallId)
    self.name = try container.decodeIfPresent(String.self, forKey: .name)
  }

  public func encode(to encoder: any Encoder) throws {
    var container = encoder.container(keyedBy: CodingKeys.self)
    try container.encode(role, forKey: .role)
    if content.isEmpty, let toolCalls, !toolCalls.isEmpty {
      // OpenAI 互換クライアント（dsh 等）は tool_calls のみの応答で content: null または "" を期待する。
      try container.encodeNil(forKey: .content)
    } else {
      try container.encode(content, forKey: .content)
    }
    try container.encodeIfPresent(reasoningContent, forKey: .reasoningContent)
    try container.encodeIfPresent(toolCalls, forKey: .toolCalls)
    try container.encodeIfPresent(toolCallId, forKey: .toolCallId)
    try container.encodeIfPresent(name, forKey: .name)
  }
}
public struct ChatCompletionRequest: Sendable, Codable, Equatable {
  public let model: String?
  public let messages: [OpenAIChatMessage]
  public let temperature: Float?
  public let topP: Float?
  public let topK: Int?
  public let minP: Float?
  public let presencePenalty: Float?
  public let frequencyPenalty: Float?
  public let repetitionPenalty: Float?
  public let maxTokens: Int?
  public let maxCompletionTokens: Int?
  public let stream: Bool?
  public let streamOptions: OpenAIStreamOptions?
  public let stop: [String]?
  public let seed: UInt64?
  public let reasoningEffort: String?
  public let enableThinking: Bool?
  public let tools: [OpenAITool]?
  public let toolChoice: JSONValue?
  public let responseFormat: OpenAIResponseFormat?
  public let useRag: Bool?
  public let ragTopK: Int?

  enum CodingKeys: String, CodingKey {
    case model
    case messages
    case temperature
    case topP = "top_p"
    case topK = "top_k"
    case minP = "min_p"
    case presencePenalty = "presence_penalty"
    case frequencyPenalty = "frequency_penalty"
    case repetitionPenalty = "repetition_penalty"
    case maxTokens = "max_tokens"
    case maxCompletionTokens = "max_completion_tokens"
    case stream
    case streamOptions = "stream_options"
    case stop
    case seed
    case reasoningEffort = "reasoning_effort"
    case enableThinking = "enable_thinking"
    case tools
    case toolChoice = "tool_choice"
    case responseFormat = "response_format"
    case useRag = "use_rag"
    case ragTopK = "rag_top_k"
  }

  public var resolvedMaxTokens: Int? {
    maxCompletionTokens ?? maxTokens
  }

  public init(
    model: String? = nil,
    messages: [OpenAIChatMessage],
    temperature: Float? = nil,
    topP: Float? = nil,
    topK: Int? = nil,
    minP: Float? = nil,
    presencePenalty: Float? = nil,
    frequencyPenalty: Float? = nil,
    repetitionPenalty: Float? = nil,
    maxTokens: Int? = nil,
    maxCompletionTokens: Int? = nil,
    stream: Bool? = nil,
    streamOptions: OpenAIStreamOptions? = nil,
    stop: [String]? = nil,
    seed: UInt64? = nil,
    reasoningEffort: String? = nil,
    enableThinking: Bool? = nil,
    tools: [OpenAITool]? = nil,
    toolChoice: JSONValue? = nil,
    responseFormat: OpenAIResponseFormat? = nil,
    useRag: Bool? = nil,
    ragTopK: Int? = nil
  ) {
    self.model = model
    self.messages = messages
    self.temperature = temperature
    self.topP = topP
    self.topK = topK
    self.minP = minP
    self.presencePenalty = presencePenalty
    self.frequencyPenalty = frequencyPenalty
    self.repetitionPenalty = repetitionPenalty
    self.maxTokens = maxTokens
    self.maxCompletionTokens = maxCompletionTokens
    self.stream = stream
    self.streamOptions = streamOptions
    self.stop = stop
    self.seed = seed
    self.reasoningEffort = reasoningEffort
    self.enableThinking = enableThinking
    self.tools = tools
    self.toolChoice = toolChoice
    self.responseFormat = responseFormat
    self.useRag = useRag
    self.ragTopK = ragTopK
  }

  public init(from decoder: any Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.model = try container.decodeIfPresent(String.self, forKey: .model)
    self.messages = try container.decode([OpenAIChatMessage].self, forKey: .messages)
    self.temperature = try container.decodeIfPresent(Float.self, forKey: .temperature)
    self.topP = try container.decodeIfPresent(Float.self, forKey: .topP)
    self.topK = try container.decodeIfPresent(Int.self, forKey: .topK)
    self.minP = try container.decodeIfPresent(Float.self, forKey: .minP)
    self.presencePenalty = try container.decodeIfPresent(Float.self, forKey: .presencePenalty)
    self.frequencyPenalty = try container.decodeIfPresent(Float.self, forKey: .frequencyPenalty)
    self.repetitionPenalty = try container.decodeIfPresent(Float.self, forKey: .repetitionPenalty)
    self.maxTokens = try container.decodeIfPresent(Int.self, forKey: .maxTokens)
    self.maxCompletionTokens = try container.decodeIfPresent(Int.self, forKey: .maxCompletionTokens)
    self.stream = try container.decodeIfPresent(Bool.self, forKey: .stream)
    self.streamOptions = try container.decodeIfPresent(
      OpenAIStreamOptions.self,
      forKey: .streamOptions
    )
    // OpenAI API では stop が単一文字列または文字列配列のどちらでも送られ得る。
    if let arr = try? container.decodeIfPresent([String].self, forKey: .stop) {
      self.stop = arr
    } else if let single = try? container.decodeIfPresent(String.self, forKey: .stop) {
      self.stop = [single]
    } else {
      self.stop = nil
    }
    self.seed = try container.decodeIfPresent(UInt64.self, forKey: .seed)
    self.reasoningEffort = try container.decodeIfPresent(String.self, forKey: .reasoningEffort)
    self.enableThinking = try container.decodeIfPresent(Bool.self, forKey: .enableThinking)
    self.tools = try container.decodeIfPresent([OpenAITool].self, forKey: .tools)
    self.toolChoice = try container.decodeIfPresent(JSONValue.self, forKey: .toolChoice)
    self.responseFormat = try container.decodeIfPresent(
      OpenAIResponseFormat.self,
      forKey: .responseFormat
    )
    self.useRag = try container.decodeIfPresent(Bool.self, forKey: .useRag)
    self.ragTopK = try container.decodeIfPresent(Int.self, forKey: .ragTopK)
  }
}
public struct PromptTokensDetails: Sendable, Codable, Equatable {
  public let cachedTokens: Int

  enum CodingKeys: String, CodingKey {
    case cachedTokens = "cached_tokens"
  }

  public init(cachedTokens: Int) {
    self.cachedTokens = cachedTokens
  }
}
public struct TokenUsage: Sendable, Codable, Equatable {
  public let promptTokens: Int
  public let completionTokens: Int
  public let totalTokens: Int
  public let promptTokensDetails: PromptTokensDetails?

  enum CodingKeys: String, CodingKey {
    case promptTokens = "prompt_tokens"
    case completionTokens = "completion_tokens"
    case totalTokens = "total_tokens"
    case promptTokensDetails = "prompt_tokens_details"
  }

  public init(promptTokens: Int, completionTokens: Int, cachedTokens: Int? = nil) {
    self.promptTokens = promptTokens
    self.completionTokens = completionTokens
    self.totalTokens = promptTokens + completionTokens
    self.promptTokensDetails = cachedTokens.map { PromptTokensDetails(cachedTokens: $0) }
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
  public let citations: [RAGCitation]?

  public init(
    id: String,
    object: String = "chat.completion",
    created: Int = Int(Date().timeIntervalSince1970),
    model: String,
    choices: [ChatCompletionChoice],
    usage: TokenUsage,
    citations: [RAGCitation]? = nil
  ) {
    self.id = id
    self.object = object
    self.created = created
    self.model = model
    self.choices = choices
    self.usage = usage
    self.citations = (citations?.isEmpty == false) ? citations : nil
  }
}
public struct ChatCompletionDelta: Sendable, Codable, Equatable {
  public let role: String?
  public let content: String?
  public let reasoningContent: String?
  public let toolCalls: [OpenAIToolCallDelta]?

  enum CodingKeys: String, CodingKey {
    case role
    case content
    case reasoningContent = "reasoning_content"
    case toolCalls = "tool_calls"
  }

  public init(
    role: String? = nil,
    content: String? = nil,
    reasoningContent: String? = nil,
    toolCalls: [OpenAIToolCallDelta]? = nil
  ) {
    self.role = role
    self.content = content
    self.reasoningContent = reasoningContent
    self.toolCalls = toolCalls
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
  public let citations: [RAGCitation]?

  public init(
    id: String,
    object: String = "chat.completion.chunk",
    created: Int = Int(Date().timeIntervalSince1970),
    model: String,
    choices: [ChatCompletionChunkChoice],
    usage: TokenUsage? = nil,
    citations: [RAGCitation]? = nil
  ) {
    self.id = id
    self.object = object
    self.created = created
    self.model = model
    self.choices = choices
    self.usage = usage
    self.citations = (citations?.isEmpty == false) ? citations : nil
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
