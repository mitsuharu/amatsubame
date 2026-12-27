import AmatsubameCore

// OpenAI Responses API（POST /v1/responses, GET/DELETE /v1/responses/{id}）の型定義・
// Chat Completions 変換・SSE イベントスキーマ・有界インメモリストア。
// OpenAI Codex CLI（wire_api = "responses"）および公式 OpenAI SDK の Responses API 仕様に準拠する。

// MARK: - Request Types

import Foundation

// MARK: - Response Output Types

// MARK: - Streaming SSE Payloads

// MARK: - Request -> ChatCompletionRequest 変換

// MARK: - 有界インメモリ Responses ストア（previous_response_id 連鎖・GET/DELETE 対応）

public struct ResponsesReasoningConfig: Sendable, Codable, Equatable {
  public let effort: String?
  public let summary: String?

  public init(effort: String? = nil, summary: String? = nil) {
    self.effort = effort
    self.summary = summary
  }
}
public struct ResponsesTextConfig: Sendable, Codable, Equatable {
  public let format: OpenAIResponseFormat?

  public init(format: OpenAIResponseFormat? = nil) {
    self.format = format
  }
}
public struct ResponsesTool: Sendable, Codable, Equatable {
  public let type: String
  public let name: String?
  public let description: String?
  public let parameters: JSONValue?
  public let strict: Bool?
  public let function: OpenAIFunctionDefinition?

  public init(
    type: String = "function",
    name: String? = nil,
    description: String? = nil,
    parameters: JSONValue? = nil,
    strict: Bool? = nil,
    function: OpenAIFunctionDefinition? = nil
  ) {
    self.type = type
    self.name = name
    self.description = description
    self.parameters = parameters
    self.strict = strict
    self.function = function
  }

  // Responses API のフラット形式と Chat Completions のネスト形式の両方を OpenAITool へ正規化する。
  public func asOpenAITool() -> OpenAITool? {
    guard type == "function" else { return nil }
    if let fn = function {
      return OpenAITool(type: "function", function: fn)
    }
    guard let name, !name.isEmpty else { return nil }
    return OpenAITool(
      type: "function",
      function: OpenAIFunctionDefinition(
        name: name,
        description: description,
        parameters: parameters,
        strict: strict
      )
    )
  }
}
public struct ResponsesInputContentPart: Sendable, Codable, Equatable {
  public let type: String?
  public let text: String?
  public let imageURL: String?

  enum CodingKeys: String, CodingKey {
    case type
    case text
    case imageURL = "image_url"
  }

  public init(type: String? = "input_text", text: String? = nil, imageURL: String? = nil) {
    self.type = type
    self.text = text
    self.imageURL = imageURL
  }

  public init(from decoder: any Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.type = try container.decodeIfPresent(String.self, forKey: .type)
    self.text = try container.decodeIfPresent(String.self, forKey: .text)
    if let s = try? container.decodeIfPresent(String.self, forKey: .imageURL) {
      self.imageURL = s
    } else if let obj = try? container.decodeIfPresent([String: String].self, forKey: .imageURL) {
      self.imageURL = obj["url"]
    } else {
      self.imageURL = nil
    }
  }
}
public struct ResponsesInputItem: Sendable, Codable, Equatable {
  public let type: String?
  public let role: String?
  public let content: String?
  public let imageURLs: [String]
  public let id: String?
  public let callId: String?
  public let name: String?
  public let arguments: String?
  public let output: String?

  enum CodingKeys: String, CodingKey {
    case type
    case role
    case content
    case id
    case callId = "call_id"
    case name
    case arguments
    case output
  }

  public init(
    type: String? = nil,
    role: String? = nil,
    content: String? = nil,
    imageURLs: [String] = [],
    id: String? = nil,
    callId: String? = nil,
    name: String? = nil,
    arguments: String? = nil,
    output: String? = nil
  ) {
    self.type = type
    self.role = role
    self.content = content
    self.imageURLs = imageURLs
    self.id = id
    self.callId = callId
    self.name = name
    self.arguments = arguments
    self.output = output
  }

  public init(from decoder: any Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    self.type = try container.decodeIfPresent(String.self, forKey: .type)
    self.role = try container.decodeIfPresent(String.self, forKey: .role)
    self.id = try container.decodeIfPresent(String.self, forKey: .id)
    self.callId = try container.decodeIfPresent(String.self, forKey: .callId)
    self.name = try container.decodeIfPresent(String.self, forKey: .name)
    self.arguments = try container.decodeIfPresent(String.self, forKey: .arguments)

    var imgs: [String] = []
    if !container.contains(.content) || (try? container.decodeNil(forKey: .content)) == true {
      self.content = nil
    } else if let str = try? container.decode(String.self, forKey: .content) {
      self.content = str
    } else if let parts = try? container.decode([ResponsesInputContentPart].self, forKey: .content)
    {
      var texts: [String] = []
      for part in parts {
        let kind = part.type ?? "input_text"
        if kind == "input_text" || kind == "output_text" || kind == "text"
          || kind == "summary_text" || kind == "reasoning_text"
        {
          if let t = part.text { texts.append(t) }
        } else if kind == "input_image" || kind == "image_url" {
          if let u = part.imageURL, !u.isEmpty { imgs.append(u) }
        }
      }
      self.content = texts.joined()
    } else if let val = try? container.decode(JSONValue.self, forKey: .content) {
      self.content = val.compactJSONString()
    } else {
      self.content = nil
    }
    self.imageURLs = imgs

    if !container.contains(.output) || (try? container.decodeNil(forKey: .output)) == true {
      self.output = nil
    } else if let str = try? container.decode(String.self, forKey: .output) {
      self.output = str
    } else if let parts = try? container.decode([ResponsesInputContentPart].self, forKey: .output) {
      self.output = parts.compactMap(\.text).joined()
    } else if let val = try? container.decode(JSONValue.self, forKey: .output) {
      self.output = val.compactJSONString()
    } else {
      self.output = nil
    }
  }
}
public enum ResponsesInput: Sendable, Codable, Equatable {
  case text(String)
  case items([ResponsesInputItem])

  public init(from decoder: any Decoder) throws {
    let container = try decoder.singleValueContainer()
    if let text = try? container.decode(String.self) {
      self = .text(text)
    } else if let items = try? container.decode([ResponsesInputItem].self) {
      self = .items(items)
    } else {
      throw DecodingError.dataCorruptedError(
        in: container,
        debugDescription: "Field 'input' must be a string or an array of input items."
      )
    }
  }

  public func encode(to encoder: any Encoder) throws {
    var container = encoder.singleValueContainer()
    switch self {
    case .text(let s):
      try container.encode(s)
    case .items(let arr):
      try container.encode(arr)
    }
  }
}
public struct ResponsesRequest: Sendable, Codable, Equatable {
  public let model: String?
  public let input: ResponsesInput?
  public let instructions: String?
  public let previousResponseId: String?
  public let tools: [ResponsesTool]?
  public let toolChoice: JSONValue?
  public let parallelToolCalls: Bool?
  public let reasoning: ResponsesReasoningConfig?
  public let text: ResponsesTextConfig?
  public let maxOutputTokens: Int?
  public let temperature: Float?
  public let topP: Float?
  public let topK: Int?
  public let minP: Float?
  public let presencePenalty: Float?
  public let frequencyPenalty: Float?
  public let repetitionPenalty: Float?
  public let stream: Bool?
  public let store: Bool?
  public let metadata: [String: String]?

  enum CodingKeys: String, CodingKey {
    case model
    case input
    case instructions
    case previousResponseId = "previous_response_id"
    case tools
    case toolChoice = "tool_choice"
    case parallelToolCalls = "parallel_tool_calls"
    case reasoning
    case text
    case maxOutputTokens = "max_output_tokens"
    case temperature
    case topP = "top_p"
    case topK = "top_k"
    case minP = "min_p"
    case presencePenalty = "presence_penalty"
    case frequencyPenalty = "frequency_penalty"
    case repetitionPenalty = "repetition_penalty"
    case stream
    case store
    case metadata
  }

  public init(
    model: String? = nil,
    input: ResponsesInput? = nil,
    instructions: String? = nil,
    previousResponseId: String? = nil,
    tools: [ResponsesTool]? = nil,
    toolChoice: JSONValue? = nil,
    parallelToolCalls: Bool? = nil,
    reasoning: ResponsesReasoningConfig? = nil,
    text: ResponsesTextConfig? = nil,
    maxOutputTokens: Int? = nil,
    temperature: Float? = nil,
    topP: Float? = nil,
    topK: Int? = nil,
    minP: Float? = nil,
    presencePenalty: Float? = nil,
    frequencyPenalty: Float? = nil,
    repetitionPenalty: Float? = nil,
    stream: Bool? = nil,
    store: Bool? = nil,
    metadata: [String: String]? = nil
  ) {
    self.model = model
    self.input = input
    self.instructions = instructions
    self.previousResponseId = previousResponseId
    self.tools = tools
    self.toolChoice = toolChoice
    self.parallelToolCalls = parallelToolCalls
    self.reasoning = reasoning
    self.text = text
    self.maxOutputTokens = maxOutputTokens
    self.temperature = temperature
    self.topP = topP
    self.topK = topK
    self.minP = minP
    self.presencePenalty = presencePenalty
    self.frequencyPenalty = frequencyPenalty
    self.repetitionPenalty = repetitionPenalty
    self.stream = stream
    self.store = store
    self.metadata = metadata
  }
}
public struct ResponsesTextPart: Sendable, Codable, Equatable {
  public let type: String
  public let text: String
  public let annotations: [JSONValue]?

  public init(type: String, text: String, annotations: [JSONValue]? = nil) {
    self.type = type
    self.text = text
    self.annotations = annotations
  }

  public static func outputText(_ text: String) -> ResponsesTextPart {
    ResponsesTextPart(type: "output_text", text: text, annotations: [])
  }

  public static func summaryText(_ text: String) -> ResponsesTextPart {
    ResponsesTextPart(type: "summary_text", text: text, annotations: nil)
  }

  public static func reasoningText(_ text: String) -> ResponsesTextPart {
    ResponsesTextPart(type: "reasoning_text", text: text, annotations: nil)
  }
}
public struct ResponsesOutputItem: Sendable, Codable, Equatable {
  public let id: String
  public let type: String
  public let status: String
  public let role: String?
  public let content: [ResponsesTextPart]?
  public let summary: [ResponsesTextPart]?
  public let callId: String?
  public let name: String?
  public let arguments: String?

  enum CodingKeys: String, CodingKey {
    case id
    case type
    case status
    case role
    case content
    case summary
    case callId = "call_id"
    case name
    case arguments
  }

  public static func reasoning(
    id: String,
    text: String,
    status: String = "completed"
  ) -> ResponsesOutputItem {
    let summaryParts: [ResponsesTextPart] = text.isEmpty ? [] : [.summaryText(text)]
    let contentParts: [ResponsesTextPart] = text.isEmpty ? [] : [.reasoningText(text)]
    return ResponsesOutputItem(
      id: id,
      type: "reasoning",
      status: status,
      role: nil,
      content: contentParts,
      summary: summaryParts,
      callId: nil,
      name: nil,
      arguments: nil
    )
  }

  public static func message(
    id: String,
    text: String,
    status: String = "completed",
    includeEmptyPart: Bool = true
  ) -> ResponsesOutputItem {
    let parts: [ResponsesTextPart] =
      (text.isEmpty && !includeEmptyPart) ? [] : [.outputText(text)]
    return ResponsesOutputItem(
      id: id,
      type: "message",
      status: status,
      role: "assistant",
      content: parts,
      summary: nil,
      callId: nil,
      name: nil,
      arguments: nil
    )
  }

  public static func functionCall(
    id: String,
    callId: String,
    name: String,
    arguments: String,
    status: String = "completed"
  ) -> ResponsesOutputItem {
    ResponsesOutputItem(
      id: id,
      type: "function_call",
      status: status,
      role: nil,
      content: nil,
      summary: nil,
      callId: callId,
      name: name,
      arguments: arguments
    )
  }
}
public struct ResponsesInputTokensDetails: Sendable, Codable, Equatable {
  public let cachedTokens: Int

  enum CodingKeys: String, CodingKey {
    case cachedTokens = "cached_tokens"
  }

  public init(cachedTokens: Int) {
    self.cachedTokens = cachedTokens
  }
}
public struct ResponsesOutputTokensDetails: Sendable, Codable, Equatable {
  public let reasoningTokens: Int

  enum CodingKeys: String, CodingKey {
    case reasoningTokens = "reasoning_tokens"
  }

  public init(reasoningTokens: Int) {
    self.reasoningTokens = reasoningTokens
  }
}
public struct ResponsesUsage: Sendable, Codable, Equatable {
  public let inputTokens: Int
  public let inputTokensDetails: ResponsesInputTokensDetails
  public let outputTokens: Int
  public let outputTokensDetails: ResponsesOutputTokensDetails
  public let totalTokens: Int

  enum CodingKeys: String, CodingKey {
    case inputTokens = "input_tokens"
    case inputTokensDetails = "input_tokens_details"
    case outputTokens = "output_tokens"
    case outputTokensDetails = "output_tokens_details"
    case totalTokens = "total_tokens"
  }

  public init(
    inputTokens: Int,
    outputTokens: Int,
    cachedTokens: Int = 0,
    reasoningTokens: Int = 0
  ) {
    self.inputTokens = inputTokens
    self.inputTokensDetails = ResponsesInputTokensDetails(cachedTokens: cachedTokens)
    self.outputTokens = outputTokens
    self.outputTokensDetails = ResponsesOutputTokensDetails(reasoningTokens: reasoningTokens)
    self.totalTokens = inputTokens + outputTokens
  }
}
public struct ResponsesObject: Sendable, Codable, Equatable {
  public let id: String
  public let object: String
  public let createdAt: Int
  public let status: String
  public let model: String
  public let instructions: String?
  public let previousResponseId: String?
  public let output: [ResponsesOutputItem]
  public let outputText: String
  public let parallelToolCalls: Bool
  public let temperature: Float?
  public let topP: Float?
  public let tools: [ResponsesTool]
  public let toolChoice: JSONValue
  public let store: Bool
  public let metadata: [String: String]
  public let usage: ResponsesUsage?

  enum CodingKeys: String, CodingKey {
    case id
    case object
    case createdAt = "created_at"
    case status
    case model
    case instructions
    case previousResponseId = "previous_response_id"
    case output
    case outputText = "output_text"
    case parallelToolCalls = "parallel_tool_calls"
    case temperature
    case topP = "top_p"
    case tools
    case toolChoice = "tool_choice"
    case store
    case metadata
    case usage
  }

  public init(
    id: String,
    object: String = "response",
    createdAt: Int = Int(Date().timeIntervalSince1970),
    status: String,
    model: String,
    instructions: String? = nil,
    previousResponseId: String? = nil,
    output: [ResponsesOutputItem],
    outputText: String,
    parallelToolCalls: Bool = true,
    temperature: Float? = nil,
    topP: Float? = nil,
    tools: [ResponsesTool] = [],
    toolChoice: JSONValue = .string("auto"),
    store: Bool = true,
    metadata: [String: String] = [:],
    usage: ResponsesUsage? = nil
  ) {
    self.id = id
    self.object = object
    self.createdAt = createdAt
    self.status = status
    self.model = model
    self.instructions = instructions
    self.previousResponseId = previousResponseId
    self.output = output
    self.outputText = outputText
    self.parallelToolCalls = parallelToolCalls
    self.temperature = temperature
    self.topP = topP
    self.tools = tools
    self.toolChoice = toolChoice
    self.store = store
    self.metadata = metadata
    self.usage = usage
  }
}
public struct DeleteResponseObject: Sendable, Codable, Equatable {
  public let id: String
  public let object: String
  public let deleted: Bool

  public init(id: String, object: String = "response.deleted", deleted: Bool = true) {
    self.id = id
    self.object = object
    self.deleted = deleted
  }
}
public struct ResponsesLifecycleEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let response: ResponsesObject

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case response
  }
}
public struct ResponsesOutputItemEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let outputIndex: Int
  public let item: ResponsesOutputItem

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case outputIndex = "output_index"
    case item
  }
}
public struct ResponsesContentPartEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let itemId: String
  public let outputIndex: Int
  public let contentIndex: Int
  public let part: ResponsesTextPart

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case itemId = "item_id"
    case outputIndex = "output_index"
    case contentIndex = "content_index"
    case part
  }
}
public struct ResponsesTextDeltaEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let itemId: String
  public let outputIndex: Int
  public let contentIndex: Int
  public let delta: String
  public let logprobs: [JSONValue]?

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case itemId = "item_id"
    case outputIndex = "output_index"
    case contentIndex = "content_index"
    case delta
    case logprobs
  }
}
public struct ResponsesTextDoneEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let itemId: String
  public let outputIndex: Int
  public let contentIndex: Int
  public let text: String

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case itemId = "item_id"
    case outputIndex = "output_index"
    case contentIndex = "content_index"
    case text
  }
}
public struct ResponsesSummaryDeltaEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let itemId: String
  public let outputIndex: Int
  public let summaryIndex: Int
  public let delta: String

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case itemId = "item_id"
    case outputIndex = "output_index"
    case summaryIndex = "summary_index"
    case delta
  }
}
public struct ResponsesSummaryDoneEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let itemId: String
  public let outputIndex: Int
  public let summaryIndex: Int
  public let text: String

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case itemId = "item_id"
    case outputIndex = "output_index"
    case summaryIndex = "summary_index"
    case text
  }
}
public struct ResponsesFunctionCallArgumentsDeltaEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let itemId: String
  public let outputIndex: Int
  public let delta: String

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case itemId = "item_id"
    case outputIndex = "output_index"
    case delta
  }
}
public struct ResponsesFunctionCallArgumentsDoneEvent: Sendable, Codable, Equatable {
  public let type: String
  public let sequenceNumber: Int
  public let itemId: String
  public let outputIndex: Int
  public let name: String
  public let arguments: String

  enum CodingKeys: String, CodingKey {
    case type
    case sequenceNumber = "sequence_number"
    case itemId = "item_id"
    case outputIndex = "output_index"
    case name
    case arguments
  }
}
public enum ResponsesRequestConverter {
  public static func convert(
    request: ResponsesRequest,
    priorMessages: [OpenAIChatMessage] = []
  ) -> ChatCompletionRequest {
    var messages = priorMessages

    if let instructions = request.instructions, !instructions.isEmpty {
      // previous_response_id で履歴を引き継ぐ場合は、先頭 system の重複追加を避けて最新指示へ更新する。
      if let first = messages.first, first.role == "system" {
        messages[0] = OpenAIChatMessage(role: "system", content: instructions)
      } else {
        messages.insert(OpenAIChatMessage(role: "system", content: instructions), at: 0)
      }
    }

    if let input = request.input {
      switch input {
      case .text(let text):
        if !text.isEmpty {
          messages.append(OpenAIChatMessage(role: "user", content: text))
        }
      case .items(let items):
        var pendingReasoning: String?
        var pendingToolCalls: [OpenAIToolCall] = []

        func flushPendingToolCalls() {
          guard !pendingToolCalls.isEmpty else { return }
          messages.append(
            OpenAIChatMessage(
              role: "assistant",
              content: "",
              reasoningContent: pendingReasoning,
              toolCalls: pendingToolCalls
            )
          )
          pendingReasoning = nil
          pendingToolCalls.removeAll(keepingCapacity: true)
        }

        for item in items {
          let itemType = item.type ?? (item.role != nil ? "message" : "")
          switch itemType {
          case "function_call":
            let callId = item.callId ?? item.id ?? "call_\(UUID().uuidString.prefix(12))"
            let fnName = item.name ?? ""
            let fnArgs = item.arguments ?? "{}"
            pendingToolCalls.append(
              OpenAIToolCall(
                id: callId,
                type: "function",
                function: OpenAIFunctionCall(name: fnName, arguments: fnArgs)
              )
            )
          case "function_call_output":
            flushPendingToolCalls()
            let callId = item.callId ?? item.id
            messages.append(
              OpenAIChatMessage(
                role: "tool",
                content: item.output ?? "",
                toolCallId: callId
              )
            )
          case "reasoning":
            if let text = item.content, !text.isEmpty {
              pendingReasoning =
                pendingReasoning.map { $0 + "\n" + text } ?? text
            }
          case "message":
            flushPendingToolCalls()
            let rawRole = (item.role ?? "user").lowercased()
            let normalizedRole = (rawRole == "developer") ? "system" : rawRole
            let reasoning = (normalizedRole == "assistant") ? pendingReasoning : nil
            if normalizedRole == "assistant" {
              pendingReasoning = nil
            }
            messages.append(
              OpenAIChatMessage(
                role: normalizedRole,
                content: item.content ?? "",
                reasoningContent: reasoning,
                imageURLs: item.imageURLs
              )
            )
          default:
            if let text = item.content, !text.isEmpty {
              flushPendingToolCalls()
              messages.append(OpenAIChatMessage(role: item.role ?? "user", content: text))
            }
          }
        }
        flushPendingToolCalls()
      }
    }

    let convertedTools: [OpenAITool]? = {
      guard let rawTools = request.tools else { return nil }
      let mapped = rawTools.compactMap { $0.asOpenAITool() }
      return mapped.isEmpty ? nil : mapped
    }()

    // Responses API の {"type":"function","name":"foo"} 形式を Chat Completions 互換へ正規化する。
    let normalizedToolChoice: JSONValue? = {
      guard let tc = request.toolChoice else { return nil }
      if case .object(let obj) = tc,
        case .string("function") = obj["type"],
        case .string(let fnName) = obj["name"],
        obj["function"] == nil
      {
        return .object([
          "type": .string("function"),
          "function": .object(["name": .string(fnName)]),
        ])
      }
      return tc
    }()

    var resolvedEffort: String? = request.reasoning?.effort?.lowercased()
    var enableThinking: Bool? = nil
    if resolvedEffort == "none" || resolvedEffort == "minimal" {
      resolvedEffort = "off"
      enableThinking = false
    }

    return ChatCompletionRequest(
      model: request.model,
      messages: messages,
      temperature: request.temperature,
      topP: request.topP,
      topK: request.topK,
      minP: request.minP,
      presencePenalty: request.presencePenalty,
      frequencyPenalty: request.frequencyPenalty,
      repetitionPenalty: request.repetitionPenalty,
      maxTokens: request.maxOutputTokens,
      maxCompletionTokens: request.maxOutputTokens,
      stream: request.stream,
      reasoningEffort: resolvedEffort,
      enableThinking: enableThinking,
      tools: convertedTools,
      toolChoice: normalizedToolChoice,
      responseFormat: request.text?.format
    )
  }

  public static func buildOutputItems(
    from summary: GenerationSummary,
    reasoningItemId: String,
    messageItemId: String,
    status: String = "completed"
  ) -> [ResponsesOutputItem] {
    var items: [ResponsesOutputItem] = []
    if let reasoning = summary.fullReasoning, !reasoning.isEmpty {
      items.append(.reasoning(id: reasoningItemId, text: reasoning, status: status))
    }
    if !summary.fullContent.isEmpty || summary.toolCalls.isEmpty {
      items.append(.message(id: messageItemId, text: summary.fullContent, status: status))
    }
    for (idx, tc) in summary.toolCalls.enumerated() {
      let fcId = "fc_\(tc.id.replacingOccurrences(of: "call_", with: ""))_\(idx)"
      items.append(
        .functionCall(
          id: fcId,
          callId: tc.id,
          name: tc.function.name,
          arguments: tc.function.arguments,
          status: status
        )
      )
    }
    return items
  }
}
public struct StoredResponseEntry: Sendable {
  public let response: ResponsesObject
  public let conversationMessages: [OpenAIChatMessage]
}
public final class ResponsesStore: Sendable {
  private struct State: Sendable {
    var order: [String] = []
    var entries: [String: StoredResponseEntry] = [:]
  }

  private let maxEntries: Int
  private let state = LockedBox(State())

  public init(maxEntries: Int = 256) {
    self.maxEntries = max(1, maxEntries)
  }

  public func save(response: ResponsesObject, conversationMessages: [OpenAIChatMessage]) {
    state.withLock { s in
      if s.entries[response.id] == nil {
        s.order.append(response.id)
      }
      s.entries[response.id] = StoredResponseEntry(
        response: response,
        conversationMessages: conversationMessages
      )
      while s.order.count > maxEntries {
        let oldest = s.order.removeFirst()
        s.entries.removeValue(forKey: oldest)
      }
    }
  }

  public func get(id: String) -> StoredResponseEntry? {
    state.withLock { $0.entries[id] }
  }

  @discardableResult
  public func delete(id: String) -> Bool {
    state.withLock { s in
      guard s.entries.removeValue(forKey: id) != nil else { return false }
      s.order.removeAll { $0 == id }
      return true
    }
  }
}
