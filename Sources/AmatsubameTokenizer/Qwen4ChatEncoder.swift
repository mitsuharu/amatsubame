import Foundation

public enum ChatRole: String, Sendable, Hashable, Codable {
  case system
  case developer
  case user
  case assistant
  case tool
}

public enum ReasoningEffort: String, Sendable, Hashable, Codable {
  case xhigh
  case high
  case low
  case off
}

// Qwen4 公式チャットテンプレート（<tools>...</tools>）へ埋め込む関数ツール定義。
// schemaJSON には OpenAI 互換の {"type":"function","function":{...}} JSON 文字列を保持する。
public struct ChatToolDefinition: Sendable, Hashable, Codable {
  public let name: String
  public let schemaJSON: String

  public init(name: String, schemaJSON: String) {
    self.name = name
    self.schemaJSON = schemaJSON
  }
}

// アシスタント履歴メッセージに含まれるツール呼び出し表現。
// argumentsJSON は OpenAI 互換の JSON オブジェクト文字列（例: {"location":"Tokyo"}）。
public struct ChatToolCall: Sendable, Hashable, Codable {
  public let id: String?
  public let name: String
  public let argumentsJSON: String

  public init(id: String? = nil, name: String, argumentsJSON: String) {
    self.id = id
    self.name = name
    self.argumentsJSON = argumentsJSON
  }
}

public struct ChatMessage: Sendable, Hashable, Codable {
  public let role: ChatRole
  public let content: String
  public let reasoningContent: String?
  public let toolCalls: [ChatToolCall]?
  public let toolCallId: String?
  public let name: String?
  // ユーザーメッセージに添付された各画像が占める <|image_pad|> トークン数（マージ後）。
  public let imageTokenCounts: [Int]

  enum CodingKeys: String, CodingKey {
    case role
    case content
    case reasoningContent
    case toolCalls
    case toolCallId
    case name
    case imageTokenCounts
  }

  public init(
    role: ChatRole,
    content: String,
    reasoningContent: String? = nil,
    toolCalls: [ChatToolCall]? = nil,
    toolCallId: String? = nil,
    name: String? = nil,
    imageTokenCounts: [Int] = []
  ) {
    self.role = role
    self.content = content
    self.reasoningContent = reasoningContent
    self.toolCalls = toolCalls
    self.toolCallId = toolCallId
    self.name = name
    self.imageTokenCounts = imageTokenCounts
  }

  public init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    self.role = try c.decode(ChatRole.self, forKey: .role)
    self.content = try c.decode(String.self, forKey: .content)
    self.reasoningContent = try c.decodeIfPresent(String.self, forKey: .reasoningContent)
    self.toolCalls = try c.decodeIfPresent([ChatToolCall].self, forKey: .toolCalls)
    self.toolCallId = try c.decodeIfPresent(String.self, forKey: .toolCallId)
    self.name = try c.decodeIfPresent(String.self, forKey: .name)
    self.imageTokenCounts = try c.decodeIfPresent([Int].self, forKey: .imageTokenCounts) ?? []
  }
}

// 公式 encoding_qwen4.py の EncodeSegment と同じ IR。
// 制御トークンは allowSpecial = true、ユーザー等の本文データは allowSpecial = false に分離する。
// pretokenizedIds が指定されている場合は再 BPE トークナイズを行わず生成時の正確な ID 列をそのまま採用する。
public struct EncodeSegment: Sendable, Hashable {
  public let text: String
  public let allowSpecial: Bool
  public let tag: String
  public let repeatCount: Int
  public let pretokenizedIds: [Int]?

  public init(
    text: String,
    allowSpecial: Bool,
    tag: String = "",
    repeatCount: Int = 1,
    pretokenizedIds: [Int]? = nil
  ) {
    self.text = text
    self.allowSpecial = allowSpecial
    self.tag = tag
    self.repeatCount = max(1, repeatCount)
    self.pretokenizedIds = pretokenizedIds
  }
}

public struct AssistantResponse: Sendable, Hashable {
  public let reasoningContent: String?
  public let content: String

  public init(reasoningContent: String?, content: String) {
    self.reasoningContent = reasoningContent
    self.content = content
  }
}

// 公式 encoding_qwen4.py および GGUF 埋め込み Qwen4 chat_template 仕様に準拠したエンコーダ。
public struct Qwen4ChatEncoder: Sendable {
  public static let imStart = "<|im_start|>"
  public static let imEnd = "<|im_end|>"
  public static let thinkOpen = "<think>"
  public static let thinkClose = "</think>"
  public static let toolCallOpen = "<tool_call>"
  public static let toolCallClose = "</tool_call>"
  public static let visionStart = "<|vision_start|>"
  public static let visionEnd = "<|vision_end|>"
  public static let imagePad = "<|image_pad|>"

  public init() {}

  // 公式 Qwen4ChatEncoder.THINKING_MAPPING と同一の解決ルール。
  public func resolveReasoningEffort(
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil
  ) throws -> ReasoningEffort {
    switch (enableThinking, reasoningEffort) {
    case (nil, nil), (true, nil):
      return .high
    case (nil, let effort?):
      return effort
    case (false, nil), (false, .off):
      return .off
    case (true, let effort?) where effort != .off:
      return effort
    default:
      throw TokenizerError.invalidThinkingControls(
        enableThinking: enableThinking,
        reasoningEffort: reasoningEffort?.rawValue
      )
    }
  }

  public func encodeSegments(
    messages: [ChatMessage],
    tools: [ChatToolDefinition] = [],
    addGenerationPrompt: Bool = true,
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil,
    preserveThinking: Bool = true,
    assistantBodyTokensProvider: ((String) -> [Int]?)? = nil
  ) throws -> [EncodeSegment] {
    let effort = try resolveReasoningEffort(
      enableThinking: enableThinking,
      reasoningEffort: reasoningEffort
    )

    let orderedMessages = reorderToolResultRuns(messages)
    var segments: [EncodeSegment] = []
    let reasoningInstruction = "Reasoning effort is set to \(effort.rawValue)."
    let toolsSection = tools.isEmpty ? nil : renderToolsSection(tools)

    // 先頭メッセージが system / developer の場合は reasoning 指示とツール定義を結合し、
    // なければ独立した system ターンを付与する。
    var startIndex = 0
    var systemParts: [String] = []
    if let first = orderedMessages.first, first.role == .system || first.role == .developer {
      startIndex = 1
      if !first.content.isEmpty {
        systemParts.append(first.content)
      }
    }
    systemParts.append(reasoningInstruction)
    if let toolsSection {
      systemParts.append(toolsSection)
    }
    appendTurn(
      to: &segments,
      role: "system",
      content: systemParts.joined(separator: "\n\n"),
      tag: "system"
    )

    let lastUserIndex = orderedMessages.lastIndex { $0.role == .user }

    for index in startIndex..<orderedMessages.count {
      let message = orderedMessages[index]
      switch message.role {
      case .system, .developer:
        appendTurn(to: &segments, role: "system", content: message.content, tag: "system")
      case .user:
        appendTurn(
          to: &segments,
          role: "user",
          content: message.content,
          imageTokenCounts: message.imageTokenCounts,
          tag: "user"
        )
      case .tool:
        // 公式 Qwen4 chat_template では tool 応答末尾に改行を入れて <|im_end|> で閉じる。
        appendToolTurn(to: &segments, content: message.content)
      case .assistant:
        let keepReasoning = preserveThinking || (lastUserIndex.map { index > $0 } ?? true)
        let reasoning = keepReasoning ? message.reasoningContent : nil
        appendAssistantTurn(
          to: &segments,
          content: message.content,
          reasoning: reasoning,
          toolCalls: message.toolCalls,
          thinkingOff: effort == .off,
          assistantBodyTokensProvider: assistantBodyTokensProvider
        )
      }
    }

    if addGenerationPrompt {
      segments.append(
        EncodeSegment(text: "\(Self.imStart)assistant\n", allowSpecial: true, tag: "gen")
      )
      segments.append(EncodeSegment(text: Self.thinkOpen, allowSpecial: true, tag: "gen"))
      if effort == .off {
        segments.append(EncodeSegment(text: Self.thinkClose, allowSpecial: true, tag: "gen"))
      }
    }

    return segments
  }

  public struct RenderedPromptTokens: Sendable, Equatable {
    public let tokens: [Int]
    public let systemBoundary: Int?
    public let preGenerationBoundary: Int?
    // 各画像の <|image_pad|> 連続トークン範囲（入力列インデックス基準）。
    public let visionPadRanges: [Range<Int>]

    public init(
      tokens: [Int],
      systemBoundary: Int? = nil,
      preGenerationBoundary: Int? = nil,
      visionPadRanges: [Range<Int>] = []
    ) {
      self.tokens = tokens
      self.systemBoundary = systemBoundary
      self.preGenerationBoundary = preGenerationBoundary
      self.visionPadRanges = visionPadRanges
    }
  }

  public func renderTokens(
    messages: [ChatMessage],
    tools: [ChatToolDefinition] = [],
    using tokenizer: any SegmentTokenizer,
    addGenerationPrompt: Bool = true,
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil,
    preserveThinking: Bool = true
  ) throws -> [Int] {
    try renderTokensWithBoundaries(
      messages: messages,
      tools: tools,
      using: tokenizer,
      addGenerationPrompt: addGenerationPrompt,
      enableThinking: enableThinking,
      reasoningEffort: reasoningEffort,
      preserveThinking: preserveThinking
    ).tokens
  }

  // Prompt Caching 向けに、先頭 system（+tools）ブロック終端と生成プロンプト直前境界の
  // 正確なトークン位置を単一トークナイズ走査で併せて返す。
  public func renderTokensWithBoundaries(
    messages: [ChatMessage],
    tools: [ChatToolDefinition] = [],
    using tokenizer: any SegmentTokenizer,
    addGenerationPrompt: Bool = true,
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil,
    preserveThinking: Bool = true,
    assistantBodyTokensProvider: ((String) -> [Int]?)? = nil
  ) throws -> RenderedPromptTokens {
    let segments = try encodeSegments(
      messages: messages,
      tools: tools,
      addGenerationPrompt: addGenerationPrompt,
      enableThinking: enableThinking,
      reasoningEffort: reasoningEffort,
      preserveThinking: preserveThinking,
      assistantBodyTokensProvider: assistantBodyTokensProvider
    )
    var ids: [Int] = []
    var systemBoundary: Int? = nil
    var sawInitialSystem = false
    var preGenBoundary: Int? = nil
    var visionPadRanges: [Range<Int>] = []
    for segment in segments {
      if sawInitialSystem && systemBoundary == nil && segment.tag != "system" {
        systemBoundary = ids.count
      }
      let segStart = ids.count
      let segTokens: [Int]
      if let pretokenized = segment.pretokenizedIds {
        segTokens = pretokenized
      } else {
        segTokens = tokenizer.tokenizeSegment(
          segment.text,
          allowSpecial: segment.allowSpecial
        )
      }
      if segment.repeatCount == 1 {
        ids.append(contentsOf: segTokens)
      } else {
        ids.reserveCapacity(ids.count + segTokens.count * segment.repeatCount)
        for _ in 0..<segment.repeatCount {
          ids.append(contentsOf: segTokens)
        }
      }
      if segment.tag == "vision_pad" {
        visionPadRanges.append(segStart..<ids.count)
      }
      if segment.tag == "system" && systemBoundary == nil {
        sawInitialSystem = true
      } else if segment.tag == "gen" && preGenBoundary == nil {
        // "<|im_start|>assistant\n" 直後（"<think>" の直前）を記録する。
        // 次ターンでクライアントが reasoning_content を省略・トリムしてもここまでは必ず完全一致する。
        preGenBoundary = ids.count
      }
    }
    if let boundary = preGenBoundary, boundary >= ids.count {
      preGenBoundary = nil
    }
    if let boundary = systemBoundary, boundary >= ids.count {
      systemBoundary = nil
    }
    return RenderedPromptTokens(
      tokens: ids,
      systemBoundary: systemBoundary,
      preGenerationBoundary: preGenBoundary,
      visionPadRanges: visionPadRanges
    )
  }

  public func renderString(
    messages: [ChatMessage],
    tools: [ChatToolDefinition] = [],
    addGenerationPrompt: Bool = true,
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil,
    preserveThinking: Bool = true
  ) throws -> String {
    let segments = try encodeSegments(
      messages: messages,
      tools: tools,
      addGenerationPrompt: addGenerationPrompt,
      enableThinking: enableThinking,
      reasoningEffort: reasoningEffort,
      preserveThinking: preserveThinking
    )
    return segments.map {
      $0.repeatCount == 1 ? $0.text : String(repeating: $0.text, count: $0.repeatCount)
    }.joined()
  }

  // アシスタント生成文字列から <think>...</think> と本文を分離する。
  public func parseAssistantText(_ text: String) -> AssistantResponse {
    var working = text
    if working.hasPrefix(Self.thinkOpen) {
      working.removeFirst(Self.thinkOpen.count)
    }
    guard let closeRange = working.range(of: Self.thinkClose) else {
      return AssistantResponse(reasoningContent: nil, content: working)
    }

    let rawReasoning = String(working[..<closeRange.lowerBound])
      .trimmingCharacters(in: .whitespacesAndNewlines)
    let rawContent = String(working[closeRange.upperBound...])
      .trimmingCharacters(in: .newlines)

    return AssistantResponse(
      reasoningContent: rawReasoning.isEmpty ? nil : rawReasoning,
      content: rawContent
    )
  }

  // 公式 Qwen4 GGUF 埋め込みテンプレートの render_tools マクロと同一形式。
  public func renderToolsSection(_ tools: [ChatToolDefinition]) -> String {
    var lines: [String] = [
      "# Tools",
      "",
      "You may call one or more functions to assist with the user query.",
      "",
      "You are provided with function signatures within <tools></tools> XML tags:",
      "<tools>",
    ]
    for tool in tools {
      lines.append(tool.schemaJSON)
    }
    lines.append("</tools>")
    lines.append("")
    lines.append("If you choose to call a function, use exactly this format:")
    lines.append(
      "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    )
    return lines.joined(separator: "\n")
  }

  // 公式 Qwen4 GGUF 埋め込みテンプレートの render_tool_calls マクロと同一形式。
  public func renderToolCalls(_ toolCalls: [ChatToolCall]) -> String {
    var out = ""
    for call in toolCalls {
      out += Self.toolCallOpen + renderToolCallInnerBody(call) + Self.toolCallClose
    }
    return out
  }

  private func renderToolCallInnerBody(_ call: ChatToolCall) -> String {
    var inner = "\n<function=\(call.name)>\n"
    if let pairs = parseJSONObjectPairs(call.argumentsJSON) {
      for (key, valueText) in pairs {
        inner += "<parameter=\(key)>\n\(valueText)\n</parameter>\n"
      }
    }
    inner += "</function>\n"
    return inner
  }

  // 公式 Qwen4 テンプレートと同様、連続する role=="tool" 応答群を直前 assistant の
  // tool_calls[].id の順序へ揃える（すべての tool_call_id が解決できる場合のみ並び替え）。
  private func reorderToolResultRuns(_ messages: [ChatMessage]) -> [ChatMessage] {
    var result: [ChatMessage] = []
    var activeCallIds: [String] = []
    var pendingTools: [(position: Int?, message: ChatMessage)] = []
    var unresolved = false

    func flushPending() {
      guard !pendingTools.isEmpty else { return }
      if !unresolved {
        let sorted = pendingTools.sorted { ($0.position ?? Int.max) < ($1.position ?? Int.max) }
        result.append(contentsOf: sorted.map(\.message))
      } else {
        result.append(contentsOf: pendingTools.map(\.message))
      }
      pendingTools.removeAll(keepingCapacity: true)
      unresolved = false
    }

    for message in messages {
      if message.role == .tool {
        let matchedPos: Int?
        if let cid = message.toolCallId, let idx = activeCallIds.firstIndex(of: cid) {
          matchedPos = idx
        } else {
          matchedPos = nil
          unresolved = true
        }
        pendingTools.append((matchedPos, message))
      } else {
        flushPending()
        if message.role == .assistant {
          activeCallIds = (message.toolCalls ?? []).compactMap(\.id)
        }
        result.append(message)
      }
    }
    flushPending()
    return result
  }

  private enum ArgumentJSONValue: Decodable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([ArgumentJSONValue])
    case object([String: ArgumentJSONValue])

    init(from decoder: any Decoder) throws {
      let c = try decoder.singleValueContainer()
      if c.decodeNil() {
        self = .null
      } else if let b = try? c.decode(Bool.self) {
        self = .bool(b)
      } else if let i = try? c.decode(Int64.self) {
        self = .int(i)
      } else if let d = try? c.decode(Double.self) {
        self = .double(d)
      } else if let s = try? c.decode(String.self) {
        self = .string(s)
      } else if let arr = try? c.decode([ArgumentJSONValue].self) {
        self = .array(arr)
      } else if let obj = try? c.decode([String: ArgumentJSONValue].self) {
        self = .object(obj)
      } else {
        throw DecodingError.dataCorruptedError(in: c, debugDescription: "Invalid JSON")
      }
    }

    func renderedForParameter() -> String {
      switch self {
      case .string(let s):
        return s
      case .null:
        return "null"
      case .bool(let b):
        return b ? "true" : "false"
      case .int(let i):
        return "\(i)"
      case .double(let d):
        return "\(d)"
      case .array(let arr):
        return "[" + arr.map { $0.renderedAsJSON() }.joined(separator: ",") + "]"
      case .object(let obj):
        let entries = obj.keys.sorted().compactMap { key -> String? in
          guard let v = obj[key] else { return nil }
          return "\(Self.quoteJSON(key)):\(v.renderedAsJSON())"
        }
        return "{" + entries.joined(separator: ",") + "}"
      }
    }

    private func renderedAsJSON() -> String {
      switch self {
      case .string(let s):
        return Self.quoteJSON(s)
      default:
        return renderedForParameter()
      }
    }

    private static func quoteJSON(_ text: String) -> String {
      let encoder = JSONEncoder()
      if #available(macOS 10.15, *) {
        encoder.outputFormatting = [.withoutEscapingSlashes]
      }
      guard let data = try? encoder.encode(text),
        let str = String(data: data, encoding: .utf8)
      else {
        return "\"\(text)\""
      }
      return str
    }
  }

  private func parseJSONObjectPairs(_ jsonString: String) -> [(String, String)]? {
    let trimmed = jsonString.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { return nil }
    guard let decoded = try? JSONDecoder().decode([String: ArgumentJSONValue].self, from: data)
    else {
      return nil
    }
    return decoded.keys.sorted().compactMap { key in
      guard let val = decoded[key] else { return nil }
      return (key, val.renderedForParameter())
    }
  }

  private func appendTurn(
    to segments: inout [EncodeSegment],
    role: String,
    content: String,
    imageTokenCounts: [Int] = [],
    tag: String
  ) {
    segments.append(
      EncodeSegment(text: "\(Self.imStart)\(role)\n", allowSpecial: true, tag: tag)
    )
    for tokenCount in imageTokenCounts where tokenCount > 0 {
      segments.append(EncodeSegment(text: Self.visionStart, allowSpecial: true, tag: "vision"))
      segments.append(
        EncodeSegment(
          text: Self.imagePad,
          allowSpecial: true,
          tag: "vision_pad",
          repeatCount: tokenCount
        )
      )
      segments.append(EncodeSegment(text: Self.visionEnd, allowSpecial: true, tag: "vision"))
    }
    if !content.isEmpty {
      segments.append(EncodeSegment(text: content, allowSpecial: false, tag: tag))
    }
    segments.append(
      EncodeSegment(text: "\(Self.imEnd)\n", allowSpecial: true, tag: tag)
    )
  }

  private func appendToolTurn(
    to segments: inout [EncodeSegment],
    content: String
  ) {
    segments.append(
      EncodeSegment(text: "\(Self.imStart)tool\n", allowSpecial: true, tag: "tool")
    )
    if !content.isEmpty {
      segments.append(EncodeSegment(text: content, allowSpecial: false, tag: "tool"))
    }
    segments.append(
      EncodeSegment(text: "\n\(Self.imEnd)\n", allowSpecial: true, tag: "tool")
    )
  }

  // `<|im_start|>assistant\n` 直後から `<|im_end|>\n` 直前までのアシスタント本体文字列を構築する。
  // 生成時の正確なトークン ID 列キャッシュ（BPE 再トークナイズ揺れ防止）の照合キーとして使用する。
  public func renderAssistantTurnBodyString(
    content: String,
    reasoning: String?,
    toolCalls: [ChatToolCall]? = nil
  ) -> String {
    var out = Self.thinkOpen
    if let reasoning, !reasoning.isEmpty {
      out += reasoning
    }
    out += Self.thinkClose
    if !content.isEmpty {
      out += content
    }
    if let toolCalls, !toolCalls.isEmpty {
      out += renderToolCalls(toolCalls)
    }
    return out
  }

  private func appendAssistantTurn(
    to segments: inout [EncodeSegment],
    content: String,
    reasoning: String?,
    toolCalls: [ChatToolCall]?,
    thinkingOff: Bool,
    assistantBodyTokensProvider: ((String) -> [Int]?)? = nil
  ) {
    _ = thinkingOff
    segments.append(
      EncodeSegment(text: "\(Self.imStart)assistant\n", allowSpecial: true, tag: "assistant")
    )
    if let provider = assistantBodyTokensProvider {
      let expectedBody = renderAssistantTurnBodyString(
        content: content,
        reasoning: reasoning,
        toolCalls: toolCalls
      )
      if let cachedTokens = provider(expectedBody) {
        segments.append(
          EncodeSegment(
            text: expectedBody,
            allowSpecial: false,
            tag: "assistant",
            pretokenizedIds: cachedTokens
          )
        )
        segments.append(
          EncodeSegment(text: "\(Self.imEnd)\n", allowSpecial: true, tag: "assistant")
        )
        return
      }
    }
    // 公式 Qwen4 chat_template（`<think> + reasoning + </think> + content`）に合わせ、
    // 外部クライアントが reasoning_content を省略した場合も常に空の `<think></think>` を維持する。
    segments.append(EncodeSegment(text: Self.thinkOpen, allowSpecial: true, tag: "think"))
    if let reasoning, !reasoning.isEmpty {
      segments.append(EncodeSegment(text: reasoning, allowSpecial: false, tag: "think"))
    }
    segments.append(EncodeSegment(text: Self.thinkClose, allowSpecial: true, tag: "think"))
    if !content.isEmpty {
      segments.append(EncodeSegment(text: content, allowSpecial: false, tag: "assistant"))
    }
    if let toolCalls, !toolCalls.isEmpty {
      // `<tool_call>` / `</tool_call>` は Qwen4 の制御特殊トークン（ID 248058 / 248059）として
      // allowSpecial = true で分離し、内側の関数名・引数データのみ allowSpecial = false で注入防御する。
      for call in toolCalls {
        segments.append(
          EncodeSegment(text: Self.toolCallOpen, allowSpecial: true, tag: "tool_calls")
        )
        segments.append(
          EncodeSegment(
            text: renderToolCallInnerBody(call),
            allowSpecial: false,
            tag: "tool_calls"
          )
        )
        segments.append(
          EncodeSegment(text: Self.toolCallClose, allowSpecial: true, tag: "tool_calls")
        )
      }
    }
    segments.append(
      EncodeSegment(text: "\(Self.imEnd)\n", allowSpecial: true, tag: "assistant")
    )
  }
}
