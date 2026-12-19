public enum ChatRole: String, Sendable, Hashable, Codable {
  case system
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

public struct ChatMessage: Sendable, Hashable, Codable {
  public let role: ChatRole
  public let content: String
  public let reasoningContent: String?

  public init(role: ChatRole, content: String, reasoningContent: String? = nil) {
    self.role = role
    self.content = content
    self.reasoningContent = reasoningContent
  }
}

// 公式 encoding_qwen4.py の EncodeSegment と同じ IR。
// 制御トークンは allowSpecial = true、ユーザー等の本文データは allowSpecial = false に分離する。
public struct EncodeSegment: Sendable, Hashable {
  public let text: String
  public let allowSpecial: Bool
  public let tag: String

  public init(text: String, allowSpecial: Bool, tag: String = "") {
    self.text = text
    self.allowSpecial = allowSpecial
    self.tag = tag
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

// 公式 encoding_qwen4.py のチャットエンコーディング仕様に準拠したエンコーダ。
public struct Qwen4ChatEncoder: Sendable {
  public static let imStart = "<|im_start|>"
  public static let imEnd = "<|im_end|>"
  public static let thinkOpen = "<think>"
  public static let thinkClose = "</think>"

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
    addGenerationPrompt: Bool = true,
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil,
    preserveThinking: Bool = true
  ) throws -> [EncodeSegment] {
    let effort = try resolveReasoningEffort(
      enableThinking: enableThinking,
      reasoningEffort: reasoningEffort
    )

    var segments: [EncodeSegment] = []
    let reasoningInstruction = "Reasoning effort is set to \(effort.rawValue)."

    // 先頭メッセージが system の場合は reasoning 指示を結合し、なければ独立した system を付与する。
    var startIndex = 0
    if let first = messages.first, first.role == .system {
      startIndex = 1
      let combinedSystem =
        first.content.isEmpty
        ? reasoningInstruction
        : "\(first.content)\n\n\(reasoningInstruction)"
      appendTurn(
        to: &segments,
        role: "system",
        content: combinedSystem,
        tag: "system"
      )
    } else {
      appendTurn(
        to: &segments,
        role: "system",
        content: reasoningInstruction,
        tag: "system"
      )
    }

    let lastUserIndex = messages.lastIndex { $0.role == .user }

    for index in startIndex..<messages.count {
      let message = messages[index]
      switch message.role {
      case .system:
        appendTurn(to: &segments, role: "system", content: message.content, tag: "system")
      case .user:
        appendTurn(to: &segments, role: "user", content: message.content, tag: "user")
      case .tool:
        appendTurn(to: &segments, role: "tool", content: message.content, tag: "tool")
      case .assistant:
        let keepReasoning = preserveThinking || (lastUserIndex.map { index > $0 } ?? true)
        let reasoning = keepReasoning ? message.reasoningContent : nil
        appendAssistantTurn(
          to: &segments,
          content: message.content,
          reasoning: reasoning,
          thinkingOff: effort == .off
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

  public func renderTokens(
    messages: [ChatMessage],
    using tokenizer: any SegmentTokenizer,
    addGenerationPrompt: Bool = true,
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil,
    preserveThinking: Bool = true
  ) throws -> [Int] {
    let segments = try encodeSegments(
      messages: messages,
      addGenerationPrompt: addGenerationPrompt,
      enableThinking: enableThinking,
      reasoningEffort: reasoningEffort,
      preserveThinking: preserveThinking
    )
    var ids: [Int] = []
    for segment in segments {
      ids.append(
        contentsOf: tokenizer.tokenizeSegment(
          segment.text,
          allowSpecial: segment.allowSpecial
        )
      )
    }
    return ids
  }

  public func renderString(
    messages: [ChatMessage],
    addGenerationPrompt: Bool = true,
    enableThinking: Bool? = nil,
    reasoningEffort: ReasoningEffort? = nil,
    preserveThinking: Bool = true
  ) throws -> String {
    let segments = try encodeSegments(
      messages: messages,
      addGenerationPrompt: addGenerationPrompt,
      enableThinking: enableThinking,
      reasoningEffort: reasoningEffort,
      preserveThinking: preserveThinking
    )
    return segments.map(\.text).joined()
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

  private func appendTurn(
    to segments: inout [EncodeSegment],
    role: String,
    content: String,
    tag: String
  ) {
    segments.append(
      EncodeSegment(text: "\(Self.imStart)\(role)\n", allowSpecial: true, tag: tag)
    )
    if !content.isEmpty {
      segments.append(EncodeSegment(text: content, allowSpecial: false, tag: tag))
    }
    segments.append(
      EncodeSegment(text: "\(Self.imEnd)\n", allowSpecial: true, tag: tag)
    )
  }

  private func appendAssistantTurn(
    to segments: inout [EncodeSegment],
    content: String,
    reasoning: String?,
    thinkingOff: Bool
  ) {
    segments.append(
      EncodeSegment(text: "\(Self.imStart)assistant\n", allowSpecial: true, tag: "assistant")
    )
    if let reasoning, !reasoning.isEmpty {
      segments.append(EncodeSegment(text: Self.thinkOpen, allowSpecial: true, tag: "think"))
      segments.append(EncodeSegment(text: reasoning, allowSpecial: false, tag: "think"))
      segments.append(EncodeSegment(text: Self.thinkClose, allowSpecial: true, tag: "think"))
    } else if thinkingOff {
      segments.append(EncodeSegment(text: Self.thinkOpen, allowSpecial: true, tag: "think"))
      segments.append(EncodeSegment(text: Self.thinkClose, allowSpecial: true, tag: "think"))
    }
    if !content.isEmpty {
      segments.append(EncodeSegment(text: content, allowSpecial: false, tag: "assistant"))
    }
    segments.append(
      EncodeSegment(text: "\(Self.imEnd)\n", allowSpecial: true, tag: "assistant")
    )
  }
}
