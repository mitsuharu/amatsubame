import AmatsubameCore
import Foundation

// 外部ハーネス（Codex CLI / dsh / OpenCode / Cline）や Studio から受信した
// OpenAI API リクエスト 1 件分のデバッグ記録（Developer Logs）。
public struct APIDebugLogEntry: Sendable, Codable, Equatable {
  public let id: String
  public let timestamp: Int
  public let endpoint: String
  public let stream: Bool
  public let statusCode: Int
  public let model: String
  public let messageCount: Int
  public let imageCount: Int
  public let toolDefCount: Int
  public let toolCallCount: Int
  public let toolCallNames: [String]
  public let promptTokens: Int
  public let cachedTokens: Int
  public let completionTokens: Int
  public let durationMs: Double
  public let finishReason: String
  public let temperature: Float?
  public let topP: Float?
  public let topK: Int?
  public let presencePenalty: Float?
  public let frequencyPenalty: Float?
  public let repetitionPenalty: Float?
  public let requestPreview: String
  public let responsePreview: String
  public let errorMessage: String?

  enum CodingKeys: String, CodingKey {
    case id
    case timestamp
    case endpoint
    case stream
    case statusCode = "status_code"
    case model
    case messageCount = "message_count"
    case imageCount = "image_count"
    case toolDefCount = "tool_def_count"
    case toolCallCount = "tool_call_count"
    case toolCallNames = "tool_call_names"
    case promptTokens = "prompt_tokens"
    case cachedTokens = "cached_tokens"
    case completionTokens = "completion_tokens"
    case durationMs = "duration_ms"
    case finishReason = "finish_reason"
    case temperature
    case topP = "top_p"
    case topK = "top_k"
    case presencePenalty = "presence_penalty"
    case frequencyPenalty = "frequency_penalty"
    case repetitionPenalty = "repetition_penalty"
    case requestPreview = "request_preview"
    case responsePreview = "response_preview"
    case errorMessage = "error_message"
  }

  public init(
    id: String =
      "dbg-\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12).lowercased())",
    timestamp: Int = Int(Date().timeIntervalSince1970),
    endpoint: String,
    stream: Bool,
    statusCode: Int,
    model: String,
    messageCount: Int,
    imageCount: Int = 0,
    toolDefCount: Int = 0,
    toolCallCount: Int = 0,
    toolCallNames: [String] = [],
    promptTokens: Int = 0,
    cachedTokens: Int = 0,
    completionTokens: Int = 0,
    durationMs: Double = 0,
    finishReason: String = "",
    temperature: Float? = nil,
    topP: Float? = nil,
    topK: Int? = nil,
    presencePenalty: Float? = nil,
    frequencyPenalty: Float? = nil,
    repetitionPenalty: Float? = nil,
    requestPreview: String = "",
    responsePreview: String = "",
    errorMessage: String? = nil
  ) {
    self.id = id
    self.timestamp = timestamp
    self.endpoint = endpoint
    self.stream = stream
    self.statusCode = statusCode
    self.model = model
    self.messageCount = messageCount
    self.imageCount = imageCount
    self.toolDefCount = toolDefCount
    self.toolCallCount = toolCallCount
    self.toolCallNames = toolCallNames
    self.promptTokens = promptTokens
    self.cachedTokens = cachedTokens
    self.completionTokens = completionTokens
    self.durationMs = durationMs
    self.finishReason = finishReason
    self.temperature = temperature
    self.topP = topP
    self.topK = topK
    self.presencePenalty = presencePenalty
    self.frequencyPenalty = frequencyPenalty
    self.repetitionPenalty = repetitionPenalty
    self.requestPreview = Self.truncate(requestPreview, limit: 600)
    self.responsePreview = Self.truncate(responsePreview, limit: 600)
    self.errorMessage = errorMessage.map { Self.truncate($0, limit: 400) }
  }

  public static func truncate(_ text: String, limit: Int) -> String {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard trimmed.count > limit else { return trimmed }
    return String(trimmed.prefix(limit)) + "…"
  }

  public static func previewFromMessages(_ messages: [OpenAIChatMessage]) -> String {
    guard let last = messages.last else { return "" }
    let imgPrefix = last.imageURLs.isEmpty ? "" : "[画像×\(last.imageURLs.count)] "
    let body = last.content.trimmingCharacters(in: .whitespacesAndNewlines)
    return truncate("[\(last.role)] \(imgPrefix)\(body)", limit: 600)
  }
}

// 直近の OpenAI API リクエストをメモリ内に有界保持するスレッドセーフストア。
public final class APIDebugLogStore: Sendable {
  public let maxEntries: Int
  private let entries = LockedBox<[APIDebugLogEntry]>([])

  public init(maxEntries: Int = 50) {
    self.maxEntries = max(1, maxEntries)
  }

  public func record(_ entry: APIDebugLogEntry) {
    entries.withLock { list in
      list.insert(entry, at: 0)
      if list.count > maxEntries {
        list.removeLast(list.count - maxEntries)
      }
    }
  }

  public func list() -> [APIDebugLogEntry] {
    entries.read()
  }

  public func clear() {
    entries.withLock { list in
      list.removeAll(keepingCapacity: true)
    }
  }
}
