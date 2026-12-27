import Foundation

// `~/.amatsubame/sessions/<id>.json` に会話セッションを永続化するスレッドセーフストア。
public enum ChatSessionError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidSessionId(String)
  case invalidTitle

  public var description: String {
    switch self {
    case .invalidSessionId(let id):
      return "Invalid session id '\(id)'. Use 1-64 ASCII letters, digits, '-' or '_'."
    case .invalidTitle:
      return "Session title must not be empty."
    }
  }
}
public struct StoredChatMessage: Sendable, Codable, Equatable {
  public var role: String
  public var content: String
  public var reasoningContent: String?
  public var reasoningDurationSec: Double?
  public var images: [String]?
  public var citations: [RAGCitation]?
  public var createdAt: Int

  enum CodingKeys: String, CodingKey {
    case role
    case content
    case reasoningContent = "reasoning_content"
    case reasoningDurationSec = "reasoning_duration_sec"
    case images
    case citations
    case createdAt = "created_at"
  }

  public init(
    role: String,
    content: String,
    reasoningContent: String? = nil,
    reasoningDurationSec: Double? = nil,
    images: [String]? = nil,
    citations: [RAGCitation]? = nil,
    createdAt: Int = Int(Date().timeIntervalSince1970)
  ) {
    self.role = role
    self.content = content
    self.reasoningContent = reasoningContent
    self.reasoningDurationSec = reasoningDurationSec
    self.images = (images?.isEmpty == false) ? images : nil
    self.citations = (citations?.isEmpty == false) ? citations : nil
    self.createdAt = createdAt
  }

  public init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    self.role = try c.decode(String.self, forKey: .role)
    self.content = try c.decodeIfPresent(String.self, forKey: .content) ?? ""
    self.reasoningContent = try c.decodeIfPresent(String.self, forKey: .reasoningContent)
    self.reasoningDurationSec = try c.decodeIfPresent(Double.self, forKey: .reasoningDurationSec)
    let rawImages = try c.decodeIfPresent([String].self, forKey: .images)
    self.images = (rawImages?.isEmpty == false) ? rawImages : nil
    let rawCitations = try c.decodeIfPresent([RAGCitation].self, forKey: .citations)
    self.citations = (rawCitations?.isEmpty == false) ? rawCitations : nil
    self.createdAt =
      try c.decodeIfPresent(Int.self, forKey: .createdAt) ?? Int(Date().timeIntervalSince1970)
  }
}
public struct ChatSessionRecord: Sendable, Codable, Equatable {
  public var id: String
  public var title: String
  public var modelId: String?
  public var systemPrompt: String
  public var reasoningEffort: String
  public var pinned: Bool
  public var messages: [StoredChatMessage]
  public var createdAt: Int
  public var updatedAt: Int

  enum CodingKeys: String, CodingKey {
    case id
    case title
    case modelId = "model_id"
    case systemPrompt = "system_prompt"
    case reasoningEffort = "reasoning_effort"
    case pinned
    case messages
    case createdAt = "created_at"
    case updatedAt = "updated_at"
  }

  public init(
    id: String = ChatSessionStore.generateSessionId(),
    title: String = "",
    modelId: String? = nil,
    systemPrompt: String = "",
    reasoningEffort: String = "high",
    pinned: Bool = false,
    messages: [StoredChatMessage] = [],
    createdAt: Int = Int(Date().timeIntervalSince1970),
    updatedAt: Int = Int(Date().timeIntervalSince1970)
  ) {
    self.id = id
    self.title = title
    self.modelId = modelId
    self.systemPrompt = systemPrompt
    self.reasoningEffort = reasoningEffort
    self.pinned = pinned
    self.messages = messages
    self.createdAt = createdAt
    self.updatedAt = updatedAt
  }

  public init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    let now = Int(Date().timeIntervalSince1970)
    self.id =
      try c.decodeIfPresent(String.self, forKey: .id) ?? ChatSessionStore.generateSessionId()
    self.title = try c.decodeIfPresent(String.self, forKey: .title) ?? ""
    self.modelId = try c.decodeIfPresent(String.self, forKey: .modelId)
    self.systemPrompt = try c.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
    self.reasoningEffort = try c.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? "high"
    self.pinned = try c.decodeIfPresent(Bool.self, forKey: .pinned) ?? false
    self.messages = try c.decodeIfPresent([StoredChatMessage].self, forKey: .messages) ?? []
    self.createdAt = try c.decodeIfPresent(Int.self, forKey: .createdAt) ?? now
    self.updatedAt = try c.decodeIfPresent(Int.self, forKey: .updatedAt) ?? now
  }
}
public struct ChatSessionSummary: Sendable, Codable, Equatable {
  public let id: String
  public let title: String
  public let modelId: String?
  public let pinned: Bool
  public let messageCount: Int
  public let preview: String
  public let createdAt: Int
  public let updatedAt: Int

  enum CodingKeys: String, CodingKey {
    case id
    case title
    case modelId = "model_id"
    case pinned
    case messageCount = "message_count"
    case preview
    case createdAt = "created_at"
    case updatedAt = "updated_at"
  }

  public init(from record: ChatSessionRecord) {
    self.id = record.id
    self.title = record.title
    self.modelId = record.modelId
    self.pinned = record.pinned
    self.messageCount = record.messages.count
    let lastText =
      record.messages.last(where: {
        !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
      })?.content ?? ""
    let singleLine =
      lastText
      .replacingOccurrences(of: "\r", with: " ")
      .replacingOccurrences(of: "\n", with: " ")
      .trimmingCharacters(in: .whitespacesAndNewlines)
    self.preview = singleLine.count > 72 ? String(singleLine.prefix(72)) + "…" : singleLine
    self.createdAt = record.createdAt
    self.updatedAt = record.updatedAt
  }
}
public final class ChatSessionStore: @unchecked Sendable {
  public let directoryURL: URL
  private let lock = NSLock()

  public init(directoryURL: URL = ChatSessionStore.defaultDirectoryURL()) {
    self.directoryURL = directoryURL
  }

  public static func defaultDirectoryURL() -> URL {
    AppSettings.defaultConfigURL()
      .deletingLastPathComponent()
      .appendingPathComponent("sessions", isDirectory: true)
  }

  public static func generateSessionId() -> String {
    let raw = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
    return "sess-\(raw.prefix(16))"
  }

  public static func isValidSessionId(_ id: String) -> Bool {
    guard !id.isEmpty, id.count <= 64 else { return false }
    for scalar in id.unicodeScalars {
      let ok =
        (scalar.value >= 48 && scalar.value <= 57)
        || (scalar.value >= 65 && scalar.value <= 90)
        || (scalar.value >= 97 && scalar.value <= 122)
        || scalar == "-" || scalar == "_"
      if !ok { return false }
    }
    return true
  }

  public static func deriveDefaultTitle(from messages: [StoredChatMessage]) -> String {
    if let firstUser = messages.first(where: { $0.role.lowercased() == "user" }) {
      let cleaned = firstUser.content
        .replacingOccurrences(of: "\r", with: " ")
        .replacingOccurrences(of: "\n", with: " ")
        .trimmingCharacters(in: .whitespacesAndNewlines)
      if !cleaned.isEmpty {
        return cleaned.count > 40 ? String(cleaned.prefix(40)) + "…" : cleaned
      }
      if let imgs = firstUser.images, !imgs.isEmpty {
        return "画像チャット (\(imgs.count) 枚)"
      }
    }
    return "新しいチャット"
  }

  private func fileURL(for id: String) throws -> URL {
    guard Self.isValidSessionId(id) else {
      throw ChatSessionError.invalidSessionId(id)
    }
    return directoryURL.appendingPathComponent("\(id).json", isDirectory: false)
  }

  public func listSummaries() -> [ChatSessionSummary] {
    lock.lock()
    defer { lock.unlock() }
    guard
      let files = try? FileManager.default.contentsOfDirectory(
        at: directoryURL,
        includingPropertiesForKeys: nil,
        options: [.skipsHiddenFiles]
      )
    else {
      return []
    }
    var summaries: [ChatSessionSummary] = []
    let decoder = JSONDecoder()
    for url in files where url.pathExtension.lowercased() == "json" {
      guard let data = try? Data(contentsOf: url),
        let record = try? decoder.decode(ChatSessionRecord.self, from: data),
        Self.isValidSessionId(record.id)
      else {
        continue
      }
      summaries.append(ChatSessionSummary(from: record))
    }
    return summaries.sorted { lhs, rhs in
      if lhs.pinned != rhs.pinned {
        return lhs.pinned
      }
      if lhs.updatedAt != rhs.updatedAt {
        return lhs.updatedAt > rhs.updatedAt
      }
      return lhs.id < rhs.id
    }
  }

  public func load(id: String) throws -> ChatSessionRecord? {
    let url = try fileURL(for: id)
    lock.lock()
    defer { lock.unlock() }
    guard FileManager.default.fileExists(atPath: url.path) else {
      return nil
    }
    let data = try Data(contentsOf: url)
    return try JSONDecoder().decode(ChatSessionRecord.self, from: data)
  }

  public func save(_ input: ChatSessionRecord) throws -> ChatSessionRecord {
    let resolvedId =
      input.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
      ? Self.generateSessionId()
      : input.id.trimmingCharacters(in: .whitespacesAndNewlines)
    let url = try fileURL(for: resolvedId)

    lock.lock()
    defer { lock.unlock() }

    let now = Int(Date().timeIntervalSince1970)
    var existingCreatedAt: Int? = nil
    var existingPinned = false
    if let oldData = try? Data(contentsOf: url),
      let oldRecord = try? JSONDecoder().decode(ChatSessionRecord.self, from: oldData)
    {
      existingCreatedAt = oldRecord.createdAt
      existingPinned = oldRecord.pinned
    }

    let trimmedTitle = input.title.trimmingCharacters(in: .whitespacesAndNewlines)
    let finalTitle =
      trimmedTitle.isEmpty ? Self.deriveDefaultTitle(from: input.messages) : trimmedTitle

    let normalized = ChatSessionRecord(
      id: resolvedId,
      title: finalTitle,
      modelId: input.modelId,
      systemPrompt: input.systemPrompt,
      reasoningEffort: input.reasoningEffort,
      pinned: input.pinned || existingPinned,
      messages: input.messages,
      createdAt: existingCreatedAt ?? (input.createdAt > 0 ? input.createdAt : now),
      updatedAt: now
    )

    try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(normalized)
    try writeDataAtomicallyResilient(data, to: url)
    return normalized
  }

  public func updateMetadata(id: String, title: String? = nil, pinned: Bool? = nil) throws
    -> ChatSessionRecord?
  {
    let url = try fileURL(for: id)

    lock.lock()
    defer { lock.unlock() }
    guard FileManager.default.fileExists(atPath: url.path) else {
      return nil
    }
    let data = try Data(contentsOf: url)
    var record = try JSONDecoder().decode(ChatSessionRecord.self, from: data)
    if let title {
      let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !trimmed.isEmpty else {
        throw ChatSessionError.invalidTitle
      }
      record.title = trimmed
      record.updatedAt = Int(Date().timeIntervalSince1970)
    }
    if let pinned {
      record.pinned = pinned
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let encoded = try encoder.encode(record)
    try writeDataAtomicallyResilient(encoded, to: url)
    return record
  }

  public func rename(id: String, title: String) throws -> ChatSessionRecord? {
    try updateMetadata(id: id, title: title, pinned: nil)
  }

  public func delete(id: String) throws -> Bool {
    let url = try fileURL(for: id)
    lock.lock()
    defer { lock.unlock() }
    guard FileManager.default.fileExists(atPath: url.path) else {
      return false
    }
    try FileManager.default.removeItem(at: url)
    return true
  }

  public static func exportMarkdown(_ record: ChatSessionRecord) -> String {
    var lines: [String] = []
    let heading = record.title.trimmingCharacters(in: .whitespacesAndNewlines)
    lines.append("# \(heading.isEmpty ? "amatsubame Chat" : heading)")
    lines.append("")
    let iso = ISO8601DateFormatter()
    let updatedStr = iso.string(from: Date(timeIntervalSince1970: TimeInterval(record.updatedAt)))
    lines.append("- **Session ID**: `\(record.id)`")
    if let model = record.modelId, !model.isEmpty {
      lines.append("- **Model**: `\(model)`")
    }
    lines.append("- **Reasoning Effort**: `\(record.reasoningEffort)`")
    lines.append("- **Updated**: \(updatedStr)")
    let sys = record.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
    if !sys.isEmpty {
      lines.append("")
      lines.append("## System Prompt")
      lines.append("")
      lines.append(sys)
    }

    for msg in record.messages {
      lines.append("")
      let roleLabel: String
      switch msg.role.lowercased() {
      case "user": roleLabel = "User"
      case "assistant": roleLabel = "Assistant"
      case "system": roleLabel = "System"
      case "tool": roleLabel = "Tool"
      default: roleLabel = msg.role
      }
      lines.append("## \(roleLabel)")
      lines.append("")
      if let reasoning = msg.reasoningContent?.trimmingCharacters(in: .whitespacesAndNewlines),
        !reasoning.isEmpty
      {
        lines.append("<details>")
        lines.append("<summary>思考プロセス (reasoning_content)</summary>")
        lines.append("")
        lines.append(reasoning)
        lines.append("")
        lines.append("</details>")
        lines.append("")
      }
      if let imgs = msg.images, !imgs.isEmpty {
        lines.append("_[添付画像 × \(imgs.count)]_")
        lines.append("")
      }
      lines.append(msg.content)
    }
    lines.append("")
    return lines.joined(separator: "\n")
  }

  public static func markdownFilename(for record: ChatSessionRecord) -> String {
    let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
    let asciiSlug = record.title
      .unicodeScalars
      .map { allowed.contains($0) && $0.isASCII ? String($0) : "-" }
      .joined()
      .replacingOccurrences(of: "-+", with: "-", options: .regularExpression)
      .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
    let base = asciiSlug.isEmpty ? record.id : String(asciiSlug.prefix(48))
    return "\(base).md"
  }
}
