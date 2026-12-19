public enum TokenizerError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidVocabLine(lineNumber: Int, content: String)
  case invalidBase64Token(lineNumber: Int, raw: String)
  case duplicateTokenRank(Int)
  case invalidTokenizerJSON(String)
  case invalidRegexPattern(String)
  case invalidThinkingControls(enableThinking: Bool?, reasoningEffort: String?)
  case unsupportedByteSequence

  public var description: String {
    switch self {
    case .invalidVocabLine(let lineNumber, let content):
      return "Invalid tiktoken vocabulary line \(lineNumber): '\(content)'."
    case .invalidBase64Token(let lineNumber, let raw):
      return "Invalid base64 token at line \(lineNumber): '\(raw)'."
    case .duplicateTokenRank(let rank):
      return "Duplicate token rank \(rank) in vocabulary."
    case .invalidTokenizerJSON(let reason):
      return "Invalid tokenizer.json: \(reason)"
    case .invalidRegexPattern(let reason):
      return "Invalid pre-tokenization regex pattern: \(reason)"
    case .invalidThinkingControls(let enableThinking, let reasoningEffort):
      return
        "Contradictory thinking controls: enableThinking=\(String(describing: enableThinking)), "
        + "reasoningEffort=\(String(describing: reasoningEffort))."
    case .unsupportedByteSequence:
      return "Encountered a byte sequence with no vocabulary fallback."
    }
  }
}
