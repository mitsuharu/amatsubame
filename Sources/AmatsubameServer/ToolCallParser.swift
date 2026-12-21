import Foundation

// ストリーミング出力から Qwen4 公式 XML 形式（<tool_call><function=...>...</function></tool_call>）
// および JSON 形式（<tool_call>{"name":...,"arguments":...}</tool_call>）のツール呼び出しを
// トークン境界を跨いで安全に抽出する状態機械パーサ。
public struct ToolCallStreamParser: Sendable {
  public struct OutputChunk: Sendable, Equatable {
    public let content: String?
    public let toolCall: OpenAIToolCall?

    public init(content: String? = nil, toolCall: OpenAIToolCall? = nil) {
      self.content = content
      self.toolCall = toolCall
    }
  }

  private static let openTag = "<tool_call>"
  private static let closeTag = "</tool_call>"

  private let toolParameterTypes: [String: [String: String]]
  private var insideToolCall = false
  private var pending = ""
  private var toolBuffer = ""
  private var nextCallIndex = 0

  public init(tools: [OpenAITool] = []) {
    var schemaMap: [String: [String: String]] = [:]
    for tool in tools {
      var propTypes: [String: String] = [:]
      if case .object(let paramsObj)? = tool.function.parameters,
        case .object(let props)? = paramsObj["properties"]
      {
        for (propName, propSchema) in props {
          if case .object(let schemaDict) = propSchema,
            case .string(let typeStr) = schemaDict["type"]
          {
            propTypes[propName] = typeStr
          }
        }
      }
      schemaMap[tool.function.name] = propTypes
    }
    self.toolParameterTypes = schemaMap
  }

  public mutating func push(_ piece: String) -> [OutputChunk] {
    guard !piece.isEmpty else { return [] }
    pending += piece
    var emitted: [OutputChunk] = []

    while !pending.isEmpty {
      if insideToolCall {
        if let closeRange = pending.range(of: Self.closeTag) {
          toolBuffer += String(pending[..<closeRange.lowerBound])
          pending = String(pending[closeRange.upperBound...])
          insideToolCall = false

          let rawBlock = toolBuffer
          toolBuffer = ""
          if let parsed = parseToolCallBlock(rawBlock) {
            emitted.append(OutputChunk(toolCall: parsed))
          } else {
            // 構文が壊れている場合は生テキストを落とさず通常本文へフォールバックする。
            emitted.append(OutputChunk(content: "\(Self.openTag)\(rawBlock)\(Self.closeTag)"))
          }
          continue
        }

        // </tool_call> の部分プレフィックスのみ pending に残し、それ以前は toolBuffer へ移す。
        let holdLen = trailingPartialPrefixLength(of: pending, matchingPrefixOf: Self.closeTag)
        let safeCount = pending.count - holdLen
        if safeCount > 0 {
          let splitIndex = pending.index(pending.startIndex, offsetBy: safeCount)
          toolBuffer += String(pending[..<splitIndex])
          pending = String(pending[splitIndex...])
        }
        break
      } else {
        if let openRange = pending.range(of: Self.openTag) {
          let before = String(pending[..<openRange.lowerBound])
          if !before.isEmpty {
            emitted.append(OutputChunk(content: before))
          }
          pending = String(pending[openRange.upperBound...])
          toolBuffer = ""
          insideToolCall = true
          continue
        }

        let holdLen = trailingPartialPrefixLength(of: pending, matchingPrefixOf: Self.openTag)
        let safeCount = pending.count - holdLen
        if safeCount > 0 {
          let splitIndex = pending.index(pending.startIndex, offsetBy: safeCount)
          let safeText = String(pending[..<splitIndex])
          pending = String(pending[splitIndex...])
          emitted.append(OutputChunk(content: safeText))
        }
        break
      }
    }

    return emitted
  }

  public mutating func flush() -> [OutputChunk] {
    var emitted: [OutputChunk] = []
    if insideToolCall {
      let raw = toolBuffer + pending
      toolBuffer = ""
      pending = ""
      insideToolCall = false
      if let parsed = parseToolCallBlock(raw) {
        emitted.append(OutputChunk(toolCall: parsed))
      } else if !raw.isEmpty {
        emitted.append(OutputChunk(content: Self.openTag + raw))
      }
    } else if !pending.isEmpty {
      let remaining = pending
      pending = ""
      emitted.append(OutputChunk(content: remaining))
    }
    return emitted
  }

  public static func parseAll(
    _ text: String,
    tools: [OpenAITool] = []
  ) -> (content: String, toolCalls: [OpenAIToolCall]) {
    var parser = ToolCallStreamParser(tools: tools)
    var chunks = parser.push(text)
    chunks.append(contentsOf: parser.flush())

    var content = ""
    var calls: [OpenAIToolCall] = []
    for chunk in chunks {
      if let c = chunk.content { content += c }
      if let tc = chunk.toolCall { calls.append(tc) }
    }
    return (content, calls)
  }

  private mutating func makeCallId() -> String {
    nextCallIndex += 1
    return "call_amatsubame_\(nextCallIndex)"
  }

  private mutating func parseToolCallBlock(_ raw: String) -> OpenAIToolCall? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return nil }

    // 1. Qwen4 公式 XML 形式: <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
    if let xmlCall = parseQwenXMLToolCall(trimmed) {
      return xmlCall
    }

    // 2. Hermes / OpenAI JSON 形式: {"name": "...", "arguments": {...}}
    if let jsonCall = parseJSONToolCall(trimmed) {
      return jsonCall
    }

    return nil
  }

  private mutating func parseQwenXMLToolCall(_ text: String) -> OpenAIToolCall? {
    let fnPrefix = "<function="
    guard let fnStart = text.range(of: fnPrefix) else { return nil }
    let afterFn = text[fnStart.upperBound...]
    guard let fnNameEnd = afterFn.firstIndex(of: ">") else { return nil }
    let functionName = String(afterFn[..<fnNameEnd]).trimmingCharacters(in: .whitespacesAndNewlines)
    guard !functionName.isEmpty else { return nil }

    var body = afterFn[afterFn.index(after: fnNameEnd)...]
    if let fnClose = body.range(of: "</function>") {
      body = body[..<fnClose.lowerBound]
    }

    var args: [String: JSONValue] = [:]
    let paramPrefix = "<parameter="
    let paramClose = "</parameter>"
    var cursor = body.startIndex

    while cursor < body.endIndex,
      let pStart = body[cursor...].range(of: paramPrefix)
    {
      let afterParam = body[pStart.upperBound...]
      guard let pNameEnd = afterParam.firstIndex(of: ">") else { break }
      let paramName = String(afterParam[..<pNameEnd]).trimmingCharacters(
        in: .whitespacesAndNewlines
      )
      let valStart = afterParam.index(after: pNameEnd)
      guard let pClose = body[valStart...].range(of: paramClose) else { break }

      var rawValue = String(body[valStart..<pClose.lowerBound])
      // テンプレートは <parameter=k>\nVALUE\n</parameter> 形式で前後に 1 つずつ改行を含む。
      if rawValue.hasPrefix("\r\n") {
        rawValue.removeFirst(2)
      } else if rawValue.hasPrefix("\n") {
        rawValue.removeFirst()
      }
      if rawValue.hasSuffix("\r\n") {
        rawValue.removeLast(2)
      } else if rawValue.hasSuffix("\n") {
        rawValue.removeLast()
      }

      if !paramName.isEmpty {
        let declaredType = toolParameterTypes[functionName]?[paramName]
        args[paramName] = coerceParameterValue(rawValue, declaredType: declaredType)
      }
      cursor = pClose.upperBound
    }

    let argsJSON = JSONValue.object(args).compactJSONString()
    return OpenAIToolCall(
      id: makeCallId(),
      type: "function",
      function: OpenAIFunctionCall(name: functionName, arguments: argsJSON)
    )
  }

  private mutating func parseJSONToolCall(_ text: String) -> OpenAIToolCall? {
    guard let data = text.data(using: .utf8),
      let parsed = try? JSONDecoder().decode(JSONValue.self, from: data),
      case .object(let dict) = parsed,
      case .string(let name) = dict["name"],
      !name.isEmpty
    else {
      return nil
    }

    let argsJSON: String
    if let rawArgs = dict["arguments"] {
      switch rawArgs {
      case .string(let s):
        argsJSON = s
      case .object, .array, .bool, .int, .double:
        argsJSON = rawArgs.compactJSONString()
      case .null:
        argsJSON = "{}"
      }
    } else {
      argsJSON = "{}"
    }

    return OpenAIToolCall(
      id: makeCallId(),
      type: "function",
      function: OpenAIFunctionCall(name: name, arguments: argsJSON)
    )
  }

  private func coerceParameterValue(_ raw: String, declaredType: String?) -> JSONValue {
    if declaredType == "string" {
      return .string(raw)
    }
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed == "true" { return .bool(true) }
    if trimmed == "false" { return .bool(false) }
    if trimmed == "null" { return .null }

    if (trimmed.hasPrefix("{") && trimmed.hasSuffix("}"))
      || (trimmed.hasPrefix("[") && trimmed.hasSuffix("]")),
      let data = trimmed.data(using: .utf8),
      let decoded = try? JSONDecoder().decode(JSONValue.self, from: data)
    {
      return decoded
    }

    if declaredType == "integer" || declaredType == "number" || declaredType == nil {
      if let intVal = Int64(trimmed),
        !(trimmed.count > 1 && trimmed.hasPrefix("0"))
      {
        return .int(intVal)
      }
      if trimmed.contains(".") || trimmed.contains("e") || trimmed.contains("E"),
        let doubleVal = Double(trimmed),
        doubleVal.isFinite
      {
        return .double(doubleVal)
      }
    }

    return .string(raw)
  }

  private func trailingPartialPrefixLength(
    of text: String,
    matchingPrefixOf tag: String
  ) -> Int {
    let maxCheck = min(text.count, tag.count - 1)
    guard maxCheck > 0 else { return 0 }
    for len in stride(from: maxCheck, through: 1, by: -1) {
      let suffixStart = text.index(text.endIndex, offsetBy: -len)
      let prefixEnd = tag.index(tag.startIndex, offsetBy: len)
      if text[suffixStart...] == tag[..<prefixEnd] {
        return len
      }
    }
    return 0
  }
}
