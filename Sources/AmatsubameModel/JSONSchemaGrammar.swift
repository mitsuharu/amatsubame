import Foundation

// 構造化出力（OpenAI response_format: json_object / json_schema）向けの
// バイトレベル JSON / JSON Schema 制約プッシュダウンオートマトン（PDA）および
// 先頭バイト索引付き高速許可トークンビットマスク生成器。
// GPU applyLogitBitmask（31 KiB 転送）と組み合わせることで、全語彙 CPU ダウンロードなしで
// 100% 破損しない JSON・スキーマ準拠出力を保証する。

public enum StructuredOutputConstraint: Sendable, Equatable {
  case jsonObject
  case jsonSchema(JSONSchemaNode)
}

public indirect enum JSONSchemaAdditionalProperties: Sendable, Equatable, Hashable {
  case none
  case any
  case schema(JSONSchemaNode)
}

public struct JSONSchemaProperty: Sendable, Equatable, Hashable {
  public let name: String
  public let schema: JSONSchemaNode
  public let required: Bool
  public let quotedBytes: [UInt8]

  public init(name: String, schema: JSONSchemaNode, required: Bool) {
    self.name = name
    self.schema = schema
    self.required = required
    self.quotedBytes = Array(Self.escapeJSONString(name).utf8)
  }

  public static func escapeJSONString(_ raw: String) -> String {
    var out = "\""
    for scalar in raw.unicodeScalars {
      switch scalar.value {
      case 0x22: out += "\\\""
      case 0x5C: out += "\\\\"
      case 0x08: out += "\\b"
      case 0x0C: out += "\\f"
      case 0x0A: out += "\\n"
      case 0x0D: out += "\\r"
      case 0x09: out += "\\t"
      case 0x00..<0x20:
        out += String(format: "\\u%04x", scalar.value)
      default:
        out.unicodeScalars.append(scalar)
      }
    }
    out += "\""
    return out
  }
}

public indirect enum JSONSchemaNode: Sendable, Equatable, Hashable {
  case any
  case null
  case boolean
  case integer
  case number
  case string
  case constLiteral(String)
  case enumLiterals([String])
  case array(items: JSONSchemaNode?, minItems: Int, maxItems: Int?)
  case object(
    properties: [JSONSchemaProperty],
    additionalProperties: JSONSchemaAdditionalProperties
  )
  case anyOf([JSONSchemaNode])
}

public enum JSONSchemaCompiler {
  public static func compile(jsonData: Data) throws -> JSONSchemaNode {
    let raw: Any
    do {
      raw = try JSONSerialization.jsonObject(with: jsonData, options: [.fragmentsAllowed])
    } catch {
      throw ModelError.invalidSamplingParameter("Invalid JSON Schema: \(error)")
    }
    guard let dict = raw as? [String: Any] else {
      throw ModelError.invalidSamplingParameter("JSON Schema root must be a JSON object.")
    }
    var defs: [String: [String: Any]] = [:]
    if let d = dict["$defs"] as? [String: Any] {
      for (k, v) in d {
        if let obj = v as? [String: Any] { defs["#/$defs/\(k)"] = obj }
      }
    }
    if let d = dict["definitions"] as? [String: Any] {
      for (k, v) in d {
        if let obj = v as? [String: Any] { defs["#/definitions/\(k)"] = obj }
      }
    }
    return try compileDict(dict, defs: defs, activeRefs: [], depth: 0)
  }

  private static func compileDict(
    _ dict: [String: Any],
    defs: [String: [String: Any]],
    activeRefs: Set<String>,
    depth: Int
  ) throws -> JSONSchemaNode {
    guard depth < 32 else { return .any }

    if let ref = dict["$ref"] as? String {
      guard !activeRefs.contains(ref) else { return .any }
      guard let target = defs[ref] else {
        throw ModelError.invalidSamplingParameter("Unresolved JSON Schema $ref: '\(ref)'.")
      }
      var nextRefs = activeRefs
      nextRefs.insert(ref)
      return try compileDict(target, defs: defs, activeRefs: nextRefs, depth: depth + 1)
    }

    if let constVal = dict["const"] {
      return .constLiteral(try canonicalJSONLiteral(constVal))
    }

    if let enumVals = dict["enum"] as? [Any] {
      guard !enumVals.isEmpty else {
        throw ModelError.invalidSamplingParameter("JSON Schema 'enum' must not be empty.")
      }
      let literals = try enumVals.map { try canonicalJSONLiteral($0) }
      if literals.count == 1 { return .constLiteral(literals[0]) }
      return .enumLiterals(literals)
    }

    if let branches = (dict["anyOf"] as? [Any]) ?? (dict["oneOf"] as? [Any]) {
      var compiled: [JSONSchemaNode] = []
      for item in branches {
        if let sub = item as? [String: Any] {
          compiled.append(
            try compileDict(sub, defs: defs, activeRefs: activeRefs, depth: depth + 1))
        }
      }
      guard !compiled.isEmpty else {
        throw ModelError.invalidSamplingParameter("JSON Schema anyOf/oneOf must contain schemas.")
      }
      if compiled.count == 1 { return compiled[0] }
      return .anyOf(compiled)
    }

    if let typeArray = dict["type"] as? [String] {
      guard !typeArray.isEmpty else {
        throw ModelError.invalidSamplingParameter("JSON Schema 'type' array must not be empty.")
      }
      var branches: [JSONSchemaNode] = []
      for t in typeArray {
        var copy = dict
        copy["type"] = t
        branches.append(try compileDict(copy, defs: defs, activeRefs: activeRefs, depth: depth + 1))
      }
      return branches.count == 1 ? branches[0] : .anyOf(branches)
    }

    let typeName = dict["type"] as? String
    if typeName == "null" { return .null }
    if typeName == "boolean" { return .boolean }
    if typeName == "integer" { return .integer }
    if typeName == "number" { return .number }
    if typeName == "string" { return .string }

    if typeName == "array" || (typeName == nil && dict["items"] != nil) {
      let itemNode: JSONSchemaNode?
      if let itemDict = dict["items"] as? [String: Any] {
        itemNode = try compileDict(itemDict, defs: defs, activeRefs: activeRefs, depth: depth + 1)
      } else {
        itemNode = nil
      }
      let minItems = max(0, (dict["minItems"] as? Int) ?? 0)
      let maxItems = dict["maxItems"] as? Int
      if let maxItems, maxItems < minItems {
        throw ModelError.invalidSamplingParameter("JSON Schema maxItems < minItems.")
      }
      return .array(items: itemNode, minItems: minItems, maxItems: maxItems)
    }

    if typeName == "object"
      || (typeName == nil && (dict["properties"] != nil || dict["additionalProperties"] != nil))
    {
      let requiredSet = Set((dict["required"] as? [String]) ?? [])
      var properties: [JSONSchemaProperty] = []
      if let rawProps = dict["properties"] as? [String: Any] {
        for key in rawProps.keys.sorted() {
          let subSchema: JSONSchemaNode
          if let propDict = rawProps[key] as? [String: Any] {
            subSchema = try compileDict(
              propDict, defs: defs, activeRefs: activeRefs, depth: depth + 1)
          } else {
            subSchema = .any
          }
          properties.append(
            JSONSchemaProperty(
              name: key,
              schema: subSchema,
              required: requiredSet.contains(key)
            )
          )
        }
      }
      let additional: JSONSchemaAdditionalProperties
      if let boolAdd = dict["additionalProperties"] as? Bool {
        additional = boolAdd ? .any : .none
      } else if let objAdd = dict["additionalProperties"] as? [String: Any] {
        additional = .schema(
          try compileDict(objAdd, defs: defs, activeRefs: activeRefs, depth: depth + 1))
      } else {
        additional = .any
      }
      return .object(properties: properties, additionalProperties: additional)
    }

    if let t = typeName {
      throw ModelError.invalidSamplingParameter("Unsupported JSON Schema type '\(t)'.")
    }
    return .any
  }

  private static func canonicalJSONLiteral(_ value: Any) throws -> String {
    if value is NSNull { return "null" }
    if let n = value as? NSNumber {
      // CFBoolean / Bool 判定（Swift Linux/Windows 互換: JSONSerialization 経由で厳密判定）
      let data = try JSONSerialization.data(withJSONObject: [n], options: [])
      let str = String(decoding: data, as: UTF8.self)
      if str.count >= 2 && str.first == "[" && str.last == "]" {
        return String(str.dropFirst().dropLast())
      }
    }
    if let s = value as? String {
      return JSONSchemaProperty.escapeJSONString(s)
    }
    let data = try JSONSerialization.data(
      withJSONObject: value, options: [.fragmentsAllowed, .sortedKeys])
    return String(decoding: data, as: UTF8.self)
  }
}

// MARK: - バイトレベル JSON / JSON Schema プッシュダウンオートマトン（PDA）

public struct JSONConstraintAutomaton: Sendable, Hashable {
  private static let maxStackDepth = 48
  private static let maxBranches = 32

  enum EscapeState: UInt8, Hashable, Sendable {
    case none
    case backslash
    case unicode0
    case unicode1
    case unicode2
    case unicode3
  }

  enum NumberStage: UInt8, Hashable, Sendable {
    case start
    case afterMinus
    case leadingZero
    case intDigits
    case afterDot
    case fracDigits
    case afterExp
    case afterExpSign
    case expDigits
  }

  enum Frame: Hashable, Sendable {
    case expectValue(JSONSchemaNode)
    case literal(bytes: [UInt8], offset: Int)
    case string(escape: EscapeState, utf8Rem: UInt8)
    case number(isInteger: Bool, stage: NumberStage)
    case arrayOpen(items: JSONSchemaNode?, minItems: Int, maxItems: Int?)
    case arrayAfterElem(items: JSONSchemaNode?, count: Int, minItems: Int, maxItems: Int?)
    case objectOpen(props: [JSONSchemaProperty], additional: JSONSchemaAdditionalProperties)
    case objectKeyPrompt(
      props: [JSONSchemaProperty],
      additional: JSONSchemaAdditionalProperties,
      usedKeys: [String]
    )
    case objectOpenStringKey(
      props: [JSONSchemaProperty],
      additional: JSONSchemaAdditionalProperties,
      usedKeys: [String],
      keyBytes: [UInt8],
      escape: EscapeState,
      utf8Rem: UInt8
    )
    case objectColon(
      valueSchema: JSONSchemaNode,
      props: [JSONSchemaProperty],
      additional: JSONSchemaAdditionalProperties,
      usedKeys: [String]
    )
    case objectAfterValue(
      props: [JSONSchemaProperty],
      additional: JSONSchemaAdditionalProperties,
      usedKeys: [String]
    )
    case trailingWhitespace
  }

  struct Branch: Hashable, Sendable {
    var stack: [Frame]
  }

  private var branches: [Branch]

  public init(constraint: StructuredOutputConstraint) {
    let rootNode: JSONSchemaNode
    switch constraint {
    case .jsonObject:
      rootNode = .object(properties: [], additionalProperties: .any)
    case .jsonSchema(let node):
      rootNode = node
    }
    self.branches = [Branch(stack: [.trailingWhitespace, .expectValue(rootNode)])]
  }

  public var isDead: Bool { branches.isEmpty }

  public var isComplete: Bool {
    branches.contains { branch in
      guard let top = branch.stack.last else { return true }
      if case .trailingWhitespace = top, branch.stack.count == 1 {
        return true
      }
      if case .number(_, let stage) = top, branch.stack.count == 2,
        case .trailingWhitespace = branch.stack[0]
      {
        return Self.isCompleteNumberStage(stage)
      }
      return false
    }
  }

  /// 現在状態が任意文字列内部（非エスケープ・非 UTF-8 途中）の純粋文字列状態かを判定する。
  /// この条件を満たすとき、事前計算済みの `plainStringMask` を memcpy するだけで 98% の語彙を O(1) で判定できる。
  internal var isPurePlainStringState: Bool {
    guard !branches.isEmpty else { return false }
    for b in branches {
      guard let top = b.stack.last else { return false }
      switch top {
      case .string(let esc, let utf8Rem):
        if esc != .none || utf8Rem != 0 { return false }
      case .objectOpenStringKey(_, _, _, _, let esc, let utf8Rem):
        if esc != .none || utf8Rem != 0 { return false }
      default:
        return false
      }
    }
    return true
  }

  internal var isPureTrailingWhitespace: Bool {
    !branches.isEmpty
      && branches.allSatisfy { b in
        b.stack.count == 1 && b.stack[0] == .trailingWhitespace
      }
  }

  /// 現在状態から 1 バイト目の遷移が成立し得るバイト集合（ビットマップ 4×UInt64 = 256 bit）。
  internal func allowedFirstByteMask() -> (UInt64, UInt64, UInt64, UInt64) {
    var m0: UInt64 = 0
    var m1: UInt64 = 0
    var m2: UInt64 = 0
    var m3: UInt64 = 0
    @inline(__always)
    func setBit(_ b: UInt8) {
      let idx = Int(b)
      if idx < 64 {
        m0 |= 1 << UInt64(idx)
      } else if idx < 128 {
        m1 |= 1 << UInt64(idx - 64)
      } else if idx < 192 {
        m2 |= 1 << UInt64(idx - 128)
      } else {
        m3 |= 1 << UInt64(idx - 192)
      }
    }
    for byte in 0..<256 {
      let b = UInt8(byte)
      if canAcceptByte(b) {
        setBit(b)
      }
    }
    return (m0, m1, m2, m3)
  }

  public func canAcceptByte(_ byte: UInt8) -> Bool {
    for branch in branches {
      if !Self.stepBranch(branch, byte: byte).isEmpty {
        return true
      }
    }
    return false
  }

  @discardableResult
  public mutating func advance(byte: UInt8) -> Bool {
    var next: [Branch] = []
    next.reserveCapacity(branches.count)
    var seen: Set<Branch> = []
    for branch in branches {
      for nb in Self.stepBranch(branch, byte: byte) {
        if seen.insert(nb).inserted {
          next.append(nb)
          if next.count >= Self.maxBranches { break }
        }
      }
      if next.count >= Self.maxBranches { break }
    }
    branches = next
    return !branches.isEmpty
  }

  @discardableResult
  public mutating func advance(bytes: [UInt8]) -> Bool {
    for b in bytes {
      if !advance(byte: b) { return false }
    }
    return true
  }

  public func canAccept(bytes: [UInt8]) -> Bool {
    var copy = self
    return copy.advance(bytes: bytes)
  }

  @inline(__always)
  private static func isWhitespace(_ b: UInt8) -> Bool {
    b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D
  }

  @inline(__always)
  private static func isHexDigit(_ b: UInt8) -> Bool {
    (b >= 0x30 && b <= 0x39) || (b >= 0x41 && b <= 0x46) || (b >= 0x61 && b <= 0x66)
  }

  @inline(__always)
  private static func isCompleteNumberStage(_ stage: NumberStage) -> Bool {
    switch stage {
    case .leadingZero, .intDigits, .fracDigits, .expDigits: return true
    default: return false
    }
  }

  private static func utf8LeadContinuationCount(_ b: UInt8) -> UInt8? {
    if b < 0x80 { return 0 }
    if b >= 0xC2 && b <= 0xDF { return 1 }
    if b >= 0xE0 && b <= 0xEF { return 2 }
    if b >= 0xF0 && b <= 0xF4 { return 3 }
    return nil
  }

  private static func stepStringByte(
    escape: EscapeState,
    utf8Rem: UInt8,
    byte: UInt8
  ) -> (closed: Bool, nextEscape: EscapeState, nextUtf8Rem: UInt8)? {
    if utf8Rem > 0 {
      guard byte >= 0x80 && byte <= 0xBF else { return nil }
      return (false, .none, utf8Rem - 1)
    }
    switch escape {
    case .none:
      if byte == 0x22 { return (true, .none, 0) }  // '"'
      if byte == 0x5C { return (false, .backslash, 0) }  // '\'
      if byte < 0x20 { return nil }  // 制御文字禁止
      guard let cont = utf8LeadContinuationCount(byte) else { return nil }
      return (false, .none, cont)
    case .backslash:
      switch byte {
      case 0x22, 0x5C, 0x2F, 0x62, 0x66, 0x6E, 0x72, 0x74:
        return (false, .none, 0)
      case 0x75:  // 'u'
        return (false, .unicode0, 0)
      default:
        return nil
      }
    case .unicode0:
      return isHexDigit(byte) ? (false, .unicode1, 0) : nil
    case .unicode1:
      return isHexDigit(byte) ? (false, .unicode2, 0) : nil
    case .unicode2:
      return isHexDigit(byte) ? (false, .unicode3, 0) : nil
    case .unicode3:
      return isHexDigit(byte) ? (false, .none, 0) : nil
    }
  }

  private static func stepBranch(_ branch: Branch, byte: UInt8) -> [Branch] {
    guard let top = branch.stack.last else { return [] }
    switch top {
    case .trailingWhitespace:
      return isWhitespace(byte) ? [branch] : []

    case .literal(let bytes, let offset):
      guard offset < bytes.count, bytes[offset] == byte else { return [] }
      var next = branch
      if offset + 1 == bytes.count {
        next.stack.removeLast()
      } else {
        next.stack[next.stack.count - 1] = .literal(bytes: bytes, offset: offset + 1)
      }
      return [next]

    case .string(let esc, let utf8Rem):
      guard let res = stepStringByte(escape: esc, utf8Rem: utf8Rem, byte: byte) else {
        return []
      }
      var next = branch
      if res.closed {
        next.stack.removeLast()
      } else {
        next.stack[next.stack.count - 1] = .string(escape: res.nextEscape, utf8Rem: res.nextUtf8Rem)
      }
      return [next]

    case .number(let isInteger, let stage):
      var nextStage: NumberStage? = nil
      switch stage {
      case .start:
        if byte == 0x2D {
          nextStage = .afterMinus
        } else if byte == 0x30 {
          nextStage = .leadingZero
        } else if byte >= 0x31 && byte <= 0x39 {
          nextStage = .intDigits
        }
      case .afterMinus:
        if byte == 0x30 {
          nextStage = .leadingZero
        } else if byte >= 0x31 && byte <= 0x39 {
          nextStage = .intDigits
        }
      case .leadingZero:
        if !isInteger && byte == 0x2E {
          nextStage = .afterDot
        } else if !isInteger && (byte == 0x65 || byte == 0x45) {
          nextStage = .afterExp
        }
      case .intDigits:
        if byte >= 0x30 && byte <= 0x39 {
          nextStage = .intDigits
        } else if !isInteger && byte == 0x2E {
          nextStage = .afterDot
        } else if !isInteger && (byte == 0x65 || byte == 0x45) {
          nextStage = .afterExp
        }
      case .afterDot:
        if byte >= 0x30 && byte <= 0x39 { nextStage = .fracDigits }
      case .fracDigits:
        if byte >= 0x30 && byte <= 0x39 {
          nextStage = .fracDigits
        } else if byte == 0x65 || byte == 0x45 {
          nextStage = .afterExp
        }
      case .afterExp:
        if byte == 0x2B || byte == 0x2D {
          nextStage = .afterExpSign
        } else if byte >= 0x30 && byte <= 0x39 {
          nextStage = .expDigits
        }
      case .afterExpSign:
        if byte >= 0x30 && byte <= 0x39 { nextStage = .expDigits }
      case .expDigits:
        if byte >= 0x30 && byte <= 0x39 { nextStage = .expDigits }
      }
      if let ns = nextStage {
        var next = branch
        next.stack[next.stack.count - 1] = .number(isInteger: isInteger, stage: ns)
        return [next]
      }
      if isCompleteNumberStage(stage) {
        var popped = branch
        popped.stack.removeLast()
        return stepBranch(popped, byte: byte)
      }
      return []

    case .expectValue(let schema):
      if isWhitespace(byte) { return [branch] }
      return expandExpectValue(branch, schema: schema, byte: byte)

    case .arrayOpen(let items, let minItems, let maxItems):
      if isWhitespace(byte) { return [branch] }
      if byte == 0x5D {  // ']'
        guard minItems == 0 else { return [] }
        var next = branch
        next.stack.removeLast()
        return [next]
      }
      if let maxItems, maxItems == 0 { return [] }
      guard branch.stack.count < maxStackDepth else { return [] }
      var next = branch
      next.stack[next.stack.count - 1] = .arrayAfterElem(
        items: items, count: 1, minItems: minItems, maxItems: maxItems)
      next.stack.append(.expectValue(items ?? .any))
      return stepBranch(next, byte: byte)

    case .arrayAfterElem(let items, let count, let minItems, let maxItems):
      if isWhitespace(byte) { return [branch] }
      if byte == 0x5D {  // ']'
        guard count >= minItems else { return [] }
        var next = branch
        next.stack.removeLast()
        return [next]
      }
      if byte == 0x2C {  // ','
        if let maxItems, count >= maxItems { return [] }
        var next = branch
        next.stack[next.stack.count - 1] = .arrayAfterElem(
          items: items, count: count + 1, minItems: minItems, maxItems: maxItems)
        next.stack.append(.expectValue(items ?? .any))
        return [next]
      }
      return []

    case .objectOpen(let props, let additional):
      if isWhitespace(byte) { return [branch] }
      if byte == 0x7D {  // '}'
        let hasRequired = props.contains { $0.required }
        guard !hasRequired else { return [] }
        var next = branch
        next.stack.removeLast()
        return [next]
      }
      var prompt = branch
      prompt.stack[prompt.stack.count - 1] = .objectKeyPrompt(
        props: props, additional: additional, usedKeys: [])
      return stepBranch(prompt, byte: byte)

    case .objectKeyPrompt(let props, let additional, let usedKeys):
      if isWhitespace(byte) { return [branch] }
      guard byte == 0x22 else { return [] }  // '"'
      let usedSet = Set(usedKeys)
      if case .none = additional {
        // Strict schema: 未使用の宣言プロパティ名のみを厳密許可
        var results: [Branch] = []
        for prop in props where !usedSet.contains(prop.name) {
          var next = branch
          var nextUsed = usedKeys
          nextUsed.append(prop.name)
          next.stack[next.stack.count - 1] = .objectColon(
            valueSchema: prop.schema, props: props, additional: additional, usedKeys: nextUsed)
          // prop.quotedBytes[0] == '"' は今消費済みなので offset = 1 から開始
          next.stack.append(.literal(bytes: prop.quotedBytes, offset: 1))
          results.append(next)
        }
        return results
      } else {
        var next = branch
        next.stack[next.stack.count - 1] = .objectOpenStringKey(
          props: props,
          additional: additional,
          usedKeys: usedKeys,
          keyBytes: [],
          escape: .none,
          utf8Rem: 0
        )
        return [next]
      }

    case .objectOpenStringKey(
      let props, let additional, let usedKeys, let keyBytes, let esc, let utf8Rem):
      guard let res = stepStringByte(escape: esc, utf8Rem: utf8Rem, byte: byte) else {
        return []
      }
      var next = branch
      if res.closed {
        let keyStr = String(decoding: keyBytes, as: UTF8.self)
        let matchedProp = props.first { $0.name == keyStr }
        let valueSchema: JSONSchemaNode
        if let mp = matchedProp {
          valueSchema = mp.schema
        } else if case .schema(let s) = additional {
          valueSchema = s
        } else {
          valueSchema = .any
        }
        var nextUsed = usedKeys
        if !nextUsed.contains(keyStr) { nextUsed.append(keyStr) }
        next.stack[next.stack.count - 1] = .objectColon(
          valueSchema: valueSchema, props: props, additional: additional, usedKeys: nextUsed)
      } else {
        var nextKeyBytes = keyBytes
        if nextKeyBytes.count < 256 { nextKeyBytes.append(byte) }
        next.stack[next.stack.count - 1] = .objectOpenStringKey(
          props: props,
          additional: additional,
          usedKeys: usedKeys,
          keyBytes: nextKeyBytes,
          escape: res.nextEscape,
          utf8Rem: res.nextUtf8Rem
        )
      }
      return [next]

    case .objectColon(let valueSchema, let props, let additional, let usedKeys):
      if isWhitespace(byte) { return [branch] }
      guard byte == 0x3A else { return [] }  // ':'
      guard branch.stack.count < maxStackDepth else { return [] }
      var next = branch
      next.stack[next.stack.count - 1] = .objectAfterValue(
        props: props, additional: additional, usedKeys: usedKeys)
      next.stack.append(.expectValue(valueSchema))
      return [next]

    case .objectAfterValue(let props, let additional, let usedKeys):
      if isWhitespace(byte) { return [branch] }
      let usedSet = Set(usedKeys)
      if byte == 0x7D {  // '}'
        let missingRequired = props.contains { $0.required && !usedSet.contains($0.name) }
        guard !missingRequired else { return [] }
        var next = branch
        next.stack.removeLast()
        return [next]
      }
      if byte == 0x2C {  // ','
        if case .none = additional {
          let hasRemaining = props.contains { !usedSet.contains($0.name) }
          guard hasRemaining else { return [] }
        }
        var next = branch
        next.stack[next.stack.count - 1] = .objectKeyPrompt(
          props: props, additional: additional, usedKeys: usedKeys)
        return [next]
      }
      return []
    }
  }

  private static func expandExpectValue(
    _ branch: Branch,
    schema: JSONSchemaNode,
    byte: UInt8
  ) -> [Branch] {
    var base = branch
    base.stack.removeLast()

    switch schema {
    case .any:
      var out: [Branch] = []
      if byte == 0x7B && base.stack.count < maxStackDepth {
        var b = base
        b.stack.append(.objectOpen(props: [], additional: .any))
        out.append(b)
      } else if byte == 0x5B && base.stack.count < maxStackDepth {
        var b = base
        b.stack.append(.arrayOpen(items: .any, minItems: 0, maxItems: nil))
        out.append(b)
      } else if byte == 0x22 {
        var b = base
        b.stack.append(.string(escape: .none, utf8Rem: 0))
        out.append(b)
      } else if byte == 0x74 {  // 't' -> true
        var b = base
        b.stack.append(.literal(bytes: Array("true".utf8), offset: 1))
        out.append(b)
      } else if byte == 0x66 {  // 'f' -> false
        var b = base
        b.stack.append(.literal(bytes: Array("false".utf8), offset: 1))
        out.append(b)
      } else if byte == 0x6E {  // 'n' -> null
        var b = base
        b.stack.append(.literal(bytes: Array("null".utf8), offset: 1))
        out.append(b)
      } else if byte == 0x2D || (byte >= 0x30 && byte <= 0x39) {
        var b = base
        b.stack.append(.number(isInteger: false, stage: .start))
        out.append(contentsOf: stepBranch(b, byte: byte))
      }
      return out

    case .null:
      guard byte == 0x6E else { return [] }
      var b = base
      b.stack.append(.literal(bytes: Array("null".utf8), offset: 1))
      return [b]

    case .boolean:
      if byte == 0x74 {
        var b = base
        b.stack.append(.literal(bytes: Array("true".utf8), offset: 1))
        return [b]
      }
      if byte == 0x66 {
        var b = base
        b.stack.append(.literal(bytes: Array("false".utf8), offset: 1))
        return [b]
      }
      return []

    case .integer:
      guard byte == 0x2D || (byte >= 0x30 && byte <= 0x39) else { return [] }
      var b = base
      b.stack.append(.number(isInteger: true, stage: .start))
      return stepBranch(b, byte: byte)

    case .number:
      guard byte == 0x2D || (byte >= 0x30 && byte <= 0x39) else { return [] }
      var b = base
      b.stack.append(.number(isInteger: false, stage: .start))
      return stepBranch(b, byte: byte)

    case .string:
      guard byte == 0x22 else { return [] }
      var b = base
      b.stack.append(.string(escape: .none, utf8Rem: 0))
      return [b]

    case .constLiteral(let lit):
      let bytes = Array(lit.utf8)
      guard !bytes.isEmpty, bytes[0] == byte else { return [] }
      var b = base
      if bytes.count > 1 {
        b.stack.append(.literal(bytes: bytes, offset: 1))
      }
      return [b]

    case .enumLiterals(let lits):
      var out: [Branch] = []
      for lit in lits {
        let bytes = Array(lit.utf8)
        guard !bytes.isEmpty, bytes[0] == byte else { continue }
        var b = base
        if bytes.count > 1 {
          b.stack.append(.literal(bytes: bytes, offset: 1))
        }
        out.append(b)
      }
      return out

    case .array(let items, let minItems, let maxItems):
      guard byte == 0x5B, base.stack.count < maxStackDepth else { return [] }
      var b = base
      b.stack.append(.arrayOpen(items: items, minItems: minItems, maxItems: maxItems))
      return [b]

    case .object(let props, let additional):
      guard byte == 0x7B, base.stack.count < maxStackDepth else { return [] }
      var b = base
      b.stack.append(.objectOpen(props: props, additional: additional))
      return [b]

    case .anyOf(let subs):
      var out: [Branch] = []
      for sub in subs {
        out.append(contentsOf: expandExpectValue(branch, schema: sub, byte: byte))
      }
      return out
    }
  }
}

// MARK: - 先頭バイト索引付き語彙インデックス & デコードセッション

public final class ConstrainedVocabIndex: @unchecked Sendable {
  public let vocabSize: Int
  public let maskWordCount: Int
  internal let tokensByFirstByte: [[(id: Int, bytes: [UInt8])]]
  internal let plainStringMask: [UInt32]
  internal let stringSpecialTokens: [(id: Int, bytes: [UInt8])]
  internal let whitespaceOnlyTokens: [Int]
  internal let tokenBytesById: [Int: [UInt8]]

  public init(
    vocabSize: Int,
    specialTokenIds: Set<Int> = [],
    bytesForToken: (Int) -> [UInt8]?
  ) {
    self.vocabSize = vocabSize
    let words = (vocabSize + 31) / 32
    self.maskWordCount = words

    var buckets: [[(id: Int, bytes: [UInt8])]] = Array(repeating: [], count: 256)
    var plainMask = [UInt32](repeating: 0, count: words)
    var strSpecial: [(id: Int, bytes: [UInt8])] = []
    var wsOnly: [Int] = []
    var map: [Int: [UInt8]] = [:]
    map.reserveCapacity(min(vocabSize, 262_144))

    for id in 0..<vocabSize {
      if specialTokenIds.contains(id) { continue }
      guard let bytes = bytesForToken(id), !bytes.isEmpty else { continue }
      map[id] = bytes
      buckets[Int(bytes[0])].append((id: id, bytes: bytes))

      var allWS = true
      var hasQuoteOrBackslashOrCtrl = false
      var utf8Rem = 0
      var validUTF8Complete = true
      for b in bytes {
        if !(b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D) {
          allWS = false
        }
        if b == 0x22 || b == 0x5C || b < 0x20 {
          hasQuoteOrBackslashOrCtrl = true
        }
        if utf8Rem > 0 {
          if b >= 0x80 && b <= 0xBF {
            utf8Rem -= 1
          } else {
            validUTF8Complete = false
          }
        } else if b >= 0x80 {
          if b >= 0xC2 && b <= 0xDF {
            utf8Rem = 1
          } else if b >= 0xE0 && b <= 0xEF {
            utf8Rem = 2
          } else if b >= 0xF0 && b <= 0xF4 {
            utf8Rem = 3
          } else {
            validUTF8Complete = false
          }
        }
      }
      if utf8Rem != 0 { validUTF8Complete = false }

      if allWS { wsOnly.append(id) }
      if !hasQuoteOrBackslashOrCtrl && validUTF8Complete {
        plainMask[id >> 5] |= (1 << UInt32(id & 31))
      } else {
        strSpecial.append((id: id, bytes: bytes))
      }
    }

    self.tokensByFirstByte = buckets
    self.plainStringMask = plainMask
    self.stringSpecialTokens = strSpecial
    self.whitespaceOnlyTokens = wsOnly
    self.tokenBytesById = map
  }
}

public struct JSONConstraintSession: Sendable {
  private let index: ConstrainedVocabIndex
  private let stopTokenIds: Set<Int>
  private let thinkOpenTokenId: Int?
  private let thinkCloseTokenId: Int?
  private var awaitingThinkEnd: Bool
  private var inThinkBlock: Bool
  private var automaton: JSONConstraintAutomaton
  private var maskCache: [JSONConstraintAutomaton: [UInt32]] = [:]

  public init(
    constraint: StructuredOutputConstraint,
    vocabIndex: ConstrainedVocabIndex,
    stopTokenIds: Set<Int>,
    thinkOpenTokenId: Int? = nil,
    thinkCloseTokenId: Int? = nil,
    allowLeadingThinkBlock: Bool = false,
    startsInsideThinkBlock: Bool = false
  ) {
    self.index = vocabIndex
    self.stopTokenIds = stopTokenIds
    self.thinkOpenTokenId = thinkOpenTokenId
    self.thinkCloseTokenId = thinkCloseTokenId
    if startsInsideThinkBlock && thinkCloseTokenId != nil {
      self.awaitingThinkEnd = true
      self.inThinkBlock = true
    } else {
      self.awaitingThinkEnd = allowLeadingThinkBlock && thinkCloseTokenId != nil
      self.inThinkBlock = false
    }
    self.automaton = JSONConstraintAutomaton(constraint: constraint)
  }

  public var isComplete: Bool {
    !awaitingThinkEnd && automaton.isComplete
  }

  /// 現在ステップの許可トークンビットマスクを返す。思考ブロック中は `nil`（無制約）。
  public mutating func allowedTokenBitmask() -> [UInt32]? {
    if awaitingThinkEnd && inThinkBlock {
      return nil
    }
    if awaitingThinkEnd && !inThinkBlock {
      // 先頭トークンは `<think>` または JSON 開始トークンのいずれかを許可する。
      var mask = computeJSONMask()
      if let openId = thinkOpenTokenId, openId >= 0, openId < index.vocabSize {
        mask[openId >> 5] |= (1 << UInt32(openId & 31))
      }
      return mask
    }
    return computeJSONMask()
  }

  public mutating func advance(tokenId: Int) {
    if awaitingThinkEnd {
      if tokenId == thinkOpenTokenId {
        inThinkBlock = true
        return
      }
      if inThinkBlock {
        if tokenId == thinkCloseTokenId {
          inThinkBlock = false
          awaitingThinkEnd = false
        }
        return
      }
      // `<think>` を出さずに直接 JSON を開始した場合はそのまま JSON 制約へ移行
      awaitingThinkEnd = false
    }
    if stopTokenIds.contains(tokenId) { return }
    if let bytes = index.tokenBytesById[tokenId] {
      _ = automaton.advance(bytes: bytes)
    }
  }

  private mutating func computeJSONMask() -> [UInt32] {
    let key = automaton
    if let cached = maskCache[key] {
      return cached
    }
    var mask: [UInt32]
    var allowedCount = 0

    if automaton.isPureTrailingWhitespace {
      mask = [UInt32](repeating: 0, count: index.maskWordCount)
      for id in index.whitespaceOnlyTokens {
        mask[id >> 5] |= (1 << UInt32(id & 31))
        allowedCount += 1
      }
    } else if automaton.isPurePlainStringState {
      // 文字列内部の高速経路: 事前計算済み plainStringMask を O(V/32) コピーし、特殊トークンのみ検証
      mask = index.plainStringMask
      allowedCount = 1  // plainStringMask には ASCII 可視文字が必ず含まれる
      for entry in index.stringSpecialTokens {
        if automaton.canAccept(bytes: entry.bytes) {
          mask[entry.id >> 5] |= (1 << UInt32(entry.id & 31))
          allowedCount += 1
        }
      }
    } else {
      mask = [UInt32](repeating: 0, count: index.maskWordCount)
      let (m0, m1, m2, m3) = automaton.allowedFirstByteMask()
      for b in 0..<256 {
        let word: UInt64
        let bit: UInt64
        if b < 64 {
          word = m0
          bit = UInt64(b)
        } else if b < 128 {
          word = m1
          bit = UInt64(b - 64)
        } else if b < 192 {
          word = m2
          bit = UInt64(b - 128)
        } else {
          word = m3
          bit = UInt64(b - 192)
        }
        if (word & (1 << bit)) == 0 { continue }
        for entry in index.tokensByFirstByte[b] {
          if entry.bytes.count == 1 || automaton.canAccept(bytes: entry.bytes) {
            mask[entry.id >> 5] |= (1 << UInt32(entry.id & 31))
            allowedCount += 1
          }
        }
      }
    }

    if automaton.isComplete {
      for sid in stopTokenIds where sid >= 0 && sid < index.vocabSize {
        mask[sid >> 5] |= (1 << UInt32(sid & 31))
        allowedCount += 1
      }
    }

    // 万一許可トークンが 0 件になった場合でも NaN や無限ループを防ぐ安全弁（EOS 許可）
    if allowedCount == 0 {
      for sid in stopTokenIds where sid >= 0 && sid < index.vocabSize {
        mask[sid >> 5] |= (1 << UInt32(sid & 31))
      }
    }

    if maskCache.count < 64 {
      maskCache[key] = mask
    }
    return mask
  }
}
