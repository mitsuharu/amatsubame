import AmatsubameCore
import AmatsubameModel
import Foundation
import Testing

@Suite("Phase 17-3: Structured Outputs (JSON / JSON Schema Grammar & Constrained Vocab)")
struct JSONSchemaGrammarTests {
  private func isAccepted(_ constraint: StructuredOutputConstraint, text: String) -> Bool {
    var auto = JSONConstraintAutomaton(constraint: constraint)
    guard auto.advance(bytes: Array(text.utf8)) else { return false }
    return auto.isComplete
  }

  private func canPrefix(_ constraint: StructuredOutputConstraint, text: String) -> Bool {
    var auto = JSONConstraintAutomaton(constraint: constraint)
    return auto.advance(bytes: Array(text.utf8))
  }

  @Test("json_object 制約が RFC 8259 準拠のネスト JSON・日本語・エスケープ・数値を受理し不正文を拒否する")
  func jsonObjectRFC8259Validation() {
    let validCases = [
      "{}",
      "  { \"a\" : 1 , \"b\" : [true, false, null, -0, 3.14e-2, \"東京\\n\\u3042\\\"\\\\\"] } \n",
      "{\"nested\":{\"arr\":[{\"k\":\"emoji 🚀\"},[]]}}",
    ]
    for sample in validCases {
      #expect(isAccepted(.jsonObject, text: sample), "Expected valid JSON: \(sample)")
    }

    let invalidCases = [
      "[]",  // json_object はルートオブジェクトを要求
      "\"hello\"",
      "{a:1}",  // クォートなしキー
      "{\"a\":1,}",  // 末尾カンマ
      "{\"a\":01}",  // 先頭ゼロ数値
      "{\"a\":1.}",  // 小数点直後で終了
      "{\"a\":\"line1\nline2\"}",  // 生改行制御文字
      "{\"a\":\"\\u123G\"}",  // 不正 16 進エスケープ
      "{\"a\":1",  // 未閉鎖
      "{} extra",  // 後続ゴミ
    ]
    for sample in invalidCases {
      #expect(!isAccepted(.jsonObject, text: sample), "Expected invalid JSON: \(sample)")
    }

    // プレフィックスとしては受理するが完了していない状態
    #expect(canPrefix(.jsonObject, text: "{\"key\":\"val"))
    #expect(!isAccepted(.jsonObject, text: "{\"key\":\"val"))
  }

  @Test("json_schema の厳密オブジェクト（properties / required / additionalProperties: false）を強制する")
  func jsonSchemaStrictObject() throws {
    let schemaJSON = """
      {
        "type": "object",
        "properties": {
          "city": { "type": "string" },
          "temp": { "type": "integer" },
          "rain": { "type": "boolean" }
        },
        "required": ["city", "temp"],
        "additionalProperties": false
      }
      """
    let node = try JSONSchemaCompiler.compile(jsonData: Data(schemaJSON.utf8))
    let c = StructuredOutputConstraint.jsonSchema(node)

    #expect(isAccepted(c, text: "{\"city\":\"Tokyo\",\"temp\":22}"))
    #expect(isAccepted(c, text: "{\"temp\":-5,\"city\":\"Sapporo\",\"rain\":false}"))

    // required 不足
    #expect(!isAccepted(c, text: "{\"city\":\"Tokyo\"}"))
    // 未知キー（additionalProperties: false）
    #expect(!isAccepted(c, text: "{\"city\":\"Tokyo\",\"temp\":22,\"extra\":1}"))
    // 重複キー禁止
    #expect(!isAccepted(c, text: "{\"city\":\"Tokyo\",\"city\":\"Osaka\",\"temp\":22}"))
    // integer に小数点は禁止
    #expect(!isAccepted(c, text: "{\"city\":\"Tokyo\",\"temp\":22.5}"))
    // 全キー消費後のカンマ禁止
    #expect(!canPrefix(c, text: "{\"city\":\"Tokyo\",\"temp\":22,\"rain\":true,"))
  }

  @Test("json_schema の enum・const・anyOf・union type・$defs/$ref・array minItems/maxItems が動作する")
  func jsonSchemaAdvancedFeatures() throws {
    let schemaJSON = """
      {
        "$defs": {
          "tag": {
            "type": "object",
            "properties": {
              "kind": { "const": "v1" },
              "level": { "enum": ["low", "high"] }
            },
            "required": ["kind", "level"],
            "additionalProperties": false
          }
        },
        "type": "object",
        "properties": {
          "note": { "type": ["string", "null"] },
          "score": { "anyOf": [ { "type": "integer" }, { "type": "null" } ] },
          "tags": {
            "type": "array",
            "items": { "$ref": "#/$defs/tag" },
            "minItems": 1,
            "maxItems": 2
          }
        },
        "required": ["note", "score", "tags"],
        "additionalProperties": false
      }
      """
    let node = try JSONSchemaCompiler.compile(jsonData: Data(schemaJSON.utf8))
    let c = StructuredOutputConstraint.jsonSchema(node)

    #expect(
      isAccepted(
        c,
        text:
          "{\"note\":null,\"score\":10,\"tags\":[{\"kind\":\"v1\",\"level\":\"high\"}]}"
      )
    )
    #expect(
      isAccepted(
        c,
        text:
          "{\"note\":\"ok\",\"score\":null,\"tags\":[{\"kind\":\"v1\",\"level\":\"low\"},{\"kind\":\"v1\",\"level\":\"high\"}]}"
      )
    )
    // minItems: 1 違反
    #expect(!isAccepted(c, text: "{\"note\":null,\"score\":1,\"tags\":[]}"))
    // maxItems: 2 違反
    #expect(
      !isAccepted(
        c,
        text:
          "{\"note\":null,\"score\":1,\"tags\":[{\"kind\":\"v1\",\"level\":\"low\"},{\"kind\":\"v1\",\"level\":\"low\"},{\"kind\":\"v1\",\"level\":\"low\"}]}"
      )
    )
    // const 違反
    #expect(
      !isAccepted(
        c,
        text: "{\"note\":null,\"score\":1,\"tags\":[{\"kind\":\"v2\",\"level\":\"low\"}]}"
      )
    )
    // enum 違反
    #expect(
      !isAccepted(
        c,
        text: "{\"note\":null,\"score\":1,\"tags\":[{\"kind\":\"v1\",\"level\":\"medium\"}]}"
      )
    )
  }

  @Test("未定義 $ref などの不正スキーマはコンパイル時に明確なエラーを返す")
  func invalidSchemaThrows() {
    let badRef = """
      { "type": "object", "properties": { "x": { "$ref": "#/$defs/missing" } } }
      """
    #expect(throws: Error.self) {
      _ = try JSONSchemaCompiler.compile(jsonData: Data(badRef.utf8))
    }
    let badType = """
      { "type": "date" }
      """
    #expect(throws: Error.self) {
      _ = try JSONSchemaCompiler.compile(jsonData: Data(badType.utf8))
    }
  }

  @Test("ConstrainedVocabIndex と JSONConstraintSession が <think> 後に厳密な JSON を 20 シード全件生成する")
  func sessionWithThinkAndRandomLogitsProducesValidJSON() throws {
    // 1 バイト ASCII + 複数バイト結合トークン + 日本語 + 特殊トークンを含むテスト語彙を構築
    var table: [Int: [UInt8]] = [:]
    var id = 0
    for b in UInt8(0x20)...UInt8(0x7E) {
      table[id] = [b]
      id += 1
    }
    table[id] = [0x0A]
    id += 1
    let multiTokens = [
      "\"name\":",
      "\"count\":",
      "\"東京\"",
      "true",
      "false",
      "null",
      "\n\n",
      "}, ",
    ]
    for tok in multiTokens {
      table[id] = Array(tok.utf8)
      id += 1
    }
    let eosId = id
    let thinkOpenId = id + 1
    let thinkCloseId = id + 2
    let vocabSize = id + 3

    let vocabIndex = ConstrainedVocabIndex(
      vocabSize: vocabSize,
      specialTokenIds: [eosId, thinkOpenId, thinkCloseId],
      bytesForToken: { table[$0] }
    )

    let schemaJSON = """
      {
        "type": "object",
        "properties": {
          "name": { "type": "string" },
          "count": { "type": "integer" }
        },
        "required": ["name", "count"],
        "additionalProperties": false
      }
      """
    let node = try JSONSchemaCompiler.compile(jsonData: Data(schemaJSON.utf8))

    // 1. startsInsideThinkBlock = true: </think> までは無制約 (nil)、直後から JSON 制約が有効
    var thinkSession = JSONConstraintSession(
      constraint: .jsonSchema(node),
      vocabIndex: vocabIndex,
      stopTokenIds: [eosId],
      thinkOpenTokenId: thinkOpenId,
      thinkCloseTokenId: thinkCloseId,
      startsInsideThinkBlock: true
    )
    let preMask1 = thinkSession.allowedTokenBitmask()
    #expect(preMask1 == nil)
    thinkSession.advance(tokenId: 0)  // 思考中の任意トークン
    let preMask2 = thinkSession.allowedTokenBitmask()
    #expect(preMask2 == nil)
    thinkSession.advance(tokenId: thinkCloseId)
    let rawFirstMask = thinkSession.allowedTokenBitmask()
    let firstJSONMask = try #require(rawFirstMask)
    // EOS は未完了なので不許可
    #expect((firstJSONMask[eosId >> 5] & (1 << UInt32(eosId & 31))) == 0)

    // 2. ランダム選択を 20 シード回しても全件が有効な JSON & スキーマ適合になる
    for seed in 1...20 {
      var rng = SeededGenerator(seed: UInt64(seed * 997))
      var session = JSONConstraintSession(
        constraint: .jsonSchema(node),
        vocabIndex: vocabIndex,
        stopTokenIds: [eosId]
      )
      var outputBytes: [UInt8] = []
      var finished = false
      for step in 0..<256 {
        let rawMask = session.allowedTokenBitmask()
        let mask = try #require(rawMask)
        var allowed: [Int] = []
        for tid in 0..<vocabSize {
          if (mask[tid >> 5] & (1 << UInt32(tid & 31))) != 0 {
            allowed.append(tid)
          }
        }
        #expect(!allowed.isEmpty)
        // 完了可能なら優先的に EOS を選び、文字列長が長引き過ぎないよう重み付け
        let picked: Int
        if allowed.contains(eosId) {
          picked = eosId
        } else if step > 12,
          let closeQuote = allowed.first(where: { table[$0] == [0x22] })
        {
          picked = closeQuote
        } else {
          picked = allowed[Int(rng.next() % UInt64(allowed.count))]
        }
        session.advance(tokenId: picked)
        if picked == eosId {
          finished = true
          break
        }
        if let bytes = table[picked] {
          outputBytes.append(contentsOf: bytes)
        }
      }
      #expect(finished, "Seed \(seed) should reach valid JSON completion")
      let text = try #require(String(bytes: outputBytes, encoding: .utf8))
      let parsed = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]
      let dict = try #require(parsed)
      #expect(dict["name"] is String)
      #expect(dict["count"] is NSNumber)
      #expect(dict.keys.count == 2)
    }
  }
}
