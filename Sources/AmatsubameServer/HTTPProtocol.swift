import Foundation

public struct HTTPRequest: Sendable, Equatable {
  public let method: String
  public let path: String
  public let headers: [String: String]
  public let body: Data

  public init(
    method: String,
    path: String,
    headers: [String: String] = [:],
    body: Data = Data()
  ) {
    self.method = method
    self.path = path
    self.headers = headers
    self.body = body
  }

  public var pathWithoutQuery: String {
    if let qIdx = path.firstIndex(of: "?") {
      return String(path[..<qIdx])
    }
    return path
  }
}

public struct HTTPResponse: Sendable, Equatable {
  public let statusCode: Int
  public let statusText: String
  public let headers: [(String, String)]
  public let body: Data

  public init(
    statusCode: Int,
    statusText: String,
    headers: [(String, String)] = [],
    body: Data = Data()
  ) {
    self.statusCode = statusCode
    self.statusText = statusText
    self.headers = headers
    self.body = body
  }

  public static func == (lhs: HTTPResponse, rhs: HTTPResponse) -> Bool {
    lhs.statusCode == rhs.statusCode
      && lhs.statusText == rhs.statusText
      && lhs.body == rhs.body
      && lhs.headers.count == rhs.headers.count
      && zip(lhs.headers, rhs.headers).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
  }

  public func serialize() -> Data {
    var head = "HTTP/1.1 \(statusCode) \(statusText)\r\n"
    var hasContentLength = false
    for (k, v) in headers {
      if k.lowercased() == "content-length" { hasContentLength = true }
      head += "\(k): \(v)\r\n"
    }
    if !hasContentLength {
      head += "Content-Length: \(body.count)\r\n"
    }
    head += "Connection: close\r\n\r\n"
    var out = Data(head.utf8)
    out.append(body)
    return out
  }
}

// 最小 HTTP/1.1 リクエストパーサ（外部依存ゼロ・最大サイズ制限付き）。
public enum HTTPParser {
  public static let maxHeaderBytes = 64 * 1024
  public static let maxBodyBytes = 16 * 1024 * 1024

  public enum ParseResult: Equatable {
    case incomplete
    case complete(HTTPRequest)
    case malformed(String)
  }

  public static func parse(_ buffer: Data) -> ParseResult {
    let separator = Data("\r\n\r\n".utf8)
    guard let headerEndRange = buffer.range(of: separator) else {
      if buffer.count > maxHeaderBytes {
        return .malformed("HTTP headers exceed maximum allowed size.")
      }
      return .incomplete
    }

    let headerData = buffer[..<headerEndRange.lowerBound]
    guard let headerText = String(data: headerData, encoding: .utf8) else {
      return .malformed("HTTP headers are not valid UTF-8.")
    }
    let lines = headerText.components(separatedBy: "\r\n")
    guard let requestLine = lines.first else {
      return .malformed("Empty HTTP request line.")
    }
    let parts = requestLine.split(separator: " ")
    guard parts.count >= 2 else {
      return .malformed("Malformed HTTP request line.")
    }
    let method = String(parts[0]).uppercased()
    let path = String(parts[1])

    var headers: [String: String] = [:]
    for line in lines.dropFirst() {
      guard let colon = line.firstIndex(of: ":") else { continue }
      let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
      let val = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
      headers[key] = val
    }

    let contentLength: Int
    if let rawLen = headers["content-length"] {
      guard let parsed = Int(rawLen), parsed >= 0, parsed <= maxBodyBytes else {
        return .malformed("Invalid or excessive Content-Length header.")
      }
      contentLength = parsed
    } else {
      contentLength = 0
    }

    let bodyStart = headerEndRange.upperBound
    let availableBody = buffer.count - bodyStart
    if availableBody < contentLength {
      return .incomplete
    }

    let body =
      contentLength > 0
      ? Data(buffer[bodyStart..<(bodyStart + contentLength)])
      : Data()
    return .complete(HTTPRequest(method: method, path: path, headers: headers, body: body))
  }
}

public enum SSEFormatter {
  public static let responseHeader: Data = {
    let lines = [
      "HTTP/1.1 200 OK",
      "Content-Type: text/event-stream; charset=utf-8",
      "Cache-Control: no-cache",
      "Connection: close",
      "Access-Control-Allow-Origin: *",
      "Access-Control-Allow-Headers: Content-Type, Authorization",
      "Access-Control-Allow-Methods: GET, POST, OPTIONS",
      "",
      "",
    ]
    return Data(lines.joined(separator: "\r\n").utf8)
  }()

  public static let doneFrame = Data("data: [DONE]\n\n".utf8)

  public static func formatChunk(_ chunk: ChatCompletionChunk) throws -> Data {
    let encoder = JSONEncoder()
    let json = try encoder.encode(chunk)
    var frame = Data("data: ".utf8)
    frame.append(json)
    frame.append(Data("\n\n".utf8))
    return frame
  }
}

// OpenAI 互換 API ルーター（HTTP 層とソケット層を分離してユニットテスト容易性を確保）。
public struct OpenAIRouter: Sendable {
  public let engine: any ChatInferenceBackend

  public init(engine: any ChatInferenceBackend) {
    self.engine = engine
  }

  // ストリームの場合は writeChunk へ逐次書き出し、非ストリームは一括 HTTPResponse を書き出す。
  // writeChunk が false を返した場合はクライアント切断として即座に生成を停止する。
  public func handle(
    request: HTTPRequest,
    writeChunk: (Data) -> Bool
  ) {
    let path = request.pathWithoutQuery
    if request.method == "OPTIONS" {
      let resp = HTTPResponse(
        statusCode: 204,
        statusText: "No Content",
        headers: corsHeaders()
      )
      _ = writeChunk(resp.serialize())
      return
    }

    switch path {
    case "/", "/index.html":
      guard request.method == "GET" else {
        _ = writeChunk(
          errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: "Use GET.")
            .serialize()
        )
        return
      }
      var headers = corsHeaders()
      headers.append(("Content-Type", "text/html; charset=utf-8"))
      headers.append(("Cache-Control", "no-cache"))
      let resp = HTTPResponse(
        statusCode: 200,
        statusText: "OK",
        headers: headers,
        body: WebUI.indexHTMLData
      )
      _ = writeChunk(resp.serialize())

    case "/api/metrics":
      guard request.method == "GET" else {
        _ = writeChunk(
          errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: "Use GET.")
            .serialize()
        )
        return
      }
      let snapshot = engine.metricsSnapshot()
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: snapshot).serialize()
      )

    case "/api/harness/dsh-config":
      guard request.method == "GET" else {
        _ = writeChunk(
          errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: "Use GET.")
            .serialize()
        )
        return
      }
      let (reqHost, reqPort) = parseHostHeader(request.headers["host"])
      let cfg = DeepSeekHarnessConfig.generate(
        host: reqHost,
        port: reqPort,
        modelId: engine.modelId
      )
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: cfg).serialize())

    case "/health":
      guard request.method == "GET" else {
        _ = writeChunk(
          errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: "Use GET.")
            .serialize()
        )
        return
      }
      let body = HealthResponse(
        status: "ok",
        model: engine.modelId,
        backend: engine.backendDescription
      )
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: body).serialize())

    case "/v1/models":
      guard request.method == "GET" else {
        _ = writeChunk(
          errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: "Use GET.")
            .serialize()
        )
        return
      }
      let list = ModelListResponse(data: [ModelCard(id: engine.modelId)])
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: list).serialize())

    case "/v1/chat/completions":
      guard request.method == "POST" else {
        _ = writeChunk(
          errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: "Use POST.")
            .serialize()
        )
        return
      }
      handleChatCompletions(request: request, writeChunk: writeChunk)

    default:
      _ = writeChunk(
        errorResponse(
          statusCode: 404,
          statusText: "Not Found",
          message: "Unknown endpoint '\(path)'."
        ).serialize()
      )
    }
  }

  private func handleChatCompletions(
    request: HTTPRequest,
    writeChunk: (Data) -> Bool
  ) {
    let chatReq: ChatCompletionRequest
    do {
      chatReq = try JSONDecoder().decode(ChatCompletionRequest.self, from: request.body)
    } catch {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "Invalid JSON body: \(error)"
        ).serialize()
      )
      return
    }

    guard !chatReq.messages.isEmpty else {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "Field 'messages' must contain at least one message."
        ).serialize()
      )
      return
    }

    let rawUUID = UUID().uuidString.replacingOccurrences(of: "-", with: "")
    let completionId = "chatcmpl-\(rawUUID.prefix(24))"
    let created = Int(Date().timeIntervalSince1970)
    let modelName = chatReq.model ?? engine.modelId
    let streaming = chatReq.stream ?? false

    if streaming {
      guard writeChunk(SSEFormatter.responseHeader) else { return }

      let roleChunk = ChatCompletionChunk(
        id: completionId,
        created: created,
        model: modelName,
        choices: [ChatCompletionChunkChoice(delta: ChatCompletionDelta(role: "assistant"))]
      )
      if let frame = try? SSEFormatter.formatChunk(roleChunk) {
        guard writeChunk(frame) else { return }
      }

      do {
        let summary = try engine.streamChatCompletion(request: chatReq) { event in
          let delta = ChatCompletionDelta(
            content: event.contentDelta,
            reasoningContent: event.reasoningDelta,
            toolCalls: event.toolCallDelta.map { [$0] }
          )
          let chunk = ChatCompletionChunk(
            id: completionId,
            created: created,
            model: modelName,
            choices: [ChatCompletionChunkChoice(delta: delta)]
          )
          let frame = try SSEFormatter.formatChunk(chunk)
          return writeChunk(frame)
        }

        if summary.finishReason != "cancelled" {
          let finalChunk = ChatCompletionChunk(
            id: completionId,
            created: created,
            model: modelName,
            choices: [
              ChatCompletionChunkChoice(
                delta: ChatCompletionDelta(),
                finishReason: summary.finishReason
              )
            ],
            usage: TokenUsage(
              promptTokens: summary.promptTokens,
              completionTokens: summary.completionTokens
            )
          )
          if let frame = try? SSEFormatter.formatChunk(finalChunk) {
            _ = writeChunk(frame)
          }
          _ = writeChunk(SSEFormatter.doneFrame)
        }
      } catch {
        // SSE ヘッダ送信後のエラーはストリーム終端として安全に閉じる。
        _ = writeChunk(SSEFormatter.doneFrame)
      }
      return
    }

    do {
      let summary = try engine.streamChatCompletion(request: chatReq) { _ in true }
      let resp = ChatCompletionResponse(
        id: completionId,
        created: created,
        model: modelName,
        choices: [
          ChatCompletionChoice(
            message: OpenAIChatMessage(
              role: "assistant",
              content: summary.fullContent,
              reasoningContent: summary.fullReasoning,
              toolCalls: summary.toolCalls.isEmpty ? nil : summary.toolCalls
            ),
            finishReason: summary.finishReason
          )
        ],
        usage: TokenUsage(
          promptTokens: summary.promptTokens,
          completionTokens: summary.completionTokens
        )
      )
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: resp).serialize())
    } catch {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "\(error)"
        ).serialize()
      )
    }
  }

  private func parseHostHeader(_ header: String?) -> (host: String, port: UInt16) {
    guard let header, !header.isEmpty else {
      return ("127.0.0.1", 8080)
    }
    let parts = header.split(separator: ":", maxSplits: 1)
    let h = String(parts[0])
    if parts.count == 2, let p = UInt16(parts[1]) {
      return (h.isEmpty ? "127.0.0.1" : h, p)
    }
    return (h.isEmpty ? "127.0.0.1" : h, 8080)
  }

  private func corsHeaders() -> [(String, String)] {
    [
      ("Access-Control-Allow-Origin", "*"),
      ("Access-Control-Allow-Headers", "Content-Type, Authorization"),
      ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
    ]
  }

  private func jsonResponse<T: Encodable>(
    statusCode: Int,
    statusText: String,
    payload: T
  ) -> HTTPResponse {
    let data = (try? JSONEncoder().encode(payload)) ?? Data("{}".utf8)
    var headers = [("Content-Type", "application/json; charset=utf-8")]
    headers.append(contentsOf: corsHeaders())
    return HTTPResponse(
      statusCode: statusCode,
      statusText: statusText,
      headers: headers,
      body: data
    )
  }

  private func errorResponse(
    statusCode: Int,
    statusText: String,
    message: String
  ) -> HTTPResponse {
    let payload = OpenAIErrorResponse(message: message)
    return jsonResponse(statusCode: statusCode, statusText: statusText, payload: payload)
  }
}
