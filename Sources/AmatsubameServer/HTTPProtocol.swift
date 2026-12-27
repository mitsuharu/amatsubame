import AmatsubameCore

// 最小 HTTP/1.1 リクエストパーサ（外部依存ゼロ・Keep-Alive パイプライン対応・最大サイズ制限付き）。

// OpenAI 互換 API + Studio モデル管理 API ルーター（HTTP 層とソケット層を分離してユニットテスト容易性を確保）。
import Foundation

public struct HTTPRequest: Sendable, Equatable {
  public let method: String
  public let path: String
  public let httpVersion: String
  public let headers: [String: String]
  public let body: Data

  public init(
    method: String,
    path: String,
    httpVersion: String = "HTTP/1.1",
    headers: [String: String] = [:],
    body: Data = Data()
  ) {
    self.method = method
    self.path = path
    self.httpVersion = httpVersion
    self.headers = headers
    self.body = body
  }

  // RFC 9112 §9.3: HTTP/1.1 は既定で Keep-Alive（Connection: close 指定時のみ切断）、
  // HTTP/1.0 は Connection: keep-alive 明示時のみ接続を維持する。
  public var wantsKeepAlive: Bool {
    let conn = headers["connection"]?.lowercased() ?? ""
    if conn.contains("close") {
      return false
    }
    if httpVersion == "HTTP/1.0" {
      return conn.contains("keep-alive")
    }
    return true
  }

  public var pathWithoutQuery: String {
    if let qIdx = path.firstIndex(of: "?") {
      return String(path[..<qIdx])
    }
    return path
  }

  public var queryParameters: [String: String] {
    guard let qIdx = path.firstIndex(of: "?") else { return [:] }
    let query = path[path.index(after: qIdx)...]
    var params: [String: String] = [:]
    for pair in query.split(separator: "&") {
      let kv = pair.split(separator: "=", maxSplits: 1)
      let rawKey = String(kv[0]).replacingOccurrences(of: "+", with: " ")
      let key = rawKey.removingPercentEncoding ?? rawKey
      if kv.count == 2 {
        let rawVal = String(kv[1]).replacingOccurrences(of: "+", with: " ")
        params[key] = rawVal.removingPercentEncoding ?? rawVal
      } else {
        params[key] = ""
      }
    }
    return params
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

  public func serialize(
    keepAlive: Bool = false,
    keepAliveTimeoutSeconds: Int = 15,
    keepAliveMaxRequests: Int = 100
  ) -> Data {
    var head = "HTTP/1.1 \(statusCode) \(statusText)\r\n"
    var hasContentLength = false
    for (k, v) in headers {
      if k.lowercased() == "content-length" { hasContentLength = true }
      head += "\(k): \(v)\r\n"
    }
    if !hasContentLength {
      head += "Content-Length: \(body.count)\r\n"
    }
    if keepAlive {
      head += "Connection: keep-alive\r\n"
      head += "Keep-Alive: timeout=\(keepAliveTimeoutSeconds), max=\(keepAliveMaxRequests)\r\n\r\n"
    } else {
      head += "Connection: close\r\n\r\n"
    }
    var out = Data(head.utf8)
    out.append(body)
    return out
  }
}
public enum HTTPParser {
  public static let maxHeaderBytes = 64 * 1024
  public static let maxBodyBytes = 16 * 1024 * 1024

  public enum ParseResult: Equatable {
    case incomplete
    case complete(HTTPRequest)
    case malformed(String)
  }

  public enum ParseIncrementalResult: Equatable {
    case incomplete
    case complete(HTTPRequest, consumedBytes: Int)
    case malformed(String)
  }

  public static func parse(_ buffer: Data) -> ParseResult {
    switch parseIncremental(buffer) {
    case .incomplete:
      return .incomplete
    case .complete(let req, _):
      return .complete(req)
    case .malformed(let reason):
      return .malformed(reason)
    }
  }

  public static func parseIncremental(_ buffer: Data) -> ParseIncrementalResult {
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
    let httpVersion = parts.count >= 3 ? String(parts[2]).uppercased() : "HTTP/1.1"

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

    let bodyEnd = bodyStart + contentLength
    let body =
      contentLength > 0
      ? Data(buffer[bodyStart..<bodyEnd])
      : Data()
    let consumed = bodyEnd - buffer.startIndex
    return .complete(
      HTTPRequest(
        method: method,
        path: path,
        httpVersion: httpVersion,
        headers: headers,
        body: body
      ),
      consumedBytes: consumed
    )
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

  // OpenAI Responses API 準拠のイベント名付き SSE フレーム（event: <type>\ndata: <json>\n\n）。
  public static func formatNamedEvent<T: Encodable>(event: String, payload: T) throws -> Data {
    let encoder = JSONEncoder()
    if #available(macOS 10.15, *) {
      encoder.outputFormatting = [.withoutEscapingSlashes]
    }
    let json = try encoder.encode(payload)
    var frame = Data("event: \(event)\ndata: ".utf8)
    frame.append(json)
    frame.append(Data("\n\n".utf8))
    return frame
  }
}
private struct CancelDownloadRequest: Decodable {
  let id: String
}
private struct RunUpdateRequest: Decodable {
  let channel: String?
  let targetRef: String?

  enum CodingKeys: String, CodingKey {
    case channel
    case targetRef = "target_ref"
  }
}
internal struct UpdateSessionMetadataRequest: Decodable {
  let title: String?
  let pinned: Bool?
}
internal struct DeleteSessionResponse: Encodable {
  let deleted: Bool
  let id: String
}
public struct OpenAIRouter: Sendable {
  public let engine: any ChatInferenceBackend
  public let sessionManager: ModelSessionManager?
  public let monitorRecorder: MonitorHistoryRecorder
  public let telemetryCollector: SystemTelemetryCollector
  public let updateManager: AppUpdateManager
  public let sessionStore: ChatSessionStore
  public let responsesStore: ResponsesStore
  public let apiDebugLogs: APIDebugLogStore
  public let ragStore: LocalRAGStore

  public init(
    engine: any ChatInferenceBackend,
    monitorRecorder: MonitorHistoryRecorder = MonitorHistoryRecorder(),
    telemetryCollector: SystemTelemetryCollector = .shared,
    updateManager: AppUpdateManager = .shared,
    sessionStore: ChatSessionStore = ChatSessionStore(),
    responsesStore: ResponsesStore = ResponsesStore(),
    apiDebugLogs: APIDebugLogStore = APIDebugLogStore(),
    ragStore: LocalRAGStore? = nil
  ) {
    self.engine = engine
    let mgr = engine as? ModelSessionManager
    self.sessionManager = mgr
    self.monitorRecorder = monitorRecorder
    self.telemetryCollector = telemetryCollector
    self.updateManager = updateManager
    self.sessionStore = sessionStore
    self.responsesStore = responsesStore
    self.apiDebugLogs = apiDebugLogs
    if let ragStore {
      self.ragStore = ragStore
    } else if let mgr {
      self.ragStore = LocalRAGStore(settings: mgr.settingsStore.current().rag)
    } else {
      self.ragStore = LocalRAGStore()
    }
  }

  public init(
    sessionManager: ModelSessionManager,
    monitorRecorder: MonitorHistoryRecorder = MonitorHistoryRecorder(),
    telemetryCollector: SystemTelemetryCollector = .shared,
    updateManager: AppUpdateManager = .shared,
    sessionStore: ChatSessionStore = ChatSessionStore(),
    responsesStore: ResponsesStore = ResponsesStore(),
    apiDebugLogs: APIDebugLogStore = APIDebugLogStore(),
    ragStore: LocalRAGStore? = nil
  ) {
    self.engine = sessionManager
    self.sessionManager = sessionManager
    self.monitorRecorder = monitorRecorder
    self.telemetryCollector = telemetryCollector
    self.updateManager = updateManager
    self.sessionStore = sessionStore
    self.responsesStore = responsesStore
    self.apiDebugLogs = apiDebugLogs
    self.ragStore = ragStore ?? LocalRAGStore(settings: sessionManager.settingsStore.current().rag)
  }

  // ストリームの場合は writeChunk へ逐次書き出し、非ストリームは一括 HTTPResponse を書き出す。
  // writeChunk が false を返した場合はクライアント切断として即座に生成を停止する。
  public func handle(
    request: HTTPRequest,
    cancellationToken: InferenceCancellationToken? = nil,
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
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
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

    case "/icon.png", "/favicon.ico":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      var headers = corsHeaders()
      headers.append(("Content-Type", "image/png"))
      headers.append(("Cache-Control", "public, max-age=86400"))
      let resp = HTTPResponse(
        statusCode: 200,
        statusText: "OK",
        headers: headers,
        body: AppIconData.pngData
      )
      _ = writeChunk(resp.serialize())

    case "/manifest.json":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      var headers = corsHeaders()
      headers.append(("Content-Type", "application/manifest+json; charset=utf-8"))
      headers.append(("Cache-Control", "public, max-age=3600"))
      let resp = HTTPResponse(
        statusCode: 200,
        statusText: "OK",
        headers: headers,
        body: DesktopWindowLauncher.webAppManifestData
      )
      _ = writeChunk(resp.serialize())

    case "/api/metrics":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let snapshot = engine.metricsSnapshot()
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: snapshot).serialize()
      )

    case "/api/debug/requests":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: apiDebugLogs.list()).serialize()
      )

    case "/api/debug/requests/clear":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      apiDebugLogs.clear()
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: apiDebugLogs.list()).serialize()
      )

    case "/api/monitor":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let metrics = engine.metricsSnapshot()
      let hardware = telemetryCollector.sample()
      let dashboard = monitorRecorder.record(metrics: metrics, hardware: hardware)
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: dashboard).serialize()
      )

    case "/api/monitor/clear":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      monitorRecorder.clear()
      let metrics = engine.metricsSnapshot()
      let hardware = telemetryCollector.sample()
      let dashboard = monitorRecorder.record(metrics: metrics, hardware: hardware)
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: dashboard).serialize()
      )

    case "/api/monitor/report":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let params = request.queryParameters
      let format = (params["format"] ?? "markdown").lowercased()
      let asDownload = params["download"] != "0"
      let metrics = engine.metricsSnapshot()
      let hardware = telemetryCollector.sample()
      let dashboard = monitorRecorder.record(metrics: metrics, hardware: hardware)
      let cfgPath =
        sessionManager?.settingsStore.configURL.path ?? AppSettings.defaultConfigURL().path
      let savedChannel = sessionManager?.settingsStore.current().updateChannel ?? .stable
      let about = updateManager.aboutInfo(configPath: cfgPath, updateChannel: savedChannel)
      let bundle = DiagnosticReportBuilder.build(
        dashboard: dashboard,
        about: about,
        sessionState: sessionManager?.sessionState()
      )
      if format == "json" {
        let encoder = JSONEncoder()
        if #available(macOS 10.15, *) {
          encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        } else {
          encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        }
        let data = (try? encoder.encode(bundle)) ?? Data("{}".utf8)
        var headers = [("Content-Type", "application/json; charset=utf-8")]
        if asDownload {
          let filename = DiagnosticReportBuilder.reportFilename(
            format: "json", epochSec: bundle.generatedAtEpochSec)
          headers.append(("Content-Disposition", "attachment; filename=\"\(filename)\""))
        }
        headers.append(contentsOf: corsHeaders())
        let resp = HTTPResponse(statusCode: 200, statusText: "OK", headers: headers, body: data)
        _ = writeChunk(resp.serialize())
      } else {
        let md = DiagnosticReportBuilder.renderMarkdown(bundle)
        var headers = [("Content-Type", "text/markdown; charset=utf-8")]
        if asDownload {
          let filename = DiagnosticReportBuilder.reportFilename(
            format: "markdown", epochSec: bundle.generatedAtEpochSec)
          headers.append(("Content-Disposition", "attachment; filename=\"\(filename)\""))
        }
        headers.append(contentsOf: corsHeaders())
        let resp = HTTPResponse(
          statusCode: 200, statusText: "OK", headers: headers, body: Data(md.utf8))
        _ = writeChunk(resp.serialize())
      }

    case "/api/status":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      if let manager = sessionManager {
        let state = manager.sessionState()
        _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: state).serialize())
      } else {
        let (h, p) = parseHostHeader(request.headers["host"])
        let state = ModelSessionState(
          status: engine.modelId.isEmpty ? "idle" : "ready",
          loadedModelId: engine.modelId.isEmpty ? nil : engine.modelId,
          loadedModelPath: nil,
          backend: engine.backendDescription,
          supportsVision: engine.supportsVision,
          loadingMessage: nil,
          lastError: nil,
          activeSettings: EngineLoadSettings(),
          serverHost: h,
          serverPort: p,
          lanAddresses: ModelSessionManager.discoverLANIPv4Addresses()
        )
        _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: state).serialize())
      }

    case "/api/settings":
      guard let manager = sessionManager else {
        _ = writeChunk(
          errorResponse(
            statusCode: 501,
            statusText: "Not Implemented",
            message: "Settings store is not enabled on this server."
          ).serialize()
        )
        return
      }
      if request.method == "GET" {
        let current = manager.settingsStore.current()
        _ = writeChunk(
          jsonResponse(statusCode: 200, statusText: "OK", payload: current).serialize()
        )
      } else if request.method == "POST" {
        do {
          let decoded = try JSONDecoder().decode(AppSettings.self, from: request.body)
          let saved = try manager.settingsStore.update(decoded)
          _ = ragStore.updateSettings(saved.rag, reindexNow: !saved.rag.folders.isEmpty)
          _ = writeChunk(
            jsonResponse(statusCode: 200, statusText: "OK", payload: saved).serialize()
          )
        } catch {
          _ = writeChunk(
            errorResponse(
              statusCode: 400,
              statusText: "Bad Request",
              message: "Invalid settings payload: \(error)"
            ).serialize()
          )
        }
      } else {
        _ = writeChunk(methodNotAllowed("Use GET or POST.").serialize())
      }

    case "/api/models/local":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let models = sessionManager?.scanLocalModels() ?? []
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: models).serialize())

    case "/api/models/presets":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      _ = writeChunk(
        jsonResponse(
          statusCode: 200,
          statusText: "OK",
          payload: RecommendedModelPreset.defaults
        ).serialize()
      )

    case "/api/models/load":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      guard let manager = sessionManager else {
        _ = writeChunk(
          errorResponse(
            statusCode: 501,
            statusText: "Not Implemented",
            message: "Dynamic model loading is not enabled on this server."
          ).serialize()
        )
        return
      }
      do {
        let req = try JSONDecoder().decode(ModelLoadRequest.self, from: request.body)
        let syncMode = request.queryParameters["sync"] == "1"
        let state = try manager.loadModel(request: req, asyncLoad: !syncMode)
        let code = syncMode ? 200 : 202
        let text = syncMode ? "OK" : "Accepted"
        _ = writeChunk(jsonResponse(statusCode: code, statusText: text, payload: state).serialize())
      } catch let err as ModelSessionError {
        let code: Int
        let text: String
        switch err {
        case .alreadyLoading:
          code = 409
          text = "Conflict"
        case .modelNotFound:
          code = 404
          text = "Not Found"
        case .noModelLoaded, .loaderUnavailable:
          code = 400
          text = "Bad Request"
        }
        _ = writeChunk(
          errorResponse(statusCode: code, statusText: text, message: "\(err)").serialize())
      } catch {
        _ = writeChunk(
          errorResponse(
            statusCode: 400,
            statusText: "Bad Request",
            message: "Invalid load request: \(error)"
          ).serialize()
        )
      }

    case "/api/models/unload":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      guard let manager = sessionManager else {
        _ = writeChunk(
          errorResponse(
            statusCode: 501,
            statusText: "Not Implemented",
            message: "Dynamic model unloading is not enabled on this server."
          ).serialize()
        )
        return
      }
      let state = manager.unloadModel()
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: state).serialize())

    case "/api/models/hf/search":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      guard let manager = sessionManager else {
        _ = writeChunk(
          errorResponse(
            statusCode: 501,
            statusText: "Not Implemented",
            message: "Model hub search is not enabled."
          ).serialize()
        )
        return
      }
      let query = request.queryParameters["q"] ?? "Qwen4"
      let limit = Int(request.queryParameters["limit"] ?? "") ?? 12
      do {
        let results = try manager.searchHuggingFace(query: query, limit: limit)
        _ = writeChunk(
          jsonResponse(statusCode: 200, statusText: "OK", payload: results).serialize()
        )
      } catch {
        _ = writeChunk(
          errorResponse(
            statusCode: 502,
            statusText: "Bad Gateway",
            message: "\(error)"
          ).serialize()
        )
      }

    case "/api/models/hf/files":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      guard let manager = sessionManager else {
        _ = writeChunk(
          errorResponse(
            statusCode: 501,
            statusText: "Not Implemented",
            message: "Model hub file listing is not enabled."
          ).serialize()
        )
        return
      }
      guard let repo = request.queryParameters["repo"], !repo.isEmpty else {
        _ = writeChunk(
          errorResponse(
            statusCode: 400,
            statusText: "Bad Request",
            message: "Query parameter 'repo' is required (e.g. unsloth/Qwen4-35B-A3B-GGUF)."
          ).serialize()
        )
        return
      }
      do {
        let listing = try manager.listHuggingFaceFiles(repoId: repo)
        _ = writeChunk(
          jsonResponse(statusCode: 200, statusText: "OK", payload: listing).serialize()
        )
      } catch let err as ModelDownloadError {
        let code =
          if case .invalidRepoId = err { 400 } else { 502 }
        let text = code == 400 ? "Bad Request" : "Bad Gateway"
        _ = writeChunk(
          errorResponse(statusCode: code, statusText: text, message: "\(err)").serialize())
      } catch {
        _ = writeChunk(
          errorResponse(statusCode: 502, statusText: "Bad Gateway", message: "\(error)").serialize()
        )
      }

    case "/api/models/download":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      guard let manager = sessionManager else {
        _ = writeChunk(
          errorResponse(
            statusCode: 501,
            statusText: "Not Implemented",
            message: "Model downloader is not enabled."
          ).serialize()
        )
        return
      }
      do {
        let req = try JSONDecoder().decode(ModelDownloadRequest.self, from: request.body)
        let syncMode = request.queryParameters["sync"] == "1"
        let snapshot = try manager.startDownload(request: req, asyncDownload: !syncMode)
        let code = syncMode ? 200 : 202
        let text = syncMode ? "OK" : "Accepted"
        _ = writeChunk(
          jsonResponse(statusCode: code, statusText: text, payload: snapshot).serialize()
        )
      } catch {
        _ = writeChunk(
          errorResponse(
            statusCode: 400,
            statusText: "Bad Request",
            message: "\(error)"
          ).serialize()
        )
      }

    case "/api/models/downloads":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let items = sessionManager?.listDownloads() ?? []
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: items).serialize())

    case "/api/models/download/cancel":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      guard let manager = sessionManager else {
        _ = writeChunk(
          errorResponse(
            statusCode: 501,
            statusText: "Not Implemented",
            message: "Model downloader is not enabled."
          ).serialize()
        )
        return
      }
      do {
        let req = try JSONDecoder().decode(CancelDownloadRequest.self, from: request.body)
        guard let snap = manager.cancelDownload(id: req.id) else {
          _ = writeChunk(
            errorResponse(
              statusCode: 404,
              statusText: "Not Found",
              message: "Download task '\(req.id)' not found."
            ).serialize()
          )
          return
        }
        _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: snap).serialize())
      } catch {
        _ = writeChunk(
          errorResponse(
            statusCode: 400,
            statusText: "Bad Request",
            message: "Invalid cancel request: \(error)"
          ).serialize()
        )
      }

    case "/api/rag/status":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: ragStore.status()).serialize()
      )

    case "/api/rag/settings":
      if request.method == "GET" {
        _ = writeChunk(
          jsonResponse(statusCode: 200, statusText: "OK", payload: ragStore.currentSettings())
            .serialize()
        )
      } else if request.method == "POST" {
        do {
          let decoded = try JSONDecoder().decode(LocalRAGSettings.self, from: request.body)
          if let manager = sessionManager {
            _ = try? manager.settingsStore.mutate { current in
              current.rag = decoded
            }
          }
          let st = ragStore.updateSettings(decoded, reindexNow: true)
          _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: st).serialize())
        } catch {
          _ = writeChunk(
            errorResponse(
              statusCode: 400,
              statusText: "Bad Request",
              message: "Invalid RAG settings payload: \(error)"
            ).serialize()
          )
        }
      } else {
        _ = writeChunk(methodNotAllowed("Use GET or POST.").serialize())
      }

    case "/api/rag/reindex":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      let st = ragStore.reindex()
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: st).serialize())

    case "/api/rag/search":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      do {
        let req = try JSONDecoder().decode(RAGSearchRequest.self, from: request.body)
        let citations = ragStore.search(
          query: req.query,
          topK: req.topK,
          maxContextChars: req.maxContextChars,
          autoReindexIfNeeded: true
        )
        let st = ragStore.status()
        let resp = RAGSearchResponse(
          query: req.query,
          citations: citations,
          fileCount: st.fileCount,
          chunkCount: st.chunkCount
        )
        _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: resp).serialize())
      } catch {
        _ = writeChunk(
          errorResponse(
            statusCode: 400,
            statusText: "Bad Request",
            message: "Invalid RAG search payload: \(error)"
          ).serialize()
        )
      }

    case "/api/about":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let cfgPath =
        sessionManager?.settingsStore.configURL.path ?? AppSettings.defaultConfigURL().path
      let savedChannel = sessionManager?.settingsStore.current().updateChannel ?? .stable
      let info = updateManager.aboutInfo(configPath: cfgPath, updateChannel: savedChannel)
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: info).serialize())

    case "/api/update/check":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let savedChannel = sessionManager?.settingsStore.current().updateChannel ?? .stable
      let resolvedChannel: UpdateChannel
      if let raw = request.queryParameters["channel"], !raw.isEmpty {
        guard let parsed = UpdateChannel(parsing: raw) else {
          _ = writeChunk(
            errorResponse(
              statusCode: 400,
              statusText: "Bad Request",
              message: "Invalid update channel '\(raw)'. Expected 'stable' or 'nightly'."
            ).serialize()
          )
          return
        }
        resolvedChannel = parsed
      } else {
        resolvedChannel = savedChannel
      }
      let result = updateManager.checkForUpdate(channel: resolvedChannel)
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: result).serialize())

    case "/api/update/status":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let state = updateManager.currentJobState()
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: state).serialize())

    case "/api/update/run":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      let syncMode = request.queryParameters["sync"] == "1"
      let savedChannel = sessionManager?.settingsStore.current().updateChannel ?? .stable
      var resolvedChannel = savedChannel
      var targetRef: String?
      if !request.body.isEmpty {
        if let body = try? JSONDecoder().decode(RunUpdateRequest.self, from: request.body) {
          if let rawCh = body.channel, !rawCh.isEmpty {
            guard let parsed = UpdateChannel(parsing: rawCh) else {
              _ = writeChunk(
                errorResponse(
                  statusCode: 400,
                  statusText: "Bad Request",
                  message: "Invalid update channel '\(rawCh)'. Expected 'stable' or 'nightly'."
                ).serialize()
              )
              return
            }
            resolvedChannel = parsed
          }
          targetRef = body.targetRef
        }
      }
      if let rawQuery = request.queryParameters["channel"], !rawQuery.isEmpty {
        guard let parsed = UpdateChannel(parsing: rawQuery) else {
          _ = writeChunk(
            errorResponse(
              statusCode: 400,
              statusText: "Bad Request",
              message: "Invalid update channel '\(rawQuery)'. Expected 'stable' or 'nightly'."
            ).serialize()
          )
          return
        }
        resolvedChannel = parsed
      }
      switch updateManager.startUpdate(
        channel: resolvedChannel,
        targetRef: targetRef,
        asyncExecution: !syncMode
      ) {
      case .started(let state):
        let code = syncMode ? 200 : 202
        let text = syncMode ? "OK" : "Accepted"
        _ = writeChunk(
          jsonResponse(statusCode: code, statusText: text, payload: state).serialize()
        )
      case .alreadyRunning(let state):
        _ = writeChunk(
          jsonResponse(statusCode: 409, statusText: "Conflict", payload: state).serialize()
        )
      case .unavailable(let reason):
        _ = writeChunk(
          errorResponse(statusCode: 400, statusText: "Bad Request", message: reason).serialize()
        )
      }

    case "/api/harness/dsh-config":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let (reqHost, reqPort) = parseHostHeader(request.headers["host"])
      let cfg = DeepSeekHarnessConfig.generate(
        host: reqHost,
        port: reqPort,
        modelId: engine.modelId
      )
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: cfg).serialize())

    case "/api/harness/configs":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let (reqHost, reqPort) = parseHostHeader(request.headers["host"])
      let bundle = HarnessConfigBundle.generate(
        host: reqHost,
        port: reqPort,
        modelId: engine.modelId
      )
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: bundle).serialize())

    case "/health":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let statusLabel: String
      if let manager = sessionManager {
        let st = manager.sessionState().status
        statusLabel = (st == "ready") ? "ok" : st
      } else {
        statusLabel = "ok"
      }
      let body = HealthResponse(
        status: statusLabel,
        model: engine.modelId,
        backend: engine.backendDescription
      )
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: body).serialize())

    case "/v1/models":
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      let cards: [ModelCard] = engine.modelId.isEmpty ? [] : [ModelCard(id: engine.modelId)]
      let list = ModelListResponse(data: cards)
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: list).serialize())

    case "/api/sessions":
      handleSessionsCollection(request: request, writeChunk: writeChunk)

    case "/v1/chat/completions":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      handleChatCompletions(
        request: request,
        cancellationToken: cancellationToken,
        writeChunk: writeChunk
      )

    case "/v1/responses":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      handleResponses(
        request: request,
        cancellationToken: cancellationToken,
        writeChunk: writeChunk
      )

    default:
      if path.hasPrefix("/v1/responses/") {
        handleResponseItem(request: request, path: path, writeChunk: writeChunk)
        return
      }
      if path.hasPrefix("/api/sessions/") {
        handleSessionItem(request: request, path: path, writeChunk: writeChunk)
        return
      }
      _ = writeChunk(
        errorResponse(
          statusCode: 404,
          statusText: "Not Found",
          message: "Unknown endpoint '\(path)'."
        ).serialize()
      )
    }
  }

  internal func methodNotAllowed(_ message: String) -> HTTPResponse {
    errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: message)
  }

  internal func parseHostHeader(_ header: String?) -> (host: String, port: UInt16) {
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

  internal func corsHeaders() -> [(String, String)] {
    [
      ("Access-Control-Allow-Origin", "*"),
      ("Access-Control-Allow-Headers", "Content-Type, Authorization"),
      ("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS"),
    ]
  }

  internal func jsonResponse<T: Encodable>(
    statusCode: Int,
    statusText: String,
    payload: T
  ) -> HTTPResponse {
    let encoder = JSONEncoder()
    if #available(macOS 10.15, *) {
      encoder.outputFormatting = [.withoutEscapingSlashes]
    }
    let data = (try? encoder.encode(payload)) ?? Data("{}".utf8)
    var headers = [("Content-Type", "application/json; charset=utf-8")]
    headers.append(contentsOf: corsHeaders())
    return HTTPResponse(
      statusCode: statusCode,
      statusText: statusText,
      headers: headers,
      body: data
    )
  }

  internal func errorResponse(
    statusCode: Int,
    statusText: String,
    message: String
  ) -> HTTPResponse {
    let payload = OpenAIErrorResponse(message: message)
    return jsonResponse(statusCode: statusCode, statusText: statusText, payload: payload)
  }
}
