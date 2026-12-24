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

private struct UpdateSessionMetadataRequest: Decodable {
  let title: String?
  let pinned: Bool?
}

private struct DeleteSessionResponse: Encodable {
  let deleted: Bool
  let id: String
}

// OpenAI 互換 API + Studio モデル管理 API ルーター（HTTP 層とソケット層を分離してユニットテスト容易性を確保）。
public struct OpenAIRouter: Sendable {
  public let engine: any ChatInferenceBackend
  public let sessionManager: ModelSessionManager?
  public let monitorRecorder: MonitorHistoryRecorder
  public let telemetryCollector: SystemTelemetryCollector
  public let updateManager: AppUpdateManager
  public let sessionStore: ChatSessionStore
  public let responsesStore: ResponsesStore
  public let apiDebugLogs: APIDebugLogStore

  public init(
    engine: any ChatInferenceBackend,
    monitorRecorder: MonitorHistoryRecorder = MonitorHistoryRecorder(),
    telemetryCollector: SystemTelemetryCollector = .shared,
    updateManager: AppUpdateManager = .shared,
    sessionStore: ChatSessionStore = ChatSessionStore(),
    responsesStore: ResponsesStore = ResponsesStore(),
    apiDebugLogs: APIDebugLogStore = APIDebugLogStore()
  ) {
    self.engine = engine
    self.sessionManager = engine as? ModelSessionManager
    self.monitorRecorder = monitorRecorder
    self.telemetryCollector = telemetryCollector
    self.updateManager = updateManager
    self.sessionStore = sessionStore
    self.responsesStore = responsesStore
    self.apiDebugLogs = apiDebugLogs
  }

  public init(
    sessionManager: ModelSessionManager,
    monitorRecorder: MonitorHistoryRecorder = MonitorHistoryRecorder(),
    telemetryCollector: SystemTelemetryCollector = .shared,
    updateManager: AppUpdateManager = .shared,
    sessionStore: ChatSessionStore = ChatSessionStore(),
    responsesStore: ResponsesStore = ResponsesStore(),
    apiDebugLogs: APIDebugLogStore = APIDebugLogStore()
  ) {
    self.engine = sessionManager
    self.sessionManager = sessionManager
    self.monitorRecorder = monitorRecorder
    self.telemetryCollector = telemetryCollector
    self.updateManager = updateManager
    self.sessionStore = sessionStore
    self.responsesStore = responsesStore
    self.apiDebugLogs = apiDebugLogs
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
      handleChatCompletions(request: request, writeChunk: writeChunk)

    case "/v1/responses":
      guard request.method == "POST" else {
        _ = writeChunk(methodNotAllowed("Use POST.").serialize())
        return
      }
      handleResponses(request: request, writeChunk: writeChunk)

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

  private func handleSessionsCollection(
    request: HTTPRequest,
    writeChunk: (Data) -> Bool
  ) {
    switch request.method {
    case "GET":
      let list = sessionStore.listSummaries()
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: list).serialize())

    case "POST":
      do {
        let record = try JSONDecoder().decode(ChatSessionRecord.self, from: request.body)
        let saved = try sessionStore.save(record)
        _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: saved).serialize())
      } catch {
        _ = writeChunk(
          errorResponse(
            statusCode: 400,
            statusText: "Bad Request",
            message: "Invalid chat session payload: \(error)"
          ).serialize()
        )
      }

    default:
      _ = writeChunk(methodNotAllowed("Use GET or POST.").serialize())
    }
  }

  private func handleSessionItem(
    request: HTTPRequest,
    path: String,
    writeChunk: (Data) -> Bool
  ) {
    let suffix = String(path.dropFirst("/api/sessions/".count))
    let parts = suffix.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
    guard !parts.isEmpty else {
      _ = writeChunk(
        errorResponse(statusCode: 404, statusText: "Not Found", message: "Missing session id.")
          .serialize()
      )
      return
    }
    let sessionId = parts[0].removingPercentEncoding ?? parts[0]

    // GET /api/sessions/<id>/export -> Markdown ダウンロード
    if parts.count == 2 && parts[1] == "export" {
      guard request.method == "GET" else {
        _ = writeChunk(methodNotAllowed("Use GET.").serialize())
        return
      }
      do {
        guard let record = try sessionStore.load(id: sessionId) else {
          _ = writeChunk(
            errorResponse(
              statusCode: 404,
              statusText: "Not Found",
              message: "Session '\(sessionId)' not found."
            ).serialize()
          )
          return
        }
        let markdown = ChatSessionStore.exportMarkdown(record)
        let filename = ChatSessionStore.markdownFilename(for: record)
        var headers = corsHeaders()
        headers.append(("Content-Type", "text/markdown; charset=utf-8"))
        headers.append(("Content-Disposition", "attachment; filename=\"\(filename)\""))
        let resp = HTTPResponse(
          statusCode: 200,
          statusText: "OK",
          headers: headers,
          body: Data(markdown.utf8)
        )
        _ = writeChunk(resp.serialize())
      } catch {
        _ = writeChunk(
          errorResponse(statusCode: 400, statusText: "Bad Request", message: "\(error)")
            .serialize()
        )
      }
      return
    }

    guard parts.count == 1 else {
      _ = writeChunk(
        errorResponse(
          statusCode: 404,
          statusText: "Not Found",
          message: "Unknown session endpoint '\(path)'."
        ).serialize()
      )
      return
    }

    switch request.method {
    case "GET":
      do {
        guard let record = try sessionStore.load(id: sessionId) else {
          _ = writeChunk(
            errorResponse(
              statusCode: 404,
              statusText: "Not Found",
              message: "Session '\(sessionId)' not found."
            ).serialize()
          )
          return
        }
        _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: record).serialize())
      } catch {
        _ = writeChunk(
          errorResponse(statusCode: 400, statusText: "Bad Request", message: "\(error)")
            .serialize()
        )
      }

    case "PUT":
      do {
        // フル保存（messages を含む場合）またはメタデータ部分更新（title / pinned）の双方を受理する。
        if let rawObj = try? JSONSerialization.jsonObject(with: request.body) as? [String: Any],
          rawObj["messages"] == nil,
          rawObj["title"] != nil || rawObj["pinned"] != nil
        {
          let patchReq = try JSONDecoder().decode(
            UpdateSessionMetadataRequest.self, from: request.body
          )
          guard
            let updated = try sessionStore.updateMetadata(
              id: sessionId,
              title: patchReq.title,
              pinned: patchReq.pinned
            )
          else {
            _ = writeChunk(
              errorResponse(
                statusCode: 404,
                statusText: "Not Found",
                message: "Session '\(sessionId)' not found."
              ).serialize()
            )
            return
          }
          _ = writeChunk(
            jsonResponse(statusCode: 200, statusText: "OK", payload: updated).serialize()
          )
          return
        }
        var record = try JSONDecoder().decode(ChatSessionRecord.self, from: request.body)
        record.id = sessionId
        let saved = try sessionStore.save(record)
        _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: saved).serialize())
      } catch {
        _ = writeChunk(
          errorResponse(statusCode: 400, statusText: "Bad Request", message: "\(error)")
            .serialize()
        )
      }

    case "DELETE":
      do {
        let removed = try sessionStore.delete(id: sessionId)
        guard removed else {
          _ = writeChunk(
            errorResponse(
              statusCode: 404,
              statusText: "Not Found",
              message: "Session '\(sessionId)' not found."
            ).serialize()
          )
          return
        }
        _ = writeChunk(
          jsonResponse(
            statusCode: 200,
            statusText: "OK",
            payload: DeleteSessionResponse(deleted: true, id: sessionId)
          ).serialize()
        )
      } catch {
        _ = writeChunk(
          errorResponse(statusCode: 400, statusText: "Bad Request", message: "\(error)")
            .serialize()
        )
      }

    default:
      _ = writeChunk(methodNotAllowed("Use GET, PUT, or DELETE.").serialize())
    }
  }

  private func handleChatCompletions(
    request: HTTPRequest,
    writeChunk: (Data) -> Bool
  ) {
    if let manager = sessionManager, !manager.hasLoadedModel {
      _ = writeChunk(
        errorResponse(
          statusCode: 503,
          statusText: "Service Unavailable",
          message: ModelSessionError.noModelLoaded.description
        ).serialize()
      )
      return
    }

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
    let startedAt = ProcessInfo.processInfo.systemUptime
    let imageCount = chatReq.messages.reduce(0) { $0 + $1.imageURLs.count }
    let toolDefCount = chatReq.tools?.count ?? 0
    let reqPreview = APIDebugLogEntry.previewFromMessages(chatReq.messages)

    func recordChatLog(statusCode: Int, summary: GenerationSummary?, error: String? = nil) {
      let elapsedMs = max(0, (ProcessInfo.processInfo.systemUptime - startedAt) * 1000.0)
      apiDebugLogs.record(
        APIDebugLogEntry(
          endpoint: "/v1/chat/completions",
          stream: streaming,
          statusCode: statusCode,
          model: modelName,
          messageCount: chatReq.messages.count,
          imageCount: imageCount,
          toolDefCount: toolDefCount,
          toolCallCount: summary?.toolCalls.count ?? 0,
          toolCallNames: summary?.toolCalls.map(\.function.name) ?? [],
          promptTokens: summary?.promptTokens ?? 0,
          cachedTokens: summary?.cachedPromptTokens ?? 0,
          completionTokens: summary?.completionTokens ?? 0,
          durationMs: elapsedMs,
          finishReason: summary?.finishReason ?? (error != nil ? "error" : ""),
          requestPreview: reqPreview,
          responsePreview: summary?.fullContent ?? "",
          errorMessage: error
        )
      )
    }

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
              completionTokens: summary.completionTokens,
              cachedTokens: summary.cachedPromptTokens
            )
          )
          if let frame = try? SSEFormatter.formatChunk(finalChunk) {
            _ = writeChunk(frame)
          }
          _ = writeChunk(SSEFormatter.doneFrame)
        }
        recordChatLog(statusCode: 200, summary: summary)
      } catch {
        // SSE ヘッダ送信後のエラーはストリーム終端として安全に閉じる。
        _ = writeChunk(SSEFormatter.doneFrame)
        recordChatLog(statusCode: 500, summary: nil, error: "\(error)")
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
          completionTokens: summary.completionTokens,
          cachedTokens: summary.cachedPromptTokens
        )
      )
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: resp).serialize())
      recordChatLog(statusCode: 200, summary: summary)
    } catch let err as ModelSessionError {
      _ = writeChunk(
        errorResponse(
          statusCode: 503,
          statusText: "Service Unavailable",
          message: "\(err)"
        ).serialize()
      )
      recordChatLog(statusCode: 503, summary: nil, error: "\(err)")
    } catch {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "\(error)"
        ).serialize()
      )
      recordChatLog(statusCode: 400, summary: nil, error: "\(error)")
    }
  }

  private func handleResponseItem(
    request: HTTPRequest,
    path: String,
    writeChunk: (Data) -> Bool
  ) {
    let rawId = String(path.dropFirst("/v1/responses/".count))
    let responseId = rawId.removingPercentEncoding ?? rawId
    guard !responseId.isEmpty, !responseId.contains("/") else {
      _ = writeChunk(
        errorResponse(
          statusCode: 404,
          statusText: "Not Found",
          message: "Unknown responses endpoint '\(path)'."
        ).serialize()
      )
      return
    }

    switch request.method {
    case "GET":
      guard let entry = responsesStore.get(id: responseId) else {
        _ = writeChunk(
          errorResponse(
            statusCode: 404,
            statusText: "Not Found",
            message: "Response '\(responseId)' not found."
          ).serialize()
        )
        return
      }
      _ = writeChunk(
        jsonResponse(statusCode: 200, statusText: "OK", payload: entry.response).serialize()
      )

    case "DELETE":
      guard responsesStore.delete(id: responseId) else {
        _ = writeChunk(
          errorResponse(
            statusCode: 404,
            statusText: "Not Found",
            message: "Response '\(responseId)' not found."
          ).serialize()
        )
        return
      }
      _ = writeChunk(
        jsonResponse(
          statusCode: 200,
          statusText: "OK",
          payload: DeleteResponseObject(id: responseId)
        ).serialize()
      )

    default:
      _ = writeChunk(methodNotAllowed("Use GET or DELETE.").serialize())
    }
  }

  private func handleResponses(
    request: HTTPRequest,
    writeChunk: (Data) -> Bool
  ) {
    if let manager = sessionManager, !manager.hasLoadedModel {
      _ = writeChunk(
        errorResponse(
          statusCode: 503,
          statusText: "Service Unavailable",
          message: ModelSessionError.noModelLoaded.description
        ).serialize()
      )
      return
    }

    let respReq: ResponsesRequest
    do {
      respReq = try JSONDecoder().decode(ResponsesRequest.self, from: request.body)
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

    var priorMessages: [OpenAIChatMessage] = []
    if let prevId = respReq.previousResponseId, !prevId.isEmpty {
      guard let entry = responsesStore.get(id: prevId) else {
        _ = writeChunk(
          errorResponse(
            statusCode: 404,
            statusText: "Not Found",
            message: "Previous response '\(prevId)' not found."
          ).serialize()
        )
        return
      }
      priorMessages = entry.conversationMessages
    }

    let chatReq = ResponsesRequestConverter.convert(
      request: respReq,
      priorMessages: priorMessages
    )
    guard !chatReq.messages.isEmpty else {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "Field 'input' or 'previous_response_id' must provide at least one message."
        ).serialize()
      )
      return
    }

    let rawUUID = UUID().uuidString.replacingOccurrences(of: "-", with: "")
    let responseId = "resp_\(rawUUID.prefix(24))"
    let reasoningItemId = "rs_\(rawUUID.prefix(24))"
    let messageItemId = "msg_\(rawUUID.prefix(24))"
    let createdAt = Int(Date().timeIntervalSince1970)
    let modelName = respReq.model ?? engine.modelId
    let shouldStore = respReq.store ?? true
    let streaming = respReq.stream ?? false
    let echoedTools = respReq.tools ?? []
    let echoedToolChoice = respReq.toolChoice ?? .string("auto")
    let echoedMetadata = respReq.metadata ?? [:]
    let parallelToolCalls = respReq.parallelToolCalls ?? true
    let respStartedAt = ProcessInfo.processInfo.systemUptime
    let respImageCount = chatReq.messages.reduce(0) { $0 + $1.imageURLs.count }
    let respToolDefCount = chatReq.tools?.count ?? 0
    let respReqPreview = APIDebugLogEntry.previewFromMessages(chatReq.messages)

    func recordResponsesLog(statusCode: Int, summary: GenerationSummary?, error: String? = nil) {
      let elapsedMs = max(0, (ProcessInfo.processInfo.systemUptime - respStartedAt) * 1000.0)
      apiDebugLogs.record(
        APIDebugLogEntry(
          endpoint: "/v1/responses",
          stream: streaming,
          statusCode: statusCode,
          model: modelName,
          messageCount: chatReq.messages.count,
          imageCount: respImageCount,
          toolDefCount: respToolDefCount,
          toolCallCount: summary?.toolCalls.count ?? 0,
          toolCallNames: summary?.toolCalls.map(\.function.name) ?? [],
          promptTokens: summary?.promptTokens ?? 0,
          cachedTokens: summary?.cachedPromptTokens ?? 0,
          completionTokens: summary?.completionTokens ?? 0,
          durationMs: elapsedMs,
          finishReason: summary?.finishReason ?? (error != nil ? "error" : ""),
          requestPreview: respReqPreview,
          responsePreview: summary?.fullContent ?? "",
          errorMessage: error
        )
      )
    }

    func makeResponseObject(
      status: String,
      output: [ResponsesOutputItem],
      outputText: String,
      usage: ResponsesUsage?
    ) -> ResponsesObject {
      ResponsesObject(
        id: responseId,
        createdAt: createdAt,
        status: status,
        model: modelName,
        instructions: respReq.instructions,
        previousResponseId: respReq.previousResponseId,
        output: output,
        outputText: outputText,
        parallelToolCalls: parallelToolCalls,
        temperature: respReq.temperature,
        topP: respReq.topP,
        tools: echoedTools,
        toolChoice: echoedToolChoice,
        store: shouldStore,
        metadata: echoedMetadata,
        usage: usage
      )
    }

    func storeIfEnabled(_ finalResp: ResponsesObject, summary: GenerationSummary) {
      guard shouldStore else { return }
      var updatedHistory = chatReq.messages
      updatedHistory.append(
        OpenAIChatMessage(
          role: "assistant",
          content: summary.fullContent,
          reasoningContent: summary.fullReasoning,
          toolCalls: summary.toolCalls.isEmpty ? nil : summary.toolCalls
        )
      )
      responsesStore.save(response: finalResp, conversationMessages: updatedHistory)
    }

    if streaming {
      guard writeChunk(SSEFormatter.responseHeader) else { return }

      var sequenceNumber = 0
      func emit<T: Encodable>(_ eventName: String, _ payload: T) -> Bool {
        guard let frame = try? SSEFormatter.formatNamedEvent(event: eventName, payload: payload)
        else {
          return true
        }
        return writeChunk(frame)
      }

      let initialResp = makeResponseObject(
        status: "in_progress",
        output: [],
        outputText: "",
        usage: nil
      )
      guard
        emit(
          "response.created",
          ResponsesLifecycleEvent(
            type: "response.created",
            sequenceNumber: sequenceNumber,
            response: initialResp
          )
        )
      else { return }
      sequenceNumber += 1

      guard
        emit(
          "response.in_progress",
          ResponsesLifecycleEvent(
            type: "response.in_progress",
            sequenceNumber: sequenceNumber,
            response: initialResp
          )
        )
      else { return }
      sequenceNumber += 1

      var nextOutputIndex = 0
      var reasoningOutputIndex: Int? = nil
      var reasoningText = ""
      var reasoningClosed = false
      var messageOutputIndex: Int? = nil
      var messageText = ""
      var messageClosed = false

      struct StreamedToolCall {
        let outputIndex: Int
        let itemId: String
        let callId: String
        var name: String
        var arguments: String
      }
      var toolCallOrder: [Int] = []
      var toolCallsByDeltaIndex: [Int: StreamedToolCall] = [:]

      func closeReasoningIfNeeded() -> Bool {
        guard let rIdx = reasoningOutputIndex, !reasoningClosed else { return true }
        reasoningClosed = true
        guard
          emit(
            "response.reasoning_text.done",
            ResponsesTextDoneEvent(
              type: "response.reasoning_text.done",
              sequenceNumber: sequenceNumber,
              itemId: reasoningItemId,
              outputIndex: rIdx,
              contentIndex: 0,
              text: reasoningText
            )
          )
        else { return false }
        sequenceNumber += 1
        guard
          emit(
            "response.reasoning_summary_text.done",
            ResponsesSummaryDoneEvent(
              type: "response.reasoning_summary_text.done",
              sequenceNumber: sequenceNumber,
              itemId: reasoningItemId,
              outputIndex: rIdx,
              summaryIndex: 0,
              text: reasoningText
            )
          )
        else { return false }
        sequenceNumber += 1
        let doneItem = ResponsesOutputItem.reasoning(
          id: reasoningItemId,
          text: reasoningText,
          status: "completed"
        )
        guard
          emit(
            "response.output_item.done",
            ResponsesOutputItemEvent(
              type: "response.output_item.done",
              sequenceNumber: sequenceNumber,
              outputIndex: rIdx,
              item: doneItem
            )
          )
        else { return false }
        sequenceNumber += 1
        return true
      }

      func closeMessageIfNeeded() -> Bool {
        guard let mIdx = messageOutputIndex, !messageClosed else { return true }
        messageClosed = true
        guard
          emit(
            "response.output_text.done",
            ResponsesTextDoneEvent(
              type: "response.output_text.done",
              sequenceNumber: sequenceNumber,
              itemId: messageItemId,
              outputIndex: mIdx,
              contentIndex: 0,
              text: messageText
            )
          )
        else { return false }
        sequenceNumber += 1
        guard
          emit(
            "response.content_part.done",
            ResponsesContentPartEvent(
              type: "response.content_part.done",
              sequenceNumber: sequenceNumber,
              itemId: messageItemId,
              outputIndex: mIdx,
              contentIndex: 0,
              part: .outputText(messageText)
            )
          )
        else { return false }
        sequenceNumber += 1
        let doneItem = ResponsesOutputItem.message(
          id: messageItemId,
          text: messageText,
          status: "completed"
        )
        guard
          emit(
            "response.output_item.done",
            ResponsesOutputItemEvent(
              type: "response.output_item.done",
              sequenceNumber: sequenceNumber,
              outputIndex: mIdx,
              item: doneItem
            )
          )
        else { return false }
        sequenceNumber += 1
        return true
      }

      do {
        let summary = try engine.streamChatCompletion(request: chatReq) { event in
          if let rDelta = event.reasoningDelta, !rDelta.isEmpty {
            if reasoningOutputIndex == nil {
              let outIdx = nextOutputIndex
              nextOutputIndex += 1
              reasoningOutputIndex = outIdx
              let added = ResponsesOutputItem.reasoning(
                id: reasoningItemId,
                text: "",
                status: "in_progress"
              )
              guard
                emit(
                  "response.output_item.added",
                  ResponsesOutputItemEvent(
                    type: "response.output_item.added",
                    sequenceNumber: sequenceNumber,
                    outputIndex: outIdx,
                    item: added
                  )
                )
              else { return false }
              sequenceNumber += 1
            }
            reasoningText += rDelta
            let rIdx = reasoningOutputIndex ?? 0
            guard
              emit(
                "response.reasoning_text.delta",
                ResponsesTextDeltaEvent(
                  type: "response.reasoning_text.delta",
                  sequenceNumber: sequenceNumber,
                  itemId: reasoningItemId,
                  outputIndex: rIdx,
                  contentIndex: 0,
                  delta: rDelta,
                  logprobs: nil
                )
              )
            else { return false }
            sequenceNumber += 1
            guard
              emit(
                "response.reasoning_summary_text.delta",
                ResponsesSummaryDeltaEvent(
                  type: "response.reasoning_summary_text.delta",
                  sequenceNumber: sequenceNumber,
                  itemId: reasoningItemId,
                  outputIndex: rIdx,
                  summaryIndex: 0,
                  delta: rDelta
                )
              )
            else { return false }
            sequenceNumber += 1
          }

          if let cDelta = event.contentDelta, !cDelta.isEmpty {
            guard closeReasoningIfNeeded() else { return false }
            if messageOutputIndex == nil {
              let outIdx = nextOutputIndex
              nextOutputIndex += 1
              messageOutputIndex = outIdx
              let added = ResponsesOutputItem.message(
                id: messageItemId,
                text: "",
                status: "in_progress",
                includeEmptyPart: false
              )
              guard
                emit(
                  "response.output_item.added",
                  ResponsesOutputItemEvent(
                    type: "response.output_item.added",
                    sequenceNumber: sequenceNumber,
                    outputIndex: outIdx,
                    item: added
                  )
                )
              else { return false }
              sequenceNumber += 1
              guard
                emit(
                  "response.content_part.added",
                  ResponsesContentPartEvent(
                    type: "response.content_part.added",
                    sequenceNumber: sequenceNumber,
                    itemId: messageItemId,
                    outputIndex: outIdx,
                    contentIndex: 0,
                    part: .outputText("")
                  )
                )
              else { return false }
              sequenceNumber += 1
            }
            messageText += cDelta
            let mIdx = messageOutputIndex ?? 0
            guard
              emit(
                "response.output_text.delta",
                ResponsesTextDeltaEvent(
                  type: "response.output_text.delta",
                  sequenceNumber: sequenceNumber,
                  itemId: messageItemId,
                  outputIndex: mIdx,
                  contentIndex: 0,
                  delta: cDelta,
                  logprobs: []
                )
              )
            else { return false }
            sequenceNumber += 1
          }

          if let tcDelta = event.toolCallDelta {
            guard closeReasoningIfNeeded() else { return false }
            guard closeMessageIfNeeded() else { return false }
            var slot: StreamedToolCall
            if let existing = toolCallsByDeltaIndex[tcDelta.index] {
              slot = existing
              if let fnName = tcDelta.function?.name, !fnName.isEmpty {
                slot.name += fnName
              }
            } else {
              let outIdx = nextOutputIndex
              nextOutputIndex += 1
              let callId = tcDelta.id ?? "call_\(UUID().uuidString.prefix(12))"
              let clean = callId.replacingOccurrences(of: "call_", with: "")
              let itemId = "fc_\(clean)_\(tcDelta.index)"
              let fnName = tcDelta.function?.name ?? ""
              slot = StreamedToolCall(
                outputIndex: outIdx,
                itemId: itemId,
                callId: callId,
                name: fnName,
                arguments: ""
              )
              toolCallOrder.append(tcDelta.index)
              let added = ResponsesOutputItem.functionCall(
                id: itemId,
                callId: callId,
                name: fnName,
                arguments: "",
                status: "in_progress"
              )
              guard
                emit(
                  "response.output_item.added",
                  ResponsesOutputItemEvent(
                    type: "response.output_item.added",
                    sequenceNumber: sequenceNumber,
                    outputIndex: outIdx,
                    item: added
                  )
                )
              else { return false }
              sequenceNumber += 1
            }

            if let argDelta = tcDelta.function?.arguments, !argDelta.isEmpty {
              slot.arguments += argDelta
              guard
                emit(
                  "response.function_call_arguments.delta",
                  ResponsesFunctionCallArgumentsDeltaEvent(
                    type: "response.function_call_arguments.delta",
                    sequenceNumber: sequenceNumber,
                    itemId: slot.itemId,
                    outputIndex: slot.outputIndex,
                    delta: argDelta
                  )
                )
              else { return false }
              sequenceNumber += 1
            }
            toolCallsByDeltaIndex[tcDelta.index] = slot
          }
          return true
        }

        if summary.finishReason != "cancelled" {
          guard closeReasoningIfNeeded() else { return }
          guard closeMessageIfNeeded() else { return }

          for idx in toolCallOrder {
            guard let slot = toolCallsByDeltaIndex[idx] else { continue }
            guard
              emit(
                "response.function_call_arguments.done",
                ResponsesFunctionCallArgumentsDoneEvent(
                  type: "response.function_call_arguments.done",
                  sequenceNumber: sequenceNumber,
                  itemId: slot.itemId,
                  outputIndex: slot.outputIndex,
                  name: slot.name,
                  arguments: slot.arguments
                )
              )
            else { return }
            sequenceNumber += 1
            let doneItem = ResponsesOutputItem.functionCall(
              id: slot.itemId,
              callId: slot.callId,
              name: slot.name,
              arguments: slot.arguments,
              status: "completed"
            )
            guard
              emit(
                "response.output_item.done",
                ResponsesOutputItemEvent(
                  type: "response.output_item.done",
                  sequenceNumber: sequenceNumber,
                  outputIndex: slot.outputIndex,
                  item: doneItem
                )
              )
            else { return }
            sequenceNumber += 1
          }

          let finalStatus = (summary.finishReason == "length") ? "incomplete" : "completed"
          let finalItems = ResponsesRequestConverter.buildOutputItems(
            from: summary,
            reasoningItemId: reasoningItemId,
            messageItemId: messageItemId,
            status: finalStatus
          )
          let usage = ResponsesUsage(
            inputTokens: summary.promptTokens,
            outputTokens: summary.completionTokens,
            cachedTokens: summary.cachedPromptTokens
          )
          let finalResp = makeResponseObject(
            status: finalStatus,
            output: finalItems,
            outputText: summary.fullContent,
            usage: usage
          )
          storeIfEnabled(finalResp, summary: summary)

          let terminalEvent =
            (finalStatus == "incomplete")
            ? "response.incomplete" : "response.completed"
          _ = emit(
            terminalEvent,
            ResponsesLifecycleEvent(
              type: terminalEvent,
              sequenceNumber: sequenceNumber,
              response: finalResp
            )
          )
        }
        recordResponsesLog(statusCode: 200, summary: summary)
      } catch {
        let failedResp = makeResponseObject(
          status: "failed",
          output: [],
          outputText: "",
          usage: nil
        )
        _ = emit(
          "response.failed",
          ResponsesLifecycleEvent(
            type: "response.failed",
            sequenceNumber: sequenceNumber,
            response: failedResp
          )
        )
        recordResponsesLog(statusCode: 500, summary: nil, error: "\(error)")
      }
      return
    }

    do {
      let summary = try engine.streamChatCompletion(request: chatReq) { _ in true }
      let finalStatus = (summary.finishReason == "length") ? "incomplete" : "completed"
      let outputItems = ResponsesRequestConverter.buildOutputItems(
        from: summary,
        reasoningItemId: reasoningItemId,
        messageItemId: messageItemId,
        status: finalStatus
      )
      let usage = ResponsesUsage(
        inputTokens: summary.promptTokens,
        outputTokens: summary.completionTokens,
        cachedTokens: summary.cachedPromptTokens
      )
      let resp = makeResponseObject(
        status: finalStatus,
        output: outputItems,
        outputText: summary.fullContent,
        usage: usage
      )
      storeIfEnabled(resp, summary: summary)
      _ = writeChunk(jsonResponse(statusCode: 200, statusText: "OK", payload: resp).serialize())
      recordResponsesLog(statusCode: 200, summary: summary)
    } catch let err as ModelSessionError {
      _ = writeChunk(
        errorResponse(
          statusCode: 503,
          statusText: "Service Unavailable",
          message: "\(err)"
        ).serialize()
      )
      recordResponsesLog(statusCode: 503, summary: nil, error: "\(err)")
    } catch {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "\(error)"
        ).serialize()
      )
      recordResponsesLog(statusCode: 400, summary: nil, error: "\(error)")
    }
  }

  private func methodNotAllowed(_ message: String) -> HTTPResponse {
    errorResponse(statusCode: 405, statusText: "Method Not Allowed", message: message)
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
      ("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS"),
    ]
  }

  private func jsonResponse<T: Encodable>(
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

  private func errorResponse(
    statusCode: Int,
    statusText: String,
    message: String
  ) -> HTTPResponse {
    let payload = OpenAIErrorResponse(message: message)
    return jsonResponse(statusCode: statusCode, statusText: statusText, payload: payload)
  }
}
