import AmatsubameCore
import AmatsubameModel
import Foundation

// OpenAIRouter のチャットセッション保存・一覧・エクスポート API ハンドラ。
extension OpenAIRouter {
  internal func handleSessionsCollection(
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

  internal func handleSessionItem(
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

}
