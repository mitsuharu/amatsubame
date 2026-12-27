import AmatsubameCore

// OpenAIRouter の /v1/chat/completions および /v1/responses 推論・SSE ストリーミングハンドラ。
import AmatsubameModel

import Foundation

extension OpenAIRouter {
  internal func handleChatCompletions(
    request: HTTPRequest,
    cancellationToken: InferenceCancellationToken? = nil,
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

    // ローカル RAG が有効な場合、関連チャンクを検索してシステムプロンプトへ自動注入する。
    let (effectiveChatReq, ragCitations) = ragStore.augmentChatRequest(chatReq)

    // SSE 200 ヘッダを送出する前にサンプリング・思考制御・Vision 可否・コンテキスト上限を検証し、
    // 不正値時は空ストリームではなく HTTP 400 / 503 JSON エラーを確実に返す。
    do {
      try engine.validateChatRequest(effectiveChatReq)
    } catch let err as ModelSessionError {
      _ = writeChunk(
        errorResponse(
          statusCode: 503,
          statusText: "Service Unavailable",
          message: "\(err)"
        ).serialize()
      )
      return
    } catch {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "\(error)"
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
          temperature: chatReq.temperature,
          topP: chatReq.topP,
          topK: chatReq.topK,
          presencePenalty: chatReq.presencePenalty,
          frequencyPenalty: chatReq.frequencyPenalty,
          repetitionPenalty: chatReq.repetitionPenalty,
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
        let summary = try engine.streamChatCompletion(
          request: effectiveChatReq,
          cancellationToken: cancellationToken
        ) { event in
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
            ),
            citations: ragCitations.isEmpty ? nil : ragCitations
          )
          if let frame = try? SSEFormatter.formatChunk(finalChunk) {
            _ = writeChunk(frame)
          }
          _ = writeChunk(SSEFormatter.doneFrame)
        }
        recordChatLog(statusCode: 200, summary: summary)
      } catch {
        // SSE ヘッダ送出後に発生した実行時エラーはクライアントが検知できるよう error フレームを送ってから閉じる。
        struct SSEStreamErrorPayload: Encodable {
          struct Detail: Encodable {
            let message: String
            let type: String
          }
          let error: Detail
        }
        if let errJSON = try? JSONEncoder().encode(
          SSEStreamErrorPayload(
            error: .init(message: "\(error)", type: "server_error")
          )
        ) {
          var frame = Data("data: ".utf8)
          frame.append(errJSON)
          frame.append(Data("\n\n".utf8))
          _ = writeChunk(frame)
        }
        _ = writeChunk(SSEFormatter.doneFrame)
        recordChatLog(statusCode: 500, summary: nil, error: "\(error)")
      }
      return
    }

    do {
      let summary = try engine.streamChatCompletion(
        request: effectiveChatReq,
        cancellationToken: cancellationToken
      ) { _ in true }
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
        ),
        citations: ragCitations.isEmpty ? nil : ragCitations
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

  internal func handleResponseItem(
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

  internal func handleResponses(
    request: HTTPRequest,
    cancellationToken: InferenceCancellationToken? = nil,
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

    let baseChatReq = ResponsesRequestConverter.convert(
      request: respReq,
      priorMessages: priorMessages
    )
    let (chatReq, _) = ragStore.augmentChatRequest(baseChatReq)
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

    // /v1/responses でも SSE 200 送出前にサンプリング・思考制御・Vision・コンテキスト上限を検証する。
    do {
      try engine.validateChatRequest(chatReq)
    } catch let err as ModelSessionError {
      _ = writeChunk(
        errorResponse(
          statusCode: 503,
          statusText: "Service Unavailable",
          message: "\(err)"
        ).serialize()
      )
      return
    } catch {
      _ = writeChunk(
        errorResponse(
          statusCode: 400,
          statusText: "Bad Request",
          message: "\(error)"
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
          temperature: chatReq.temperature,
          topP: chatReq.topP,
          topK: chatReq.topK,
          presencePenalty: chatReq.presencePenalty,
          frequencyPenalty: chatReq.frequencyPenalty,
          repetitionPenalty: chatReq.repetitionPenalty,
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
        let summary = try engine.streamChatCompletion(
          request: chatReq,
          cancellationToken: cancellationToken
        ) { event in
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
      let summary = try engine.streamChatCompletion(
        request: chatReq,
        cancellationToken: cancellationToken
      ) { _ in true }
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

}
