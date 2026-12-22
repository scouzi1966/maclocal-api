import Vapor
import AFMKit
import AFMKitMLX
import Foundation

#if compiler(>=6.4)
struct ChatCompletionsController: RouteCollection {
    private let streamingEnabled: Bool
    private let instructions: String
    private let adapter: String?
    private let temperature: Double?
    private let randomness: String?
    private let permissiveGuardrails: Bool
    private let veryVerbose: Bool
    private let stop: String?
    private let defaultGuidedJsonSchema: ResponseFormat?
    private let telemetry: AFMServerTelemetryAdapter

    init(
        streamingEnabled: Bool = true,
        instructions: String = "You are a helpful assistant",
        adapter: String? = nil,
        temperature: Double? = nil,
        randomness: String? = nil,
        permissiveGuardrails: Bool,
        veryVerbose: Bool = false,
        stop: String? = nil,
        defaultGuidedJsonSchema: ResponseFormat? = nil,
        telemetry: AFMServerTelemetryAdapter = .standalone()
    ) {
        self.streamingEnabled = streamingEnabled
        self.instructions = instructions
        self.adapter = adapter
        self.temperature = temperature
        self.randomness = randomness
        self.permissiveGuardrails = permissiveGuardrails
        self.veryVerbose = veryVerbose
        self.stop = stop
        self.defaultGuidedJsonSchema = defaultGuidedJsonSchema
        self.telemetry = telemetry
    }
    func boot(routes: RoutesBuilder) throws {
        let v1 = routes.grouped("v1")
        // Set explicit body size limit for long conversations
        v1.on(.POST, "chat", "completions", body: .collect(maxSize: "100mb"), use: chatCompletions)
        v1.on(.OPTIONS, "chat", "completions", use: handleOptions)
    }
    
    func handleOptions(req: Request) async throws -> Response {
        let response = Response(status: .ok)
        response.headers.add(name: .accessControlAllowOrigin, value: "*")
        response.headers.add(name: .accessControlAllowMethods, value: "POST, OPTIONS")
        response.headers.add(name: .accessControlAllowHeaders, value: "Content-Type, Authorization")
        return response
    }
    
    func chatCompletions(req: Request) async throws -> Response {
        if let choiceCount = requestedChatChoiceCount(req) {
            guard (1...128).contains(choiceCount) else {
                telemetry.recordRejection(.validation)
                return try await createErrorResponse(
                    req: req,
                    error: OpenAIError(
                        message: "n must be between 1 and 128.",
                        type: "invalid_request_error",
                        code: "invalid_n",
                        param: "n",
                        requestId: req.afmRequestID.isEmpty ? nil : req.afmRequestID
                    ),
                    status: .badRequest
                )
            }
            if choiceCount > 1 {
                guard !requestedChatStreaming(req) else {
                    telemetry.recordRejection(.validation)
                    return try await createErrorResponse(
                        req: req,
                        error: OpenAIError(
                            message: "Streaming multiple choices is not supported; set stream to false when n is greater than 1.",
                            type: "invalid_request_error",
                            code: "unsupported_streaming_n",
                            param: "n",
                            requestId: req.afmRequestID.isEmpty ? nil : req.afmRequestID
                        ),
                        status: .badRequest
                    )
                }
                return try await generateChatChoices(request: req, count: choiceCount) { child in
                    try await self.chatCompletions(req: child)
                }
            }
        }
        var fallbackModel = "foundation"
        var fallbackMessages: [Message] = []
        var fallbackMaxTokens = 2000
        do {
            let chatRequest = try decodeChatCompletionRequest(req)
            fallbackModel = chatRequest.model ?? "foundation"
            fallbackMessages = chatRequest.messages
            fallbackMaxTokens = chatRequest.effectiveMaxTokens ?? 2000
            if veryVerbose {
                req.logger.info("Foundation full request: \(encodeJSON(chatRequest))")
            }

            guard !chatRequest.messages.isEmpty else {
                telemetry.recordRejection(.validation)
                let error = OpenAIError(message: "At least one message is required")
                return try await createErrorResponse(req: req, error: error, status: .badRequest)
            }

            // Route to external backend if model is not "foundation"
            let requestedModel = chatRequest.model ?? "foundation"
            req.logger.info(
                "Chat completions request - model: '\(requestedModel)', stream: \(chatRequest.stream ?? false), temperature=\(chatRequest.temperature?.description ?? "nil"), max_tokens=\(chatRequest.maxTokens?.description ?? "nil"), top_p=\(chatRequest.topP?.description ?? "nil"), repetition_penalty=\(chatRequest.effectiveRepetitionPenalty?.description ?? "nil")"
            )

            if requestedModel != "foundation" {
                if let discovery = req.application.backendDiscovery,
                   let backendModel = await discovery.backendForModel(requestedModel),
                   let proxy = req.application.backendProxy {
                    req.logger.info("Routing to backend '\(backendModel.backendName)' at \(backendModel.baseURL), originalId: '\(backendModel.originalId)'")
                    if chatRequest.stream == true {
                        return try await proxy.proxyStreamingRequest(to: backendModel.baseURL, originalModelId: backendModel.originalId, backendName: backendModel.backendName, request: req)
                    } else {
                        return try await proxy.proxyRequest(to: backendModel.baseURL, originalModelId: backendModel.originalId, backendName: backendModel.backendName, request: req)
                    }
                } else {
                    telemetry.recordRejection(.validation)
                    let error = OpenAIError(
                        message: "Model '\(requestedModel)' not found. Use GET /v1/models to list available models.",
                        type: "model_not_found",
                        code: "model_not_found"
                    )
                    return try await createErrorResponse(req: req, error: error, status: .notFound)
                }
            }

            // Notify proxy that Foundation model is being used, so switching
            // to a backend model next will trigger a clean context
            if let proxy = req.application.backendProxy {
                await proxy.notifyModelUsed("foundation")
            }

            let foundationService: FoundationModelService
            let processedMessages: [Message]
            if #available(macOS 26.0, *) {
                foundationService = try await FoundationModelService.createWithSharedAdapter(instructions: instructions, temperature: temperature, randomness: randomness, permissiveGuardrails: permissiveGuardrails)
                // Detect media content that should bypass the Foundation Model
                let hasImages = chatRequest.messages.contains { message in
                    guard let content = message.content, case .parts(let parts) = content else { return false }
                    return parts.contains(where: { $0.type == "image_url" })
                }
                let hasAudio = chatRequest.messages.contains { message in
                    guard let content = message.content, case .parts(let parts) = content else { return false }
                    return parts.contains(where: { $0.type == "input_audio" })
                }

                if hasImages || hasAudio {
                    // Run on-device extraction and return results directly —
                    // Foundation Models has a 4096 token context limit that
                    // extracted text easily exceeds.  Bypass the LLM entirely.
                    var extractedTexts: [String] = []
                    var allCleanupURLs: [URL] = []

                    if hasImages {
                        let visionProcessed = try await VisionAPIController.extractOCRTextFromMessages(chatRequest.messages, options: VisionRequestOptions())
                        extractedTexts.append(contentsOf: visionProcessed.ocrTexts)
                        allCleanupURLs.append(contentsOf: visionProcessed.cleanupURLs)
                    }
                    if hasAudio {
                        let speechProcessed = try await SpeechAPIController.extractTranscriptionFromMessages(chatRequest.messages, options: SpeechRequestOptions())
                        extractedTexts.append(contentsOf: speechProcessed.transcriptionTexts)
                        allCleanupURLs.append(contentsOf: speechProcessed.cleanupURLs)
                    }

                    defer {
                        for url in allCleanupURLs {
                            try? FileManager.default.removeItem(at: url)
                        }
                    }

                    let extractedContent = extractedTexts.joined(separator: "\n\n")

                    if chatRequest.stream == true && streamingEnabled {
                        return try await createBypassStreamingResponse(
                            req: req,
                            chatRequest: chatRequest,
                            content: extractedContent
                        )
                    } else {
                        // No LLM was invoked — OCR text comes directly from
                        // Apple Vision.  Mirror `afm vision -f`, which does
                        // not report token usage, by leaving prompt/completion
                        // tokens at zero rather than producing a misleading
                        // estimate over image-bearing message parts.
                        let response = ChatCompletionResponse(
                            model: chatRequest.model ?? "foundation",
                            content: extractedContent,
                            finishReason: "stop"
                        )
                        return try await createSuccessResponse(req: req, response: response)
                    }
                } else {
                    processedMessages = chatRequest.messages
                }
            } else {
                throw FoundationModelError.notAvailable
            }
            // Check if streaming is requested and enabled
            if chatRequest.stream == true && streamingEnabled {
                return try await createStreamingResponse(req: req, chatRequest: chatRequest, processedMessages: processedMessages, foundationService: foundationService)
            }

            // Use temperature from API request if provided, otherwise use CLI parameter
            let effectiveTemperature = chatRequest.temperature ?? temperature
            let effectiveRandomness = randomness
            let effectiveStop = mergeStopSequences(cliStop: stop, apiStop: chatRequest.stop)

            // Check for structured output (json_schema with strict: true)
            let content: String
            if let jsonSchema = hasStrictJsonSchema(chatRequest) {
                content = try await foundationService.generateGuidedResponse(
                    for: processedMessages,
                    jsonSchema: jsonSchema,
                    temperature: effectiveTemperature,
                    randomness: effectiveRandomness,
                    maxTokens: chatRequest.effectiveMaxTokens,
                    stop: effectiveStop
                )
            } else {
                content = try await foundationService.generateResponse(for: processedMessages, temperature: effectiveTemperature, randomness: effectiveRandomness, maxTokens: chatRequest.effectiveMaxTokens, stop: effectiveStop)
            }

            let promptTokens = estimateTokens(for: processedMessages)
            let completionTokens = estimateTokens(for: content)
            let effectiveMaxTokens = chatRequest.effectiveMaxTokens ?? 2000
            let stopReason = completionTokens >= effectiveMaxTokens ? "length" : "stop"

            let response = ChatCompletionResponse(
                model: chatRequest.model ?? "foundation",
                content: content,
                finishReason: stopReason,
                promptTokens: promptTokens,
                completionTokens: completionTokens
            )
            if veryVerbose {
                req.logger.info("Foundation full response: \(encodeJSON(response))")
            }

            return try await createSuccessResponse(req: req, response: response)

        } catch let decodingError as DecodingError {
            telemetry.recordRejection(.decode)
            req.logger.warning("Invalid chat completion request: \(decodingError)")
            let error = OpenAIError(
                message: "Invalid request body: \(Self.describeDecodingError(decodingError))",
                type: "invalid_request_error"
            )
            return try await createErrorResponse(req: req, error: error, status: .badRequest)

        } catch let foundationError as FoundationModelError {
            if case .responseTruncated(let maxTokens) = foundationError {
                let promptTokens = estimateTokens(for: fallbackMessages)
                let response = ChatCompletionResponse(
                    model: fallbackModel,
                    content: "",
                    finishReason: "length",
                    promptTokens: promptTokens,
                    completionTokens: maxTokens
                )
                return try await createSuccessResponse(req: req, response: response)
            }
            if case .responseGenerationFailed(let message) = foundationError,
               message.contains("Failed to deserialize a Generable type from model output") {
                let promptTokens = estimateTokens(for: fallbackMessages)
                let response = ChatCompletionResponse(
                    model: fallbackModel,
                    content: "",
                    finishReason: "length",
                    promptTokens: promptTokens,
                    completionTokens: fallbackMaxTokens
                )
                return try await createSuccessResponse(req: req, response: response)
            }
            // Handle specific error types
            let errorType: String
            let status: HTTPStatus
            switch foundationError {
            case .contextWindowExceeded:
                errorType = "context_length_exceeded"
                status = .badRequest
            case .guardrailViolation:
                errorType = "content_policy_violation"
                status = .badRequest
            case .schemaConversionFailed:
                errorType = "invalid_request_error"
                status = .badRequest
            default:
                errorType = "foundation_model_error"
                status = .serviceUnavailable
            }
            let error = OpenAIError(
                message: foundationError.localizedDescription,
                type: errorType
            )
            return try await createErrorResponse(req: req, error: error, status: status)

        } catch {
            req.logger.error("Unexpected error: \(error)")
            let error = OpenAIError(
                message: "Internal server error occurred",
                type: "internal_error"
            )
            return try await createErrorResponse(req: req, error: error, status: .internalServerError)
        }
    }
    
    private func createSuccessResponse(req: Request, response: ChatCompletionResponse) async throws -> Response {
        let httpResponse = Response(status: .ok)
        httpResponse.headers.add(name: .contentType, value: "application/json")
        httpResponse.headers.add(name: .accessControlAllowOrigin, value: "*")
        try httpResponse.content.encode(response)
        return httpResponse
    }
    
    private func createErrorResponse(req: Request, error: OpenAIError, status: HTTPStatus) async throws -> Response {
        let httpResponse = Response(status: status)
        httpResponse.headers.add(name: .contentType, value: "application/json")
        httpResponse.headers.add(name: .accessControlAllowOrigin, value: "*")
        try httpResponse.content.encode(error)
        return httpResponse
    }

    private static func describeDecodingError(_ error: DecodingError) -> String {
        switch error {
        case .keyNotFound(let key, _):
            return "Missing required field '\(key.stringValue)'"
        case .typeMismatch(_, let context),
             .valueNotFound(_, let context),
             .dataCorrupted(let context):
            return context.debugDescription
        @unknown default:
            return "The JSON request could not be decoded"
        }
    }
    
    // Foundation Models may deliver the entire answer in a single update.
    // Report end-to-end output throughput when there is no measurable decode window.
    static func streamDurations(started: Date, first: Date?, last: Date?, ended: Date) -> (Double, Double) {
        let elapsed = max(0, ended.timeIntervalSince(started))
        guard let first, let last else { return (elapsed, 0) }
        guard last.timeIntervalSince(first) >= 0.01 else { return (0, elapsed) }
        return (max(0, first.timeIntervalSince(started)), last.timeIntervalSince(first))
    }

    private func estimateTokens(for messages: [Message]) -> Int {
        let totalText = messages.map { $0.textContent }.joined(separator: " ")
        return estimateTokens(for: totalText)
    }

    private func estimateTokens(for text: String) -> Int {
        // GPT-Style estimation based on OpenAI's rough estimates:
        // - 1 token ≈ 4 characters of English text
        // - 1 token ≈ ¾ words
        // - 100 tokens ≈ 75 words

        let wordCount = text.components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }.count

        // Use the more conservative estimate
        let charBasedTokens = Double(text.count) / 4.0
        let wordBasedTokens = Double(wordCount) / 0.75

        return Int(max(charBasedTokens, wordBasedTokens))
    }

    /// Merge CLI stop sequences (comma-separated) with API request stop sequences.
    /// Returns nil if no stop sequences are specified.
    private func mergeStopSequences(cliStop: String?, apiStop: [String]?) -> [String]? {
        var merged: [String] = []
        if let cliStopString = cliStop {
            let cliArray = cliStopString.split(separator: ",").map { String($0.trimmingCharacters(in: .whitespaces)) }
            merged.append(contentsOf: cliArray)
        }
        if let apiArray = apiStop {
            merged.append(contentsOf: apiArray)
        }
        guard !merged.isEmpty else { return nil }
        // Remove duplicates while preserving order
        var seen = Set<String>()
        return merged.filter { seen.insert($0).inserted }
    }

    private func createStreamingResponse(req: Request, chatRequest: ChatCompletionRequest, processedMessages: [Message], foundationService: FoundationModelService) async throws -> Response {
        let httpResponse = Response(status: .ok)
        httpResponse.headers.add(name: .contentType, value: "text/event-stream")
        httpResponse.headers.add(name: .cacheControl, value: "no-cache")
        httpResponse.headers.add(name: .connection, value: "keep-alive")
        httpResponse.headers.add(name: "Access-Control-Allow-Origin", value: "*")
        httpResponse.headers.add(name: "Access-Control-Allow-Headers", value: "Content-Type")
        httpResponse.headers.add(name: "X-Accel-Buffering", value: "no")

        let streamId = UUID().uuidString
        // T1.4/T1.5: Capture inflight registry + request id for cancellation hook.
        let inflightRegistry = req.application.inflightRegistry
        let streamReqId = req.afmRequestID
        // Register the cancel hook BEFORE the asyncStream closure spawns the
        // body Task — closes the cancel-arrives-too-early race. (T1.4/T1.5 fix)
        let cancelHandle = CancellableTaskHandle()
        let requestRegistration: InflightRequestRegistry.Registration?
        if !streamReqId.isEmpty {
            requestRegistration = await inflightRegistry.register(
                id: streamReqId,
                conversation: req.headers.first(name: "X-Conversation-Id"),
                streamKey: req.headers.first(name: "X-AFM-Stream-Key"),
                cancel: { cancelHandle.cancel() }
            )
            guard requestRegistration != nil else { throw Abort(.serviceUnavailable, reason: "Server is shutting down") }
        } else {
            requestRegistration = nil
        }

        httpResponse.body = .init(asyncStream: { writer in
            let bodyTask = Task<Void, Never> {
            let connectionToken = telemetry.connectionOpened()
            defer { telemetry.connectionClosed(connectionToken) }
            let encoder = JSONEncoder()
            var fullStreamedContent = ""

            do {
                // Use temperature from API request if provided, otherwise use CLI parameter
                let effectiveTemperature = chatRequest.temperature ?? self.temperature
                let effectiveRandomness = self.randomness
                let effectiveStop = self.mergeStopSequences(cliStop: self.stop, apiStop: chatRequest.stop)

                // Use native streaming — guided if json_schema + strict, otherwise normal
                let promptStartTime = Date()
                let stream: AsyncThrowingStream<String, Error>
                if let jsonSchema = self.hasStrictJsonSchema(chatRequest) {
                    stream = foundationService.generateGuidedStreamingResponse(
                        for: processedMessages,
                        jsonSchema: jsonSchema,
                        temperature: effectiveTemperature,
                        randomness: effectiveRandomness,
                        maxTokens: chatRequest.effectiveMaxTokens,
                        stop: effectiveStop
                    )
                } else {
                    stream = foundationService.generateNativeStreamingResponse(
                        for: processedMessages,
                        temperature: effectiveTemperature,
                        randomness: effectiveRandomness,
                        maxTokens: chatRequest.effectiveMaxTokens,
                        stop: effectiveStop
                    )
                }

                var isFirst = true
                var completionTokens = 0
                var firstTokenTime: Date? = nil
                var lastTokenTime: Date?

                for try await chunk in stream {
                    try Task.checkCancellation()
                    if !chunk.isEmpty {
                        lastTokenTime = Date()
                        if firstTokenTime == nil { firstTokenTime = lastTokenTime }
                    }

                    let streamChunk = ChatCompletionStreamResponse(
                        id: streamId,
                        model: chatRequest.model ?? "foundation",
                        content: chunk,
                        isFirst: isFirst
                    )
                    isFirst = false
                    completionTokens += self.estimateTokens(for: chunk)
                    if self.veryVerbose {
                        fullStreamedContent += chunk
                    }

                    let chunkData = try encoder.encode(streamChunk)
                    if let jsonString = String(data: chunkData, encoding: .utf8) {
                        try await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                    }
                }

                try Task.checkCancellation()
                let (promptTime, completionTime) = Self.streamDurations(
                    started: promptStartTime, first: firstTokenTime, last: lastTokenTime, ended: Date())
                let promptTokens = self.estimateTokens(for: processedMessages)

                let usage = StreamUsage(
                    promptTokens: promptTokens,
                    completionTokens: completionTokens,
                    completionTime: completionTime,
                    promptTime: promptTime
                )
                let effectiveMaxTokens = chatRequest.effectiveMaxTokens ?? 2000
                let finishReason = completionTokens >= effectiveMaxTokens ? "length" : "stop"

                // Build timings for webui tokens/sec display
                let timings = StreamTimings(
                    prompt_n: promptTokens,
                    prompt_ms: promptTime * 1000,
                    predicted_n: completionTokens,
                    predicted_ms: completionTime * 1000
                )

                // Send final chunk with metrics
                let finalChunk = ChatCompletionStreamResponse(
                    id: streamId,
                    model: chatRequest.model ?? "foundation",
                    content: "",
                    isFinished: true,
                    finishReason: finishReason,
                    usage: nil,
                    timings: nil
                )
                let finalData = try encoder.encode(finalChunk)
                if let jsonString = String(data: finalData, encoding: .utf8) {
                    try await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                }
                // Gate the usage chunk on stream_options.include_usage. (T1.2)
                if chatRequest.includeStreamingUsage {
                    let usageChunk = ChatCompletionStreamResponse(
                        id: streamId,
                        model: chatRequest.model ?? "foundation",
                        usage: usage,
                        timings: timings
                    )
                    let usageData = try encoder.encode(usageChunk)
                    if let jsonString = String(data: usageData, encoding: .utf8) {
                        try await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                    }
                    if self.veryVerbose {
                        req.logger.info("Foundation stream usage chunk: \(encodeJSON(usageChunk))")
                    }
                }
                if self.veryVerbose {
                    req.logger.info("Foundation full streamed response content: \(fullStreamedContent)")
                    req.logger.info("Foundation stream final usage: \(encodeJSON(usage))")
                    req.logger.info("Foundation stream final chunk: \(encodeJSON(finalChunk))")
                }

                // Send done marker
                try await writer.write(.buffer(.init(string: "data: [DONE]\n\n")))

                try await writer.write(.end)

            } catch {
                // Distinguish cooperative cancellation (T1.4/T1.5) from genuine
                // errors. Cancellation must NOT emit a "⚠️ Error" content chunk.
                let isCancellation = (error is CancellationError) || Task.isCancelled
                if isCancellation {
                    req.logger.info("Streaming cancelled")
                    let cancelledFinal = ChatCompletionStreamResponse(
                        id: streamId,
                        model: chatRequest.model ?? "foundation",
                        content: "",
                        isFinished: true,
                        finishReason: "cancelled"
                    )
                    if let data = try? encoder.encode(cancelledFinal),
                       let jsonString = String(data: data, encoding: .utf8) {
                        try? await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                    }
                } else {
                    req.logger.error("Streaming error: \(error)")

                    // Detect specific error types and provide user-friendly messages
                    let errorMessage: String

                    if let foundationError = error as? FoundationModelError {
                        switch foundationError {
                        case .contextWindowExceeded(let provided, let maximum):
                            errorMessage = "⚠️ **Context window exceeded**\n\nYour conversation has \(provided) tokens but the maximum is \(maximum).\n\nPlease start a new conversation or reduce the message length."
                        case .guardrailViolation(let message):
                            errorMessage = "⚠️ **Content Policy Violation**\n\n\(message)\n\nPlease rephrase your request."
                        default:
                            errorMessage = "⚠️ **Error**\n\n\(foundationError.localizedDescription)"
                        }
                    } else {
                        let errorString = String(describing: error)
                        if errorString.contains("exceededContextWindowSize") || errorString.contains("context") && errorString.contains("exceeds") {
                            errorMessage = "⚠️ **Context window exceeded**\n\nThe conversation is too long. Apple Foundation Models has a 4096 token limit.\n\nPlease start a new conversation."
                        } else if errorString.contains("guardrailViolation") || errorString.contains("unsafe content") {
                            errorMessage = "⚠️ **Content Policy Violation**\n\nYour request was blocked due to content policy restrictions.\n\nPlease rephrase your request."
                        } else {
                            errorMessage = "⚠️ **Error**\n\n\(error.localizedDescription)"
                        }
                    }

                    // Send error as visible content in the chat (so user sees it)
                    let errorChunk = ChatCompletionStreamResponse(
                        id: streamId,
                        model: chatRequest.model ?? "foundation",
                        content: errorMessage,
                        isFirst: true
                    )
                    if let errorData = try? encoder.encode(errorChunk),
                       let jsonString = String(data: errorData, encoding: .utf8) {
                        try? await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                    }

                    // Send final chunk to mark completion
                    let finalChunk = ChatCompletionStreamResponse(
                        id: streamId,
                        model: chatRequest.model ?? "foundation",
                        content: "",
                        isFinished: true
                    )
                    if let finalData = try? encoder.encode(finalChunk),
                       let jsonString = String(data: finalData, encoding: .utf8) {
                        try? await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                    }
                }

                // Send [DONE] marker to properly terminate the stream
                try? await writer.write(.buffer(.init(string: "data: [DONE]\n\n")))
                try? await writer.write(.end)
            }
            } // end bodyTask
            // T1.4/T1.5: Bridge bodyTask into the pre-registered cancel handle,
            // await completion, then release.
            cancelHandle.assign(bodyTask)
            _ = await bodyTask.value
            if !streamReqId.isEmpty {
                await inflightRegistry.release(
                    id: streamReqId,
                    registration: requestRegistration
                )
            }
        })

        return httpResponse
    }

    /// Stream extracted content directly to the client, bypassing the Foundation Model.
    /// Used for Vision OCR and Speech transcription results.
    private func createBypassStreamingResponse(req: Request, chatRequest: ChatCompletionRequest, content: String) async throws -> Response {
        let httpResponse = Response(status: .ok)
        httpResponse.headers.add(name: .contentType, value: "text/event-stream")
        httpResponse.headers.add(name: .cacheControl, value: "no-cache")
        httpResponse.headers.add(name: .connection, value: "keep-alive")
        httpResponse.headers.add(name: "Access-Control-Allow-Origin", value: "*")
        httpResponse.headers.add(name: "Access-Control-Allow-Headers", value: "Content-Type")
        httpResponse.headers.add(name: "X-Accel-Buffering", value: "no")

        let streamId = UUID().uuidString
        let model = chatRequest.model ?? "foundation"

        httpResponse.body = .init(asyncStream: { writer in
            let connectionToken = telemetry.connectionOpened()
            defer { telemetry.connectionClosed(connectionToken) }
            let encoder = JSONEncoder()

            do {
                // Send content in a single chunk (extraction is already complete)
                let contentChunk = ChatCompletionStreamResponse(
                    id: streamId,
                    model: model,
                    content: content,
                    isFirst: true
                )
                let contentData = try encoder.encode(contentChunk)
                if let jsonString = String(data: contentData, encoding: .utf8) {
                    try await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                }

                // Send final chunk with finish_reason.  No usage chunk is
                // emitted: the Foundation Model was bypassed, so there are no
                // LLM tokens to report — matching `afm vision -f`, which
                // prints OCR text without any usage metrics.
                let finalChunk = ChatCompletionStreamResponse(
                    id: streamId,
                    model: model,
                    content: "",
                    isFinished: true,
                    finishReason: "stop"
                )
                let finalData = try encoder.encode(finalChunk)
                if let jsonString = String(data: finalData, encoding: .utf8) {
                    try await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
                }

                try await writer.write(.buffer(.init(string: "data: [DONE]\n\n")))
                try await writer.write(.end)
            } catch {
                req.logger.error("Vision streaming error: \(error)")
                try? await writer.write(.buffer(.init(string: "data: [DONE]\n\n")))
                try? await writer.write(.end)
            }
        })

        return httpResponse
    }

    /// Check if the request has a strict json_schema response format. When the
    /// request omits one, fall back to the server-level --guided-json schema (#103).
    func hasStrictJsonSchema(_ chatRequest: ChatCompletionRequest) -> ResponseJsonSchema? {
        Self.resolveStrictJsonSchema(
            requestFormat: chatRequest.responseFormat,
            serverDefault: defaultGuidedJsonSchema
        )
    }

    /// Pure resolver exposed for unit testing: per-request format wins, falls back
    /// to the server-level `--guided-json` default. Returns nil unless a strict
    /// json_schema is in effect. (#103)
    static func resolveStrictJsonSchema(
        requestFormat: ResponseFormat?,
        serverDefault: ResponseFormat?
    ) -> ResponseJsonSchema? {
        OpenAIResponseFormatPolicy.effectiveStrictJsonSchema(
            requestFormat: requestFormat,
            serverDefault: serverDefault
        )
    }

    private func encodeJSON<T: Encodable>(_ value: T) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(value),
              let text = String(data: data, encoding: .utf8) else {
            return "<json-encode-failed>"
        }
        return text
    }
    
    private func streamContentSmoothly(
        content: String,
        streamId: String,
        model: String,
        encoder: JSONEncoder,
        writer: any AsyncBodyStreamWriter,
        isFirst: inout Bool,
        completionTokens: inout Int
    ) async throws {
        // Handle code blocks specially to preserve formatting
        let codeBlockRanges = findCodeBlockRanges(in: content)
        var currentIndex = content.startIndex
        
        while currentIndex < content.endIndex {
            // Check if we're at the start of a code block
            if let codeBlockRange = codeBlockRanges.first(where: { $0.lowerBound == currentIndex }) {
                // Stream entire code block at once to preserve formatting
                let codeBlockContent = String(content[codeBlockRange])
                try await sendStreamChunk(
                    content: codeBlockContent,
                    streamId: streamId,
                    model: model,
                    encoder: encoder,
                    writer: writer,
                    isFirst: &isFirst,
                    completionTokens: &completionTokens
                )
                currentIndex = codeBlockRange.upperBound
                
                // Brief pause after code blocks
                try await Task.sleep(nanoseconds: 100_000_000) // 100ms
            } else {
                // Stream character by character or small tokens for smooth flow
                let remainingContent = String(content[currentIndex...])
                let nextChunk = getNextStreamingChunk(from: remainingContent, codeBlockRanges: codeBlockRanges, currentIndex: currentIndex, fullContent: content)
                
                if !nextChunk.isEmpty {
                    try await sendStreamChunk(
                        content: nextChunk,
                        streamId: streamId,
                        model: model,
                        encoder: encoder,
                        writer: writer,
                        isFirst: &isFirst,
                        completionTokens: &completionTokens
                    )
                    
                    // Natural streaming delay - varies based on content type
                    let delay = getStreamingDelay(for: nextChunk)
                    if delay > 0 {
                        try await Task.sleep(nanoseconds: delay)
                    }
                    
                    currentIndex = content.index(currentIndex, offsetBy: nextChunk.count)
                } else {
                    currentIndex = content.index(after: currentIndex)
                }
            }
        }
    }
    
    private func findCodeBlockRanges(in content: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var searchIndex = content.startIndex
        
        while searchIndex < content.endIndex {
            // Look for code block start
            if let startRange = content.range(of: "```", options: [], range: searchIndex..<content.endIndex) {
                // Find the end of this code block
                let afterStart = startRange.upperBound
                if let endRange = content.range(of: "```", options: [], range: afterStart..<content.endIndex) {
                    let fullRange = startRange.lowerBound..<endRange.upperBound
                    ranges.append(fullRange)
                    searchIndex = endRange.upperBound
                } else {
                    // No closing ```, treat rest as code block
                    ranges.append(startRange.lowerBound..<content.endIndex)
                    break
                }
            } else {
                break
            }
        }
        
        return ranges
    }
    
    private func getNextStreamingChunk(from content: String, codeBlockRanges: [Range<String.Index>], currentIndex: String.Index, fullContent: String) -> String {
        // Don't break if we're inside a code block
        if codeBlockRanges.contains(where: { $0.contains(currentIndex) }) {
            return ""
        }
        
        // For smooth streaming, send 1-3 characters at a time, preferring word boundaries
        let maxChunkSize = 3
        let chunkSize = min(maxChunkSize, content.count)
        
        if chunkSize > 1 {
            // Try to break at word boundaries when possible
            let endIndex = content.index(content.startIndex, offsetBy: chunkSize)
            if endIndex < content.endIndex {
                let nextChar = content[endIndex]
                if nextChar.isWhitespace || nextChar.isPunctuation {
                    // Good place to break
                    return String(content.prefix(chunkSize))
                }
                // Look backwards for a space within the chunk
                for i in (1..<chunkSize).reversed() {
                    let testIndex = content.index(content.startIndex, offsetBy: i)
                    if content[testIndex].isWhitespace {
                        return String(content.prefix(i + 1))
                    }
                }
            }
        }
        
        // Fallback to single characters for very smooth streaming
        return chunkSize > 0 ? String(content.prefix(1)) : ""
    }
    
    private func getStreamingDelay(for chunk: String) -> UInt64 {
        // Variable delay based on content type for natural feel
        if chunk.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return 10_000_000 // 10ms for whitespace
        }
        
        if chunk.contains("\n") {
            return 50_000_000 // 50ms for line breaks
        }
        
        if chunk.hasSuffix(".") || chunk.hasSuffix("!") || chunk.hasSuffix("?") {
            return 80_000_000 // 80ms for sentence endings
        }
        
        if chunk.hasSuffix(",") || chunk.hasSuffix(";") || chunk.hasSuffix(":") {
            return 40_000_000 // 40ms for punctuation
        }
        
        // Base delay for regular characters - very fast for smooth flow
        return 15_000_000 // 15ms
    }
    
    private func sendStreamChunk(
        content: String,
        streamId: String,
        model: String,
        encoder: JSONEncoder,
        writer: any AsyncBodyStreamWriter,
        isFirst: inout Bool,
        completionTokens: inout Int
    ) async throws {
        let streamChunk = ChatCompletionStreamResponse(
            id: streamId,
            model: model,
            content: content,
            isFirst: isFirst
        )
        isFirst = false
        completionTokens += estimateTokens(for: content)
        
        let chunkData = try encoder.encode(streamChunk)
        if let jsonString = String(data: chunkData, encoding: .utf8) {
            try await writer.write(.buffer(.init(string: "data: \(jsonString)\n\n")))
        }
    }
    
    private func smartChunkContent(_ content: String) -> [String] {
        var chunks: [String] = []
        var currentChunk = ""
        var inCodeBlock = false
        // Note: inInlineCode and codeBlockMarker reserved for future inline code detection
        
        let lines = content.components(separatedBy: .newlines)
        
        for line in lines {
            let trimmedLine = line.trimmingCharacters(in: .whitespaces)
            
            // Detect code block start/end
            if trimmedLine.hasPrefix("```") {
                if !inCodeBlock {
                    // Starting a code block
                    inCodeBlock = true
                    // codeBlockMarker = trimmedLine // Reserved for future use
                    if !currentChunk.isEmpty {
                        chunks.append(currentChunk)
                        currentChunk = ""
                    }
                    currentChunk = line + "\n"
                } else if trimmedLine == "```" || trimmedLine.hasPrefix("```") {
                    // Ending a code block
                    currentChunk += line + "\n"
                    chunks.append(currentChunk)
                    currentChunk = ""
                    inCodeBlock = false
                    // codeBlockMarker = "" // Reserved for future use
                } else {
                    // Inside code block
                    currentChunk += line + "\n"
                }
                continue
            }
            
            // If we're in a code block, just accumulate
            if inCodeBlock {
                currentChunk += line + "\n"
                continue
            }
            
            // For non-code content, check if we should chunk
            currentChunk += line
            if !line.isEmpty {
                currentChunk += "\n"
            }
            
            // Chunk on natural breaks (paragraphs, sentences) but preserve formatting
            if line.isEmpty || 
               line.hasSuffix(".") || 
               line.hasSuffix("!") || 
               line.hasSuffix("?") ||
               line.hasSuffix(":") ||
               currentChunk.count > 200 { // Fallback size limit
                
                if !currentChunk.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    chunks.append(currentChunk)
                    currentChunk = ""
                }
            }
        }
        
        // Add any remaining content
        if !currentChunk.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            chunks.append(currentChunk)
        }
        
        // If no good chunks were made, fall back to word-based chunking
        if chunks.isEmpty && !content.isEmpty {
            let words = content.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }
            let chunkSize = max(5, words.count / 8)
            
            for i in stride(from: 0, to: words.count, by: chunkSize) {
                let endIndex = min(i + chunkSize, words.count)
                let chunk = words[i..<endIndex].joined(separator: " ") + " "
                chunks.append(chunk)
            }
        }
        
        return chunks.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }
}
#else
/// Foundation Models is a compiler-gated provider. Older toolchains still
/// build the MLX server and return a clear error if its Foundation route is used.
struct ChatCompletionsController: RouteCollection {
    init(
        streamingEnabled: Bool = true,
        instructions: String = "You are a helpful assistant",
        adapter: String? = nil,
        temperature: Double? = nil,
        randomness: String? = nil,
        permissiveGuardrails: Bool,
        veryVerbose: Bool = false,
        stop: String? = nil,
        defaultGuidedJsonSchema: ResponseFormat? = nil,
        telemetry: AFMServerTelemetryAdapter = .standalone()
    ) {}

    func boot(routes: RoutesBuilder) throws {
        let v1 = routes.grouped("v1")
        v1.on(.POST, "chat", "completions", body: .collect(maxSize: "100mb"), use: unavailable)
    }

    func chatCompletions(req: Request) async throws -> Response {
        try await unavailable(req: req)
    }

    static func resolveStrictJsonSchema(
        requestFormat: ResponseFormat?,
        serverDefault: ResponseFormat?
    ) -> ResponseJsonSchema? {
        OpenAIResponseFormatPolicy.effectiveStrictJsonSchema(
            requestFormat: requestFormat,
            serverDefault: serverDefault
        )
    }

    private func unavailable(req: Request) async throws -> Response {
        throw Abort(
            .serviceUnavailable,
            reason: "Apple Foundation Models require the Swift 6.4 toolchain or newer."
        )
    }
}
#endif
