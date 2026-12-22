import Vapor
import AFMKit
import AFMKitMLX
import Foundation
import os

struct BatchCompletionsController: RouteCollection {
    /// Maximum requests allowed in a single SSE multiplex batch.
    private static let maxBatchSize = 64
    /// Match the ordinary chat endpoint's bounded admission wait. Serial-only
    /// models must queue batch members instead of rejecting every sibling.
    private static let slotQueueTimeout: TimeInterval = 240

    private let service: any AFMChatServing
    private let modelID: String
    private let temperature: Double?
    private let topP: Double?
    private let maxTokens: Int?
    private let repetitionPenalty: Double?
    private let topK: Int?
    private let minP: Double?
    private let presencePenalty: Double?
    private let seed: Int?
    private let maxLogprobs: Int

    init(
        service: any AFMChatServing,
        modelID: String,
        temperature: Double? = nil,
        topP: Double? = nil,
        maxTokens: Int? = nil,
        repetitionPenalty: Double? = nil,
        topK: Int? = nil,
        minP: Double? = nil,
        presencePenalty: Double? = nil,
        seed: Int? = nil,
        maxLogprobs: Int = 20
    ) {
        self.service = service
        self.modelID = modelID
        self.temperature = temperature
        self.topP = topP
        self.maxTokens = maxTokens
        self.repetitionPenalty = repetitionPenalty
        self.topK = topK
        self.minP = minP
        self.presencePenalty = presencePenalty
        self.seed = seed
        self.maxLogprobs = maxLogprobs
    }

    func boot(routes: RoutesBuilder) throws {
        let v1 = routes.grouped("v1")
        v1.on(.POST, "batch", "completions", body: .collect(maxSize: "100mb"), use: batchCompletions)
    }

    func batchCompletions(req: Request) async throws -> Response {
        let batchReq = try req.content.decode(BatchCompletionRequest.self)

        // Validation
        guard !batchReq.requests.isEmpty else {
            throw Abort(.badRequest, reason: "Batch must contain at least one request")
        }
        guard batchReq.requests.count <= Self.maxBatchSize else {
            throw Abort(.badRequest, reason: "Batch size exceeds maximum of \(Self.maxBatchSize) requests")
        }

        let ids = batchReq.requests.map(\.customId)
        guard ids.allSatisfy({ !$0.isEmpty }) else {
            throw Abort(.badRequest, reason: "All requests must have a non-empty custom_id")
        }
        guard Set(ids).count == ids.count else {
            throw Abort(.badRequest, reason: "Duplicate custom_id values")
        }

        // Auto-promote if needed
        let registry = req.inflightRegistry
        try await registry.untilShutdown {
            try await self.service.ensureBatchMode(concurrency: batchReq.requests.count)
        }

        let response = Response(status: .ok)
        response.headers.replaceOrAdd(name: .contentType, value: "text/event-stream")
        response.headers.replaceOrAdd(name: .cacheControl, value: "no-cache")
        response.headers.replaceOrAdd(name: "X-Accel-Buffering", value: "no")
        response.headers.add(name: .accessControlAllowOrigin, value: "*")

        // Grammar constraint header: check if any request has strict tools/schema
        // Apply server-level --guided-json default for requests without response_format (#97)
        let anyStrict = batchReq.requests.contains { item in
            service.shouldDowngradeGrammarConstraints(
                responseFormat: service.effectiveResponseFormat(requestFormat: item.body.responseFormat),
                tools: item.body.tools
            )
        }
        if anyStrict {
            response.headers.add(name: "X-Grammar-Constraints", value: "downgraded")
        }

        let svc = service
        let mdlID = modelID
        let temp = temperature
        let tp = topP
        let mt = maxTokens
        let rp = repetitionPenalty
        let tk = topK
        let mp = minP
        let pp = presencePenalty
        let sd = seed

        let writeStream: @Sendable (any AsyncBodyStreamWriter) async -> Void = { writer in
            let encoder = JSONEncoder()
            // Per-request streams feed into a shared async channel. A writer
            // failure escapes the throwing group so queued/generating child
            // requests are cancelled when the client disconnects.
            let (mergedStream, mergedContinuation) = AsyncStream<String>.makeStream()

            do {
                try await withThrowingTaskGroup(of: Void.self) { group in
                    let activeCount = OSAllocatedUnfairLock(initialState: batchReq.requests.count)

                    for item in batchReq.requests {
                        group.addTask {
                            await self.processRequest(
                                item: item,
                                service: svc,
                                modelID: mdlID,
                                temperature: temp,
                                topP: tp,
                                maxTokens: mt,
                                repetitionPenalty: rp,
                                topK: tk,
                                minP: mp,
                                presencePenalty: pp,
                                seed: sd,
                                encoder: encoder,
                                continuation: mergedContinuation,
                                activeCount: activeCount
                            )
                        }
                    }

                    // Writer task: read from merged stream and write to SSE
                    group.addTask {
                        for await sseData in mergedStream {
                            try await writer.write(.buffer(.init(string: sseData)))
                        }
                        // Write final DONE
                        try await writer.write(.buffer(.init(string: "data: [DONE]\n\n")))
                        try await writer.write(.end)
                    }

                    try await group.waitForAll()
                }
            } catch {
                mergedContinuation.finish()
                try? await writer.write(.end)
            }
        }
        response.body = .init(asyncStream: { writer in
            defer { svc.releaseBatchReference() }
            do {
                try await registry.untilShutdown { await writeStream(writer) }
            } catch {
                try? await writer.write(.end)
            }
        })

        return response
    }

    private func processRequest(
        item: BatchRequestItem,
        service: any AFMChatServing,
        modelID: String,
        temperature: Double?,
        topP: Double?,
        maxTokens: Int?,
        repetitionPenalty: Double?,
        topK: Int?,
        minP: Double?,
        presencePenalty: Double?,
        seed: Int?,
        encoder: JSONEncoder,
        continuation: AsyncStream<String>.Continuation,
        activeCount: OSAllocatedUnfairLock<Int>
    ) async {
        let chatReq = item.body
        let customId = item.customId
        let isStreaming = chatReq.stream ?? false

        do {
            guard await service.waitForSlot(timeout: Self.slotQueueTimeout) else {
                guard !Task.isCancelled else {
                    decrementAndFinishIfDone(activeCount: activeCount, continuation: continuation)
                    return
                }
                let errorEvent = makeErrorEvent(customId: customId, message: "Server at capacity", type: "server_error", encoder: encoder)
                continuation.yield(errorEvent)
                decrementAndFinishIfDone(activeCount: activeCount, continuation: continuation)
                return
            }
            var reservationTransferred = false
            defer {
                if !reservationTransferred {
                    service.releaseSlot()
                }
            }
            try Task.checkCancellation()

            let effectiveModel = service.normalizeModel(chatReq.model ?? modelID)
            let effectiveMaxTokens = chatReq.effectiveMaxTokens ?? maxTokens ?? Int.max
            // Apply server-level --guided-json default when request omits response_format (#97)
            let effectiveResponseFormat = service.effectiveResponseFormat(requestFormat: chatReq.responseFormat)

            let streamResult = try await service.generateStreaming(
                model: effectiveModel,
                messages: chatReq.messages,
                temperature: chatReq.temperature ?? temperature,
                maxTokens: effectiveMaxTokens,
                topP: chatReq.topP ?? topP,
                repetitionPenalty: chatReq.effectiveRepetitionPenalty ?? repetitionPenalty,
                topK: chatReq.topK ?? topK,
                minP: chatReq.minP ?? minP,
                presencePenalty: chatReq.presencePenalty ?? presencePenalty,
                seed: chatReq.seed ?? seed,
                logprobs: chatReq.logprobs,
                topLogprobs: chatReq.topLogprobs,
                tools: chatReq.tools,
                parallelToolCalls: chatReq.parallelToolCalls,
                stop: chatReq.stop,
                responseFormat: effectiveResponseFormat,
                chatTemplateKwargs: chatReq.effectiveChatTemplateKwargs,
                preserveStructuralTags: false,
                requestId: nil
            )
            reservationTransferred = service.generatedStreamOwnsSlotReservation

            let extractThinking = streamResult.thinkStartTag != nil
            let thinkStart = streamResult.thinkStartTag ?? "<think>"
            let thinkEnd = streamResult.thinkEndTag ?? "</think>"
            let responseChannelFormat = service.responseChannelFormat

            if isStreaming {
                // Emit streaming chunks tagged with custom_id
                // Includes per-chunk think extraction, logprobs, and tool call deltas
                let completionId = "chatcmpl-\(UUID().uuidString.lowercased().prefix(12))"
                var tokenCount = 0
                var promptTokens = streamResult.promptTokens
                var hasToolCalls = false
                var fullText = ""
                let deferStructuredOutputContent =
                    OpenAIResponseFormatPolicy.requiresStructuredOutputSanitization(effectiveResponseFormat)

                // Think extraction state
                var thinkBuffer = ""
                var insideThinkBlock = false
                var harmonyBuffer = ""
                var harmonyState = MLXChatCompletionsController.HarmonyState()
                var museBuffer = ""
                var museState = MLXChatCompletionsController.MuseResponseChannelState(
                    structuredOutput: deferStructuredOutputContent
                )

                for try await chunk in streamResult.stream {
                    tokenCount += 1
                    if responseChannelFormat != .muse { fullText += chunk.text }

                    var event: [String: Any] = [
                        "custom_id": customId,
                        "id": completionId,
                        "object": "chat.completion.chunk",
                        "created": Int(Date().timeIntervalSince1970),
                        "model": effectiveModel,
                    ]

                    var delta: [String: Any] = [:]
                    if tokenCount == 1 { delta["role"] = "assistant" }

                    // Response-channel extraction on each chunk. Some model templates
                    // carry reasoning/content channels outside `<think>` tags.
                    if responseChannelFormat == .harmony && !chunk.text.isEmpty {
                        harmonyBuffer += chunk.text
                        let extracted = MLXChatCompletionsController.extractHarmonyChannels(
                            buffer: &harmonyBuffer,
                            state: &harmonyState
                        )
                        if let reasoning = extracted.reasoning {
                            delta["reasoning_content"] = reasoning
                        }
                        if !deferStructuredOutputContent,
                           let content = extracted.content, !content.isEmpty {
                            delta["content"] = content
                        }
                    } else if responseChannelFormat == .muse && !chunk.text.isEmpty {
                        museBuffer += chunk.text
                        let extracted = MLXChatCompletionsController.extractMuseResponseChannels(
                            buffer: &museBuffer,
                            state: &museState
                        )
                        if let reasoning = extracted.reasoning {
                            delta["reasoning_content"] = reasoning
                        }
                        if let content = extracted.content, !content.isEmpty {
                            if deferStructuredOutputContent {
                                fullText += content
                            } else {
                                delta["content"] = content
                            }
                        }
                    } else if extractThinking && !chunk.text.isEmpty {
                        thinkBuffer += chunk.text
                        let extracted = MLXChatCompletionsController.extractThinkTags(
                            buffer: &thinkBuffer,
                            insideThinkBlock: &insideThinkBlock,
                            startTag: thinkStart,
                            endTag: thinkEnd
                        )
                        if let reasoning = extracted.reasoning {
                            delta["reasoning_content"] = reasoning
                        }
                        if !deferStructuredOutputContent,
                           let content = extracted.content, !content.isEmpty {
                            delta["content"] = content
                        }
                    } else if !chunk.text.isEmpty && !deferStructuredOutputContent {
                        delta["content"] = chunk.text
                    }

                    // Tool call deltas
                    if let deltas = chunk.toolCallDeltas {
                        var tcArray: [[String: Any]] = []
                        for d in deltas {
                            var tc: [String: Any] = ["index": d.index]
                            var fn: [String: Any] = [:]
                            if let name = d.function?.name { fn["name"] = name }
                            if let args = d.function?.arguments { fn["arguments"] = args }
                            if !fn.isEmpty { tc["function"] = fn }
                            if let id = d.id { tc["id"] = id }
                            if let type = d.type { tc["type"] = type }
                            tcArray.append(tc)
                        }
                        delta["tool_calls"] = tcArray
                        hasToolCalls = true
                    }

                    // Logprobs
                    if let lps = chunk.logprobs {
                        let choiceLogprobs = MLXChatCompletionsController.buildChoiceLogprobs(lps)
                        if let clp = choiceLogprobs, let content = clp.content {
                            event["logprobs"] = ["content": content.map { lp in
                                ["token": lp.token, "logprob": lp.logprob, "bytes": lp.bytes as Any, "top_logprobs": lp.topLogprobs.map { t in
                                    ["token": t.token, "logprob": t.logprob, "bytes": t.bytes as Any] as [String: Any]
                                }] as [String: Any]
                            }]
                        }
                    }

                    var choiceDict: [String: Any] = ["index": 0, "delta": delta]

                    if chunk.completionTokens != nil || museState.stopReached {
                        // Final chunk with usage
                        if !deferStructuredOutputContent && responseChannelFormat == .harmony && !harmonyBuffer.isEmpty {
                            let remaining = MLXChatCompletionsController.extractHarmonyChannels(
                                buffer: &harmonyBuffer,
                                state: &harmonyState
                            )
                            if let r = remaining.reasoning {
                                let existing = delta["reasoning_content"] as? String ?? ""
                                delta["reasoning_content"] = existing + r
                            }
                            if let c = remaining.content, !c.isEmpty {
                                let existing = delta["content"] as? String ?? ""
                                delta["content"] = existing + c
                            }
                            if !harmonyBuffer.isEmpty {
                                switch harmonyState.channel {
                                case .analysis:
                                    let existing = delta["reasoning_content"] as? String ?? ""
                                    delta["reasoning_content"] = existing + harmonyBuffer
                                case .final:
                                    let existing = delta["content"] as? String ?? ""
                                    delta["content"] = existing + harmonyBuffer
                                default:
                                    break
                                }
                                harmonyBuffer = ""
                            }
                            choiceDict["delta"] = delta
                        }
                        if responseChannelFormat == .muse && !museBuffer.isEmpty {
                            let remaining = MLXChatCompletionsController.flushMuseResponseChannelRemainder(
                                buffer: &museBuffer,
                                state: &museState
                            )
                            if let r = remaining.reasoning {
                                let existing = delta["reasoning_content"] as? String ?? ""
                                delta["reasoning_content"] = existing + r
                            }
                            if let c = remaining.content, !c.isEmpty {
                                if deferStructuredOutputContent {
                                    fullText += c
                                } else {
                                    let existing = delta["content"] as? String ?? ""
                                    delta["content"] = existing + c
                                }
                            }
                            choiceDict["delta"] = delta
                        }
                        // Flush remaining think buffer
                        if extractThinking && responseChannelFormat == .none && !thinkBuffer.isEmpty {
                            insideThinkBlock = false
                            let flushed = MLXChatCompletionsController.extractThinkTags(
                                buffer: &thinkBuffer,
                                insideThinkBlock: &insideThinkBlock,
                                startTag: thinkStart,
                                endTag: thinkEnd
                            )
                            if let r = flushed.reasoning { delta["reasoning_content"] = r }
                            if !deferStructuredOutputContent,
                               let c = flushed.content, !c.isEmpty { delta["content"] = c }
                            // Flush any remaining buffer as content
                            if !deferStructuredOutputContent && !thinkBuffer.isEmpty {
                                let existing = delta["content"] as? String ?? ""
                                delta["content"] = existing + thinkBuffer
                                thinkBuffer = ""
                            }
                            choiceDict["delta"] = delta
                        }

                        if deferStructuredOutputContent && !hasToolCalls && chunk.toolCalls == nil {
                            let sanitized = OpenAIResponseFormatPolicy.sanitizeStructuredOutput(
                                fullText,
                                responseFormat: effectiveResponseFormat
                            )
                            if !sanitized.isEmpty {
                                delta["content"] = sanitized
                                choiceDict["delta"] = delta
                            }
                        }

                        choiceDict["finish_reason"] = (hasToolCalls || chunk.toolCalls != nil) ? "tool_calls" : "stop"
                        if let pt = chunk.promptTokens { promptTokens = pt }
                        // An explicit Muse turn boundary may precede the runtime's
                        // usage chunk. Never invent a count for a cancelled stream.
                        if let ct = chunk.completionTokens {
                            event["usage"] = [
                                "prompt_tokens": promptTokens,
                                "completion_tokens": ct,
                                "total_tokens": promptTokens + ct
                            ]
                        }
                    }

                    event["choices"] = [choiceDict]

                    if let jsonData = try? JSONSerialization.data(withJSONObject: event),
                       let jsonStr = String(data: jsonData, encoding: .utf8) {
                        continuation.yield("data: \(jsonStr)\n\n")
                    }
                    if museState.stopReached || (responseChannelFormat == .muse && chunk.completionTokens != nil) { break }
                }
            } else {
                // Non-streaming: use StreamCollector for full post-processing
                let collected = try await StreamCollector.collect(
                    from: streamResult,
                    extractThinking: extractThinking,
                    thinkStartTag: thinkStart,
                    thinkEndTag: thinkEnd,
                    maxTokens: effectiveMaxTokens,
                    responseChannelFormat: responseChannelFormat,
                    structuredOutput: OpenAIResponseFormatPolicy.requiresStructuredOutputSanitization(effectiveResponseFormat)
                )

                let choiceLogprobs = MLXChatCompletionsController.buildChoiceLogprobs(collected.logprobs)

                var message: [String: Any] = ["role": "assistant"]
                if let tc = collected.toolCalls, !tc.isEmpty {
                    message["content"] = NSNull()
                    message["tool_calls"] = tc.map { toolCall in
                        [
                            "id": toolCall.id,
                            "type": toolCall.type,
                            "function": [
                                "name": toolCall.function.name,
                                "arguments": toolCall.function.arguments
                            ]
                        ] as [String: Any]
                    }
                } else {
                    message["content"] = OpenAIResponseFormatPolicy.sanitizeStructuredOutput(
                        collected.content ?? "",
                        responseFormat: effectiveResponseFormat
                    )
                    if let reasoning = collected.reasoningContent {
                        message["reasoning_content"] = reasoning
                    }
                }

                var choiceDict: [String: Any] = [
                    "index": 0,
                    "message": message,
                    "finish_reason": collected.finishReason
                ]

                if let clp = choiceLogprobs {
                    choiceDict["logprobs"] = ["content": clp.content?.map { lp in
                        ["token": lp.token, "logprob": lp.logprob, "bytes": lp.bytes as Any, "top_logprobs": lp.topLogprobs.map { t in
                            ["token": t.token, "logprob": t.logprob, "bytes": t.bytes as Any] as [String: Any]
                        }] as [String: Any]
                    } as Any]
                }

                let event: [String: Any] = [
                    "custom_id": customId,
                    "object": "chat.completion",
                    "id": "chatcmpl-\(UUID().uuidString.lowercased().prefix(12))",
                    "created": Int(Date().timeIntervalSince1970),
                    "model": effectiveModel,
                    "choices": [choiceDict],
                    "usage": [
                        "prompt_tokens": collected.promptTokens,
                        "completion_tokens": collected.completionTokens,
                        "total_tokens": collected.promptTokens + collected.completionTokens
                    ]
                ]

                if let jsonData = try? JSONSerialization.data(withJSONObject: event),
                   let jsonStr = String(data: jsonData, encoding: .utf8) {
                    continuation.yield("data: \(jsonStr)\n\n")
                }
            }
        } catch {
            let errorEvent = makeErrorEvent(customId: customId, message: error.localizedDescription, type: "server_error", encoder: encoder)
            continuation.yield(errorEvent)
        }

        decrementAndFinishIfDone(activeCount: activeCount, continuation: continuation)
    }

    private func makeErrorEvent(customId: String, message: String, type: String, encoder: JSONEncoder) -> String {
        let event: [String: Any] = [
            "custom_id": customId,
            "object": "batch.error",
            "error": ["message": message, "type": type]
        ]
        if let data = try? JSONSerialization.data(withJSONObject: event),
           let str = String(data: data, encoding: .utf8) {
            return "data: \(str)\n\n"
        }
        return "data: {\"custom_id\":\"\(customId)\",\"object\":\"batch.error\",\"error\":{\"message\":\"Internal error\",\"type\":\"server_error\"}}\n\n"
    }

    private func decrementAndFinishIfDone(activeCount: OSAllocatedUnfairLock<Int>, continuation: AsyncStream<String>.Continuation) {
        let remaining = activeCount.withLock { count -> Int in
            count -= 1
            return count
        }
        if remaining == 0 {
            continuation.finish()
        }
    }
}
