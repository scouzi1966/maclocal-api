@testable import AFMServer
import AFMKit
import XCTest

final class AFMKitMLXChatServingAdapterTests: XCTestCase {
    private typealias Frames = AFMKitMLXChatServingAdapter.MuseToolFrames

    func testOnlyOrdinaryMuseToolRequestsUseProviderRecipientParsing() {
        XCTAssertTrue(Frames.isNeeded(channels: .muse, hasTools: true, responseFormat: nil))
        XCTAssertFalse(Frames.isNeeded(channels: .muse, hasTools: false, responseFormat: nil))
        XCTAssertFalse(Frames.isNeeded(channels: .harmony, hasTools: true, responseFormat: nil))
        XCTAssertFalse(Frames.isNeeded(
            channels: .muse, hasTools: true, responseFormat: nil, preserveStructuralTags: true))
        for type in ["json_schema", "json_object"] {
            XCTAssertFalse(Frames.isNeeded(
                channels: .muse, hasTools: true, responseFormat: ResponseFormat(type: type)))
        }
    }

    func testTypedMuseTextAndReasoningRoundTripAcrossFragments() {
        var frames = Frames()
        var raw = frames.append("pri", to: .reasoning)
        raw += frames.append("vate", to: .reasoning)
        raw += frames.append("", to: .user)
        raw += frames.append("To", to: .user)
        raw += frames.append("kyo", to: .user)
        raw += frames.finish() ?? ""
        XCTAssertNil(frames.finish())
        XCTAssertEqual(raw, Frames.render(AFMModelResponse(text: "Tokyo", reasoning: "private")))
        let parsed = MLXChatCompletionsController.extractMuseResponseContent(from: raw)
        XCTAssertEqual(parsed.reasoning, "private")
        XCTAssertEqual(parsed.content, "Tokyo")
        XCTAssertEqual(Frames.render(AFMModelResponse(text: "42")), "to=user<|message|>42<|eom|>")
        XCTAssertEqual(Frames.render(AFMModelResponse()), "")
    }

    func testUsageFollowsToolEventsAndIncludesLateTimingMetadata() async throws {
        let call = AFMToolCall(id: "call_1", name: "weather", arguments: #"{"city":"Tokyo"}"#)
        let chunks = try await stream([
            .usage(AFMUsage(inputTokens: 7, cachedInputTokens: 3, outputTokens: 4)),
            .metadata(["promptTime": .number(0.25), "generateTime": .number(0.5)]),
            .toolCall(call: call, stage: .started),
            .toolCall(call: call, stage: .argumentsDelta(call.arguments)),
            .toolCall(call: call, stage: .completed),
            .completed(.toolCalls),
        ])
        XCTAssertEqual(chunks.compactMap(\.completionTokens), [4])
        XCTAssertEqual(chunks.last?.promptTokens, 7)
        XCTAssertEqual(chunks.last?.cachedTokens, 3)
        XCTAssertEqual(chunks.last?.promptTime, 0.25)
        XCTAssertEqual(chunks.last?.generateTime, 0.5)
        XCTAssertEqual(chunks.flatMap { $0.toolCalls ?? [] }.map(\.id), ["call_1"])
        XCTAssertEqual(chunks.flatMap { $0.toolCallDeltas ?? [] }.compactMap { $0.function?.arguments },
                       [call.arguments])
    }

    func testFinalUsageSnapshotSurvivesNormalEndWithoutCompletionEvent() async throws {
        let chunks = try await stream([
            .usage(AFMUsage(inputTokens: 7, outputTokens: 2)),
            .responseText(action: .append, text: "OK", tokenCount: 1),
            .usage(AFMUsage(inputTokens: 7, outputTokens: 3)),
        ])
        XCTAssertEqual(chunks.map(\.text).joined(), "OK")
        XCTAssertEqual(chunks.compactMap(\.completionTokens), [3])
        XCTAssertEqual(chunks.last?.promptTokens, 7)
    }

    private func stream(_ events: [AFMGenerationEvent]) async throws -> [AFMServerStreamChunk] {
        let adapter = AFMKitMLXChatServingAdapter(
            model: AnyAFMModel(EventModel(events: events)), modelID: "test-model")
        let result = try await adapter.generateStreaming(
            model: "test-model", messages: [Message(role: "user", content: "weather")],
            temperature: nil, maxTokens: nil, topP: nil, repetitionPenalty: nil, topK: nil,
            minP: nil, presencePenalty: nil, seed: nil, logprobs: nil, topLogprobs: nil,
            tools: [RequestTool(type: "function", function: .init(
                name: "weather", description: nil, parameters: AnyCodable(["type": "object"]), strict: nil))],
            parallelToolCalls: nil, stop: nil, responseFormat: nil, chatTemplateKwargs: nil,
            preserveStructuralTags: false, requestId: nil)
        var chunks = [AFMServerStreamChunk]()
        for try await chunk in result.stream { chunks.append(chunk) }
        return chunks
    }

    private struct EventModel: AFMModel {
        let events: [AFMGenerationEvent]
        let descriptor = AFMModelDescriptor(
            providerID: "test", modelID: "test-model", displayName: "Event model",
            capabilities: [.text, .streaming, .toolCalling])

        func availability() async -> AFMModelAvailability { .available }

        func load(progress: (@Sendable (Double) -> Void)?) async throws -> AFMModelDescriptor {
            descriptor
        }

        func respond(to request: AFMRequest) async throws -> AFMModelResponse { AFMModelResponse() }

        func streamResponse(
            to request: AFMRequest
        ) -> AsyncThrowingStream<AFMGenerationEvent, Error> {
            AsyncThrowingStream { continuation in
                for event in events { continuation.yield(event) }
                continuation.finish()
            }
        }
    }
}
