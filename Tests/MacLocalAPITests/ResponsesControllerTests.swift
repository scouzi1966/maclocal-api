import XCTest
import Vapor
import XCTVapor

@testable import AFMServer

final class ResponsesControllerTests: XCTestCase {
    private var app: Application!

    override func setUp() async throws {
        app = try await Application.make(.testing)
    }

    override func tearDown() async throws {
        try await app.asyncShutdown()
    }

    func testChatAdaptersPreserveRequestIDForCancellation() async throws {
        app.middleware.use(RequestIDMiddleware())
        let chat: @Sendable (Request) async throws -> Response = { request in
            XCTAssertEqual(request.afmRequestID, "test-shutdown")
            throw Abort(.serviceUnavailable, reason: "Server is shutting down")
        }
        try app.register(collection: ResponsesController(defaultModelID: "test-model", chatHandler: chat))
        try app.register(collection: MessagesController(model: "test-model", chatHandler: chat))
        var headers = HTTPHeaders()
        headers.contentType = .json
        headers.add(name: "X-Request-ID", value: "test-shutdown")
        for (path, body) in [
            ("/v1/responses", #"{"input":"hello"}"#),
            ("/v1/messages", #"{"max_tokens":16,"messages":[{"role":"user","content":"hello"}]}"#)
        ] {
            try await app.testable(method: .running(port: 0)).test(
                .POST, path, headers: headers, body: ByteBuffer(string: body)
            ) { response async in
                XCTAssertEqual(response.status, .serviceUnavailable)
            }
        }
    }

    func testNonStreamingResponseTranslatesVisionInputAndUsage() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "I see a red square.")

        let body = #"""
        {
          "model":"test-model",
          "input":[{"role":"user","content":[
            {"type":"input_text","text":"What is shown?"},
            {"type":"input_image","image_url":"data:image/png;base64,ZmFrZQ=="}
          ]}],
          "max_output_tokens":32
        }
        """#

        try await post(body) { response in
            XCTAssertEqual(response.status, .ok)
            let json = try Self.json(response.body.string)
            XCTAssertEqual(json["object"] as? String, "response")
            XCTAssertEqual(json["status"] as? String, "completed")
            XCTAssertEqual(json["model"] as? String, "test-model")
            let output = try XCTUnwrap(json["output"] as? [[String: Any]])
            let content = try XCTUnwrap(output.last?["content"] as? [[String: Any]])
            XCTAssertEqual(content.first?["text"] as? String, "I see a red square.")
            let usage = try XCTUnwrap(json["usage"] as? [String: Any])
            XCTAssertEqual(usage["input_tokens"] as? Int, 7)
            XCTAssertEqual(usage["output_tokens"] as? Int, 5)
        }

        let lastRecorded = await recorder.last()
        let recorded = try XCTUnwrap(lastRecorded)
        let chatBody = recorded.foundationObject
        XCTAssertEqual(chatBody["stream"] as? Bool, false)
        XCTAssertEqual(chatBody["max_tokens"] as? Int, 32)
        let messages = try XCTUnwrap(chatBody["messages"] as? [[String: Any]])
        let parts = try XCTUnwrap(messages.last?["content"] as? [[String: Any]])
        XCTAssertEqual(parts.last?["type"] as? String, "image_url")
        let imageURL = try XCTUnwrap(parts.last?["image_url"] as? [String: Any])
        XCTAssertEqual(imageURL["url"] as? String, "data:image/png;base64,ZmFrZQ==")
    }

    func testReasoningEffortNoneDisablesChatTemplateThinking() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "hello")

        try await post(#"{"input":"Say hello","reasoning":{"effort":"none"}}"#) { response in
            XCTAssertEqual(response.status, .ok)
        }

        let lastRecorded = await recorder.last()
        let chatBody = try XCTUnwrap(lastRecorded).foundationObject
        XCTAssertEqual(chatBody["reasoning_effort"] as? String, "none")
        let template = try XCTUnwrap(chatBody["chat_template_kwargs"] as? [String: Any])
        XCTAssertEqual(template["enable_thinking"] as? Bool, false)
    }

    func testOtherReasoningEffortsPreserveExistingTranslation() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "hello")

        for effort in ["low", "medium", "high", "xhigh"] {
            try await post(#"{"input":"Say hello","reasoning":{"effort":"\#(effort)"}}"#) { response in
                XCTAssertEqual(response.status, .ok)
            }

            let lastRecorded = await recorder.last()
            let chatBody = try XCTUnwrap(lastRecorded).foundationObject
            XCTAssertEqual(chatBody["reasoning_effort"] as? String, effort)
            XCTAssertNil(chatBody["chat_template_kwargs"])
        }
    }

    func testReasoningInputDoesNotInsertAnEmptyUserTurn() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "hello")
        let body = #"""
        {"input":[
          {"type":"message","role":"user","content":"Inspect the file"},
          {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Inspect first"}]},
          {"type":"function_call","call_id":"call_1","name":"read_file","arguments":"{}"},
          {"type":"function_call_output","call_id":"call_1","output":"file contents"}
        ]}
        """#
        try await post(body) { response in XCTAssertEqual(response.status, .ok) }
        let recorded = await recorder.last()
        let messages = try XCTUnwrap(try XCTUnwrap(recorded).foundationObject["messages"] as? [[String: Any]])
        XCTAssertEqual(messages.compactMap { $0["role"] as? String }, ["user", "assistant", "tool"])
    }

    func testExplicitGenerationOptionsReachChatBackend() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "hello")
        let body = #"""
        {"input":"hello","top_k":7,"min_p":0.05,"seed":123,"repetition_penalty":1.1,
         "chat_template_kwargs":{"enable_thinking":false,"custom_flag":"preserved"}}
        """#
        try await post(body) { response in XCTAssertEqual(response.status, .ok) }
        let recorded = await recorder.last()
        let chat = try XCTUnwrap(recorded).foundationObject
        XCTAssertEqual(chat["top_k"] as? Int, 7)
        XCTAssertEqual(chat["min_p"] as? Double, 0.05)
        XCTAssertEqual(chat["seed"] as? Int, 123)
        XCTAssertEqual(chat["repetition_penalty"] as? Double, 1.1)
        let kwargs = try XCTUnwrap(chat["chat_template_kwargs"] as? [String: Any])
        XCTAssertEqual(kwargs["enable_thinking"] as? Bool, false)
        XCTAssertEqual(kwargs["custom_flag"] as? String, "preserved")
    }

    func testReasoningNoneOverridesThinkingWithoutDroppingOtherKwargs() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "hello")
        let body = #"{"input":"hello","reasoning":{"effort":"none"},"chat_template_kwargs":{"enable_thinking":true,"custom_flag":"preserved"}}"#
        try await post(body) { response in XCTAssertEqual(response.status, .ok) }
        let recorded = await recorder.last()
        let kwargs = try XCTUnwrap(try XCTUnwrap(recorded).foundationObject["chat_template_kwargs"] as? [String: Any])
        XCTAssertEqual(kwargs["enable_thinking"] as? Bool, false)
        XCTAssertEqual(kwargs["custom_flag"] as? String, "preserved")
    }

    func testOmittedReasoningPreservesProviderDefault() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "hello")

        try await post(#"{"input":"Say hello"}"#) { response in
            XCTAssertEqual(response.status, .ok)
        }

        let lastRecorded = await recorder.last()
        let chatBody = try XCTUnwrap(lastRecorded).foundationObject
        XCTAssertNil(chatBody["reasoning_effort"])
        XCTAssertNil(chatBody["chat_template_kwargs"])
    }

    func testStreamingResponseEmitsOrderedResponsesLifecycle() async throws {
        try register(content: "hello")
        let body = #"{"model":"test-model","input":"Say hello.","stream":true}"#

        try await post(body) { response in
            XCTAssertEqual(response.status, .ok)
            XCTAssertEqual(response.headers.contentType?.type, "text")
            XCTAssertEqual(response.headers.contentType?.subType, "event-stream")
            let types = Self.ssePayloads(response.body.string).compactMap { payload -> String? in
                guard payload != "[DONE]",
                      let data = payload.data(using: .utf8),
                      let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                    return nil
                }
                return object["type"] as? String
            }
            XCTAssertEqual(types.first, "response.created")
            XCTAssertEqual(types.last, "response.completed")
            XCTAssertLessThan(
                try XCTUnwrap(types.firstIndex(of: "response.output_item.added")),
                try XCTUnwrap(types.firstIndex(of: "response.output_item.done"))
            )
            XCTAssertLessThan(
                try XCTUnwrap(types.firstIndex(of: "response.output_text.delta")),
                try XCTUnwrap(types.firstIndex(of: "response.completed"))
            )
            XCTAssertTrue(response.body.string.hasSuffix("data: [DONE]\n\n"))
        }
    }

    func testPreviousResponseIDRestoresPriorConversation() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "Ada")

        var firstID = ""
        try await post(#"{"input":"My name is Ada. Remember it."}"#) { response in
            let json = try Self.json(response.body.string)
            firstID = try XCTUnwrap(json["id"] as? String)
        }
        try await post(#"{"input":"What is my name?","previous_response_id":"\#(firstID)"}"#) { response in
            XCTAssertEqual(response.status, .ok)
        }

        let requests = (await recorder.all()).map(\.foundationObject)
        XCTAssertEqual(requests.count, 2)
        let messages = try XCTUnwrap(requests.last?["messages"] as? [[String: Any]])
        XCTAssertEqual(messages.count, 3)
        XCTAssertEqual(messages[0]["content"] as? String, "My name is Ada. Remember it.")
        XCTAssertEqual(messages[1]["role"] as? String, "assistant")
        XCTAssertEqual(messages[1]["content"] as? String, "Ada")
        XCTAssertEqual(messages[2]["content"] as? String, "What is my name?")
    }

    func testStoreFalseResponseCannotBeRetrieved() async throws {
        try register(content: "not retained")

        var responseID = ""
        try await post(#"{"input":"private request","store":false}"#) { response in
            XCTAssertEqual(response.status, .ok)
            responseID = try XCTUnwrap(Self.json(response.body.string)["id"] as? String)
        }

        try await app.testable(method: .running(port: 0)).test(
            .GET,
            "/v1/responses/\(responseID)"
        ) { response async in
            XCTAssertEqual(response.status, .notFound)
        }
    }

    func testPreviousResponseDoesNotCarryPriorInstructions() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "answer")

        var firstID = ""
        try await post(#"{"input":"first","instructions":"old instruction"}"#) { response in
            firstID = try XCTUnwrap(Self.json(response.body.string)["id"] as? String)
        }
        try await post(#"{"input":"second","instructions":"new instruction","previous_response_id":"\#(firstID)"}"#) { response in
            XCTAssertEqual(response.status, .ok)
        }

        let requests = (await recorder.all()).map(\.foundationObject)
        let messages = try XCTUnwrap(requests.last?["messages"] as? [[String: Any]])
        let systemMessages = messages.filter { ($0["role"] as? String) == "system" }
        XCTAssertEqual(systemMessages.count, 1)
        XCTAssertEqual(systemMessages.first?["content"] as? String, "new instruction")
        XCTAssertFalse(messages.contains { ($0["content"] as? String) == "old instruction" })
    }

    func testBackgroundResponseReturnsInProgressImmediately() async throws {
        try register(content: "hi")
        try await post(#"{"input":"Say hi.","background":true}"#) { response in
            XCTAssertEqual(response.status, .accepted)
            let json = try Self.json(response.body.string)
            XCTAssertEqual(json["status"] as? String, "in_progress")
            XCTAssertEqual(json["background"] as? Bool, true)
            XCTAssertNotNil(json["id"] as? String)
        }
    }

    func testInvalidInputHasOpenAIErrorMessageWithoutInvokingInference() async throws {
        let recorder = ResponsesChatRecorder()
        try register(recorder: recorder, content: "should not run")
        for body in ["{}", "[]", "{", #"{"input":42}"#] {
            try await post(body) { response in
                XCTAssertEqual(response.status, .badRequest)
                let json = try Self.json(response.body.string)
                let error = try XCTUnwrap(json["error"] as? [String: Any])
                XCTAssertFalse(try XCTUnwrap(error["message"] as? String).isEmpty)
                XCTAssertEqual(error["type"] as? String, "invalid_request_error")
            }
        }
        let requests = await recorder.all()
        XCTAssertTrue(requests.isEmpty)
    }

    func testUnknownPreviousResponsePreservesNotFoundAndErrorMessage() async throws {
        try register(content: "should not run")
        try await post(#"{"input":"hello","previous_response_id":"missing"}"#) { response in
            XCTAssertEqual(response.status, .notFound)
            let json = try Self.json(response.body.string)
            let error = try XCTUnwrap(json["error"] as? [String: Any])
            XCTAssertEqual(error["message"] as? String, "Unknown previous_response_id: missing")
        }
    }

    func testThrownRateLimitPreservesStatusAndRetryHeader() async throws {
        try app.register(collection: ResponsesController(defaultModelID: "test-model") { _ in
            throw Abort(.tooManyRequests, headers: ["Retry-After": "7"], reason: "Server is busy")
        })
        try await post(#"{"input":"hello"}"#) { response in
            XCTAssertEqual(response.status, .tooManyRequests)
            XCTAssertEqual(response.headers.first(name: "Retry-After"), "7")
            let json = try Self.json(response.body.string)
            let error = try XCTUnwrap(json["error"] as? [String: Any])
            XCTAssertEqual(error["message"] as? String, "Server is busy")
        }
    }

    func testThrownServerErrorRetainsServerErrorClassification() async throws {
        try app.register(collection: ResponsesController(defaultModelID: "test-model") { _ in
            throw Abort(.internalServerError, reason: "Generation failed")
        })
        try await post(#"{"input":"hello"}"#) { response in
            XCTAssertEqual(response.status, .internalServerError)
            let json = try Self.json(response.body.string)
            let error = try XCTUnwrap(json["error"] as? [String: Any])
            XCTAssertEqual(error["message"] as? String, "Generation failed")
            XCTAssertEqual(error["type"] as? String, "server_error")
        }
    }

    private func register(
        recorder: ResponsesChatRecorder = ResponsesChatRecorder(),
        content: String
    ) throws {
        try app.register(collection: ResponsesController(defaultModelID: "test-model") { request in
            if let body = request.body.data {
                await recorder.record(Data(buffer: body))
            }
            let escaped = content.replacingOccurrences(of: "\"", with: "\\\"")
            let response = Response(status: .ok)
            response.headers.contentType = .json
            response.body = .init(string: #"{"id":"chatcmpl_test","object":"chat.completion","created":1,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"\#(escaped)"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12}}"#)
            return response
        })
    }

    private func post(
        _ body: String,
        afterResponse: @escaping (XCTHTTPResponse) throws -> Void
    ) async throws {
        var headers = HTTPHeaders()
        headers.contentType = .json
        try await app.testable(method: .running(port: 0)).test(
            .POST,
            "/v1/responses",
            headers: headers,
            body: ByteBuffer(string: body)
        ) { response async in
            do {
                try afterResponse(response)
            } catch {
                XCTFail("Response assertion failed: \(error)")
            }
        }
    }

    private static func json(_ string: String) throws -> [String: Any] {
        try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(string.utf8)) as? [String: Any]
        )
    }

    private static func ssePayloads(_ string: String) -> [String] {
        string.components(separatedBy: "\n\n").compactMap { frame in
            frame.split(separator: "\n")
                .first(where: { $0.hasPrefix("data: ") })
                .map { String($0.dropFirst(6)) }
        }
    }
}

private actor ResponsesChatRecorder {
    private var requests: [[String: AnySendableJSON]] = []

    func record(_ data: Data) {
        guard let decoded = try? JSONDecoder().decode([String: AnySendableJSON].self, from: data) else {
            return
        }
        requests.append(decoded)
    }

    func last() -> [String: AnySendableJSON]? { requests.last }

    func all() -> [[String: AnySendableJSON]] { requests }
}

private enum AnySendableJSON: Codable, Sendable {
    case object([String: AnySendableJSON])
    case array([AnySendableJSON])
    case string(String)
    case number(Double)
    case bool(Bool)
    case null

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() { self = .null }
        else if let value = try? container.decode(Bool.self) { self = .bool(value) }
        else if let value = try? container.decode(Double.self) { self = .number(value) }
        else if let value = try? container.decode(String.self) { self = .string(value) }
        else if let value = try? container.decode([AnySendableJSON].self) { self = .array(value) }
        else { self = .object(try container.decode([String: AnySendableJSON].self)) }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .object(let value): try container.encode(value)
        case .array(let value): try container.encode(value)
        case .string(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        case .null: try container.encodeNil()
        }
    }

    var foundationObject: Any {
        switch self {
        case .object(let value): return value.foundationObject
        case .array(let value): return value.map(\.foundationObject)
        case .string(let value): return value
        case .number(let value): return value.rounded() == value ? Int(value) : value
        case .bool(let value): return value
        case .null: return NSNull()
        }
    }
}

private extension Dictionary where Key == String, Value == AnySendableJSON {
    var foundationObject: [String: Any] { mapValues(\.foundationObject) }
}
