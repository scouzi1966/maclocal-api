import AFMKitMusic
import Foundation
import Synchronization
import Vapor
import XCTest
@testable import AFMServer

final class ACEMusicTests: XCTestCase {
    private var app: Application!

    override func setUp() async throws {
        app = try await Application.make(.testing)
    }

    override func tearDown() async throws {
        if app.http.server.shared.localAddress != nil { await app.server.shutdown() }
        try await app.asyncShutdown()
    }

    // Cross the public SDK boundary over a real loopback connection. Each test
    // binds a free port and never connects to the user's running music service.
    private func start(identity: String = "acemusic", reply: String = #"{"id":"song123","status":"complete"}"#,
                       inspect: @escaping @Sendable (Request) throws -> Void = { _ in },
                       export: @escaping @Sendable (String) -> Data = { _ in
                           XCTFail("Unexpected export")
                           return Data()
                       }) async throws -> ACEMusic {
        app.get("api", "identity") { request -> String in
            XCTAssertEqual(request.body.data?.readableBytes ?? 0, 0)
            return #"{"service":"\#(identity)"}"#
        }
        app.get("api", "info") { _ in
            #"{"lm_backend":"mlx","audio_backend":"mlx"}"#
        }
        app.post("api", "sessions") { request -> String in
            try inspect(request)
            return reply
        }
        app.get("api", "sessions", "song123") { _ in
            #"{"id":"song123","status":"complete"}"#
        }
        app.get("api", "sessions", "song123", ":format") { request -> Response in
            Response(status: .ok, body: .init(data: export(request.parameters.get("format") ?? "")))
        }
        try await app.server.start(address: .hostname("127.0.0.1", port: 0))
        let port = try XCTUnwrap(app.http.server.shared.localAddress?.port)
        return ACEMusic(port: try XCTUnwrap(UInt16(exactly: port)))
    }

    private actor RouteRenderer: MusicGenerating {
        private(set) var calls = 0
        private let started: XCTestExpectation?
        private var gate: CheckedContinuation<Void, Never>?

        init(started: XCTestExpectation? = nil) { self.started = started }

        func finish() {
            gate?.resume()
            gate = nil
        }

        func generate(model: String, prompt: String, lyrics: String, duration: Double,
                      seed: UInt32?, format: String) async throws -> Data {
            calls += 1
            if let started, calls == 1 {
                await withCheckedContinuation { continuation in
                    gate = continuation
                    started.fulfill()
                }
            }
            if prompt == "timeout" { throw ACEMusic.Failure.timeout }
            if prompt == "busy" { throw ACEMusic.Failure.busy }
            guard model == ACEMusic.modelID, prompt == "Jazz", duration == 30, format == "wav" else {
                throw ACEMusic.Failure.invalid
            }
            return Data("RIFF0000WAVE".utf8)
        }

        func radioSection(prompt: String, score: String, duration: Double, seed: UInt32) async throws -> [Float] {
            XCTFail("The single-song route must not render a radio section")
            return []
        }
    }

    func testMusicRouteDefaultsRestrictionsAndErrors() async throws {
        let renderer = RouteRenderer()
        try app.register(collection: MusicAPIController(service: renderer))
        try await app.server.start(address: .hostname("127.0.0.1", port: 0))
        let port = try XCTUnwrap(app.http.server.shared.localAddress?.port)
        let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)/v1/audio/music"))
        func post(_ payload: String, status: Int, browser: Bool = false, key: String? = nil) async throws -> Data {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            if let key { request.setValue(key, forHTTPHeaderField: "Idempotency-Key") }
            if browser { request.setValue("http://localhost", forHTTPHeaderField: "Origin") }
            request.httpBody = Data(payload.utf8)
            let (data, response) = try await URLSession.shared.data(for: request)
            let http = try XCTUnwrap(response as? HTTPURLResponse)
            XCTAssertEqual(http.statusCode, status, payload)
            if status == 200 {
                XCTAssertEqual(http.mimeType, "audio/wav")
                XCTAssertEqual(http.value(forHTTPHeaderField: "Cache-Control"), "no-store")
            }
            return data
        }
        let payload = #"{"prompt":"Jazz"}"#
        let audio = try await post(payload, status: 200)
        XCTAssertEqual(audio, Data("RIFF0000WAVE".utf8))
        _ = try await post(payload, status: 403, browser: true)
        _ = try await post(#"{"prompt":"Jazz","response_format":"aac"}"#, status: 400)
        let accepted = await renderer.calls
        XCTAssertEqual(accepted, 1, "Browser and unsupported AAC requests must not reach the renderer")
        _ = try await post(#"{"prompt":"busy"}"#, status: 429)

        let first = try await post(payload, status: 200, key: "take-1")
        let replay = try await post(#"{"duration":30,"response_format":"wav","prompt":"Jazz"}"#,
                                    status: 200, key: "take-1")
        XCTAssertEqual(replay, first)
        _ = try await post(#"{"prompt":"Jazz","seed":5}"#, status: 409, key: "take-1")
        _ = try await post(payload, status: 400, key: "duplicate,key")
        _ = try await post(payload, status: 400, key: String(repeating: "a", count: MusicRequestStore.maximumKeyBytes + 1))
        let calls = await renderer.calls
        XCTAssertEqual(calls, 3, "Only one unkeyed success, one busy response and one keyed render")
    }

    private func render(_ prompt: String = "Jazz") -> MusicRequestStore.Render {
        .init(model: ACEMusic.modelID, prompt: prompt, lyrics: "",
              duration: MusicBackend.defaultDuration, seed: nil, format: "wav")
    }

    func testMusicKeySharesRenderAcrossCancellationAndRetries() async throws {
        let started = expectation(description: "First render started")
        let renderer = RouteRenderer(started: started)
        let store = MusicRequestStore()
        let request = render()
        let first = Task { try await store.generate(request, keys: ["A"], using: renderer) }
        let rendererTimeout: TimeInterval = 5
        await fulfillment(of: [started], timeout: rendererTimeout)
        first.cancel()
        async let retry = store.generate(request, keys: ["A"], using: renderer)
        do {
            _ = try await store.generate(render("other"), keys: ["A"], using: renderer)
            XCTFail("The same key cannot be reused for another request while active")
        } catch MusicRequestStore.Failure.conflict {
            // Expected while the first request is still rendering.
        } catch {
            await renderer.finish()
            throw error
        }
        await renderer.finish()
        let output = try await retry
        let original = try await first.value
        XCTAssertEqual(output, original)
        let count = await renderer.calls
        XCTAssertEqual(count, 1)
    }

    func testExpiredMusicKeyAcceptsNewRenderBeforeBackgroundCleanup() async throws {
        let time = Mutex(ContinuousClock.now)
        let store = MusicRequestStore(now: { time.withLock { $0 } })
        let renderer = RouteRenderer()
        _ = try await store.generate(render(), keys: ["A"], using: renderer)
        time.withLock { $0 += .seconds(599) }
        _ = try await store.generate(render(), keys: ["A"], using: renderer)
        let beforeExpiry = await renderer.calls
        XCTAssertEqual(beforeExpiry, 1)
        time.withLock { $0 += .seconds(1) }
        _ = try await store.generate(render(), keys: ["A"], using: renderer)
        let afterExpiry = await renderer.calls
        XCTAssertEqual(afterExpiry, 2)
    }

    func testMusicKeysPreventDuplicateTakesAfterTimeoutOrAudioEviction() async throws {
        let renderer = RouteRenderer()
        let store = MusicRequestStore(byteLimit: 0)
        do {
            _ = try await store.generate(render("timeout"), keys: ["A"], using: renderer)
            XCTFail("Expected the original timeout")
        } catch ACEMusic.Failure.timeout {}
        _ = try await store.generate(render(), keys: ["B"], using: renderer)
        for (key, prompt) in [("A", "timeout"), ("B", "Jazz")] {
            do {
                _ = try await store.generate(render(prompt), keys: [key], using: renderer)
                XCTFail("A retry with unavailable audio must not start another render")
            } catch MusicRequestStore.Failure.unavailable {}
        }
        let count = await renderer.calls
        XCTAssertEqual(count, 2)
    }

    func testMusicKeyAllowsRetryAfterBusyAndRejectsDuplicateHeaders() async throws {
        let renderer = RouteRenderer()
        let store = MusicRequestStore()
        do {
            _ = try await store.generate(render(), keys: ["A", "B"], using: renderer)
            XCTFail("A duplicate header must be rejected")
        } catch MusicRequestStore.Failure.invalidKey {}
        let retries = 2
        for _ in 0..<retries {
            do {
                _ = try await store.generate(render("busy"), keys: ["A"], using: renderer)
                XCTFail("Expected busy response without consuming the key")
            } catch ACEMusic.Failure.busy {}
        }
        let count = await renderer.calls
        XCTAssertEqual(count, retries)
    }

    func testRadioCancellationStopsOnlyItsOwnSession() async throws {
        let id = "1234567890abcdef1234567890abcdef"
        let reply = #"{"id":"\#(id)","status":"running","options":{"score":"ABC","seed":7}}"#
        let polling = expectation(description: "Radio is polling its verified session")
        let stopped = expectation(description: "Radio requested its own session stop")
        app.get("api", "sessions", .constant(id)) { _ in
            polling.fulfill()
            return reply
        }
        app.post("api", "sessions", .constant(id), "stop") { _ in
            stopped.fulfill()
            return "{}"
        }
        app.post("api", "library") { _ in
            XCTFail("Cancellation must leave the partial take recoverable")
            return "{}"
        }
        let service = try await start(reply: reply)
        let render = Task { try await service.radioSection(prompt: "Jazz", score: "ABC", duration: 10, seed: 7) }
        let timeout: TimeInterval = 8
        await fulfillment(of: [polling], timeout: timeout)
        render.cancel()
        do {
            _ = try await render.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {}
        await fulfillment(of: [stopped], timeout: timeout)
    }

    func testOpenAPIExposesMusicOnlyWhenEnabled() throws {
        for (spec, enabled) in [(OpenAPIController.specJSON, false), (OpenAPIController.musicSpecJSON, true)] {
            let json = try JSONSerialization.jsonObject(with: Data(spec.utf8))
            let root = try XCTUnwrap(json as? [String: Any])
            let paths = try XCTUnwrap(root["paths"] as? [String: Any])
            let music = paths["/v1/audio/music"] as? [String: Any]
            XCTAssertEqual(music?["post"] != nil, enabled)
            if enabled {
                let operation = try XCTUnwrap(music?["post"] as? [String: Any])
                let parameters = try XCTUnwrap(operation["parameters"] as? [[String: Any]])
                XCTAssertEqual(parameters.first?["name"] as? String, "Idempotency-Key")
                XCTAssertNotNil((operation["responses"] as? [String: Any])?["409"])
            }
        }
    }

    func testOptInNativeMusicProducesWave() async throws {
        guard let path = ProcessInfo.processInfo.environment["AFM_TEST_ACE_MUSIC_MODELS"], !path.isEmpty else {
            throw XCTSkip("Set AFM_TEST_ACE_MUSIC_MODELS to an installed ACE Music V1 Flash directory.")
        }
        let service = try MusicBackend.resolve(models: path, port: nil, environment: [:]).generator()
        let audio = try await service.song(prompt: "Solo jazz piano", duration: 2, seed: 7)
        let pcmHeaderSize = 44, waveMarkerOffset = 8
        XCTAssertGreaterThan(audio.count, pcmHeaderSize)
        XCTAssertEqual(audio.prefix(4), Data("RIFF".utf8))
        XCTAssertEqual(audio.dropFirst(waveMarkerOffset).prefix(4), Data("WAVE".utf8))
    }

    func testSessionAndDownloadAreLocalAndOnlySendGenerationFields() async throws {
        let audio = Data("RIFF0000WAVE".utf8) + Data(repeating: 0, count: 64)
        let service = try await start(reply: #"{"id":"song123","status":"queued"}"#, inspect: { request in
            XCTAssertEqual(request.remoteAddress?.ipAddress, "127.0.0.1")
            let data = Data(try XCTUnwrap(request.body.data).readableBytesView)
            let fields = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            XCTAssertEqual(Set(fields.keys), ["caption", "lyrics", "duration", "max_duration", "seed"])
            XCTAssertEqual(fields["caption"] as? String, "Jazz")
            XCTAssertEqual(fields["lyrics"] as? String, "Allons-y")
            XCTAssertEqual(fields["duration"] as? Double, 10)
            XCTAssertEqual(fields["max_duration"] as? Double, 10)
            XCTAssertEqual(fields["seed"] as? Int, 42)
        }, export: { format in
            XCTAssertEqual(format, "wav")
            return audio
        })
        let result = try await service.song(prompt: "Jazz", lyrics: "Allons-y", duration: 10, seed: 42)
        XCTAssertEqual(result, audio)
    }

    func testRejectInvalidRequestsBeforeConnecting() async throws {
        let service = try await start(inspect: { _ in XCTFail("Unexpected request") })
        for (prompt, duration, format) in [("", 10.0, "mp3"), ("test", 601, "wav"), ("test", 1, "../info")] {
            do {
                _ = try await service.generate(prompt: prompt, duration: duration, format: format)
                XCTFail("Expected validation failure")
            } catch ACEMusic.Failure.invalid {}
        }
    }

    func testNoPromptSentToUnrecognizedService() async throws {
        let service = try await start(identity: "other", inspect: { _ in XCTFail("Unexpected prompt") })
        do {
            _ = try await service.song(prompt: "Test")
            XCTFail("Expected identity failure")
        } catch ACEMusic.Failure.wrongService {}
    }

    func testInvalidSessionOrFailedSongNeverReachesExport() async throws {
        let service = try await start(reply: #"{"id":"../../info","status":"complete"}"#)
        do {
            _ = try await service.song(prompt: "Test")
            XCTFail("Expected rejection of invalid session ID")
        } catch ACEMusic.Failure.failed {}
    }

    func testFailedSongNeverReachesExport() async throws {
        let service = try await start(reply: #"{"id":"song123","status":"failed"}"#)
        do {
            _ = try await service.song(prompt: "Test")
            XCTFail("Expected failed session")
        } catch ACEMusic.Failure.failed {}
    }

    func testExportHeaders() async throws {
        let service = try await start(export: { format in
            let magic = ["flac": "fLaC", "mp3": "ID3", "wav": "<html>"][format] ?? ""
            return Data(magic.utf8) + Data(repeating: 0, count: 64)
        })
        for format in ["flac", "mp3"] {
            let data = try await service.generate(prompt: "Test", format: format)
            XCTAssertGreaterThan(data.count, 64)
        }
        do {
            _ = try await service.song(prompt: "Test")
            XCTFail("Expected rejection of HTML passed off as WAV")
        } catch ACEMusic.Failure.badAudio {}
    }

    func testExplicitNativeSelectionAndSafeServiceDefaults() throws {
        let root = "/Volumes/External/ACE-Music-V1-Flash"
        let native = MusicBackend.Selection.native(URL(fileURLWithPath: root, isDirectory: true))
        XCTAssertEqual(try MusicBackend.resolve(models: root, port: nil, environment: [:]), native)
        XCTAssertEqual(try MusicBackend.resolve(models: nil, port: nil,
                                                environment: ["AFM_ACE_MUSIC_MODELS": root]), native)
        XCTAssertEqual(try MusicBackend.resolve(models: nil, port: nil, environment: [:]), .service(23765))
        XCTAssertEqual(try MusicBackend.resolve(models: nil, port: 24765, environment: [:]), .service(24765))
        XCTAssertEqual(try MusicBackend.resolve(models: nil, port: nil,
                                                environment: ["AFM_ACE_MUSIC_PORT": "25100"]), .service(25100))
    }

    func testBackendRejectsAmbiguousOrInvalidConfiguration() {
        for environment in [
            ["AFM_ACE_MUSIC_MODELS": "  "],
            ["AFM_ACE_MUSIC_PORT": "0"],
            ["AFM_ACE_MUSIC_PORT": "65536"],
            ["AFM_ACE_MUSIC_MODELS": "/Volumes/External", "AFM_ACE_MUSIC_PORT": "23765"]
        ] {
            XCTAssertThrowsError(try MusicBackend.resolve(models: nil, port: nil, environment: environment))
        }
        XCTAssertThrowsError(try MusicBackend.resolve(models: "/Volumes/External", port: 23765, environment: [:]))
        XCTAssertThrowsError(try MusicBackend.Selection.native(
            FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        ).generator())
    }
}
