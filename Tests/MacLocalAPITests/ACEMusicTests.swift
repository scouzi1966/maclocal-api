import AFMKitMusic
import Foundation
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

    private struct RouteRenderer: MusicGenerating {
        func generate(model: String, prompt: String, lyrics: String, duration: Double,
                      seed: UInt32?, format: String) async throws -> Data {
            XCTAssertEqual(format, "wav", "Unsupported formats must be rejected before generation")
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
        try app.register(collection: MusicAPIController(service: RouteRenderer()))
        try await app.server.start(address: .hostname("127.0.0.1", port: 0))
        let port = try XCTUnwrap(app.http.server.shared.localAddress?.port)
        let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)/v1/audio/music"))
        func post(_ payload: String, status: Int, browser: Bool = false) async throws -> Data {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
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
        _ = try await post(#"{"prompt":"busy"}"#, status: 429)
    }

    func testOpenAPIExposesMusicOnlyWhenEnabled() throws {
        for (spec, enabled) in [(OpenAPIController.specJSON, false), (OpenAPIController.musicSpecJSON, true)] {
            let json = try JSONSerialization.jsonObject(with: Data(spec.utf8))
            let root = try XCTUnwrap(json as? [String: Any])
            let paths = try XCTUnwrap(root["paths"] as? [String: Any])
            let music = paths["/v1/audio/music"] as? [String: Any]
            XCTAssertEqual(music?["post"] != nil, enabled)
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
