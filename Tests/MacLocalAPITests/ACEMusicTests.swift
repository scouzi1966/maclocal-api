import Foundation
import XCTest
@testable import AFMKitMusic
@testable import AFMServer

final class ACEMusicTests: XCTestCase {
    func testSessionAndDownloadAreLocalAndOnlySendGenerationFields() async throws {
        let audio = Data("RIFF0000WAVE".utf8) + Data(repeating: 0, count: 64)
        let service = ACEMusic { request, _ in
            XCTAssertEqual(request.url?.host, "127.0.0.1")
            XCTAssertEqual(request.url?.port, 23765)
            switch request.url?.path {
            case "/api/identity": return Data(#"{"service":"acemusic"}"#.utf8)
            case "/api/info": return Data(#"{"lm_backend":"mlx","audio_backend":"mlx"}"#.utf8)
            case "/api/sessions":
                XCTAssertEqual(request.httpMethod, "POST")
                let body = try XCTUnwrap(request.httpBody)
                let fields = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? [String: Any])
                XCTAssertEqual(fields["caption"] as? String, "Jazz")
                XCTAssertEqual(fields["lyrics"] as? String, "Allons-y")
                XCTAssertEqual(fields["duration"] as? Double, 10)
                XCTAssertEqual(fields["max_duration"] as? Double, 10)
                XCTAssertEqual(fields["seed"] as? Int, 42)
                return Data(#"{"id":"song123","status":"queued"}"#.utf8)
            case "/api/sessions/song123": return Data(#"{"id":"song123","status":"complete"}"#.utf8)
            case "/api/sessions/song123/wav": return audio
            default: XCTFail("Unexpected route"); throw ACEMusic.Failure.failed
            }
        }
        let result = try await service.generate(prompt: "Jazz", lyrics: "Allons-y", duration: 10, seed: 42)
        XCTAssertEqual(result, audio)
    }

    func testRejectInvalidRequestsBeforeConnecting() async throws {
        let service = ACEMusic { _, _ in XCTFail("Unexpected request"); throw ACEMusic.Failure.failed }
        for (prompt, duration, format) in [("", 10.0, "mp3"), ("test", 601, "wav"), ("test", 1, "../info")] {
            do {
                _ = try await service.generate(prompt: prompt, duration: duration, format: format)
                XCTFail("Expected validation failure")
            } catch ACEMusic.Failure.invalid {}
        }
    }

    func testNoPromptSentToUnrecognizedService() async throws {
        let service = ACEMusic { request, _ in
            XCTAssertNil(request.httpBody)
            return Data(#"{"service":"other"}"#.utf8)
        }
        do {
            _ = try await service.generate(prompt: "Test")
            XCTFail("Expected identity failure")
        } catch ACEMusic.Failure.wrongService {}
    }

    func testInvalidSessionOrFailedSongNeverReachesExport() async throws {
        for reply in [#"{"id":"../../info","status":"complete"}"#, #"{"id":"abc","status":"failed"}"#] {
            let service = ACEMusic { request, _ in
                switch request.url?.path {
                case "/api/identity": return Data(#"{"service":"acemusic"}"#.utf8)
                case "/api/info": return Data(#"{"lm_backend":"mlx","audio_backend":"mlx"}"#.utf8)
                case "/api/sessions": return Data(reply.utf8)
                default: XCTFail("Unexpected export"); throw ACEMusic.Failure.failed
                }
            }
            do {
                _ = try await service.generate(prompt: "Test")
                XCTFail("Expected failed session")
            } catch ACEMusic.Failure.failed {}
        }
    }

    func testExportHeaders() {
        let padding = Data(repeating: 0, count: 64)
        XCTAssertTrue(ACEMusic.validAudio(Data("fLaC".utf8) + padding, format: "flac"))
        XCTAssertTrue(ACEMusic.validAudio(Data("ID3".utf8) + padding, format: "mp3"))
        XCTAssertFalse(ACEMusic.validAudio(Data("<html>".utf8) + padding, format: "wav"))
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
