import Foundation
import XCTest
@testable import AFMServer

final class RadioSessionTests: XCTestCase {
    private static func wav() -> Data {
        // One 24-bit stereo frame, most negative and most positive sample.
        var bytes = Data("RIFF".utf8)
        bytes.append(contentsOf: [42,0,0,0])
        bytes.append(Data("WAVEfmt ".utf8))
        bytes.append(contentsOf: [16,0,0,0,1,0,2,0,128,187,0,0,0,101,4,0,6,0,24,0])
        bytes.append(Data("data".utf8))
        bytes.append(contentsOf: [6,0,0,0,0,0,128,255,255,127])
        return bytes
    }

    func testPCMDecodingRejectsInvalidSizesRatesAndDurations() throws {
        let samples = try RadioPCM.decode(Self.wav(), seconds: 0.08)
        XCTAssertEqual(samples, [-1, Float(8388607) / 8388608])
        for position in [4, 20, 22, 24, 32, 34, 40] {
            var data = Self.wav()
            data[position] = 255
            XCTAssertThrowsError(try RadioPCM.decode(data, seconds: 0.08))
        }
        XCTAssertThrowsError(try RadioPCM.decode(Self.wav(), seconds: 60))
        XCTAssertThrowsError(try RadioPCM.decode(Data(), seconds: 60))
    }

    func testCarryAndBackupLoopStayBounded() throws {
        var stream = RadioStream(bpm: 120, bars: 16)
        let count = 8 * 48000 * 2
        let section = [Float](repeating: 0.25, count: count * 4)
        let a = try stream.append(section, last: false)
        XCTAssertEqual(a.first, 0)
        XCTAssertEqual(a.count, section.count - count)
        XCTAssertEqual(stream.vamp.count, count)
        let b = try stream.append(section, last: true)
        XCTAssertEqual(b.first, a.last)
        XCTAssertEqual(b.last, 0)
        XCTAssertEqual(b.count, section.count)
        XCTAssertTrue(stream.vamp.isEmpty)
    }

    func testEarlyReleasePreservesTheScoreClockAndOverrunIsTrimmed() throws {
        var stream = RadioStream(bpm: 120, bars: 16)
        let second = 48000 * 2
        let input = [Float](repeating: 0.25, count: second * 32)
        XCTAssertThrowsError(try stream.append(Array(input.dropLast(5 * second)), last: false))
        let a = try stream.append(Array(input.dropLast(2 * second)), last: false)
        let b = try stream.append(input + Array(input.prefix(second)), last: true)
        XCTAssertEqual(a.count, 24 * second)
        XCTAssertEqual(b.count, 32 * second)
    }

    func testOnlyNewMatchingDisposableSessionsAreRemoved() async throws {
        let id = "0123456789abcdef0123456789abcdef"
        let score = "K:C\nC2D2|"
        for scenario in ["normal", "wrongSeed", "wrongScore", "rated", "moved", "unsafe"] {
            let removed = expectation(description: scenario)
            removed.isInverted = scenario != "normal"
            let service = ACEMusic { request, _ in
                switch request.url?.path {
                case "/api/identity": return Data(#"{"service":"acemusic"}"#.utf8)
                case "/api/info": return Data(#"{"lm_backend":"mlx","audio_backend":"mlx"}"#.utf8)
                case "/api/sessions", "/api/sessions/" + id:
                    if let body = request.httpBody {
                        let fields = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? [String: Any])
                        XCTAssertEqual(fields["score"] as? String, score)
                        XCTAssertEqual(fields["seed"] as? Int, 11)
                    }
                    let options: [String: Any] = ["seed": scenario == "wrongSeed" ? 12 : 11,
                                                  "score": scenario == "wrongScore" ? "other" : score]
                    let song: [String: Any] = ["rating": scenario == "rated" ? 1 : 0,
                                               "workspace": scenario == "moved" ? "saved" : "default"]
                    return try JSONSerialization.data(withJSONObject: [
                        "id": scenario == "unsafe" ? "old" : id, "status": "complete",
                        "options": options, "song": song
                    ] as [String: Any])
                case "/api/sessions/" + id + "/wav": return Self.wav()
                case "/api/library":
                    XCTAssertEqual(request.httpMethod, "POST")
                    let body = try XCTUnwrap(request.httpBody)
                    XCTAssertEqual(try JSONDecoder().decode([String: String].self, from: body),
                                   ["action": "delete_song", "id": id])
                    removed.fulfill()
                    return Data("{}".utf8)
                default: XCTFail("Unexpected endpoint"); throw ACEMusic.Failure.failed
                }
            }
            do {
                _ = try await service.radioSection(prompt: "jazz", score: score, duration: 0.08, seed: 11)
                XCTAssertTrue(["normal", "rated", "moved"].contains(scenario))
            } catch ACEMusic.Failure.radioSession {
                XCTAssertTrue(["wrongSeed", "wrongScore", "unsafe"].contains(scenario))
            }
            await fulfillment(of: [removed], timeout: 0.1)
        }
    }
}
