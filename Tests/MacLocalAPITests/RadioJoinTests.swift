import XCTest
@testable import AFMServer

final class RadioJoinTests: XCTestCase {
    // At 120 BPM, four bars span 8,000 frames at this test rate.
    private func join(_ tail: [Float], _ next: [Float]) -> [Float] {
        RadioJoin.merge(tail: tail, next: next, bpm: 120, overlapBars: 4, sampleRate: 1_000)
    }

    private func clicks(frames: Int, delay: Int = 0, level: Float = 0.75) -> [Float] {
        var pcm = [Float](repeating: 0, count: frames * 2)
        for beat in stride(from: 250, to: frames - 250, by: 500) {
            let i = 2 * (beat + delay)
            pcm[i] = level
            pcm[i + 1] = -level
        }
        return pcm
    }

    func testSharedBarsOnlyPlayOnceAndStereoIsPreserved() {
        let audio = clicks(frames: 20_000)
        let result = join(Array(audio.prefix(16_000)), audio)
        XCTAssertEqual(result.count, audio.count)
        XCTAssertTrue(zip(result, audio).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    func testDifferentVolumesAndEarlyOrLateAttacksStayOnBeat() {
        let tail = clicks(frames: 8_000)
        for delay in [-80, 115] {
            let next = clicks(frames: 20_000, delay: delay, level: 0.4)
            let result = join(tail, next)
            XCTAssertEqual(result.count, next.count - 2 * delay)
            let hits = stride(from: 0, to: result.count, by: 2).filter { result[$0] > 0.1 }
            XCTAssertEqual(hits, stride(from: 250, to: 19_750, by: 500).map { 2 * $0 })
            XCTAssertEqual(result.suffix(8_000), next.suffix(8_000))
        }
    }

    func testSilentOverlapUsesNominalTimeAndSmoothTransition() {
        let tail = [Float](repeating: 0, count: 16_000)
        let next = [Float](repeating: 0.6, count: 40_000)
        let result = join(tail, next)
        XCTAssertEqual(result.count, next.count)
        XCTAssertEqual(result.first, 0)
        XCTAssertEqual(result.last, 0.6)
        XCTAssertTrue(zip(result, result.dropFirst(2)).allSatisfy { $0 <= $1 + 1e-6 && $1 - $0 < 0.003 })
    }

    func testMalformedAndShortBuffersStayInBounds() {
        XCTAssertEqual(join([], [0.1, 0.2]), [0.1, 0.2])
        XCTAssertEqual(join([0.1, 0.2], []), [0.1, 0.2])
        XCTAssertTrue(join([1], [0, 0]).isEmpty)
        XCTAssertEqual(join([0, 0], [1, 1]), [1, 1])
        let audio = [Float](repeating: 0.5, count: 400)
        XCTAssertTrue(RadioJoin.merge(tail: audio, next: audio, bpm: 0,
                                      overlapBars: 4, sampleRate: 1_000).isEmpty)
        XCTAssertEqual(join(audio, Array(audio.prefix(80))).count, audio.count)
    }
}
