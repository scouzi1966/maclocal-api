import Foundation
import XCTest
@testable import AFMServer

final class RadioScoreTests: XCTestCase {
    private func measures(_ abc: String) -> [String] {
        abc.split(separator: "\n").dropFirst(5).joined(separator: "").split(separator: "|").map(String.init)
    }

    func testFourSharedMeasuresAndContinuousFormAcrossUnevenSections() {
        var stream = RadioScore(seed: 1966, bpm: 96, bars: 19, overlap: 4)
        var full = RadioScore(seed: 1966, bpm: 96, bars: 34, overlap: 4)
        let first = measures(stream.next())
        let second = measures(stream.next())
        XCTAssertEqual(first.count, 19)
        XCTAssertEqual(second.count, 19)
        XCTAssertEqual(first.suffix(4), second.prefix(4))
        XCTAssertEqual(first + Array(second.dropFirst(4)), measures(full.next()))
    }

    func testEveryMeasureContainsFourQuarterNotes() throws {
        for seed in [UInt32.min, 1, 1966, UInt32.max] {
            var stream = RadioScore(seed: seed, bpm: 111, bars: 48, overlap: 4)
            for _ in 0..<4 {
                let section = stream.next()
                XCTAssertTrue(section.hasPrefix("X:1\nM:4/4\nL:1/8\nQ:1/4=111\nK:C\n"))
                XCTAssertTrue(section.hasSuffix("|"))
                XCTAssertTrue(section.contains("z"))
                XCTAssertFalse(section.contains("|]"))
                for measure in measures(section) {
                    let parts = measure.components(separatedBy: "\"")
                    XCTAssertEqual(parts.count, 3)
                    let notes = try XCTUnwrap(parts.last)
                    var eighths = 0
                    for char in notes {
                        if "ABCDEFGabcdefgz".contains(char) { eighths += 1 }
                        else if let count = char.wholeNumberValue { eighths += count - 1 }
                        else { XCTAssertTrue("^_".contains(char)) }
                    }
                    XCTAssertEqual(eighths, 8, measure)
                }
            }
        }
    }

    func testChorusesChangeOverTheSameProgressionAndReplayBySeed() {
        var stream = RadioScore(seed: 42, bpm: 88, bars: 36, overlap: 4)
        var replay = stream
        var other = RadioScore(seed: 99, bpm: 88, bars: 36, overlap: 4)
        let first = stream.next()
        XCTAssertEqual(first, replay.next())
        XCTAssertNotEqual(first, other.next())
        let second = stream.next()
        XCTAssertEqual(second, replay.next())
        XCTAssertNotEqual(first, second)
        let chords = { (bar: String) in bar.split(separator: "\"").first }
        XCTAssertEqual(measures(first).map(chords), measures(second).map(chords))
    }
}
