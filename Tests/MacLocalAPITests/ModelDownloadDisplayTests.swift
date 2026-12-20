import XCTest
import AFMTerminalUI

final class ModelDownloadDisplayTests: XCTestCase {
    private let size: Int64 = 19_514_005_504

    func testWaitingAndSmallFirstShardShowRealBytes() {
        var display = ModelDownloadDisplay()
        display.update(completed: 0, total: size, now: 0,
                       completedFiles: 0, totalFiles: 10, currentFiles: ["model-01.safetensors"],
                       transports: ["xet"])
        let empty = display.line(now: 1, resuming: false, width: 140)
        XCTAssertTrue(empty.contains("0 B/19.51 GB"))
        XCTAssertTrue(empty.contains("waiting for data"))
        XCTAssertTrue(empty.contains("0/10 files | xet | model-01.safetensors"))
        XCTAssertFalse(empty.contains("0%"))
        display.update(completed: 250_000, total: size, now: 1)
        let first = display.line(now: 1, resuming: false, width: 100)
        XCTAssertTrue(first.contains("<0.01%"))
        XCTAssertTrue(first.contains("250.00 KB/19.51 GB"))
        XCTAssertFalse(first.contains("1 KB/"))
    }

    func testResumeUsesByteDeltasAndDropsStaleSpeedAndETA() {
        var display = ModelDownloadDisplay()
        display.update(completed: 4_000_000_000, total: 8_000_000_000, now: 1)
        XCTAssertFalse(display.line(now: 1, resuming: true, width: 120).contains("/s"))
        display.update(completed: 4_100_000_000, total: 8_000_000_000, now: 2)
        let moving = display.line(now: 2, resuming: true, width: 120)
        XCTAssertTrue(moving.contains("Resuming | 51.25% | 4.10 GB/8.00 GB"))
        XCTAssertTrue(moving.contains("100.00 MB/s | ETA 39s"))
        display.update(completed: 4_100_000_000, total: 8_000_000_000, now: 7)
        let stalled = display.line(now: 7, resuming: true, width: 120)
        XCTAssertTrue(stalled.contains("last write 5s ago"))
        XCTAssertFalse(stalled.contains("/s"))
        XCTAssertFalse(stalled.contains("ETA"))
    }

    func testResetUnknownTotalAndCompletion() {
        var display = ModelDownloadDisplay()
        display.update(completed: 512, total: -1, now: 0)
        XCTAssertEqual(display.line(now: 0, resuming: false, width: 80), "Downloading | 512 B")
        display.update(completed: size - 1, total: size, now: 1)
        XCTAssertTrue(display.line(now: 1, resuming: false, width: 80).contains(">99.99%"))
        display.update(completed: 3_000, total: size, now: 2)
        XCTAssertFalse(display.line(now: 2, resuming: false, width: 80).contains("ETA"))
        display.update(completed: size, total: size, now: 3)
        XCTAssertEqual(display.line(now: 4, resuming: false, width: 80),
                       "Downloading | 100% | 19.51 GB/19.51 GB")
    }

    func testNarrowTransferKeepsRateAndCompletion() {
        var d = ModelDownloadDisplay()
        d.update(completed: 1, total: 300_000_000, now: 0)
        d.update(completed: 150_000_000, total: 300_000_000, now: 2,
            completedFiles: 8, totalFiles: 9, currentFiles: ["model.safetensors"], transports: ["xet"])
        let text = d.line(now: 2, resuming: false, width: 75)
        XCTAssertLessThanOrEqual(text.count, 75)
        for key in ["50.00%", "75.00MB/s", "ETA", "8/9", "model.safetensors"] {
            XCTAssertTrue(text.contains(key), text)
        }
        XCTAssertFalse(d.isComplete)
        d.update(completed: 300_000_000, total: 300_000_000, now: 4)
        XCTAssertTrue(d.isComplete)
        XCTAssertTrue(d.line(now: 4, resuming: false, width: 75).contains("100%"))
    }
}
