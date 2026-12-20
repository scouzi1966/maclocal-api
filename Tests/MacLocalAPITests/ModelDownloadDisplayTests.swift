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

    func testXetRateIncludesBufferingAndExcludesCachedPrefix() {
        var display = ModelDownloadDisplay()
        let cached: Int64 = 4_000_000_000
        func update(_ bytes: Int64, _ time: TimeInterval) -> String {
            display.update(completed: cached + bytes, total: 20_000_000_000,
                           now: time, transports: ["xet"])
            return display.line(now: time, resuming: true, width: 140)
        }
        _ = update(0, 0)
        XCTAssertFalse(update(322_000, 1).contains("ETA"))
        let waiting = update(322_000, 35)
        XCTAssertTrue(waiting.contains("saves in batches"))
        XCTAssertTrue(waiting.contains("last write 34s ago"))
        XCTAssertFalse(waiting.contains("/s"))
        _ = update(134_000_000, 36)
        let burst = update(4_000_000_000, 40)
        XCTAssertTrue(burst.contains("100.00 MB/s | ETA 2m00s"), burst)
        XCTAssertFalse(update(4_000_000_000, 46).contains("ETA"))
        XCTAssertTrue(update(8_000_000_000, 80).contains("100.00 MB/s | ETA 1m20s"))
        display.update(completed: 1, total: 40_000_000, now: 81)
        display.update(completed: 100_001, total: 40_000_000, now: 82)
        XCTAssertTrue(display.line(now: 82, resuming: false, width: 120).contains("100.00 KB/s"))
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
