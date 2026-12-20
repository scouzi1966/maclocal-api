import Foundation
import AFMKit

/// One transfer's byte counters. Time is monotonic and injected so rate,
/// resume and pause behavior can be tested without a network or sleeps.
package struct ModelDownloadDisplay {
    private var completed: Int64 = 0
    private var total: Int64 = 0
    private var baseline: (time: TimeInterval, bytes: Int64)?
    private var hasXet = false
    private var samples: [(time: TimeInterval, bytes: Int64)] = []
    private var lastChange: TimeInterval?
    private var files: String?
    private var activeFile: String?
    private var transport: String?

    package init() {}

    package var isComplete: Bool { total > 0 && completed == total }

    package mutating func update(_ progress: Progress, now: TimeInterval) {
        let info = progress.userInfo
        update(completed: progress.completedUnitCount, total: progress.totalUnitCount, now: now,
               completedFiles: info[AFMDownloadProgressUserInfo.completedFiles] as? Int,
               totalFiles: info[AFMDownloadProgressUserInfo.totalFiles] as? Int,
               currentFiles: info[AFMDownloadProgressUserInfo.currentFiles] as? [String] ?? [],
               transports: info[AFMDownloadProgressUserInfo.currentTransports] as? [String] ?? [])
    }

    package mutating func update(
        completed: Int64, total: Int64, now: TimeInterval,
        completedFiles: Int? = nil, totalFiles: Int? = nil,
        currentFiles: [String] = [], transports: [String] = []
    ) {
        let bytes = max(0, total > 0 ? min(completed, total) : completed)
        if total != self.total || bytes < self.completed || samples.isEmpty {
            // The first sample may include gigabytes that were already cached.
            baseline = (now, bytes)
            hasXet = false
            samples = [(now, bytes)]
            lastChange = now
        } else if bytes > self.completed {
            if let lastChange, now - lastChange >= 5 {
                samples = [(now, bytes)]
            } else {
                samples.append((now, bytes))
            }
            lastChange = now
        }
        hasXet = hasXet || transports.contains("xet")
        self.completed = bytes
        self.total = total
        while samples.count > 2 && samples[1].time <= now - 5 { samples.removeFirst() }

        files = nil
        if let completedFiles, let totalFiles, totalFiles > 0 {
            files = "\(completedFiles)/\(totalFiles) files"
        }
        activeFile = currentFiles.first.map { path in
            let name = (path as NSString).lastPathComponent
            return name.filter { $0.isASCII && !$0.isNewline && $0 >= " " && $0 != "\u{7f}" }
                + (currentFiles.count > 1 ? " +\(currentFiles.count - 1)" : "")
        }
        let names = Set(transports.filter { !$0.isEmpty && $0 != "pending" }).sorted()
        transport = names.isEmpty ? nil : names.joined(separator: "+")
    }

    package func line(now: TimeInterval, resuming: Bool, width: Int) -> String {
        let action = resuming ? "Resuming" : "Downloading"
        let complete = isComplete
        var fields = [action]
        if total > 0, completed > 0 {
            let percent = 100 * Double(completed) / Double(total)
            if complete { fields.append("100%") }
            else if percent < 0.01 { fields.append("<0.01%") }
            else if percent > 99.99 { fields.append(">99.99%") }
            else { fields.append(String(format: "%.2f%%", percent)) }
        }
        if total > 0 {
            fields.append("\(Self.bytes(completed))/\(Self.bytes(total))")
        } else if completed > 0 {
            fields.append(Self.bytes(completed))
        }
        if !complete {
            // Xet can buffer for tens of seconds and then flush a shard in
            // a few writes. Average from the original offset, including waits,
            // instead of extrapolating the speed of a local disk flush.
            let first = hasXet ? baseline : samples.first
            let end = hasXet ? now : (samples.last?.time ?? now)
            if let lastChange, now - lastChange >= 5 {
                if transport == "xet" {
                    fields.append("saves in batches")
                }
                fields.append("last write \(Self.duration(now - lastChange)) ago")
            } else if let first, end - first.time >= 0.5, completed > first.bytes,
                      !hasXet || completed - first.bytes >= min(total, 1_000_000) {
                let rate = Double(completed - first.bytes) / (end - first.time)
                fields.append("\(Self.bytes(Int64(rate)))/s")
                if total > completed {
                    fields.append("ETA \(Self.duration(Double(total - completed) / rate))")
                }
            } else if completed == 0 {
                fields.append("waiting for data")
            }
        }
        if let files { fields.append(files) }
        if let transport { fields.append(transport) }
        if let activeFile, !activeFile.isEmpty { fields.append(activeFile) }
        var result = fields.joined(separator: " | ")
        if result.count > width {
            result = fields.joined(separator: " ")
        }
        if result.count > width {
            // Keep meaningful units and the end of shard names on narrow terminals.
            fields[0] = resuming ? "Resume" : "DL"
            fields = fields.map { field in
                field.replacingOccurrences(of: " files", with: "")
                    .replacingOccurrences(of: " MB", with: "MB")
                    .replacingOccurrences(of: " GB", with: "GB")
                    .replacingOccurrences(of: " KB", with: "KB")
            }
            result = fields.joined(separator: " ")
        }
        if result.count > width {
            guard width > 1 else { return width == 1 ? "…" : "" }
            if let activeFile, !activeFile.isEmpty, result.hasSuffix(activeFile) {
                let prefix = String(result.dropLast(activeFile.count))
                let room = width - prefix.count
                if room >= 9 {
                    let left = (room - 1) / 2
                    return prefix + activeFile.prefix(left) + "…" + activeFile.suffix(room - 1 - left)
                }
                if room >= 0 { return prefix.trimmingCharacters(in: .whitespaces) }
            }
            return String(result.prefix(width - 1)) + "…"
        }
        return result
    }

    private static func bytes(_ value: Int64) -> String {
        for (scale, unit) in [(1_000_000_000, "GB"), (1_000_000, "MB"), (1_000, "KB")] {
            if value >= scale {
                return String(format: "%.2f ", Double(value) / Double(scale)) + unit
            }
        }
        return "\(value) B"
    }

    private static func duration(_ seconds: TimeInterval) -> String {
        let n = Int(seconds.rounded(.up))
        if n >= 3600 { return String(format: "%dh%02dm", n / 3600, n % 3600 / 60) }
        if n >= 60 { return String(format: "%dm%02ds", n / 60, n % 60) }
        return "\(n)s"
    }
}
