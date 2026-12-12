import Accelerate
import AVFAudio
import AudioToolbox
import Foundation
import os

/// One command task owns the audio graph. Only the playback callbacks share queue state.
final class RadioPlayer {
    private enum PlaybackError: LocalizedError {
        case unavailable, invalidBuffer

        var errorDescription: String? {
            switch self {
            case .unavailable: "Audio output is unavailable or stopped responding. Check the Mac's sound output."
            case .invalidBuffer: "Radio playback requires nonempty stereo audio at 48 kHz."
            }
        }
    }

    private struct Queue: Sendable {
        var durations: [Double] = []
        var startedAt: TimeInterval?
        var underruns = 0

        var elapsed: Double {
            guard let startedAt else { return 0 }
            return ProcessInfo.processInfo.systemUptime - startedAt
        }
    }

    private let queue = OSAllocatedUnfairLock(initialState: Queue())
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private var started = false
    private var stopped = false

    private var recording: AVAudioFile?
    private var staging: URL?
    private var destination: URL?

    init(muted: Bool = false, output path: String? = nil) throws {
        let output = engine.outputNode.outputFormat(forBus: 0)
        guard output.channelCount > 0, output.sampleRate > 0,
              let stereo = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2) else {
            throw PlaybackError.unavailable
        }
        format = stereo
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: stereo)
        if muted { engine.mainMixerNode.outputVolume = 0 }
        engine.prepare()
        if let path {
            let target = URL(fileURLWithPath: path)
            let folder = target.deletingLastPathComponent().appendingPathComponent(".afm-" + UUID().uuidString)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false,
                                                    attributes: [.posixPermissions: 0o700])
            staging = folder.appendingPathComponent("radio.wav")
            destination = target
            do {
                recording = try AVAudioFile(forWriting: folder.appendingPathComponent("radio.wav"), settings: [
                    AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000,
                    AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 24,
                    AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false
                ])
            } catch {
                try? FileManager.default.removeItem(at: folder)
                throw error
            }
        }
    }

    var pending: Int { queue.withLock { $0.durations.count } }
    var underruns: Int { queue.withLock { $0.underruns } }

    /// Estimate used for prefetch. Resynchronize at each audible buffer boundary.
    var remaining: Double {
        queue.withLock { max(0, $0.durations.reduce(0, +) - $0.elapsed) }
    }

    func checkOutput() throws {
        guard !stopped else { throw PlaybackError.unavailable }
        guard started else { return }
        // Some drivers stop issuing callbacks when their device disappears.
        let stalled = queue.withLock { state in
            guard let first = state.durations.first else { return false }
            return state.elapsed > first + 10
        }
        guard engine.isRunning, !stalled else { throw PlaybackError.unavailable }
    }

    func enqueue(_ samples: [Float]) throws {
        try checkOutput()
        guard !samples.isEmpty, samples.count.isMultiple(of: 2),
              let frames = AVAudioFrameCount(exactly: samples.count / 2),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames),
              let channels = buffer.floatChannelData else { throw PlaybackError.invalidBuffer }
        buffer.frameLength = frames
        samples.withUnsafeBufferPointer { input in
            // Copy each column of the interleaved stereo stream into its mixer plane.
            let source = input.baseAddress!
            vDSP_mmov(source, channels[0], 1, vDSP_Length(frames), 2, 1)
            vDSP_mmov(source + 1, channels[1], 1, vDSP_Length(frames), 2, 1)
        }

        if let recording {
            guard recording.length + Int64(frames) <= 48000 * 10800 else { throw PlaybackError.invalidBuffer }
            try recording.write(from: buffer)
        }

        let playing = started
        let duration = Double(frames) / format.sampleRate
        let resume = queue.withLock { state in
            let drained = playing && state.durations.isEmpty
            if drained {
                state.underruns += 1
                state.startedAt = ProcessInfo.processInfo.systemUptime
            }
            state.durations.append(duration)
            return drained
        }
        if resume { player.stop() }
        // A nil time schedules directly after the previous buffer, on the same clock.
        player.scheduleBuffer(buffer, at: nil, options: [], completionCallbackType: .dataPlayedBack) {
            [queue] _ in
            queue.withLock { state in
                guard !state.durations.isEmpty else { return }
                state.durations.removeFirst()
                state.startedAt = state.durations.isEmpty ? nil : ProcessInfo.processInfo.systemUptime
            }
        }
        if resume { player.play() }
    }

    func start() throws {
        try checkOutput()
        guard !started else { return }
        guard pending > 0 else { throw PlaybackError.invalidBuffer }
        try engine.start()
        started = true
        queue.withLock { $0.startedAt = ProcessInfo.processInfo.systemUptime }
        player.play()
    }

    func finishRecording() throws {
        guard let staging, let destination else { return }
        recording?.close()
        recording = nil
        try FileManager.default.moveItem(at: staging, to: destination)
    }

    func stop() {
        recording?.close()
        recording = nil
        if let staging { try? FileManager.default.removeItem(at: staging.deletingLastPathComponent()) }
        guard !stopped else { return }
        stopped = true
        queue.withLock {
            $0.durations.removeAll()
            $0.startedAt = nil
        }
        player.stop()
        engine.stop()
    }
}
