import AFMServer
import ArgumentParser
import Darwin
@preconcurrency import Dispatch
import Foundation
import os

struct RadioCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "radio",
        abstract: "Improvise an ongoing jazz performance with the local ACE Music MLX service.",
        discussion: """
        afm radio -s "Smoky jazz club, warm and mellow" --bpm 96
        afm radio --seed 1966 --sections 3 --output set.wav
        Wait for two sections to buffer. Press Ctrl-C to stop. Each temporary ACE take is
        discarded after download. Use afm music for a standalone song.
        """)

    @Option(name: [.customShort("s"), .long], help: "Describe the sound of the quartet.")
    var prompt = "Late-night jazz club, warm acoustic sound, medium swing"
    @Option(help: "Quarter notes per minute (70–160).")
    var bpm = 96
    @Option(help: "Bars per render (16–48). Four bars carry over to the next section.")
    var bars = 24
    @Option(help: "Starting seed for the melody and performance.")
    var seed: UInt32?
    @Option(help: "Stop after this many sections. Omit for continuous playback.")
    var sections: Int?
    @Option(name: [.customShort("o"), .long], help: "Also record a finite set to a new stereo WAV.")
    var output: String?
    @Flag(help: "Run the playback clock silently, including when recording.")
    var muted = false
    @Option(help: "Local ACE Music port (default 23765).")
    var acePort: UInt16?

    private static func report(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    func run() async throws {
        guard (70...160).contains(bpm), (16...48).contains(bars),
              !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              prompt.utf8.count <= 4096, (sections ?? 1) > 0 else {
            throw ValidationError("Expected 70–160 BPM, 16–48 bars, a short prompt and a positive section count.")
        }
        let configured = ProcessInfo.processInfo.environment["AFM_ACE_MUSIC_PORT"] ?? "23765"
        guard let port = acePort ?? UInt16(configured), port > 0 else {
            throw ValidationError("Expected a valid local ACE Music port.")
        }
        let duration = 240 * Double(bars) / Double(bpm)
        if let output {
            guard let sections, duration * Double(sections) <= 7200,
                  URL(fileURLWithPath: output).pathExtension.lowercased() == "wav",
                  !FileManager.default.fileExists(atPath: output) else {
                throw ValidationError("Recording requires --sections, at most two hours, and a new .wav file.")
            }
        }

        let base = seed ?? UInt32.random(in: .min ... .max)
        var score = RadioScore(seed: base, bpm: bpm, bars: bars, overlap: RadioStream.overlap)
        var stream = RadioStream(bpm: bpm, bars: bars)
        let service = ACEMusic(port: port)
        let player = try RadioPlayer(muted: muted, output: output)
        defer { player.stop() }
        var index = 0
        var playing = false
        var extra = 0
        Self.report("AFM Radio • \(bpm) BPM • seed \(base) • buffering the opening")
        let roles = ["Tenor sax states the head", "Piano answers with syncopated variations",
                     "Tenor sax develops the motif", "Bass leads a quieter exchange with piano",
                     "Piano and sax trade four-bar phrases", "Quartet returns to the opening theme"]
        while index < (sections ?? Int.max) {
            try Task.checkCancellation()
            while player.pending >= 3 {
                try player.checkOutput()
                try await Task.sleep(for: .milliseconds(200))
            }
            let part = score.next()
            let take = base &+ UInt32(truncatingIfNeeded: index)
            let role = roles[index % roles.count]
            let caption = """
            \(prompt). Instrumental live jazz quartet, tenor sax, acoustic piano, upright bass and brushed drums.
            \(bpm) BPM, 4/4, C major. \(role). Stay in the groove throughout, no intro, ending, fade or applause.
            """
            let began = ContinuousClock.now
            let ready = OSAllocatedUnfairLock(initialState: false)
            let job = Task.detached {
                defer { ready.withLock { $0 = true } }
                var attempt: UInt32 = 0
                while true {
                    try Task.checkCancellation()
                    do {
                        let audio = try await service.radioSection(prompt: caption, score: part, duration: duration,
                                                                   seed: take &+ (attempt &* 0x9e3779b9))
                        let actual = Double(audio.count) / 96000
                        guard actual + 480.0 / Double(bpm) >= duration else {
                            throw ACEMusic.Failure.badAudio
                        }
                        if abs(actual - duration) > 0.25 {
                            Self.report("ACE rendered \(actual)s for a \(duration)s score • adjusting shared bars")
                        }
                        return audio
                    } catch ACEMusic.Failure.badAudio where attempt < 2 {
                        attempt += 1
                        Self.report("Incomplete ACE take • rendering the same bars again (\(attempt)/2)")
                    }
                }
            }
            let pcm: [Float]
            do {
                while !ready.withLock({ $0 }) {
                    try await Task.sleep(for: .milliseconds(150))
                    if playing {
                        try player.checkOutput()
                        if player.remaining < 1.5 {
                            try player.enqueue(stream.vamp)
                            extra += 1
                            Self.report("Waiting for ACE • repeating four bars")
                        }
                    }
                }
                pcm = try await job.value
                try Task.checkCancellation()
            } catch {
                job.cancel()
                _ = await job.result
                if Task.isCancelled { throw CancellationError() }
                throw error
            }
            index += 1
            let last = sections == index
            let audio = try stream.append(pcm, last: last)
            try player.enqueue(audio)
            let seconds = Double(audio.count) / 96000
            let elapsed = began.duration(to: ContinuousClock.now).components.seconds
            Self.report("Section \(index) • \(role) • \(Int(seconds.rounded()))s queued • \(Int(elapsed))s render")
            if !playing && (index >= 2 || last) {
                try player.start()
                playing = true
                Self.report(muted ? "Playing muted" : "Playing • Ctrl-C to stop")
            }
        }
        while player.pending > 0 {
            try player.checkOutput()
            try await Task.sleep(for: .milliseconds(150))
        }
        try player.checkOutput()
        try player.finishRecording()
        Self.report("Complete • \(index) sections • \(extra) repeats • \(player.underruns) underruns")
    }

    static func launch(_ args: [String]) -> Never {
        do {
            let command = try parse(args)
            let task = Task.detached { try await command.run() }
            let sources = [SIGINT, SIGTERM].map { number in
                signal(number, SIG_IGN)
                let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
                source.setEventHandler { task.cancel() }
                source.resume()
                return source
            }
            Task.detached {
                defer { sources.forEach { $0.cancel() } }
                do { try await task.value }
                catch is CancellationError { Darwin.exit(130) }
                catch { RadioCommand.exit(withError: error) }
                Darwin.exit(0)
            }
            dispatchMain()
        } catch { RadioCommand.exit(withError: error) }
    }
}
