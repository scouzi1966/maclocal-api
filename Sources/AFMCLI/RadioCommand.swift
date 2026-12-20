import AFMKitMusic
import AFMServer
import ArgumentParser
import Darwin
@preconcurrency import Dispatch
import Foundation

struct RadioCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "radio",
        abstract: "Improvise an ongoing jazz performance with ACE Music on Apple silicon.",
        discussion: """
        afm radio -s "Smoky jazz club, warm and mellow" --bpm 96
        afm radio --seed 1966 --sections 3 --output set.wav
        Wait for two sections to buffer. Press Ctrl-C to stop. Use --ace-models for native
        generation or --ace-port for the loopback service. Use afm music for a standalone song.
        """)

    @Option(name: [.customShort("s"), .long], help: "Describe the sound of the quartet.")
    var prompt = MusicRadio.defaultPrompt
    @Option(help: "Quarter notes per minute (70–160).")
    var bpm = MusicBackend.defaultRadioTempo
    @Option(help: "Bars per render (16–48). Four bars carry over to the next section.")
    var bars = MusicBackend.defaultRadioBars
    @Option(help: "Starting seed for the melody and performance.")
    var seed: UInt32?
    @Option(help: "Stop after this many sections. Omit for continuous playback.")
    var sections: Int?
    @Option(name: [.customShort("o"), .long], help: "Also record a finite set to a new stereo WAV.")
    var output: String?
    @Flag(help: "Run the playback clock silently, including when recording.")
    var muted = false
    @Option(help: "Local ACE Music port (default \(MusicBackend.defaultServicePort)).")
    var acePort: UInt16?
    @Option(help: "Local model directory for native ACE Music generation.")
    var aceModels: String?

    private static func report(_ event: MusicRadio.Event) {
        let line: String
        switch event {
        case let .buffering(bpm, seed):
            line = "AFM Radio • \(bpm) BPM • seed \(seed) • buffering the opening"
        case let .retry(attempt):
            line = "Incomplete ACE take • rendering the same bars again (\(attempt)/2)"
        case let .adjustment(actual, expected):
            line = "ACE rendered \(actual)s for a \(expected)s score • adjusting shared bars"
        case .vamp:
            line = "Waiting for ACE • repeating four bars"
        case let .queued(section, role, seconds, renderTime):
            let elapsed = Double(renderTime.components.seconds) + Double(renderTime.components.attoseconds) / 1e18
            let timing = String(format: "%.2fs queued • %.2fs render", seconds, elapsed)
            line = "Section \(section) • \(role) • \(timing)"
        case let .playing(muted):
            line = muted ? "Playing muted" : "Playing • Ctrl-C to stop"
        case let .completed(sections, repeats, underruns):
            line = "Complete • \(sections) sections • \(repeats) repeats • \(underruns) underruns"
        @unknown default:
            return
        }
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    func run() async throws {
        let destination = output.map { URL(fileURLWithPath: $0) }
        do {
            try MusicRadio.validate(prompt: prompt, bpm: bpm, bars: bars, sections: sections, output: destination)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        let service = try await MusicBackend.make(models: aceModels, port: acePort)
        do {
            try await MusicRadio(generator: service).play(
                prompt: prompt, bpm: bpm, bars: bars, seed: seed, sections: sections,
                muted: muted, output: destination, progress: Self.report
            )
        } catch is CancellationError {
            // AFMKit requests a stop and leaves any partial take recoverable.
            if service is ACEMusic {
                let message = "Radio stopped. Check the ACE Music library for a recoverable partial take.\n"
                FileHandle.standardError.write(Data(message.utf8))
            }
            throw CancellationError()
        }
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
