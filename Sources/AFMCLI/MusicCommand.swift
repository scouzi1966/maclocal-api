import AFMKitMusic
import AFMServer
import ArgumentParser
import Foundation

struct MusicCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "music",
        abstract: "Generate one song using ACE Music V1 Flash on Apple silicon.",
        discussion: """
        afm music --ace-models /path/to/models -s "Warm piano jazz" -o piano.wav
        For the local service, first run acemusic service start --backend mlx.
        afm music -s "Warm piano jazz" --duration 30 --seed 7 -o piano.flac
        Native generation supports WAV. The service also supports FLAC and MP3.
        Existing files are preserved.
        """)

    @Option(name: [.customShort("m"), .long], help: "Local ACE Music model identifier.")
    var model: String = ACEMusic.modelID
    @Option(name: [.customShort("s"), .long], help: "Describe the music, mood and instrumentation.")
    var prompt: String
    @Option(help: "Optional lyrics. Omit for instrumental music.")
    var lyrics: String = ""
    @Option(help: "Target duration in seconds, 0.08–180 native or 0.08–600 with the service.")
    var duration: Double = 30
    @Option(help: "Optional sampling seed.")
    var seed: UInt32?
    @Option(name: [.customShort("o"), .long], help: "New audio file (.wav, .flac or .mp3).")
    var output: String
    @Option(help: "Loopback port shown by acemusic ps.")
    var acePort: UInt16?
    @Option(help: "Native model directory. Defaults to AFM_ACE_MUSIC_MODELS if set.")
    var aceModels: String?

    func run() async throws {
        let file = URL(fileURLWithPath: output)
        guard !FileManager.default.fileExists(atPath: file.path) else {
            throw ValidationError("Output file already exists.")
        }
        do {
            let service = try await MusicBackend.make(models: aceModels, port: acePort)
            let data = try await service.generate(
                model: model, prompt: prompt, lyrics: lyrics, duration: duration,
                seed: seed, format: file.pathExtension.lowercased())
            try data.write(to: file, options: .withoutOverwriting)
            print(file.path)
        } catch let failure as ACEMusic.Failure {
            throw ValidationError(failure.localizedDescription)
        }
    }
}
