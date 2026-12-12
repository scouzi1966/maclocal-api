import AFMServer
import ArgumentParser
import Foundation

struct MusicCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "music",
        abstract: "Generate music using ACE Music V1 Flash on the local MLX service.",
        discussion: """
        Start the official ACE Music service first with acemusic service start --backend mlx.
        afm music -s "Warm piano jazz" --duration 30 --seed 7 -o piano.flac
        The output extension selects wav, flac or mp3. Existing files are preserved.
        """)

    @Option(name: [.customShort("m"), .long], help: "Local ACE Music model identifier.")
    var model: String = ACEMusic.modelID
    @Option(name: [.customShort("s"), .long], help: "Describe the music, mood and instrumentation.")
    var prompt: String
    @Option(help: "Optional lyrics. Omit for instrumental music.")
    var lyrics: String = ""
    @Option(help: "Target duration in seconds, from 0.08 to 600.")
    var duration: Double = 30
    @Option(help: "Optional sampling seed.")
    var seed: UInt32?
    @Option(name: [.customShort("o"), .long], help: "New audio file (.wav, .flac or .mp3).")
    var output: String
    @Option(help: "Loopback port shown by acemusic ps.")
    var acePort: UInt16?

    func run() async throws {
        let file = URL(fileURLWithPath: output)
        guard !FileManager.default.fileExists(atPath: file.path) else {
            throw ValidationError("Output file already exists.")
        }
        let configured = ProcessInfo.processInfo.environment["AFM_ACE_MUSIC_PORT"] ?? "23765"
        guard let port = acePort ?? UInt16(configured), port > 0 else {
            throw ValidationError("Expected a valid local ACE Music port.")
        }
        do {
            let data = try await ACEMusic(port: port).generate(
                model: model, prompt: prompt, lyrics: lyrics, duration: duration,
                seed: seed, format: file.pathExtension.lowercased())
            try data.write(to: file, options: .withoutOverwriting)
            print(file.path)
        } catch let failure as ACEMusic.Failure {
            throw ValidationError(failure.localizedDescription)
        }
    }
}
