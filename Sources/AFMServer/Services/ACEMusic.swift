import Foundation

/// Local client for ACE Music V1 Flash. No provider URL or path comes from a request.
public actor ACEMusic {
    public static let modelID = "ACE-Music/ACE-Music-V1-Flash"

    public enum Failure: LocalizedError {
        case invalid, unavailable, wrongService, busy, failed, timeout, badAudio, radioSession

        public var errorDescription: String? {
            switch self {
            case .invalid: "Expected ACE-Music/ACE-Music-V1-Flash, a nonempty prompt, 0.08–600 seconds and wav, flac or mp3."
            case .unavailable: "Cannot reach ACE Music. Start the local service with acemusic service start --backend mlx and check its port."
            case .wrongService: "This port is not serving ACE Music with MLX for both models. If staged, restart ACE with ACEMUSIC_AUTO_CONFIG=0 and both backends set to mlx."
            case .busy: "Another AFM music request is still running."
            case .failed: "ACE Music did not finish the song. Check the local service."
            case .timeout: "ACE Music timed out. Check the session in the local ACE Music library."
            case .radioSession: "Cannot verify or discard the temporary ACE radio session. Check the ACE Music library."
            case .badAudio: "ACE Music returned invalid or oversized audio."
            }
        }
    }

    private struct Options: Encodable {
        let caption: String
        let lyrics: String
        let duration: Double
        let max_duration: Double
        let seed: UInt32?
        var score: String? = nil
    }

    private struct Identity: Decodable { let service: String }
    private struct Info: Decodable { let lm_backend: String; let audio_backend: String }
    private struct Song: Decodable {
        struct Input: Decodable { let seed: UInt32?; let score: String? }
        struct Entry: Decodable { let rating: Int?; let workspace: String? }
        let id: String
        let status: String
        let options: Input?
        let song: Entry?
    }
    typealias Transport = @Sendable (URLRequest, Int) async throws -> Data
    private let port: UInt16
    private let send: Transport
    private var active = false

    public init(port: UInt16 = 23765) {
        self.port = port
        self.send = { request, limit in try await LocalDownload.fetch(request, limit: limit) }
    }

    init(transport: @escaping Transport) {
        port = 23765
        send = transport
    }

    private func call(_ path: String, body: Data? = nil, limit: Int = 1_048_576) async throws -> Data {
        try Task.checkCancellation()
        guard let url = URL(string: "http://127.0.0.1:\(port)/api/\(path)") else { throw Failure.invalid }
        var request = URLRequest(url: url, timeoutInterval: limit > 1_048_576 ? 180 : 30)
        if let body {
            request.httpMethod = "POST"
            request.httpBody = body
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        do {
            return try await send(request, limit)
        } catch let error as URLError {
            if error.code == .timedOut { throw Failure.timeout }
            if error.code == .cancelled && Task.isCancelled { throw CancellationError() }
            throw Failure.unavailable
        }
    }

    private func checkService() async throws {
        let decoder = JSONDecoder()
        do {
            let identity = try decoder.decode(Identity.self, from: await call("identity"))
            guard identity.service == "acemusic" else { throw Failure.wrongService }
            let info = try decoder.decode(Info.self, from: await call("info"))
            guard info.lm_backend == "mlx", info.audio_backend == "mlx" else { throw Failure.wrongService }
        } catch is DecodingError {
            throw Failure.wrongService
        }
    }

    public func generate(model: String = ACEMusic.modelID, prompt: String, lyrics: String = "",
                         duration: Double = 30, seed: UInt32? = nil, format: String = "wav") async throws -> Data {
        try await render(model: model, prompt: prompt, lyrics: lyrics, duration: duration,
                         seed: seed, format: format, score: nil)
    }

    /// Only the radio command generates disposable sections. Never expose cleanup through the HTTP API.
    public func radioSection(prompt: String, score: String, duration: Double, seed: UInt32) async throws -> [Float] {
        guard !score.isEmpty else { throw Failure.invalid }
        let wav = try await render(model: Self.modelID, prompt: prompt, lyrics: "", duration: duration,
                                   seed: seed, format: "wav", score: score)
        return try RadioPCM.decode(wav, seconds: duration)
    }

    private func render(model: String, prompt: String, lyrics: String, duration: Double,
                        seed: UInt32?, format: String, score: String?) async throws -> Data {
        guard model == Self.modelID, port > 0, (0.08...600).contains(duration),
              ["wav", "flac", "mp3"].contains(format),
              !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw Failure.invalid }
        guard !active else { throw Failure.busy }
        active = true
        defer { active = false }
        let options = Options(caption: prompt, lyrics: lyrics, duration: duration, max_duration: duration, seed: seed, score: score)
        let payload = try JSONEncoder().encode(options)
        guard payload.count <= 63_000 else { throw Failure.invalid }
        try await checkService()
        let decoder = JSONDecoder()
        let created = try await call("sessions", body: payload)
        guard var song = try? decoder.decode(Song.self, from: created),
              song.id.range(of: #"^[A-Za-z0-9_-]{1,64}\z"#, options: .regularExpression) != nil else {
            throw Failure.failed
        }
        let path = "sessions/\(song.id)"
        let deadline = ContinuousClock.now + .seconds(1800)
        if let score {
            guard song.id.range(of: #"^[a-f0-9]{32}\z"#, options: .regularExpression) != nil,
                  song.options?.score == score, song.options?.seed == seed else { throw Failure.radioSession }
        }
        do {
            while song.status != "complete" {
                guard ["created", "queued", "running"].contains(song.status) else { throw Failure.failed }
                guard ContinuousClock.now < deadline else { throw Failure.timeout }
                try await Task.sleep(for: .seconds(1))
                let data = try await call(path)
                guard let updated = try? decoder.decode(Song.self, from: data), updated.id == song.id else {
                    throw Failure.failed
                }
                song = updated
            }
            let audio = try await call("\(path)/\(format)", limit: 256 * 1024 * 1024)
            guard Self.validAudio(audio, format: format) else { throw Failure.badAudio }
            if let score {
                // Recheck the newly minted session before removal. Leave edited, moved or rated songs alone.
                let current = try decoder.decode(Song.self, from: await call(path))
                guard current.id == song.id, current.status == "complete",
                      current.options?.score == score, current.options?.seed == seed else {
                    throw Failure.radioSession
                }
                if current.song?.rating == 0, current.song?.workspace == "default" {
                    let body = try JSONEncoder().encode(["action": "delete_song", "id": song.id])
                    _ = try await call("library", body: body)
                } else if current.song?.rating == nil || current.song?.workspace == nil {
                    throw Failure.radioSession
                }
            }
            return audio
        } catch {
            if Task.isCancelled, score != nil, song.status != "complete" {
                // Do not shut down the shared service. A partial take remains recoverable.
                await Task.detached { [self] in
                    _ = try? await call(path + "/stop", body: Data("{}".utf8))
                }.value
            }
            throw error
        }
    }

    static func validAudio(_ data: Data, format: String) -> Bool {
        guard data.count > 44 else { return false }
        switch format {
        case "wav": return data.starts(with: "RIFF".utf8) && data.dropFirst(8).starts(with: "WAVE".utf8)
        case "flac": return data.starts(with: "fLaC".utf8)
        case "mp3": return data.starts(with: "ID3".utf8) || (data.first == 0xff && data[data.startIndex + 1] & 0xe0 == 0xe0)
        default: return false
        }
    }
}

private final class LocalDownload: NSObject, URLSessionDownloadDelegate {
    let limit: Int
    init(limit: Int) { self.limit = limit }

    static func fetch(_ request: URLRequest, limit: Int) async throws -> Data {
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        config.urlCache = nil
        config.timeoutIntervalForResource = 240
        let session = URLSession(configuration: config, delegate: LocalDownload(limit: limit), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        let (url, response) = try await session.download(for: request)
        defer { try? FileManager.default.removeItem(at: url) }
        guard let http = response as? HTTPURLResponse else { throw ACEMusic.Failure.failed }
        switch http.statusCode {
        case 200..<300: break
        case 400, 422: throw ACEMusic.Failure.invalid
        case 409, 429: throw ACEMusic.Failure.busy
        case 503: throw ACEMusic.Failure.unavailable
        default: throw ACEMusic.Failure.failed
        }
        let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
        guard let size, size <= limit else { throw ACEMusic.Failure.badAudio }
        return try Data(contentsOf: url, options: .mappedIfSafe)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {}

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        if totalBytesWritten > Int64(limit) || totalBytesExpectedToWrite > Int64(limit) {
            downloadTask.cancel()
        }
    }
}
