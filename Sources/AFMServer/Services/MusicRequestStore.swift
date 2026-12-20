import AFMKitMusic
import AFMKitMusicMLX
import CryptoKit
import Foundation

/// One store per local music endpoint. A keyed render outlives a disconnected
/// HTTP client. The shared service's library remains the authoritative copy.
actor MusicRequestStore {
    static let maximumKeyBytes = 128
    private static let maximumEntries = 64
    private static let audioBudget = 256 * 1024 * 1024
    private static let retention: Duration = .seconds(600)

    enum Failure: Error {
        case invalidKey, conflict, unavailable, busy
    }

    struct Render: Encodable, Sendable {
        let model: String
        let prompt: String
        let lyrics: String
        let duration: Double
        let seed: UInt32?
        let format: String

        func generate(using service: any MusicGenerating) async throws -> Data {
            try await service.generate(model: model, prompt: prompt, lyrics: lyrics,
                                       duration: duration, seed: seed, format: format)
        }
    }

    private struct Pending {
        let key: String
        let fingerprint: Data
        let task: Task<Data, Error>
    }

    private struct Saved {
        let fingerprint: Data
        let expiry: ContinuousClock.Instant
        var audio: Data?
    }

    private var active: Pending?
    private var saved: [String: Saved] = [:]
    private let byteLimit: Int

    private let now: @Sendable () -> ContinuousClock.Instant

    init(byteLimit: Int = MusicRequestStore.audioBudget,
         now: @escaping @Sendable () -> ContinuousClock.Instant = { .now }) {
        self.now = now
        self.byteLimit = byteLimit
    }

    func generate(_ request: Render, keys: [String], using service: any MusicGenerating) async throws -> Data {
        guard let key = keys.first else { return try await request.generate(using: service) }
        guard keys.count == 1, !key.isEmpty, key.utf8.count <= Self.maximumKeyBytes,
              key.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "._:-".contains($0)) }) else {
            throw Failure.invalidKey
        }

        // Hash the effective arguments, including defaults. Do not keep prompts
        // or lyrics in the replay table after a render has finished.
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let fingerprint = Data(SHA256.hash(data: try encoder.encode(request)))
        // A suspended process may resume before its scheduled cleanup runs.
        let instant = now()
        saved = saved.filter { $0.value.expiry > instant }
        if let entry = saved[key] {
            guard entry.fingerprint == fingerprint else { throw Failure.conflict }
            guard let audio = entry.audio else { throw Failure.unavailable }
            return audio
        }
        if let active {
            guard active.key == key else { throw Failure.busy }
            guard active.fingerprint == fingerprint else { throw Failure.conflict }
            return try await active.task.value
        }
        guard saved.count < Self.maximumEntries else { throw Failure.busy }

        let task = Task { try await request.generate(using: service) }
        active = Pending(key: key, fingerprint: fingerprint, task: task)
        defer { active = nil }
        do {
            let audio = try await task.value
            save(key: key, fingerprint: fingerprint, audio: audio)
            return audio
        } catch {
            switch error {
            case ACEMusic.Failure.busy, ACEMusic.Failure.invalid, ACEMusic.Failure.wrongService,
                 NativeACEMusic.Failure.busy, NativeACEMusic.Failure.invalid, NativeACEMusic.Failure.missingAssets:
                break // The backend rejected the request before generation.
            default:
                // A timeout can mean the service already accepted the song.
                save(key: key, fingerprint: fingerprint, audio: nil)
            }
            throw error
        }
    }

    private func save(key: String, fingerprint: Data, audio: Data?) {
        let expiry = now() + Self.retention
        saved[key] = Saved(fingerprint: fingerprint, expiry: expiry, audio: audio)
        // Keep the key even when its audio has to be evicted. Never turn an
        // identical retry into a fresh session during the retention window.
        var size = saved.values.reduce(0) { $0 + ($1.audio?.count ?? 0) }
        for (key, entry) in saved.sorted(by: { $0.value.expiry < $1.value.expiry }) {
            guard size > byteLimit else { break }
            size -= entry.audio?.count ?? 0
            saved[key]?.audio = nil
        }
        Task { [weak self] in
            try? await Task.sleep(for: Self.retention)
            await self?.expire(key, expiry: expiry)
        }
    }

    private func expire(_ key: String, expiry: ContinuousClock.Instant) {
        // A delayed cleanup must not evict a newer render using the same key.
        guard saved[key]?.expiry == expiry else { return }
        saved[key] = nil
    }
}
