import AFMKitMusic
import AFMKitMusicMLX
import Foundation
import Vapor

struct MusicAPIController: RouteCollection {
    private static let bodyLimit: ByteCount = "64kb"
    private let requests = MusicRequestStore()
    let service: any MusicGenerating

    private struct Input: Content {
        let model: String?
        let prompt: String
        let lyrics: String?
        let duration: Double?
        let seed: UInt32?
        let response_format: String?
    }

    func boot(routes: RoutesBuilder) throws {
        routes.on(.POST, "v1", "audio", "music", body: .collect(maxSize: Self.bodyLimit)) { req async throws -> Response in
            guard Server.isLoopbackWebAddress(req.remoteAddress?.ipAddress),
                  Server.isTrustedWebHost(req.headers.first(name: .host)),
                  req.headers.first(name: .origin) == nil else {
                throw Abort(.forbidden, reason: "Music generation requires a local, non-browser request.")
            }
            guard req.headers.contentType?.type == "application",
                  req.headers.contentType?.subType == "json" else {
                throw Abort(.unsupportedMediaType)
            }
            let input = try req.content.decode(Input.self)
            let format = input.response_format ?? "wav"
            guard ["wav", "flac", "mp3"].contains(format) else {
                throw Abort(.badRequest, reason: "Unsupported music response format.")
            }
            let render = MusicRequestStore.Render(
                model: input.model ?? ACEMusic.modelID, prompt: input.prompt, lyrics: input.lyrics ?? "",
                duration: input.duration ?? MusicBackend.defaultDuration, seed: input.seed, format: format)
            do {
                let audio = try await requests.generate(render, keys: req.headers["Idempotency-Key"], using: service)
                let response = Response(status: .ok, body: .init(data: audio))
                response.headers.replaceOrAdd(name: .contentType, value: format == "mp3" ? "audio/mpeg" : "audio/\(format)")
                response.headers.replaceOrAdd(name: .cacheControl, value: "no-store")
                return response
            } catch let error as MusicRequestStore.Failure {
                switch error {
                case .invalidKey:
                    throw Abort(.badRequest, reason: "Expected a single valid Idempotency-Key.")
                case .conflict:
                    throw Abort(.conflict, reason: "Idempotency-Key already used with different music options.")
                case .unavailable:
                    throw Abort(.conflict, reason: "Cannot replay this render. Check the ACE Music library before retrying.")
                case .busy:
                    throw Abort(.tooManyRequests, reason: "Music request capacity reached. Retry later with the same key.")
                }
            } catch let error as ACEMusic.Failure {
                let status: HTTPResponseStatus
                switch error {
                case .invalid: status = .badRequest
                case .busy: status = .tooManyRequests
                case .timeout: status = .gatewayTimeout
                case .unavailable, .wrongService: status = .serviceUnavailable
                case .badAudio, .failed, .radioSession: status = .badGateway
                @unknown default: throw Abort(.badGateway, reason: "ACE Music generation failed.")
                }
                throw Abort(status, reason: error.localizedDescription)
            } catch let error as NativeACEMusic.Failure {
                switch error {
                case .invalid:
                    throw Abort(.badRequest, reason: "Native ACE Music requires the V1 Flash model, a prompt, 0.08–180 seconds and WAV output.")
                case .busy:
                    throw Abort(.tooManyRequests, reason: "Another music request is in progress.")
                case .missingAssets:
                    throw Abort(.serviceUnavailable, reason: "Native ACE Music assets are unavailable.")
                case .badAudio:
                    throw Abort(.internalServerError, reason: "Native ACE Music produced invalid audio.")
                @unknown default:
                    throw Abort(.internalServerError, reason: "Native ACE Music generation failed.")
                }
            } catch {
                // Native decoding and MLX errors may contain filesystem paths.
                throw Abort(.internalServerError, reason: "Music generation failed.")
            }
        }
    }
}
