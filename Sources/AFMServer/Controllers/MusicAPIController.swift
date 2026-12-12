import Foundation
import Vapor

struct MusicAPIController: RouteCollection {
    let service: ACEMusic

    private struct Input: Content {
        let model: String?
        let prompt: String
        let lyrics: String?
        let duration: Double?
        let seed: UInt32?
        let response_format: String?
    }

    func boot(routes: RoutesBuilder) throws {
        routes.on(.POST, "v1", "audio", "music", body: .collect(maxSize: "64kb")) { req async throws -> Response in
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
            do {
                let audio = try await service.generate(
                    model: input.model ?? ACEMusic.modelID, prompt: input.prompt, lyrics: input.lyrics ?? "",
                    duration: input.duration ?? 30, seed: input.seed, format: format)
                let response = Response(status: .ok, body: .init(data: audio))
                response.headers.replaceOrAdd(name: .contentType, value: format == "mp3" ? "audio/mpeg" : "audio/\(format)")
                response.headers.replaceOrAdd(name: .cacheControl, value: "no-store")
                return response
            } catch let error as ACEMusic.Failure {
                let status: HTTPResponseStatus
                switch error {
                case .invalid: status = .badRequest
                case .busy: status = .tooManyRequests
                case .timeout: status = .gatewayTimeout
                case .unavailable, .wrongService: status = .serviceUnavailable
                case .badAudio, .failed, .radioSession: status = .badGateway
                }
                throw Abort(status, reason: error.localizedDescription)
            }
        }
    }
}
