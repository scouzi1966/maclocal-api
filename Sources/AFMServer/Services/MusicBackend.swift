import AFMKitMusic
import AFMKitMusicMLX
import Foundation

/// Shared by music, radio and the opt-in local HTTP endpoint. Only configuration
/// supplied by the operator may select the model directory or service port.
public enum MusicBackend {
    public static let defaultServicePort: UInt16 = 23765
    public static let defaultDuration: Double = 30
    public static let defaultRadioTempo = 96
    public static let defaultRadioBars = 24

    enum Selection: Equatable {
        case native(URL)
        case service(UInt16)

        func generator() throws -> any MusicGenerating {
            switch self {
            case .native(let directory):
                return try NativeACEMusic(modelDirectory: directory)
            case .service(let port):
                return ACEMusic(port: port)
            }
        }
    }

    enum ConfigurationError: LocalizedError {
        case conflict, invalidDirectory, invalidPort

        var errorDescription: String? {
            switch self {
            case .conflict: "Choose either a local ACE Music models directory or a service port."
            case .invalidDirectory: "Expected a local ACE Music models directory."
            case .invalidPort: "Expected a valid local ACE Music port separate from AFM."
            }
        }
    }

    static func resolve(models: String?, port: UInt16?,
                        environment: [String: String]) throws -> Selection {
        let servicePort = environment["AFM_ACE_MUSIC_PORT"]
        if let path = models ?? environment["AFM_ACE_MUSIC_MODELS"] {
            guard port == nil, servicePort == nil else { throw ConfigurationError.conflict }
            guard !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ConfigurationError.invalidDirectory
            }
            return .native(URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true))
        }
        guard let local = port ?? UInt16(servicePort ?? String(defaultServicePort)), local > 0 else {
            throw ConfigurationError.invalidPort
        }
        return .service(local)
    }

    public static func make(models: String?, port: UInt16?) async throws -> any MusicGenerating {
        try resolve(models: models, port: port, environment: ProcessInfo.processInfo.environment).generator()
    }
}
