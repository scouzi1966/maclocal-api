#if AFM_INFERENCE_PROFILES
import AFMKit
import AFMKitMLX
import ArgumentParser
import CryptoKit
import Darwin
import Foundation

extension AFMInferenceProfileStore {
    static var commandStore: Self {
        if let path = ProcessInfo.processInfo.environment["AFM_PROFILE_DIR"], path.hasPrefix("/") {
            return .init(directory: URL(fileURLWithPath: path, isDirectory: true))
        }
        return .init()
    }
}

private struct ModelProfileSelection: Sendable {
    let modelID: String
    let store = AFMInferenceProfileStore.commandStore

    var location: URL {
        let key = SHA256.hash(data: Data(modelID.utf8)).map { String(format: "%02x", $0) }.joined()
        return store.directory.appendingPathComponent("defaults").appendingPathComponent(key)
    }

    func current() throws -> String? {
        guard FileManager.default.fileExists(atPath: location.path) else { return nil }
        let name = try String(contentsOf: location, encoding: .utf8)
        guard AFMInferencePreset(rawValue: name) != nil || AFMInferenceProfileStore.isCustomName(name)
        else { throw AFMProfileError("Invalid saved profile name. Use --profile balanced --profile-default to reset.") }
        return name
    }

    func remember(_ name: String) throws {
        let policy = try store.load(name)
        guard policy.model == nil || policy.model == modelID else {
            throw AFMProfileError("This profile belongs to a different model")
        }
        try FileManager.default.createDirectory(at: location.deletingLastPathComponent(),
                                               withIntermediateDirectories: true,
                                               attributes: [.posixPermissions: 0o700])
        try Data(name.utf8).write(to: location, options: .atomic)
    }

    func choices() throws -> [String] {
        try store.names().filter {
            guard let profile = try? store.load($0) else { return false }
            return profile.model == nil || profile.model == modelID
        }
    }
}

extension MlxCommand {
    mutating func configureInferenceProfile(modelID: String, store: AFMMLXModelStore) throws -> InferenceProfileControls? {
        let selection = ModelProfileSelection(modelID: modelID)
        guard [profileShow, profileSave != nil, profileDefault].filter({ $0 }).count <= 1 else {
            throw ValidationError("Choose one profile management action")
        }
        var choice = try inferenceProfile ?? selection.current()
        let managing = profileShow || profileDefault || profileSave != nil
        // Do not reinterpret existing manual tuning or benchmark environments.
        let unmanaged = choice == nil && !managing
        if unmanaged && !webui && !tui { return nil }
        if choice == "pick" {
            guard isatty(STDIN_FILENO) != 0 && isatty(STDOUT_FILENO) != 0 else {
                throw ValidationError("Profile picker needs an interactive terminal")
            }
            let entries = try selection.choices().map {
                CachedModelEntry(id: $0, loadIdentifier: $0, source: "")
            }
            guard let picked = runInteractiveModelPicker(models: entries, profiles: true) else { throw ExitCode.success }
            choice = picked
        }
        let name = choice ?? "balanced"
        var policy = try selection.store.load(name)
        let directory = store.localDirectory(for: modelID) ?? (modelID.hasPrefix("/") || modelID.hasPrefix(".")
            ? URL(fileURLWithPath: modelID) : nil)
        let family = AFMInferenceProfile.Family.identify(directory: directory)
        if let kvBits { policy.kvBits = kvBits }
        if let concurrent { policy.concurrent = concurrent }
        if let prefillStepSize { policy.prefillStepSize = prefillStepSize }
        if disablePrefixCaching { policy.prefixCaching = false }
        if deprecatedEnablePrefixCaching && !disablePrefixCaching { policy.prefixCaching = true }
        if mtp { policy.mtp = true }
        if let requestedMTPDepth { policy.mtpDepth = requestedMTPDepth }
        if let mtpModel, !unmanaged || mtp { policy.assistant = mtpModel }
        let plan: AFMInferenceProfile.Plan
        do {
            plan = try policy.resolve(modelID: modelID, family: family)
        } catch {
            if unmanaged { return nil }
            throw error
        }
        let environment = ProcessInfo.processInfo.environment
        do {
            try plan.validateEnvironment(environment.merging(plan.environment) { existing, _ in existing })
        } catch {
            if unmanaged { return nil }
            throw ValidationError(error.localizedDescription)
        }
        if let profileSave {
            policy.model = modelID
            let url = try selection.store.saveCopy(policy, named: profileSave)
            print("Saved \(profileSave) at \(url.path)")
            return nil
        }
        if profileDefault {
            guard inferenceProfile != nil else { throw ValidationError("Select --profile NAME with --profile-default") }
            guard policy == (try selection.store.load(name)) else {
                throw ValidationError("Use --profile-save NAME to preserve overrides before selecting that name with --profile-default")
            }
            try selection.remember(name)
            print("Next launch for this model: \(name). Explicit --profile takes precedence.")
            return nil
        }
        if profileShow {
            struct Preview: Encodable {
                let profile: String
                let model: String
                let approximate: Bool
                let settings: AFMInferenceProfile.Plan
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            let preview = Preview(profile: name, model: modelID, approximate: plan.approximate, settings: plan)
            print(String(decoding: try encoder.encode(preview), as: UTF8.self))
            return nil
        }
        // The CLI owns one model per process. DeepSeek reads certain switches
        // once, so install the vetted recipe before constructing any runtime.
        if !unmanaged {
            for (key, value) in plan.environment {
                guard setenv(key, value, 1) == 0 else { throw ValidationError("Could not configure \(key)") }
            }
            kvBits = plan.kvBits
            disablePrefixCaching = !plan.prefixCaching
            prefillStepSize = plan.prefillStepSize
            if plan.concurrent > 0 { concurrent = plan.concurrent }
            mtp = plan.mtp
            requestedMTPDepth = plan.mtpDepth
            mtpModel = plan.assistant
        }
        if verbose || choice != nil {
            fputs("Inference profile \(name) · \(plan.summary)\n", stderr)
            for note in plan.notes { fputs("\(note)\n", stderr) }
        }
        guard tui || webui else { return nil }
        return InferenceProfileControls(
            name: name, summary: ([plan.summary] + plan.notes).joined(separator: " "),
            choices: { try selection.choices() }, saved: { try selection.current() }
        ) { next, copy in
            var nextPolicy = try selection.store.load(next)
            if let copy {
                if let step = copy.prefillStepSize { nextPolicy.prefillStepSize = step }
                if let cache = copy.prefixCaching { nextPolicy.prefixCaching = cache }
                if let n = copy.concurrent { nextPolicy.concurrent = n }
                if let bits = copy.kvBits { nextPolicy.kvBits = bits }
                if let depth = copy.mtpDepth { nextPolicy.mtpDepth = depth }
            }
            _ = try nextPolicy.resolve(modelID: modelID, family: family)
            if let copy {
                nextPolicy.model = modelID
                try selection.store.saveCopy(nextPolicy, named: copy.name)
            }
            try selection.remember(copy?.name ?? next)
        }
    }
}
#endif
