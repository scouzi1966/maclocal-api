import Foundation
import AFMKit
import Vapor

/// In-memory registry of inflight chat completion requests, keyed by the
/// `request_id` minted (or echoed) by `RequestIDMiddleware`. Used by:
///
/// - **T1.5 — `/v1/chat/completions/{id}/cancel`** to cancel a turn the agent
///   has decided is no longer wanted.
/// - **T1.4 — client-disconnect cancellation** as a fallback when the streaming
///   closure detects a closed connection and wants to short-circuit the
///   generator.
///
/// The registry stores a `@Sendable` cancel closure rather than the `Task`
/// itself so callers can compose multiple cancellation effects (e.g. cancel
/// the asyncStream task plus the underlying model generator) under one id.
actor InflightRequestRegistry {
    typealias Registration = UUID

    private var inflight: [String: [Registration: @Sendable () -> Void]] = [:]
    private var closing = false

    // Client-supplied request IDs are not necessarily unique. Scope
    // conversation cancellation to the owning registration.
    private var conversations: [Registration: (conversation: String, key: String, requestID: String)] = [:]

    /// Number of currently-tracked requests. Useful for tests / metrics.
    var count: Int { inflight.values.reduce(0) { $0 + $1.count } }

    /// Register a cancel closure for `id` and return its ownership token.
    /// Multiple requests may share a client-provided id without overwriting
    /// each other's cancellation state.
    /// No-op for empty ids — callers that don't run behind RequestIDMiddleware
    /// won't have one.
    @discardableResult
    func register(
        id: String,
        conversation: String? = nil,
        streamKey: String? = nil,
        cancel: @escaping @Sendable () -> Void
    ) -> Registration? {
        guard !closing else {
            cancel()
            return nil
        }
        guard !id.isEmpty else { return nil }
        let registration = Registration()
        inflight[id, default: [:]][registration] = cancel
        if let conversation, !conversation.isEmpty, conversation.utf8.count <= 1024,
           let streamKey, streamKey.utf8.count == 32, streamKey.allSatisfy(\.isHexDigit) {
            conversations[registration] = (conversation, streamKey, id)
        }
        return registration
    }

    /// Track non-chat generation without exposing batch work through the
    /// single-chat cancel endpoint. Registration and closure are actor-isolated.
    func untilShutdown<Value: Sendable>(
        _ operation: @escaping @Sendable () async throws -> Value
    ) async throws -> Value {
        guard !closing else { throw Abort(.serviceUnavailable, reason: "Server is shutting down") }
        let id = UUID().uuidString
        let task = Task {
            try Task.checkCancellation()
            return try await operation()
        }
        let registration = register(id: id, cancel: { task.cancel() })
        defer { release(id: id, registration: registration) }
        return try await withTaskCancellationHandler {
            try await task.value
        } onCancel: {
            task.cancel()
        }
    }

    /// Close admission and signal all live phases before HTTP shutdown waits
    /// for clients. A late registration cannot slip between these operations.
    func shutdown() {
        closing = true
        let pending = inflight
        inflight.removeAll()
        conversations.removeAll()
        for group in pending.values {
            for cancel in group.values { cancel() }
        }
    }

    /// Remove `id` from the registry without firing the cancel closure.
    /// Called from `defer` in the request handler when work completes normally.
    func release(id: String, registration: Registration?) {
        guard !id.isEmpty else { return }
        guard let registration else { return }
        conversations[registration] = nil
        inflight[id]?.removeValue(forKey: registration)
        if inflight[id]?.isEmpty == true {
            inflight.removeValue(forKey: id)
        }
    }

    /// Both values must match a single live turn. A stale Stop must not
    /// cancel a follow-up or a different client using the same conversation.
    func cancelConversation(_ conversation: String, streamKey: String) -> Bool {
        let matches = conversations.filter { $0.value.conversation == conversation && $0.value.key == streamKey }
        guard matches.count == 1, let (registration, owner) = matches.first,
              let cancel = inflight[owner.requestID]?[registration] else { return false }
        release(id: owner.requestID, registration: registration)
        cancel()
        return true
    }

    /// Cancel `id` and return whether it was found. Removes the entry as a
    /// side effect so subsequent cancels are no-ops.
    @discardableResult
    func cancel(id: String) -> Bool {
        guard let cancellations = inflight.removeValue(forKey: id) else { return false }
        for (registration, cancel) in cancellations {
            conversations[registration] = nil
            cancel()
        }
        return true
    }
}

/// Bridges the gap between (a) the request handler's synchronous registration
/// of a cancel closure with `InflightRequestRegistry` and (b) the deferred
/// creation of the actual streaming `Task` inside Vapor's `asyncStream`
/// closure. The registry stores `cancel(handle.cancel)`; the asyncStream
/// closure later calls `handle.assign(bodyTask)`. If a cancellation arrived
/// before assignment, `assign` immediately cancels the task it just received.
///
/// Without this, there's a small race window between when the request handler
/// returns the streaming Response and when the asyncStream closure spawns the
/// body Task — a cancel arriving in that window would 404 silently.
final class CancellableTaskHandle: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelCurrentTask: (@Sendable () -> Void)?
    private var cancelledEarly: Bool = false

    /// Assign the current request phase. Admission, media preflight, ordinary
    /// generation, and streaming body tasks can have different result types.
    func assign<Success: Sendable, Failure: Error>(_ task: Task<Success, Failure>) {
        lock.lock(); defer { lock.unlock() }
        if cancelledEarly {
            task.cancel()
        }
        cancelCurrentTask = { task.cancel() }
    }

    /// Called from the registry's cancel closure (typically from another HTTP
    /// request handler — `CancelController.cancel`).
    func cancel() {
        lock.lock(); defer { lock.unlock() }
        cancelledEarly = true
        cancelCurrentTask?()
    }
}

extension Application {
    private struct InflightRegistryKey: StorageKey {
        typealias Value = InflightRequestRegistry
    }

    /// Process-wide inflight registry. Lazily created on first access.
    var inflightRegistry: InflightRequestRegistry {
        if let registry = storage[InflightRegistryKey.self] {
            return registry
        }
        let registry = InflightRequestRegistry()
        storage[InflightRegistryKey.self] = registry
        return registry
    }
}

extension Request {
    /// Convenience accessor for the application-wide inflight registry.
    var inflightRegistry: InflightRequestRegistry {
        application.inflightRegistry
    }
}
