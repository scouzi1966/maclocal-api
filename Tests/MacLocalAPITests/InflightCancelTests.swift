import Foundation
import Testing

@testable import AFMKit
@testable import AFMServer

/// Tests for the inflight request registry that powers T1.4 (mid-stream cancel
/// on client disconnect) and T1.5 (POST /v1/chat/completions/{id}/cancel).
struct InflightCancelTests {
    @Test("shutdown cancels a running operation outside chat and prevents later work")
    func shutdownCancelsGeneration() async throws {
        let registry = InflightRequestRegistry()
        let started = AsyncStream<Void>.makeStream()
        let work = Task {
            try await registry.untilShutdown {
                started.continuation.finish()
                try await Task.sleep(for: .seconds(10))
            }
        }
        for await _ in started.stream {}
        await registry.shutdown()
        do {
            try await work.value
            Issue.record("Generation ran to completion after shutdown")
        } catch is CancellationError {}
        let late = TestFlag()
        await #expect(throws: (any Error).self) {
            try await registry.untilShutdown { late.set() }
        }
        #expect(!late.value)
        #expect(await registry.count == 0)
    }

    @Test("shutdown cancels shared IDs, forgets conversation keys and rejects late registrations")
    func shutdownClosesAdmission() async {
        let registry = InflightRequestRegistry()
        let key = String(repeating: "a", count: 32)
        let first = TestFlag()
        let second = TestFlag()
        let late = TestFlag()
        await registry.register(id: "shared", conversation: "a", streamKey: key, cancel: { first.set() })
        await registry.register(id: "shared", cancel: { second.set() })
        await registry.shutdown()
        await registry.shutdown()
        #expect(first.value && second.value)
        #expect(await registry.cancelConversation("a", streamKey: key) == false)
        let token = await registry.register(id: "new", cancel: { late.set() })
        #expect(token == nil)
        #expect(late.value)
        #expect(await registry.count == 0)
    }

    @Test("conversation cancellation is isolated even with a shared request ID")
    func cancelOnlyMatchingConversation() async {
        let registry = InflightRequestRegistry()
        let a = String(repeating: "a", count: 32)
        let b = String(repeating: "b", count: 32)
        let first = TestFlag()
        let second = TestFlag()
        await registry.register(id: "shared", conversation: "a", streamKey: a, cancel: { first.set() })
        let other = await registry.register(id: "shared", conversation: "a", streamKey: b, cancel: { second.set() })
        #expect(await registry.cancelConversation("a", streamKey: "invalid") == false)
        #expect(await registry.cancelConversation("other", streamKey: a) == false)
        #expect(await registry.cancelConversation("a", streamKey: a))
        #expect(first.value)
        #expect(!second.value)
        #expect(await registry.count == 1)
        #expect(await registry.cancelConversation("a", streamKey: a) == false)
        await registry.release(id: "shared", registration: other)
        #expect(await registry.cancelConversation("a", streamKey: b) == false)
        #expect(!second.value)
    }

    #if compiler(>=6.4)
    @Test("single-burst output uses elapsed time while multiple updates retain separate timings")
    func streamDurations() {
        let start = Date(timeIntervalSince1970: 0)
        let first = start.addingTimeInterval(1)
        let end = start.addingTimeInterval(2)
        let burst = ChatCompletionsController.streamDurations(
            started: start, first: first, last: first.addingTimeInterval(0.001), ended: end)
        #expect(burst.0 == 0)
        #expect(burst.1 == 2)
        let multi = ChatCompletionsController.streamDurations(
            started: start, first: first, last: end, ended: end)
        #expect(multi.0 == 1)
        #expect(multi.1 == 1)
    }
    #endif


    @Test("registry registers, fires cancel, and reports not-found after release")
    func registerThenCancelThenReleased() async {
        let registry = InflightRequestRegistry()
        let fired = TestFlag()

        await registry.register(id: "req_abc", cancel: { fired.set() })

        let count = await registry.count
        #expect(count == 1)

        let cancelled = await registry.cancel(id: "req_abc")
        #expect(cancelled == true)
        #expect(fired.value == true)

        // Cancel removes the entry — second cancel returns false.
        let again = await registry.cancel(id: "req_abc")
        #expect(again == false)

        let countAfter = await registry.count
        #expect(countAfter == 0)
    }

    @Test("release removes without firing cancel")
    func releaseWithoutCancel() async {
        let registry = InflightRequestRegistry()
        let fired = TestFlag()

        let registration = await registry.register(id: "req_xyz", cancel: { fired.set() })
        await registry.release(id: "req_xyz", registration: registration)

        #expect(fired.value == false)
        let cancelled = await registry.cancel(id: "req_xyz")
        #expect(cancelled == false)
    }

    @Test("cancel returns false for unknown id")
    func cancelUnknownId() async {
        let registry = InflightRequestRegistry()
        let cancelled = await registry.cancel(id: "req_never_registered")
        #expect(cancelled == false)
    }

    @Test("duplicate ids retain both cancellation owners")
    func duplicateIDsRetainBothOwners() async {
        let registry = InflightRequestRegistry()
        let firedOld = TestFlag()
        let firedNew = TestFlag()

        let oldRegistration = await registry.register(id: "req_dup", cancel: { firedOld.set() })
        let newRegistration = await registry.register(id: "req_dup", cancel: { firedNew.set() })

        #expect(oldRegistration != nil)
        #expect(newRegistration != nil)
        #expect(oldRegistration != newRegistration)
        #expect(await registry.count == 2)

        _ = await registry.cancel(id: "req_dup")
        #expect(firedOld.value == true)
        #expect(firedNew.value == true)
    }

    @Test("one duplicate owner cannot release another")
    func duplicateReleaseIsOwnershipScoped() async {
        let registry = InflightRequestRegistry()
        let firedOld = TestFlag()
        let firedNew = TestFlag()

        let oldRegistration = await registry.register(id: "req_shared", cancel: { firedOld.set() })
        _ = await registry.register(id: "req_shared", cancel: { firedNew.set() })
        await registry.release(id: "req_shared", registration: oldRegistration)

        #expect(await registry.count == 1)
        #expect(await registry.cancel(id: "req_shared"))
        #expect(firedOld.value == false)
        #expect(firedNew.value == true)
    }

    @Test("empty id is silently ignored on register / release")
    func emptyIdIsNoop() async {
        let registry = InflightRequestRegistry()
        let fired = TestFlag()
        await registry.register(id: "", cancel: { fired.set() })
        let count = await registry.count
        #expect(count == 0)
        await registry.release(id: "", registration: nil)
        let cancelled = await registry.cancel(id: "")
        #expect(cancelled == false)
        #expect(fired.value == false)
    }

    // ═══════════════════════════════════════════════════════════════════
    // MARK: - CancellableTaskHandle (race-free registration)
    // ═══════════════════════════════════════════════════════════════════

    @Test("CancellableTaskHandle: assign-then-cancel cancels the assigned task")
    func handleAssignThenCancel() async {
        let handle = CancellableTaskHandle()
        let didStart = TestFlag()
        let task = Task<Void, Never> {
            didStart.set()
            // Long-running work — wait until cancelled.
            for _ in 0..<1000 {
                if Task.isCancelled { return }
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
        }
        handle.assign(task)
        // Wait for task to start.
        for _ in 0..<200 where !didStart.value { try? await Task.sleep(nanoseconds: 5_000_000) }
        #expect(didStart.value)
        handle.cancel()
        await task.value
        #expect(task.isCancelled)
    }

    @Test("CancellableTaskHandle: cancel-then-assign immediately cancels the late-arriving task")
    func handleCancelBeforeAssign() async {
        let handle = CancellableTaskHandle()
        // Fire cancel BEFORE the task is created — closes the race where the
        // CancelController hits the registry before the asyncStream closure
        // has spawned the body Task.
        handle.cancel()

        let task = Task<Void, Never> {
            // Loop until cancelled.
            for _ in 0..<1000 {
                if Task.isCancelled { return }
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
        }
        handle.assign(task)
        await task.value
        #expect(task.isCancelled)
    }
}

/// Minimal Sendable flag for asserting closure invocation across the actor boundary.
private final class TestFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var _value: Bool = false
    func set() {
        lock.lock(); defer { lock.unlock() }
        _value = true
    }
    var value: Bool {
        lock.lock(); defer { lock.unlock() }
        return _value
    }
}
