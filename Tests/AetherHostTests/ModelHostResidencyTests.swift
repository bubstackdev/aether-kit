import Foundation
import Synchronization
import Testing
@testable import AetherHost

/// Process memory the test moves: a model's bytes "arrive" when its request body runs, as Core AI's do.
final class FakeMemory: Sendable {
    private let bytes = Mutex<Int64>(1 << 30)
    var probe: GPUMemoryProbe { GPUMemoryProbe { self.bytes.withLock { $0 } } }
    func allocate(_ n: Int64) { bytes.withLock { $0 += n } }
}

/// A hosted model that records when the host tells it to unload.
final class FakePipeline: HostedModel {
    let name: String
    private let unloads = Mutex(0)
    init(name: String) { self.name = name }
    var unloadCount: Int { unloads.withLock { $0 } }
    func unload() async { unloads.withLock { $0 += 1 } }
}

/// A ref whose files total `bytes`: what the host charges until the model is measured.
func sizedRef(_ id: String = UUID().uuidString, bytes: Int64) -> ModelRef {
    var ref = testRef(id)
    ref.assets = [.init(name: "main", repo: ref.repo, revision: ref.revision, subtree: "",
                        files: [CatalogFile(path: "model.bin", size: bytes, sha256: String(repeating: "0", count: 64))])]
    return ref
}

@Suite("ModelHost residency")
struct ModelHostResidencyTests {
    private let monitor = MemoryPressureMonitor(source: .manual)
    private let memory = FakeMemory()

    private func host(budget: Int64, policy: ModelLifecyclePolicy = ModelLifecyclePolicy(idleUnloadAfter: nil)) -> ModelHost {
        ModelHost(policy: policy, monitor: monitor,
                  residency: .init(budget: .bytes(budget), probe: memory.probe, device: .current))
    }

    /// One request: loads a `FakePipeline` (returned for inspection) whose memory arrives while the body runs.
    @discardableResult
    private func use(_ host: ModelHost, _ ref: ModelRef, allocating bytes: Int64 = 0, policy: ModelLifecyclePolicy? = nil,
                     during body: @Sendable () async -> Void = {}) async throws -> FakePipeline {
        try await host.withModel(ref, policy: policy, load: { FakePipeline(name: ref.catalogID) }) { pipeline in
            memory.allocate(bytes)
            await body()
            return pipeline
        }
    }

    private func measured(_ host: ModelHost, _ ref: ModelRef) async -> Int64? {
        await host.residents().first { $0.ref == ref }?.measuredBytes
    }

    @Test func aModelIsMeasuredFromItsLoadToTheEndOfItsFirstRequest() async throws {
        let host = host(budget: 1 << 40), ref = sizedRef(bytes: 100)
        #expect(await host.residents().isEmpty)
        try await use(host, ref, allocating: 300)
        #expect(await measured(host, ref) == 300)
        // The window closed with the first request: what later requests allocate isn't the model's.
        try await use(host, ref, allocating: 50)
        #expect(await measured(host, ref) == 300)
        #expect(await host.residentBytes == 300)
        let resident = try #require(await host.residents().first)
        #expect(resident.chargedBytes == 300 && !resident.isPinned && resident.state == .loaded)
    }

    @Test func anUnmeasuredModelIsChargedItsFilesSize() async throws {
        let host = host(budget: 1 << 40), ref = sizedRef(bytes: 700), gate = RequestGate()
        let request = Task { try await use(host, ref, during: { await gate.pass() }) }
        try await settle(host, ref) { $0 == .running }
        let resident = try #require(await host.residents().first)
        #expect(resident.measuredBytes == nil && resident.chargedBytes == 700 && resident.isPinned)
        await gate.open()
        _ = try await request.value
        #expect(await measured(host, ref) == 0)
    }

    @Test func aMeasurementOverTheBudgetEvictsTheLeastRecentlyUsedIdleModel() async throws {
        let host = host(budget: 1000)
        let a = sizedRef("a", bytes: 0), b = sizedRef("b", bytes: 0), c = sizedRef("c", bytes: 0)
        let first = try await use(host, a, allocating: 400)
        let second = try await use(host, b, allocating: 400)
        try await use(host, a)  // a is now more recent than b
        let third = try await use(host, c, allocating: 400)
        #expect(await host.lifecycleState(of: b) == .unloaded(.memoryPressure))
        #expect(await host.lifecycleState(of: a) == .loaded)
        #expect(await host.lifecycleState(of: c) == .loaded)
        #expect(await host.residentBytes == 800)
        // The evicted pipeline was told to free its graphs; the others weren't.
        try await waitUntil { second.unloadCount == 1 }
        #expect(first.unloadCount == 0 && third.unloadCount == 0)
    }

    @Test func aLoadMakesRoomForTheModelsKnownSizeFirst() async throws {
        let host = host(budget: 1000)
        let a = sizedRef("a", bytes: 0), b = sizedRef("b", bytes: 600)
        try await use(host, a, allocating: 500)
        // b is charged its 600 file bytes before it loads: a goes first, so the two never overlap.
        let seen = Locked<ModelLifecycleState?>(nil)
        try await host.withModel(b, load: { [host] in
            seen.value = await host.lifecycleState(of: a)
            return FakePipeline(name: "b")
        }) { (_: FakePipeline) in }
        #expect(seen.value == .unloaded(.memoryPressure))
    }

    @Test func aPinnedModelIsNeverEvicted() async throws {
        let host = host(budget: 1000), gate = RequestGate()
        let busy = sizedRef("busy", bytes: 0), idle = sizedRef("idle", bytes: 0), big = sizedRef("big", bytes: 0)
        try await use(host, busy, allocating: 400)
        let request = Task { try await use(host, busy, during: { await gate.pass() }) }
        try await settle(host, busy) { $0 == .running }
        try await use(host, idle, allocating: 400)
        try await use(host, big, allocating: 900)
        // Only the idle model could go; the running one stays even though the two left exceed the budget.
        #expect(await host.lifecycleState(of: idle) == .unloaded(.memoryPressure))
        #expect(await host.lifecycleState(of: busy) == .running)
        #expect(await host.lifecycleState(of: big) == .loaded)
        await gate.open()
        _ = try await request.value
    }

    @Test func aModelThatKeepsItselfUnderPressureIsNotEvicted() async throws {
        let host = host(budget: 1000)
        let kept = sizedRef("kept", bytes: 0), other = sizedRef("other", bytes: 0)
        try await use(host, kept, allocating: 600, policy: .manual)
        try await use(host, other, allocating: 600)
        #expect(await host.lifecycleState(of: kept) == .loaded)
        #expect(await host.lifecycleState(of: other) == .loaded)
    }

    @Test func aReloadedModelKeepsItsLargestMeasurement() async throws {
        let host = host(budget: 1 << 40), ref = sizedRef(bytes: 0)
        try await use(host, ref, allocating: 500)
        await host.unload(ref)
        #expect(await host.residents().isEmpty)
        try await use(host, ref, allocating: 200)
        #expect(await measured(host, ref) == 500)
    }

    @Test func aRequestedUnloadTellsAHostedModelToUnload() async throws {
        let host = host(budget: 1 << 40), ref = sizedRef(bytes: 0)
        let pipeline = try await use(host, ref)
        await host.unload(ref)
        try await waitUntil { pipeline.unloadCount == 1 }
    }
}

@Suite("Registry through ModelHost")
struct RegistryHostingTests {
    enum FakeDriver: HostedDriver {
        static let id: DriverID = .decoderLM
        static func load(_ bundle: InstalledBundle, options: LoadOptions) async throws -> String { bundle.ref.catalogID }
        static func makeHosted(_ loaded: String) -> FakePipeline { FakePipeline(name: loaded) }
    }

    private let host = ModelHost(policy: .manual, monitor: MemoryPressureMonitor(source: .manual))

    @Test func anUnregisteredDriverFailsBeforeTheHostLoads() async throws {
        let bundle = InstalledBundle(ref: testRef(), url: URL(fileURLWithPath: "/nonexistent"), isStale: false)
        do {
            try await Registry.empty.withModel(bundle, as: FakeDriver.self, host: host) { (_: FakePipeline) in }
            Issue.record("an unregistered driver loaded")
        } catch AetherError.unsupported(let driver) {
            #expect(driver == .decoderLM)
        } catch {
            Issue.record("expected unsupported, got \(error)")
        }
        #expect(await host.lifecycleState(of: bundle.ref) == .unloaded(nil))
    }

    @Test func aRegisteredDriverLoadsThroughTheHost() async throws {
        let monitor = MemoryPressureMonitor(source: .manual)
        let host = ModelHost(policy: .manual, monitor: monitor)
        let bundle = InstalledBundle(ref: testRef(), url: URL(fileURLWithPath: "/nonexistent"), isStale: false)
        // Under critical pressure the host's load gate refuses before the registry reads the (missing) manifest.
        await monitor.deliver(.critical)
        do {
            try await Registry([FakeDriver.self]).withModel(bundle, as: FakeDriver.self, host: host) { _ in }
            Issue.record("the load gate let the load through")
        } catch AetherError.memoryPressure {
        } catch {
            Issue.record("expected the load gate's refusal, got \(error)")
        }
        await monitor.deliver(.normal)
        // Otherwise it is the host's load that reads the bundle, and fails without leaving anything resident.
        await #expect(throws: (any Error).self) {
            try await Registry([FakeDriver.self]).withModel(bundle, as: FakeDriver.self, host: host) { _ in }
        }
        #expect(await host.lifecycleState(of: bundle.ref) == .unloaded(nil))
        #expect(await host.residents().isEmpty)
    }
}

/// Polls `condition` (at most 5 s): a hosted model's unload runs in a task of its own.
func waitUntil(_ condition: @Sendable () -> Bool) async throws {
    let deadline = ContinuousClock.now + .seconds(5)
    while !condition() {
        guard ContinuousClock.now < deadline else {
            Issue.record("condition not met in 5 s")
            return
        }
        try await Task.sleep(for: .milliseconds(5))
    }
}

extension ModelHostResidencyTests {
    /// A model loaded without a request (an owner that keeps it, as a ChatSession does) is measured through its first
    /// request, when its memory arrives.
    @Test func aModelLoadedWithoutARequestIsMeasuredThroughItsFirstRequest() async throws {
        let host = host(budget: 1 << 40), ref = sizedRef(bytes: 0)
        let pipeline = try await host.load(ref) { FakePipeline(name: "kept") }
        #expect(await host.lifecycleState(of: ref) == .loaded)
        #expect(await measured(host, ref) == nil)
        try await host.withModel(ref, load: { pipeline }) { (_: FakePipeline) in memory.allocate(700) }
        #expect(await measured(host, ref) == 700)
    }
}
