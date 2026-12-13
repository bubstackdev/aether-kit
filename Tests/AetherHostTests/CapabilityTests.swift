import Foundation
import Testing
@testable import AetherHost

@Suite("ModelHost capability and prepare")
struct CapabilityTests {
    enum FakeDecoder: ModelDriver {
        static let id: DriverID = .decoderLM
        static func load(_ bundle: InstalledBundle, options: LoadOptions) async throws -> Int { 0 }
    }

    private let host = ModelHost(policy: .manual, monitor: MemoryPressureMonitor(source: .manual))
    private let registry = Registry([FakeDecoder.self])

    private func withStore<R>(free: Int64, _ body: (ModelStore) async throws -> R) async throws -> R {
        let root = FileManager.default.temporaryDirectory.appending(path: "aether-capability-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        return try await body(ModelStore(root: root, diskSpace: { _ in free }))
    }

    @Test func aModelNotYetInstalledNeedsItsDownload() async throws {
        let ref = sizedRef(bytes: 5000)
        try await withStore(free: 1 << 30) { store in
            let capability = try await host.capability(for: ref, store: store, registry: registry)
            #expect(capability == .needsDownload(bytes: 5000))
        }
    }

    @Test func aDownloadTheVolumeCannotHoldIsInsufficientStorage() async throws {
        let ref = sizedRef(bytes: 5000)
        try await withStore(free: 4000) { store in
            let capability = try await host.capability(for: ref, store: store, registry: registry)
            #expect(capability == .insufficientStorage(needed: 5000, available: 4000))
            #expect(!capability.isAvailable)
        }
    }

    @Test func aDriverTheRegistryLacksIsUnsupported() async throws {
        let ref = sizedRef(bytes: 5000)
        try await withStore(free: 1 << 30) { store in
            let capability = try await host.capability(for: ref, store: store, registry: .empty)
            #expect(capability == .unsupportedDriver(.decoderLM))
        }
    }

    @Test func aCatalogModelWithNoVariantForTheDeviceIsUnsupported() async throws {
        let phone = Device(platform: .iOS, architecture: "h18p")
        try await withStore(free: 1 << 30) { store in
            let capability = try await host.capability(for: "flux2-klein-4b", store: store, registry: registry, device: phone)
            #expect(capability == .unsupportedDevice)
        }
    }

    @Test func anUnknownCatalogIDThrows() async throws {
        try await withStore(free: 1 << 30) { store in
            do {
                _ = try await host.capability(for: "no-such-model", store: store, registry: registry)
                Issue.record("an unknown id resolved")
            } catch AetherError.unknownModel(let id) {
                #expect(id == "no-such-model")
            }
        }
    }

    @Test func prepareRefusesAnUnsupportedDriverBeforeDownloading() async throws {
        try await withStore(free: 1 << 30) { store in
            do {
                try await host.prepare("qwen3-0.6b", store: store, registry: .empty, device: Device(platform: .macOS, architecture: "h17c"))
                Issue.record("prepare downloaded a model no driver loads")
            } catch AetherError.unsupported(let driver) {
                #expect(driver == .decoderLM)
            }
            #expect(!FileManager.default.fileExists(atPath: store.root.path))
        }
    }
}
