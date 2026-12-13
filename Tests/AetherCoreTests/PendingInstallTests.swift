import Foundation
import Testing
@testable import AetherCore

extension ModelStoreTests {
    @Test func pendingInstallCountsWhatIsLeftAndTheFreeSpace() async throws {
        try await withTemporaryDirectory { root in
            let site = StubSite()
            let bundle = Bundle()
            bundle.serve(on: site)
            let store = ModelStore(root: root, transport: Self.transport(), endpoint: site.endpoint,
                                   diskSpace: { _ in 10_000_000 })
            var pending = try await store.pendingInstall(bundle.ref)
            #expect(pending == PendingInstall(missingBytes: bundle.ref.bytes, availableBytes: 10_000_000))
            #expect(!pending.exceedsAvailableSpace)

            // A partial download already staged is not counted again.
            let staged = store.stagingURL(for: bundle.ref).appending(path: Bundle.weights)
            try FileManager.default.createDirectory(at: staged.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(count: 1000).write(to: staged)
            pending = try await store.pendingInstall(bundle.ref)
            #expect(pending.missingBytes == bundle.ref.bytes - 1000)
            try FileManager.default.removeItem(at: staged)

            _ = try await store.install(bundle.ref)
            let done = try await store.pendingInstall(bundle.ref)
            #expect(done == PendingInstall(missingBytes: 0, availableBytes: nil))
        }
    }

    @Test func pendingInstallReportsAVolumeTooSmall() async throws {
        try await withTemporaryDirectory { root in
            let bundle = Bundle()
            let store = ModelStore(root: root, transport: Self.transport(), endpoint: StubSite().endpoint,
                                   diskSpace: { _ in 100 })
            let pending = try await store.pendingInstall(bundle.ref)
            #expect(pending.availableBytes == 100 && pending.exceedsAvailableSpace)
        }
    }
}
