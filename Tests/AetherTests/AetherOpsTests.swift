import Foundation
import Testing
import Aether

/// The one-call ops refuse a model of another family before the store downloads anything.
@Suite("Aether one-call ops")
struct AetherOpsTests {
    private let mac = Device(platform: .macOS, architecture: "h17c")

    private func withStore<R>(_ body: (ModelStore) async throws -> R) async throws -> R {
        let root = FileManager.default.temporaryDirectory.appending(path: "aether-ops-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        return try await body(ModelStore(root: root))
    }

    /// Runs `op`, expecting a driver mismatch naming `found`, and checks nothing was written to the store.
    private func expectRefused(_ found: DriverID, _ op: (ModelStore) async throws -> Void) async throws {
        try await withStore { store in
            do {
                try await op(store)
                Issue.record("the op accepted a model of another family")
            } catch AetherError.manifestMismatch(let field, _, let actual) {
                #expect(field == "driver" && actual.hasPrefix(found.description))
            }
            #expect(!FileManager.default.fileExists(atPath: store.root.path))
        }
    }

    @Test func eachOpRefusesAnotherFamilysModel() async throws {
        try await expectRefused(.kokoro) { store in
            _ = try await Aether.generateImage(ImageRequest(prompt: "x"), model: "kokoro-82m", store: store, device: mac)
        }
        try await expectRefused(.latentDiffusion) { store in
            _ = try await Aether.embed(["x"], role: .query, model: "sd-turbo", store: store, device: mac)
        }
        try await expectRefused(.textEmbedder) { store in
            _ = try await Aether.detect(ImageInput(contentsOf: URL(fileURLWithPath: "/nonexistent.png")),
                                        model: "embeddinggemma-300m", store: store, device: mac)
        }
        try await expectRefused(.decoderLM) { store in
            struct NoPhonemes: SpeechPhonemizer {
                func phonemize(_ text: String, language: KokoroVoice.Language) async throws -> [String] { [] }
            }
            _ = try await Aether.speak("x", phonemizer: NoPhonemes(), model: "qwen3-0.6b", store: store, device: mac)
        }
    }

    @Test func theUmbrellaRegistryLinksEveryFamily() {
        for driver: DriverID in [.decoderLM, .vlmStaticInject, .latentDiffusion, .flux2Klein, .krea2, .kokoro, .minimaxH3,
                                 .depthEstimator, .detectorDense, .detectorDetr, .clipJoint, .textEmbedder] {
            #expect(Aether.registry.supports(driver), "\(driver)")
        }
    }

    @Test func capabilityNeedsNoDownload() async throws {
        try await withStore { store in
            let capability = try await Aether.capability(of: "sd-turbo", store: store, device: mac)
            guard case .needsDownload(let bytes) = capability else {
                Issue.record("expected needsDownload, got \(capability)")
                return
            }
            #expect(bytes > 0)
            let phone = try await Aether.capability(of: "flux2-klein-4b", store: store,
                                                    device: Device(platform: .iOS, architecture: "h18p"))
            #expect(phone == .unsupportedDevice)
        }
    }
}
