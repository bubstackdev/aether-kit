import Foundation
import Testing
import AetherHost
@testable import AetherText

/// `ChatSession(catalog:)` on a real model (AETHER_GATES=1): install from the catalog (into AETHER_GATE_STORE, or the
/// default store, so a second run downloads nothing), synthesize the zoo manifest, load through a host, and reply.
/// The host then unloads the model; the next turn reloads its graphs and still reuses the conversation's prefix. With
/// the lab bundle present, the first reply must equal `ChatSession.load`'s on the same prompt, token for token, so the
/// synthesized manifest runs the model as the checked-in one does.
@Suite("CatalogChatGateTests", .serialized, .enabled(if: ProcessInfo.processInfo.environment["AETHER_GATES"] == "1"))
struct CatalogChatGateTests {
    static let parameters = GenerationParameters(maxTokens: 64, thinking: false)

    static func store() throws -> ModelStore {
        if let root = ProcessInfo.processInfo.environment["AETHER_GATE_STORE"] {
            return ModelStore(root: URL(fileURLWithPath: root))
        }
        return .shared
    }

    @Test func aCatalogSessionRepliesThroughTheHostAndSurvivesAnUnload() async throws {
        let host = ModelHost(policy: .manual, monitor: MemoryPressureMonitor(source: .manual))
        let chat = try await ChatSession(
            catalog: "qwen3-0.6b", store: try Self.store(), host: host, device: Lab.mac,
            engine: DecoderEngine.Options(capacity: 4096), configuration: .init(parameters: Self.parameters))
        let ref = try ModelRef.resolve("qwen3-0.6b", for: Lab.mac)

        let first = try await collect(await chat.respond(to: "Name three rivers in Japan. Answer briefly."))
        let second = try await collect(await chat.respond(to: "Which of them is the longest?"))
        let resident = try #require(await host.residents().first { $0.ref == ref })
        await host.unload(ref)
        #expect(await host.lifecycleState(of: ref) == .unloaded(.requested))
        let third = try await collect(await chat.respond(to: "Answer in one word: is it in Honshu?"))

        let one = try #require(first.summary), two = try #require(second.summary), three = try #require(third.summary)
        print("GATE catalog chat: measured \(resident.measuredBytes.map { "\($0 >> 20) MiB" } ?? "nothing"); "
              + "turn 2 reused \(two.reusedTokens) of \(two.promptTokens); after the unload turn 3 reused "
              + "\(three.reusedTokens) of \(three.promptTokens)\n"
              + "  1: \(first.text.prefix(120).debugDescription)\n  3: \(third.text.prefix(120).debugDescription)")
        #expect(!first.text.isEmpty && !second.text.isEmpty && !third.text.isEmpty)
        #expect(two.reusedTokens > 0 && three.reusedTokens > 0)
        // The model's memory arrived with its first turn, inside the measurement window.
        #expect((resident.measuredBytes ?? 0) > 100 << 20)

        if FileManager.default.fileExists(atPath: Lab.models.appending(path: "qwen3-0.6b").path) {
            let lab = try await ChatSession.load(
                bundle: try Lab.bundle("qwen3-0.6b"), manifest: try Lab.manifest("qwen3-0.6b"), device: Lab.mac,
                engine: DecoderEngine.Options(capacity: 4096), configuration: .init(parameters: Self.parameters))
            let reference = try await collect(await lab.respond(to: "Name three rivers in Japan. Answer briefly."))
            #expect(reference.summary?.tokens == one.tokens)
        }
    }

    func collect(_ stream: AsyncThrowingStream<GenerationEvent, any Error>) async throws -> (text: String, summary: GenerationSummary?) {
        var text = ""
        var summary: GenerationSummary?
        for try await event in stream {
            if case .text(let s) = event { text += s }
            if case .finished(let s) = event { summary = s }
        }
        return (text, summary)
    }
}
