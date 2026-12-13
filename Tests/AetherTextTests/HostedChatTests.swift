@_spi(Testing) import AetherHost
import Foundation
import Synchronization
import Testing
@testable import AetherRuntime
@testable import AetherText
import AetherTestSupport

/// A session made from the catalog runs each turn as a host request: the host can release the model between turns
/// (its decoder's graphs drop), and the next turn loads them again with the conversation's prefix reuse intact.
@Suite("Hosted ChatSession (fake)")
struct HostedChatTests {
    @Test func aReleasedModelReloadsOnTheNextTurnAndKeepsTheConversation() async throws {
        let loads = Mutex(0)
        let fake = FakeLM(FakeLM.Config(predict: FakeChat.scripted(FakeChat.echo)))
        let engine = try await DecoderEngine(
            step: fake, graph: fake.manifestGraph(), device: FakeChat.device,
            options: DecoderEngine.Options(memoryBudget: .bytes(1 << 30)),
            reloader: { () async throws(AetherError) -> (step: any GraphBackend, prefill: (any GraphBackend)?) in
                loads.withLock { $0 += 1 }
                return (FakeLM(FakeLM.Config(predict: FakeChat.scripted(FakeChat.echo))), nil)
            },
            levelProbe: { 0 })
        let generator = Generator(engine: engine, decoder: FakeDecoding(), renderer: FakeRenderer(), stopTokens: [Vocab.stop],
                                  profile: .plain, gpu: .unadmitted)
        let host = ModelHost(policy: .manual, monitor: MemoryPressureMonitor(source: .manual))
        let ref = ModelRef(catalogID: "fake-chat", repo: "owner/fake-chat", revision: String(repeating: "a", count: 40),
                           variant: "macos", driver: .decoderLM, assets: [])
        let hosted = try await host.load(ref) { generator }
        #expect(hosted === generator)
        let chat = ChatSession(generator: generator, configuration: .init(parameters: GenerationParameters(maxTokens: 32)),
                               hosting: .init(host: host, ref: ref, policy: nil, load: { generator }))

        let states = Mutex<[ModelLifecycleState]>([])
        let watcher = Task {
            for await state in await host.lifecycleStates(of: ref) { states.withLock { $0.append(state) } }
        }
        let first = try await FakeChat.collect(await chat.respond(to: "hello there"))
        #expect(await host.lifecycleState(of: ref) == .loaded)

        // The host releases the idle model: the generator drops its decoder's graphs.
        await host.unload(ref)
        #expect(await host.lifecycleState(of: ref) == .unloaded(.requested))
        try await waitFor { await !engine.graphsLoaded }

        let second = try await FakeChat.collect(await chat.respond(to: "and now"))
        #expect(loads.withLock { $0 } == 1)
        #expect(await host.lifecycleState(of: ref) == .loaded)
        let one = try #require(first.summary), two = try #require(second.summary)
        #expect(two.reusedTokens == one.promptTokens + one.tokens.count - 1)
        #expect(await chat.history.count == 4)
        // Each turn ran as a host request.
        watcher.cancel()
        #expect(states.withLock { $0.filter { $0 == .running }.count } >= 2)
    }

    private func waitFor(_ condition: @Sendable () async -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(5)
        while await !condition() {
            guard ContinuousClock.now < deadline else { Issue.record("condition not met in 5 s"); return }
            try await Task.sleep(for: .milliseconds(5))
        }
    }
}
