import Foundation
import Testing
@_spi(Testing) import AetherHost
@testable import AetherText
import AetherTestSupport

/// `GenerationParameters.speculation` through the Generator (issue #225): the same replies as without it, the
/// accounting in the summary, prefix reuse kept, and the replies that ignore it.
@Suite("Generator speculative decoding (fake)")
struct SpeculativeGeneratorTests {
    /// The echo reply with every third letter wrong: a draft from the same "tokenizer" that is often right.
    static let sloppy: @Sendable ([Int32]) -> [Int32] = { prefix in
        FakeChat.echo(prefix).enumerated().map { i, t in i % 3 == 2 ? 10 + (t - 10 + 1) % 26 : t }
    }

    static func draft(_ reply: @escaping @Sendable ([Int32]) -> [Int32] = sloppy) async throws -> DraftModel {
        let fake = FakeLM(FakeLM.Config(predict: FakeChat.scripted(reply)))
        let engine = try await DecoderEngine(
            step: fake, graph: fake.manifestGraph(), device: FakeChat.device, options: DecoderEngine.Options(memoryBudget: .bytes(1 << 30)))
        return try DraftModel(engine: engine)
    }

    static func parameters(_ maxTokens: Int, _ speculation: Speculation) -> GenerationParameters {
        var p = GenerationParameters(maxTokens: maxTokens)
        p.speculation = speculation
        return p
    }

    static let conversations: [[ChatMessage]] = [
        [.user("hello there")],
        [.system("be brief"), .user("what is the plan for today")],
        [.user("a")],
    ]

    @Test(arguments: [1, 2, 4, 6])
    func repliesEqualTheTargetsWithoutSpeculation(draftTokens: Int) async throws {
        let plain = try await FakeChat.generator()
        let speculative = try await FakeChat.generator()
        let speculation = Speculation(draft: try await Self.draft(), draftTokens: draftTokens)
        for messages in Self.conversations {
            let expected = try await FakeChat.collect(plain.generate(messages, parameters: GenerationParameters(maxTokens: 32)))
            let got = try await FakeChat.collect(speculative.generate(
                messages, parameters: Self.parameters(32, speculation)))
            let a = try #require(expected.summary), b = try #require(got.summary)
            #expect(got.text == expected.text)
            #expect(b.tokens == a.tokens)
            #expect(b.stopReason == a.stopReason)
            let s = try #require(b.speculation)
            #expect(s.fallback == nil)
            #expect(s.rounds > 0)
            // A stop token can end the reply before the round's last accepted token.
            #expect(s.accepted + s.rounds >= b.tokens.count - 1)
            #expect(b.decodeMode.hasPrefix("speculative greedy"))
            #expect(a.speculation == nil)
        }
    }

    @Test func aMaxTokensLimitEndsTheReplyAtTheSameToken() async throws {
        let plain = try await FakeChat.generator(reply: { _ in Vocab.tokens("abcdefghijklmnopqrstuvwxyz") })
        let speculative = try await FakeChat.generator(reply: { _ in Vocab.tokens("abcdefghijklmnopqrstuvwxyz") })
        let speculation = Speculation(draft: try await Self.draft { _ in Vocab.tokens("abcdefghijklmnopqrstuvwxyz") })
        for limit in [1, 2, 5, 9] {
            let messages: [ChatMessage] = [.user("go")]
            let a = try #require(try await FakeChat.collect(plain.generate(messages, parameters: GenerationParameters(maxTokens: limit))).summary)
            let b = try #require(try await FakeChat.collect(speculative.generate(
                messages, parameters: Self.parameters(limit, speculation))).summary)
            #expect(b.tokens == a.tokens && b.tokens.count == limit)
            #expect(b.stopReason == .maxTokens)
        }
    }

    /// The Generator's mirror stays in step with the target, so the next turn reuses the reply's prefix exactly as
    /// without speculation.
    @Test func theNextTurnReusesThePrefix() async throws {
        let plain = ChatSession(generator: try await FakeChat.generator(), configuration: .init(parameters: GenerationParameters(maxTokens: 32)))
        let speculation = Speculation(draft: try await Self.draft())
        let fast = ChatSession(generator: try await FakeChat.generator(),
                               configuration: .init(parameters: Self.parameters(32, speculation)))
        for turn in ["hello there", "and now", "one more"] {
            let a = try await FakeChat.collect(await plain.respond(to: turn))
            let b = try await FakeChat.collect(await fast.respond(to: turn))
            #expect(a.text == b.text)
            #expect(a.summary?.reusedTokens == b.summary?.reusedTokens)
        }
    }

    /// Sampled replies speculate too. The fake's rows are sharply peaked, so at a moderate temperature the target's
    /// distribution is nearly all on the scripted token: the reply is the script whatever the draft proposes, and a
    /// seed replays it.
    @Test func sampledRepliesSpeculate() async throws {
        let plain = try await FakeChat.generator()
        let g = try await FakeChat.generator()
        let messages: [ChatMessage] = [.user("hello there")]
        let expected = try await FakeChat.collect(plain.generate(messages, parameters: GenerationParameters(maxTokens: 32)))
        var parameters = Self.parameters(32, Speculation(draft: try await Self.draft()))
        parameters.sampling = SamplingParameters(temperature: 0.7, seed: 3)
        let a = try await FakeChat.collect(g.generate(messages, parameters: parameters))
        let b = try await FakeChat.collect(g.generate(messages, parameters: parameters))
        #expect(a.text == expected.text)
        #expect(a.summary?.tokens == b.summary?.tokens)
        let s = try #require(a.summary?.speculation)
        #expect(s.rounds > 0 && s.accepted > 0)
        #expect(s.fallback == nil)
        #expect(a.summary?.decodeMode.hasPrefix("speculative sampling") == true)
    }

    /// A repetition penalty or a logits processor makes each token depend on more than the target's row: ignored.
    @Test func aPenaltyIgnoresIt() async throws {
        let g = try await FakeChat.generator()
        var parameters = Self.parameters(16, Speculation(draft: try await Self.draft()))
        parameters.sampling = SamplingParameters(temperature: 0.7, repetitionPenalty: 1.1, seed: 3)
        let reply = try await FakeChat.collect(g.generate([.user("hello")], parameters: parameters))
        #expect(reply.summary?.speculation == nil)
        #expect(reply.summary?.decodeMode.hasPrefix("speculative") == false)
    }

    /// A hybrid target whose graph decodes one token per call (the zoo's static step) can't verify several tokens:
    /// the reply falls back to its own greedy path, unchanged.
    @Test func aOneTokenHybridFallsBack() async throws {
        let plain = try await FakeChat.generator(recurrent: true)
        let g = try await FakeChat.generator(recurrent: true)
        let speculation = Speculation(draft: try await Self.draft())
        let a = try await FakeChat.collect(plain.generate([.user("hello")], parameters: GenerationParameters(maxTokens: 16)))
        let b = try await FakeChat.collect(g.generate([.user("hello")], parameters: Self.parameters(16, speculation)))
        #expect(a.text == b.text)
        #expect(b.summary?.speculation?.fallback != nil)
    }

    /// A hybrid target with a dynamic token axis, and a hybrid draft: replies equal plain decoding's over several
    /// turns, with the Generator's snapshot reuse in between.
    @Test func hybridsSpeculateAcrossTurns() async throws {
        func hybrid(_ reply: @escaping @Sendable ([Int32]) -> [Int32]) async throws -> DecoderEngine {
            let fake = FakeLM(FakeLM.Config(recurrent: true, predict: FakeChat.scripted(reply)))
            return try await DecoderEngine(step: fake, graph: fake.manifestGraph(), device: FakeChat.device,
                                           options: DecoderEngine.Options(memoryBudget: .bytes(1 << 30)))
        }
        func generator() async throws -> Generator {
            Generator(engine: try await hybrid(FakeChat.echo), decoder: FakeDecoding(), renderer: FakeRenderer(),
                      stopTokens: [Vocab.stop], profile: .plain, gpu: .unadmitted)
        }
        let plain = ChatSession(generator: try await generator(), configuration: .init(parameters: GenerationParameters(maxTokens: 32)))
        let draft = try DraftModel(engine: try await hybrid(Self.sloppy))
        let fast = ChatSession(generator: try await generator(),
                               configuration: .init(parameters: Self.parameters(32, Speculation(draft: draft))))
        for turn in ["hello there", "and now", "one more"] {
            let a = try await FakeChat.collect(await plain.respond(to: turn))
            let b = try await FakeChat.collect(await fast.respond(to: turn))
            #expect(a.text == b.text)
            #expect(a.summary?.reusedTokens == b.summary?.reusedTokens)
            let s = try #require(b.summary?.speculation)
            #expect(s.fallback == nil && s.accepted > 0)
        }
    }

    /// The target's own MTP head as the draft (`DraftModel(multiTokenPredictionOf:)`): the same replies across turns,
    /// drafts accepted, and the mode says so.
    @Test func anMTPHeadSpeculates() async throws {
        func generator() async throws -> (Generator, DecoderEngine) {
            let predict = FakeChat.scripted(FakeChat.echo)
            var config = FakeLM.Config(predict: predict)
            config.head = predict
            let fake = FakeLM(config)
            let engine = try await DecoderEngine(step: fake, graph: fake.manifestGraph(), device: FakeChat.device,
                                                 options: DecoderEngine.Options(memoryBudget: .bytes(1 << 30)))
            return (Generator(engine: engine, decoder: FakeDecoding(), renderer: FakeRenderer(), stopTokens: [Vocab.stop],
                              profile: .plain, gpu: .unadmitted), engine)
        }
        let plain = ChatSession(generator: try await generator().0, configuration: .init(parameters: GenerationParameters(maxTokens: 32)))
        let (g, engine) = try await generator()
        let fast = ChatSession(generator: g, configuration: .init(parameters: Self.parameters(32, Speculation(draft: try DraftModel(multiTokenPredictionOf: engine)))))
        for turn in ["hello there", "and now"] {
            let a = try await FakeChat.collect(await plain.respond(to: turn))
            let b = try await FakeChat.collect(await fast.respond(to: turn))
            #expect(a.text == b.text)
            let s = try #require(b.summary?.speculation)
            #expect(s.fallback == nil && s.accepted > 0)
            #expect(b.summary?.decodeMode.contains("MTP head") == true)
        }
    }
}
