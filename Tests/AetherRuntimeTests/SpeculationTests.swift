import Foundation
import Testing
@testable import AetherRuntime
import AetherTestSupport

/// Speculative decoding on the fake decoder (issue #225): the output is the target's greedy output token for token,
/// whatever the draft proposes, and the acceptance accounting matches what the draft got right.
@Suite("Speculative decoding (fake)")
struct SpeculationTests {
    typealias T = DecoderEngineTests
    static let target = FakeLM.mixing(vocab: 64)

    /// A draft that agrees with the target except where `wrong(context)` says it doesn't.
    static func draftPredict(wrong: @escaping @Sendable ([Int32]) -> Bool) -> @Sendable ([Int32]) -> Int32 {
        { context in
            let t = target(context)
            return wrong(context) ? (t + 1) % 64 : t
        }
    }

    static func engines(
        draft: @escaping @Sendable ([Int32]) -> Int32, targetConfig: FakeLM.Config = FakeLM.Config(), capacity: Int? = nil
    ) async throws -> (target: DecoderEngine, draft: DraftModel) {
        let (target, _, _) = try await T.engine(targetConfig, options: T.options(capacity: capacity))
        let (draftEngine, _, _) = try await T.engine(FakeLM.Config(predict: draft))
        return (target, try DraftModel(engine: draftEngine))
    }

    /// Prefills `prompt` on the target, decodes speculatively and returns the tokens after the first, the first and
    /// the decoder's summary. `stopAfter` stops consuming early.
    static func speculate(
        _ target: DecoderEngine, _ draft: DraftModel, prompt: [Int32], k: Int = 4, limit: Int, stopAfter: Int? = nil
    ) async throws -> (first: Int32, tokens: [Int32], summary: SpeculationSummary) {
        let logits = try #require(try await target.prefill(prompt))
        let first = try Logits.argmax(logits.last)
        var decoder = try SpeculativeGreedyDecoder(target: target, draft: draft, draftTokens: k, context: prompt, first: first, limit: limit)
        var out: [Int32] = []
        while out.count < (stopAfter ?? .max), let next = try await decoder.next() { out.append(next) }
        let returned = try await decoder.end()
        #expect(returned == out.count)
        return (first, out, decoder.summary)
    }

    /// Greedy from the prompt's end, the first token included.
    static func reference(_ prompt: [Int32], count: Int) -> [Int32] { T.expectedGreedy(prompt, count: count) }

    @Test func outputIsTheTargetsGreedyWhateverTheDraftProposes() async throws {
        let prompt = T.prompt(37)
        for wrong in [{ (_: [Int32]) in false }, { $0.count % 3 == 0 }, { $0.count % 2 == 1 }, { _ in true }]
            as [@Sendable ([Int32]) -> Bool]
        {
            for k in [1, 3, 4, 7] {
                let (target, draft) = try await Self.engines(draft: Self.draftPredict(wrong: wrong))
                let run = try await Self.speculate(target, draft, prompt: prompt, k: k, limit: 40)
                #expect([run.first] + run.tokens == Self.reference(prompt, count: 41), "k \(k)")
                // The target holds the prompt, the first token and every returned token but the last.
                #expect(await target.position == prompt.count + run.tokens.count)
                #expect(run.summary.accepted <= run.summary.drafted)
                #expect(run.summary.accepted + run.summary.rounds == run.tokens.count)
                #expect(run.summary.fallback == nil)
            }
        }
    }

    @Test func aPerfectDraftReturnsDraftTokensPlusOnePerRound() async throws {
        let (target, draft) = try await Self.engines(draft: Self.target)
        let run = try await Self.speculate(target, draft, prompt: T.prompt(20), k: 4, limit: 20)
        #expect(run.tokens.count == 20)
        #expect(run.summary.rounds == 4)
        #expect(run.summary.drafted == 16)
        #expect(run.summary.accepted == 16)
        #expect(run.summary.acceptanceRate == 1)
        #expect(run.summary.tokensPerRound == 5)
    }

    @Test func aDraftThatIsAlwaysWrongCostsOneRoundPerToken() async throws {
        let (target, draft) = try await Self.engines(draft: Self.draftPredict(wrong: { _ in true }))
        let prompt = T.prompt(20)
        let run = try await Self.speculate(target, draft, prompt: prompt, k: 3, limit: 12)
        #expect([run.first] + run.tokens == Self.reference(prompt, count: 13))
        #expect(run.summary.rounds == 12)
        #expect(run.summary.accepted == 0)
        // Three proposals a round until three tokens are left, then 2, 1 and none (the last token is the target's own).
        #expect(run.summary.drafted == 9 * 3 + 2 + 1 + 0)
        #expect(run.summary.acceptanceRate == 0)
    }

    /// The accounting, counted against the draft's own rule: a draft wrong exactly where the context length is a
    /// multiple of 5 accepts every proposal before that position in a round.
    @Test func acceptanceAccountingMatchesWhereTheDraftIsWrong() async throws {
        let wrongAt: @Sendable (Int) -> Bool = { $0 % 5 == 0 }
        let wrong: @Sendable ([Int32]) -> Bool = { wrongAt($0.count) }
        let (target, draft) = try await Self.engines(draft: Self.draftPredict(wrong: wrong))
        let prompt = T.prompt(21)
        let k = 4, limit = 30
        let run = try await Self.speculate(target, draft, prompt: prompt, k: k, limit: limit)
        let full = Self.reference(prompt, count: limit + 1)
        #expect([run.first] + run.tokens == full)
        // Simulate: each round the draft proposes min(k, remaining - 1) tokens after the newest chosen one; the i-th
        // proposal follows a context of `held + i` tokens (held: the prompt and every token chosen before it).
        var rounds = 0, drafted = 0, accepted = 0, returned = 0
        while returned < limit {
            let proposals = min(k, limit - returned - 1)
            let held = prompt.count + 1 + returned
            var a = 0
            while a < proposals, !wrongAt(held + a) { a += 1 }
            rounds += 1
            drafted += proposals
            accepted += a
            returned += a + 1
        }
        #expect(run.summary == SpeculationSummary(rounds: rounds, drafted: drafted, accepted: accepted))
    }

    @Test func stoppingEarlyLeavesTheTargetAtTheReturnedTokens() async throws {
        let (target, draft) = try await Self.engines(draft: Self.target)
        let prompt = T.prompt(15)
        // Mid-round: the first round returns five tokens; stop after three.
        let run = try await Self.speculate(target, draft, prompt: prompt, k: 4, limit: 20, stopAfter: 3)
        #expect(run.tokens.count == 3)
        #expect(await target.position == prompt.count + 3)
        // And the state is the greedy one: continuing by stepping gives the reference.
        let full = Self.reference(prompt, count: 10)
        #expect([run.first] + run.tokens == Array(full.prefix(4)))
        let logits = try await target.step(run.tokens.last!)
        #expect(try Logits.argmax(logits.last) == full[4])
    }

    @Test func endingBeforeAnyTokenLeavesTheFirstUnfed() async throws {
        let (target, draft) = try await Self.engines(draft: Self.target)
        let prompt = T.prompt(9)
        let run = try await Self.speculate(target, draft, prompt: prompt, limit: 10, stopAfter: 0)
        #expect(run.tokens.isEmpty)
        #expect(await target.position == prompt.count)
    }

    @Test func theDraftReusesItsStateAcrossRoundsAndRequests() async throws {
        let (target, draft) = try await Self.engines(draft: Self.draftPredict(wrong: { $0.count % 4 == 0 }))
        let prompt = T.prompt(30)
        let run = try await Self.speculate(target, draft, prompt: prompt, limit: 16)
        let mirrored = await draft.mirroredTokens
        #expect(mirrored.starts(with: prompt + [run.first]))
        #expect(await draft.engine.position == mirrored.count)
        // A second request on a shorter prompt rewinds the draft and stays exact.
        try await target.rewind(to: 0)
        let shorter = Array(prompt.prefix(12))
        let again = try await Self.speculate(target, draft, prompt: shorter, limit: 16)
        #expect([again.first] + again.tokens == Self.reference(shorter, count: 17))
    }

    @Test func prefillingTheDraftLeavesOnlyTheNewestTokenForTheFirstRound() async throws {
        let (draftEngine, log, _) = try await T.engine(FakeLM.Config(predict: Self.target))
        let draft = try DraftModel(engine: draftEngine)
        let prompt = T.prompt(40)
        try await draft.prefill(prompt)
        #expect(await draft.mirroredTokens == prompt)
        #expect(await draftEngine.position == prompt.count)
        let before = log.calls.count
        let proposals = try await draft.propose(after: prompt + [7], count: 3)
        #expect(proposals.count == 3)
        // Only greedy steps after the prefill: no catch-up feed of the prompt.
        #expect(log.calls.dropFirst(before).allSatisfy { $0 == 1 })
        // A shorter prompt sharing a prefix rewinds instead of refeeding.
        try await draft.prefill(Array(prompt.prefix(25)))
        #expect(await draftEngine.position == 25)
    }

    @Test func aTargetWithOnlyTheLastRowFallsBackToItsOwnGreedyDecode() async throws {
        var config = FakeLM.Config()
        config.lastRowOnly = true
        let (target, draft) = try await Self.engines(draft: Self.target, targetConfig: config)
        let prompt = T.prompt(18)
        let run = try await Self.speculate(target, draft, prompt: prompt, limit: 12)
        #expect([run.first] + run.tokens == Self.reference(prompt, count: 13))
        #expect(run.summary.fallback != nil)
        #expect(run.summary.rounds == 0)
        #expect(await target.position == prompt.count + 12)
    }

    @Test func decodingStopsAtTheTargetsCapacity() async throws {
        let (target, draft) = try await Self.engines(draft: Self.target, capacity: 40)
        let prompt = T.prompt(30)
        let run = try await Self.speculate(target, draft, prompt: prompt, limit: 100)
        // 30 prompt tokens and room for 10 more fed: the first and nine returned, then one more chosen.
        #expect(run.tokens.count == 10)
        #expect([run.first] + run.tokens == Self.reference(prompt, count: 11))
        #expect(await target.position == 40)
    }

    // MARK: - Hybrids (recurrent state)

    static func hybrid(_ predict: @escaping @Sendable ([Int32]) -> Int32 = target, capacity: Int? = nil) async throws -> DecoderEngine {
        try await T.engine(FakeLM.Config(recurrent: true, predict: predict), options: T.options(capacity: capacity)).0
    }

    /// The fake's recurrent rule moves the prediction when the recurrent state disagrees with the tokens held, so a
    /// rollback that restored the wrong state (or none) changes the output.
    @Test func aHybridEngineRollsBackToACheckpoint() async throws {
        let engine = try await Self.hybrid()
        let prompt = T.prompt(20)
        _ = try await engine.prefill(prompt)
        let checkpoint = try await engine.checkpoint()
        let before = try await engine.step(5)
        _ = try await engine.prefill([9, 8, 7, 6])
        try await engine.rollback(to: checkpoint)
        #expect(await engine.position == prompt.count)
        #expect(try await engine.step(5) == before)
        // A plain rewind of a hybrid is still refused; a checkpoint past the position is refused unchanged.
        await #expect(throws: AetherError.self) { try await engine.rewind(to: 3) }
        let late = try await engine.checkpoint()
        try await engine.rollback(to: checkpoint)
        await #expect(throws: AetherError.self) { try await engine.rollback(to: late) }
        #expect(await engine.position == prompt.count)
    }

    @Test(arguments: [(true, false), (false, true), (true, true)])
    func hybridTargetsAndDraftsKeepTheTargetsGreedyOutput(hybridTarget: Bool, hybridDraft: Bool) async throws {
        let wrong: @Sendable ([Int32]) -> Bool = { $0.count % 3 == 0 }
        for k in [1, 3, 5] {
            let target = hybridTarget ? try await Self.hybrid() : try await T.engine().0
            let draftEngine = hybridDraft ? try await Self.hybrid(Self.draftPredict(wrong: wrong))
                : try await T.engine(FakeLM.Config(predict: Self.draftPredict(wrong: wrong))).0
            let draft = try DraftModel(engine: draftEngine)
            let prompt = T.prompt(29)
            let run = try await Self.speculate(target, draft, prompt: prompt, k: k, limit: 40)
            #expect([run.first] + run.tokens == Self.reference(prompt, count: 41), "k \(k)")
            #expect(await target.position == prompt.count + run.tokens.count)
            #expect(run.summary.accepted > 0)
            // Stop mid-round, then keep decoding by stepping: the state is the greedy one.
            try await target.reset()
            let short = try await Self.speculate(target, draft, prompt: prompt, k: k, limit: 40, stopAfter: 7)
            #expect(await target.position == prompt.count + 7)
            let row = try await target.step(short.tokens.last!)
            #expect(try Logits.argmax(row.last) == Self.reference(prompt, count: 9)[8])
        }
    }

    @Test func aPerfectHybridDraftIsAlwaysAcceptedAcrossRequests() async throws {
        let target = try await Self.hybrid()
        let draft = try DraftModel(engine: try await Self.hybrid())
        for prompt in [T.prompt(18), T.prompt(30, seed: 5), T.prompt(18)] {
            try await target.reset()
            let run = try await Self.speculate(target, draft, prompt: prompt, k: 4, limit: 20)
            #expect([run.first] + run.tokens == Self.reference(prompt, count: 21))
            #expect(run.summary.acceptanceRate == 1)
        }
    }

    @Test func refusals() async throws {
        let (plain, _, _) = try await T.engine()
        let draft = try DraftModel(engine: plain)
        let (target, _, _) = try await T.engine()
        #expect(throws: AetherError.self) {
            _ = try SpeculativeGreedyDecoder(target: target, draft: draft, draftTokens: 0, context: [], first: 1, limit: 4)
        }
    }

    // MARK: - An MTP head as the draft

    static func headTarget(_ head: @escaping @Sendable ([Int32]) -> Int32, recurrent: Bool = false) async throws -> DecoderEngine {
        var c = FakeLM.Config(recurrent: recurrent)
        c.head = head
        return try await T.engine(c).0
    }

    /// The head guesses the token after next from the context and the next token: right is the target's own pick.
    @Test(arguments: [false, true]) func anMTPHeadKeepsTheTargetsGreedyOutput(recurrent: Bool) async throws {
        let prompt = T.prompt(29)
        for wrong in [{ (_: [Int32]) in false }, { $0.count % 3 == 0 }, { _ in true }] as [@Sendable ([Int32]) -> Bool] {
            let target = try await Self.headTarget(Self.draftPredict(wrong: wrong), recurrent: recurrent)
            let draft = try DraftModel(multiTokenPredictionOf: target)
            let run = try await Self.speculate(target, draft, prompt: prompt, k: 3, limit: 30)
            #expect([run.first] + run.tokens == Self.reference(prompt, count: 31))
            #expect(await target.position == prompt.count + run.tokens.count)
            #expect(run.summary.fallback == nil)
            #expect(run.summary.accepted + run.summary.rounds == run.tokens.count)
            #expect(run.summary.drafted <= run.summary.rounds)
        }
        // Always right: after the first round (no draft yet) every round checks one token and keeps it.
        let target = try await Self.headTarget(Self.target, recurrent: recurrent)
        let run = try await Self.speculate(target, try DraftModel(multiTokenPredictionOf: target), prompt: prompt, k: 3, limit: 21)
        #expect(run.summary.rounds == 11)
        #expect(run.summary.drafted == 10 && run.summary.accepted == 10)
        // Always wrong: a round after a rejection has no draft, so half the rounds check one.
        let wrongTarget = try await Self.headTarget(Self.draftPredict(wrong: { _ in true }), recurrent: recurrent)
        let wrongRun = try await Self.speculate(wrongTarget, try DraftModel(multiTokenPredictionOf: wrongTarget), prompt: prompt,
                                                k: 3, limit: 20)
        #expect(wrongRun.summary.accepted == 0 && wrongRun.summary.rounds == 20)
    }

    @Test func anMTPHeadDraftsOnlyForItsOwnModel() async throws {
        let (plain, _) = try await Self.engines(draft: Self.target)
        #expect(throws: AetherError.self) { _ = try DraftModel(multiTokenPredictionOf: plain) }
        let a = try await Self.headTarget(Self.target)
        let b = try await Self.headTarget(Self.target)
        let draft = try DraftModel(multiTokenPredictionOf: a)
        #expect(throws: AetherError.self) {
            _ = try SpeculativeGreedyDecoder(target: b, draft: draft, draftTokens: 1, context: [1], first: 2, limit: 4)
        }
    }
}
