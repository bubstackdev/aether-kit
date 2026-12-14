import Foundation
import Testing
@testable import AetherRuntime
import AetherTestSupport

/// Speculative sampling (issue #225): the acceptance test leaves every token distributed as the target's own draw,
/// and the sampler keeps the engine's state and the accounting right.
@Suite("Speculative sampling (fake)")
struct SpeculativeSamplingTests {
    typealias T = DecoderEngineTests

    static func distribution(_ weights: [Double]) -> TokenDistribution {
        let total = weights.reduce(0, +)
        return TokenDistribution(probabilities: weights.map { $0 / total })
    }

    /// Draw from q, verify against p, many times: the kept-or-replaced token's frequencies are p's.
    @Test(arguments: [
        ([0.1, 0.2, 0.3, 0.4, 0, 0], [0.4, 0.3, 0.2, 0.1, 0, 0]),
        ([0.5, 0.5, 0, 0, 0, 0], [0, 0, 0.25, 0.25, 0.25, 0.25]),     // disjoint: every draft token rejected
        ([0.2, 0, 0.3, 0, 0.5, 0], [0.1, 0.4, 0.1, 0.2, 0.1, 0.1]),
        ([0.25, 0.25, 0.25, 0.25, 0, 0], [0.25, 0.25, 0.25, 0.25, 0, 0]),
        ([0.1, 0.6, 0.3, 0, 0, 0], [0, 1, 0, 0, 0, 0]),                // an MTP head's draft: a point mass
        ([0.1, 0.6, 0.3, 0, 0, 0], [0, 0, 0, 1, 0, 0]),                // a point mass the target never draws
    ])
    func verificationLeavesTheTargetsDistribution(p: [Double], q: [Double]) {
        let target = Self.distribution(p), draft = Self.distribution(q)
        var rng = SeededRandom(seed: 11)
        let n = 200_000
        var counts = [Int](repeating: 0, count: p.count)
        var accepted = 0
        for _ in 0..<n {
            let x = draft.draw(rng.nextUnit())
            let check = TokenDistribution.verify(x, target: target, draft: draft, rng: &rng)
            counts[Int(check.token)] += 1
            if check.accepted { accepted += 1 }
        }
        for i in p.indices {
            #expect(abs(Double(counts[i]) / Double(n) - target.probabilities[i]) < 0.005, "token \(i)")
        }
        // The acceptance rate is Σ min(p, q).
        let expected = zip(target.probabilities, draft.probabilities).map { min($0, $1) }.reduce(0, +)
        #expect(abs(Double(accepted) / Double(n) - expected) < 0.005)
    }

    @Test func distributionsFollowTheSamplersTruncation() throws {
        let row: [Float] = [1, 3, 2, 0, -1, 2.5]
        let parameters = SamplingParameters(temperature: 0.8, topK: 3, seed: 1)
        let d = try TokenDistribution(row: row[...], parameters: parameters, constraint: .unconstrained, width: 8)
        #expect(d.probabilities.count == 8)
        #expect(d.probabilities.enumerated().filter { $0.element > 0 }.map(\.offset) == [1, 2, 5])
        #expect(abs(d.probabilities.reduce(0, +) - 1) < 1e-12)
        let masked = try TokenDistribution(row: row[...], parameters: parameters,
                                           constraint: .allowed(TokenSet([0, 2, 4], vocabularySize: 6)), width: 6)
        #expect(masked.probabilities.enumerated().filter { $0.element > 0 }.map(\.offset) == [0, 2, 4])
    }

    // MARK: - On engines

    static let vocab = 8

    /// Soft rows that depend on the whole context: weights 0…3 from a hash.
    static func softRow(salt: UInt64) -> @Sendable ([Int32]) -> [Float]? {
        { context in
            var h: UInt64 = 1469598103934665603 ^ salt
            for t in context { h = (h ^ UInt64(UInt32(bitPattern: t))) &* 1099511628211 }
            return (0..<vocab).map { i in Float((h >> UInt64(i * 7)) & 3) }
        }
    }

    static func engines(draftSalt: UInt64, targetConfig: FakeLM.Config? = nil) async throws -> (DecoderEngine, DraftModel) {
        var t = targetConfig ?? FakeLM.Config(vocab: vocab)
        t.rowOverride = softRow(salt: 0)
        var d = FakeLM.Config(vocab: vocab)
        d.rowOverride = softRow(salt: draftSalt)
        let (target, _, _) = try await T.engine(t)
        let (draftEngine, _, _) = try await T.engine(d)
        return (target, try DraftModel(engine: draftEngine))
    }

    static func run(
        _ target: DecoderEngine, _ draft: DraftModel, prompt: [Int32], seed: UInt64, k: Int = 3, limit: Int = 12,
        stopAfter: Int? = nil
    ) async throws -> (tokens: [Int32], summary: SpeculationSummary) {
        try await target.reset()
        _ = try await target.prefill(prompt)
        var sampler = try SpeculativeSampler(
            target: target, draft: draft, draftTokens: k, parameters: SamplingParameters(temperature: 1, seed: seed),
            context: prompt, first: 1, limit: limit)
        var out: [Int32] = []
        while out.count < (stopAfter ?? .max), let next = try await sampler.next() { out.append(next) }
        #expect(try await sampler.end() == out.count)
        #expect(await target.position == prompt.count + out.count)
        return (out, sampler.summary)
    }

    @Test func aSeedReplaysTheSameReplyAndTheAccountingAddsUp() async throws {
        let (target, draft) = try await Self.engines(draftSalt: 5)
        let prompt: [Int32] = [3, 1, 4, 1, 5, 2, 6]
        let a = try await Self.run(target, draft, prompt: prompt, seed: 42)
        let b = try await Self.run(target, draft, prompt: prompt, seed: 42)
        #expect(a.tokens == b.tokens)
        #expect(a.tokens.count == 12)
        #expect(a.summary.accepted + a.summary.rounds == a.tokens.count)
        #expect(a.summary.fallback == nil)
        let c = try await Self.run(target, draft, prompt: prompt, seed: 43)
        #expect(c.tokens != a.tokens)
    }

    @Test func aDraftWithTheTargetsDistributionsIsAlwaysAccepted() async throws {
        let (target, draft) = try await Self.engines(draftSalt: 0)
        let run = try await Self.run(target, draft, prompt: [2, 7, 1], seed: 9, k: 3, limit: 16)
        #expect(run.summary.acceptanceRate == 1)
        #expect(run.summary.rounds == 4)
    }

    /// The first returned token over many seeds: its frequencies are the target's distribution after the first token.
    @Test func theFirstTokenFollowsTheTargetsDistribution() async throws {
        let (target, draft) = try await Self.engines(draftSalt: 77)
        let prompt: [Int32] = [4, 4, 2]
        let n = 600
        var counts = [Int](repeating: 0, count: Self.vocab)
        for seed in 0..<UInt64(n) {
            let run = try await Self.run(target, draft, prompt: prompt, seed: seed, k: 2, limit: 1 + Int(seed % 3))
            counts[Int(run.tokens[0])] += 1
        }
        let p = try TokenDistribution(row: Self.softRow(salt: 0)(prompt + [1])![...], parameters: SamplingParameters(temperature: 1),
                                      constraint: .unconstrained, width: Self.vocab)
        for i in 0..<Self.vocab {
            #expect(abs(Double(counts[i]) / Double(n) - p.probabilities[i]) < 0.07, "token \(i)")
        }
    }

    @Test func stoppingMidRoundLeavesTheTargetAtTheReturnedTokens() async throws {
        let (target, draft) = try await Self.engines(draftSalt: 0)
        let run = try await Self.run(target, draft, prompt: [1, 2, 3], seed: 3, k: 4, limit: 20, stopAfter: 2)
        #expect(run.tokens.count == 2)
    }

    @Test func aTargetWithOnlyTheLastRowSamplesOneTokenPerFeed() async throws {
        var config = FakeLM.Config(vocab: Self.vocab)
        config.lastRowOnly = true
        let (target, draft) = try await Self.engines(draftSalt: 5, targetConfig: config)
        let run = try await Self.run(target, draft, prompt: [5, 5, 1], seed: 8, limit: 10)
        #expect(run.tokens.count == 10)
        #expect(run.summary.fallback != nil)
        #expect(run.summary.rounds == 0)
    }

    /// A hybrid target and draft: a seed gives the same reply as on attention-only engines with the same rows (the
    /// rows don't depend on the recurrent state here, so this checks the rollbacks keep positions and draws in step).
    @Test func hybridsSampleTheSameReplies() async throws {
        let (target, draft) = try await Self.engines(draftSalt: 5)
        var t = FakeLM.Config(vocab: Self.vocab, recurrent: true)
        t.rowOverride = Self.softRow(salt: 0)
        var d = FakeLM.Config(vocab: Self.vocab, recurrent: true)
        d.rowOverride = Self.softRow(salt: 5)
        let hybridTarget = try await T.engine(t).0
        let (draftEngine, draftLog, _) = try await T.engine(d)
        let hybridDraft = try DraftModel(engine: draftEngine)
        for seed in [1, 2, 3] as [UInt64] {
            let a = try await Self.run(target, draft, prompt: [3, 1, 4, 1, 5], seed: seed, limit: 14)
            let b = try await Self.run(hybridTarget, hybridDraft, prompt: [3, 1, 4, 1, 5], seed: seed, limit: 14)
            #expect(a.tokens == b.tokens)
            #expect(a.summary == b.summary)
        }
        // The hybrid draft rolls back to its checkpoint each round: only each reply's prompt is fed in one go (5
        // tokens); a round feeds at most the accepted tokens and the replacement (k + 1 = 4), never the whole context.
        #expect(draftLog.calls.filter { $0 > 4 }.count <= 3, "\(draftLog.calls)")
    }

    /// An MTP head as the draft: one point-mass proposal a round from the target's own feed. Replies replay for a
    /// seed, the target holds what was returned, and a head that is often right gets proposals accepted.
    @Test(arguments: [false, true]) func anMTPHeadSamples(recurrent: Bool) async throws {
        var c = FakeLM.Config(vocab: Self.vocab, recurrent: recurrent)
        c.rowOverride = Self.softRow(salt: 0)
        // The head guesses the argmax of the row after next (the soft rows' most likely token).
        c.head = { context in
            let row = Self.softRow(salt: 0)(context)!
            return Int32(row.indices.max { row[$0] < row[$1] }!)
        }
        let target = try await T.engine(c).0
        let draft = try DraftModel(multiTokenPredictionOf: target)
        var drafted = 0, accepted = 0
        for seed in [1, 2, 3] as [UInt64] {
            let a = try await Self.run(target, draft, prompt: [3, 1, 4, 1, 5], seed: seed, limit: 20)
            let b = try await Self.run(target, draft, prompt: [3, 1, 4, 1, 5], seed: seed, limit: 20)
            #expect(a.tokens == b.tokens)
            #expect(a.summary == b.summary)
            #expect(a.summary.fallback == nil)
            drafted += a.summary.drafted
            accepted += a.summary.accepted
        }
        #expect(drafted > 0 && accepted > 0)
    }

    @Test func greedyOrAPenaltyIsRefused() async throws {
        let (target, draft) = try await Self.engines(draftSalt: 5)
        #expect(throws: AetherError.self) {
            _ = try SpeculativeSampler(target: target, draft: draft, draftTokens: 2, parameters: .greedy, context: [], first: 1, limit: 4)
        }
        #expect(throws: AetherError.self) {
            _ = try SpeculativeSampler(target: target, draft: draft, draftTokens: 2,
                                       parameters: SamplingParameters(temperature: 1, repetitionPenalty: 1.2), context: [], first: 1, limit: 4)
        }
    }
}
