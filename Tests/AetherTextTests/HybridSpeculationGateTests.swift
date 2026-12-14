import Foundation
import Testing
@testable import AetherText

private let hybridSpeculationGateEnabled = ProcessInfo.processInfo.environment["AETHER_GATES"] == "1"
    && ProcessInfo.processInfo.environment["AETHER_QWEN35_SPEC_TARGET"] != nil
    && ProcessInfo.processInfo.environment["AETHER_QWEN35_SPEC_DRAFT"] != nil

/// The speculative decoding gate on a hybrid pair (issue #225, part 4): a Qwen3.5 0.8B text export drafting for a
/// Qwen3.5/3.6 text export with `--logits-rows all`. Both have Gated DeltaNet layers, so every rejected draft token
/// rolls the recurrent states back to a checkpoint. Off by default; run with
///
///     AETHER_GATES=1 AETHER_QWEN35_SPEC_TARGET=<rows-all export> AETHER_QWEN35_SPEC_DRAFT=<0.8B bundle> \
///         scripts/gpu-lease -- swift test -c release -Xswiftc -enable-testing --scratch-path .build-release \
///         --no-parallel --filter HybridSpeculationGateTests
///
/// 2026-12-14, M-series Mac (64 GB), release, Qwen3.5 0.8B (8-bit) drafting for Qwen3.6 27B text rows-all: greedy
/// 20.9 tok/s plain, 22.7 / 22.1 / 20.3 tok/s with 2 / 3 / 4 draft tokens (acceptance 0.32–0.79 by prompt; copy edits
/// 27–31 tok/s); sampled (temperature 0.7, top-p 0.9) 17.2 → 18.3 tok/s at k = 3. A feed of 1–5 tokens costs 48–57 ms
/// against a 50 ms step; a checkpoint and a rollback about 5 ms together.
///
/// **The bar.** As `SpeculationGateTests`: no fallback, and every speculative greedy reply equals the plain one up to a
/// near tie of the target's (top-1 minus top-2 below 0.1). Across a conversation the target keeps reusing its prefix.
/// Speed and acceptance are printed (`GATE hybrid-spec …`), not gated.
@Suite("Hybrid speculative decoding gate", .serialized, .enabled(if: hybridSpeculationGateEnabled))
struct HybridSpeculationGateTests {
    static let env = ProcessInfo.processInfo.environment
    static let mac = Device(platform: .macOS, architecture: Device.current.architecture)

    static func generator(_ variable: String) async throws -> Generator {
        let url = URL(filePath: env[variable]!)
        return try await ChatSession.generator(bundle: try InstalledBundle.local(url: url), manifest: try Manifest.load(fromBundle: url),
                                               device: mac, engine: DecoderEngine.Options(capacity: 4096))
    }

    static func draft() async throws -> DraftModel {
        let url = URL(filePath: env["AETHER_QWEN35_SPEC_DRAFT"]!)
        let engine = try await DecoderEngine(bundle: try InstalledBundle.local(url: url), manifest: try Manifest.load(fromBundle: url),
                                             device: mac, options: DecoderEngine.Options(capacity: 4096))
        return try DraftModel(engine: engine)
    }

    static func parameters(_ maxTokens: Int, _ speculation: Speculation?, seed: UInt64? = nil) -> GenerationParameters {
        var p = GenerationParameters(maxTokens: maxTokens)
        p.thinking = false
        if let seed { p.sampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: seed) }
        p.speculation = speculation
        return p
    }

    static func reply(_ g: Generator, _ messages: [ChatMessage], _ p: GenerationParameters) async throws -> (String, GenerationSummary) {
        var text = "", summary: GenerationSummary?
        for try await event in g.generate(messages, parameters: p) {
            switch event {
            case .text(let d): text += d
            case .finished(let s): summary = s
            default: break
            }
        }
        return (text, try #require(summary))
    }

    @Test func hybridSpeculationKeepsTheTargetsRepliesAndRecordsItsSpeed() async throws {
        let target = try await Self.generator("AETHER_QWEN35_SPEC_TARGET")
        let draft = try await Self.draft()
        #expect(target.engine.hasRecurrentState)
        _ = try await Self.reply(target, [.user("Hi")], Self.parameters(8, nil))
        _ = try await Self.reply(target, [.user("Hi")], Self.parameters(8, Speculation(draft: draft)))

        var totals: [Int: (tokens: Int, seconds: Double)] = [:]
        for c in DecoderLMExportGateTests.reference.cases {
            let messages = DecoderLMExportGateTests.messages(c)
            let maxTokens = max(c.maximumTokens, 128)
            let (_, plain) = try await Self.reply(target, messages, Self.parameters(maxTokens, nil))
            totals[0, default: (0, 0)].tokens += plain.tokens.count
            totals[0, default: (0, 0)].seconds += plain.decodeSeconds
            for k in [2, 3, 4] {
                let (_, s) = try await Self.reply(target, messages, Self.parameters(maxTokens, Speculation(draft: draft, draftTokens: k)))
                let summary = try #require(s.speculation)
                #expect(summary.fallback == nil, "\(c.id) k \(k): \(summary.fallback ?? "")")
                let common = zip(s.tokens, plain.tokens).prefix { $0 == $1 }.count
                if s.tokens != plain.tokens {
                    let prompt = await target.mirroredTokens.prefix(s.promptTokens) + plain.tokens.prefix(common)
                    let m = try await SpeculationGateTests.margin(target, prompt: Array(prompt))
                    #expect(m < 0.1, "\(c.id) k \(k): diverged at \(common) with a margin of \(m)")
                }
                totals[k, default: (0, 0)].tokens += s.tokens.count
                totals[k, default: (0, 0)].seconds += s.decodeSeconds
                print(String(format: "GATE hybrid-spec %@ k=%d: %d tokens, %.1f tok/s (plain %.1f), acceptance %.2f, %.2f tokens/feed%@",
                             c.id, k, s.tokens.count, Double(s.tokens.count) / s.decodeSeconds,
                             Double(plain.tokens.count) / plain.decodeSeconds, summary.acceptanceRate, summary.tokensPerRound,
                             s.tokens == plain.tokens ? "" : ", diverged at \(common) (near tie)"))
            }
        }
        for k in totals.keys.sorted() {
            let t = totals[k]!
            print(String(format: "GATE hybrid-spec overall k=%d: %.1f tok/s over %d tokens", k, Double(t.tokens) / t.seconds, t.tokens))
        }
    }

    /// Three turns of one conversation, greedy and sampled: the target reuses its prefix across turns with
    /// speculation as without, and sampled replies speculate without falling back.
    @Test func hybridSpeculationAcrossTurnsAndSampled() async throws {
        let target = try await Self.generator("AETHER_QWEN35_SPEC_TARGET")
        let draft = try await Self.draft()
        let users = ["Name three rivers in Europe.", "Which of them is the longest?", "Write one sentence about it."]
        for speculation in [nil, Speculation(draft: draft)] as [Speculation?] {
            try await target.engine.reset()
            var messages: [ChatMessage] = []
            for (i, u) in users.enumerated() {
                messages.append(.user(u))
                let (text, s) = try await Self.reply(target, messages, Self.parameters(96, speculation))
                if i > 0 { #expect(s.reusedTokens > 0, "turn \(i) reused nothing") }
                if speculation != nil { #expect(s.speculation?.fallback == nil) }
                print("GATE hybrid-spec turn \(i) \(speculation == nil ? "plain" : "spec"): reused \(s.reusedTokens) of \(s.promptTokens), "
                      + String(format: "%.1f tok/s", Double(s.tokens.count) / s.decodeSeconds))
                messages.append(.assistant(text))
            }
        }
        var plain = (tokens: 0, seconds: 0.0), fast = (tokens: 0, seconds: 0.0), drafted = 0, accepted = 0
        for c in DecoderLMExportGateTests.reference.cases {
            for seed in [1, 2] as [UInt64] {
                let (_, a) = try await Self.reply(target, DecoderLMExportGateTests.messages(c), Self.parameters(128, nil, seed: seed))
                let (_, b) = try await Self.reply(target, DecoderLMExportGateTests.messages(c),
                                                  Self.parameters(128, Speculation(draft: draft), seed: seed))
                plain.tokens += a.tokens.count; plain.seconds += a.decodeSeconds
                fast.tokens += b.tokens.count; fast.seconds += b.decodeSeconds
                let s = try #require(b.speculation)
                #expect(s.fallback == nil)
                drafted += s.drafted; accepted += s.accepted
            }
        }
        print(String(format: "GATE hybrid-spec sampled: plain %.1f tok/s over %d tokens; k=3 %.1f tok/s over %d tokens, acceptance %.2f",
                     Double(plain.tokens) / plain.seconds, plain.tokens, Double(fast.tokens) / fast.seconds, fast.tokens,
                     drafted == 0 ? 0 : Double(accepted) / Double(drafted)))
    }
}

extension HybridSpeculationGateTests {
    /// Where a hybrid round's time goes: the target's verify feed (1…5 tokens, every row), its host step and pipelined
    /// greedy decode, a recurrent checkpoint and a rollback, and the draft proposing 1…4 tokens. Recorded, not gated.
    @Test func hybridRoundCost() async throws {
        let target = try await Self.generator("AETHER_QWEN35_SPEC_TARGET")
        let draft = try await Self.draft()
        let engine = try #require(target.engine as? DecoderEngine)
        let clock = ContinuousClock()
        func ms(_ d: Duration) -> Double { d / .milliseconds(1) }
        func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
        let prompt: [Int32] = Array((0..<300).map { Int32(1000 + $0 * 7 % 5000) })
        try await engine.reset()
        _ = try await engine.prefill(prompt)
        var checkpoints: [Double] = [], rollbacks: [Double] = []
        for n in [1, 2, 3, 4, 5] {
            var samples: [Double] = []
            for _ in 0..<6 {
                var t = clock.now
                let saved = try await engine.checkpoint()
                checkpoints.append(ms(clock.now - t))
                t = clock.now
                _ = try await engine.prefill(Array(prompt.prefix(n)), logits: .all)
                samples.append(ms(clock.now - t))
                t = clock.now
                try await engine.rollback(to: saved)
                rollbacks.append(ms(clock.now - t))
            }
            print(String(format: "GATE hybrid-spec cost target feed %d rows all: median %.1f ms (min %.1f)", n, median(samples), samples.min()!))
        }
        print(String(format: "GATE hybrid-spec cost checkpoint median %.1f ms; rollback median %.1f ms", median(checkpoints), median(rollbacks)))
        let saved = try await engine.checkpoint()
        var t = clock.now
        for i in 0..<8 { _ = try await engine.step(Int32(2000 + i)) }
        print(String(format: "GATE hybrid-spec cost target host step: %.1f ms", ms(clock.now - t) / 8))
        try await engine.rollback(to: saved)
        t = clock.now
        try await engine.beginGreedy(first: 42, limit: 32)
        var count = 0
        while let _ = try await engine.nextGreedy() { count += 1 }
        try await engine.endGreedy()
        print(String(format: "GATE hybrid-spec cost target pipelined greedy: %.1f ms/token over %d", ms(clock.now - t) / Double(max(count, 1)), count))

        var context = prompt + [42]
        _ = try await draft.propose(after: context, count: 1)
        for k in [1, 2, 3, 4] {
            var samples: [Double] = []
            for i in 0..<6 {
                context.append(Int32(3000 + i))
                let t = clock.now
                _ = try await draft.propose(after: context, count: k)
                samples.append(ms(clock.now - t))
            }
            print(String(format: "GATE hybrid-spec cost draft propose %d: median %.1f ms (min %.1f)", k, median(samples), samples.min()!))
        }
        // A rejection: the draft rolls back past its proposals and takes a different token.
        var rejects: [Double] = []
        for i in 0..<6 {
            _ = try await draft.propose(after: context, count: 3)
            context.append(Int32(4000 + i))
            let t = clock.now
            _ = try await draft.propose(after: context, count: 3)
            rejects.append(ms(clock.now - t))
        }
        print(String(format: "GATE hybrid-spec cost draft propose 3 after a rejection: median %.1f ms", median(rejects)))

        // The sampled path's host work: a distribution per row (target and draft heads), the acceptance test, and the
        // draft drawing 3 tokens with host steps.
        let parameters = SamplingParameters(temperature: 0.7, topP: 0.9, seed: 1)
        let targetRow = try #require(try await engine.prefill([7], logits: .all))
        var rng = SeededRandom(seed: 1)
        var distributions: [Double] = [], verifies: [Double] = [], samples: [Double] = []
        var p = try TokenDistribution(row: targetRow.last, parameters: parameters, constraint: .unconstrained, width: engine.vocab)
        var one = [Double](repeating: 0, count: engine.vocab)
        one[4242] = 1
        let q = TokenDistribution(probabilities: one)
        for _ in 0..<6 {
            var t = clock.now
            p = try TokenDistribution(row: targetRow.last, parameters: parameters, constraint: .unconstrained, width: engine.vocab)
            distributions.append(ms(clock.now - t))
            t = clock.now
            _ = TokenDistribution.verify(Int32(4242), target: p, draft: q, rng: &rng)
            verifies.append(ms(clock.now - t))
            context.append(Int32(5000))
            t = clock.now
            let drawn = try await draft.sample(after: context, count: 3, parameters: parameters, constraint: .unconstrained,
                                               width: engine.vocab, rng: rng)
            samples.append(ms(clock.now - t))
            rng = drawn.rng
        }
        print(String(format: "GATE hybrid-spec cost distribution (%d-wide head): median %.1f ms; verify (rejecting): %.1f ms; "
                     + "draft sample 3: %.1f ms", engine.vocab, median(distributions), median(verifies), median(samples)))
    }
}
