import Foundation
import Testing
@testable import AetherText

/// The speculative decoding gate (issue #225) on a real pair: qwen3-0.6b (the catalog bundle, from `lab/models` or
/// `AETHER_LAB_MODELS`) drafting for the Forge Qwen3 4B exported with `--logits-rows all`
/// (`forge-outputs/huihui-qwen3-4b-instruct-2507-abliterated-rows-all`, or `AETHER_QWEN3_ROWS_ALL_EXPORT`). Off by
/// default; run with
/// `AETHER_GATES=1 scripts/gpu-lease -- swift test -c release -Xswiftc -enable-testing --scratch-path .build-release
/// --no-parallel --filter SpeculationGateTests`. Time it in release with the GPU otherwise idle: a debug build's host
/// work (logits readback, the draft's steps) costs more than speculation saves.
///
/// 2026-12-13, M-series Mac, release: plain greedy 51.8 tok/s overall; 66.9, 64.3 and 65.9 tok/s with 2, 3 and 4 draft
/// tokens a round (acceptance 0.12–0.75 by prompt); a feed of 1–7 tokens with every row 20.8–22.5 ms.
///
/// For each of the export gate's prompts it decodes greedily without speculation, then with 2, 3 and 4 draft tokens a
/// round, and prints decode tok/s, the acceptance rate and tokens per target feed (`GATE spec …`), plus the
/// rows-all export's prefill time against the default export's when that is present. `AETHER_SPEC_REPORT=<path>`
/// writes the numbers as JSON.
///
/// **The bar.** Speculation never falls back (the export returns every row), and each speculative reply equals the
/// plain one token for token, or up to a position where the target itself is at a near tie (top-1 minus top-2
/// probability below 0.1, INTEGRATION.md's rule): verification feeds several tokens in one call, and a one-ulp
/// difference from stepping can move a near tie. Speed is recorded, not gated.
@Suite("Speculative decoding gate", .serialized, .enabled(if: ProcessInfo.processInfo.environment["AETHER_GATES"] == "1"))
struct SpeculationGateTests {
    static let exportURL = ProcessInfo.processInfo.environment["AETHER_QWEN3_ROWS_ALL_EXPORT"].map { URL(filePath: $0) }
        ?? textForgeOutputs().appending(path: "huihui-qwen3-4b-instruct-2507-abliterated-rows-all")
    static let mac = Device(platform: .macOS, architecture: Device.current.architecture)

    struct Row: Codable {
        var id: String
        var draftTokens: Int
        var tokens: Int
        var decodeSeconds: Double
        var tokensPerSecond: Double
        var acceptanceRate: Double?
        var tokensPerRound: Double?
        var identical: Bool
        var divergedAt: Int?
        var decodeMode: String
    }

    static func target() async throws -> Generator {
        let bundle = try InstalledBundle.local(url: exportURL)
        let manifest = try Manifest.load(fromBundle: exportURL)
        return try await ChatSession.generator(bundle: bundle, manifest: manifest, device: mac,
                                               engine: DecoderEngine.Options(capacity: 4096))
    }

    static func draft() async throws -> DraftModel {
        let engine = try await DecoderEngine(bundle: try Lab.bundle("qwen3-0.6b"), manifest: try Lab.manifest("qwen3-0.6b"),
                                             device: mac, options: DecoderEngine.Options(capacity: 4096))
        return try DraftModel(engine: engine)
    }

    static func reply(_ g: Generator, _ messages: [ChatMessage], maxTokens: Int, speculation: Speculation?) async throws -> GenerationSummary {
        var parameters = GenerationParameters(maxTokens: maxTokens)
        parameters.speculation = speculation
        var summary: GenerationSummary?
        for try await event in g.generate(messages, parameters: parameters) {
            if case .finished(let s) = event { summary = s }
        }
        return try #require(summary)
    }

    /// The target's top-1 minus top-2 probability after `prompt + prefix` (the engine is rewound to 0 after).
    static func margin(_ g: Generator, prompt: [Int32]) async throws -> Float {
        try await g.engine.reset()
        let logits = try #require(try await g.engine.prefill(prompt))
        try await g.engine.reset()
        let row = Array(logits.last)
        let top = row.max()!
        let exps = row.map { exp($0 - top) }
        let sum = exps.reduce(0, +)
        let sorted = exps.sorted(by: >)
        return (sorted[0] - sorted[1]) / sum
    }

    @Test func speculationKeepsTheTargetsRepliesAndRecordsItsSpeed() async throws {
        let target = try await Self.target()
        let draft = try await Self.draft()
        var rows: [Row] = []
        // Warm both models (graph loads, the pipeline canary) before timing anything.
        _ = try await Self.reply(target, [.user("Hi")], maxTokens: 8, speculation: nil)
        _ = try await Self.reply(target, [.user("Hi")], maxTokens: 8, speculation: Speculation(draft: draft))

        for c in DecoderLMExportGateTests.reference.cases {
            let messages = DecoderLMExportGateTests.messages(c)
            let maxTokens = max(c.maximumTokens, 128)
            let plain = try await Self.reply(target, messages, maxTokens: maxTokens, speculation: nil)
            rows.append(Row(id: c.id, draftTokens: 0, tokens: plain.tokens.count, decodeSeconds: plain.decodeSeconds,
                            tokensPerSecond: Double(plain.tokens.count) / plain.decodeSeconds, identical: true,
                            decodeMode: plain.decodeMode))
            for k in [2, 3, 4] {
                let s = try await Self.reply(target, messages, maxTokens: maxTokens, speculation: Speculation(draft: draft, draftTokens: k))
                let summary = try #require(s.speculation)
                #expect(summary.fallback == nil, "\(c.id) k \(k): \(summary.fallback ?? "")")
                let common = zip(s.tokens, plain.tokens).prefix { $0 == $1 }.count
                let identical = s.tokens == plain.tokens
                if !identical {
                    // The prompt as the Generator fed it, then the agreed tokens.
                    let prompt = await target.mirroredTokens.prefix(s.promptTokens) + plain.tokens.prefix(common)
                    let m = try await Self.margin(target, prompt: Array(prompt))
                    #expect(m < 0.1, "\(c.id) k \(k): diverged at \(common) with a margin of \(m)")
                }
                rows.append(Row(id: c.id, draftTokens: k, tokens: s.tokens.count, decodeSeconds: s.decodeSeconds,
                                tokensPerSecond: Double(s.tokens.count) / s.decodeSeconds,
                                acceptanceRate: summary.acceptanceRate, tokensPerRound: summary.tokensPerRound,
                                identical: identical, divergedAt: identical ? nil : common, decodeMode: s.decodeMode))
            }
        }
        for r in rows {
            print(String(format: "GATE spec %@ k=%d: %d tokens, %.1f tok/s", r.id, r.draftTokens, r.tokens, r.tokensPerSecond)
                  + (r.acceptanceRate.map { String(format: ", acceptance %.2f, %.2f tokens/feed", $0, r.tokensPerRound ?? 0) } ?? "")
                  + (r.identical ? "" : ", diverged at \(r.divergedAt ?? -1) (near tie)"))
        }
        for k in [0, 2, 3, 4] {
            let these = rows.filter { $0.draftTokens == k }
            let tokens = these.map(\.tokens).reduce(0, +)
            let seconds = these.map(\.decodeSeconds).reduce(0, +)
            print(String(format: "GATE spec overall k=%d: %.1f tok/s over %d tokens", k, Double(tokens) / seconds, tokens))
        }
        if let path = ProcessInfo.processInfo.environment["AETHER_SPEC_REPORT"] {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(rows).write(to: URL(filePath: path))
        }
    }

    /// Sampled replies (temperature 0.7, top-p 0.9) with and without 3 draft tokens a round: tok/s and acceptance over
    /// the export gate's prompts and three seeds. Recorded, not gated (the draws differ by design).
    @Test func sampledSpeed() async throws {
        let target = try await Self.target()
        let draft = try await Self.draft()
        func parameters(_ seed: UInt64, _ speculation: Speculation?) -> GenerationParameters {
            var p = GenerationParameters(maxTokens: 128)
            p.sampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: seed)
            p.speculation = speculation
            return p
        }
        func reply(_ p: GenerationParameters, _ messages: [ChatMessage]) async throws -> GenerationSummary {
            var summary: GenerationSummary?
            for try await event in target.generate(messages, parameters: p) { if case .finished(let s) = event { summary = s } }
            return try #require(summary)
        }
        _ = try await reply(parameters(0, nil), [.user("Hi")])
        _ = try await reply(parameters(0, Speculation(draft: draft)), [.user("Hi")])
        var plain = (tokens: 0, seconds: 0.0), fast = (tokens: 0, seconds: 0.0)
        var drafted = 0, accepted = 0
        for c in DecoderLMExportGateTests.reference.cases {
            for seed in [1, 2, 3] as [UInt64] {
                let a = try await reply(parameters(seed, nil), DecoderLMExportGateTests.messages(c))
                let b = try await reply(parameters(seed, Speculation(draft: draft)), DecoderLMExportGateTests.messages(c))
                plain.tokens += a.tokens.count; plain.seconds += a.decodeSeconds
                fast.tokens += b.tokens.count; fast.seconds += b.decodeSeconds
                let s = try #require(b.speculation)
                #expect(s.fallback == nil)
                drafted += s.drafted; accepted += s.accepted
            }
        }
        print(String(format: "GATE spec sampled: plain %.1f tok/s over %d tokens; k=3 %.1f tok/s over %d tokens, acceptance %.2f",
                     Double(plain.tokens) / plain.seconds, plain.tokens, Double(fast.tokens) / fast.seconds, fast.tokens,
                     drafted == 0 ? 0 : Double(accepted) / Double(drafted)))
    }

    /// Where a round's time goes: the target fed 1…7 tokens with every row read back, one host step, the target's own
    /// pipelined greedy decode per token, and the draft proposing 1…6 tokens. Recorded, not gated.
    @Test func roundCost() async throws {
        let target = try await Self.target()
        let draft = try await Self.draft()
        let engine = target.engine
        let clock = ContinuousClock()
        func ms(_ d: Duration) -> Double { d / .milliseconds(1) }
        let prompt: [Int32] = Array((0..<300).map { Int32(1000 + $0 * 7 % 5000) })
        _ = try await engine.prefill(prompt)
        for n in [1, 2, 3, 4, 5, 7] {
            var samples: [Double] = []
            for _ in 0..<8 {
                let t = clock.now
                _ = try await engine.prefill(Array(prompt.prefix(n)), logits: .all)
                samples.append(ms(clock.now - t))
                try await engine.rewind(to: prompt.count)
            }
            let none = try await { () async throws -> Double in
                let t = clock.now
                _ = try await engine.prefill(Array(prompt.prefix(n)), logits: .none)
                let d = ms(clock.now - t)
                try await engine.rewind(to: prompt.count)
                return d
            }()
            print(String(format: "GATE spec cost target feed %d rows all: median %.1f ms (min %.1f); no rows %.1f ms", n,
                         samples.sorted()[samples.count / 2], samples.min()!, none))
        }
        var t = clock.now
        try await engine.beginGreedy(first: 42, limit: 64)
        var count = 0
        while let _ = try await engine.nextGreedy() { count += 1 }
        try await engine.endGreedy()
        print(String(format: "GATE spec cost target pipelined greedy: %.1f ms/token over %d", ms(clock.now - t) / Double(count), count))
        try await engine.rewind(to: prompt.count)
        t = clock.now
        for i in 0..<16 { _ = try await engine.step(Int32(2000 + i)) }
        print(String(format: "GATE spec cost target host step: %.1f ms", ms(clock.now - t) / 16))
        try await engine.rewind(to: prompt.count)

        var context = prompt + [42]
        _ = try await draft.propose(after: context, count: 1)
        for k in [1, 2, 4, 6] {
            var samples: [Double] = []
            for i in 0..<8 {
                context.append(Int32(3000 + i))
                let t = clock.now
                _ = try await draft.propose(after: context, count: k)
                samples.append(ms(clock.now - t))
            }
            print(String(format: "GATE spec cost draft propose %d: median %.1f ms (min %.1f)", k, samples.sorted()[4], samples.min()!))
        }
        let draftEngine = draft.engine
        try await draftEngine.reset()
        _ = try await draftEngine.prefill(prompt)
        t = clock.now
        for i in 0..<16 { _ = try await draftEngine.step(Int32(2000 + i)) }
        print(String(format: "GATE spec cost draft host step: %.1f ms; draft decode mode %@", ms(clock.now - t) / 16,
                     await draftEngine.decodeModeDescription))
    }

    /// What every row costs at prefill: the rows-all export against the default (last-row) one, on a prompt longer
    /// than one 512-token chunk. Recorded, not gated; skipped without the default export.
    @Test func prefillCostOfEveryRow() async throws {
        guard FileManager.default.fileExists(atPath: DecoderLMExportGateTests.exportURL.path) else { return }
        let long: [ChatMessage] = [.user(String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 120)
                                         + "How many times did the fox jump?")]
        var seconds: [String: Double] = [:]
        for (name, open) in [("last", { try await DecoderLMExportGateTests.open() }), ("all", { try await Self.target() })]
            as [(String, () async throws -> Generator)]
        {
            let g = try await open()
            _ = try await Self.reply(g, [.user("Hi")], maxTokens: 2, speculation: nil)
            var best = Double.infinity
            for _ in 0..<3 {
                try await g.engine.reset()
                let s = try await Self.reply(g, long, maxTokens: 1, speculation: nil)
                // Reset again so the next run prefills everything.
                best = min(best, s.prefillSeconds)
            }
            seconds[name] = best
            await g.unload()
        }
        let tokens = 120 * 10
        print(String(format: "GATE spec prefill (~%d tokens): rows last %.3f s, rows all %.3f s (%+.1f%%)", tokens,
                     seconds["last"]!, seconds["all"]!, (seconds["all"]! / seconds["last"]! - 1) * 100))
    }
}
