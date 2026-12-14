import Foundation
import Testing
@testable import AetherText

private let mtpSpeculationGateEnabled = ProcessInfo.processInfo.environment["AETHER_GATES"] == "1"
    && ProcessInfo.processInfo.environment["AETHER_QWEN35_MTP_TARGET"] != nil

/// Speculative decoding with a model's own MTP head (issue #225, part 5): a Qwen3.5/3.6 text export with
/// `--logits-rows all --mtp` drafts for itself. Off by default; run with
///
///     AETHER_GATES=1 AETHER_QWEN35_MTP_TARGET=<export> scripts/gpu-lease -- swift test -c release \
///         -Xswiftc -enable-testing --scratch-path .build-release --no-parallel --filter MTPSpeculationGateTests
///
/// 2026-12-14, M-series Mac (64 GB), release: Qwen3.6 27B (abliterated, 8-bit head) greedy 19.4 → 29.2 tok/s
/// (acceptance 0.86, 1.6–1.9 tokens a feed), sampled 16.0 → 22.4 tok/s (0.84); Qwen3.5 0.8B (8-bit) greedy 80.8 →
/// 108.1 tok/s (0.69), sampled 65.6 → 77.0 tok/s.
///
/// **The bar.** No fallback, and every speculative greedy reply equals the plain one up to a near tie of the target's
/// (top-1 minus top-2 below 0.1). Speed and acceptance are printed (`GATE mtp-spec …`), not gated.
@Suite("MTP speculative decoding gate", .serialized, .enabled(if: mtpSpeculationGateEnabled))
struct MTPSpeculationGateTests {
    static let mac = Device(platform: .macOS, architecture: Device.current.architecture)

    static func target() async throws -> (Generator, DecoderEngine) {
        let url = URL(filePath: ProcessInfo.processInfo.environment["AETHER_QWEN35_MTP_TARGET"]!)
        let bundle = try InstalledBundle.local(url: url)
        let manifest = try Manifest.load(fromBundle: url)
        let engine = try await DecoderEngine(bundle: bundle, manifest: manifest, device: mac, options: DecoderEngine.Options(capacity: 4096))
        return (try await ChatSession.generator(engine: engine, bundle: bundle, manifest: manifest), engine)
    }

    @Test func mtpSpeculationKeepsTheTargetsRepliesAndRecordsItsSpeed() async throws {
        let (target, engine) = try await Self.target()
        let draft = try DraftModel(multiTokenPredictionOf: engine)
        let mtp = Speculation(draft: draft, draftTokens: 1)
        _ = try await HybridSpeculationGateTests.reply(target, [.user("Hi")], HybridSpeculationGateTests.parameters(8, nil))
        _ = try await HybridSpeculationGateTests.reply(target, [.user("Hi")], HybridSpeculationGateTests.parameters(8, mtp))

        var plain = (tokens: 0, seconds: 0.0), fast = (tokens: 0, seconds: 0.0), drafted = 0, accepted = 0, rounds = 0
        for c in DecoderLMExportGateTests.reference.cases {
            let messages = DecoderLMExportGateTests.messages(c)
            let maxTokens = max(c.maximumTokens, 128)
            let (_, a) = try await HybridSpeculationGateTests.reply(target, messages, HybridSpeculationGateTests.parameters(maxTokens, nil))
            let (_, b) = try await HybridSpeculationGateTests.reply(target, messages, HybridSpeculationGateTests.parameters(maxTokens, mtp))
            let s = try #require(b.speculation)
            #expect(s.fallback == nil, "\(c.id): \(s.fallback ?? "")")
            let common = zip(b.tokens, a.tokens).prefix { $0 == $1 }.count
            if b.tokens != a.tokens {
                let prompt = await target.mirroredTokens.prefix(b.promptTokens) + a.tokens.prefix(common)
                let m = try await SpeculationGateTests.margin(target, prompt: Array(prompt))
                #expect(m < 0.1, "\(c.id): diverged at \(common) with a margin of \(m)")
            }
            plain.tokens += a.tokens.count; plain.seconds += a.decodeSeconds
            fast.tokens += b.tokens.count; fast.seconds += b.decodeSeconds
            drafted += s.drafted; accepted += s.accepted; rounds += s.rounds
            print(String(format: "GATE mtp-spec %@: %d tokens, %.1f tok/s (plain %.1f), acceptance %.2f, %.2f tokens/feed%@", c.id,
                         b.tokens.count, Double(b.tokens.count) / b.decodeSeconds, Double(a.tokens.count) / a.decodeSeconds,
                         s.acceptanceRate, s.tokensPerRound, b.tokens == a.tokens ? "" : ", diverged at \(common) (near tie)"))
        }
        print(String(format: "GATE mtp-spec overall: plain %.1f tok/s, MTP %.1f tok/s over %d tokens; acceptance %.2f, "
                     + "%d drafted in %d rounds", Double(plain.tokens) / plain.seconds, Double(fast.tokens) / fast.seconds,
                     fast.tokens, drafted == 0 ? 0 : Double(accepted) / Double(drafted), drafted, rounds))

        var sp = (tokens: 0, seconds: 0.0), sf = (tokens: 0, seconds: 0.0), sd = 0, sa = 0
        for c in DecoderLMExportGateTests.reference.cases {
            for seed in [1, 2] as [UInt64] {
                let messages = DecoderLMExportGateTests.messages(c)
                let (_, a) = try await HybridSpeculationGateTests.reply(target, messages, HybridSpeculationGateTests.parameters(128, nil, seed: seed))
                let (_, b) = try await HybridSpeculationGateTests.reply(target, messages, HybridSpeculationGateTests.parameters(128, mtp, seed: seed))
                let s = try #require(b.speculation)
                #expect(s.fallback == nil)
                sp.tokens += a.tokens.count; sp.seconds += a.decodeSeconds
                sf.tokens += b.tokens.count; sf.seconds += b.decodeSeconds
                sd += s.drafted; sa += s.accepted
            }
        }
        print(String(format: "GATE mtp-spec sampled: plain %.1f tok/s over %d tokens; MTP %.1f tok/s over %d tokens, acceptance %.2f",
                     Double(sp.tokens) / sp.seconds, sp.tokens, Double(sf.tokens) / sf.seconds, sf.tokens,
                     sd == 0 ? 0 : Double(sa) / Double(sd)))
    }
}
