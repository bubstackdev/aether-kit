import AetherCore
import AetherRuntime
import AetherText
import CryptoKit
import Foundation

/// The speculative decoding gate on the iPhone (issue #225): Qwen3.5 0.8B exported with `--text-only --logits-rows all
/// --mtp` drafting for itself with its MTP head, against plain decoding, greedy and sampled. `run-on-device.sh` copies
/// the export to Documents/models/qwen3.5-0.8b-mtp and its manifest (`variant.platform: ios`) to
/// Documents/manifests/qwen3.5-0.8b-mtp.json.
///
/// Checks: the head is found, no reply falls back, and greedy replies equal plain decoding on at least all but one
/// prompt (a near tie can move one on the GPU, as on the Mac gate). Speed and acceptance are measurements.
extension Gate {
    static let specModel = "qwen3.5-0.8b-mtp"
    static let specPrompts = [
        "Explain in three sentences why the sky is blue.",
        "Fix the grammar: 'Me and him goes to the store yesterday and buyed three apple.'",
        "Write a short Python function that returns the n-th Fibonacci number, with a docstring.",
        "List five European capitals and one fact about each.",
        "Summarize the plot of a heist story you invent, in one paragraph.",
    ]

    static func speculation() async throws {
        let bundleURL = documents.appending(path: "models/\(specModel)")
        let manifest = try Manifest.decode(Data(contentsOf: documents.appending(path: "manifests/\(specModel).json")))
        check("spec.manifest", manifest.variant.platform == .iOS && manifest.graphs["decoder"]?.outputs["draft"] != nil,
              "variant.platform \(manifest.variant.platform.rawValue), outputs \(manifest.graphs["decoder"]?.outputs.keys.sorted() ?? [])")
        if let sums = try? Data(contentsOf: bundleURL.appending(path: "SHA256SUMS")) {
            report.bundles[specModel] = SHA256.hash(data: sums).map { String(format: "%02x", $0) }.joined()
        }
        let bundle = try localBundle(bundleURL, manifest: manifest)
        let engine = try await DecoderEngine(bundle: bundle, manifest: manifest, device: .current,
                                             options: DecoderEngine.Options(capacity: 2048))
        let generator = try await ChatSession.generator(engine: engine, bundle: bundle, manifest: manifest)
        let mtp = Speculation(draft: try DraftModel(multiTokenPredictionOf: engine), draftTokens: 1)
        check("spec.head", true, "DraftModel(multiTokenPredictionOf:) accepted the export")

        func parameters(_ speculation: Speculation?, seed: UInt64? = nil) -> GenerationParameters {
            var p = GenerationParameters(maxTokens: 128)
            p.thinking = false
            if let seed { p.sampling = SamplingParameters(temperature: 0.7, topP: 0.9, seed: seed) }
            p.speculation = speculation
            return p
        }
        func reply(_ prompt: String, _ p: GenerationParameters) async throws -> GenerationSummary {
            var summary: GenerationSummary?
            for try await event in generator.generate([.user(prompt)], parameters: p) {
                if case .finished(let s) = event { summary = s }
            }
            guard let summary else { throw AetherError.unsupportedOperation("no summary") }
            return summary
        }
        // Warm both paths (graph specialization, the canary) before timing.
        _ = try await reply("Hi", parameters(nil))
        _ = try await reply("Hi", parameters(mtp))

        var plain = (tokens: 0, seconds: 0.0), fast = (tokens: 0, seconds: 0.0), drafted = 0, accepted = 0
        var identical = 0, fallbacks: [String] = []
        for (i, prompt) in specPrompts.enumerated() {
            let a = try await reply(prompt, parameters(nil))
            let b = try await reply(prompt, parameters(mtp))
            if a.tokens == b.tokens { identical += 1 }
            if let f = b.speculation?.fallback { fallbacks.append(f) }
            plain.tokens += a.tokens.count; plain.seconds += a.decodeSeconds
            fast.tokens += b.tokens.count; fast.seconds += b.decodeSeconds
            drafted += b.speculation?.drafted ?? 0; accepted += b.speculation?.accepted ?? 0
            await log(String(format: "spec greedy %d: %d tokens, plain %.1f tok/s, MTP %.1f tok/s, acceptance %.2f%@", i,
                             b.tokens.count, Double(a.tokens.count) / a.decodeSeconds, Double(b.tokens.count) / b.decodeSeconds,
                             b.speculation?.acceptanceRate ?? 0, a.tokens == b.tokens ? "" : " (differs)"))
        }
        check("spec.greedy.noFallback", fallbacks.isEmpty, fallbacks.joined(separator: "; "))
        check("spec.greedy.sameReplies", identical >= specPrompts.count - 1, "\(identical) of \(specPrompts.count) identical")
        measure("spec.greedy.plainTokPerS", Double(plain.tokens) / plain.seconds)
        measure("spec.greedy.mtpTokPerS", Double(fast.tokens) / fast.seconds)
        measure("spec.greedy.acceptance", drafted == 0 ? 0 : Double(accepted) / Double(drafted))

        var sp = (tokens: 0, seconds: 0.0), sf = (tokens: 0, seconds: 0.0), sd = 0, sa = 0
        fallbacks = []
        for prompt in specPrompts {
            for seed in [1, 2] as [UInt64] {
                let a = try await reply(prompt, parameters(nil, seed: seed))
                let b = try await reply(prompt, parameters(mtp, seed: seed))
                if let f = b.speculation?.fallback { fallbacks.append(f) }
                sp.tokens += a.tokens.count; sp.seconds += a.decodeSeconds
                sf.tokens += b.tokens.count; sf.seconds += b.decodeSeconds
                sd += b.speculation?.drafted ?? 0; sa += b.speculation?.accepted ?? 0
            }
        }
        check("spec.sampled.noFallback", fallbacks.isEmpty, fallbacks.joined(separator: "; "))
        measure("spec.sampled.plainTokPerS", Double(sp.tokens) / sp.seconds)
        measure("spec.sampled.mtpTokPerS", Double(sf.tokens) / sf.seconds)
        measure("spec.sampled.acceptance", sd == 0 ? 0 : Double(sa) / Double(sd))
        await log(String(format: "spec: greedy %.1f → %.1f tok/s, sampled %.1f → %.1f tok/s",
                         Double(plain.tokens) / plain.seconds, Double(fast.tokens) / fast.seconds,
                         Double(sp.tokens) / sp.seconds, Double(sf.tokens) / sf.seconds))
        // Core AI retains Metal on every reshaping call; the engine's reload budget (the Generator checks it after each
        // reply) keeps a long session inside the phone's memory.
        measure("spec.reloads", Double(await engine.reloads.count))
        await generator.unload()
    }
}
