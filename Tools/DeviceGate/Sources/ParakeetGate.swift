import AetherCore
import AetherHost
@testable import AetherRuntime
@testable import AetherSpeech
import CryptoKit
import Foundation

/// The Parakeet TDT gate on the iPhone (`--gates parakeet`): the macOS export unchanged, loaded with the iOS variant
/// manifest `run-on-device.sh` stages at Documents/manifests/parakeet-tdt-0.6b-v3.json, against the same upstream
/// float32 references and bars as the Mac's `TranscriberGateTests`:
/// - from upstream's features: tokens exact, token frames within one encoder frame, the same text, a repeat identical;
/// - from the WAV files through Kit's resampling and log-mel: WER at most upstream's + 0.005;
/// - long-form (every clip back to back, five windows): WER at most upstream's per-clip WER + 0.01.
extension Gate {
    static let parakeetID = "parakeet-tdt-0.6b-v3"

    struct ParakeetIndex: Decodable {
        struct Entry: Decodable { var name: String }
        var cases: [Entry]
        var wer: Double
    }
    struct ParakeetCase: Decodable {
        var id: String, transcript: String, samples: Int, melFrames: Int, validMelFrames: Int
        var tokens: [Int], frames: [Int], text: String
    }

    static func parakeet() async throws {
        let bundleURL = documents.appending(path: "models/\(parakeetID)")
        let referenceURL = documents.appending(path: "references/parakeet")
        let clipsURL = documents.appending(path: "references/parakeet-clips")
        let manifest = try Manifest.decode(Data(contentsOf: documents.appending(path: "manifests/\(parakeetID).json")))
        check("parakeet.manifest", manifest.variant.platform == .iOS && manifest.id == parakeetID,
              "variant.platform \(manifest.variant.platform.rawValue), encoder \(manifest.graphs["encoder"]?.compute.rawValue ?? "?")")
        if let sums = try? Data(contentsOf: bundleURL.appending(path: "SHA256SUMS")) {
            report.bundles[parakeetID] = SHA256.hash(data: sums).map { String(format: "%02x", $0) }.joined()
        }
        let index = try JSONDecoder().decode(ParakeetIndex.self, from: Data(contentsOf: referenceURL.appending(path: "references.json")))
        var started = ContinuousClock.now
        let transcriber = try Transcriber(
            bundle: try localBundle(bundleURL, manifest: manifest), manifest: manifest, device: .current)
        measure("parakeet.initSeconds", seconds(ContinuousClock.now - started))
        let frameSeconds = transcriber.tdt.frameSeconds, mels = transcriber.spectrogram.configuration.nMels
        var featureErrors = 0, audioErrors = 0, words = 0
        var samples: [Float] = [], references: [String] = [], upstream: [String] = []
        for (n, entry) in index.cases.enumerated() {
            let directory = referenceURL.appending(path: entry.name)
            let c = try JSONDecoder().decode(ParakeetCase.self, from: Data(contentsOf: directory.appending(path: "case.json")))
            let values = try readF32(directory.appending(path: "features.f32"))
            let features = LogMelFeatures(melCount: mels, frameCount: c.melFrames, validFrameCount: c.validMelFrames, values: values)
            let seconds = Double(c.samples) / 16_000
            started = ContinuousClock.now
            let segment = try await transcriber.window(features, start: 0, end: seconds, TranscriptionRequest())
            measure(n == 0 ? "parakeet.firstWindowSeconds" : "parakeet.\(c.id).windowSeconds", self.seconds(ContinuousClock.now - started))
            let tokens = segment.tokens.map(\.id)
            let frames = segment.tokens.map { Int(($0.start / frameSeconds).rounded()) }
            let shift = tokens == c.tokens ? zip(frames, c.frames).map { abs($0 - $1) }.max() ?? 0 : -1
            check("parakeet.\(c.id).tokens", tokens == c.tokens, "\(tokens.count) tokens (upstream \(c.tokens.count))")
            check("parakeet.\(c.id).frames", (0...1).contains(shift), "max frame shift \(shift)")
            check("parakeet.\(c.id).text", segment.text == c.text, segment.text)
            let again = try await transcriber.window(features, start: 0, end: seconds, TranscriptionRequest())
            check("parakeet.\(c.id).repeat", again == segment, "a repeat run is identical")

            let clip = try AudioInput(contentsOf: clipsURL.appending(path: "\(c.id).wav")).monoSamples(sampleRate: 16_000)
            started = ContinuousClock.now
            let fromAudio = try await transcriber.transcript(AudioInput(mono: clip, sampleRate: 16_000))
            measure("parakeet.\(c.id).audioSeconds", self.seconds(ContinuousClock.now - started))
            check("parakeet.\(c.id).audioText", fromAudio.text == c.text, fromAudio.text)
            let (e1, count) = parakeetWordErrors(c.transcript, segment.text)
            featureErrors += e1
            audioErrors += parakeetWordErrors(c.transcript, fromAudio.text).0
            words += count
            samples += clip
            references.append(c.transcript)
            upstream.append(c.text)
        }
        let featureWER = Double(featureErrors) / Double(max(words, 1)), audioWER = Double(audioErrors) / Double(max(words, 1))
        check("parakeet.werFromFeatures", featureWER <= index.wer + 0.005, "\(featureWER) (upstream \(index.wer))")
        check("parakeet.werFromAudio", audioWER <= index.wer + 0.005, "\(audioWER) (upstream \(index.wer))")

        started = ContinuousClock.now
        let long = try await transcriber.transcript(AudioInput(mono: samples, sampleRate: 16_000))
        measure("parakeet.longForm.seconds", seconds(ContinuousClock.now - started))
        measure("parakeet.longForm.audioSeconds", long.duration)
        let (longErrors, longWords) = parakeetWordErrors(references.joined(separator: " "), long.text)
        let upstreamWER = Double(parakeetWordErrors(references.joined(separator: " "), upstream.joined(separator: " ")).0)
            / Double(max(longWords, 1))
        let longWER = Double(longErrors) / Double(max(longWords, 1))
        check("parakeet.longForm.wer", long.segments.count >= 2 && longWER <= upstreamWER + 0.01,
              "\(String(format: "%.1f", long.duration)) s in \(long.segments.count) windows: WER \(longWER) (upstream per clip \(upstreamWER))")

        for (key, footprint) in transcriber.options.ledger.snapshot {
            measure("parakeet.\(key).peakMB", Double(footprint.peakBytes >> 20))
            measure("parakeet.\(key).heldMB", Double(footprint.heldBytes >> 20))
        }
        measure("parakeet.physFootprintPeakMB", Double(physFootprintPeak() >> 20))
        await transcriber.unload()
        await log("parakeet done")
    }

    /// For WER: lower case, letters, digits and apostrophes only, titles read as words (`TranscriberGateTests`).
    static func parakeetWords(_ text: String) -> [String] {
        let kept = String(text.lowercased().map { $0.isLetter || $0.isNumber || $0 == "'" ? $0 : " " })
        let titles = ["mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint"]
        return kept.split(separator: " ").map { titles[String($0)] ?? String($0) }
    }

    /// (edit distance in words, reference words).
    static func parakeetWordErrors(_ reference: String, _ hypothesis: String) -> (Int, Int) {
        let r = parakeetWords(reference), h = parakeetWords(hypothesis)
        var row = Array(0...h.count)
        for (i, word) in r.enumerated() {
            var previous = row[0]
            row[0] = i + 1
            for j in stride(from: 1, through: h.count, by: 1) {
                let current = row[j]
                row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (word == h[j - 1] ? 0 : 1))
                previous = current
            }
        }
        return (row[h.count], r.count)
    }
}
