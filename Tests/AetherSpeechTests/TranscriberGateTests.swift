import AetherHost
import AetherCore
@testable import AetherRuntime
import Foundation
import Testing
@testable import AetherSpeech

/// The Parakeet gate (DESIGN.md §12): the exported `tdt-transcriber@1` bundle, run through the transcriber on its
/// manifest placement (the encoder on the GPU, the transducer on the CPU), against the unmodified upstream model on the
/// CPU in float32 (`Forge/parakeet/reference_parakeet.py`, LibriSpeech clips). Off by default; run with
/// `AETHER_GATES=1 swift test --no-parallel --filter TranscriberGateTests`.
///
/// Bars (the Python gate's, `Forge/parakeet/check_parakeet.py`):
/// - from upstream's own features: tokens equal upstream's exactly, token frames within one encoder frame, the same
///   text, and a repeat run identical;
/// - word error rate over the clips, from upstream's features and from the audio files through Kit's own resampling
///   and log-mel features, at most upstream's + 0.005.
///
/// The bundle and references default to the Forge outputs beside this repo (`forge-outputs/parakeet-tdt-0.6b-v3-fp16-d`,
/// `forge-outputs/parakeet-reference`) and the clips to `forge-inputs/parakeet-clips` beside them, or
/// `AETHER_PARAKEET_BUNDLE`, `AETHER_PARAKEET_REFERENCE` and `AETHER_PARAKEET_CLIPS`.
@Suite("Transcriber gates", .serialized, .enabled(if: ProcessInfo.processInfo.environment["AETHER_GATES"] == "1"))
struct TranscriberGateTests {
    static let environment = ProcessInfo.processInfo.environment
    static let outputs = forgeOutputs()
    static let bundleURL = environment["AETHER_PARAKEET_BUNDLE"].map { URL(filePath: $0) }
        ?? outputs.appending(path: "parakeet-tdt-0.6b-v3-fp16-d")
    static let referenceURL = environment["AETHER_PARAKEET_REFERENCE"].map { URL(filePath: $0) }
        ?? outputs.appending(path: "parakeet-reference")
    static let clipsURL = environment["AETHER_PARAKEET_CLIPS"].map { URL(filePath: $0) }
        ?? outputs.deletingLastPathComponent().appending(path: "forge-inputs/parakeet-clips")
    static let mac = Device(platform: .macOS, architecture: Device.current.architecture)

    struct Index: Decodable {
        struct Entry: Decodable { var name: String }
        var cases: [Entry]
        var wer: Double
    }
    struct Case: Decodable {
        var id: String
        var transcript: String
        var samples: Int
        var melFrames: Int
        var validMelFrames: Int
        var tokens: [Int]
        var frames: [Int]
        var text: String
    }

    @Test func parakeetMatchesUpstream() async throws {
        let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: Self.referenceURL.appending(path: "references.json")))
        let transcriber = try await Registry.speech.load(
            try InstalledBundle.local(url: Self.bundleURL), as: TDTTranscriberDriver.self,
            options: LoadOptions(device: Self.mac)).transcriber()
        let frameSeconds = transcriber.tdt.frameSeconds
        var featureErrors = 0, audioErrors = 0, words = 0
        for entry in index.cases {
            let directory = Self.referenceURL.appending(path: entry.name)
            let c = try JSONDecoder().decode(Case.self, from: Data(contentsOf: directory.appending(path: "case.json")))
            let values = try Data(contentsOf: directory.appending(path: "features.f32")).withUnsafeBytes { raw in
                (0..<(raw.count / 4)).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
            }
            let mels = transcriber.spectrogram.configuration.nMels
            #expect(values.count == c.melFrames * mels, "\(c.id): features")
            let features = LogMelFeatures(melCount: mels, frameCount: c.melFrames, validFrameCount: c.validMelFrames, values: values)
            let seconds = Double(c.samples) / 16_000

            // From upstream's features.
            let started = ContinuousClock.now
            let segment = try await transcriber.window(features, start: 0, end: seconds, TranscriptionRequest())
            let elapsed = ContinuousClock.now - started
            let tokens = segment.tokens.map(\.id)
            let frames = segment.tokens.map { Int(($0.start / frameSeconds).rounded()) }
            #expect(tokens == c.tokens, "\(c.id): tokens")
            let shift = tokens == c.tokens ? zip(frames, c.frames).map { abs($0 - $1) }.max() ?? 0 : -1
            #expect((0...1).contains(shift), "\(c.id): frames shifted by \(shift)")
            #expect(segment.text == c.text, "\(c.id): text")
            let again = try await transcriber.window(features, start: 0, end: seconds, TranscriptionRequest())
            #expect(again == segment, "\(c.id): repeat identical")

            // From the audio file.
            let fromAudio = try await transcriber.transcript(AudioInput(contentsOf: Self.clipsURL.appending(path: "\(c.id).wav")))
            let (e1, n) = Self.wordErrors(c.transcript, segment.text)
            let (e2, _) = Self.wordErrors(c.transcript, fromAudio.text)
            featureErrors += e1
            audioErrors += e2
            words += n
            print("gate: parakeet \(c.id) (\(c.validMelFrames) mel frames, \(tokens.count) tokens): "
                  + "tokens \(tokens == c.tokens ? "exact" : "DIFFER"), max frame shift \(shift), \(elapsed); "
                  + "audio \(fromAudio.text == c.text ? "same text" : "text differs: \(fromAudio.text)")")
        }
        let featureWER = Double(featureErrors) / Double(max(words, 1)), audioWER = Double(audioErrors) / Double(max(words, 1))
        print("gate: parakeet WER from features \(featureWER), from audio \(audioWER), upstream \(index.wer) (\(words) words)")
        #expect(featureWER <= index.wer + 0.005)
        #expect(audioWER <= index.wer + 0.005)
        for (key, footprint) in transcriber.options.ledger.snapshot {
            print("gate: parakeet \(key): peak \(footprint.peakBytes >> 20) MiB, held \(footprint.heldBytes >> 20) MiB")
        }
        await transcriber.unload()
        #expect(await transcriber.residentRoles.isEmpty)
    }

    /// Long-form: every clip back to back as one recording (about 2.6 minutes, five overlapping windows), against the
    /// clips' reference transcripts joined in order. Bar: WER at most upstream's per-clip WER + 0.01 (words at the
    /// clip joins are decoded across them).
    @Test func longFormKeepsTheShortFormAccuracy() async throws {
        let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: Self.referenceURL.appending(path: "references.json")))
        let transcriber = try await Registry.speech.load(
            try InstalledBundle.local(url: Self.bundleURL), as: TDTTranscriberDriver.self,
            options: LoadOptions(device: Self.mac)).transcriber()
        var samples: [Float] = [], reference: [String] = []
        for entry in index.cases {
            let directory = Self.referenceURL.appending(path: entry.name)
            let c = try JSONDecoder().decode(Case.self, from: Data(contentsOf: directory.appending(path: "case.json")))
            samples += try AudioInput(contentsOf: Self.clipsURL.appending(path: "\(c.id).wav")).monoSamples(sampleRate: 16_000)
            reference.append(c.transcript)
        }
        let started = ContinuousClock.now
        let transcript = try await transcriber.transcript(AudioInput(mono: samples, sampleRate: 16_000))
        let elapsed = ContinuousClock.now - started
        let (errors, words) = Self.wordErrors(reference.joined(separator: " "), transcript.text)
        let wer = Double(errors) / Double(max(words, 1))
        print("gate: parakeet long-form \(String(format: "%.1f", transcript.duration)) s in \(transcript.segments.count) "
              + "windows: WER \(wer) (upstream per clip \(index.wer)), \(elapsed)")
        #expect(transcript.segments.count >= 2)
        #expect(wer <= index.wer + 0.01)
        // Times are increasing and inside the audio.
        let starts = transcript.words.map(\.start)
        #expect(zip(starts, starts.dropFirst()).allSatisfy { $0 <= $1 } && (starts.last ?? 0) <= transcript.duration)
        await transcriber.unload()
    }

    /// For WER: lower case, letters, digits and apostrophes only (`parakeet_graphs.normalize_words`).
    static func normalizedWords(_ text: String) -> [String] {
        let kept = String(text.lowercased().map { $0.isLetter || $0.isNumber || $0 == "'" ? $0 : " " })
        return kept.split(separator: " ").map(String.init)
    }

    /// (edit distance in words, reference words).
    static func wordErrors(_ reference: String, _ hypothesis: String) -> (Int, Int) {
        let r = normalizedWords(reference), h = normalizedWords(hypothesis)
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
