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

    /// Long-form: every clip in order as one recording (about 2.6 minutes, five overlapping windows), with `gap` seconds
    /// of silence between clips, against the clips' reference transcripts joined in order. Bar: WER at most upstream's
    /// per-clip WER (same normalizer) + 0.01. Prints each difference from upstream's own per-clip text, with the window edges and clip
    /// joins, so a loss at a window edge or a join shows.
    @Test(arguments: [0.5, 0.0]) func longFormKeepsTheShortFormAccuracy(gap: Double) async throws {
        let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: Self.referenceURL.appending(path: "references.json")))
        let transcriber = try await Registry.speech.load(
            try InstalledBundle.local(url: Self.bundleURL), as: TDTTranscriberDriver.self,
            options: LoadOptions(device: Self.mac)).transcriber()
        var samples: [Float] = [], reference: [String] = [], upstream: [String] = [], joins: [Double] = []
        for entry in index.cases {
            let directory = Self.referenceURL.appending(path: entry.name)
            let c = try JSONDecoder().decode(Case.self, from: Data(contentsOf: directory.appending(path: "case.json")))
            if !samples.isEmpty {
                samples += [Float](repeating: 0, count: Int(gap * 16_000))
                joins.append(Double(samples.count) / 16_000)
            }
            samples += try AudioInput(contentsOf: Self.clipsURL.appending(path: "\(c.id).wav")).monoSamples(sampleRate: 16_000)
            reference.append(c.transcript)
            upstream.append(c.text)
        }
        let started = ContinuousClock.now
        let transcript = try await transcriber.transcript(AudioInput(mono: samples, sampleRate: 16_000))
        let elapsed = ContinuousClock.now - started
        let (errors, words) = Self.wordErrors(reference.joined(separator: " "), transcript.text)
        let wer = Double(errors) / Double(max(words, 1))
        let (fromUpstream, _) = Self.wordErrors(upstream.joined(separator: " "), transcript.text)
        // Upstream's per-clip WER under this normalizer (which reads "Mr." as "mister": with a whole recording as
        // context the model writes the abbreviation where it spells the word out for a lone clip).
        let (upstreamErrors, _) = Self.wordErrors(reference.joined(separator: " "), upstream.joined(separator: " "))
        let upstreamWER = Double(upstreamErrors) / Double(max(words, 1))
        print("gate: parakeet long-form (gap \(gap) s) \(String(format: "%.1f", transcript.duration)) s in "
              + "\(transcript.segments.count) windows: WER \(wer) (upstream per clip \(upstreamWER)), "
              + "\(fromUpstream) words differ from upstream's per-clip text, \(elapsed)")
        print("gate:   window edges \(transcript.segments.map { String(format: "%.2f", $0.end) }.dropLast()); "
              + "clip joins \(joins.map { String(format: "%.2f", $0) })")
        for line in Self.differences(upstream.joined(separator: " "), transcript) { print("gate:   \(line)") }
        #expect(transcript.segments.count >= 2)
        #expect(wer <= upstreamWER + 0.01)
        // Times are increasing and inside the audio.
        let starts = transcript.words.map(\.start)
        #expect(zip(starts, starts.dropFirst()).allSatisfy { $0 <= $1 } && (starts.last ?? 0) <= transcript.duration)
        await transcriber.unload()
    }

    /// The word-level edits from `reference` to the transcript, each with the time of the nearest transcript word.
    static func differences(_ reference: String, _ transcript: Transcript) -> [String] {
        let r = normalizedWords(reference)
        // Hypothesis words with times: each transcript word's normalized pieces share its start.
        var h: [String] = [], times: [Double] = []
        for word in transcript.words {
            for piece in normalizedWords(word.text) {
                h.append(piece)
                times.append(word.start)
            }
        }
        var d = [[Int]](repeating: [Int](repeating: 0, count: h.count + 1), count: r.count + 1)
        for i in 0...r.count { d[i][0] = i }
        for j in 0...h.count { d[0][j] = j }
        for i in stride(from: 1, through: r.count, by: 1) {
            for j in stride(from: 1, through: h.count, by: 1) {
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] == h[j - 1] ? 0 : 1))
            }
        }
        var out: [String] = []
        var i = r.count, j = h.count
        func at(_ j: Int) -> String { times.isEmpty ? "?" : String(format: "%.2f s", times[min(max(j, 0), times.count - 1)]) }
        while i > 0 || j > 0 {
            if i > 0, j > 0, d[i][j] == d[i - 1][j - 1] + (r[i - 1] == h[j - 1] ? 0 : 1) {
                if r[i - 1] != h[j - 1] { out.append("\(at(j - 1)): '\(r[i - 1])' → '\(h[j - 1])'") }
                i -= 1
                j -= 1
            } else if i > 0, d[i][j] == d[i - 1][j] + 1 {
                out.append("\(at(j)): missing '\(r[i - 1])'")
                i -= 1
            } else {
                out.append("\(at(j - 1)): extra '\(h[j - 1])'")
                j -= 1
            }
        }
        return out.reversed()
    }

    /// For WER: lower case, letters, digits and apostrophes only (`parakeet_graphs.normalize_words`), with the titles
    /// LibriSpeech spells out read as words ("Mr." is "mister"; Whisper's English normalizer does the same).
    static func normalizedWords(_ text: String) -> [String] {
        let kept = String(text.lowercased().map { $0.isLetter || $0.isNumber || $0 == "'" ? $0 : " " })
        let titles = ["mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint"]
        return kept.split(separator: " ").map { titles[String($0)] ?? String($0) }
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
