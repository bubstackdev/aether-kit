import AetherCore
@_spi(Testing) import AetherHost
import AetherRuntime
import Foundation
import Synchronization
import Testing
@testable import AetherSpeech

/// `tdt-transcriber@1`'s host half and session wiring, without the model (DESIGN.md §12): the greedy token-and-duration
/// decode and the detokenizer against the reference's known answers (`Fixtures/tdt-fixture.json`, from
/// `Forge/parakeet/fixtures_transducer.py`), and the transcriber over a fake encoder. The real graph is the gate's
/// (`TranscriberGateTests`).
@Suite("Transcriber")
struct TranscriberTests {
    struct Fixture: Decodable {
        struct Case: Decodable {
            var seed: Int, maxSymbolsPerStep: Int, frames: Int, valid: Int
            var tables: [String: [Float]]
            var encoded: [Float]
            var tokens: [Int], tokenFrames: [Int], tokenDurations: [Int]
        }
        struct Vocabulary: Decodable { var pieces: [String]; var special: [Int]; var wordBoundary: String }
        struct Text: Decodable { var tokens: [Int]; var text: String }
        var vocabSize: Int, blankId: Int, hidden: Int, layers: Int, durations: [Int]
        var cases: [Case]
        var vocabulary: Vocabulary
        var texts: [Text]

        static func load() throws -> Fixture {
            let url = try #require(Bundle.module.url(forResource: "tdt-fixture", withExtension: "json", subdirectory: "Fixtures"))
            return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
        }
    }

    static let manifestURL = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "AetherCoreTests/Fixtures/tdt/aether.json")
    static func manifest() throws -> Manifest { try Manifest.decode(Data(contentsOf: manifestURL)) }
    static let mac = Device(platform: .macOS, architecture: "test")

    // MARK: - Host recipe

    @Test func theGreedyDecodeMatchesTheReference() throws {
        let fixture = try Fixture.load()
        for c in fixture.cases {
            let tdt = Manifest.TDT(
                vocabSize: fixture.vocabSize, blankId: fixture.blankId, durations: fixture.durations,
                maxSymbolsPerStep: c.maxSymbolsPerStep, melBuckets: [8], maxMelFrames: 8,
                decoder: .init(hidden: fixture.hidden, layers: fixture.layers),
                tables: .init(embedding: "embedding", lstmWeights: ["lstm0Weight", "lstm1Weight"],
                              lstmBiases: ["lstm0Bias", "lstm1Bias"], projectorWeight: "decoderProjectorWeight",
                              projectorBias: "decoderProjectorBias", jointWeight: "jointWeight", jointBias: "jointBias"),
                vocabulary: AssetPath(asset: "main", path: "vocabulary.json"))
            let transducer = try TDTTransducer(tdt) { name throws(AetherError) in c.tables[name]! }
            let decoded = try transducer.greedy(c.encoded, frames: c.valid)
            #expect(decoded.tokens == c.tokens, "seed \(c.seed): tokens")
            #expect(decoded.frames == c.tokenFrames, "seed \(c.seed): frames")
            #expect(decoded.durations == c.tokenDurations, "seed \(c.seed): durations")
        }
        // A table of the wrong size, or with a NaN, is refused.
        let c = fixture.cases[0]
        let tdt = Manifest.TDT(
            vocabSize: fixture.vocabSize, blankId: fixture.blankId, durations: fixture.durations, melBuckets: [8],
            maxMelFrames: 8, decoder: .init(hidden: fixture.hidden, layers: 1),
            tables: .init(embedding: "embedding", lstmWeights: ["lstm0Weight"], lstmBiases: ["lstm0Bias"],
                          projectorWeight: "decoderProjectorWeight", projectorBias: "decoderProjectorBias",
                          jointWeight: "jointWeight", jointBias: "jointBias"),
            vocabulary: AssetPath(asset: "main", path: "vocabulary.json"))
        #expect(throws: AetherError.self) { try TDTTransducer(tdt) { name throws(AetherError) in Array(c.tables[name]!.dropLast()) } }
        #expect(throws: AetherError.self) {
            try TDTTransducer(tdt) { name throws(AetherError) in name == "jointBias" ? [Float](repeating: .nan, count: 12) : c.tables[name]! }
        }
    }

    @Test func tokensBecomeTextAsTheReferenceDetokenizes() throws {
        let fixture = try Fixture.load()
        let v = fixture.vocabulary
        let vocabulary = try TDTVocabulary(pieces: v.pieces, special: Set(v.special), wordBoundary: v.wordBoundary)
        for item in fixture.texts { #expect(vocabulary.text(item.tokens) == item.text, "\(item.tokens)") }
        #expect(TDTVocabulary.byteFallback("<0xC3>") == 0xC3 && TDTVocabulary.byteFallback("<0xZZ>") == nil)
        #expect(TDTVocabulary.byteFallback("\u{2581}<0x>") == nil)
        #expect(vocabulary.startsWord(1) && !vocabulary.startsWord(5) && vocabulary.isSilent(0) && vocabulary.isSilent(99))
    }

    // MARK: - The transcriber over a fake encoder

    final class Log: Sendable {
        private let state = Mutex<[String]>([])
        var entries: [String] { state.withLock { $0 } }
        func append(_ entry: String) { state.withLock { $0.append(entry) } }
    }

    /// The encoder: records the valid length and checks the padding is zero; writes zeros.
    final class FakeEncoder: GraphBackend {
        let signature: GraphSignature
        let log: Log
        init(_ log: Log, features: ScalarType) {
            self.log = log
            signature = GraphSignature(
                function: "mel4096",
                inputs: [TensorSpec(name: "features", scalarType: features, shape: [1, 4096, 128]),
                         TensorSpec(name: "length", scalarType: .int32, shape: [1])], states: [],
                outputs: [TensorSpec(name: "encoded", scalarType: .float32, shape: [1, 512, 640])])
        }
        func run(_ bindings: inout Bindings) async throws(AetherError) {
            try bindings.validate(against: signature)
            let length = Int(try bindings.input("length")!.read(Int32.self)[0])
            let features = try bindings.input("features")!.readFloats()
            let padded = features[(length * 128)...].allSatisfy { $0 == 0 }
            let nonzero = features[..<(length * 128)].contains { $0 != 0 }
            log.append("encode \(length)\(padded ? "" : " (padding not zero)")\(nonzero ? "" : " (no features)")")
            try bindings.output("encoded")!.zero()
        }
    }

    /// Zero tables except the joint's bias: token `token` and the duration at index `duration` win every step.
    static func transcriber(
        log: Log, token: Int = 5, duration: Int = 4, features: ScalarType = .float32, budget: Int64 = 1 << 40
    ) throws -> Transcriber {
        let manifest = try manifest()
        let tdt = manifest.tdt!
        let pieces = (0..<8192).map { $0 == 0 ? "<unk>" : "\u{2581}w\($0)" }
        return try Transcriber(
            manifest: manifest, device: mac,
            options: .init(memory: .bytes(budget), gpu: .unadmitted, probe: GPUMemoryProbe { 0 }),
            vocabulary: try TDTVocabulary(pieces: pieces, special: [0]),
            load: { role throws(AetherError) in
                log.append("load \(role)")
                return FakeEncoder(log, features: features)
            },
            readTable: { name throws(AetherError) in
                var values = [Float](repeating: 0, count: manifest.tables![name]!.shape.reduce(1, *))
                if name == tdt.tables.jointBias {
                    values[token] = 10
                    values[tdt.vocabSize + duration] = 10
                }
                return values
            },
            fileBytes: { _ in 10 })
    }

    /// A 440 Hz tone at 16 kHz.
    static func tone(seconds: Double) -> AudioInput {
        AudioInput(mono: (0..<Int(seconds * 16_000)).map { Float(sin(2 * Double.pi * 440 * Double($0) / 16_000)) * 0.3 },
                   sampleRate: 16_000)
    }

    @Test func aWindowIsEncodedThenDecodedIntoTimedWords() async throws {
        let log = Log()
        let transcriber = try Self.transcriber(log: log)
        #expect(abs(transcriber.windowSeconds - 40.96) < 1e-9)
        // 1 s: 100 mel frames → 13 encoder frames; token 5 with duration 4 at frames 0, 4, 8, 12.
        let transcript = try await transcriber.transcript(Self.tone(seconds: 1))
        #expect(log.entries == ["load encoder", "encode 100"])
        #expect(transcript.text == "w5 w5 w5 w5" && transcript.duration == 1)
        let segment = try #require(transcript.segments.first)
        #expect(transcript.segments.count == 1 && segment.start == 0 && segment.end == 1)
        #expect(segment.tokens.map(\.id) == [5, 5, 5, 5])
        #expect(zip(segment.tokens.map(\.start), [0, 0.32, 0.64, 0.96]).allSatisfy { abs($0 - $1) < 1e-12 })
        #expect(segment.tokens.allSatisfy { abs($0.duration - 0.32) < 1e-12 })
        #expect(segment.words.map(\.text) == ["w5", "w5", "w5", "w5"])
        #expect(zip(segment.words.map(\.end), [0.32, 0.64, 0.96, 1.0]).allSatisfy { abs($0 - $1) < 1e-12 })

        // The stream yields the same segment; the encoder stays loaded.
        var streamed: [TranscriptSegment] = []
        for try await segment in transcriber.transcribe(Self.tone(seconds: 1)) { streamed.append(segment) }
        #expect(streamed == transcript.segments)
        #expect(log.entries.filter { $0.hasPrefix("load") }.count == 1)
        await transcriber.unload()
        #expect(await transcriber.residentRoles.isEmpty)
    }

    @Test func blanksGiveAnEmptyTranscriptAndHalfPrecisionFeaturesAreWritten() async throws {
        let log = Log()
        let blank = try Self.transcriber(log: log, token: 8192, duration: 1, features: .float16)
        let transcript = try await blank.transcript(Self.tone(seconds: 2.5))
        #expect(log.entries == ["load encoder", "encode 250"])
        #expect(transcript.text.isEmpty && transcript.words.isEmpty && transcript.segments.first?.tokens.isEmpty == true)
    }

    @Test func memoryIsCheckedBeforeLoadingAndTheFullWindowRunsAtItsBucket() async throws {
        let log = Log()
        // Not enough memory for the encoder's file: refused before it loads.
        let small = try Self.transcriber(log: log, budget: 5)
        await #expect(throws: AetherError.self) { try await small.transcript(Self.tone(seconds: 1)) }
        #expect(log.entries.isEmpty)
        // The longest audio that fits runs as one window at the one bucket.
        let transcriber = try Self.transcriber(log: log)
        let transcript = try await transcriber.transcript(Self.tone(seconds: 40.96))
        #expect(log.entries == ["load encoder", "encode 4096"] && transcript.segments.count == 1)
        #expect(transcript.segments[0].tokens.count == 128)   // frames 0, 4, …, 508
    }

    @Test func longAudioRunsInOverlappingWindowsThatKeepTheirMiddles() async throws {
        let log = Log()
        let transcriber = try Self.transcriber(log: log)
        #expect(transcriber.contextFrames == 50)   // 4 s
        // 41 s: window 0 is frames 0..<512 and keeps words starting before frame 462; window 1 starts at frame 412
        // (32.96 s: 128 640 samples, 804 mel frames, 101 encoder frames) and keeps from its frame 50 (absolute 462).
        let transcript = try await transcriber.transcript(Self.tone(seconds: 41))
        #expect(log.entries == ["load encoder", "encode 4096", "encode 804"])
        #expect(transcript.segments.count == 2 && transcript.duration == 41)
        let (a, b) = (transcript.segments[0], transcript.segments[1])
        #expect(a.start == 0 && abs(a.end - 36.96) < 1e-9 && abs(b.start - 36.96) < 1e-9 && b.end == 41)
        // Token 5 every 4 frames, each from exactly one window: 0…460 from the first, 464…512 from the second.
        #expect(a.tokens.count == 116 && b.tokens.count == 13)
        let starts = transcript.segments.flatMap(\.tokens).map { ($0.start / 0.08).rounded() }
        #expect(starts == (0...128).map { Double(4 * $0) })
        #expect(transcript.words.count == 129 && transcript.text == Array(repeating: "w5", count: 129).joined(separator: " "))
        // The stream delivers the windows in order.
        var streamed: [TranscriptSegment] = []
        for try await segment in transcriber.transcribe(Self.tone(seconds: 41)) { streamed.append(segment) }
        #expect(streamed == transcript.segments)
    }

    @Test func wordsAreKeptWholeByTheWindowTheyStartIn() throws {
        // Pieces: 1 "▁he", 2 "llo", 3 "▁you"; a word starting at frame 9 with a continuation at frame 11.
        let manifest = try Self.manifest()
        let pieces = ["<unk>", "\u{2581}he", "llo", "\u{2581}you"] + (4..<8192).map { "\u{2581}w\($0)" }
        let transcriber = try Transcriber(
            manifest: manifest, device: Self.mac,
            options: .init(memory: .bytes(1 << 40), gpu: .unadmitted, probe: GPUMemoryProbe { 0 }),
            vocabulary: try TDTVocabulary(pieces: pieces, special: [0]),
            load: { _ throws(AetherError) in FakeEncoder(Log(), features: .float32) },
            readTable: { name throws(AetherError) in [Float](repeating: 0, count: manifest.tables![name]!.shape.reduce(1, *)) },
            fileBytes: { _ in 10 })
        let decoded = TDTTransducer.Decoded(tokens: [1, 2, 3, 1, 2], frames: [2, 3, 9, 9, 11], durations: [1, 6, 0, 2, 1])
        let all = transcriber.segment(decoded, start: 0, end: 2)
        #expect(all.text == "hello you hello" && all.words.map(\.text) == ["hello", "you", "hello"])
        #expect(all.words[0].start == 0.16 && abs(all.words[0].end - 0.72) < 1e-12)
        // Keeping frames 0..<9 drops both words that start at frame 9, the continuation at 11 with them.
        let head = transcriber.segment(decoded, keep: 0..<9, start: 0, end: 0.72)
        #expect(head.text == "hello" && head.tokens.map(\.id) == [1, 2])
        let tail = transcriber.segment(decoded, offset: 10, keep: 9..<Int.max, start: 10.72, end: 11)
        #expect(tail.text == "you hello" && abs(tail.words[0].start - 10.72) < 1e-12 && tail.tokens.count == 3)
    }

    @Test func theDriverIsRegisteredForSpeech() throws {
        #expect(try Registry.speech.driver(for: .tdtTranscriber) == TDTTranscriberDriver.self)
        #expect(TDTTranscriberDriver.Loaded.self == TranscriberModel.self)
    }
}
