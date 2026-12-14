public import AetherCore
public import AetherHost
public import AetherRuntime
import Foundation

/// `tdt-transcriber@1` (MANIFEST.md §5.11): speech recognition with a token-and-duration transducer (Parakeet TDT).
/// Loads a ``TranscriberModel``: set its options (a shared coordinator, GPU admission, a ledger), then make the
/// ``Transcriber``.
public enum TDTTranscriberDriver: ModelDriver {
    public static let id: DriverID = .tdtTranscriber

    public static func load(_ bundle: InstalledBundle, options: LoadOptions) async throws -> TranscriberModel {
        let manifest = try Manifest.load(fromBundle: bundle.url)
        _ = try Transcriber.Configuration(manifest)
        return TranscriberModel(
            bundle: bundle, manifest: manifest, device: options.device,
            options: .init(cachePolicy: options.cachePolicy, cache: options.cache))
    }
}

/// An opened transcriber bundle. Nothing is loaded yet; ``options`` start from the `LoadOptions` cache settings.
public struct TranscriberModel: Sendable {
    public let bundle: InstalledBundle
    public let manifest: Manifest
    public let device: Device
    public var options: PipelineOptions

    public func transcriber() throws -> Transcriber {
        try Transcriber(bundle: bundle, manifest: manifest, device: device, options: options)
    }
}

/// One transcription request's settings.
public struct TranscriptionRequest: Sendable, Hashable {
    /// The request's GPU priority (absent: `.medium`). Keep the job to change it while the request waits.
    public var job: GPUJob?

    public init(job: GPUJob? = nil) { self.job = job }
}

/// One recognized word: its text and where it was spoken, in seconds from the start of the audio.
public struct TranscriptWord: Sendable, Hashable {
    public let text: String
    public let start: Double
    public let end: Double

    public init(text: String, start: Double, end: Double) {
        self.text = text
        self.start = start
        self.end = end
    }
}

/// One emitted token: its id, its piece of text, and its encoder frame's time span in seconds from the start of the
/// audio (the transducer's step: `duration` 0 when the next token was emitted on the same frame).
public struct TranscriptToken: Sendable, Hashable {
    public let id: Int
    public let start: Double
    public let duration: Double

    public init(id: Int, start: Double, duration: Double) {
        self.id = id
        self.start = start
        self.duration = duration
    }
}

/// A stretch of transcribed audio: the text, its words and tokens with times. A request yields one segment per
/// encoder window, in order.
public struct TranscriptSegment: Sendable, Hashable {
    public let text: String
    /// The window's span, in seconds from the start of the audio.
    public let start: Double
    public let end: Double
    public let words: [TranscriptWord]
    public let tokens: [TranscriptToken]

    public init(text: String, start: Double, end: Double, words: [TranscriptWord], tokens: [TranscriptToken]) {
        self.text = text
        self.start = start
        self.end = end
        self.words = words
        self.tokens = tokens
    }
}

/// A whole transcription: the segments' text joined with spaces.
public struct Transcript: Sendable, Hashable {
    public let segments: [TranscriptSegment]
    /// The audio's length in seconds.
    public let duration: Double

    public init(segments: [TranscriptSegment], duration: Double) {
        self.segments = segments
        self.duration = duration
    }

    public var text: String { segments.map(\.text).filter { !$0.isEmpty }.joined(separator: " ") }
    public var words: [TranscriptWord] { segments.flatMap(\.words) }
}

/// One loaded `tdt-transcriber@1` model (Parakeet TDT, DESIGN.md §6.7): ``AudioInput`` → mono at the bundle's sample
/// rate (``AudioResampler``) → log-mel features (``LogMelSpectrogram``, the manifest's `preprocess.audio`, CPU) →
/// the encoder graph (GPU, zero-padded to the mel bucket, on AetherHost's ``StatelessPipeline``) → the greedy
/// token-and-duration decode on the CPU from the bundle's float32 tables → ``TranscriptSegment``s with word times.
///
/// - **Length:** one encoder window holds `tdt.maxMelFrames` mel frames (Parakeet TDT 0.6B v3: 40.96 s). Longer audio
///   (up to the `AudioInput`'s `maximumDuration`) runs in overlapping windows, each keeping the words that start in its
///   middle, with 4 s of context on either side; a segment per window.
/// - **Memory and the GPU:** the encoder stays loaded until ``unload()``, the tables until the transcriber goes. Each
///   request is admitted against the measured footprint (``FootprintLedger``) or the file's size, with the shared
///   `ResourceCoordinator` when the options set one, and through the options' GPU admission (by default
///   ``GPUAdmission/shared``), one grant per window.
/// - **One at a time:** requests run in GPU priority order (the request's `job`), in the order made within a priority.
/// - **Cancellation** stops between windows and during the decode with `CancellationError`; cancelling the stream's
///   consumer cancels the request. Any failure releases the encoder; the transcriber stays usable.
public actor Transcriber {
    public typealias Options = PipelineOptions
    public typealias Request = TranscriptionRequest

    /// What the driver reads from a manifest, checked before anything loads.
    struct Configuration: Sendable {
        var tdt: Manifest.TDT
        var features: String, length: String, encoded: String
        var spectrogram: LogMelSpectrogram.Configuration

        init(_ manifest: Manifest) throws(AetherError) {
            try DriverContract.tdtTranscriber.validate(manifest)
            guard let tdt = manifest.tdt else {
                throw .manifestInvalid(field: "tdt", reason: "\(TDTTranscriberDriver.id) requires the tdt block")
            }
            guard let audio = manifest.preprocess?.audio else {
                throw .manifestInvalid(field: "preprocess.audio", reason: "\(TDTTranscriberDriver.id) requires log-mel settings")
            }
            spectrogram = try LogMelSpectrogram.Configuration(preprocess: audio)
            let frameSeconds = Double(spectrogram.hop * tdt.subsampling) / Double(spectrogram.sampleRate)
            guard abs(frameSeconds - tdt.frameSeconds) < 1e-9 else {
                throw .manifestInvalid(field: "tdt.frameSeconds", reason: "must be hop × subsampling ÷ sampleRate (\(frameSeconds))")
            }
            let graph = manifest.graphs["encoder"]!
            features = graph.inputs["features"]!.name
            length = graph.inputs["length"]!.name
            encoded = graph.outputs["encoded"]!.name
            self.tdt = tdt
        }
    }

    public nonisolated let manifest: Manifest
    public nonisolated let options: Options
    public nonisolated let tdt: Manifest.TDT
    public nonisolated let vocabulary: TDTVocabulary
    /// The log-mel transform of the manifest's `preprocess.audio`.
    public nonisolated let spectrogram: LogMelSpectrogram
    let configuration: Configuration
    private let transducer: TDTTransducer
    private let pipeline: StatelessPipeline

    /// Opens an installed bundle: reads the vocabulary and the transducer's tables now; the encoder loads on the first
    /// request.
    public init(bundle: InstalledBundle, manifest: Manifest, device: Device, options: Options = Options()) throws(AetherError) {
        let configuration = try Configuration(manifest)
        guard let url = bundle.url(of: configuration.tdt.vocabulary) else {
            throw .manifestInvalid(field: "tdt.vocabulary", reason: "'\(configuration.tdt.vocabulary)' is not in an installed asset")
        }
        try self.init(
            configuration: configuration, manifest: manifest, options: options, vocabulary: try TDTVocabulary(contentsOf: url),
            readTable: { name throws(AetherError) in
                guard let table = manifest.tables?[name] else {
                    throw .manifestInvalid(field: "tables.\(name)", reason: "no such table")
                }
                return try KokoroSpeechSession.readTable(table, in: bundle)
            },
            pipeline: try StatelessPipeline(
                bundle: bundle, manifest: manifest, device: device, contract: .tdtTranscriber, options: options))
    }

    /// The transcriber over any graph loader and table reader (tests drive it with fakes).
    init(
        manifest: Manifest, device: Device, options: Options, vocabulary: TDTVocabulary,
        load: @escaping GraphResidency.Loader, readTable: (String) throws(AetherError) -> [Float],
        fileBytes: @escaping (String) -> Int64
    ) throws(AetherError) {
        try self.init(
            configuration: try Configuration(manifest), manifest: manifest, options: options, vocabulary: vocabulary,
            readTable: readTable,
            pipeline: try StatelessPipeline(
                manifest: manifest, device: device, contract: .tdtTranscriber, options: options, load: load, fileBytes: fileBytes))
    }

    private init(
        configuration: Configuration, manifest: Manifest, options: Options, vocabulary: TDTVocabulary,
        readTable: (String) throws(AetherError) -> [Float], pipeline: StatelessPipeline
    ) throws(AetherError) {
        guard vocabulary.pieces.count >= configuration.tdt.vocabSize - 1 else {
            throw .manifestInvalid(field: "tdt.vocabulary", reason: "has \(vocabulary.pieces.count) pieces for \(configuration.tdt.vocabSize) tokens")
        }
        self.configuration = configuration
        self.manifest = manifest
        self.options = options
        tdt = configuration.tdt
        self.vocabulary = vocabulary
        spectrogram = try LogMelSpectrogram(configuration.spectrogram)
        transducer = try TDTTransducer(configuration.tdt, read: readTable)
        self.pipeline = pipeline
    }

    /// The longest audio one window holds, in seconds.
    public nonisolated var windowSeconds: Double {
        Double(tdt.maxMelFrames * spectrogram.configuration.hop) / Double(spectrogram.configuration.sampleRate)
    }

    /// Roles currently loaded.
    public var residentRoles: [String] { pipeline.residentRoles }

    /// Transcribes `audio`, yielding each window's segment as soon as it is decoded. Cancelling the consumer cancels
    /// the request.
    public nonisolated func transcribe(
        _ audio: AudioInput, _ request: Request = Request()
    ) -> AsyncThrowingStream<TranscriptSegment, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    _ = try await self.run(audio, request) { continuation.yield($0) }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Transcribes `audio` whole.
    public func transcript(_ audio: AudioInput, _ request: Request = Request()) async throws -> Transcript {
        let (segments, duration) = try await run(audio, request) { _ in }
        return Transcript(segments: segments, duration: duration)
    }

    /// Releases the encoder (waiting for a running request). The next request loads it again.
    public func unload() async { await pipeline.unload() }

    // MARK: - Running

    /// Decodes and checks `audio`, then transcribes its windows in order, delivering each segment as it is decoded;
    /// returns the segments and the audio's length in seconds.
    ///
    /// Audio that fits one encoder window runs as one. Longer audio runs in windows of `windowFrames` encoder frames
    /// that overlap by twice `contextFrames`: window k starts at `k · stride` frames and keeps the words that start in
    /// its middle `[context, context + stride)` (the first window from 0, the last to the end), so every word is decoded
    /// with at least `contextFrames` of audio on each side and comes from exactly one window.
    private func run(
        _ audio: AudioInput, _ request: Request, _ deliver: @Sendable (TranscriptSegment) -> Void
    ) async throws -> (segments: [TranscriptSegment], duration: Double) {
        try Task.checkCancellation()
        let rate = spectrogram.configuration.sampleRate
        let samples = try audio.monoSamples(sampleRate: rate)
        let duration = Double(samples.count) / Double(rate)
        let perFrame = spectrogram.configuration.hop * tdt.subsampling   // samples per encoder frame
        let windowFrames = tdt.maxMelFrames / tdt.subsampling
        let context = contextFrames, stride = windowFrames - 2 * context
        var segments: [TranscriptSegment] = []
        var first = 0
        while true {
            try Task.checkCancellation()
            let last = (first + windowFrames) * perFrame >= samples.count
            let range = (first * perFrame)..<min(samples.count, (first + windowFrames) * perFrame)
            let keep = (first == 0 ? 0 : context)..<(last ? Int.max : context + stride)
            let offset = Double(first) * tdt.frameSeconds
            let start = offset + Double(keep.lowerBound) * tdt.frameSeconds
            let end = last ? duration : offset + Double(keep.upperBound) * tdt.frameSeconds
            let features = try spectrogram.features(Array(samples[range]))
            let segment = features.validFrameCount >= 1
                ? try await window(features, offset: offset, keep: keep, start: start, end: end, request)
                : TranscriptSegment(text: "", start: start, end: end, words: [], tokens: [])
            deliver(segment)
            segments.append(segment)
            if last { break }
            first += stride
        }
        return (segments, duration)
    }

    /// Encoder frames of audio each long-form window keeps on either side of the part it transcribes: 4 s, at most a
    /// quarter of the window.
    nonisolated var contextFrames: Int {
        let windowFrames = tdt.maxMelFrames / tdt.subsampling
        return max(1, min(Int((4 / tdt.frameSeconds).rounded()), windowFrames / 4))
    }

    /// One encoder window: the valid frames of `features`, zero-padded to the mel bucket. The window begins `offset`
    /// seconds into the audio; the segment keeps the words whose first token's frame is in `keep` and spans
    /// `start..<end`.
    func window(
        _ features: LogMelFeatures, offset: Double = 0, keep: Range<Int> = 0..<Int.max, start: Double, end: Double,
        _ request: Request
    ) async throws -> TranscriptSegment {
        let valid = features.validFrameCount, mels = features.melCount
        guard let bucket = tdt.melBucket(for: valid) else {
            throw AetherError.generation(.invalidParameters("no encoder bucket holds \(valid) mel frames"))
        }
        let encoderFrames = tdt.encoderFrames(melFrames: valid)
        let c = configuration
        let hidden = tdt.decoder.hidden
        let encoded: [Float] = try await pipeline.perform(job: request.job, profile: "mel<=\(bucket)") { residency in
            let graph = try await residency.graph(encoderKey(bucket))
            let arena = TensorArena()
            // A static bucket function has no dynamic axis; a dynamic graph takes the bucket on its frame axis.
            let dynamic = graph.signature.input(c.features)?.isDynamic ?? false
            let input = try graph.makeBuffer(for: c.features, role: .input, dimensions: dynamic ? [bucket] : [], in: arena)
            let length = try graph.makeBuffer(for: c.length, role: .input, dimensions: [], in: arena)
            let outputDynamic = graph.signature.output(c.encoded)?.isDynamic ?? false
            let output = try graph.makeBuffer(
                for: c.encoded, role: .output, dimensions: outputDynamic ? [bucket / tdt.subsampling] : [], in: arena)
            guard input.shape == [1, bucket, mels], output.shape.count == 3, output.shape[2] == hidden,
                  output.shape[1] >= encoderFrames else {
                throw AetherError.manifestMismatch(
                    field: "graphs.encoder", expected: "features [1, \(bucket), \(mels)], encoded [1, ≥\(encoderFrames), \(hidden)]",
                    found: "features \(input.shape), encoded \(output.shape)")
            }
            let values = features.values.prefix(valid * mels)
            switch input.scalarType {
            case .float16:
                try input.write(Float16.self, count: bucket * mels) { $0 < values.count ? Float16(values[$0]) : 0 }
            default:
                try input.write(Float.self, count: bucket * mels) { $0 < values.count ? values[$0] : 0 }
            }
            try length.write([Int32(valid)])
            var bindings = Bindings(arena: arena)
            try bindings.bindInput(c.features, to: input)
            try bindings.bindInput(c.length, to: length)
            try bindings.bindOutput(c.encoded, to: output)
            try await residency.run(graph, &bindings)
            return try output.readFloats(0..<(encoderFrames * hidden))
        }
        let decoded = try transducer.greedy(encoded, frames: encoderFrames)
        return segment(decoded, offset: offset, keep: keep, start: start, end: end)
    }

    /// Text, words and token times of one window's decode, keeping the words whose first token's frame is in `keep`.
    /// A word starts at a token whose piece begins with the boundary mark (or at the window's first token) and ends
    /// where its last token's step ends, at most at `end`.
    nonisolated func segment(
        _ decoded: TDTTransducer.Decoded, offset: Double = 0, keep: Range<Int> = 0..<Int.max, start: Double, end: Double
    ) -> TranscriptSegment {
        let seconds = tdt.frameSeconds
        // Token indices grouped into words.
        var groups: [Range<Int>] = []
        var open = 0
        for index in decoded.tokens.indices where index > open && vocabulary.startsWord(decoded.tokens[index]) {
            groups.append(open..<index)
            open = index
        }
        if !decoded.tokens.isEmpty { groups.append(open..<decoded.tokens.count) }

        var kept: [Int] = [], tokens: [TranscriptToken] = [], words: [TranscriptWord] = []
        for group in groups where keep.contains(decoded.frames[group.lowerBound]) {
            var bytes: [UInt8] = []
            var wordEnd = 0.0
            for index in group {
                let id = decoded.tokens[index]
                let tokenStart = offset + Double(decoded.frames[index]) * seconds
                let tokenDuration = Double(decoded.durations[index]) * seconds
                kept.append(id)
                tokens.append(TranscriptToken(id: id, start: tokenStart, duration: tokenDuration))
                if vocabulary.isSilent(id) { continue }
                bytes += vocabulary.tokenBytes(id)
                wordEnd = min(end, tokenStart + max(tokenDuration, seconds))
            }
            let text = TDTVocabulary.decode(bytes)
            let wordStart = offset + Double(decoded.frames[group.lowerBound]) * seconds
            if !text.isEmpty { words.append(TranscriptWord(text: text, start: wordStart, end: max(wordEnd, wordStart))) }
        }
        return TranscriptSegment(text: vocabulary.text(kept), start: start, end: end, words: words, tokens: tokens)
    }

    /// The loader key of the encoder at `bucket`: the role itself when the bucket runs the graph's own function.
    private func encoderKey(_ bucket: Int) -> String {
        let graph = manifest.graphs["encoder"]!
        return graph.buckets == nil || graph.bucket(bucket) == graph ? "encoder" : GraphResidency.key("encoder", bucket: bucket)
    }
}

extension TDTTranscriberDriver: HostedDriver {
    public static func makeHosted(_ loaded: TranscriberModel) async throws -> Transcriber { try loaded.transcriber() }
}

extension Transcriber: HostedModel {}
