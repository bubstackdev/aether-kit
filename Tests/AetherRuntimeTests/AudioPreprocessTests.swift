import AetherCore
import Foundation
import Testing
@testable import AetherRuntime

/// `preprocess.audio` (MANIFEST.md §2.5) against SciPy, librosa and Transformers, from `Fixtures/audio/preprocess.json`
/// (`Forge/audio/fixtures_preprocess.py`): `resample_poly` to float32 rounding, the mel filterbanks, Parakeet's and
/// Whisper's whole feature extractors, the stereo → mono → 16 kHz → features path an `AudioInput` takes, and a WAV
/// decode.
@Suite("Audio preprocessing")
struct AudioPreprocessTests {
    struct Fixture: Decodable {
        struct Resample: Decodable { var sourceRate: Int, targetRate: Int, input: String, expected: String }
        struct Filterbank: Decodable { var preprocess: [String: JSONValue], shape: [Int], expected: String }
        struct Features: Decodable {
            var name: String, preprocess: [String: JSONValue], input: String, frames: Int, validFrames: Int, expected: String
        }
        struct Pipeline: Decodable {
            var name: String, sampleRate: Int, channels: [String], preprocess: [String: JSONValue]
            var frames: Int, validFrames: Int, expected: String
        }
        struct WAV: Decodable { var file: String, sampleRate: Int, channels: [String] }
        var resamples: [Resample]
        var filterbanks: [Filterbank]
        var features: [Features]
        var pipelines: [Pipeline]
        var wav: WAV

        static func directory() throws -> URL {
            try #require(Bundle.module.url(forResource: "audio", withExtension: nil, subdirectory: "Fixtures"))
        }

        static func load() throws -> Fixture {
            try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: directory().appendingPathComponent("preprocess.json")))
        }
    }

    static func floats(_ base64: String) throws -> [Float] {
        let data = try #require(Data(base64Encoded: base64))
        return data.withUnsafeBytes { raw in
            (0..<(data.count / 4)).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
        }
    }

    /// The largest absolute difference and the mean one.
    static func distance(_ a: [Float], _ b: [Float]) -> (max: Float, mean: Float) {
        precondition(a.count == b.count)
        var worst: Float = 0, sum = 0.0
        for (x, y) in zip(a, b) { let d = abs(x - y); worst = max(worst, d); sum += Double(d) }
        return (worst, Float(sum / Double(max(a.count, 1))))
    }

    @Test func resamplingMatchesSciPyResamplePoly() throws {
        let fixture = try Fixture.load()
        #expect(fixture.resamples.count >= 8)
        for r in fixture.resamples {
            let expected = try Self.floats(r.expected)
            let out = try AudioResampler.resample(try Self.floats(r.input), from: r.sourceRate, to: r.targetRate)
            #expect(out.count == expected.count, "\(r.sourceRate) -> \(r.targetRate)")
            guard out.count == expected.count else { continue }
            // Both sum in Double; float32 rounding of the result is the only difference left.
            let d = Self.distance(out, expected)
            #expect(d.max <= 2e-7, "\(r.sourceRate) -> \(r.targetRate): max \(d.max)")
        }
    }

    @Test func equalRatesAndBadRates() throws {
        let x: [Float] = [0.1, -0.2, 0.3]
        #expect(try AudioResampler.resample(x, from: 16_000, to: 16_000) == x)
        #expect(throws: AetherError.self) { try AudioResampler.resample(x, from: 0, to: 16_000) }
        #expect(throws: AetherError.self) { try AudioResampler.resample(x, from: 16_000, to: 1_000_000) }
        // ceil(count · up / down) samples.
        #expect(try AudioResampler.resample([Float](repeating: 0.5, count: 441), from: 44_100, to: 16_000).count == 160)
        #expect(try AudioResampler.resample([Float](repeating: 0.5, count: 442), from: 44_100, to: 16_000).count == 161)
    }

    @Test func filterbanksMatchLibrosaAndTransformers() throws {
        let fixture = try Fixture.load()
        for f in fixture.filterbanks {
            let configuration = try LogMelSpectrogram.Configuration(preprocess: f.preprocess)
            #expect(f.shape == [configuration.nMels, configuration.bins])
            let expected = try Self.floats(f.expected)
            let bank = LogMelSpectrogram.melFilterbank(configuration)
            let top = expected.map(abs).max() ?? 1
            #expect(Self.distance(bank, expected).max <= top * 1e-6, "\(configuration.nMels) mels, \(configuration.melScale)")
        }
    }

    @Test func featuresMatchParakeetAndWhisperExtractors() throws {
        let fixture = try Fixture.load()
        #expect(fixture.features.contains { $0.name.hasPrefix("parakeet") } && fixture.features.contains { $0.name.hasPrefix("whisper") })
        for f in fixture.features {
            let spectrogram = try LogMelSpectrogram(try LogMelSpectrogram.Configuration(preprocess: f.preprocess))
            let out = try spectrogram.features(try Self.floats(f.input))
            #expect(out.frameCount == f.frames && out.validFrameCount == f.validFrames, "\(f.name)")
            guard out.frameCount == f.frames else { continue }
            let d = Self.distance(out.values, try Self.floats(f.expected))
            // float32 DFT by matrix products against the references' FFTs; normalized features are O(1).
            #expect(d.max <= 2e-3 && d.mean <= 5e-5, "\(f.name): max \(d.max), mean \(d.mean)")
        }
    }

    @Test func stereoInputThroughResamplingAndFeatures() throws {
        let fixture = try Fixture.load()
        for p in fixture.pipelines {
            let input = AudioInput(channels: try p.channels.map(Self.floats), sampleRate: p.sampleRate)
            let configuration = try LogMelSpectrogram.Configuration(preprocess: p.preprocess)
            let samples = try input.monoSamples(sampleRate: configuration.sampleRate)
            let out = try LogMelSpectrogram(configuration).features(samples)
            #expect(out.frameCount == p.frames && out.validFrameCount == p.validFrames, "\(p.name)")
            guard out.frameCount == p.frames else { continue }
            let d = Self.distance(out.values, try Self.floats(p.expected))
            #expect(d.max <= 2e-3 && d.mean <= 5e-5, "\(p.name): max \(d.max), mean \(d.mean)")
        }
    }

    @Test func wavFileDecodesToFloatAndMixesDown() throws {
        let fixture = try Fixture.load()
        let url = try Fixture.directory().appendingPathComponent(fixture.wav.file)
        let input = AudioInput(contentsOf: url)
        let decoded = try input.decode()
        let expected = try fixture.wav.channels.map(Self.floats)
        #expect(decoded.sampleRate == fixture.wav.sampleRate)
        #expect(decoded.channels == expected)
        let mono = try input.monoSamples(sampleRate: fixture.wav.sampleRate)
        #expect(mono == AudioInput.mixdown(expected))
    }

    @Test func inputLimitsAreCheckedBeforeDecoding() throws {
        let second = [Float](repeating: 0, count: 16_000)
        #expect(throws: AetherError.self) {
            try AudioInput(mono: second + second, sampleRate: 16_000, maximumDuration: .seconds(1)).monoSamples(sampleRate: 16_000)
        }
        #expect(throws: AetherError.self) { try AudioInput(mono: [], sampleRate: 16_000).monoSamples(sampleRate: 16_000) }
        #expect(throws: AetherError.self) {
            try AudioInput(channels: [[0, 0], [0]], sampleRate: 16_000).monoSamples(sampleRate: 16_000)
        }
        #expect(throws: AetherError.self) { try AudioInput(mono: [.nan], sampleRate: 16_000).monoSamples(sampleRate: 16_000) }
        #expect(throws: AetherError.self) {
            try AudioInput(contentsOf: URL(fileURLWithPath: "/nonexistent/audio.wav")).monoSamples(sampleRate: 16_000)
        }
        #expect(try AudioInput(channels: [[1, 3], [3, 5]], sampleRate: 16_000).monoSamples(sampleRate: 16_000) == [2, 4])
    }

    @Test func configurationDefaultsAndValidation() throws {
        let minimal = try LogMelSpectrogram.Configuration(preprocess: ["nFFT": .int(512), "hop": .int(160), "nMels": .int(80),
                                                                       "clipBuckets": .array([])])
        #expect(minimal.sampleRate == 16_000 && minimal.periodic && minimal.center && minimal.padMode == .reflect)
        #expect(minimal.normalize == .none && minimal.validFrames == .all && minimal.bins == 257)
        for bad: [String: JSONValue] in [
            ["nFFT": .int(512), "hop": .int(160)],
            ["nFFT": .int(512), "hop": .int(0), "nMels": .int(80)],
            ["nFFT": .int(400), "windowLength": .int(512), "hop": .int(160), "nMels": .int(80)],
            ["nFFT": .int(512), "hop": .int(160), "nMels": .int(80), "fMax": .double(9000)],
            ["nFFT": .int(512), "hop": .int(160), "nMels": .int(80), "power": .int(3)],
            ["nFFT": .int(512), "hop": .int(160), "nMels": .int(80), "normalize": .string("perRow")],
        ] {
            #expect(throws: AetherError.self) { try LogMelSpectrogram.Configuration(preprocess: bad) }
        }
        let spectrogram = try LogMelSpectrogram(minimal)
        #expect(spectrogram.frameCount(samples: 16_000) == 101)
        // Reflect padding needs more samples than half the FFT.
        #expect(throws: AetherError.self) { try spectrogram.features([Float](repeating: 0.1, count: 256)) }
        #expect(throws: AetherError.self) { try LogMelSpectrogram(minimal, filterbank: [0, 1]) }
    }

    @Test func melMajorTransposes() throws {
        let features = LogMelFeatures(melCount: 2, frameCount: 3, validFrameCount: 3, values: [1, 2, 3, 4, 5, 6])
        #expect(features.melMajor() == [1, 3, 5, 2, 4, 6])
    }
}
