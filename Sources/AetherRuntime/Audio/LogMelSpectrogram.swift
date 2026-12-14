import Accelerate
public import AetherCore
import Foundation

/// Log-mel features for the speech-recognition drivers (MANIFEST.md §2.5, `preprocess.audio`): one configurable
/// pipeline that reproduces the references' feature extractors on the CPU.
///
/// The steps, in order, each set by ``Configuration``:
/// 1. optional pre-emphasis, `y[0] = x[0]`, `y[t] = x[t] − α·x[t−1]` (NeMo, Parakeet);
/// 2. a short-time Fourier transform as `torch.stft` computes it: centred frames (the signal padded by `nFFT / 2` on
///    each side, `reflect` or `constant`), a Hann window of `windowLength` (periodic or symmetric) zero-padded to the
///    middle of `nFFT`, `1 + (padded − nFFT) / hop` frames, `nFFT / 2 + 1` bins;
/// 3. the magnitude (`power` 1) or power (`power` 2) spectrum, through a triangular mel filterbank (librosa's and
///    Transformers' `mel_filter_bank`: `slaney` or `htk` scale, `slaney` area normalization or none), or the
///    bundle's own filterbank table;
/// 4. a logarithm (`ln` or `log10`), guarded by adding ε (NeMo) or clamping to ε (Whisper);
/// 5. optionally dropping the last frame (Whisper), clamping to `max − dynamicRange` (Whisper's 8), then
///    `(x + offset) · scale` (Whisper's `(x + 4) / 4`);
/// 6. optional per-feature normalization over the valid frames (NeMo: mean, unbiased standard deviation + 1e-5), and
///    zeros in frames past the valid count.
///
/// `Forge/audio/fixtures_preprocess.py` records Transformers' `ParakeetFeatureExtractor` and
/// `WhisperFeatureExtractor` outputs for the hermetic suite.
public struct LogMelSpectrogram: Sendable {
    /// The `preprocess.audio` block. Absent keys take the defaults below; unknown keys are ignored.
    public struct Configuration: Sendable, Hashable, Codable {
        public enum PadMode: String, Sendable, Hashable, Codable { case reflect, constant }
        public enum MelScale: String, Sendable, Hashable, Codable { case slaney, htk }
        public enum MelNorm: String, Sendable, Hashable, Codable { case slaney, none }
        public enum Logarithm: String, Sendable, Hashable, Codable { case ln, log10 }
        public enum LogGuard: String, Sendable, Hashable, Codable {
            /// `log(x + ε)`.
            case add
            /// `log(max(x, ε))`.
            case clamp
        }
        public enum Normalize: String, Sendable, Hashable, Codable {
            case none
            /// Each mel channel to zero mean and unit (unbiased) standard deviation over the valid frames.
            case perFeature
        }
        public enum ValidFrames: String, Sendable, Hashable, Codable {
            /// Every frame is valid.
            case all
            /// `samples / hop` frames are valid (NeMo's length; one fewer than the centred frame count).
            case samplesOverHop
        }

        /// The rate the model takes; input at any other rate is resampled first (``AudioInput``).
        public var sampleRate: Int
        public var nFFT: Int
        /// The window's length, at most `nFFT` (absent: `nFFT`).
        public var windowLength: Int?
        public var hop: Int
        /// A periodic Hann window (`torch.hann_window`'s default) or a symmetric one (`periodic=False`).
        public var periodic: Bool
        public var center: Bool
        public var padMode: PadMode
        public var preemphasis: Float?
        public var nMels: Int
        public var fMin: Double
        /// Absent: `sampleRate / 2`.
        public var fMax: Double?
        public var melScale: MelScale
        public var melNorm: MelNorm
        /// 1: magnitude, 2: power.
        public var power: Int
        public var log: Logarithm
        public var logGuard: LogGuard
        public var logEpsilon: Double
        public var dropLastFrame: Bool
        public var dynamicRange: Double?
        public var offset: Double
        public var scale: Double
        public var normalize: Normalize
        public var normalizeEpsilon: Double
        public var validFrames: ValidFrames

        public init(
            sampleRate: Int = 16_000, nFFT: Int, windowLength: Int? = nil, hop: Int, periodic: Bool = true,
            center: Bool = true, padMode: PadMode = .reflect, preemphasis: Float? = nil, nMels: Int, fMin: Double = 0,
            fMax: Double? = nil, melScale: MelScale = .slaney, melNorm: MelNorm = .slaney, power: Int = 2,
            log: Logarithm = .ln, logGuard: LogGuard = .add, logEpsilon: Double = 0x1p-24, dropLastFrame: Bool = false,
            dynamicRange: Double? = nil, offset: Double = 0, scale: Double = 1, normalize: Normalize = .none,
            normalizeEpsilon: Double = 1e-5, validFrames: ValidFrames = .all
        ) {
            self.sampleRate = sampleRate
            self.nFFT = nFFT
            self.windowLength = windowLength
            self.hop = hop
            self.periodic = periodic
            self.center = center
            self.padMode = padMode
            self.preemphasis = preemphasis
            self.nMels = nMels
            self.fMin = fMin
            self.fMax = fMax
            self.melScale = melScale
            self.melNorm = melNorm
            self.power = power
            self.log = log
            self.logGuard = logGuard
            self.logEpsilon = logEpsilon
            self.dropLastFrame = dropLastFrame
            self.dynamicRange = dynamicRange
            self.offset = offset
            self.scale = scale
            self.normalize = normalize
            self.normalizeEpsilon = normalizeEpsilon
            self.validFrames = validFrames
        }

        enum CodingKeys: String, CodingKey {
            case sampleRate, nFFT, windowLength, hop, periodic, center, padMode, preemphasis, nMels, fMin, fMax, melScale
            case melNorm, power, log, logGuard, logEpsilon, dropLastFrame, dynamicRange, offset, scale, normalize
            case normalizeEpsilon, validFrames
        }

        public init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.init(
                sampleRate: try c.decodeIfPresent(Int.self, forKey: .sampleRate) ?? 16_000,
                nFFT: try c.decode(Int.self, forKey: .nFFT),
                windowLength: try c.decodeIfPresent(Int.self, forKey: .windowLength),
                hop: try c.decode(Int.self, forKey: .hop),
                periodic: try c.decodeIfPresent(Bool.self, forKey: .periodic) ?? true,
                center: try c.decodeIfPresent(Bool.self, forKey: .center) ?? true,
                padMode: try c.decodeIfPresent(PadMode.self, forKey: .padMode) ?? .reflect,
                preemphasis: try c.decodeIfPresent(Float.self, forKey: .preemphasis),
                nMels: try c.decode(Int.self, forKey: .nMels),
                fMin: try c.decodeIfPresent(Double.self, forKey: .fMin) ?? 0,
                fMax: try c.decodeIfPresent(Double.self, forKey: .fMax),
                melScale: try c.decodeIfPresent(MelScale.self, forKey: .melScale) ?? .slaney,
                melNorm: try c.decodeIfPresent(MelNorm.self, forKey: .melNorm) ?? .slaney,
                power: try c.decodeIfPresent(Int.self, forKey: .power) ?? 2,
                log: try c.decodeIfPresent(Logarithm.self, forKey: .log) ?? .ln,
                logGuard: try c.decodeIfPresent(LogGuard.self, forKey: .logGuard) ?? .add,
                logEpsilon: try c.decodeIfPresent(Double.self, forKey: .logEpsilon) ?? 0x1p-24,
                dropLastFrame: try c.decodeIfPresent(Bool.self, forKey: .dropLastFrame) ?? false,
                dynamicRange: try c.decodeIfPresent(Double.self, forKey: .dynamicRange),
                offset: try c.decodeIfPresent(Double.self, forKey: .offset) ?? 0,
                scale: try c.decodeIfPresent(Double.self, forKey: .scale) ?? 1,
                normalize: try c.decodeIfPresent(Normalize.self, forKey: .normalize) ?? .none,
                normalizeEpsilon: try c.decodeIfPresent(Double.self, forKey: .normalizeEpsilon) ?? 1e-5,
                validFrames: try c.decodeIfPresent(ValidFrames.self, forKey: .validFrames) ?? .all)
        }

        /// Reads a manifest's `preprocess.audio` block.
        public init(preprocess audio: [String: JSONValue]) throws(AetherError) {
            do {
                let data = try JSONEncoder().encode(audio)
                self = try JSONDecoder().decode(Self.self, from: data)
            } catch {
                throw .manifestInvalid(field: "preprocess.audio", reason: "not a log-mel configuration: \(error)")
            }
            try validate()
        }

        /// Bins per frame.
        public var bins: Int { nFFT / 2 + 1 }

        public func validate() throws(AetherError) {
            func require(_ ok: Bool, _ field: String, _ reason: String) throws(AetherError) {
                if !ok { throw .manifestInvalid(field: "preprocess.audio.\(field)", reason: reason) }
            }
            try require(AudioResampler.sampleRates.contains(sampleRate), "sampleRate", "must be in \(AudioResampler.sampleRates)")
            try require((2...16_384).contains(nFFT), "nFFT", "must be in 2...16384")
            try require((1...nFFT).contains(windowLength ?? nFFT), "windowLength", "must be in 1...nFFT")
            try require(hop >= 1, "hop", "must be positive")
            try require(preemphasis.map { $0.isFinite && (0..<1).contains($0) } ?? true, "preemphasis", "must be in 0..<1")
            try require((1...1024).contains(nMels), "nMels", "must be in 1...1024")
            let nyquist = Double(sampleRate) / 2
            try require(fMin.isFinite && fMin >= 0 && fMin < (fMax ?? nyquist), "fMin", "must be in 0..<fMax")
            try require((fMax ?? nyquist) <= nyquist, "fMax", "must be at most sampleRate / 2")
            try require(power == 1 || power == 2, "power", "must be 1 or 2")
            try require(logEpsilon.isFinite && logEpsilon > 0, "logEpsilon", "must be positive")
            try require(dynamicRange.map { $0.isFinite && $0 > 0 } ?? true, "dynamicRange", "must be positive")
            try require(offset.isFinite && scale.isFinite && scale != 0, "scale", "offset and scale must be finite, scale non-zero")
            try require(normalizeEpsilon.isFinite && normalizeEpsilon >= 0, "normalizeEpsilon", "must be non-negative")
        }
    }

    public let configuration: Configuration
    /// Row-major `[nMels, nFFT / 2 + 1]`.
    public let filterbank: [Float]
    /// The window, zero-padded to `nFFT`.
    let window: [Float]
    /// The DFT basis, row-major `[nFFT, bins]`: `cos(2πkn / N)` and `−sin(2πkn / N)`.
    let cosine: [Float], sine: [Float]
    /// The filterbank transposed, `[bins, nMels]`.
    let filterbankColumns: [Float]

    /// The pipeline for `configuration`; `filterbank` (row-major `[nMels, nFFT / 2 + 1]`, a bundle's table) replaces the
    /// computed one.
    public init(_ configuration: Configuration, filterbank: [Float]? = nil) throws(AetherError) {
        try configuration.validate()
        let bins = configuration.bins, mels = configuration.nMels, n = configuration.nFFT
        if let filterbank {
            guard filterbank.count == mels * bins, filterbank.allSatisfy(\.isFinite) else {
                throw .manifestInvalid(field: "preprocess.audio.filterbank", reason: "must hold finite float32 [\(mels), \(bins)]")
            }
            self.filterbank = filterbank
        } else {
            self.filterbank = Self.melFilterbank(configuration)
        }
        self.configuration = configuration
        window = Self.window(configuration)
        var cosine = [Float](repeating: 0, count: n * bins), sine = cosine
        for t in 0..<n {
            for k in 0..<bins {
                // The angle reduced exactly in integers first, so large `k·t` keep their precision.
                let angle = 2 * Double.pi * Double((k * t) % n) / Double(n)
                cosine[t * bins + k] = Float(Foundation.cos(angle))
                sine[t * bins + k] = Float(-Foundation.sin(angle))
            }
        }
        self.cosine = cosine
        self.sine = sine
        var columns = [Float](repeating: 0, count: bins * mels)
        for m in 0..<mels { for k in 0..<bins { columns[k * mels + m] = self.filterbank[m * bins + k] } }
        filterbankColumns = columns
    }

    /// The centred frame count for `samples` (before any dropped last frame).
    public func frameCount(samples: Int) -> Int {
        let c = configuration
        let padded = c.center ? samples + 2 * (c.nFFT / 2) : samples
        return padded < c.nFFT ? 0 : 1 + (padded - c.nFFT) / c.hop
    }

    /// Features for mono `samples` at the configuration's sample rate.
    public func features(_ samples: [Float]) throws(AetherError) -> LogMelFeatures {
        let c = configuration
        guard samples.allSatisfy(\.isFinite) else { throw .invalidInput("the audio has a non-finite sample") }
        if c.center, c.padMode == .reflect, samples.count <= c.nFFT / 2 {
            throw .invalidInput("reflect padding needs more than \(c.nFFT / 2) samples, not \(samples.count)")
        }
        let computed = frameCount(samples: samples.count)
        let frames = c.dropLastFrame ? computed - 1 : computed
        guard frames >= 1 else {
            throw .invalidInput("\(samples.count) samples make no \(c.nFFT)-point frame")
        }
        let valid = switch c.validFrames {
        case .all: frames
        case .samplesOverHop: min(frames, samples.count / c.hop)
        }
        if c.normalize == .perFeature, valid < 2 {
            throw .invalidInput("per-feature normalization needs at least 2 valid frames; \(samples.count) samples give \(valid)")
        }

        let signal = padded(preemphasized(samples))
        let mels = c.nMels, bins = c.bins, n = c.nFFT
        var values = [Float](repeating: 0, count: frames * mels)
        // Blocks of frames bound the scratch (a block's frames, real and imaginary parts: 3 × 2048 × nFFT floats).
        let block = 2048
        var start = 0
        while start < frames {
            let rows = min(block, frames - start)
            var framed = [Float](repeating: 0, count: rows * n)
            signal.withUnsafeBufferPointer { s in
                for r in 0..<rows {
                    let origin = (start + r) * c.hop
                    for t in 0..<n { framed[r * n + t] = s[origin + t] * window[t] }
                }
            }
            var real = [Float](repeating: 0, count: rows * bins), imaginary = real
            vDSP_mmul(framed, 1, cosine, 1, &real, 1, vDSP_Length(rows), vDSP_Length(bins), vDSP_Length(n))
            vDSP_mmul(framed, 1, sine, 1, &imaginary, 1, vDSP_Length(rows), vDSP_Length(bins), vDSP_Length(n))
            var spectrum = [Float](repeating: 0, count: rows * bins)
            for i in spectrum.indices {
                let p = real[i] * real[i] + imaginary[i] * imaginary[i]
                spectrum[i] = c.power == 2 ? p : p.squareRoot()
            }
            var mel = [Float](repeating: 0, count: rows * mels)
            vDSP_mmul(spectrum, 1, filterbankColumns, 1, &mel, 1, vDSP_Length(rows), vDSP_Length(mels), vDSP_Length(bins))
            let epsilon = Float(c.logEpsilon)
            for i in mel.indices {
                let x = c.logGuard == .add ? mel[i] + epsilon : max(mel[i], epsilon)
                mel[i] = c.log == .ln ? Foundation.log(x) : Foundation.log10(x)
            }
            values.replaceSubrange((start * mels)..<((start + rows) * mels), with: mel)
            start += rows
        }

        if let range = c.dynamicRange, let top = values.max() {
            let floor = top - Float(range)
            for i in values.indices { values[i] = max(values[i], floor) }
        }
        if c.offset != 0 || c.scale != 1 {
            let offset = Float(c.offset), scale = Float(c.scale)
            for i in values.indices { values[i] = (values[i] + offset) * scale }
        }
        if c.normalize == .perFeature {
            for m in 0..<mels {
                var sum = 0.0
                for t in 0..<valid { sum += Double(values[t * mels + m]) }
                let mean = sum / Double(valid)
                var squares = 0.0
                for t in 0..<valid { let d = Double(values[t * mels + m]) - mean; squares += d * d }
                let deviation = (squares / Double(valid - 1)).squareRoot() + c.normalizeEpsilon
                for t in 0..<valid { values[t * mels + m] = Float((Double(values[t * mels + m]) - mean) / deviation) }
            }
        }
        if valid < frames {
            for i in (valid * mels)..<(frames * mels) { values[i] = 0 }
        }
        return LogMelFeatures(melCount: mels, frameCount: frames, validFrameCount: valid, values: values)
    }

    // MARK: - Steps

    func preemphasized(_ x: [Float]) -> [Float] {
        guard let alpha = configuration.preemphasis, alpha != 0, x.count > 1 else { return x }
        var y = x
        for t in 1..<x.count { y[t] = x[t] - alpha * x[t - 1] }
        return y
    }

    func padded(_ x: [Float]) -> [Float] {
        let c = configuration
        guard c.center else { return x }
        let pad = c.nFFT / 2
        switch c.padMode {
        case .constant:
            return [Float](repeating: 0, count: pad) + x + [Float](repeating: 0, count: pad)
        case .reflect:
            // torch's reflect: the edge sample is not repeated.
            let head = (1...pad).reversed().map { x[$0] }
            let tail = (1...pad).map { x[x.count - 1 - $0] }
            return head + x + tail
        }
    }

    static func window(_ c: Configuration) -> [Float] {
        let length = c.windowLength ?? c.nFFT
        let denominator = Double(c.periodic ? length : max(length - 1, 1))
        var window = [Float](repeating: 0, count: c.nFFT)
        let left = (c.nFFT - length) / 2
        for i in 0..<length {
            window[left + i] = length == 1 ? 1 : Float(0.5 - 0.5 * Foundation.cos(2 * Double.pi * Double(i) / denominator))
        }
        return window
    }

    /// librosa's `filters.mel` (and Transformers' `mel_filter_bank`): `nMels + 2` points evenly spaced on the mel
    /// scale between `fMin` and `fMax`, a triangle on each consecutive three over the `bins` FFT frequencies, area
    /// normalized when `melNorm` is `slaney`. Computed in Double.
    static func melFilterbank(_ c: Configuration) -> [Float] {
        let bins = c.bins, mels = c.nMels
        let fMax = c.fMax ?? Double(c.sampleRate) / 2
        let low = hertzToMel(c.fMin, c.melScale), high = hertzToMel(fMax, c.melScale)
        let points = (0..<(mels + 2)).map { melToHertz(low + (high - low) * Double($0) / Double(mels + 1), c.melScale) }
        let frequencies = (0..<bins).map { Double($0) * Double(c.sampleRate) / Double(c.nFFT) }
        var bank = [Float](repeating: 0, count: mels * bins)
        for m in 0..<mels {
            let lowerWidth = points[m + 1] - points[m], upperWidth = points[m + 2] - points[m + 1]
            let norm = c.melNorm == .slaney ? 2 / (points[m + 2] - points[m]) : 1
            for k in 0..<bins {
                let rising = (frequencies[k] - points[m]) / lowerWidth
                let falling = (points[m + 2] - frequencies[k]) / upperWidth
                bank[m * bins + k] = Float(max(0, min(rising, falling)) * norm)
            }
        }
        return bank
    }

    static func hertzToMel(_ f: Double, _ scale: Configuration.MelScale) -> Double {
        switch scale {
        case .htk:
            return 2595 * Foundation.log10(1 + f / 700)
        case .slaney:
            let linear = f / (200.0 / 3)
            return f >= 1000 ? 15 + Foundation.log(f / 1000) / (Foundation.log(6.4) / 27) : linear
        }
    }

    static func melToHertz(_ m: Double, _ scale: Configuration.MelScale) -> Double {
        switch scale {
        case .htk:
            return 700 * (Foundation.pow(10, m / 2595) - 1)
        case .slaney:
            return m >= 15 ? 1000 * Foundation.exp((Foundation.log(6.4) / 27) * (m - 15)) : (200.0 / 3) * m
        }
    }
}

/// One utterance's log-mel features.
public struct LogMelFeatures: Sendable, Hashable {
    public let melCount: Int
    public let frameCount: Int
    /// Frames past this are padding (zeros): the encoder's length.
    public let validFrameCount: Int
    /// Frame-major `[frameCount, melCount]` (NeMo and Parakeet's layout).
    public let values: [Float]

    /// Mel-major `[melCount, frameCount]` (Whisper's layout).
    public func melMajor() -> [Float] {
        var out = [Float](repeating: 0, count: values.count)
        for t in 0..<frameCount { for m in 0..<melCount { out[m * frameCount + t] = values[t * melCount + m] } }
        return out
    }
}
