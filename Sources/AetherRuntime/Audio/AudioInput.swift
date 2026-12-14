import AVFoundation
public import Foundation

// The speech-recognition drivers' audio input (DESIGN.md §6.7): what an app hands over, and its decode to mono float32
// at the model's rate. Here, one layer below the task modules, beside `ImageInput`, so any module that takes audio
// (AetherSpeech's transcribers, an audio tower) shares it.

/// Audio for a speech-recognition model: samples already in memory, a ``GeneratedAudio``, or an audio file. Nothing
/// is decoded until ``monoSamples(sampleRate:)``, which reads the file, averages the channels and resamples
/// (``AudioResampler``) to the model's rate.
public struct AudioInput: Sendable {
    enum Source: Sendable {
        case samples(channels: [[Float]], sampleRate: Int)
        case file(URL)
    }

    let source: Source
    /// The longest input this may decode; a longer one is refused before its samples are read. Default: one hour.
    public var maximumDuration: Duration

    /// The default ``maximumDuration``: an hour, some 230 MB of float32 at 16 kHz once decoded and resampled.
    public static let defaultMaximumDuration: Duration = .seconds(3600)

    /// Mono samples at `sampleRate` Hz.
    public init(mono samples: [Float], sampleRate: Int, maximumDuration: Duration = AudioInput.defaultMaximumDuration) {
        source = .samples(channels: [samples], sampleRate: sampleRate)
        self.maximumDuration = maximumDuration
    }

    /// Planar samples, one equal-length array per channel, at `sampleRate` Hz. Channels are averaged.
    public init(channels: [[Float]], sampleRate: Int, maximumDuration: Duration = AudioInput.defaultMaximumDuration) {
        source = .samples(channels: channels, sampleRate: sampleRate)
        self.maximumDuration = maximumDuration
    }

    /// Audio a generative driver produced (Kokoro's speech, say).
    public init(_ audio: GeneratedAudio, maximumDuration: Duration = AudioInput.defaultMaximumDuration) {
        source = .samples(channels: audio.channels, sampleRate: audio.sampleRate)
        self.maximumDuration = maximumDuration
    }

    /// An audio file in any format `AVAudioFile` reads (WAV, AIFF, CAF, M4A/AAC, MP3, FLAC, …), decoded to float32 at
    /// its own rate.
    public init(contentsOf url: URL, maximumDuration: Duration = AudioInput.defaultMaximumDuration) {
        source = .file(url)
        self.maximumDuration = maximumDuration
    }

    /// The input as mono float32 at `sampleRate` Hz: the channels' mean, then ``AudioResampler``.
    public func monoSamples(sampleRate: Int) throws(AetherError) -> [Float] {
        let (channels, rate) = try decode()
        return try AudioResampler.resample(Self.mixdown(channels), from: rate, to: sampleRate)
    }

    /// The planar samples and their rate, checked: 1–8 equal, non-empty channels of finite samples, within
    /// ``maximumDuration``.
    func decode() throws(AetherError) -> (channels: [[Float]], sampleRate: Int) {
        switch source {
        case .samples(let channels, let rate):
            try check(frames: channels.first?.count ?? 0, channels: channels.count, sampleRate: rate, name: "the audio")
            guard channels.allSatisfy({ $0.count == channels[0].count }) else {
                throw .invalidInput("the audio's channels differ in length")
            }
            guard channels.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
                throw .invalidInput("the audio has a non-finite sample")
            }
            return (channels, rate)
        case .file(let url):
            return try read(url)
        }
    }

    func check(frames: Int, channels: Int, sampleRate: Int, name: String) throws(AetherError) {
        guard AudioResampler.sampleRates.contains(sampleRate) else {
            throw .invalidInput("\(name) has a sample rate of \(sampleRate) Hz, outside \(AudioResampler.sampleRates)")
        }
        guard (1...8).contains(channels) else {
            throw .invalidInput("\(name) has \(channels) channels; 1 to 8 are supported")
        }
        guard frames > 0 else { throw .invalidInput("\(name) is empty") }
        let seconds = Double(frames) / Double(sampleRate)
        let limit = Double(maximumDuration.components.seconds) + Double(maximumDuration.components.attoseconds) * 1e-18
        guard seconds <= limit else {
            throw .invalidInput(
                "\(name) is \(Int(seconds.rounded(.up))) s long, more than the \(Int(limit)) s this input may decode (AudioInput.maximumDuration)")
        }
    }

    func read(_ url: URL) throws(AetherError) -> (channels: [[Float]], sampleRate: Int) {
        let name = url.lastPathComponent
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        } catch {
            throw .invalidInput("\(name) is not an audio file this platform reads: \(error.localizedDescription)")
        }
        let format = file.processingFormat
        let rate = format.sampleRate
        guard rate.rounded() == rate, rate >= 1, rate <= Double(AudioResampler.sampleRates.upperBound) else {
            throw .invalidInput("\(name) has a sample rate of \(rate) Hz; whole rates in \(AudioResampler.sampleRates) are supported")
        }
        let frames = Int(file.length), channelCount = Int(format.channelCount)
        try check(frames: frames, channels: channelCount, sampleRate: Int(rate), name: name)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)) else {
            throw .capacity(what: "\(name) samples", needed: Int64(frames) * Int64(channelCount) * 4, available: 0)
        }
        do {
            try file.read(into: buffer)
        } catch {
            throw .invalidInput("\(name) could not be decoded: \(error.localizedDescription)")
        }
        guard let data = buffer.floatChannelData else {
            throw .invalidInput("\(name) did not decode to float32 samples")
        }
        let read = Int(buffer.frameLength)
        guard read > 0 else { throw .invalidInput("\(name) is empty") }
        let channels = (0..<channelCount).map { Array(UnsafeBufferPointer(start: data[$0], count: read)) }
        guard channels.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
            throw .invalidInput("\(name) has a non-finite sample")
        }
        return (channels, Int(rate))
    }

    /// The channels' mean (a single channel is returned as it is).
    static func mixdown(_ channels: [[Float]]) -> [Float] {
        guard channels.count > 1 else { return channels[0] }
        let count = Float(channels.count)
        return (0..<channels[0].count).map { i in
            var sum: Float = 0
            for channel in channels { sum += channel[i] }
            return sum / count
        }
    }
}
