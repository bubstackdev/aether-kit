import AudioToolbox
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

    /// An audio file in any format Core Audio reads (WAV, AIFF, CAF, M4A/AAC, MP3, FLAC, …), decoded to float32 at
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

    /// Decodes with Audio Toolbox's `ExtAudioFile` to interleaved float32 at the file's own rate. (Not `AVAudioFile`:
    /// AVFAudio brings CoreMedia's conformances on `Array` into every module above this one.)
    func read(_ url: URL) throws(AetherError) -> (channels: [[Float]], sampleRate: Int) {
        let name = url.lastPathComponent
        var opened: ExtAudioFileRef?
        guard ExtAudioFileOpenURL(url as CFURL, &opened) == noErr, let file = opened else {
            throw .invalidInput("\(name) is not an audio file this platform reads")
        }
        defer { ExtAudioFileDispose(file) }

        var source = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard ExtAudioFileGetProperty(file, kExtAudioFileProperty_FileDataFormat, &size, &source) == noErr else {
            throw .invalidInput("\(name) has no readable audio format")
        }
        let rate = source.mSampleRate
        guard rate.rounded() == rate, rate >= 1, rate <= Double(AudioResampler.sampleRates.upperBound) else {
            throw .invalidInput("\(name) has a sample rate of \(rate) Hz; whole rates in \(AudioResampler.sampleRates) are supported")
        }
        let channelCount = Int(source.mChannelsPerFrame)
        var length: Int64 = 0
        size = UInt32(MemoryLayout<Int64>.size)
        guard ExtAudioFileGetProperty(file, kExtAudioFileProperty_FileLengthFrames, &size, &length) == noErr else {
            throw .invalidInput("\(name) has no readable length")
        }
        // The length is an estimate for some compressed formats; the read below stops at the real end.
        try check(frames: max(Int(length), 1), channels: channelCount, sampleRate: Int(rate), name: name)

        let bytesPerFrame = UInt32(4 * channelCount)
        var client = AudioStreamBasicDescription(
            mSampleRate: rate, mFormatID: kAudioFormatLinearPCM, mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
            mBytesPerPacket: bytesPerFrame, mFramesPerPacket: 1, mBytesPerFrame: bytesPerFrame,
            mChannelsPerFrame: UInt32(channelCount), mBitsPerChannel: 32, mReserved: 0)
        guard ExtAudioFileSetProperty(
            file, kExtAudioFileProperty_ClientDataFormat, UInt32(MemoryLayout<AudioStreamBasicDescription>.size), &client) == noErr
        else {
            throw .invalidInput("\(name) cannot be decoded to float32")
        }

        let chunk = 32_768
        let limit = Int(length) + chunk
        var interleaved: [Float] = []
        interleaved.reserveCapacity(Int(length) * channelCount)
        var scratch = [Float](repeating: 0, count: chunk * channelCount)
        while true {
            var frames = UInt32(chunk)
            let status = scratch.withUnsafeMutableBytes { raw -> OSStatus in
                var list = AudioBufferList(
                    mNumberBuffers: 1,
                    mBuffers: AudioBuffer(mNumberChannels: UInt32(channelCount), mDataByteSize: UInt32(raw.count), mData: raw.baseAddress))
                return ExtAudioFileRead(file, &frames, &list)
            }
            guard status == noErr else { throw .invalidInput("\(name) could not be decoded (OSStatus \(status))") }
            if frames == 0 { break }
            interleaved.append(contentsOf: scratch[0..<(Int(frames) * channelCount)])
            let decoded = interleaved.count / channelCount
            if decoded > limit {
                try check(frames: decoded, channels: channelCount, sampleRate: Int(rate), name: name)
            }
        }
        let frames = interleaved.count / channelCount
        try check(frames: frames, channels: channelCount, sampleRate: Int(rate), name: name)
        let channels = (0..<channelCount).map { c in (0..<frames).map { interleaved[$0 * channelCount + c] } }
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
