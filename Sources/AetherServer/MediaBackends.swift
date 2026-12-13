import Aether
import AetherCore
public import AetherEmbeddings
public import AetherHost
public import AetherImage
public import AetherRuntime
public import AetherSpeech
import Foundation

/// The non-chat model families the server runs.
public enum MediaFamily: String, Sendable {
    case embeddings, images, speech

    var description: String {
        switch self {
        case .embeddings: "a text embedding model"
        case .images: "an image generation model"
        case .speech: "a speech model"
        }
    }

    var drivers: Set<DriverID> {
        switch self {
        case .embeddings: [.textEmbedder]
        case .images: [.latentDiffusion, .flux2Klein, .krea2]
        case .speech: [.kokoro]
        }
    }
}

/// What `/v1/audio/speech` reads: text for the phonemizer, or Kokoro phonemes as they are.
public enum SpeechInput: Sendable, Equatable {
    case text(String)
    case phonemes(String)
}

/// Runs embeddings, images and speech for the server. ``HostedMediaBackend`` runs them on catalog models through a
/// `ModelHost`; tests use a scripted one.
public protocol MediaBackend: Sendable {
    /// Checks that `model` is of `family` and can run here now.
    func validate(model: String, family: MediaFamily) async throws
    /// Embeds `texts` as `role`, with the tokens each took.
    func embed(model: String, texts: [String], role: EmbeddingRole, job: GPUJob?) async throws -> [(Embedding, tokens: Int)]
    func generateImage(model: String, request: ImageRequest) async throws -> GeneratedImage
    func speak(model: String, input: SpeechInput, request: SpeechRequest) async throws -> GeneratedAudio
}

/// Embeddings, images and speech on catalog models through the source's ``ModelHost``, each model kept resident
/// between requests and released as the host's policy says.
///
/// Images run every driver the umbrella links (`sd-turbo`, `flux2-klein-4b`, Krea 2). Krea 2 generates through a
/// `ContentFilter`; the server's allows everything, so what is served is the operator's responsibility.
public struct HostedMediaBackend: MediaBackend {
    public let source: ModelSource
    /// Turns text into Kokoro phonemes for `/v1/audio/speech`. Nil: speech takes phoneme input only.
    public let phonemizer: (any SpeechPhonemizer)?

    public init(source: ModelSource, phonemizer: (any SpeechPhonemizer)? = nil) {
        self.source = source
        self.phonemizer = phonemizer
    }

    public func validate(model: String, family: MediaFamily) async throws {
        _ = try await source.install(model, family: family.description, drivers: family.drivers)
    }

    public func embed(model: String, texts: [String], role: EmbeddingRole, job: GPUJob?) async throws -> [(Embedding, tokens: Int)] {
        let bundle = try await source.install(model, family: MediaFamily.embeddings.description, drivers: MediaFamily.embeddings.drivers)
        return try await Registry.embeddings.withModel(
            bundle, as: TextEmbedderDriver.self, options: LoadOptions(device: source.device), host: source.host
        ) { embedder in
            let tokenized = try texts.map { try embedder.tokenize($0, role: role) }
            let embeddings = try await embedder.embed(tokenized, TextEmbeddingRequest(job: job))
            return zip(embeddings, tokenized).map { ($0, tokens: $1.tokenCount) }
        }
    }

    public func generateImage(model: String, request: ImageRequest) async throws -> GeneratedImage {
        try await validate(model: model, family: .images)
        return try await Aether.generateImage(request, model: model, filter: AllowAllFilter(), store: source.store,
                                              host: source.host, device: source.device)
    }

    public func speak(model: String, input: SpeechInput, request: SpeechRequest) async throws -> GeneratedAudio {
        try await validate(model: model, family: .speech)
        let text: String
        let phonemizer: any SpeechPhonemizer
        switch input {
        case .phonemes(let phonemes):
            text = phonemes
            phonemizer = PhonemeSegmenter()
        case .text(let words):
            guard let configured = self.phonemizer else {
                throw APIError.unsupported(
                    "This server has no phonemizer: start it with --phonemizer-command, or send Kokoro phonemes with "
                        + "\"input_format\": \"phonemes\".", param: "input")
            }
            text = words
            phonemizer = configured
        }
        let speech = try await Aether.speak(text, phonemizer: phonemizer, request, model: model, store: source.store,
                                            host: source.host, device: source.device)
        return try GeneratedAudio.concatenating(speech.map(\.audio))
    }
}

/// The server's content filter for Krea 2: it allows every prompt and image.
struct AllowAllFilter: ContentFilter {
    func review(prompt: String) async throws -> ContentVerdict { .allow }
    func review(image: GeneratedImage, prompt: String) async throws -> ContentVerdict { .allow }
}

/// Kokoro phonemes sent as they are, split at spaces into utterances of at most 510 scalars.
public struct PhonemeSegmenter: SpeechPhonemizer {
    public static let maximumScalars = 510

    public init() {}

    public func phonemize(_ text: String, language: KokoroVoice.Language) async throws -> [String] {
        Self.segments(text)
    }

    static func segments(_ text: String) -> [String] {
        var segments: [String] = []
        var current = ""
        for word in text.split(whereSeparator: \.isWhitespace) {
            let joined = current.isEmpty ? String(word) : current + " " + word
            if joined.unicodeScalars.count <= maximumScalars {
                current = joined
                continue
            }
            if !current.isEmpty { segments.append(current) }
            // A single word longer than the limit is cut.
            var rest = Substring(word)
            while rest.unicodeScalars.count > maximumScalars {
                let cut = rest.unicodeScalars.index(rest.unicodeScalars.startIndex, offsetBy: maximumScalars)
                segments.append(String(rest.unicodeScalars[..<cut]))
                rest = Substring(rest.unicodeScalars[cut...])
            }
            current = String(rest)
        }
        if !current.isEmpty { segments.append(current) }
        return segments
    }
}

#if os(macOS)
/// A phonemizer that runs a command (`/bin/sh -c`), such as an espeak-ng or misaki wrapper you install: the text on
/// its standard input, the voice's language in `AETHER_LANGUAGE` (Kokoro's letter: `a`, `b`, …) and `AETHER_BCP47`
/// (`en-US`, …), and one utterance of Kokoro phonemes per line of its standard output (at most 510 scalars each).
public struct CommandPhonemizer: SpeechPhonemizer {
    public let command: String

    public init(command: String) { self.command = command }

    public func phonemize(_ text: String, language: KokoroVoice.Language) async throws -> [String] {
        let command = self.command
        let output: String = try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global().async {
                do {
                    continuation.resume(returning: try Self.run(command, input: text, language: language))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
        return output.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .flatMap { PhonemeSegmenter.segments($0) }
    }

    static func run(_ command: String, input: String, language: KokoroVoice.Language) throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", command]
        var environment = ProcessInfo.processInfo.environment
        environment["AETHER_LANGUAGE"] = language.rawValue
        environment["AETHER_BCP47"] = language.bcp47 ?? ""
        process.environment = environment
        let stdin = Pipe(), stdout = Pipe(), stderr = Pipe()
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
        // Feed stdin on another thread so a command that writes before reading everything can't deadlock.
        let handle = stdin.fileHandleForWriting
        let bytes = Data(input.utf8)
        DispatchQueue.global().async {
            try? handle.write(contentsOf: bytes)
            try? handle.close()
        }
        let output = stdout.fileHandleForReading.readDataToEndOfFile()
        let errors = stderr.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw AetherError.invalidInput(
                "the phonemizer command exited with \(process.terminationStatus): "
                    + String(decoding: errors.prefix(500), as: UTF8.self))
        }
        return String(decoding: output, as: UTF8.self)
    }
}
#endif
