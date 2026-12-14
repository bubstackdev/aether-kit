import AetherCore
import AetherEmbeddings
import AetherHost
import AetherImage
import AetherRuntime
import AetherServer
import AetherSpeech
import Foundation
import Synchronization
import Testing

/// A media backend with fixed outputs that records its requests.
final class ScriptedMedia: MediaBackend {
    let images = Mutex<[ImageRequest]>([])
    let speech = Mutex<[(SpeechInput, SpeechRequest)]>([])
    let embedded = Mutex<[(texts: [String], role: EmbeddingRole, job: GPUJob?)]>([])

    func validate(model: String, family: MediaFamily) async throws {
        let known: [MediaFamily: String] = [.embeddings: "embeddinggemma-300m", .images: "sd-turbo", .speech: "kokoro-82m"]
        guard known[family] == model else { throw APIError.invalidRequest("'\(model)' is not that kind of model.", param: "model") }
    }

    func embed(model: String, texts: [String], role: EmbeddingRole, job: GPUJob?) async throws -> [(Embedding, tokens: Int)] {
        try await validate(model: model, family: .embeddings)
        embedded.withLock { $0.append((texts, role, job)) }
        return texts.enumerated().map { (Embedding([0.6, 0.8, 0, 0]), tokens: $0.offset + 3) }
    }

    func generateImage(model: String, request: ImageRequest) async throws -> GeneratedImage {
        images.withLock { $0.append(request) }
        return try GeneratedImage(width: 2, height: 1, planarRGB: [0, 1, 0, 1, 0, 1])
    }

    func speak(model: String, input: SpeechInput, request: SpeechRequest) async throws -> GeneratedAudio {
        speech.withLock { $0.append((input, request)) }
        return try GeneratedAudio(channels: [[0, 0.5, -1]], sampleRate: 24000)
    }
}

@Suite("Media routes")
struct MediaRoutesTests {
    let media = ScriptedMedia()
    var router: OpenAIRouter { OpenAIRouter(chat: ScriptedBackend([]), media: media, directory: FixedDirectory()) }

    @Test func embeddingsInOpenAIShape() async throws {
        let response = await router.handle(post("/v1/embeddings", Data(
            #"{"model":"embeddinggemma-300m","input":["a","b"],"input_type":"query","dimensions":2}"#.utf8),
            headers: ["X-Aether-Priority": "low"]))
        #expect(response.status == 200)
        let body = try await json(response)
        #expect(body["object"] == .string("list"))
        #expect(body["model"] == .string("embeddinggemma-300m"))
        let data = try #require(body["data"]?.array)
        #expect(data.count == 2)
        #expect(data[1]["index"] == .int(1) && data[1]["object"] == .string("embedding"))
        // Truncated to two dimensions and renormalized: (0.6, 0.8) is already unit length.
        let vector = try #require(data[0]["embedding"]?.array?.compactMap { $0.number })
        #expect(vector.count == 2 && abs(vector[0] - 0.6) < 1e-6 && abs(vector[1] - 0.8) < 1e-6)
        #expect(body["usage"]?["prompt_tokens"] == .int(7))
        let call = try #require(media.embedded.withLock { $0.last })
        #expect(call.texts == ["a", "b"] && call.role == .query && call.job?.priority == .low)
    }

    @Test func embeddingsAsBase64() async throws {
        let response = await router.handle(post("/v1/embeddings", Data(
            #"{"model":"embeddinggemma-300m","input":"a","encoding_format":"base64"}"#.utf8)))
        let encoded = try #require(try await json(response)["data"]?.array?.first?["embedding"]?.string)
        let data = try #require(Data(base64Encoded: encoded))
        let floats = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        #expect(floats == [0.6, 0.8, 0, 0])
        #expect(media.embedded.withLock { $0.last?.role } == .document)
    }

    @Test func imagesAsBase64PNG() async throws {
        let response = await router.handle(post("/v1/images/generations", Data(
            #"{"model":"sd-turbo","prompt":"a lighthouse","n":2,"size":"512x384","seed":7,"steps":2}"#.utf8)))
        #expect(response.status == 200)
        let data = try #require(try await json(response)["data"]?.array)
        #expect(data.count == 2)
        let png = try #require(data[0]["b64_json"]?.string.flatMap { Data(base64Encoded: $0) })
        #expect(png.starts(with: [0x89, 0x50, 0x4E, 0x47]))
        let requests = media.images.withLock { $0 }
        #expect(requests.map(\.seed) == [7, 8])
        #expect(requests.allSatisfy { $0.prompt == "a lighthouse" && $0.width == 512 && $0.height == 384 && $0.steps == 2 })
    }

    @Test func speechAsWAVOrPCM() async throws {
        let wav = await router.handle(post("/v1/audio/speech", Data(
            #"{"model":"kokoro-82m","input":"Hello.","voice":"alloy","speed":1.25}"#.utf8)))
        #expect(wav.status == 200)
        #expect(wav.headers.contains { $0 == ("Content-Type", "audio/wav") })
        #expect(try await body(wav).starts(with: Data("RIFF".utf8)))
        let (input, request) = try #require(media.speech.withLock { $0.last })
        #expect(input == .text("Hello."))
        #expect(request.voice == .afHeart && request.speed == 1.25)

        let pcm = await router.handle(post("/v1/audio/speech", Data(
            #"{"model":"kokoro-82m","input":"həlˈoʊ","input_format":"phonemes","voice":"bf_emma","response_format":"pcm"}"#.utf8)))
        #expect(pcm.status == 200)
        #expect(try await body(pcm) == Data([0x00, 0x00, 0x00, 0x40, 0x01, 0x80]))
        let (phonemes, british) = try #require(media.speech.withLock { $0.last })
        #expect(phonemes == .phonemes("həlˈoʊ"))
        #expect(british.voice.identifier == "bf_emma")
    }

    @Test func mediaRefusals() async throws {
        let cases: [(String, String, String?)] = [
            ("/v1/embeddings", #"{"model":"embeddinggemma-300m","input":[1,2]}"#, "input"),
            ("/v1/embeddings", #"{"model":"embeddinggemma-300m","input":"a","dimensions":9}"#, "dimensions"),
            ("/v1/embeddings", #"{"model":"sd-turbo","input":"a"}"#, "model"),
            ("/v1/images/generations", #"{"model":"sd-turbo","prompt":"x","response_format":"url"}"#, "response_format"),
            ("/v1/images/generations", #"{"model":"sd-turbo","prompt":"x","size":"big"}"#, "size"),
            ("/v1/images/generations", #"{"model":"sd-turbo","prompt":"x","n":5}"#, "n"),
            ("/v1/images/generations", #"{"model":"kokoro-82m","prompt":"x"}"#, "model"),
            ("/v1/audio/speech", #"{"model":"kokoro-82m","input":"x","response_format":"mp3"}"#, "response_format"),
            ("/v1/audio/speech", #"{"model":"kokoro-82m","input":"x","voice":"zz_nobody"}"#, "voice"),
            ("/v1/audio/speech", #"{"model":"kokoro-82m","input":"x","speed":9}"#, "speed"),
        ]
        for (path, request, param) in cases {
            let response = await router.handle(post(path, Data(request.utf8)))
            #expect(response.status == 400, "\(request)")
            #expect(try await json(response)["error"]?["param"]?.string == param, "\(request)")
        }
        // Without a media backend the routes don't exist.
        let bare = OpenAIRouter(chat: ScriptedBackend([]), directory: FixedDirectory())
        #expect(await bare.handle(post("/v1/embeddings", Data(#"{"model":"m","input":"a"}"#.utf8))).status == 404)
    }

    @Test func gatedDownloadsAreTheOperatorsToFix() {
        let error = APIError.from(AetherError.download(file: ".aether/aether.json", reason: .http(status: 401)))
        #expect(error.status == 403 && error.code == "model_gated" && error.message.contains("--hf-token"))
        #expect(APIError.from(AetherError.download(file: "x", reason: .http(status: 500))).status == 500)
    }

    @Test func phonemesSplitIntoUtterancesOfAtMost510Scalars() async throws {
        let word = String(repeating: "ə", count: 300)
        let segments = try await PhonemeSegmenter().phonemize([word, word, String(repeating: "a", count: 1200)].joined(separator: " "),
                                                             language: .americanEnglish)
        #expect(segments.allSatisfy { $0.unicodeScalars.count <= 510 })
        #expect(segments.joined().unicodeScalars.count == 1800)
        #expect(segments.first == word)
    }
}

extension JSONValue {
    var number: Double? {
        switch self {
        case .int(let i): Double(i)
        case .double(let d): d
        default: nil
        }
    }
}
