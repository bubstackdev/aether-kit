import AetherCore
import AetherEmbeddings
import AetherHost
import AetherImage
import AetherSpeech
import Foundation

/// Reads a JSON object body.
func jsonObject(_ body: Data) throws(APIError) -> [String: JSONValue] {
    let value: JSONValue
    do { value = try JSONDecoder().decode(JSONValue.self, from: body) } catch {
        throw .invalidRequest("The body is not valid JSON.")
    }
    guard case .object(let object) = value else { throw .invalidRequest("The body must be a JSON object.") }
    return object
}

func requiredModel(_ body: [String: JSONValue]) throws(APIError) -> String {
    guard let model = body["model"]?.string, !model.isEmpty else {
        throw .invalidRequest("You must provide a model parameter.", param: "model")
    }
    return model
}

func gpuJob(_ header: String?) throws(APIError) -> GPUJob? {
    guard let header else { return nil }
    guard let level = ChatCompletionRequest.priority(header) else {
        throw .invalidRequest("X-Aether-Priority must be low, medium or high.", param: "X-Aether-Priority")
    }
    return GPUJob(priority: level)
}

/// A `POST /v1/embeddings` body. `input` is a string or an array of strings (token arrays are refused);
/// `encoding_format` is `float` (default) or `base64`; `dimensions` truncates (Matryoshka) and renormalizes. The
/// extension `input_type` is `document` (default) or `query`, the role retrieval models embed asymmetrically.
struct EmbeddingsRequest {
    var model: String
    var texts: [String]
    var role: EmbeddingRole
    var base64: Bool
    var dimensions: Int?
    var job: GPUJob?

    init(body data: Data, priority: String?) throws(APIError) {
        let body = try jsonObject(data)
        model = try requiredModel(body)
        guard let input = body["input"] else { throw .invalidRequest("input is required.", param: "input") }
        if let one = input.string {
            texts = [one]
        } else if let many = input.array, !many.isEmpty, many.allSatisfy({ $0.string != nil }) {
            texts = many.compactMap(\.string)
        } else {
            throw .invalidRequest("input must be a string or a non-empty array of strings.", param: "input")
        }
        guard texts.count <= 2048 else { throw .invalidRequest("input holds at most 2048 texts.", param: "input") }
        switch body["encoding_format"]?.string ?? "float" {
        case "float": base64 = false
        case "base64": base64 = true
        default: throw .invalidRequest("encoding_format must be float or base64.", param: "encoding_format")
        }
        if let value = body["dimensions"], !value.isNull {
            guard let n = value.int, n > 0 else { throw .invalidRequest("dimensions must be a positive integer.", param: "dimensions") }
            dimensions = n
        }
        switch body["input_type"]?.string ?? "document" {
        case "document": role = .document
        case "query": role = .query
        default: throw .invalidRequest("input_type must be document or query.", param: "input_type")
        }
        job = try gpuJob(priority)
    }
}

/// A `POST /v1/images/generations` body: `prompt`, `n` (1–4; image i uses seed + i), `size` (`WxH`, or `auto` for the
/// model's default), `response_format` `b64_json` (the only one: the server keeps no files to link to). Extensions:
/// `seed` (default 0) and `steps` (default: the model's).
struct ImageGenerationRequest {
    var model: String
    var requests: [ImageRequest]

    init(body data: Data, priority: String?) throws(APIError) {
        let body = try jsonObject(data)
        model = try requiredModel(body)
        guard let prompt = body["prompt"]?.string, !prompt.isEmpty else {
            throw .invalidRequest("prompt is required.", param: "prompt")
        }
        var n = 1
        if let value = body["n"], !value.isNull {
            guard let count = value.int, (1...4).contains(count) else { throw .invalidRequest("n must be from 1 to 4.", param: "n") }
            n = count
        }
        var width: Int?, height: Int?
        if let size = body["size"]?.string, size != "auto" {
            let sides = size.lowercased().split(separator: "x").compactMap { Int($0) }
            guard sides.count == 2, sides.allSatisfy({ $0 > 0 }) else {
                throw .invalidRequest("size must be WIDTHxHEIGHT or auto.", param: "size")
            }
            width = sides[0]
            height = sides[1]
        }
        if let format = body["response_format"]?.string, format != "b64_json" {
            throw .unsupported("Only response_format b64_json is supported.", param: "response_format")
        }
        var seed: UInt64 = 0
        if let value = body["seed"], !value.isNull {
            guard let s = value.int else { throw .invalidRequest("seed must be an integer.", param: "seed") }
            seed = UInt64(bitPattern: Int64(s))
        }
        var steps: Int?
        if let value = body["steps"], !value.isNull {
            guard let s = value.int, s > 0 else { throw .invalidRequest("steps must be a positive integer.", param: "steps") }
            steps = s
        }
        let job = try gpuJob(priority)
        requests = (0..<n).map {
            ImageRequest(prompt: prompt, seed: seed &+ UInt64($0), steps: steps, width: width, height: height, job: job)
        }
    }
}

/// A `POST /v1/audio/speech` body: `input`, `voice` (a Kokoro voice such as `af_heart`; OpenAI's voice names map to
/// `af_heart`), `speed` (0.25–4), `response_format` `wav` (default) or `pcm` (16-bit little-endian mono at the model's
/// rate, 24 kHz for Kokoro). Extension: `input_format` `text` (default, through the server's phonemizer) or
/// `phonemes` (Kokoro phonemes as they are).
struct SpeechGenerationRequest {
    var model: String
    var input: SpeechInput
    var request: SpeechRequest
    var pcm: Bool

    static let openAIVoices: Set<String> = [
        "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage", "shimmer", "verse",
    ]

    init(body data: Data, priority: String?) throws(APIError) {
        let body = try jsonObject(data)
        model = try requiredModel(body)
        guard let text = body["input"]?.string, !text.isEmpty else { throw .invalidRequest("input is required.", param: "input") }
        switch body["input_format"]?.string ?? "text" {
        case "text": input = .text(text)
        case "phonemes": input = .phonemes(text)
        default: throw .invalidRequest("input_format must be text or phonemes.", param: "input_format")
        }
        var request = SpeechRequest(job: try gpuJob(priority))
        if let name = body["voice"]?.string ?? body["voice"]?["id"]?.string, !Self.openAIVoices.contains(name) {
            do { request.voice = try KokoroVoice(name) } catch {
                throw .invalidRequest("Unknown voice '\(name)': use a Kokoro voice such as af_heart.", param: "voice")
            }
        }
        if let value = body["speed"], !value.isNull {
            guard let speed = value.number, SpeechRequest.speedRange.contains(Float(speed)) else {
                throw .invalidRequest("speed must be from 0.25 to 4.", param: "speed")
            }
            request.speed = Float(speed)
        }
        self.request = request
        switch body["response_format"]?.string ?? "wav" {
        case "wav": pcm = false
        case "pcm": pcm = true
        default: throw .unsupported("response_format must be wav or pcm.", param: "response_format")
        }
    }
}

/// Samples as 16-bit little-endian PCM.
func pcm16(_ samples: [Float]) -> Data {
    var data = Data(capacity: samples.count * 2)
    for sample in samples {
        let value = Int16((max(-1, min(1, sample)) * 32767).rounded())
        withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }
    return data
}
