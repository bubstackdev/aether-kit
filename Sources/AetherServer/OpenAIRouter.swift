import AetherCore
import AetherEmbeddings
import AetherRuntime
import AetherText
import Foundation

/// The OpenAI-compatible API over a ``ChatBackend`` and a ``ModelDirectory``:
///
/// - `GET /v1/models`, `GET /v1/models/{id}`: the catalog, each model with its install status here (`aether`).
/// - `POST /v1/chat/completions`: a reply, or a server-sent event stream with `"stream": true`.
/// - `POST /v1/embeddings`, `POST /v1/images/generations`, `POST /v1/audio/speech`: on a ``MediaBackend``, when the
///   router has one.
/// - `GET /health`: `{"status": "ok"}`.
///
/// Requests are checked before routing: the `Host` header must name an allowed host (``Policy/allowedHosts``; with
/// a loopback bind, only loopback names, which stops DNS rebinding), a `POST` body must be `application/json` (so a
/// web page can't send one without a CORS preflight, which the server never grants), and with an API key the
/// request must carry `Authorization: Bearer <key>`.
public struct OpenAIRouter: Sendable {
    public struct Policy: Sendable {
        /// Host names (without port) the `Host` header may carry; nil accepts any.
        public var allowedHosts: Set<String>?
        /// The bearer token requests must carry; nil requires none.
        public var apiKey: String?

        public init(allowedHosts: Set<String>? = Policy.loopbackHosts, apiKey: String? = nil) {
            self.allowedHosts = allowedHosts
            self.apiKey = apiKey
        }

        public static let loopbackHosts: Set<String> = ["localhost", "127.0.0.1", "[::1]", "::1"]
    }

    public let chat: any ChatBackend
    public let media: (any MediaBackend)?
    public let directory: any ModelDirectory
    public let policy: Policy

    public init(chat: any ChatBackend, media: (any MediaBackend)? = nil, directory: any ModelDirectory, policy: Policy = Policy()) {
        self.chat = chat
        self.media = media
        self.directory = directory
        self.policy = policy
    }

    public func handle(_ request: HTTPRequest) async -> HTTPResponse {
        do {
            try admit(request)
            return try await route(request)
        } catch {
            return APIError.from(error).response
        }
    }

    func admit(_ request: HTTPRequest) throws(APIError) {
        if let allowed = policy.allowedHosts {
            guard let host = request.header("host").map(Self.hostName), allowed.contains(host) else {
                throw APIError(status: 421, type: "invalid_request_error", message: "This server does not answer for that Host.",
                               code: "host_not_allowed")
            }
        }
        if let key = policy.apiKey {
            guard request.header("authorization") == "Bearer \(key)" else {
                throw APIError(status: 401, type: "invalid_request_error", message: "Incorrect API key provided.",
                               code: "invalid_api_key")
            }
        }
        if request.method == "POST" {
            let type = request.header("content-type")?.split(separator: ";").first?.trimmingCharacters(in: .whitespaces).lowercased()
            guard type == "application/json" else {
                throw APIError(status: 415, type: "invalid_request_error", message: "The body must be application/json.")
            }
        }
    }

    /// The host name of a `Host` header, without its port, lowercased.
    static func hostName(_ header: String) -> String {
        let value = header.trimmingCharacters(in: .whitespaces).lowercased()
        if value.hasPrefix("[") { return value.firstIndex(of: "]").map { String(value[...$0]) } ?? value }
        if value.filter({ $0 == ":" }).count == 1, let colon = value.firstIndex(of: ":") { return String(value[..<colon]) }
        return value
    }

    func route(_ request: HTTPRequest) async throws -> HTTPResponse {
        let path = request.path.count > 1 && request.path.hasSuffix("/") ? String(request.path.dropLast()) : request.path
        switch (request.method, path) {
        case ("GET", "/health"):
            return .json(.object(["status": .string("ok")]))
        case ("GET", "/v1/models"):
            let models = try await directory.models()
            return .json(.object(["object": .string("list"), "data": .array(models.map(Self.model))]))
        case ("GET", _) where path.hasPrefix("/v1/models/"):
            let id = String(path.dropFirst("/v1/models/".count)).removingPercentEncoding ?? ""
            guard let model = try await directory.models().first(where: { $0.id == id }) else { throw APIError.modelNotFound(id) }
            return .json(Self.model(model))
        case ("POST", "/v1/chat/completions"):
            return try await chatCompletions(request)
        case ("POST", "/v1/embeddings") where media != nil:
            return try await embeddings(request, media!)
        case ("POST", "/v1/images/generations") where media != nil:
            return try await images(request, media!)
        case ("POST", "/v1/audio/speech") where media != nil:
            return try await speech(request, media!)
        case (_, "/health"), (_, "/v1/models"), (_, "/v1/chat/completions"):
            throw APIError(status: 405, type: "invalid_request_error", message: "\(request.method) is not allowed on \(path).")
        default:
            throw APIError.notFound(path)
        }
    }

    static func model(_ listing: ModelListing) -> JSONValue {
        var aether: [String: JSONValue] = ["task": .string(listing.task), "status": .string(listing.status)]
        if let bytes = listing.downloadBytes { aether["download_bytes"] = .int(Int(bytes)) }
        return .object([
            "id": .string(listing.id), "object": .string("model"), "created": .int(0), "owned_by": .string("aether"),
            "aether": .object(aether),
        ])
    }

    // MARK: - Embeddings, images, speech

    func embeddings(_ http: HTTPRequest, _ media: any MediaBackend) async throws -> HTTPResponse {
        let request = try EmbeddingsRequest(body: http.body, priority: http.header(ChatCompletionRequest.priorityHeader))
        let results = try await media.embed(model: request.model, texts: request.texts, role: request.role, job: request.job)
        var data: [JSONValue] = []
        var tokens = 0
        for (index, (embedding, count)) in results.enumerated() {
            var vector = embedding
            if let dimensions = request.dimensions {
                guard dimensions <= embedding.dimension else {
                    throw APIError.invalidRequest("dimensions must be at most \(embedding.dimension) for \(request.model).",
                                                  param: "dimensions")
                }
                vector = embedding.truncated(to: dimensions)
            }
            let value: JSONValue = request.base64
                ? .string(vector.vector.withUnsafeBufferPointer { Data(buffer: $0) }.base64EncodedString())
                : .array(vector.vector.map { .double(Double($0)) })
            data.append(.object(["object": .string("embedding"), "index": .int(index), "embedding": value]))
            tokens += count
        }
        return .json(.object([
            "object": .string("list"), "data": .array(data), "model": .string(request.model),
            "usage": .object(["prompt_tokens": .int(tokens), "total_tokens": .int(tokens)]),
        ]))
    }

    func images(_ http: HTTPRequest, _ media: any MediaBackend) async throws -> HTTPResponse {
        let request = try ImageGenerationRequest(body: http.body, priority: http.header(ChatCompletionRequest.priorityHeader))
        try await media.validate(model: request.model, family: .images)
        var data: [JSONValue] = []
        for image in request.requests {
            let generated = try await media.generateImage(model: request.model, request: image)
            data.append(.object(["b64_json": .string(try generated.pngData().base64EncodedString())]))
        }
        return .json(.object(["created": .int(Int(Date().timeIntervalSince1970)), "data": .array(data)]))
    }

    func speech(_ http: HTTPRequest, _ media: any MediaBackend) async throws -> HTTPResponse {
        let request = try SpeechGenerationRequest(body: http.body, priority: http.header(ChatCompletionRequest.priorityHeader))
        let audio = try await media.speak(model: request.model, input: request.input, request: request.request)
        if request.pcm {
            return HTTPResponse(status: 200, headers: [("Content-Type", "audio/pcm"), ("X-Sample-Rate", "\(audio.sampleRate)")],
                                body: .data(pcm16(audio.samples)))
        }
        return HTTPResponse(status: 200, headers: [("Content-Type", "audio/wav")], body: .data(try audio.wavData(encoding: .pcm16)))
    }

    // MARK: - Chat completions

    func chatCompletions(_ http: HTTPRequest) async throws -> HTTPResponse {
        let request = try ChatCompletionRequest(body: http.body, priority: http.header(ChatCompletionRequest.priorityHeader))
        try await chat.validate(model: request.model)
        let id = "chatcmpl-" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let created = Int(Date().timeIntervalSince1970)
        if request.stream {
            return .eventStream(stream(request, id: id, created: created))
        }
        var reply = ChatReply()
        try await chat.chat(model: request.model, messages: request.messages, options: request.options) { reply.add($0) }
        return .json(reply.completion(id: id, created: created, model: request.model))
    }

    func stream(_ request: ChatCompletionRequest, id: String, created: Int) -> AsyncThrowingStream<Data, any Error> {
        let (events, continuation) = AsyncThrowingStream.makeStream(of: Data.self)
        let chunk = ChunkWriter(id: id, created: created, model: request.model)
        let backend = chat
        let task = Task {
            // Yields one event; a client that went away stops the reply.
            func send(_ value: JSONValue) throws {
                if case .terminated = continuation.yield(JSONWire.event(value)) { throw CancellationError() }
            }
            do {
                try send(chunk.delta(["role": .string("assistant"), "content": .string("")]))
                var reply = ChatReply()
                try await backend.chat(model: request.model, messages: request.messages, options: request.options) { event in
                    reply.add(event)
                    switch event {
                    case .text(let text): try send(chunk.delta(["content": .string(text)]))
                    case .reasoning(let text): try send(chunk.delta(["reasoning_content": .string(text)]))
                    case .toolCalls(let calls):
                        let first = reply.toolCalls.count - calls.count
                        try send(chunk.delta(["tool_calls": .array(calls.enumerated().map { ChatReply.toolCall($1, index: first + $0) })]))
                    case .finished: break
                    }
                }
                try send(chunk.finish(reply.finishReason))
                if request.includeUsage { try send(chunk.usage(reply.usage)) }
            } catch is CancellationError {
                continuation.finish()
                return
            } catch {
                // The status line is already sent: the error goes in the stream, as OpenAI does.
                continuation.yield(JSONWire.event(APIError.from(error).json))
            }
            continuation.yield(JSONWire.done)
            continuation.finish()
        }
        continuation.onTermination = { _ in task.cancel() }
        return events
    }
}

/// A reply put together from its events.
struct ChatReply: Sendable {
    var text = ""
    var reasoning = ""
    var toolCalls: [ToolCall] = []
    var finish: ChatFinish?
    var promptTokens = 0
    var completionTokens = 0

    mutating func add(_ event: ChatEvent) {
        switch event {
        case .text(let delta): text += delta
        case .reasoning(let delta): reasoning += delta
        case .toolCalls(let calls): toolCalls += calls
        case .finished(let finish, let prompt, let completion):
            self.finish = finish
            promptTokens = prompt
            completionTokens = completion
        }
    }

    /// `tool_calls` when the reply called tools and then stopped, else the backend's reason.
    var finishReason: String {
        if !toolCalls.isEmpty, finish != .length { return "tool_calls" }
        return (finish ?? .stop).rawValue
    }

    var usage: JSONValue {
        .object([
            "prompt_tokens": .int(promptTokens), "completion_tokens": .int(completionTokens),
            "total_tokens": .int(promptTokens + completionTokens),
        ])
    }

    static func toolCall(_ call: ToolCall, index: Int? = nil) -> JSONValue {
        var value: [String: JSONValue] = [
            "id": .string(call.id), "type": .string("function"),
            "function": .object(["name": .string(call.name), "arguments": .string(call.arguments)]),
        ]
        if let index { value["index"] = .int(index) }
        return .object(value)
    }

    func completion(id: String, created: Int, model: String) -> JSONValue {
        var message: [String: JSONValue] = [
            "role": .string("assistant"),
            "content": toolCalls.isEmpty || !text.isEmpty ? .string(text) : .null,
        ]
        if !reasoning.isEmpty { message["reasoning_content"] = .string(reasoning) }
        if !toolCalls.isEmpty { message["tool_calls"] = .array(toolCalls.map { Self.toolCall($0) }) }
        return .object([
            "id": .string(id), "object": .string("chat.completion"), "created": .int(created), "model": .string(model),
            "choices": .array([.object([
                "index": .int(0), "message": .object(message), "finish_reason": .string(finishReason), "logprobs": .null,
            ])]),
            "usage": usage,
        ])
    }
}

/// The chunks of a streamed reply.
struct ChunkWriter: Sendable {
    let id: String
    let created: Int
    let model: String

    private func chunk(_ choices: [JSONValue], usage: JSONValue? = nil) -> JSONValue {
        var value: [String: JSONValue] = [
            "id": .string(id), "object": .string("chat.completion.chunk"), "created": .int(created), "model": .string(model),
            "choices": .array(choices),
        ]
        if let usage { value["usage"] = usage }
        return .object(value)
    }

    func delta(_ delta: [String: JSONValue]) -> JSONValue {
        chunk([.object(["index": .int(0), "delta": .object(delta), "finish_reason": .null, "logprobs": .null])])
    }

    func finish(_ reason: String) -> JSONValue {
        chunk([.object(["index": .int(0), "delta": .object([:]), "finish_reason": .string(reason), "logprobs": .null])])
    }

    func usage(_ usage: JSONValue) -> JSONValue { chunk([], usage: usage) }
}
