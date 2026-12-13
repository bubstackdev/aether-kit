public import AetherCore
import AetherEmbeddings
import AetherText
import Foundation

/// An MCP server (Model Context Protocol, JSON-RPC 2.0) exposing the server's models as tools: `list_models`,
/// `chat`, `generate_image`, `speak` and `embed`. Each tool takes the same fields as its OpenAI endpoint and is
/// validated by the same code, so the two surfaces behave alike. ``MCPStdio`` serves it over standard input and output.
public struct MCPServer: Sendable {
    public static let protocolVersions = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

    public let chat: any ChatBackend
    public let media: (any MediaBackend)?
    public let directory: any ModelDirectory
    public let version: String

    public init(chat: any ChatBackend, media: (any MediaBackend)?, directory: any ModelDirectory, version: String = "0.1") {
        self.chat = chat
        self.media = media
        self.directory = directory
        self.version = version
    }

    /// Answers one JSON-RPC message: a response for a request, nil for a notification.
    public func handle(_ message: JSONValue) async -> JSONValue? {
        guard case .object(let object) = message, object["jsonrpc"]?.string == "2.0", let method = object["method"]?.string else {
            return Self.error(id: message["id"] ?? .null, code: -32600, "Invalid Request")
        }
        guard let id = object["id"], !id.isNull else { return nil }  // a notification: nothing to answer
        let params = object["params"] ?? .object([:])
        do {
            return .object(["jsonrpc": .string("2.0"), "id": id, "result": try await result(method, params)])
        } catch let error as RPCError {
            return Self.error(id: id, code: error.code, error.message)
        } catch {
            return Self.error(id: id, code: -32603, "\(error)")
        }
    }

    struct RPCError: Error {
        var code: Int
        var message: String
    }

    static func error(id: JSONValue, code: Int, _ message: String) -> JSONValue {
        .object(["jsonrpc": .string("2.0"), "id": id, "error": .object(["code": .int(code), "message": .string(message)])])
    }

    func result(_ method: String, _ params: JSONValue) async throws -> JSONValue {
        switch method {
        case "initialize":
            let asked = params["protocolVersion"]?.string ?? Self.protocolVersions[0]
            return .object([
                "protocolVersion": .string(Self.protocolVersions.contains(asked) ? asked : Self.protocolVersions[0]),
                "capabilities": .object(["tools": .object(["listChanged": .bool(false)])]),
                "serverInfo": .object(["name": .string("aether"), "title": .string("Aether Kit"), "version": .string(version)]),
                "instructions": .string("Local models on this Mac. Call list_models to see which are ready; pass a model id "
                    + "to the other tools."),
            ])
        case "ping":
            return .object([:])
        case "tools/list":
            return .object(["tools": .array(tools.map(\.definition))])
        case "tools/call":
            guard let name = params["name"]?.string, let tool = tools.first(where: { $0.name == name }) else {
                throw RPCError(code: -32602, message: "Unknown tool: \(params["name"]?.string ?? "")")
            }
            let arguments = params["arguments"] ?? .object([:])
            do {
                return .object(["content": .array(try await tool.run(arguments)), "isError": .bool(false)])
            } catch {
                // A tool's failure is its result, so the model sees it.
                return .object(["content": .array([Self.text(APIError.from(error).message)]), "isError": .bool(true)])
            }
        default:
            throw RPCError(code: -32601, message: "Method not found: \(method)")
        }
    }

    static func text(_ text: String) -> JSONValue { .object(["type": .string("text"), "text": .string(text)]) }

    // MARK: - Tools

    struct Tool: Sendable {
        var name: String
        var description: String
        var schema: JSONValue
        var run: @Sendable (JSONValue) async throws -> [JSONValue]

        var definition: JSONValue {
            .object(["name": .string(name), "description": .string(description), "inputSchema": schema])
        }
    }

    static func schema(_ properties: [String: JSONValue], required: [String]) -> JSONValue {
        .object(["type": .string("object"), "properties": .object(properties),
                 "required": .array(required.map(JSONValue.string))])
    }

    static func property(_ type: String, _ description: String, enumeration: [String]? = nil) -> JSONValue {
        var value: [String: JSONValue] = ["type": .string(type), "description": .string(description)]
        if let enumeration { value["enum"] = .array(enumeration.map(JSONValue.string)) }
        return .object(value)
    }

    static let modelProperty = property("string", "A catalog model id (see list_models).")

    var tools: [Tool] {
        let chat = self.chat, directory = self.directory
        var tools = [
            Tool(name: "list_models", description: "Lists the catalog's models with their task and whether each is ready here.",
                 schema: Self.schema([:], required: [])) { _ in
                let models = try await directory.models()
                return [Self.text(JSONWire.text(.array(models.map(OpenAIRouter.model))))]
            },
            Tool(name: "chat", description: "Generates a reply with a local text model.",
                 schema: Self.schema([
                     "model": Self.modelProperty,
                     "prompt": Self.property("string", "The user message."),
                     "system": Self.property("string", "An optional system prompt."),
                     "max_tokens": Self.property("integer", "The reply's token limit (default 512)."),
                     "temperature": Self.property("number", "Sampling temperature, 0 to 2 (default 0: greedy)."),
                     "thinking": Self.property("boolean", "Think before replying (default: the model's)."),
                 ], required: ["model", "prompt"])) { arguments in
                var messages: [JSONValue] = []
                if let system = arguments["system"]?.string { messages.append(.object(["role": .string("system"), "content": .string(system)])) }
                messages.append(.object(["role": .string("user"), "content": arguments["prompt"] ?? .null]))
                var body: [String: JSONValue] = ["model": arguments["model"] ?? .null, "messages": .array(messages)]
                body["max_tokens"] = arguments["max_tokens"]
                body["temperature"] = arguments["temperature"]
                if let thinking = arguments["thinking"]?.bool { body["reasoning_effort"] = .string(thinking ? "medium" : "none") }
                let request = try ChatCompletionRequest(json: .object(body))
                try await chat.validate(model: request.model)
                var reply = ChatReply()
                try await chat.chat(model: request.model, messages: request.messages, options: request.options) { reply.add($0) }
                return [Self.text(reply.text)]
            },
        ]
        if let media {
            tools += [
                Tool(name: "generate_image", description: "Generates a PNG image with a local image model.",
                     schema: Self.schema([
                         "model": Self.modelProperty,
                         "prompt": Self.property("string", "What to draw."),
                         "size": Self.property("string", "WIDTHxHEIGHT (default: the model's)."),
                         "seed": Self.property("integer", "Random seed (default 0)."),
                         "steps": Self.property("integer", "Denoising steps (default: the model's)."),
                     ], required: ["model", "prompt"])) { arguments in
                    let request = try ImageGenerationRequest(body: JSONWire.encode(arguments), priority: nil)
                    try await media.validate(model: request.model, family: .images)
                    let image = try await media.generateImage(model: request.model, request: request.requests[0])
                    return [.object(["type": .string("image"), "mimeType": .string("image/png"),
                                     "data": .string(try image.pngData().base64EncodedString())])]
                },
                Tool(name: "speak", description: "Speaks text with a local speech model, as WAV audio.",
                     schema: Self.schema([
                         "model": Self.modelProperty,
                         "input": Self.property("string", "The text, or Kokoro phonemes with input_format phonemes."),
                         "input_format": Self.property("string", "text (needs the server's phonemizer) or phonemes.",
                                                       enumeration: ["text", "phonemes"]),
                         "voice": Self.property("string", "A Kokoro voice such as af_heart."),
                         "speed": Self.property("number", "0.25 to 4 (default 1)."),
                     ], required: ["model", "input"])) { arguments in
                    let request = try SpeechGenerationRequest(body: JSONWire.encode(arguments), priority: nil)
                    let audio = try await media.speak(model: request.model, input: request.input, request: request.request)
                    return [.object(["type": .string("audio"), "mimeType": .string("audio/wav"),
                                     "data": .string(try audio.wavData(encoding: .pcm16).base64EncodedString())])]
                },
                Tool(name: "embed", description: "Embeds texts with a local embedding model; returns one vector per text as JSON.",
                     schema: Self.schema([
                         "model": Self.modelProperty,
                         "input": .object(["type": .string("array"), "items": .object(["type": .string("string")]),
                                           "description": .string("The texts.")]),
                         "input_type": Self.property("string", "document (default) or query.", enumeration: ["document", "query"]),
                         "dimensions": Self.property("integer", "Keep the first N dimensions (Matryoshka)."),
                     ], required: ["model", "input"])) { arguments in
                    let request = try EmbeddingsRequest(body: JSONWire.encode(arguments), priority: nil)
                    let results = try await media.embed(model: request.model, texts: request.texts, role: request.role, job: nil)
                    var vectors: [JSONValue] = []
                    for (embedding, _) in results {
                        var vector = embedding
                        if let dimensions = request.dimensions {
                            guard dimensions <= embedding.dimension else {
                                throw APIError.invalidRequest("dimensions must be at most \(embedding.dimension).", param: "dimensions")
                            }
                            vector = embedding.truncated(to: dimensions)
                        }
                        vectors.append(.array(vector.vector.map { .double(Double($0)) }))
                    }
                    return [Self.text(JSONWire.text(.array(vectors)))]
                },
            ]
        }
        return tools
    }
}

/// Serves an ``MCPServer`` over standard input and output: one JSON-RPC message per line each way. Requests run
/// concurrently (a `ping` is answered while a generation runs); `notifications/cancelled` cancels one. Nothing but
/// protocol messages goes to standard output.
public actor MCPStdio {
    let server: MCPServer
    private var running: [JSONValue: Task<Void, Never>] = [:]

    public init(server: MCPServer) { self.server = server }

    /// Reads messages until standard input closes.
    public func run() async throws {
        for try await line in FileHandle.standardInput.bytes.lines {
            guard !line.trimmingCharacters(in: .whitespaces).isEmpty else { continue }
            guard let message = try? JSONDecoder().decode(JSONValue.self, from: Data(line.utf8)) else {
                Self.write(MCPServer.error(id: .null, code: -32700, "Parse error"))
                continue
            }
            receive(message)
        }
        for task in running.values { await task.value }
    }

    private func receive(_ message: JSONValue) {
        if message["method"]?.string == "notifications/cancelled", let id = message["params"]?["requestId"] {
            running[id]?.cancel()
            return
        }
        let id = message["id"]
        let server = self.server
        let task = Task {
            if let response = await server.handle(message), !Task.isCancelled { Self.write(response) }
            if let id { await self.finished(id) }
        }
        if let id { running[id] = task }
    }

    private func finished(_ id: JSONValue) { running[id] = nil }

    private static let output = NSLock()

    static func write(_ message: JSONValue) {
        output.withLock {
            FileHandle.standardOutput.write(JSONWire.encode(message) + Data("\n".utf8))
        }
    }
}
