public import AetherCore
public import AetherHost
public import AetherRuntime
public import AetherText
import Foundation

/// A `POST /v1/chat/completions` body, translated to the kit's terms.
///
/// Supported: `model`, `messages` (system, developer, user, assistant with `tool_calls`, tool; user content as text
/// or parts, images as base64 `data:` URLs), `stream` and `stream_options.include_usage`, `max_tokens` /
/// `max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `tools` with `tool_choice` `auto` or `none`,
/// `response_format` (`text`, `json_schema`) and `reasoning_effort` (`none` turns thinking off, any
/// other effort on). `n` must be 1; `logprobs`, `json_object`, a required or named `tool_choice` and remote image URLs are refused.
/// Other OpenAI fields (`user`, `frequency_penalty`, …) are accepted and ignored.
public struct ChatCompletionRequest: Sendable {
    public var model: String
    public var messages: [ChatMessage]
    public var options: ChatOptions
    public var stream: Bool
    public var includeUsage: Bool

    /// The GPU priority header: `X-Aether-Priority: low | medium | high`.
    public static let priorityHeader = "x-aether-priority"

    /// Reads a request body. `priority` is the priority header's value, if any.
    public init(body: Data, priority: String? = nil) throws(APIError) {
        let value: JSONValue
        do { value = try JSONDecoder().decode(JSONValue.self, from: body) } catch {
            throw .invalidRequest("The body is not valid JSON.")
        }
        try self.init(json: value, priority: priority)
    }

    public init(json: JSONValue, priority: String? = nil) throws(APIError) {
        guard case .object(let body) = json else { throw .invalidRequest("The body must be a JSON object.") }
        guard let model = body["model"]?.string, !model.isEmpty else {
            throw .invalidRequest("You must provide a model parameter.", param: "model")
        }
        self.model = model

        // Unsupported shapes first, so nothing is half-translated.
        if let n = body["n"], !n.isNull, n.int != 1 { throw .unsupported("Only n = 1 is supported.", param: "n") }
        if body["logprobs"]?.bool == true { throw .unsupported("logprobs are not supported.", param: "logprobs") }

        // Tools.
        var tools: [ToolDefinition] = []
        if let list = body["tools"], !list.isNull {
            guard let array = list.array else { throw .invalidRequest("tools must be an array.", param: "tools") }
            for (i, tool) in array.enumerated() {
                guard tool["type"]?.string == "function", let function = tool["function"], let name = function["name"]?.string else {
                    throw .invalidRequest("Each tool must be {\"type\": \"function\", \"function\": {\"name\": …}}.", param: "tools[\(i)]")
                }
                tools.append(ToolDefinition(
                    name: name, description: function["description"]?.string ?? "",
                    parameters: function["parameters"] ?? .object(["type": .string("object"), "properties": .object([:])])))
            }
        }
        if let choice = body["tool_choice"], !choice.isNull {
            switch choice.string {
            case "auto"?: break
            case "none"?: tools = []
            default: throw .unsupported("tool_choice must be \"auto\" or \"none\".", param: "tool_choice")
            }
        }

        // Messages.
        guard let list = body["messages"]?.array, !list.isEmpty else {
            throw .invalidRequest("messages must be a non-empty array.", param: "messages")
        }
        var toolNames: [String: String] = [:]
        var messages: [ChatMessage] = []
        for (i, message) in list.enumerated() {
            messages.append(try Self.message(message, at: i, toolNames: &toolNames))
        }

        // Generation parameters.
        var parameters = GenerationParameters(tools: tools)
        if let limit = body["max_completion_tokens"] ?? body["max_tokens"], !limit.isNull {
            guard let n = limit.int, n > 0 else { throw .invalidRequest("max_tokens must be a positive integer.", param: "max_tokens") }
            parameters.maxTokens = n
        }
        var sampling = SamplingParameters.greedy
        // OpenAI's default temperature is 1; a request that sets none gets the kit's greedy default instead, which
        // is reproducible and what the gates measure.
        if let t = body["temperature"], !t.isNull {
            guard let value = t.number, value >= 0, value <= 2 else {
                throw .invalidRequest("temperature must be between 0 and 2.", param: "temperature")
            }
            sampling.temperature = Float(value)
        }
        if let p = body["top_p"], !p.isNull {
            guard let value = p.number, value > 0, value <= 1 else {
                throw .invalidRequest("top_p must be in (0, 1].", param: "top_p")
            }
            sampling.topP = value < 1 ? value : nil
        }
        if let s = body["seed"], !s.isNull {
            guard let value = s.int else { throw .invalidRequest("seed must be an integer.", param: "seed") }
            sampling.seed = UInt64(bitPattern: Int64(value))
        }
        parameters.sampling = sampling
        if let stop = body["stop"], !stop.isNull {
            if let one = stop.string {
                parameters.stopSequences = [one]
            } else if let many = stop.array?.compactMap(\.string), many.count == stop.array?.count, many.count <= 4 {
                parameters.stopSequences = many
            } else {
                throw .invalidRequest("stop must be a string or up to 4 strings.", param: "stop")
            }
        }
        if let effort = body["reasoning_effort"], !effort.isNull {
            guard let value = effort.string else { throw .invalidRequest("reasoning_effort must be a string.", param: "reasoning_effort") }
            parameters.thinking = value != "none"
        }
        if let priority {
            guard let level = Self.priority(priority) else {
                throw .invalidRequest("X-Aether-Priority must be low, medium or high.", param: "X-Aether-Priority")
            }
            parameters.job = GPUJob(priority: level)
        }

        // Structured output.
        var schema: OutputSchema?
        if let format = body["response_format"], !format.isNull {
            switch format["type"]?.string {
            case "text"?:
                break
            case "json_object"?:
                // The constraint writes closed schemas only (no free-form objects).
                throw .unsupported("response_format json_object is not supported; use json_schema with a schema whose "
                                   + "objects list their properties.", param: "response_format")
            case "json_schema"?:
                guard let document = format["json_schema"]?["schema"] else {
                    throw .invalidRequest("response_format.json_schema.schema is required.", param: "response_format")
                }
                schema = try Self.schema(document)
            default:
                throw .invalidRequest("response_format.type must be text, json_object or json_schema.", param: "response_format")
            }
            if schema != nil, !tools.isEmpty {
                throw .unsupported("response_format with tools is not supported.", param: "response_format")
            }
        }
        if let schema, let last = messages.lastIndex(where: { $0.role == .user }) {
            // As ChatSession does by default: the schema is described at the end of the last user turn.
            messages[last].content = ChatSession.withSchemaInstruction(messages[last].content, schema)
        }

        self.messages = messages
        options = ChatOptions(parameters: parameters, schema: schema)
        stream = body["stream"]?.bool ?? false
        includeUsage = body["stream_options"]?["include_usage"]?.bool ?? false
    }

    static func priority(_ value: String) -> GPUPriority? {
        switch value.trimmingCharacters(in: .whitespaces).lowercased() {
        case "low": .low
        case "medium": .medium
        case "high": .high
        default: nil
        }
    }

    static func schema(_ document: JSONValue) throws(APIError) -> OutputSchema {
        do {
            return try OutputSchema(json: JSONWire.encode(document))
        } catch {
            throw .invalidRequest("\(error)", param: "response_format")
        }
    }

    /// One OpenAI message. `toolNames` maps the ids of the assistant's tool calls so far to their function names, for
    /// the tool turns that answer them.
    static func message(_ value: JSONValue, at i: Int, toolNames: inout [String: String]) throws(APIError) -> ChatMessage {
        let param = "messages[\(i)]"
        guard let role = value["role"]?.string else { throw .invalidRequest("Each message needs a role.", param: param) }
        switch role {
        case "system", "developer":
            return .system(try text(value["content"], param: param))
        case "user":
            let (text, images) = try userContent(value["content"], param: param)
            return images.isEmpty ? .user(text) : .user(text, images: images)
        case "assistant":
            let content = value["content"].map { $0.isNull ? "" : ((try? text($0, param: param)) ?? "") } ?? ""
            var calls: [ToolCall] = []
            if let list = value["tool_calls"], !list.isNull {
                guard let array = list.array else { throw .invalidRequest("tool_calls must be an array.", param: param) }
                for call in array {
                    guard let function = call["function"], let name = function["name"]?.string else {
                        throw .invalidRequest("Each tool call needs function.name.", param: param)
                    }
                    let arguments = function["arguments"]?.string ?? function["arguments"].map(JSONWire.text) ?? "{}"
                    let id = call["id"]?.string ?? "call_\(i)_\(calls.count)"
                    toolNames[id] = name
                    calls.append(ToolCall(id: id, name: name, arguments: arguments))
                }
            }
            return .assistant(content, toolCalls: calls)
        case "tool":
            let name = value["tool_call_id"]?.string.flatMap { toolNames[$0] } ?? value["name"]?.string
            return .tool(try text(value["content"], param: param), name: name)
        default:
            throw .invalidRequest("Unknown role '\(role)'.", param: param)
        }
    }

    /// Text content: a string, or text parts joined.
    static func text(_ content: JSONValue?, param: String) throws(APIError) -> String {
        guard let content, !content.isNull else { return "" }
        if let string = content.string { return string }
        guard let parts = content.array else { throw .invalidRequest("content must be a string or an array of parts.", param: param) }
        var text = ""
        for part in parts {
            guard part["type"]?.string == "text", let piece = part["text"]?.string else {
                throw .invalidRequest("Only text parts are supported here.", param: param)
            }
            text += piece
        }
        return text
    }

    /// A user turn's content: text, and images as base64 `data:` URLs (rendered before the text).
    static func userContent(_ content: JSONValue?, param: String) throws(APIError) -> (String, [ChatImage]) {
        guard let parts = content?.array else { return (try text(content, param: param), []) }
        var prose = ""
        var images: [ChatImage] = []
        for part in parts {
            switch part["type"]?.string {
            case "text"?:
                prose += part["text"]?.string ?? ""
            case "image_url"?:
                guard let url = part["image_url"]?["url"]?.string ?? part["image_url"]?.string else {
                    throw .invalidRequest("image_url needs a url.", param: param)
                }
                images.append(ChatImage(ImageInput(encoded: try dataURL(url, param: param))))
            default:
                throw .invalidRequest("Content parts must be text or image_url.", param: param)
            }
        }
        return (prose, images)
    }

    /// The bytes of a base64 `data:` URL. Remote URLs are refused: the server fetches nothing.
    static func dataURL(_ url: String, param: String) throws(APIError) -> Data {
        guard url.hasPrefix("data:"), let comma = url.firstIndex(of: ","), url[..<comma].hasSuffix(";base64"),
              let data = Data(base64Encoded: String(url[url.index(after: comma)...]), options: .ignoreUnknownCharacters)
        else {
            throw .unsupported("Images must be base64 data: URLs; the server fetches no remote URLs.", param: param)
        }
        return data
    }
}

extension JSONValue {
    var isNull: Bool { if case .null = self { true } else { false } }
    var bool: Bool? { if case .bool(let b) = self { b } else { nil } }
    /// An int or a double, as a double.
    var number: Double? {
        switch self {
        case .int(let i): Double(i)
        case .double(let d): d
        default: nil
        }
    }
}
