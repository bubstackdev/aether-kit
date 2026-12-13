import AetherCore
import AetherServer
import AetherText
import Foundation
import Synchronization
import Testing

/// A backend that replays scripted events and records what it was asked.
final class ScriptedBackend: ChatBackend {
    struct Call: Sendable {
        var model: String
        var messages: [ChatMessage]
        var options: ChatOptions
    }

    let events: [ChatEvent]
    let known: Set<String>
    let calls = Mutex<[Call]>([])

    init(_ events: [ChatEvent], known: Set<String> = ["qwen3-0.6b"]) {
        self.events = events
        self.known = known
    }

    var lastCall: Call? { calls.withLock { $0.last } }

    func validate(model: String) async throws {
        guard known.contains(model) else { throw APIError.modelNotFound(model) }
    }

    func chat(model: String, messages: [ChatMessage], options: ChatOptions,
              onEvent: (ChatEvent) async throws -> Void) async throws {
        calls.withLock { $0.append(Call(model: model, messages: messages, options: options)) }
        for event in events { try await onEvent(event) }
    }
}

struct FixedDirectory: ModelDirectory {
    func models() async throws -> [ModelListing] {
        [ModelListing(id: "qwen3-0.6b", task: "text-generation", status: "ready"),
         ModelListing(id: "sd-turbo", task: "text-to-image", status: "needs_download", downloadBytes: 2_500_000_000)]
    }
}

enum Fixtures {
    static func data(_ name: String) throws -> Data {
        let url = try #require(Bundle.module.url(forResource: "Fixtures/\(name)", withExtension: nil))
        return try Data(contentsOf: url)
    }

    static func json(_ name: String) throws -> JSONValue { try JSONDecoder().decode(JSONValue.self, from: data(name)) }

    /// `value` with its run-specific `id` and `created` replaced by the fixtures' placeholders.
    static func normalized(_ value: JSONValue) -> JSONValue {
        guard case .object(var object) = value else { return value }
        if object["id"]?.string?.hasPrefix("chatcmpl-") == true { object["id"] = .string("<id>") }
        if object["created"] != nil, object["object"]?.string?.hasPrefix("chat.completion") == true {
            object["created"] = .string("<created>")
        }
        return .object(object)
    }
}

func post(_ path: String, _ body: Data, headers: [String: String] = [:]) -> HTTPRequest {
    HTTPRequest(method: "POST", path: path,
                headers: ["Host": "127.0.0.1:8080", "Content-Type": "application/json"].merging(headers) { $1 }, body: body)
}

func get(_ path: String, host: String = "localhost:8080") -> HTTPRequest {
    HTTPRequest(method: "GET", path: path, headers: ["Host": host])
}

func body(_ response: HTTPResponse) async throws -> Data {
    switch response.body {
    case .data(let data): return data
    case .stream(let chunks):
        var all = Data()
        for try await chunk in chunks { all += chunk }
        return all
    }
}

func json(_ response: HTTPResponse) async throws -> JSONValue {
    try JSONDecoder().decode(JSONValue.self, from: await body(response))
}

/// The `data:` payloads of an event stream, in order.
func events(_ response: HTTPResponse) async throws -> [String] {
    String(decoding: try await body(response), as: UTF8.self).components(separatedBy: "\n\n")
        .filter { !$0.isEmpty }
        .map { line in
            #expect(line.hasPrefix("data: "))
            return String(line.dropFirst("data: ".count))
        }
}

@Suite("OpenAI router")
struct OpenAIRouterTests {
    @Test func chatCompletionMatchesTheRecordedShape() async throws {
        let backend = ScriptedBackend([
            .reasoning("The user "), .reasoning("greets me."), .text("Hello! "), .text("How can I help you today?"),
            .finished(.stop, promptTokens: 19, completionTokens: 10),
        ])
        let router = OpenAIRouter(chat: backend, directory: FixedDirectory())
        let response = await router.handle(post("/v1/chat/completions", try Fixtures.data("chat-basic.request.json")))
        #expect(response.status == 200)
        #expect(Fixtures.normalized(try await json(response)) == (try Fixtures.json("chat-basic.response.json")))

        let call = try #require(backend.lastCall)
        #expect(call.model == "qwen3-0.6b")
        #expect(call.messages == [.system("You are a helpful assistant."), .user("Hello!")])
        let parameters = call.options.parameters
        #expect(parameters.maxTokens == 64)
        #expect(parameters.sampling.temperature == 0.7)
        #expect(parameters.sampling.topP == 0.9)
        #expect(parameters.sampling.seed == 42)
        #expect(parameters.stopSequences == ["\n\n"])
        #expect(parameters.tools.isEmpty && parameters.thinking == nil && parameters.job == nil)
        #expect(call.options.schema == nil)
    }

    @Test func toolCallsRoundTrip() async throws {
        let call = ToolCall(id: "call_paris", name: "get_current_weather", arguments: #"{"location": "Paris, France"}"#)
        let backend = ScriptedBackend([.toolCalls([call]), .finished(.stop, promptTokens: 120, completionTokens: 24)])
        let router = OpenAIRouter(chat: backend, directory: FixedDirectory())
        let response = await router.handle(post("/v1/chat/completions", try Fixtures.data("chat-tools.request.json")))
        #expect(response.status == 200)
        #expect(Fixtures.normalized(try await json(response)) == (try Fixtures.json("chat-tools.response.json")))

        let sent = try #require(backend.lastCall)
        #expect(sent.messages.map(\.role) == [.user, .assistant, .tool, .user])
        #expect(sent.messages[1].toolCalls == [ToolCall(id: "call_abc123", name: "get_current_weather",
                                                        arguments: #"{"location": "Boston, MA"}"#)])
        // The tool turn is named after the call it answers.
        #expect(sent.messages[2].toolName == "get_current_weather")
        let tool = try #require(sent.options.parameters.tools.first)
        #expect(tool.name == "get_current_weather")
        #expect(tool.parameters["required"] == .array([.string("location")]))
    }

    @Test func streamMatchesTheRecordedEvents() async throws {
        let backend = ScriptedBackend([.text("Hi"), .text(" there"), .finished(.length, promptTokens: 11, completionTokens: 8)])
        let router = OpenAIRouter(chat: backend, directory: FixedDirectory())
        let response = await router.handle(post("/v1/chat/completions", try Fixtures.data("chat-stream.request.json")))
        #expect(response.status == 200)
        #expect(response.headers.contains { $0.0 == "Content-Type" && $0.1 == "text/event-stream" })
        let received = try await events(response)
        let expected = String(decoding: try Fixtures.data("chat-stream.events.jsonl"), as: UTF8.self)
            .split(separator: "\n").map(String.init)
        #expect(received.count == expected.count)
        for (got, want) in zip(received, expected) {
            if want == "[DONE]" {
                #expect(got == want)
            } else {
                let decoded = try JSONDecoder().decode(JSONValue.self, from: Data(got.utf8))
                #expect(Fixtures.normalized(decoded) == (try JSONDecoder().decode(JSONValue.self, from: Data(want.utf8))))
            }
        }
        #expect(backend.lastCall?.options.parameters.maxTokens == 8)
    }

    @Test func streamedToolCallsCarryTheirIndex() async throws {
        let calls = [ToolCall(id: "a", name: "f", arguments: "{}"), ToolCall(id: "b", name: "g", arguments: "{}")]
        let backend = ScriptedBackend([.toolCalls([calls[0]]), .toolCalls([calls[1]]), .finished(.stop, promptTokens: 1, completionTokens: 2)])
        let router = OpenAIRouter(chat: backend, directory: FixedDirectory())
        let request = #"{"model":"qwen3-0.6b","stream":true,"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g"}}]}"#
        let received = try await events(await router.handle(post("/v1/chat/completions", Data(request.utf8))))
        let chunks = try received.dropLast().map { try JSONDecoder().decode(JSONValue.self, from: Data($0.utf8)) }
        let indexes = chunks.compactMap { $0["choices"]?.array?.first?["delta"]?["tool_calls"]?.array?.first?["index"]?.int }
        #expect(indexes == [0, 1])
        #expect(chunks.last?["choices"]?.array?.first?["finish_reason"] == .string("tool_calls"))
    }

    @Test func jsonSchemaBecomesAConstraintAndAnInstruction() async throws {
        let backend = ScriptedBackend([.text(#"{"name": "Alice", "age": 30}"#), .finished(.stop, promptTokens: 40, completionTokens: 12)])
        let router = OpenAIRouter(chat: backend, directory: FixedDirectory())
        let response = await router.handle(post("/v1/chat/completions", try Fixtures.data("chat-json-schema.request.json")))
        #expect(response.status == 200)
        let call = try #require(backend.lastCall)
        let schema = try #require(call.options.schema)
        #expect(schema.document["required"] == .array([.string("name"), .string("age")]))
        #expect(call.messages.last?.content == ChatSession.withSchemaInstruction("Extract: Alice is 30.", schema))
    }

    @Test func priorityHeaderSetsTheGPUJob() async throws {
        let backend = ScriptedBackend([.finished(.stop, promptTokens: 1, completionTokens: 0)])
        let router = OpenAIRouter(chat: backend, directory: FixedDirectory())
        let request = Data(#"{"model":"qwen3-0.6b","messages":[{"role":"user","content":"x"}]}"#.utf8)
        _ = await router.handle(post("/v1/chat/completions", request, headers: ["X-Aether-Priority": "high"]))
        #expect(backend.lastCall?.options.parameters.job?.priority == .high)
        let bad = await router.handle(post("/v1/chat/completions", request, headers: ["X-Aether-Priority": "urgent"]))
        #expect(bad.status == 400)
    }

    @Test func modelsListTheCatalogWithStatus() async throws {
        let router = OpenAIRouter(chat: ScriptedBackend([]), directory: FixedDirectory())
        let list = await router.handle(get("/v1/models"))
        #expect(list.status == 200)
        #expect(try await json(list) == (try Fixtures.json("models.response.json")))
        let one = await router.handle(get("/v1/models/sd-turbo"))
        #expect(try await json(one)["aether"]?["status"] == .string("needs_download"))
        #expect(await router.handle(get("/v1/models/nope")).status == 404)
    }

    @Test func refusals() async throws {
        let router = OpenAIRouter(chat: ScriptedBackend([]), directory: FixedDirectory(), policy: .init(apiKey: "secret"))
        let auth = ["Authorization": "Bearer secret"]
        func status(_ body: String, headers: [String: String] = ["Authorization": "Bearer secret"]) async -> (Int, JSONValue?) {
            let response = await router.handle(post("/v1/chat/completions", Data(body.utf8), headers: headers))
            return (response.status, try? await json(response))
        }
        let ok = #"{"model":"qwen3-0.6b","messages":[{"role":"user","content":"x"}]"#
        // Authorization, Host and content type are checked before anything else.
        #expect(await status(ok + "}", headers: [:]).0 == 401)
        var foreign = post("/v1/chat/completions", Data((ok + "}").utf8), headers: auth)
        foreign.headers["host"] = "evil.example:8080"
        #expect(await router.handle(foreign).status == 421)
        var form = post("/v1/chat/completions", Data((ok + "}").utf8), headers: auth)
        form.headers["content-type"] = "text/plain"
        #expect(await router.handle(form).status == 415)

        // Request shapes the server doesn't serve, each naming its parameter.
        let cases: [(String, Int, String?)] = [
            ("{", 400, nil),
            (#"{"messages":[{"role":"user","content":"x"}]}"#, 400, "model"),
            (ok + #","n":2}"#, 400, "n"),
            (ok + #","logprobs":true}"#, 400, "logprobs"),
            (ok + #","tool_choice":"required"}"#, 400, "tool_choice"),
            (ok + #","response_format":{"type":"json_object"}}"#, 400, "response_format"),
            (ok + #","temperature":3}"#, 400, "temperature"),
            (#"{"model":"qwen3-0.6b","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}"#, 400, "messages[0]"),
            (#"{"model":"nope","messages":[{"role":"user","content":"x"}],"stream":true}"#, 404, "model"),
        ]
        for (body, code, param) in cases {
            let (got, error) = await status(body)
            #expect(got == code, "\(body)")
            #expect(error?["error"]?["param"]?.string == param, "\(body)")
            #expect(error?["error"]?["message"]?.string?.isEmpty == false, "\(body)")
        }
        #expect(await router.handle(HTTPRequest(method: "GET", path: "/v1/nothing", headers: ["Host": "localhost"].merging(auth) { $1 })).status == 404)
        #expect(await router.handle(HTTPRequest(method: "DELETE", path: "/v1/models", headers: ["Host": "localhost"].merging(auth) { $1 })).status == 405)
    }

    @Test func imagesComeFromDataURLs() throws {
        let png = Data([0x89, 0x50, 0x4E, 0x47])
        let body: JSONValue = .object([
            "model": .string("qwen3-vl-2b"),
            "messages": .array([.object([
                "role": .string("user"),
                "content": .array([
                    .object(["type": .string("image_url"),
                             "image_url": .object(["url": .string("data:image/png;base64," + png.base64EncodedString())])]),
                    .object(["type": .string("text"), "text": .string("What is this?")]),
                ]),
            ])]),
        ])
        let request = try ChatCompletionRequest(json: body)
        #expect(request.messages.count == 1)
        #expect(request.messages[0].content == "What is this?")
        #expect(request.messages[0].images.count == 1)
    }

    @Test func reasoningEffortSwitchesThinking() throws {
        func thinking(_ effort: String) throws -> Bool? {
            try ChatCompletionRequest(json: .object([
                "model": .string("m"), "messages": .array([.object(["role": .string("user"), "content": .string("x")])]),
                "reasoning_effort": .string(effort),
            ])).options.parameters.thinking
        }
        #expect(try thinking("none") == false)
        #expect(try thinking("low") == true)
    }
}
