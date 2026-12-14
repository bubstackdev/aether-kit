import AetherCore
import AetherImage
import AetherServer
import AetherText
import Foundation
import Synchronization
import Testing

@Suite("MCP server")
struct MCPServerTests {
    let backend = ScriptedBackend([.reasoning("hm"), .text("Io, Europa, Ganymede."), .finished(.stop, promptTokens: 9, completionTokens: 6)])
    let media = ScriptedMedia()
    var server: MCPServer { MCPServer(chat: backend, media: media, directory: FixedDirectory(), version: "test") }

    func call(_ method: String, _ params: JSONValue = .object([:]), id: Int = 1) async -> JSONValue? {
        await server.handle(.object(["jsonrpc": .string("2.0"), "id": .int(id), "method": .string(method), "params": params]))
    }

    func tool(_ name: String, _ arguments: [String: JSONValue]) async throws -> JSONValue {
        try #require(await call("tools/call", .object(["name": .string(name), "arguments": .object(arguments)]))?["result"])
    }

    @Test func initializeNegotiatesTheVersion() async throws {
        let result = try #require(await call("initialize", .object([
            "protocolVersion": .string("2025-06-18"), "capabilities": .object([:]),
            "clientInfo": .object(["name": .string("test"), "version": .string("1")]),
        ]))?["result"])
        #expect(result["protocolVersion"] == .string("2025-06-18"))
        #expect(result["capabilities"]?["tools"] != nil)
        #expect(result["serverInfo"]?["name"] == .string("aether"))
        let unknown = await call("initialize", .object(["protocolVersion": .string("1999-01-01")]))
        #expect(unknown?["result"]?["protocolVersion"] == .string(MCPServer.protocolVersions[0]))
    }

    @Test func notificationsGetNoAnswerAndUnknownMethodsAnError() async {
        #expect(await server.handle(.object(["jsonrpc": .string("2.0"), "method": .string("notifications/initialized")])) == nil)
        #expect(await call("ping")?["result"] == .object([:]))
        #expect(await call("resources/list")?["error"]?["code"] == .int(-32601))
        #expect(await server.handle(.object(["id": .int(3)]))?["error"]?["code"] == .int(-32600))
    }

    @Test func listsEveryTool() async throws {
        let tools = try #require(await call("tools/list")?["result"]?["tools"]?.array)
        #expect(Set(tools.compactMap { $0["name"]?.string }) == ["list_models", "chat", "generate_image", "speak", "embed"])
        for tool in tools {
            #expect(tool["inputSchema"]?["type"] == .string("object"))
            #expect(tool["description"]?.string?.isEmpty == false)
        }
        let chatOnly = MCPServer(chat: backend, media: nil, directory: FixedDirectory())
        let bare = try #require(await chatOnly.handle(.object([
            "jsonrpc": .string("2.0"), "id": .int(1), "method": .string("tools/list"),
        ]))?["result"]?["tools"]?.array)
        #expect(bare.compactMap { $0["name"]?.string } == ["list_models", "chat"])
    }

    @Test func chatToolReturnsTheReplyText() async throws {
        let result = try await tool("chat", [
            "model": .string("qwen3-0.6b"), "prompt": .string("Three moons of Jupiter?"), "system": .string("Be brief."),
            "max_tokens": .int(32), "thinking": .bool(false),
        ])
        #expect(result["isError"] == .bool(false))
        #expect(result["content"] == .array([.object(["type": .string("text"), "text": .string("Io, Europa, Ganymede.")])]))
        let sent = try #require(backend.lastCall)
        #expect(sent.messages == [.system("Be brief."), .user("Three moons of Jupiter?")])
        #expect(sent.options.parameters.maxTokens == 32 && sent.options.parameters.thinking == false)
    }

    @Test func toolFailuresAreResultsTheModelSees() async throws {
        let missing = try await tool("chat", ["prompt": .string("x")])
        #expect(missing["isError"] == .bool(true))
        #expect(missing["content"]?.array?.first?["text"]?.string?.contains("model") == true)
        let unknown = try await tool("chat", ["model": .string("nope"), "prompt": .string("x")])
        #expect(unknown["isError"] == .bool(true))
        #expect(await call("tools/call", .object(["name": .string("nothing")]))?["error"]?["code"] == .int(-32602))
    }

    @Test func mediaToolsReturnImageAudioAndVectors() async throws {
        let image = try await tool("generate_image", ["model": .string("sd-turbo"), "prompt": .string("a lighthouse"), "seed": .int(3)])
        let picture = try #require(image["content"]?.array?.first)
        #expect(picture["type"] == .string("image") && picture["mimeType"] == .string("image/png"))
        #expect(media.images.withLock { $0.last?.seed } == 3)

        let audio = try await tool("speak", ["model": .string("kokoro-82m"), "input": .string("həlˈoʊ"), "input_format": .string("phonemes")])
        let sound = try #require(audio["content"]?.array?.first)
        #expect(sound["type"] == .string("audio") && sound["mimeType"] == .string("audio/wav"))
        let wav = try #require(sound["data"]?.string.flatMap { Data(base64Encoded: $0) })
        #expect(wav.starts(with: Data("RIFF".utf8)))

        let vectors = try await tool("embed", ["model": .string("embeddinggemma-300m"), "input": .array([.string("a")]), "dimensions": .int(2)])
        let text = try #require(vectors["content"]?.array?.first?["text"]?.string)
        let decoded = try JSONDecoder().decode([[Double]].self, from: Data(text.utf8))
        #expect(decoded.count == 1 && decoded[0].count == 2)
    }

    @Test func listModelsToolReturnsTheCatalog() async throws {
        let result = try await tool("list_models", [:])
        let text = try #require(result["content"]?.array?.first?["text"]?.string)
        let models = try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
        #expect(models.array?.compactMap { $0["id"]?.string } == ["qwen3-0.6b", "sd-turbo"])
    }
}
