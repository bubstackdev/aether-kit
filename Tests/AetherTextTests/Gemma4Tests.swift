import Foundation
import Testing
@testable import AetherText

struct Gemma4Tests {
    static let id = "gemma-4-e2b"

    static var hasTokenizer: Bool {
        guard let url = try? Lab.bundle(id).url(of: AssetPath(asset: "main", path: "tokenizer/tokenizer.json")) else {
            return false
        }
        return FileManager.default.fileExists(atPath: url.path)
    }

    struct Reference: Decodable {
        struct Case: Decodable {
            let name: String
            let messages: [[String: String]]
            let thinking: Bool?
            let generation: Bool
            let ids: [Int32]
        }
        let cases: [Case]
    }

    @Test(.enabled(if: hasTokenizer))
    func thePackagedTemplateMatchesTransformersAndSupportsEarlierManifests() async throws {
        let url = try #require(Bundle.module.url(forResource: "Fixtures/gemma4-chat-parity", withExtension: "json"))
        let cases = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: url)).cases
        let bundle = try Lab.bundle(Self.id)
        let manifest = try Lab.manifest(Self.id)
        var legacy = manifest
        legacy.tokenizer?.addBos = .renderer
        legacy.tokenizer?.thinking?.toggle = .emitEmpty("<|channel>thought\n<channel|>")
        for manifest in [manifest, legacy] {
            let tokenizer = try await TokenizerAdapter(bundle: bundle, manifest: manifest)
            let renderer = try PromptRenderers.make(manifest: manifest, bundle: bundle, tokenizer: tokenizer)
            #expect(tokenizer.stopTokenIDs == [1, 50, 106])
            for entry in cases {
                let messages = try entry.messages.map { message in
                    let role = try #require(ChatMessage.Role(rawValue: message["role"] ?? ""))
                    return ChatMessage(role, message["content"] ?? "")
                }
                let rendered = try renderer.render(messages, options: .init(
                    thinking: entry.thinking, addGenerationPrompt: entry.generation))
                #expect(rendered.tokens == entry.ids, "\(entry.name)")
                #expect(!rendered.startsInThinking)
            }
            #expect(throws: AetherError.self) {
                try renderer.render([.tool("42", name: "answer")], options: .init())
            }
        }
    }

    @Test func aSpecialTokenInsideAThinkingTagSurvivesDetokenization() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let opener = "<|channel>"
        let closer = "<channel|>"
        let turnEnd = "<turn|>"
        let special = [opener, closer, turnEnd]
        let symbols = special + Array(Set("thought\nprivateFinal!")).sorted().map(String.init) + ["<unk>"]
        let vocabulary = Dictionary(uniqueKeysWithValues: symbols.enumerated().map { ($1, $0) })
        let data: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [], "unk_token": "<unk>"],
            "added_tokens": special.map { ["id": vocabulary[$0]!, "content": $0, "special": true] as [String: Any] },
            "decoder": ["type": "Fuse"],
        ]
        try JSONSerialization.data(withJSONObject: data).write(to: directory.appending(path: "tokenizer.json"))
        try Data(#"{"tokenizer_class":"GemmaTokenizer"}"#.utf8).write(to: directory.appending(path: "tokenizer_config.json"))
        let block = Manifest.Tokenizer(
            source: .dir(AssetPath(asset: "main", path: "tokenizer")), stop: [.text(turnEnd)],
            thinking: .init(open: opener + "thought\n", close: closer))
        let tokenizer = try await TokenizerAdapter(directory: directory, block: block)
        let result = try await TextStreamTests.stream(
            tokenizer.encode(opener + "thought\nprivate" + closer + turnEnd + "Final!", addSpecialTokens: false),
            profile: OutputProfile(manifest: block), decoder: tokenizer)
        #expect(result.reasoning == "private")
        #expect(result.content == "Final!")
    }
}

@Suite("Gemma 4 text and thinking on Core AI", .serialized,
       .enabled(if: ProcessInfo.processInfo.environment["AETHER_GATES"] == "1"))
struct Gemma4GateTests {
    @Test func aConversationAndAThinkingReply() async throws {
        let chat = try await ChatSession.load(
            bundle: Lab.bundle(Gemma4Tests.id), manifest: Lab.manifest(Gemma4Tests.id), device: Lab.mac,
            engine: .init(capacity: 2048),
            configuration: .init(systemPrompt: "Follow the user's instructions and answer briefly.",
                                 parameters: .init(maxTokens: 64, thinking: false)))
        let first = try await reply(chat, "Reply with only the word Cedar.")
        let second = try await reply(chat, "What word did you just say? Reply with only that word.")
        #expect(first.text.lowercased().contains("cedar") && second.text.lowercased().contains("cedar"))
        #expect(first.thinking.isEmpty && second.thinking.isEmpty)
        #expect(second.reused > 0)

        await chat.clearHistory()
        await chat.setConfiguration(.init(parameters: .init(maxTokens: 512, thinking: true)))
        let reasoning = try await reply(chat, "What is 17 times 23? Give the final number.")
        #expect(reasoning.text.contains("391"))
        #expect(!reasoning.thinking.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        #expect(!reasoning.text.contains("<|channel>") && !reasoning.text.contains("<channel|>"))
        print("GATE Gemma 4: two text replies, \(second.reused) tokens reused, thinking delivered separately from the answer")
    }

    private func reply(_ chat: ChatSession, _ prompt: String) async throws -> (text: String, thinking: String, reused: Int) {
        var text = "", thinking = ""
        var summary: GenerationSummary?
        for try await event in await chat.respond(to: prompt) {
            if case .text(let value) = event { text += value }
            if case .thinking(let value) = event { thinking += value }
            if case .finished(let value) = event { summary = value }
        }
        let finished = try #require(summary)
        return (text, thinking, finished.reusedTokens)
    }
}
