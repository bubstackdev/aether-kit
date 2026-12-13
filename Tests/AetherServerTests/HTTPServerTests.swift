import AetherCore
import AetherServer
import Foundation
import Testing

@Suite("HTTP")
struct HTTPServerTests {
    let parser = HTTPRequestParser(maximumHeadBytes: 256, maximumBodyBytes: 16)

    @Test func parsesARequestOnceItsBodyArrives() throws {
        let head = "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 4\r\n\r\n"
        #expect(try parser.parse(Data(head.utf8)) == .incomplete)
        #expect(try parser.parse(Data((head + "{}").utf8)) == .incomplete)
        guard case .request(let request) = try parser.parse(Data((head + "{ }\n").utf8)) else {
            Issue.record("no request")
            return
        }
        #expect(request.method == "POST" && request.path == "/v1/chat/completions" && request.query == "x=1")
        #expect(request.header("content-type") == "application/json")
        #expect(request.body == Data("{ }\n".utf8))
    }

    @Test func refusesWhatItDoesNotServe() {
        #expect(throws: HTTPRequestParser.Failure.chunkedBody) {
            try parser.parse(Data("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n".utf8))
        }
        #expect(throws: HTTPRequestParser.Failure.bodyTooLarge) {
            try parser.parse(Data("POST / HTTP/1.1\r\nContent-Length: 17\r\n\r\n".utf8))
        }
        #expect(throws: HTTPRequestParser.Failure.headTooLarge) {
            try parser.parse(Data(("GET / HTTP/1.1\r\nX: " + String(repeating: "a", count: 300)).utf8))
        }
        #expect(throws: HTTPRequestParser.Failure.self) { try parser.parse(Data("NONSENSE\r\n\r\n".utf8)) }
    }

    @Test func responseHeadCarriesLengthAndClose() {
        let head = String(decoding: HTTPResponse.json(.object(["a": .int(1)])).head(), as: UTF8.self)
        #expect(head.hasPrefix("HTTP/1.1 200 OK\r\n"))
        #expect(head.contains("Content-Type: application/json\r\n"))
        #expect(head.contains("Content-Length: 7\r\n"))
        #expect(head.hasSuffix("Connection: close\r\n\r\n"))
    }

    /// A real loopback round trip through Network.framework and URLSession: a reply, then a stream.
    @Test func servesOverLoopback() async throws {
        let backend = ScriptedBackend([.text("Hi"), .text("!"), .finished(.stop, promptTokens: 3, completionTokens: 2)])
        let router = OpenAIRouter(chat: backend, directory: FixedDirectory())
        let server = try HTTPServer(host: "127.0.0.1", port: 0) { await router.handle($0) }
        let port = try await server.start()
        defer { server.stop() }
        #expect(port != 0)

        let url = try #require(URL(string: "http://127.0.0.1:\(port)/v1/chat/completions"))
        func request(stream: Bool) -> URLRequest {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = Data(#"{"model":"qwen3-0.6b","stream":\#(stream),"messages":[{"role":"user","content":"hello"}]}"#.utf8)
            return request
        }
        let session = URLSession(configuration: .ephemeral)

        let (data, response) = try await session.data(for: request(stream: false))
        #expect((response as? HTTPURLResponse)?.statusCode == 200)
        let reply = try JSONDecoder().decode(JSONValue.self, from: data)
        #expect(reply["choices"]?.array?.first?["message"]?["content"] == .string("Hi!"))

        let (bytes, streamed) = try await session.bytes(for: request(stream: true))
        #expect((streamed as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Type") == "text/event-stream")
        var lines: [String] = []
        for try await line in bytes.lines where line.hasPrefix("data: ") { lines.append(String(line.dropFirst(6))) }
        #expect(lines.last == "[DONE]")
        #expect(lines.count == 5)  // role, "Hi", "!", finish, [DONE]

        let (_, models) = try await session.data(from: try #require(URL(string: "http://127.0.0.1:\(port)/v1/models")))
        #expect((models as? HTTPURLResponse)?.statusCode == 200)
    }
}
