// The `aether` command line tool (macOS). `aether serve` runs the OpenAI-compatible local server and `aether mcp`
// the MCP server (AetherServer).
#if os(macOS)
import Aether
import AetherCore
import AetherServer
import Foundation

let usage = """
    usage: aether serve [options]
           aether mcp [options]

    serve: the catalog's models over an OpenAI-compatible HTTP API: /v1/models, /v1/chat/completions,
    /v1/embeddings, /v1/images/generations and /v1/audio/speech.
    mcp: the same models as MCP tools (list_models, chat, generate_image, speak, embed) over stdio,
    for an MCP client to launch. Status goes to standard error.

    options (serve only):
      --host ADDRESS        address to bind (default 127.0.0.1: this machine only)
      --port N              port to listen on (default 8080; 0 picks a free one)
      --api-key KEY         require `Authorization: Bearer KEY` (default: $AETHER_API_KEY, else none)

    options (both):
      --prepare ID          install catalog model ID before serving (repeatable)
      --allow-downloads     let a request download a model that isn't installed
      --store PATH          the model store's folder (default: Application Support/Aether/Models)
      --hf-token TOKEN      Hugging Face token for gated models (default: $HF_TOKEN)
      --phonemizer-command CMD
                            text-to-phoneme command for speech (run with /bin/sh -c: text on
                            stdin, Kokoro phonemes out, one utterance per line; $AETHER_LANGUAGE and
                            $AETHER_BCP47 name the voice's language). Without it, speech takes phonemes only.
      -h, --help            show this help
    """

struct ServeOptions {
    var host = "127.0.0.1"
    var port: UInt16 = 8080
    var apiKey = ProcessInfo.processInfo.environment["AETHER_API_KEY"]
    var prepare: [String] = []
    var allowDownloads = false
    var store: String?
    var token = ProcessInfo.processInfo.environment["HF_TOKEN"]
    var phonemizer: String?
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("aether: \(message)\n".utf8))
    exit(2)
}

func parse(_ arguments: [String]) -> ServeOptions {
    var options = ServeOptions()
    var rest = arguments[...]
    func value(_ flag: String) -> String {
        guard let next = rest.popFirst() else { fail("\(flag) needs a value") }
        return next
    }
    while let argument = rest.popFirst() {
        switch argument {
        case "--host": options.host = value(argument)
        case "--port":
            guard let port = UInt16(value(argument)) else { fail("--port needs a number from 0 to 65535") }
            options.port = port
        case "--api-key": options.apiKey = value(argument)
        case "--prepare": options.prepare.append(value(argument))
        case "--allow-downloads": options.allowDownloads = true
        case "--store": options.store = value(argument)
        case "--hf-token": options.token = value(argument)
        case "--phonemizer-command": options.phonemizer = value(argument)
        case "-h", "--help":
            print(usage)
            exit(0)
        default: fail("unknown option \(argument)\n\n\(usage)")
        }
    }
    return options
}

/// Whether `host` binds only this machine.
func isLoopback(_ host: String) -> Bool {
    ["127.0.0.1", "localhost", "::1", "[::1]"].contains(host.lowercased())
}

/// A status line: to standard output for `serve`, to standard error for `mcp` (whose standard output is the protocol).
nonisolated(unsafe) var statusToStandardError = false

func status(_ line: String) {
    if statusToStandardError {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    } else {
        print(line)
    }
}

/// The model source the options describe, with the `--prepare` models installed.
func makeSource(_ options: ServeOptions) async throws -> (ModelSource, URL) {
    let headers: @Sendable (URL) -> [String: String]
    if let token = options.token { headers = ModelStore.huggingFaceAuthorization(token: token) } else { headers = { _ in [:] } }
    let root = try options.store.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? ModelStore.defaultRoot()
    let source = ModelSource(store: ModelStore(root: root, headers: headers), allowDownloads: options.allowDownloads)

    for id in options.prepare {
        status("preparing \(id)…")
        let last = LastPercent()
        _ = try await Aether.prepare(id, store: source.store, host: source.host, device: source.device) { progress in
            if let percent = last.step(progress) { status("  \(id): \(percent)%") }
        }
        status("  \(id): ready")
    }
    return (source, root)
}

func makeMedia(_ source: ModelSource, _ options: ServeOptions) -> HostedMediaBackend {
    HostedMediaBackend(source: source, phonemizer: options.phonemizer.map { CommandPhonemizer(command: $0) as any SpeechPhonemizer })
}

func mcp(_ options: ServeOptions) async throws {
    statusToStandardError = true
    let (source, root) = try await makeSource(options)
    let server = MCPServer(chat: HostedChatBackend(source: source), media: makeMedia(source, options),
                           directory: HostedModelDirectory(source: source))
    status("aether mcp: serving on stdio (store: \(root.path))")
    try await MCPStdio(server: server).run()
}

func serve(_ options: ServeOptions) async throws {
    let (source, root) = try await makeSource(options)

    let loopback = isLoopback(options.host)
    if !loopback && options.apiKey == nil {
        status("warning: serving on \(options.host) without --api-key: anyone who can reach this port can use your models")
    }
    let router = OpenAIRouter(
        chat: HostedChatBackend(source: source),
        media: makeMedia(source, options),
        directory: HostedModelDirectory(source: source),
        policy: OpenAIRouter.Policy(allowedHosts: loopback ? OpenAIRouter.Policy.loopbackHosts : nil, apiKey: options.apiKey))
    let server = try HTTPServer(host: options.host, port: options.port) { await router.handle($0) }
    let port = try await server.start()
    let shown = options.host.contains(":") && !options.host.hasPrefix("[") ? "[\(options.host)]" : options.host
    status("aether serve: listening on http://\(shown):\(port)/v1 (store: \(root.path))")
    while true { try await Task.sleep(for: .seconds(3600)) }
}

/// Prints install progress at most once per 10 percent.
final class LastPercent: @unchecked Sendable {
    private let lock = NSLock()
    private var last = -1

    func step(_ progress: InstallProgress) -> Int? {
        guard progress.totalBytes > 0 else { return nil }
        let percent = Int(progress.completedBytes * 100 / progress.totalBytes) / 10 * 10
        return lock.withLock {
            guard percent > last else { return nil }
            last = percent
            return percent
        }
    }
}

// Line-buffered, so status lines reach a log file or pipe as they're printed (not only at a flush that a kill skips).
setvbuf(stdout, nil, _IOLBF, 0)
var arguments = Array(CommandLine.arguments.dropFirst())
guard let command = arguments.first else { fail("no command\n\n\(usage)") }
arguments.removeFirst()
switch command {
case "serve":
    do {
        try await serve(parse(arguments))
    } catch {
        fail("\(error)")
    }
case "mcp":
    do {
        try await mcp(parse(arguments))
    } catch {
        fail("\(error)")
    }
case "-h", "--help", "help":
    print(usage)
default:
    fail("unknown command \(command)\n\n\(usage)")
}
#else
print("aether runs on macOS")
#endif
