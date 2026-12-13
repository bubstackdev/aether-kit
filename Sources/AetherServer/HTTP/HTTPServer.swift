import Foundation
import Network

/// A small HTTP/1.1 server on Network.framework: one request per connection (every response closes it), whole bodies
/// or streamed ones (server-sent events). A client that closes its connection cancels the request it was waiting on,
/// so an abandoned generation stops.
public final class HTTPServer: Sendable {
    public typealias Handler = @Sendable (HTTPRequest) async -> HTTPResponse

    private let listener: Unchecked<NWListener>
    private let queue = DispatchQueue(label: "aether.serve.http")
    private let parser: HTTPRequestParser
    private let handler: Handler

    /// A server bound to `host` (an address or name; `127.0.0.1` keeps it on this machine) and `port` (0 picks a free
    /// one, which ``start()`` returns).
    public init(host: String, port: UInt16, parser: HTTPRequestParser = HTTPRequestParser(), handler: @escaping Handler) throws {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true
        let endpointPort = port == 0 ? NWEndpoint.Port.any : (NWEndpoint.Port(rawValue: port) ?? .any)
        parameters.requiredLocalEndpoint = .hostPort(host: NWEndpoint.Host(host), port: endpointPort)
        listener = Unchecked(try NWListener(using: parameters))
        self.parser = parser
        self.handler = handler
    }

    /// Starts accepting connections and returns the port once the listener is ready.
    public func start() async throws -> UInt16 {
        let listener = self.listener
        let queue = self.queue
        let parser = self.parser
        let handler = self.handler
        listener.value.newConnectionHandler = { connection in
            let connection = Unchecked(connection)
            Task { await Self.serve(connection, queue: queue, parser: parser, handler: handler) }
        }
        return try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<UInt16, any Error>) in
            let once = Once()
            listener.value.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    if once.claim() { continuation.resume(returning: listener.value.port?.rawValue ?? 0) }
                case .failed(let error):
                    if once.claim() { continuation.resume(throwing: error) }
                case .cancelled:
                    if once.claim() { continuation.resume(throwing: CancellationError()) }
                default:
                    break
                }
            }
            listener.value.start(queue: queue)
        }
    }

    /// Stops accepting connections. Requests in flight run to their end.
    public func stop() { listener.value.cancel() }

    // MARK: - Connections

    private static func serve(_ connection: Unchecked<NWConnection>, queue: DispatchQueue, parser: HTTPRequestParser,
                              handler: @escaping Handler) async {
        connection.value.start(queue: queue)
        defer { connection.value.cancel() }
        var buffer = Data()
        var parsed: HTTPRequest?
        do {
            while parsed == nil {
                if case .request(let found) = try parser.parse(buffer) {
                    parsed = found
                } else {
                    guard let more = try await receive(connection) else { return }
                    buffer += more
                }
            }
        } catch let failure as HTTPRequestParser.Failure {
            let error: APIError = switch failure {
            case .malformed(let why): .invalidRequest("Malformed request: \(why).")
            case .headTooLarge: APIError(status: 431, type: "invalid_request_error", message: "The request head is too large.")
            case .bodyTooLarge: APIError(status: 413, type: "invalid_request_error", message: "The request body is too large.")
            case .chunkedBody: APIError(status: 501, type: "invalid_request_error", message: "Chunked request bodies are not supported; send Content-Length.")
            }
            try? await send(error.response, on: connection)
            return
        } catch {
            return
        }
        guard let request = parsed else { return }
        // Answer the request, and stop it if the client closes the connection first. Cancelling the connection when
        // the answer is sent ends the watch.
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                let response = await handler(request)
                try? await send(response, on: connection)
                connection.value.cancel()
            }
            group.addTask {
                while let more = try? await receive(connection) {
                    if more.isEmpty { await Task.yield() }
                }
            }
            await group.next()
            group.cancelAll()
            connection.value.cancel()
        }
    }

    /// The next bytes received; nil once the client has closed its side. Throws when the connection fails.
    private static func receive(_ connection: Unchecked<NWConnection>) async throws -> Data? {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data?, any Error>) in
            connection.value.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { data, _, isComplete, error in
                if let data, !data.isEmpty {
                    continuation.resume(returning: data)
                } else if let error {
                    continuation.resume(throwing: error)
                } else if isComplete {
                    continuation.resume(returning: nil)
                } else {
                    continuation.resume(returning: Data())
                }
            }
        }
    }

    private static func send(_ response: HTTPResponse, on connection: Unchecked<NWConnection>) async throws {
        try await write(response.head(), on: connection)
        switch response.body {
        case .data(let data):
            if !data.isEmpty { try await write(data, on: connection) }
        case .stream(let chunks):
            for try await chunk in chunks { try await write(chunk, on: connection) }
        }
    }

    private static func write(_ data: Data, on connection: Unchecked<NWConnection>) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            connection.value.send(content: data, completion: .contentProcessed { error in
                if let error { continuation.resume(throwing: error) } else { continuation.resume() }
            })
        }
    }
}

/// A Network.framework object handed between its queue's callbacks and tasks. Network objects are thread-safe; the
/// wrapper only tells the compiler so.
struct Unchecked<Value>: @unchecked Sendable {
    let value: Value
    init(_ value: Value) { self.value = value }
}

/// A flag that one caller claims.
final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var claimed = false

    func claim() -> Bool {
        lock.withLock {
            defer { claimed = true }
            return !claimed
        }
    }
}
