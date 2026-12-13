public import AetherCore
public import Foundation

/// One HTTP/1.1 request, as ``HTTPRequestParser`` reads it off a connection.
public struct HTTPRequest: Sendable, Hashable {
    public var method: String
    /// The request target's path, without its query (`/v1/models`).
    public var path: String
    /// The query string after `?`, if any (undecoded).
    public var query: String?
    /// Header names lowercased; a repeated header keeps its last value.
    public var headers: [String: String]
    public var body: Data

    public init(method: String, path: String, query: String? = nil, headers: [String: String] = [:], body: Data = Data()) {
        self.method = method
        self.path = path
        self.query = query
        self.headers = Dictionary(headers.map { ($0.key.lowercased(), $0.value) }, uniquingKeysWith: { _, last in last })
        self.body = body
    }

    /// The value of header `name` (any case).
    public func header(_ name: String) -> String? { headers[name.lowercased()] }
}

/// A response: a whole body, or a stream of chunks (server-sent events) sent as they come.
public struct HTTPResponse: Sendable {
    public enum Body: Sendable {
        case data(Data)
        /// Sent without a length; the connection closes after the last chunk. Cancelled if the client goes away.
        case stream(AsyncThrowingStream<Data, any Error>)
    }

    public var status: Int
    public var headers: [(String, String)]
    public var body: Body

    public init(status: Int, headers: [(String, String)] = [], body: Body = .data(Data())) {
        self.status = status
        self.headers = headers
        self.body = body
    }

    /// A JSON response: `value` encoded with sorted keys.
    public static func json(_ value: JSONValue, status: Int = 200) -> HTTPResponse {
        HTTPResponse(status: status, headers: [("Content-Type", "application/json")], body: .data(JSONWire.encode(value)))
    }

    /// A server-sent event stream.
    public static func eventStream(_ events: AsyncThrowingStream<Data, any Error>) -> HTTPResponse {
        HTTPResponse(status: 200, headers: [("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache")],
                     body: .stream(events))
    }

    /// The status line and headers, ending with the blank line. A whole body gets its `Content-Length`; every
    /// response closes the connection after it (`Connection: close`).
    public func head() -> Data {
        var text = "HTTP/1.1 \(status) \(Self.reason(status))\r\n"
        for (name, value) in headers { text += "\(name): \(value)\r\n" }
        if case .data(let data) = body { text += "Content-Length: \(data.count)\r\n" }
        text += "Connection: close\r\n\r\n"
        return Data(text.utf8)
    }

    static func reason(_ status: Int) -> String {
        switch status {
        case 200: "OK"
        case 204: "No Content"
        case 400: "Bad Request"
        case 401: "Unauthorized"
        case 403: "Forbidden"
        case 404: "Not Found"
        case 405: "Method Not Allowed"
        case 409: "Conflict"
        case 413: "Content Too Large"
        case 415: "Unsupported Media Type"
        case 421: "Misdirected Request"
        case 431: "Request Header Fields Too Large"
        case 500: "Internal Server Error"
        case 501: "Not Implemented"
        case 503: "Service Unavailable"
        default: "Status"
        }
    }
}

/// Reads one request from the bytes a connection has received so far. Bodies are length-delimited
/// (`Content-Length`); a chunked request body is refused, as are oversized heads and bodies.
public struct HTTPRequestParser: Sendable {
    public enum Failure: Error, Sendable, Equatable {
        case malformed(String)
        case headTooLarge
        case bodyTooLarge
        case chunkedBody
    }

    public enum Result: Sendable, Equatable {
        /// More bytes are needed.
        case incomplete
        case request(HTTPRequest)
    }

    public var maximumHeadBytes: Int
    public var maximumBodyBytes: Int

    public init(maximumHeadBytes: Int = 64 << 10, maximumBodyBytes: Int = 64 << 20) {
        self.maximumHeadBytes = maximumHeadBytes
        self.maximumBodyBytes = maximumBodyBytes
    }

    public func parse(_ buffer: Data) throws(Failure) -> Result {
        let separator = Data("\r\n\r\n".utf8)
        guard let end = buffer.range(of: separator) else {
            if buffer.count > maximumHeadBytes { throw .headTooLarge }
            return .incomplete
        }
        let headBytes = buffer[buffer.startIndex..<end.lowerBound]
        if headBytes.count > maximumHeadBytes { throw .headTooLarge }
        guard let head = String(data: headBytes, encoding: .utf8) else { throw .malformed("the head is not UTF-8") }
        var lines = head.components(separatedBy: "\r\n")
        let requestLine = lines.removeFirst().split(separator: " ", omittingEmptySubsequences: true)
        guard requestLine.count == 3, requestLine[2].hasPrefix("HTTP/1.") else {
            throw .malformed("bad request line")
        }
        var headers: [String: String] = [:]
        for line in lines where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else { throw .malformed("bad header line") }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            guard !name.isEmpty, !name.contains(" ") else { throw .malformed("bad header name") }
            headers[name] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        if let encoding = headers["transfer-encoding"], encoding.lowercased() != "identity" { throw .chunkedBody }
        var length = 0
        if let value = headers["content-length"] {
            guard let n = Int(value), n >= 0 else { throw .malformed("bad Content-Length") }
            length = n
        }
        if length > maximumBodyBytes { throw .bodyTooLarge }
        let bodyStart = end.upperBound
        guard buffer.endIndex - bodyStart >= length else { return .incomplete }
        let body = Data(buffer[bodyStart..<(bodyStart + length)])
        let target = String(requestLine[1])
        let path: String
        var query: String?
        if let mark = target.firstIndex(of: "?") {
            path = String(target[..<mark])
            query = String(target[target.index(after: mark)...])
        } else {
            path = target
        }
        return .request(HTTPRequest(method: String(requestLine[0]).uppercased(), path: path, query: query,
                                    headers: headers, body: body))
    }
}

/// JSON on the wire: sorted keys, slashes unescaped.
enum JSONWire {
    static func encode(_ value: JSONValue) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return (try? encoder.encode(value)) ?? Data("null".utf8)
    }

    static func text(_ value: JSONValue) -> String { String(decoding: encode(value), as: UTF8.self) }

    /// One server-sent event carrying `value`.
    static func event(_ value: JSONValue) -> Data { Data("data: ".utf8) + encode(value) + Data("\n\n".utf8) }

    static let done = Data("data: [DONE]\n\n".utf8)
}
