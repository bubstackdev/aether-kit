public import AetherCore
public import AetherText

/// What a chat request asks of the model, after the OpenAI request is translated.
public struct ChatOptions: Sendable {
    /// Sampling, limits, stops, thinking, tools and GPU priority. Logits processors are the backend's to add.
    public var parameters: GenerationParameters
    /// A JSON schema the reply must hold to (`response_format`), enforced by the JSON-schema constraint.
    public var schema: OutputSchema?

    public init(parameters: GenerationParameters = GenerationParameters(), schema: OutputSchema? = nil) {
        self.parameters = parameters
        self.schema = schema
    }
}

/// Why a reply ended, in OpenAI's terms (tool calls are reported by the router, which sees them).
public enum ChatFinish: String, Sendable, Equatable {
    /// A stop token or stop sequence.
    case stop
    /// `max_tokens` or the context capacity.
    case length
}

/// One event of a chat reply.
public enum ChatEvent: Sendable, Equatable {
    /// Response text (a delta).
    case text(String)
    /// Text inside the model's thinking block (a delta), served as `reasoning_content`.
    case reasoning(String)
    /// Complete tool calls, parsed in the model's dialect.
    case toolCalls([ToolCall])
    /// The end of the reply.
    case finished(ChatFinish, promptTokens: Int, completionTokens: Int)
}

/// Runs chat completions for the server. ``HostedChatBackend`` runs them on catalog models through a `ModelHost`;
/// tests use a scripted one.
public protocol ChatBackend: Sendable {
    /// Checks that `model` can serve chat here now (it exists, is a chat model, and is installed or may be
    /// downloaded), so a streamed request fails with a status code instead of inside its stream.
    func validate(model: String) async throws

    /// Runs `messages` on `model`, handing each event to `onEvent` while the model is held. If `onEvent` throws, the
    /// reply stops and the error is rethrown.
    func chat(
        model: String, messages: [ChatMessage], options: ChatOptions,
        onEvent: (ChatEvent) async throws -> Void
    ) async throws
}

/// One catalog model as `/v1/models` lists it.
public struct ModelListing: Sendable, Equatable {
    public var id: String
    /// The catalog task (`text-generation`, `text-to-image`, …).
    public var task: String
    /// `ready`, `needs_download`, `insufficient_storage`, `unsupported_device` or `unsupported_driver`.
    public var status: String
    /// Bytes still to download, for `needs_download`.
    public var downloadBytes: Int64?

    public init(id: String, task: String, status: String, downloadBytes: Int64? = nil) {
        self.id = id
        self.task = task
        self.status = status
        self.downloadBytes = downloadBytes
    }
}

/// The models the server lists.
public protocol ModelDirectory: Sendable {
    func models() async throws -> [ModelListing]
}
