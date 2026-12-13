public import Aether
public import AetherCore
public import AetherHost
import AetherRuntime
import AetherText
import Foundation

/// Where the server's models come from and how far it may go to get one.
public struct ModelSource: Sendable {
    public var catalog: Catalog
    public var store: ModelStore
    public var host: ModelHost
    public var device: Device
    /// Whether a request may download a model that isn't installed. Off by default: a request should not start a
    /// multi-gigabyte download; install models first (`aether serve --prepare <id>`).
    public var allowDownloads: Bool

    public init(catalog: Catalog = .builtin, store: ModelStore = .shared, host: ModelHost = .shared,
                device: Device = .current, allowDownloads: Bool = false) {
        self.catalog = catalog
        self.store = store
        self.host = host
        self.device = device
        self.allowDownloads = allowDownloads
    }

    /// Resolves `id`, refuses it unless its driver is one of `drivers`, and returns it installed: from the store, or
    /// downloaded when ``allowDownloads`` allows.
    func install(_ id: String, family: String, drivers: Set<DriverID>) async throws -> InstalledBundle {
        let ref: ModelRef
        do {
            ref = try ModelRef.resolve(id, in: catalog, for: device)
        } catch AetherError.unknownModel {
            throw APIError.modelNotFound(id)
        }
        guard drivers.contains(ref.driver) else {
            throw APIError.invalidRequest("'\(id)' is not \(family).", param: "model", code: "model_not_supported")
        }
        if !allowDownloads {
            let capability = try await host.capability(for: ref, store: store, registry: Aether.registry)
            guard capability == .ready else {
                throw APIError(status: 404, type: "invalid_request_error",
                               message: "'\(id)' is not installed here (\(capability)). Run `aether serve --prepare \(id)` "
                                   + "or start the server with --allow-downloads.",
                               param: "model", code: "model_not_installed")
            }
        }
        return try await host.prepare(id, in: catalog, store: store, registry: Aether.registry, device: device)
    }
}

/// Chat on catalog text models (`decoder-lm@1`, `vlm-static-inject@1`) through the source's ``ModelHost``: each
/// request is a host request, so the model is pinned while it replies, stays resident between requests, and unloads
/// when idle, under memory pressure, or to make room for another model. Requests on one model run one at a time, in
/// GPU priority order.
public struct HostedChatBackend: ChatBackend {
    public let source: ModelSource

    public init(source: ModelSource) { self.source = source }

    static let drivers: Set<DriverID> = [.decoderLM, .vlmStaticInject]

    public func validate(model: String) async throws {
        _ = try await bundle(model)
    }

    func bundle(_ model: String) async throws -> InstalledBundle {
        try await source.install(model, family: "a chat model", drivers: Self.drivers)
    }

    public func chat(
        model: String, messages: [ChatMessage], options: ChatOptions, onEvent: (ChatEvent) async throws -> Void
    ) async throws {
        let bundle = try await bundle(model)
        let device = source.device
        try await source.host.withModel(bundle.ref, load: { try await Self.load(bundle, device: device) }) { (generator: Generator) in
            var parameters = options.parameters
            if let schema = options.schema {
                guard generator.supportsStructuredOutput else {
                    throw APIError.unsupported("'\(model)' has no token bytes for structured output.", param: "response_format")
                }
                // As ChatSession's structured replies: thinking only when asked for, and the value constrained after it.
                let thinking = parameters.thinking == true
                parameters.logitsProcessors.append(try await generator.jsonConstraint(schema, allowThinking: thinking))
                parameters.thinking = thinking
            }
            let dialect = parameters.tools.isEmpty ? nil : try ToolDialects.make(generator.profile.toolDialect)
            for try await event in generator.generate(messages, parameters: parameters) {
                switch event {
                case .text(let text): try await onEvent(.text(text))
                case .thinking(let text): try await onEvent(.reasoning(text))
                case .toolCall(let body):
                    // A call the dialect can't read goes out as text rather than failing the reply.
                    if let calls = try? dialect?.parse(body), !calls.isEmpty {
                        try await onEvent(.toolCalls(calls))
                    } else {
                        try await onEvent(.text(body))
                    }
                case .finished(let summary):
                    let finish: ChatFinish = switch summary.stopReason {
                    case .maxTokens, .capacity: .length
                    case .stopToken, .stopSequence: .stop
                    }
                    try await onEvent(.finished(finish, promptTokens: summary.promptTokens, completionTokens: summary.tokens.count))
                }
            }
        }
    }

    /// Loads a chat model's Generator, as `ChatSession(catalog:)` does.
    static func load(_ bundle: InstalledBundle, device: Device) async throws -> Generator {
        let options = DecoderEngine.Options()
        let manifest = try await BundleManifest.loadOrSynthesize(
            bundle, inspectingWith: GraphOptions(computeUnit: .gpu, expectFrequentReshapes: false,
                                                 cachePolicy: options.cachePolicy, cache: options.cache))
        return try await ChatSession.generator(bundle: bundle, manifest: manifest, device: device, engine: options,
                                               gpu: GPUAdmission.shared.owner("text"))
    }
}

/// Lists the source's catalog, each model with where it stands here (``ModelHost/capability(for:store:registry:)``).
public struct HostedModelDirectory: ModelDirectory {
    public let source: ModelSource

    public init(source: ModelSource) { self.source = source }

    public func models() async throws -> [ModelListing] {
        var listings: [ModelListing] = []
        for entry in source.catalog.entries.sorted(by: { $0.id < $1.id }) {
            let capability = try await source.host.capability(
                for: entry.id, in: source.catalog, store: source.store, registry: Aether.registry, device: source.device)
            var listing = ModelListing(id: entry.id, task: entry.task, status: Self.status(capability))
            if case .needsDownload(let bytes) = capability { listing.downloadBytes = bytes }
            listings.append(listing)
        }
        return listings
    }

    static func status(_ capability: ModelCapability) -> String {
        switch capability {
        case .ready: "ready"
        case .needsDownload: "needs_download"
        case .insufficientStorage: "insufficient_storage"
        case .unsupportedDevice: "unsupported_device"
        case .unsupportedDriver: "unsupported_driver"
        }
    }
}
