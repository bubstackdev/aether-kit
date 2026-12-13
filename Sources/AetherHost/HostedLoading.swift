/// A model the host can tell to free its memory. When ``ModelHost`` releases one (idle, memory pressure, eviction or
/// a requested unload) it calls ``unload()`` as well as dropping its reference, so the model's graphs go even if the
/// app kept a reference of its own. Using the model afterwards loads its graphs again, outside the host's accounting.
///
/// Every pipeline a ``HostedDriver`` makes conforms.
public protocol HostedModel: Sendable {
    /// Frees the model's native resources. The next request loads them again.
    func unload() async
}

/// A driver whose loaded model makes the object the host keeps resident: the pipeline, session or engine that holds
/// the graphs. Every family conforms except Krea 2, whose pipeline needs the app's `ContentFilter` (use
/// `Registry.withModel(_:as:options:host:policy:make:_:)` with `make: { try await $0.pipeline(filter: myFilter) }`).
public protocol HostedDriver: ModelDriver {
    associatedtype Hosted: Sendable
    /// The object requests use: `LatentDiffusionModel.pipeline()`, `KokoroModel.session()`, …
    static func makeHosted(_ loaded: Loaded) async throws -> Hosted
}

extension Registry {
    /// Runs `body` with the model in `bundle`, loaded through `host` (DESIGN.md §10): on first use the bundle loads with
    /// `driver` (which must be registered here and named by the manifest) and `make` builds the object `body` gets;
    /// later requests reuse it until the host unloads it (idle, memory pressure, eviction to fit another model, or
    /// ``ModelHost/unload(_:)``). The model is pinned while `body` runs, so it is never evicted under a request.
    ///
    /// The host keeps one model per ``ModelRef``: the first load's `options` and `make` hold until it unloads. Don't
    /// keep the object past `body`; ask the host for it each time, so it can be unloaded and loaded again.
    public func withModel<D: ModelDriver, Model: Sendable, Result>(
        _ bundle: InstalledBundle, as driver: D.Type, options: LoadOptions = LoadOptions(), host: ModelHost = .shared,
        policy: ModelLifecyclePolicy? = nil, make: @escaping @Sendable (D.Loaded) async throws -> Model,
        _ body: (Model) async throws -> Result
    ) async throws -> Result {
        // An unregistered driver fails before anything loads.
        _ = try self.driver(for: D.id)
        return try await host.withModel(bundle.ref, policy: policy, load: { [self] in
            try await make(try await self.load(bundle, as: D.self, options: options))
        }, body)
    }

    /// Runs `body` with the hosted object of `bundle` (a pipeline, session or engine), loaded through `host`: see
    /// ``withModel(_:as:options:host:policy:make:_:)``.
    ///
    /// ```swift
    /// let image = try await Registry.image.withModel(turbo, as: LatentDiffusionDriver.self) { pipeline in
    ///     try await pipeline.generate(ImageRequest(prompt: "a lighthouse at dusk", seed: 7, steps: 4))
    /// }
    /// ```
    public func withModel<D: HostedDriver, Result>(
        _ bundle: InstalledBundle, as driver: D.Type, options: LoadOptions = LoadOptions(), host: ModelHost = .shared,
        policy: ModelLifecyclePolicy? = nil, _ body: (D.Hosted) async throws -> Result
    ) async throws -> Result {
        try await withModel(bundle, as: driver, options: options, host: host, policy: policy, make: { try await D.makeHosted($0) }, body)
    }
}

// The text drivers live in AetherRuntime, below this module: their engine is what the host keeps.
extension DecoderLMDriver: HostedDriver {
    public static func makeHosted(_ loaded: DecoderEngine) -> DecoderEngine { loaded }
}

extension VLMStaticInjectDriver: HostedDriver {
    public static func makeHosted(_ loaded: DecoderEngine) -> DecoderEngine { loaded }
}
