// Aether: the umbrella product. It re-exports the task modules and adds the one-call ops (DESIGN.md §10, M6).
@_exported public import AetherText
@_exported public import AetherVision
@_exported public import AetherImage
@_exported public import AetherSpeech
@_exported public import AetherVideo
@_exported public import AetherEmbeddings
@_exported public import AetherDecide

/// One-call task ops: each resolves a catalog model for the device, installs it into the store if needed (a model of
/// another family, or whose driver isn't linked, is refused before anything downloads), loads it through the
/// ``ModelHost`` and runs the request. The host keeps the model between calls and unloads it when it has been idle a
/// while, under memory pressure, or to make room for another model.
///
/// ```swift
/// let image = try await Aether.generateImage(ImageRequest(prompt: "a lighthouse at dusk", seed: 7, steps: 4))
/// let vectors = try await Aether.embed(["Mars is the Red Planet."], role: .document)
/// let chat = try await ChatSession(catalog: "qwen3-0.6b")
/// ```
///
/// Every op takes the `store` (default ``ModelStore/shared``), `host` (default ``ModelHost/shared``) and `device` to use;
/// pass a store with a token for a gated model (`embeddinggemma-300m`, `krea-2-turbo-realism`).
public enum Aether {
    /// Every driver the umbrella links: text, image, speech, video, vision and embeddings.
    public static let registry: Registry = Registry.text.merging(.image).merging(.speech).merging(.video)
        .merging(.vision).merging(.embeddings)

    /// Where catalog model `id` stands on `device`: see ``ModelHost/capability(for:in:store:registry:device:)``.
    public static func capability(
        of id: String, store: ModelStore = .shared, host: ModelHost = .shared, device: Device = .current
    ) async throws -> ModelCapability {
        try await host.capability(for: id, store: store, registry: registry, device: device)
    }

    /// Prefetches catalog model `id` so the first op doesn't wait for the download: see
    /// ``ModelHost/prepare(_:in:store:registry:device:progress:)``.
    @discardableResult
    public static func prepare(
        _ id: String, store: ModelStore = .shared, host: ModelHost = .shared, device: Device = .current,
        progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> InstalledBundle {
        try await host.prepare(id, store: store, registry: registry, device: device, progress: progress)
    }

    // MARK: - Ops

    /// Generates an image with `model`: `sd-turbo` (the default), `flux2-klein-4b`, or a Krea 2 model, which needs
    /// your `filter` (the Krea 2 Community License requires one; what it allows is your responsibility).
    public static func generateImage(
        _ request: ImageRequest, model: String = "sd-turbo", filter: (any ContentFilter)? = nil,
        store: ModelStore = .shared, host: ModelHost = .shared, device: Device = .current,
        progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> GeneratedImage {
        let bundle = try await install(model, family: "an image model", drivers: [.latentDiffusion, .flux2Klein, .krea2],
                                       store: store, host: host, device: device, progress: progress)
        let options = LoadOptions(device: device)
        switch bundle.ref.driver {
        case .latentDiffusion:
            return try await Registry.image.withModel(bundle, as: LatentDiffusionDriver.self, options: options, host: host) {
                try await $0.generate(request)
            }
        case .flux2Klein:
            return try await Registry.image.withModel(bundle, as: Flux2KleinDriver.self, options: options, host: host) {
                try await $0.generate(request)
            }
        default:
            guard let filter else {
                throw AetherError.unsupportedOperation("\(model) generates only with a ContentFilter (pass filter:)")
            }
            return try await Registry.image.withModel(
                bundle, as: Krea2Driver.self, options: options, host: host, make: { try await $0.pipeline(filter: filter) }
            ) { try await $0.generate(request) }
        }
    }

    /// Speaks `text` with `model` (default `kokoro-82m`): your `phonemizer` turns it into phonemes (no GPL G2P ships),
    /// and each segment it returns is synthesized in order.
    public static func speak(
        _ text: String, phonemizer: any SpeechPhonemizer, _ request: SpeechRequest = SpeechRequest(),
        model: String = "kokoro-82m", store: ModelStore = .shared, host: ModelHost = .shared, device: Device = .current,
        progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> [KokoroSpeech] {
        let bundle = try await install(model, family: "a speech model", drivers: [.kokoro], store: store, host: host,
                                       device: device, progress: progress)
        return try await Registry.speech.withModel(bundle, as: KokoroDriver.self, options: LoadOptions(device: device), host: host) {
            try await $0.synthesize(text: text, phonemizer: phonemizer, request)
        }
    }

    /// Transcribes `audio` with `model` (default `parakeet-tdt-0.6b-v3`, 25 European languages): text with word times.
    /// Any length up to the input's `maximumDuration`; audio past one 40.96 s window runs in overlapping windows.
    public static func transcribe(
        _ audio: AudioInput, _ request: TranscriptionRequest = TranscriptionRequest(),
        model: String = "parakeet-tdt-0.6b-v3", store: ModelStore = .shared, host: ModelHost = .shared,
        device: Device = .current, progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> Transcript {
        let bundle = try await install(model, family: "a speech recognition model", drivers: [.tdtTranscriber], store: store,
                                       host: host, device: device, progress: progress)
        return try await Registry.speech.withModel(
            bundle, as: TDTTranscriberDriver.self, options: LoadOptions(device: device), host: host
        ) { try await $0.transcript(audio, request) }
    }

    /// Embeds `texts` as `role` (`.query` or `.document`) with `model` (default `embeddinggemma-300m`, a gated repo:
    /// pass a store with your Hugging Face token). Compare the vectors with `similarity(_:)`.
    public static func embed(
        _ texts: [String], role: EmbeddingRole, model: String = "embeddinggemma-300m", store: ModelStore = .shared,
        host: ModelHost = .shared, device: Device = .current, progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> [Embedding] {
        let bundle = try await install(model, family: "a text embedding model", drivers: [.textEmbedder], store: store,
                                       host: host, device: device, progress: progress)
        return try await Registry.embeddings.withModel(
            bundle, as: TextEmbedderDriver.self, options: LoadOptions(device: device), host: host
        ) { try await $0.embed(texts, role: role) }
    }

    /// Detects objects in `image` with `model`: `rf-detr-nano` (the default), `rf-detr-seg-nano` (with instance
    /// masks) or `yolox-s`. Boxes are normalized in the source image.
    public static func detect(
        _ image: ImageInput, _ request: DetectionRequest = DetectionRequest(), model: String = "rf-detr-nano",
        store: ModelStore = .shared, host: ModelHost = .shared, device: Device = .current,
        progress: (@Sendable (InstallProgress) -> Void)? = nil
    ) async throws -> [Detection] {
        let bundle = try await install(model, family: "an object detector", drivers: [.detectorDetr, .detectorDense],
                                       store: store, host: host, device: device, progress: progress)
        let options = LoadOptions(device: device)
        if bundle.ref.driver == .detectorDense {
            return try await Registry.vision.withModel(bundle, as: DenseDetectorDriver.self, options: options, host: host) {
                try await $0.detect(image, request)
            }
        }
        return try await Registry.vision.withModel(bundle, as: DetrDetectorDriver.self, options: options, host: host) {
            try await $0.detect(image, request)
        }
    }

    /// Resolves `id`, refuses it unless its driver is one of `drivers` (before anything downloads), and installs it.
    static func install(
        _ id: String, family: String, drivers: Set<DriverID>, store: ModelStore, host: ModelHost, device: Device,
        progress: (@Sendable (InstallProgress) -> Void)?
    ) async throws -> InstalledBundle {
        let ref = try ModelRef.resolve(id, for: device)
        guard drivers.contains(ref.driver) else {
            throw AetherError.manifestMismatch(
                field: "driver", expected: "\(family) (\(drivers.map(\.description).sorted().joined(separator: ", ")))",
                found: "\(ref.driver) for \(id)")
        }
        return try await host.prepare(id, store: store, registry: registry, device: device, progress: progress)
    }
}
