public import AetherHost
public import AetherRuntime
import Foundation

public struct GenerationParameters: Sendable {
    public var maxTokens: Int
    public var sampling: SamplingParameters
    /// Text-level stops, besides the manifest's stop tokens. The matched text is not emitted.
    public var stopSequences: [String]
    /// Thinking on or off; nil leaves the template's default.
    public var thinking: Bool?
    /// Token constraints, intersected, applied to every next-token row on the CPU (structured output plugs in here).
    /// Each one's `accept` runs concurrently with the step whose logits it constrains.
    public var logitsProcessors: [any LogitsProcessor]
    /// Tools the model may call, rendered into the template. Needs a manifest `tokenizer.toolDialect` this build
    /// implements (`hermes-json`, `qwen-xml`); otherwise the request is refused.
    public var tools: [ToolDefinition]
    /// The reply's GPU priority (absent: `.medium`). Keep the job to change it while the reply waits for the GPU.
    public var job: GPUJob?
    /// Speculative decoding with a draft model (off by default). Used without a repetition penalty or a logits
    /// processor, on a text-only prompt, on a target without recurrent state or with checkpoints (a hybrid
    /// ``DecoderEngine``); other replies ignore it, and
    /// ``GenerationSummary/speculation`` stays nil. Greedy replies are the same tokens as without it
    /// (``SpeculativeGreedyDecoder``). Sampled replies come from the same distribution (``SpeculativeSampler``), but a
    /// seed gives other draws than without it. Set it on a value (the frozen initializer has no parameter for it).
    public var speculation: Speculation? = nil

    public init(
        maxTokens: Int = 512, sampling: SamplingParameters = .greedy, stopSequences: [String] = [], thinking: Bool? = nil,
        logitsProcessors: [any LogitsProcessor] = [], tools: [ToolDefinition] = [], job: GPUJob? = nil
    ) {
        self.maxTokens = maxTokens
        self.sampling = sampling
        self.stopSequences = stopSequences
        self.thinking = thinking
        self.logitsProcessors = logitsProcessors
        self.tools = tools
        self.job = job
    }
}

/// Speculative decoding for a reply (``GenerationParameters/speculation``): a small draft model from the target's
/// tokenizer family proposes `draftTokens` tokens a round, and the target checks them in one feed
/// (``SpeculativeGreedyDecoder``).
public struct Speculation: Sendable {
    public var draft: DraftModel
    /// Tokens the draft proposes per round. The default, 3, was the steadiest for qwen3-0.6b drafting for a Qwen3 4B
    /// (SpeculationGateTests).
    public var draftTokens: Int

    public init(draft: DraftModel, draftTokens: Int = 3) {
        self.draft = draft
        self.draftTokens = draftTokens
    }
}

public enum GenerationEvent: Sendable, Equatable {
    /// Response text (deltas).
    case text(String)
    /// Text inside the manifest's thinking tags (deltas).
    case thinking(String)
    /// The raw body of one complete tool call (its dialect is M3's).
    case toolCall(String)
    case finished(GenerationSummary)
}

/// An owned generation. Await completion before releasing resources that the producer may still use.
public struct GenerationRequest: Sendable {
    public let events: AsyncThrowingStream<GenerationEvent, any Error>
    fileprivate let producer: Task<Void, Never>

    /// Signals cancellation of the producer. A native call may still need to return.
    public func cancel() { producer.cancel() }

    /// Waits for the producer to finish native cleanup and release its admission grant.
    public func waitForCompletion() async { await producer.value }
}

public struct GenerationSummary: Sendable, Equatable {
    public enum StopReason: Sendable, Equatable {
        case stopToken(Int32)
        case stopSequence(String)
        case maxTokens
        case capacity
    }

    public var promptTokens: Int
    /// Prompt tokens served from the engine's state (rewind or snapshot) instead of prefilled.
    public var reusedTokens: Int
    /// Every token chosen, including a final stop token.
    public var tokens: [Int32]
    /// Of `tokens`, those inside a thinking block (its tags included).
    public var thinkingTokens: Int
    public var stopReason: StopReason
    public var prefillSeconds: Double
    public var decodeSeconds: Double
    public var decodeMode: String
    /// Rounds, drafted and accepted tokens when the reply decoded speculatively; nil otherwise.
    public var speculation: SpeculationSummary? = nil
}

/// The single decode loop (DESIGN.md §7), shared by ChatSession, the FoundationModels executor and future
/// multimodal front ends. It owns a `LanguageEngine` (``DecoderEngine`` for `decoder-lm@1`) and keeps a token mirror of
/// the engine's state:
/// - attention-only models reuse the longest common prefix by `rewind` (O(1));
/// - models with recurrent state reuse the live state when the new prompt extends it, else the longest snapshot the
///   prompt starts with, its images included (each snapshot records the pictures fed before its end, by content):
///   the last text prompt's, at the end of its rendered history and at its end (with its last logits); the last
///   prompt with images', at the end of the turn holding its last image; or the one at the end of the system turn (the
///   system prompt and tools), which outlives conversations; else start over. A prompt binds its images before a
///   restore, and the tower encodes only those the engine doesn't already hold, so a request that repeats a picture
///   and the text before it (an outfit describer asking several questions about one picture) skips the tower and
///   that prefill.
/// With thinking off, past assistant turns render with the empty thinking block the generation prompt fed
/// (``RenderOptions/preserveThinking``), so the next turn's prompt extends the state the reply left.
///
/// Plain greedy decoding with no logits processor runs on the engine's pipelined GPU path; anything else feeds one
/// token at a time and samples on the CPU. Each request (prefill and decode of one reply) holds one GPU grant from
/// ``gpu`` (by default ``GPUAdmission/shared``) and requests are served one at a time: in GPU priority order
/// (`GenerationParameters.job`), in arrival order within a priority.
public actor Generator {
    /// The engine. Cast it (`as? DecoderEngine`) for a backend's own diagnostics; generate only through the Generator,
    /// which keeps its token mirror in step with the engine's state.
    public nonisolated let engine: any LanguageEngine
    /// The GPU admission every request takes before it renders or prefills.
    public nonisolated let gpu: GPUAdmissionOwner
    public nonisolated let decoder: any TokenDecoding
    public nonisolated let renderer: any PromptRenderer
    public nonisolated let stopTokens: Set<Int32>
    public nonisolated let profile: OutputProfile

    private var mirror: [Int32] = []
    /// False once the engine's live state no longer matches `mirror` (an error, or recurrent state that ran ahead).
    private var liveValid = true
    /// Hybrids: the snapshots of the last prompt without images, at the end of its rendered history (the prefix the
    /// next turn's prompt shares) and at its end (with its last logits, for a regenerate).
    private var snapshots: [Snapshot] = []
    /// Hybrids: the snapshot of the last prompt with images at the end of the turn holding its last image (when a
    /// later turn follows; else at the end of its system turn): the next prompt with the same pictures and text up to
    /// there starts from it.
    private var imageSnapshot: Snapshot?
    /// Hybrids: the snapshot at the end of the system turn (the system prompt and tools, through the next turn's
    /// opening) of the last prompt that fed past it without images, or with images only after it and a turn after
    /// the last one (a question about a picture): a new conversation with the same system turn starts there (with or
    /// without images). Kept until such a prompt with another system turn replaces it.
    private var systemSnapshot: Snapshot?

    /// A snapshot, the prompt tokens it holds, its last logits when it ends a prompt, and the images fed before its
    /// end (by content and place: a prompt reuses it only with the same ones there).
    typealias Snapshot = (tokens: [Int32], state: EngineSnapshot, logits: Logits?, images: [ImagePromptPlan.Image])

    /// The most engine snapshots a Generator holds at once (hybrids only): the system turn's, the last image turn's
    /// and the two of the last prompt without images; a snapshot's replacement is taken only once it is released.
    /// What `DecoderEngine.Options.reservedSnapshots` reserves room for by default; size another engine's memory the
    /// same way.
    public static let maxSnapshots = 4
    /// One request at a time, in arrival order (after the GPU grant).
    private nonisolated let gate = SerialGate()
    /// How many requests wait for the running one's turn to end (tests observe a request reaching the queue).
    nonisolated var waitingRequests: Int { gate.waiting }
    /// The vocabulary indexed for JSON constraints, built on the first structured request (63 ms for Qwen3 in 0.0.x).
    private var jsonVocabulary: JSONVocabulary?

    public init(
        engine: any LanguageEngine, decoder: any TokenDecoding, renderer: any PromptRenderer, stopTokens: Set<Int32>,
        profile: OutputProfile, gpu: GPUAdmissionOwner = GPUAdmission.shared.owner("text")
    ) {
        self.engine = engine
        self.gpu = gpu
        self.decoder = decoder
        self.renderer = renderer
        self.stopTokens = stopTokens
        self.profile = profile
    }

    /// The prompt tokens the engine currently holds (diagnostics and tests).
    public var mirroredTokens: [Int32] { mirror }
    /// The engine snapshots held between requests, the system turn's included (tests).
    var heldSnapshots: (count: Int, systemTokens: Int?, imageTokens: Int?) {
        (snapshots.count + (systemSnapshot == nil ? 0 : 1) + (imageSnapshot == nil ? 0 : 1), systemSnapshot?.tokens.count,
         imageSnapshot?.tokens.count)
    }

    /// Renders `messages` and generates. Cancelling the consuming task stops the decode and leaves the engine
    /// consistent.
    /// User turns may carry images (``ChatMessage/images``) for an engine that takes them
    /// (``ImageConditionedEngine``); they're prepared on the CPU before the request waits for the GPU, and a request with
    /// images for a model that takes none is refused (`unsupportedOperation`).
    public nonisolated func generate(_ messages: [ChatMessage], parameters: GenerationParameters = GenerationParameters())
        -> AsyncThrowingStream<GenerationEvent, any Error>
    {
        startGeneration(messages, parameters: parameters).events
    }

    /// Renders and generates as ``generate(_:parameters:)``, with an explicit producer lifetime for hosts that
    /// must cancel and join native work before releasing a cross-process lease.
    public nonisolated func startGeneration(
        _ messages: [ChatMessage], parameters: GenerationParameters = GenerationParameters()
    ) -> GenerationRequest {
        stream(job: parameters.job, images: messages.flatMap(\.images)) { generator, continuation, images in
            if !parameters.tools.isEmpty { _ = try ToolDialects.make(generator.profile.toolDialect) }
            // Thinking off: past turns keep the empty block the generation prompt fed, so they render as they were fed.
            let options = RenderOptions(thinking: parameters.thinking, tools: parameters.tools, preserveThinking: parameters.thinking == false)
            let rendered = try generator.renderer.render(messages, options: options)
            // The history alone (no generation prompt): where the next turn's prompt will diverge from this one. Only a
            // recurrent model uses it (to snapshot there); an attention-only model reuses any common prefix.
            var boundaries = Boundaries()
            if generator.engine.hasRecurrentState {
                var historyOptions = options
                historyOptions.addGenerationPrompt = false
                let history = try generator.renderer.render(messages, options: historyOptions).tokens
                boundaries.history = rendered.tokens.starts(with: history) && history.count < rendered.tokens.count ? history.count : nil
                boundaries.system = Self.systemBoundary(messages, rendered: rendered.tokens, renderer: generator.renderer, options: historyOptions)
                // The end of the turn holding the last image, when a later turn follows it.
                if let last = messages.lastIndex(where: { !$0.images.isEmpty }), last < messages.count - 1,
                   let through = try? generator.renderer.render(Array(messages[...last]), options: historyOptions).tokens,
                   rendered.tokens.starts(with: through), through.count < rendered.tokens.count {
                    boundaries.images = through.count
                }
            }
            try await generator.run(rendered, parameters, continuation, boundaries: boundaries, images: images)
        }
    }

    /// Where a hybrid snapshots a prompt on the way (``prepare``): the end of its rendered history, of its system turn
    /// and of the turn holding its last image. In rendered tokens (one placeholder per image) until ``inPlan(_:)``.
    struct Boundaries {
        var history: Int?
        var system: Int?
        var images: Int?

        /// The same places in `plan`'s tokens, where each image's placeholder is its rows.
        func inPlan(_ plan: ImagePromptPlan?) -> Boundaries {
            guard let plan, !plan.images.isEmpty else { return self }
            func map(_ i: Int?) -> Int? {
                guard let i else { return nil }
                var shift = 0
                for image in plan.images where image.start - shift < i { shift += image.count - 1 }
                return i + shift
            }
            return Boundaries(history: map(history), system: map(system), images: map(images))
        }
    }

    /// The end of the system turn in `rendered`: the system messages and tools, through the opening of the first
    /// other turn. Found as the common prefix with the system messages and an empty user turn, so it is the
    /// template's own rendering; nil without a system turn, or when that render fails. Only a prefix the snapshot's
    /// tokens match is ever restored, so a short or long guess costs reuse, never correctness.
    static func systemBoundary(
        _ messages: [ChatMessage], rendered: [Int32], renderer: any PromptRenderer, options: RenderOptions
    ) -> Int? {
        let system = messages.prefix { $0.role == .system }
        guard !system.isEmpty || !options.tools.isEmpty, system.count < messages.count else { return nil }
        guard let probe = try? renderer.render(Array(system) + [.user("")], options: options).tokens else { return nil }
        let n = commonPrefix(probe, rendered)
        return n > 0 && n < probe.count ? n : nil
    }

    /// Generates from prompt tokens already rendered.
    public nonisolated func generate(prompt: RenderedPrompt, parameters: GenerationParameters = GenerationParameters())
        -> AsyncThrowingStream<GenerationEvent, any Error>
    {
        stream(job: parameters.job, images: []) { generator, continuation, _ in
            try await generator.run(prompt, parameters, continuation)
        }.events
    }

    /// Generates from prompt tokens already rendered with one image placeholder per image (the chat template's
    /// `<|vision_start|><|image_pad|><|vision_end|>` for Qwen3-VL), the images in the same order. The engine must take
    /// images (``ImageConditionedEngine``).
    public nonisolated func generate(
        prompt: RenderedPrompt, images: [ChatImage], parameters: GenerationParameters = GenerationParameters()
    ) -> AsyncThrowingStream<GenerationEvent, any Error> {
        stream(job: parameters.job, images: images) { generator, continuation, prepared in
            try await generator.run(prompt, parameters, continuation, images: prepared)
        }.events
    }

    /// The image contract of the engine, nil when it takes no images.
    public nonisolated var imageInput: ImageInputSpec? { (engine as? any ImageConditionedEngine)?.imageInput }

    /// Reloads a ``DecoderEngine`` whose model retained more than its budget (``DecoderEngine/reloadIfRetainedPastBudget()``).
    /// A failed reload is not the request's failure: the engine loads its graphs again at the next feed.
    private func reloadIfRetainedPastBudget() async {
        guard let engine = engine as? DecoderEngine else { return }
        _ = try? await engine.reloadIfRetainedPastBudget()
    }

    /// The CPU half of a request's images, off the actor, before the GPU grant.
    @concurrent nonisolated static func prepare(_ images: [ChatImage], spec: ImageInputSpec?) async throws -> [PreparedPromptImage] {
        guard !images.isEmpty else { return [] }
        guard let spec else { throw AetherError.unsupportedOperation("this model takes no images") }
        guard images.count <= spec.maxImages else {
            throw AetherError.generation(.invalidParameters("\(images.count) images; this model takes at most \(spec.maxImages) per context"))
        }
        var out: [PreparedPromptImage] = []
        for image in images {
            try Task.checkCancellation()
            out.append(try image.prepared(for: spec))
        }
        return out
    }

    private nonisolated func stream(
        job: GPUJob?, images: [ChatImage],
        _ body: @escaping @Sendable (isolated Generator, AsyncThrowingStream<GenerationEvent, any Error>.Continuation,
                                     [PreparedPromptImage]) async throws -> Void
    ) -> GenerationRequest {
        let (stream, continuation) = AsyncThrowingStream.makeStream(of: GenerationEvent.self)
        let spec = imageInput
        let task = Task {
            // Images are decoded and patchified first, on the CPU: the GPU grant covers only GPU work.
            let prepared: [PreparedPromptImage]
            do {
                prepared = try await Self.prepare(images, spec: spec)
            } catch {
                continuation.finish(throwing: error)
                return
            }
            // The GPU before this generator's own turn, so priority also orders this generator's requests. The grant
            // is released after the turn, once the decode's GPU work has joined.
            let grant: GPUAdmissionGrant
            do {
                grant = try await self.gpu.admit(job: job)
            } catch {
                continuation.finish(throwing: error)
                return
            }
            defer { grant.release() }
            do {
                // A request cancelled while it waits for its turn leaves the queue at once: it renders and prefills
                // nothing.
                try await self.gate.withTurn {
                    var failure: (any Error)?
                    do {
                        try await body(self, continuation, prepared)
                    } catch AetherError.runtime(let underlying) where underlying is CancellationError {
                        failure = CancellationError()
                    } catch {
                        failure = error
                    }
                    // The reload budget (docs/VLM.md, V6): after the request's last event, before its stream ends,
                    // inside the turn and the grant, so the next request waits for a reload instead of racing it.
                    await self.reloadIfRetainedPastBudget()
                    if let failure { continuation.finish(throwing: failure) } else { continuation.finish() }
                }
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        return GenerationRequest(events: stream, producer: task)
    }

    // MARK: - Prefix reuse

    /// Brings the engine to `prompt`'s end, reusing what it can. Returns the prompt's last logits and the reused count.
    /// With an image plan, the reuse stops at the first image the engine doesn't hold where the plan places it, and
    /// the plan's images are bound before the prefill.
    private func prepare(
        _ prompt: [Int32], boundaries: Boundaries, images: (plan: ImagePromptPlan, prepared: [PreparedPromptImage], engine: any ImageConditionedEngine)? = nil
    ) async throws -> (Logits, Int) {
        if engine.hasRecurrentState { return try await prepareRecurrent(prompt, boundaries: boundaries, images: images) }
        let lcp = liveValid ? Self.commonPrefix(mirror, prompt) : 0
        var keep = min(lcp, prompt.count - 1)
        if let images { keep = min(keep, images.plan.reusableLimit(bound: await images.engine.boundImages)) }
        try await engine.rewind(to: keep)
        mirror = Array(prompt.prefix(keep))
        if let images {
            do {
                try await images.engine.bindImages(images.plan, prepared: images.prepared)
            } catch {
                // A failed bind leaves no image bound, and the engine refuses to feed on a state that holds
                // images: start the next request from an empty state.
                try? await engine.reset()
                mirror = []
                throw error
            }
        }
        let logits = try await engine.prefill(Array(prompt[keep...]), logits: .last)!
        mirror = prompt
        return (logits, keep)
    }

    /// ``prepare`` for a model with recurrent state, which can't be rewound: the live state when the prompt extends
    /// what the engine fed (and every image the engine holds is still the plan's at the same place), else the longest
    /// snapshot the prompt starts with whose images fed before its end are the plan's there, else an empty state. The
    /// plan's images are bound first (the tower encodes only those the engine doesn't hold at their slots; a prompt
    /// without images unbinds them), then the snapshot restored, then the rest fed, with snapshots taken on the way.
    private func prepareRecurrent(
        _ prompt: [Int32], boundaries: Boundaries, images: (plan: ImagePromptPlan, prepared: [PreparedPromptImage], engine: any ImageConditionedEngine)?
    ) async throws -> (Logits, Int) {
        let planImages = images?.plan.images ?? []
        let bound = await images?.engine.boundImages ?? []
        let ahead = await engine.stateRanAhead
        let live = liveValid && !ahead && !mirror.isEmpty && mirror.count < prompt.count && prompt.starts(with: mirror)
            && (images.map { mirror.count <= $0.plan.reusableLimit(bound: bound) } ?? true)
        func fed(_ images: [ImagePromptPlan.Image], before end: Int) -> [ImagePromptPlan.Image] { images.filter { $0.start < end } }
        func usable(_ snap: Snapshot) -> Bool {
            snap.tokens.count <= prompt.count && prompt.starts(with: snap.tokens) && (snap.tokens.count < prompt.count || snap.logits != nil)
                && snap.images == fed(planImages, before: snap.tokens.count)
        }
        var best = (snapshots + [imageSnapshot, systemSnapshot].compactMap { $0 }).filter(usable).max { $0.tokens.count < $1.tokens.count }
        func bind() async throws {
            guard let images else { return }
            do {
                try await images.engine.bindImages(images.plan, prepared: images.prepared)
            } catch {
                // A failed bind leaves no image bound, and the engine refuses to feed on a state that held images:
                // start the next request from an empty state.
                try? await engine.reset()
                mirror = []
                throw error
            }
        }
        var reused = 0
        var stored: Logits?
        if live, mirror.count >= best?.tokens.count ?? 0 {
            reused = mirror.count
            if !planImages.isEmpty || !bound.isEmpty { try await bind() }
        } else if let snap = best {
            // Bind first: the restore checks the images fed before the snapshot's end are bound as they were.
            if !planImages.isEmpty || !bound.isEmpty { try await bind() }
            try await engine.restore(snap.state)
            reused = snap.tokens.count
            stored = snap.logits
        } else {
            try await engine.reset()  // also unbinds every image
            if !planImages.isEmpty { try await bind() }
        }
        best = nil
        mirror = Array(prompt.prefix(reused))
        let logits: Logits
        if reused == prompt.count, let stored {
            logits = stored
        } else {
            var at = reused
            // On the way: a prompt without images snapshots the end of its system turn and of its history; one with
            // images the end of the turn holding its last image, or without a later turn the end of its system turn
            // (so its requests don't replace the text prompts' system turn). A prompt with images and a later turn
            // (a question about a picture) also snapshots the end of its system turn when no image comes before it:
            // its image snapshot ends past the picture, so the next picture with the same instructions would prefill
            // the whole system turn again (lab #43: ~900 tokens, ~2 s on the 27B, per outfit picture). Each replaces
            // the one it supersedes, released first.
            let systemFirst = boundaries.system.map { end in planImages.allSatisfy { $0.start >= end } } ?? false
            let stops: [(Int?, Int)] = planImages.isEmpty
                ? [(boundaries.system, 0), (boundaries.history, 2)]
                : boundaries.images != nil && systemFirst ? [(boundaries.system, 0), (boundaries.images, 1)]
                : [(boundaries.images ?? boundaries.system, 1)]
            for case let (end?, kind) in stops.sorted(by: { ($0.0 ?? 0) < ($1.0 ?? 0) }) where end > at && end < prompt.count {
                _ = try await engine.prefill(Array(prompt[at..<end]), logits: .none)
                at = end
                mirror = Array(prompt.prefix(end))
                let images = fed(planImages, before: end)
                switch kind {
                case 0:
                    systemSnapshot = nil
                    systemSnapshot = (mirror, try await engine.snapshot(), nil, images)
                case 1:
                    imageSnapshot = nil
                    imageSnapshot = (mirror, try await engine.snapshot(), nil, images)
                default:
                    // It replaces the reused one, a shorter prefix of this prompt.
                    snapshots = []
                    snapshots = [(mirror, try await engine.snapshot(), nil, images)]
                }
            }
            logits = try await engine.prefill(Array(prompt[at...]), logits: .last)!
        }
        mirror = prompt
        // DESIGN §6.2: a snapshot at the end of each prompt without images replaces partial rewind on hybrids. The
        // previous one goes unless this prompt's history ends there.
        if planImages.isEmpty {
            let history = boundaries.history.map { Array(prompt.prefix($0)) }
            snapshots = snapshots.filter { $0.tokens == history }
            snapshots.append((prompt, try await engine.snapshot(), logits, []))
        }
        return (logits, reused)
    }

    static func commonPrefix(_ a: [Int32], _ b: [Int32]) -> Int {
        var n = 0
        while n < a.count, n < b.count, a[n] == b[n] { n += 1 }
        return n
    }

    // MARK: - Constraints

    /// A JSON-schema constraint for this model (structured output). With `allowThinking`, the reply may open a
    /// thinking block first and is constrained from its close tag on; a prompt that already opened one (a template
    /// that can't switch thinking off) is handled either way. Needs a byte-level tokenizer (``TokenBytes``).
    public func jsonConstraint(_ schema: OutputSchema, allowThinking: Bool = false) throws -> JSONSchemaConstraint {
        guard let bytes = decoder.tokenBytes else {
            throw AetherError.unsupportedOperation("structured output needs a byte-level tokenizer (no token byte table)")
        }
        let tag = profile.thinkingTag
        let open = tag.flatMap { decoder.tokenID($0.open) }, close = tag.flatMap { decoder.tokenID($0.close) }
        if jsonVocabulary == nil {
            jsonVocabulary = JSONVocabulary(bytes: bytes, headRows: engine.vocab, excluded: Set([open, close].compactMap { $0 }.map(Int.init)))
        }
        let reasoning = open.flatMap { open in close.map { JSONSchemaConstraint.Reasoning(open: open, close: $0) } }
        return try JSONSchemaConstraint(schema: schema, vocabulary: jsonVocabulary!, stopTokenIDs: stopTokens, reasoning: reasoning,
                                        allowThinking: allowThinking)
    }

    /// Whether structured output can run here (a byte-level tokenizer).
    public nonisolated var supportsStructuredOutput: Bool { decoder.tokenBytes != nil }

    /// The first constraint, from every processor (run beside the prefill).
    nonisolated static func begin(_ processors: [any LogitsProcessor], _ prompt: [Int32], base: TokenConstraint) async throws -> TokenConstraint {
        var constraint = base
        for processor in processors { constraint = constraint.intersection(try await processor.begin(prompt: prompt)) }
        return constraint
    }

    /// The constraint after `token`, from every processor (run beside the step that feeds `token`).
    nonisolated static func accept(_ processors: [any LogitsProcessor], _ token: Int32, base: TokenConstraint) async throws -> TokenConstraint {
        var constraint = base
        for processor in processors { constraint = constraint.intersection(try await processor.accept(token)) }
        return constraint
    }

    // MARK: - The loop

    /// Feeds the draft model the prompt; a failure is left to the first round (the draft resyncs there).
    nonisolated static func prefillDraft(_ speculation: Speculation?, _ prompt: [Int32]) async {
        guard let speculation else { return }
        try? await speculation.draft.prefill(prompt)
    }

    private func run(
        _ rendered: RenderedPrompt, _ parameters: GenerationParameters,
        _ continuation: AsyncThrowingStream<GenerationEvent, any Error>.Continuation, boundaries: Boundaries = Boundaries(),
        images prepared: [PreparedPromptImage] = []
    ) async throws {
        // A model that takes images plans every prompt (a text-only one restores the text-only statics); the prompt is
        // then fed with its image tokens as extension ids, and samplers and constraints see the placeholder id there.
        var imaging: (plan: ImagePromptPlan, prepared: [PreparedPromptImage], engine: any ImageConditionedEngine)?
        if let conditioned = engine as? any ImageConditionedEngine, let spec = conditioned.imageInput {
            imaging = (try ImagePromptPlan(rendered: rendered.tokens, images: prepared, spec: spec), prepared, conditioned)
        } else if !prepared.isEmpty {
            throw AetherError.unsupportedOperation("this model takes no images")
        }
        let prompt = imaging?.plan.tokens ?? rendered.tokens
        let history = imaging?.plan.placeholderTokens ?? prompt
        guard !prompt.isEmpty else { throw AetherError.unsupportedOperation("an empty prompt") }
        try parameters.sampling.validate()
        let clock = ContinuousClock()
        let t0 = clock.now
        let position = await engine.position
        liveValid = liveValid && mirror.count == position
        let processors = parameters.logitsProcessors
        let pipelined = parameters.sampling.isPlainGreedy && processors.isEmpty
        // Random sampling never picks the padding rows of a head wider than the tokenizer (Qwen3: 151,936 rows,
        // 151,669 tokens); greedy never does in practice.
        let vocab = engine.vocab
        var base = TokenConstraint.unconstrained
        if !parameters.sampling.isGreedy, let count = decoder.tokenBytes?.count, count < vocab {
            base = .allowed(TokenSet(range: 0..<count, vocabularySize: vocab))
        }
        let (logits, reused): (Logits, Int)
        var constraint = base
        // A draft model takes the prompt beside the target's prefill (a failure there only costs speculation's first
        // round a prefill: the draft resyncs then).
        // Speculation takes plain greedy and plain sampling (no penalty, no processor) of a text prompt.
        let speculable = processors.isEmpty && parameters.sampling.repetitionPenalty == 1 && imaging == nil
            && (!engine.hasRecurrentState || engine is any RecurrentCheckpointing)
        let speculation = speculable ? parameters.speculation : nil
        do {
            async let first = Self.begin(processors, history, base: base)
            async let drafted: Void = Self.prefillDraft(speculation, prompt)
            (logits, reused) = try await prepare(prompt, boundaries: boundaries.inPlan(imaging?.plan), images: imaging)
            constraint = try await first
            await drafted
        } catch {
            liveValid = false
            mirror = []
            throw error
        }
        let t1 = clock.now

        let tags = Set(profile.tags.flatMap { [$0.open, $0.close] })
        var state = LoopState(
            text: TokenText(decoder: decoder, keepSpecial: tags),
            parser: TagParser(profile: profile, startsInThinking: rendered.startsInThinking,
                              valueOnly: processors.contains { $0.isStructuredOutput }),
            stopper: StopMatcher(parameters.stopSequences), stopTokens: stopTokens, maxTokens: max(1, parameters.maxTokens),
            continuation: continuation)
        var sampler = Sampler(parameters.sampling, prompt: history)
        func choose(_ row: ArraySlice<Float>, _ constraint: TokenConstraint) throws -> Int32 {
            if pipelined { return try Logits.argmax(row) }
            var values = Array(row)
            return try sampler.sample(&values, constraint: constraint)
        }

        var token: Int32
        var stop: Bool
        var mode = "host"
        var speculated: SpeculationSummary?
        do {
            token = try choose(logits.last, constraint)
            stop = state.accept(token)
            if pipelined {
                mode = await engine.decodeModeDescription
                if !stop, let speculation {
                    var decoder = try SpeculativeGreedyDecoder(
                        target: engine, draft: speculation.draft, draftTokens: speculation.draftTokens, context: prompt,
                        first: token, limit: state.maxTokens - 1)
                    do {
                        while !stop, !Task.isCancelled, let next = try await decoder.next() { stop = state.accept(next) }
                    } catch {
                        _ = try? await decoder.end()
                        throw error
                    }
                    try await decoder.end()
                    speculated = decoder.summary
                    if speculated?.fallback == nil {
                        mode = "speculative greedy (" + (speculation.draft.isTargetHead ? "MTP head, 1 token/round" : "draft \(speculation.draftTokens) tokens/round") + ", host verify)"
                    } else {
                        mode = "speculative greedy fell back to " + (await engine.decodeModeDescription)
                    }
                } else if !stop {
                    try await engine.beginGreedy(first: token, limit: state.maxTokens - 1)
                    // The first greedy decode may have qualified a deeper pipeline (the engine's canary).
                    mode = await engine.decodeModeDescription
                    do {
                        while !stop, !Task.isCancelled, let next = try await engine.nextGreedy() { stop = state.accept(next) }
                    } catch {
                        _ = try? await engine.endGreedy()
                        throw error
                    }
                    try await engine.endGreedy()
                }
            } else if !stop, let speculation {
                var decoder = try SpeculativeSampler(
                    target: engine, draft: speculation.draft, draftTokens: speculation.draftTokens,
                    parameters: parameters.sampling, constraint: base, context: prompt, first: token,
                    limit: state.maxTokens - 1)
                do {
                    while !stop, !Task.isCancelled, let next = try await decoder.next() { stop = state.accept(next) }
                } catch {
                    _ = try? await decoder.end()
                    throw error
                }
                try await decoder.end()
                speculated = decoder.summary
                mode = speculated?.fallback == nil
                    ? "speculative sampling (" + (speculation.draft.isTargetHead ? "MTP head, 1 token/round" : "draft \(speculation.draftTokens) tokens/round") + ", host verify)"
                    : "speculative sampling fell back to host logits + CPU sampler (depth 1)"
            } else {
                mode = processors.isEmpty ? "host logits + CPU sampler (depth 1)" : "host logits + CPU sampler + constraint (depth 1)"
                let capacity = engine.maxCapacity
                while !stop, !Task.isCancelled {
                    guard await engine.position < capacity else { break }
                    // The constraint on the next token is computed while the step that feeds this one runs.
                    let fed = token
                    async let next = Self.accept(processors, fed, base: base)
                    let row = try await engine.step(fed)
                    constraint = try await next
                    token = try choose(row.last, constraint)
                    stop = state.accept(token)
                }
            }
        } catch {
            liveValid = false
            mirror = prompt + state.chosen.dropLast()
            throw error
        }
        let t2 = clock.now
        // Fed: the prompt and every chosen token but the last.
        mirror = prompt + state.chosen.dropLast()
        let ranAhead = await engine.stateRanAhead
        let fedPosition = await engine.position
        liveValid = !ranAhead && fedPosition == mirror.count
        if Task.isCancelled { throw CancellationError() }
        state.finish()
        continuation.yield(.finished(GenerationSummary(
            promptTokens: prompt.count, reusedTokens: reused, tokens: state.chosen, thinkingTokens: state.thinkingTokens,
            stopReason: state.reason ?? .capacity, prefillSeconds: (t1 - t0) / .seconds(1),
            decodeSeconds: (t2 - t1) / .seconds(1), decodeMode: mode, speculation: speculated)))
    }

    /// Per-request output state: stop checks, token text, tag parser, stop sequences on the response text.
    struct LoopState {
        var text: TokenText
        var parser: TagParser
        var stopper: StopMatcher
        let stopTokens: Set<Int32>
        let maxTokens: Int
        let continuation: AsyncThrowingStream<GenerationEvent, any Error>.Continuation
        var chosen: [Int32] = []
        var thinkingTokens = 0
        var reason: GenerationSummary.StopReason?

        /// Takes one chosen token; true when generation must stop.
        mutating func accept(_ token: Int32) -> Bool {
            chosen.append(token)
            if stopTokens.contains(token) {
                reason = .stopToken(token)
                return true
            }
            let wasThinking = parser.inThinking
            let segments = parser.feed(text.append(token))
            if wasThinking || parser.inThinking { thinkingTokens += 1 }
            if let hit = route(segments) {
                reason = .stopSequence(hit)
                return true
            }
            if chosen.count >= maxTokens {
                reason = .maxTokens
                return true
            }
            return false
        }

        mutating func finish() {
            // After a stop sequence nothing more is emitted.
            if case .stopSequence? = reason { return }
            // The held last character can still complete a stop sequence.
            if let hit = route(parser.feed(text.finish())) ?? route(parser.finish()) {
                reason = .stopSequence(hit)
                return
            }
            let rest = stopper.finish()
            if !rest.isEmpty { continuation.yield(.text(rest)) }
        }

        /// Emits segments in order; returns the stop sequence if one completed in the response text.
        private mutating func route(_ segments: [TagParser.Segment]) -> String? {
            for segment in segments {
                switch segment {
                case .text(let s):
                    let (ready, hit) = stopper.feed(s)
                    if !ready.isEmpty { continuation.yield(.text(ready)) }
                    if let hit { return hit }
                case .thinking(let s):
                    flushText()
                    continuation.yield(.thinking(s))
                case .toolCall(let s):
                    flushText()
                    continuation.yield(.toolCall(s))
                }
            }
            return nil
        }

        /// Text can't continue across a tag: held text that could start a stop sequence is released.
        private mutating func flushText() {
            let held = stopper.finish()
            if !held.isEmpty { continuation.yield(.text(held)) }
        }
    }
}

/// A ``ModelHost`` that releases a hosted Generator (``ChatSession/init(catalog:in:store:host:device:engine:configuration:policy:gpu:progress:)``)
/// drops its decoder's graphs; the engine's state stays, and the next request loads them again.
extension Generator: HostedModel {
    public func unload() async {
        _ = try? await (engine as? DecoderEngine)?.releaseGraphs()
    }
}
