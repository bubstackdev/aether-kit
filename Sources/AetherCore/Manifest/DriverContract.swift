/// Every driver id and graph kind MANIFEST.md §1 defines. A known id that no registered driver implements is
/// `unsupported`; an id outside this set is `unknownDriver`.
public enum DriverCatalog {
    public static let drivers: Set<DriverID> = Set([
        "decoder-lm@1", "static-chunked-lm@1", "decoder-hostcache@1",
        "vlm-static-inject@1", "vlm-embeds@1",
        "detector-dense@1", "detector-detr@1", "depth-estimator@1", "clip-joint@1", "image-to-image-tiled@1",
        "text-embedder@1", "late-interaction-retriever@1", "gliner-classifier@1", "yes-no-classifier@1",
        "decision-lm@1", "decision-hidden-head@1", "decision-joint-head@1", "encoder-decider@1",
        "latent-diffusion@1", "flux2-klein@1", "krea2@1", "kokoro@1", "minimax-h3@1", "tdt-transcriber@1",
    ].map(DriverID.init(validated:)))

    /// Reusable graph contracts a driver embeds. Never a top-level `driver`.
    public static let graphKinds: Set<DriverID> = [DriverID(validated: "vision-tower@1"), DriverID(validated: "audio-encoder@1")]

    /// The role contracts implemented so far. The other drivers' contracts arrive with their milestones.
    public static let contracts: [DriverID: DriverContract] = [
        DriverContract.decoderLM.driver: .decoderLM, DriverContract.latentDiffusion.driver: .latentDiffusion,
        DriverContract.flux2Klein.driver: .flux2Klein, DriverContract.krea2.driver: .krea2,
        DriverContract.kokoro.driver: .kokoro, DriverContract.minimaxH3.driver: .minimaxH3,
        DriverContract.depthEstimator.driver: .depthEstimator, DriverContract.textEmbedder.driver: .textEmbedder,
        DriverContract.detectorDense.driver: .detectorDense, DriverContract.detectorDetr.driver: .detectorDetr,
        DriverContract.clipJoint.driver: .clipJoint, DriverContract.vlmStaticInject.driver: .vlmStaticInject,
        DriverContract.tdtTranscriber.driver: .tdtTranscriber,
    ]

    /// `.unknownDriver` unless `id` is a driver this build knows.
    public static func requireKnown(_ id: DriverID) throws(AetherError) {
        guard drivers.contains(id) else { throw .unknownDriver(id) }
    }
}

/// The closed set of roles a driver understands (MANIFEST.md §1). Pure data: AetherCore checks a manifest's
/// roles against it, and AetherRuntime checks the same roles against the graph signatures.
public struct DriverContract: Sendable, Hashable {
    public enum ScalarKind: String, Sendable, Hashable {
        case integer
        case floatingPoint

        public func admits(_ type: ScalarType) -> Bool {
            switch self {
            case .integer: type.isInteger
            case .floatingPoint: type.isFloatingPoint
            }
        }
    }

    /// What a role requires of the graph tensor it names.
    public struct RoleSpec: Sendable, Hashable {
        public var required: Bool
        /// The exact rank, or nil for any rank.
        public var rank: Int?
        public var scalar: ScalarKind?

        public init(required: Bool, rank: Int?, scalar: ScalarKind?) {
            self.required = required
            self.rank = rank
            self.scalar = scalar
        }
    }

    public struct GraphContract: Sendable, Hashable {
        public var inputs: [String: RoleSpec]
        /// Inputs outside `inputs` are accepted only as `binding: static` with a `source` (tables, fills, chaining).
        public var allowsStaticSourcedInputs: Bool
        public var outputs: [String: RoleSpec]
        public var minimumSequenceStates: Int
        public var sequenceScalar: ScalarKind
        public var allowsRecurrent: Bool
        public var recurrentScalar: ScalarKind
        /// Phases allowed in `functions` (`function` is the `step` phase).
        public var phases: Set<String>
        public var allowsFunctionFamily: Bool
        public var requiresMaxContext: Bool
        /// A phase's own input roles, in place of ``inputs`` for that phase (a second function that takes other
        /// inputs, as Krea 2's `references` text encoder). Absent for a phase: ``inputs``.
        public var inputsByPhase: [String: [String: RoleSpec]] = [:]

        /// The input roles of `phase`.
        public func inputs(forPhase phase: String) -> [String: RoleSpec] { inputsByPhase[phase] ?? inputs }

        public init(
            inputs: [String: RoleSpec], allowsStaticSourcedInputs: Bool, outputs: [String: RoleSpec],
            minimumSequenceStates: Int, sequenceScalar: ScalarKind = .floatingPoint, allowsRecurrent: Bool,
            recurrentScalar: ScalarKind = .floatingPoint, phases: Set<String>, allowsFunctionFamily: Bool,
            requiresMaxContext: Bool
        ) {
            self.inputs = inputs
            self.allowsStaticSourcedInputs = allowsStaticSourcedInputs
            self.outputs = outputs
            self.minimumSequenceStates = minimumSequenceStates
            self.sequenceScalar = sequenceScalar
            self.allowsRecurrent = allowsRecurrent
            self.recurrentScalar = recurrentScalar
            self.phases = phases
            self.allowsFunctionFamily = allowsFunctionFamily
            self.requiresMaxContext = requiresMaxContext
        }
    }

    public var driver: DriverID
    /// Graph role → contract. Every key is required; no other graph role is accepted.
    public var graphs: [String: GraphContract]
    /// Graph roles a bundle may add (FLUX.2's VAE encoder), each checked against its contract when present.
    public var optionalGraphs: [String: GraphContract]
    public var requiresTokenizer: Bool

    public init(
        driver: DriverID, graphs: [String: GraphContract], optionalGraphs: [String: GraphContract] = [:],
        requiresTokenizer: Bool
    ) {
        self.driver = driver
        self.graphs = graphs
        self.optionalGraphs = optionalGraphs
        self.requiresTokenizer = requiresTokenizer
    }

    /// The contract of graph `role`, required or optional.
    public func graph(_ role: String) -> GraphContract? { graphs[role] ?? optionalGraphs[role] }

    /// Checks the manifest's roles against the contract. Errors name the offending field.
    public func validate(_ manifest: Manifest) throws(AetherError) {
        guard manifest.driver == driver else {
            throw .manifestMismatch(field: "driver", expected: driver.description, found: manifest.driver.description)
        }
        if requiresTokenizer {
            guard let tokenizer = manifest.tokenizer else {
                throw .manifestInvalid(field: "tokenizer", reason: "\(driver) requires a tokenizer")
            }
            try require(!(tokenizer.stop ?? []).isEmpty, "tokenizer.stop", "\(driver) requires at least one stop marker")
        }
        for key in manifest.graphs.keys.sorted() where graph(key) == nil {
            let known = (Array(graphs.keys) + Array(optionalGraphs.keys)).sorted()
            throw .manifestInvalid(
                field: "graphs.\(key)", reason: "\(driver) has no graph role '\(key)'; known: \(known.joined(separator: ", "))")
        }
        for (key, contract) in optionalGraphs.sorted(by: { $0.key < $1.key }) {
            if let graph = manifest.graphs[key] { try contract.validate(graph, at: "graphs.\(key)", driver: driver) }
        }
        for (key, contract) in graphs.sorted(by: { $0.key < $1.key }) {
            guard let graph = manifest.graphs[key] else {
                throw .manifestInvalid(field: "graphs.\(key)", reason: "required by \(driver)")
            }
            try contract.validate(graph, at: "graphs.\(key)", driver: driver)
        }
    }
}

extension DriverContract.GraphContract {
    func validate(_ graph: Manifest.Graph, at prefix: String, driver: DriverID) throws(AetherError) {
        if graph.functionFamily != nil, !allowsFunctionFamily {
            throw .manifestInvalid(field: "\(prefix).functionFamily", reason: "\(driver) does not take function families")
        }
        for phase in graph.phases.keys.sorted() where !phases.contains(phase) {
            throw .manifestInvalid(
                field: "\(prefix).functions.\(phase)",
                reason: "\(driver) has no phase '\(phase)'; known: \(phases.sorted().joined(separator: ", "))")
        }
        for phase in graph.phases.keys.sorted() {
            let field = graph.inputsByFunction?[phase] != nil ? "\(prefix).inputsByFunction.\(phase)" : "\(prefix).inputs"
            try checkInputs(graph.inputs(forPhase: phase), at: field, driver: driver, phase: phase)
        }
        for role in graph.outputs.keys.sorted() where outputs[role] == nil {
            throw .manifestInvalid(
                field: "\(prefix).outputs.\(role)",
                reason: "\(driver) has no output role '\(role)'; known: \(outputs.keys.sorted().joined(separator: ", "))")
        }
        for (role, spec) in outputs.sorted(by: { $0.key < $1.key }) where spec.required && graph.outputs[role] == nil {
            throw .manifestInvalid(field: "\(prefix).outputs.\(role)", reason: "required by \(driver)")
        }
        let states = graph.states ?? Manifest.States()
        try require(states.sequence.count >= minimumSequenceStates, "\(prefix).states.sequence",
                    "\(driver) requires at least \(minimumSequenceStates) sequence state(s)")
        if !allowsRecurrent {
            try require(states.recurrent.isEmpty, "\(prefix).states.recurrent", "\(driver) does not take recurrent states")
        }
        try require((states.host ?? []).isEmpty, "\(prefix).states.host", "host-held state is reserved for decoder-hostcache@1")
        if requiresMaxContext {
            try require(graph.limits?.maxContext != nil, "\(prefix).limits.maxContext", "required by \(driver)")
        }
    }

    func checkInputs(
        _ bindings: [String: Manifest.Binding], at prefix: String, driver: DriverID, phase: String = "step"
    ) throws(AetherError) {
        let inputs = inputs(forPhase: phase)
        for (role, binding) in bindings.sorted(by: { $0.key < $1.key }) where inputs[role] == nil {
            guard allowsStaticSourcedInputs, binding.isStatic, binding.source != nil else {
                throw .manifestInvalid(
                    field: "\(prefix).\(role)",
                    reason: "\(driver) has no input role '\(role)' (known: \(inputs.keys.sorted().joined(separator: ", "))); "
                        + "other inputs must be binding: static with a source")
            }
        }
        for (role, spec) in inputs.sorted(by: { $0.key < $1.key }) where spec.required && bindings[role] == nil {
            throw .manifestInvalid(field: "\(prefix).\(role)", reason: "required by \(driver)")
        }
    }
}

extension DriverContract {
    /// `decoder-lm@1` (MANIFEST.md §1.1): in `tokens`, `positions`; out `logits`, optional `hidden` and `draft` (an MTP
    /// head's per-row draft tokens, int32 [1, S]); at least one sequence state; optional recurrent states; static table inputs; phases `step` and `prefill`.
    public static let decoderLM = DriverContract(
        driver: .decoderLM,
        graphs: [
            "decoder": GraphContract(
                inputs: [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "positions": RoleSpec(required: true, rank: 2, scalar: .integer),
                ],
                allowsStaticSourcedInputs: true,
                outputs: [
                    "logits": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "hidden": RoleSpec(required: false, rank: 3, scalar: .floatingPoint),
                    "draft": RoleSpec(required: false, rank: 2, scalar: .integer),
                ],
                minimumSequenceStates: 1, allowsRecurrent: true, phases: ["step", "prefill"],
                allowsFunctionFamily: false, requiresMaxContext: true),
        ],
        requiresTokenizer: true)
}

extension DriverContract {
    /// `vlm-static-inject@1` (MANIFEST.md §1.2): a `vision` graph (kind `vision-tower@1`: in `patches` [rows, dim]
    /// and an optional `grid` [2], out `imageEmbeds`, optional `deepstackEmbeds`; stateless, one function) and a
    /// `decoder` with `decoder-lm@1`'s roles plus static image inputs: `imageEmbeds` (required) and the optional
    /// `deepstackEmbeds`, `imagePositions` [slots, 3], `ropeShiftStart` and `ropeShiftAmount` [images]. The driver also
    /// requires the `image` block, `preprocess.image` (`patches` layout) and `vision.kind` (checked when it loads).
    public static let vlmStaticInject = DriverContract(
        driver: .vlmStaticInject,
        graphs: [
            "vision": stateless(
                inputs: [
                    "patches": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "grid": RoleSpec(required: false, rank: 1, scalar: .integer),
                ],
                outputs: [
                    "imageEmbeds": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "deepstackEmbeds": RoleSpec(required: false, rank: 2, scalar: .floatingPoint),
                ]),
            "decoder": GraphContract(
                inputs: [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "positions": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "imageEmbeds": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "deepstackEmbeds": RoleSpec(required: false, rank: 2, scalar: .floatingPoint),
                    "imagePositions": RoleSpec(required: false, rank: 2, scalar: .integer),
                    "ropeShiftStart": RoleSpec(required: false, rank: 1, scalar: .integer),
                    "ropeShiftAmount": RoleSpec(required: false, rank: 1, scalar: .integer),
                ],
                allowsStaticSourcedInputs: true,
                outputs: [
                    "logits": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "hidden": RoleSpec(required: false, rank: 3, scalar: .floatingPoint),
                ],
                minimumSequenceStates: 1, allowsRecurrent: true, phases: ["step", "prefill"],
                allowsFunctionFamily: false, requiresMaxContext: true),
        ],
        requiresTokenizer: true)
}

extension DriverContract {
    /// `latent-diffusion@1` (MANIFEST.md §1.1, §5): a text-conditioned latent diffusion model with a U-Net denoiser.
    /// `textEncoder` in `tokens`, out `conditioning`; `denoiser` in `latents`, `timestep`, `conditioning` (chained from
    /// the text encoder), out `epsilon`; `vaeDecoder` in `latents`, out `image`. Stateless, one function each. The
    /// driver also requires a tokenizer and the `schedule` and `latent` blocks (checked when it loads).
    public static let latentDiffusion = DriverContract(
        driver: .latentDiffusion,
        graphs: [
            "textEncoder": stateless(
                inputs: ["tokens": RoleSpec(required: true, rank: 2, scalar: .integer)],
                outputs: ["conditioning": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
            "denoiser": stateless(
                inputs: [
                    "latents": RoleSpec(required: true, rank: 4, scalar: .floatingPoint),
                    "timestep": RoleSpec(required: true, rank: 1, scalar: .floatingPoint),
                    "conditioning": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                ],
                outputs: ["epsilon": RoleSpec(required: true, rank: 4, scalar: .floatingPoint)]),
            "vaeDecoder": stateless(
                inputs: ["latents": RoleSpec(required: true, rank: 4, scalar: .floatingPoint)],
                outputs: ["image": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
        ],
        requiresTokenizer: false)

    private static func stateless(
        inputs: [String: RoleSpec], outputs: [String: RoleSpec], phases: Set<String>,
        inputsByPhase: [String: [String: RoleSpec]]
    ) -> GraphContract {
        var contract = stateless(inputs: inputs, outputs: outputs)
        contract.phases = phases
        contract.inputsByPhase = inputsByPhase
        return contract
    }

    private static func stateless(inputs: [String: RoleSpec], outputs: [String: RoleSpec]) -> GraphContract {
        GraphContract(
            inputs: inputs, allowsStaticSourcedInputs: false, outputs: outputs, minimumSequenceStates: 0,
            allowsRecurrent: false, phases: ["step"], allowsFunctionFamily: false, requiresMaxContext: false)
    }
}

extension DriverContract {
    /// `flux2-klein@1` (MANIFEST.md §5.7): FLUX.2 [klein]. `textEncoder` in `tokens`, `positions`, `tokenMask`, out
    /// `conditioning`; three denoiser segments chained by their carries (`denoiser0` in `latents`, `conditioning`
    /// from the text encoder, `sigma`, `textRotary`, `imageRotary`; out `carryImage`, `carryText`, `condition`;
    /// `denoiser1` and `denoiser2` in the previous carries, `condition` and the rotary tables; `denoiser1` out the
    /// carries, `denoiser2` out `velocity`); `vaeDecoder` in `latents`, out `image`; an optional `vaeEncoder` (reference
    /// images) in `referencePixels`, out `referenceLatents`. The driver also requires a tokenizer with a chat template
    /// and the `schedule`, `latent` and `flux2` blocks (checked when it loads).
    public static let flux2Klein = DriverContract(
        driver: .flux2Klein,
        graphs: [
            "textEncoder": stateless(
                inputs: [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "positions": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "tokenMask": RoleSpec(required: true, rank: 2, scalar: .integer),
                ],
                outputs: ["conditioning": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]),
            "denoiser0": stateless(
                inputs: [
                    "latents": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "conditioning": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "sigma": RoleSpec(required: true, rank: 1, scalar: .floatingPoint),
                ].merging(rotaryInputs) { a, _ in a },
                outputs: carryOutputs.merging(["condition": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]) { a, _ in a }),
            "denoiser1": stateless(inputs: segmentInputs, outputs: carryOutputs),
            "denoiser2": stateless(
                inputs: segmentInputs, outputs: ["velocity": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]),
            "vaeDecoder": stateless(
                inputs: ["latents": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)],
                outputs: ["image": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
        ],
        optionalGraphs: [
            "vaeEncoder": stateless(
                inputs: ["referencePixels": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)],
                outputs: ["referenceLatents": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
        ],
        requiresTokenizer: false)

    private static let rotaryInputs: [String: RoleSpec] = [
        "textRotary": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
        "imageRotary": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
    ]
    private static let carryOutputs: [String: RoleSpec] = [
        "carryImage": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
        "carryText": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
    ]
    private static let segmentInputs: [String: RoleSpec] = carryOutputs.merging([
        "condition": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
    ]) { a, _ in a }.merging(rotaryInputs) { a, _ in a }
}

extension DriverContract {
    /// `krea2@1` (MANIFEST.md §5.5): Krea 2 Turbo. `textEncoder` in `tokens`, `positions`, out `conditioning`; four
    /// denoiser segments chained by their carries (`denoiser0` in `latents`, `conditioning` from the text encoder,
    /// `sigma`, `imageRotary`, out `carryImage`, `carryText`, `condition`; `denoiser1` and `denoiser2` in the previous
    /// carries, `condition` and `imageRotary`, out the carries; `denoiser3` the same inputs, out `velocity`);
    /// `vaeDecoder` in `latents`, out `image`; an optional `vaeEncoder` (refine) in `pixels`, out `latents`; for
    /// reference images, an optional `vision` graph (in `patches`, `grid`; out `imageEmbeds`, `deepstackEmbeds`) and the
    /// text encoder's `references` function (in `tokens`, `ropePositions`, `imageEmbeds`, `deepstackEmbeds`; out
    /// `conditioning`). Each denoiser may take a `textMask` (all four or none): its text axis is then a fixed length
    /// the host pads the conditioning to. The driver also requires a tokenizer and the `schedule`, `latent` and `krea2`
    /// blocks (checked when it loads).
    public static let krea2 = DriverContract(
        driver: .krea2,
        graphs: [
            "textEncoder": stateless(
                inputs: [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "positions": RoleSpec(required: true, rank: 2, scalar: .integer),
                ],
                outputs: ["conditioning": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)],
                phases: ["step", "references"],
                inputsByPhase: ["references": [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "ropePositions": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "imageEmbeds": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "deepstackEmbeds": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                ]]),
            "denoiser0": stateless(
                inputs: [
                    "latents": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "conditioning": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "sigma": RoleSpec(required: true, rank: 1, scalar: .floatingPoint),
                    "imageRotary": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "textMask": kreaTextMask,
                ],
                outputs: kreaCarries.merging(["condition": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]) { a, _ in a }),
            "denoiser1": stateless(inputs: kreaSegmentInputs, outputs: kreaCarries),
            "denoiser2": stateless(inputs: kreaSegmentInputs, outputs: kreaCarries),
            "denoiser3": stateless(
                inputs: kreaSegmentInputs, outputs: ["velocity": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]),
            "vaeDecoder": stateless(
                inputs: ["latents": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)],
                outputs: ["image": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
        ],
        optionalGraphs: [
            "vaeEncoder": stateless(
                inputs: ["pixels": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)],
                outputs: ["latents": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
            "vision": stateless(
                inputs: [
                    "patches": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "grid": RoleSpec(required: true, rank: 1, scalar: .integer),
                ],
                outputs: [
                    "imageEmbeds": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "deepstackEmbeds": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                ]),
        ],
        requiresTokenizer: false)

    private static let kreaCarries: [String: RoleSpec] = [
        "carryImage": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
        "carryText": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
    ]
    private static let kreaSegmentInputs: [String: RoleSpec] = kreaCarries.merging([
        "condition": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
        "imageRotary": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
        "textMask": kreaTextMask,
    ]) { a, _ in a }
    /// `[T]`: 1 for a real conditioning row, 0 for padding (a key-padding mask over the fixed text length).
    private static let kreaTextMask = RoleSpec(required: false, rank: 1, scalar: .floatingPoint)

    /// `kokoro@1` (MANIFEST.md §5.9): Kokoro-82M. `durations` in `tokens` and `style`, out per-token `durations`,
    /// `prosody` and `text` features; `decoder` in the frame-aligned `prosody` and `text`, `style`, the harmonic-source
    /// `noise` and the valid `frames` count, out `audio`. No tokenizer (the app supplies phonemes); the `kokoro` block
    /// and one voice table per voice are required (checked when the driver loads).
    public static let kokoro = DriverContract(
        driver: .kokoro,
        graphs: [
            "durations": stateless(
                inputs: [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "style": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                ],
                outputs: [
                    "durations": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "prosody": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "text": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                ]),
            "decoder": stateless(
                inputs: [
                    "prosody": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "text": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "style": RoleSpec(required: true, rank: 2, scalar: .floatingPoint),
                    "noise": RoleSpec(required: true, rank: 4, scalar: .floatingPoint),
                    "frames": RoleSpec(required: true, rank: 1, scalar: .integer),
                ],
                outputs: ["audio": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]),
        ],
        requiresTokenizer: false)
}

extension DriverContract {
    /// `tdt-transcriber@1` (MANIFEST.md §5.11): a token-and-duration transducer. `encoder` in log-mel `features`
    /// `[1, F, mels]` (zero-padded to the mel bucket F) and the valid mel-frame count `length` (int32 [1]), out `encoded`
    /// `[1, F / subsampling, hidden]`. The prediction and joint networks run on the host from `tables`; no tokenizer (the
    /// `tdt` block names a vocabulary file). The `tdt` block and `preprocess.audio` are required (checked when the
    /// driver loads).
    public static let tdtTranscriber = DriverContract(
        driver: .tdtTranscriber,
        graphs: [
            "encoder": stateless(
                inputs: [
                    "features": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "length": RoleSpec(required: true, rank: 1, scalar: .integer),
                ],
                outputs: ["encoded": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
        ],
        requiresTokenizer: false)

    /// `minimax-h3@1` (MANIFEST.md §5.10): MiniMax H3. `conditionerLayer` (one Qwen3-VL text decoder layer; `hidden`,
    /// `cos`, `sin` → `hidden`) and `body` (one transformer block; `hidden`, `table`, `tags`, `cos`, `sin` → `hidden`)
    /// take their weights from `weights` tables; `prepareText` (`text` → `refined`), `preparePack` (`video`, `audio`,
    /// `text`, `gather` → `hidden`), `heads` (`hidden`, `temb`, `indices`, `videoIndices`, `audioIndices` → `video`,
    /// `audio`) and `videoDecoder` (`rows` → `pixels`) are required. The per-profile graphs (the audio decoder at a
    /// fixed latent count, the keyframe encoder and vision tower per canvas) are optional roles named for the qualified
    /// profiles; `h3.profiles` names the ones a profile uses. The driver also requires a tokenizer and the `h3` block.
    public static let minimaxH3 = DriverContract(
        driver: .minimaxH3,
        graphs: [
            "conditionerLayer": stateless(
                inputs: ["hidden": h3Float(3), "cos": h3Float(3), "sin": h3Float(3)], outputs: ["hidden": h3Float(3)]),
            "prepareText": stateless(inputs: ["text": h3Float(3)], outputs: ["refined": h3Float(3)]),
            "preparePack": stateless(
                inputs: ["video": h3Float(3), "audio": h3Float(3), "text": h3Float(3), "gather": h3Int(1)],
                outputs: ["hidden": h3Float(3)]),
            "body": stateless(
                inputs: ["hidden": h3Float(3), "table": h3Float(3), "tags": h3Int(1), "cos": h3Float(2), "sin": h3Float(2)],
                outputs: ["hidden": h3Float(3)]),
            "heads": stateless(
                inputs: ["hidden": h3Float(3), "temb": h3Float(2), "indices": h3Int(1), "videoIndices": h3Int(1),
                         "audioIndices": h3Int(1)],
                outputs: ["video": h3Float(3), "audio": h3Float(3)]),
            "videoDecoder": stateless(inputs: ["rows": h3Float(2)], outputs: ["pixels": h3Float(5)]),
        ],
        optionalGraphs: h3OptionalGraphs,
        requiresTokenizer: false)

    /// The canvases and audio latent counts of the export's profiles (5 s and 10 s at 960×544 and 544×960; 704×704;
    /// 1280×704 and 704×1280): an audio decoder per count, a keyframe encoder tail and a vision tower per canvas.
    static let h3Canvases = ["960x544", "544x960", "704x704", "1280x704", "704x1280"]
    static let h3AudioLatents = [207, 405]
    private static var h3OptionalGraphs: [String: GraphContract] {
        var graphs: [String: GraphContract] = [
            "videoEncoderTile": stateless(inputs: ["pixels": h3Float(5)], outputs: ["moments": h3Float(5)]),
        ]
        for count in h3AudioLatents {
            graphs["audioDecoder\(count)"] = stateless(inputs: ["rows": h3Float(3)], outputs: ["pcm": h3Float(2)])
        }
        for canvas in h3Canvases {
            graphs["videoEncoderTail\(canvas)"] = stateless(inputs: ["tiles": h3Float(5)], outputs: ["condition": h3Float(5)])
            graphs["conditionerVision\(canvas)"] = h3Vision
        }
        return graphs
    }

    private static func h3Float(_ rank: Int) -> RoleSpec { RoleSpec(required: true, rank: rank, scalar: .floatingPoint) }
    private static func h3Int(_ rank: Int) -> RoleSpec { RoleSpec(required: true, rank: rank, scalar: .integer) }
    private static let h3Vision = stateless(
        inputs: ["pixels": RoleSpec(required: true, rank: nil, scalar: .floatingPoint),
                 "posIndex": RoleSpec(required: true, rank: nil, scalar: nil),
                 "posWeight": RoleSpec(required: true, rank: nil, scalar: .floatingPoint),
                 "patchRC": RoleSpec(required: true, rank: nil, scalar: nil)],
        outputs: ["imageEmbeds": RoleSpec(required: true, rank: nil, scalar: .floatingPoint),
                  "deepstack": RoleSpec(required: true, rank: nil, scalar: .floatingPoint)])
}

extension DriverContract {
    /// `depth-estimator@1` (MANIFEST.md §1.3): one stateless `estimator` graph, in `image` (`[1, 3, H, W]`, floating
    /// point), out `depth` (`[1, H, W]`, floating point) and an optional `confidence` of the same shape. A graph output
    /// the manifest names in neither role is listed in `unusedOutputs`. The driver also requires `preprocess.image`
    /// (`NCHW`) and a `depth` `postprocess` (checked when it loads); the output's H and W must be the prepared image's.
    public static let depthEstimator = DriverContract(
        driver: .depthEstimator,
        graphs: [
            "estimator": stateless(
                inputs: ["image": RoleSpec(required: true, rank: 4, scalar: .floatingPoint)],
                outputs: [
                    "depth": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "confidence": RoleSpec(required: false, rank: 3, scalar: .floatingPoint),
                ]),
        ],
        requiresTokenizer: false)
}

extension DriverContract {
    /// `detector-dense@1` (MANIFEST.md §1.3): one stateless `detector` graph, in `image` (`[1, 3, H, W]`, floating
    /// point), out `preds` (`[1, A, 4 + 1 + C]`, floating point: per anchor the box, objectness and C class scores). The
    /// driver also requires `preprocess.image` (`NCHW`), a `denseNms` `postprocess` and `labels` (checked when it loads);
    /// C must be the label set's size for `classIndex: contiguous`.
    public static let detectorDense = DriverContract(
        driver: .detectorDense,
        graphs: [
            "detector": stateless(
                inputs: ["image": RoleSpec(required: true, rank: 4, scalar: .floatingPoint)],
                outputs: ["preds": RoleSpec(required: true, rank: 3, scalar: .floatingPoint)]),
        ],
        requiresTokenizer: false)
}

extension DriverContract {
    /// `detector-detr@1` (MANIFEST.md §1.3): one stateless `detector` graph, in `image` (`[1, 3, H, W]`, floating point),
    /// out `boxes` (`[1, Q, 4]`) and `classLogits` (`[1, Q, C]`), and optional `masks` (`[1, Q, h, w]`, logit planes over
    /// the whole input), all floating point. The driver also requires `preprocess.image` (`NCHW`), a `detrSigmoid`
    /// `postprocess` (with `masks` exactly when the graph binds them) and `labels` (checked when it loads); the
    /// outputs' Q must agree.
    public static let detectorDetr = DriverContract(
        driver: .detectorDetr,
        graphs: [
            "detector": stateless(
                inputs: ["image": RoleSpec(required: true, rank: 4, scalar: .floatingPoint)],
                outputs: [
                    "boxes": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "classLogits": RoleSpec(required: true, rank: 3, scalar: .floatingPoint),
                    "masks": RoleSpec(required: false, rank: 4, scalar: .floatingPoint),
                ]),
        ],
        requiresTokenizer: false)
}

extension DriverContract {
    /// `clip-joint@1` (MANIFEST.md §1.3): two stateless graphs. `imageEncoder` in `image` (`[1, 3, H, W]`, floating
    /// point), out `imageEmbedding` (`[1, D]`); `textEncoder` in `tokens` (`[B, L]`, integer; `B` per `buckets` on axis
    /// `batch`, `L` declared in `limits.staticSequence`) and an optional `attentionMask` of the same shape, out
    /// `textEmbedding` (`[B, D]`). Other graph outputs (`logits_per_image`) are listed in `unusedOutputs`. The driver also
    /// requires `preprocess.image` (`NCHW`), an `embedding` `postprocess` with `logitScale`, and a `clip-bpe` tokenizer
    /// with a `text` block (checked when it loads).
    public static let clipJoint = DriverContract(
        driver: .clipJoint,
        graphs: [
            "imageEncoder": stateless(
                inputs: ["image": RoleSpec(required: true, rank: 4, scalar: .floatingPoint)],
                outputs: ["imageEmbedding": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]),
            "textEncoder": stateless(
                inputs: [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "attentionMask": RoleSpec(required: false, rank: 2, scalar: .integer),
                ],
                outputs: ["textEmbedding": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]),
        ],
        requiresTokenizer: false)
}

extension DriverContract {
    /// `text-embedder@1` (MANIFEST.md §1.3): one stateless `encoder` graph, in `tokens` and `attentionMask` (`[1, S]`,
    /// integer), out `embedding` (`[1, D]`, floating point). The driver also requires a tokenizer with `tokenizer.text`
    /// (`padId`, `padTo` = S) and an `embedding` `postprocess` (checked when it loads).
    public static let textEmbedder = DriverContract(
        driver: .textEmbedder,
        graphs: [
            "encoder": stateless(
                inputs: [
                    "tokens": RoleSpec(required: true, rank: 2, scalar: .integer),
                    "attentionMask": RoleSpec(required: true, rank: 2, scalar: .integer),
                ],
                outputs: ["embedding": RoleSpec(required: true, rank: 2, scalar: .floatingPoint)]),
        ],
        requiresTokenizer: false)
}
