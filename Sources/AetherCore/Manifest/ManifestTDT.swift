// The `tdt` block that `tdt-transcriber@1` owns (MANIFEST.md §5.11). The driver implements exactly the rules typed here;
// any other value is refused when the manifest decodes, naming its field.

extension Manifest {
    /// `tdt` (MANIFEST.md §5.11): a token-and-duration transducer (Parakeet TDT) decoded on the host. The encoder graph
    /// turns log-mel frames into encoder frames; the prediction network (an LSTM over the emitted tokens) and the joint
    /// network (token and duration logits per encoder frame) are float32 `tables` the driver runs on the CPU.
    public struct TDT: Sendable, Hashable, Codable {
        /// The prediction network: an embedding, stacked LSTM layers, then a projection to the joint's width.
        public struct Decoder: Sendable, Hashable, Codable {
            public enum Gates: String, Sendable, Hashable, Codable {
                /// torch's order: input, forget, cell, output.
                case ifgo = "i,f,g,o"
            }
            public enum Start: String, Sendable, Hashable, Codable {
                /// The network starts by reading the blank token from a zero state.
                case blank
            }

            public var hidden: Int
            public var layers: Int
            public var gates: Gates
            public var start: Start

            public init(hidden: Int, layers: Int, gates: Gates = .ifgo, start: Start = .blank) {
                self.hidden = hidden
                self.layers = layers
                self.gates = gates
                self.start = start
            }
        }

        /// The joint network: `weight · activation(encoder + decoder) + bias`, `vocabSize` token logits then one per
        /// duration.
        public struct Joint: Sendable, Hashable, Codable {
            public enum Activation: String, Sendable, Hashable, Codable { case relu }

            public var activation: Activation

            public init(activation: Activation = .relu) { self.activation = activation }
        }

        /// The `tables` entries the networks read.
        public struct Tables: Sendable, Hashable, Codable {
            /// `[vocabSize, hidden]`.
            public var embedding: String
            /// Per layer `[4·hidden, 2·hidden]`: the input and recurrent weights side by side (`[W_ih | W_hh]`).
            public var lstmWeights: [String]
            /// Per layer `[4·hidden]`: the two biases summed.
            public var lstmBiases: [String]
            /// `[hidden, hidden]` and `[hidden]`.
            public var projectorWeight: String
            public var projectorBias: String
            /// `[vocabSize + durations, hidden]` and `[vocabSize + durations]`.
            public var jointWeight: String
            public var jointBias: String

            public init(embedding: String, lstmWeights: [String], lstmBiases: [String], projectorWeight: String,
                        projectorBias: String, jointWeight: String, jointBias: String) {
                self.embedding = embedding
                self.lstmWeights = lstmWeights
                self.lstmBiases = lstmBiases
                self.projectorWeight = projectorWeight
                self.projectorBias = projectorBias
                self.jointWeight = jointWeight
                self.jointBias = jointBias
            }
        }

        public enum EncoderLength: String, Sendable, Hashable, Codable {
            /// Three stride-2 convolutions (kernel 3, padding 1): `n → floor((n - 1) / 2) + 1`, three times.
            case threeStride2 = "three times floor((n - 1) / 2) + 1 of the valid mel frames"
        }

        /// Tokens including the blank, which is `blankId`.
        public var vocabSize: Int
        public var blankId: Int
        /// The frames each duration logit advances, in logit order (Parakeet TDT: 0…4).
        public var durations: [Int]
        /// Tokens in a row on one frame before the decoder is forced one frame on.
        public var maxSymbolsPerStep: Int
        /// Mel frames per encoder frame.
        public var subsampling: Int
        /// Seconds per encoder frame (hop × subsampling ÷ sample rate).
        public var frameSeconds: Double
        /// The encoder graph's mel-frame buckets (its `buckets` values), ascending; `maxMelFrames` is the largest.
        public var melBuckets: [Int]
        public var maxMelFrames: Int
        public var decoder: Decoder
        public var joint: Joint
        public var tables: Tables
        /// A JSON file: `{pieces: [String], special: [Int], wordBoundary: String}` (SentencePiece pieces by id).
        public var vocabulary: AssetPath
        public var encoderLength: EncoderLength

        public init(
            vocabSize: Int, blankId: Int, durations: [Int], maxSymbolsPerStep: Int = 10, subsampling: Int = 8,
            frameSeconds: Double = 0.08, melBuckets: [Int], maxMelFrames: Int, decoder: Decoder, joint: Joint = Joint(),
            tables: Tables, vocabulary: AssetPath, encoderLength: EncoderLength = .threeStride2
        ) {
            self.vocabSize = vocabSize
            self.blankId = blankId
            self.durations = durations
            self.maxSymbolsPerStep = maxSymbolsPerStep
            self.subsampling = subsampling
            self.frameSeconds = frameSeconds
            self.melBuckets = melBuckets
            self.maxMelFrames = maxMelFrames
            self.decoder = decoder
            self.joint = joint
            self.tables = tables
            self.vocabulary = vocabulary
            self.encoderLength = encoderLength
        }

        /// Encoder frames for `melFrames` valid mel frames.
        public func encoderFrames(melFrames: Int) -> Int {
            guard melFrames > 0 else { return 0 }
            var n = melFrames
            for _ in 0..<3 { n = (n - 1) / 2 + 1 }
            return n
        }

        /// The smallest mel bucket holding `melFrames`, or nil past the largest.
        public func melBucket(for melFrames: Int) -> Int? { melBuckets.first { $0 >= melFrames } }

        func validate(tables declared: [String: Table], graphs: [String: Graph], manifest: Manifest) throws(AetherError) {
            try require(vocabSize >= 2, "tdt.vocabSize", "must be >= 2")
            try require((0..<vocabSize).contains(blankId), "tdt.blankId", "must be a token id")
            try require(!durations.isEmpty && durations.allSatisfy { (0...64).contains($0) } && durations.contains { $0 > 0 },
                        "tdt.durations", "must be frame counts in 0...64, at least one positive")
            try require(maxSymbolsPerStep >= 1, "tdt.maxSymbolsPerStep", "must be >= 1")
            try require(subsampling == 8, "tdt.subsampling", "the encoder length rule subsamples by 8")
            try require(frameSeconds.isFinite && frameSeconds > 0, "tdt.frameSeconds", "must be positive")
            try require(!melBuckets.isEmpty && melBuckets.allSatisfy { $0 >= 1 && $0 % subsampling == 0 }
                        && zip(melBuckets, melBuckets.dropFirst()).allSatisfy { $0 < $1 },
                        "tdt.melBuckets", "must be increasing positive multiples of subsampling")
            try require(maxMelFrames == melBuckets.last, "tdt.maxMelFrames", "must equal the largest bucket")
            try require(decoder.hidden >= 1, "tdt.decoder.hidden", "must be >= 1")
            try require(decoder.layers >= 1, "tdt.decoder.layers", "must be >= 1")
            try require(tables.lstmWeights.count == decoder.layers, "tdt.tables.lstmWeights", "one per layer")
            try require(tables.lstmBiases.count == decoder.layers, "tdt.tables.lstmBiases", "one per layer")
            try manifest.checkAssetPath(vocabulary, "tdt.vocabulary")

            // The encoder graph's buckets are the mel buckets, each with its own function or file.
            if let encoder = graphs["encoder"] {
                if let buckets = encoder.buckets {
                    try require(buckets.axis == "melFrames" && buckets.rule == "smallestFitting",
                                "graphs.encoder.buckets", "tdt-transcriber@1 takes smallestFitting buckets on axis melFrames")
                    try require(buckets.values == melBuckets, "graphs.encoder.buckets", "must be tdt.melBuckets")
                    for value in melBuckets where encoder.bucket(value) == nil {
                        throw .manifestInvalid(field: "graphs.encoder.buckets", reason: "bucket \(value) needs a function or file")
                    }
                } else {
                    try require(melBuckets.count == 1, "graphs.encoder.buckets", "several tdt.melBuckets need encoder buckets")
                }
            }

            let h = decoder.hidden, logits = vocabSize + durations.count
            func table(_ name: String, _ field: String, _ shape: [Int]) throws(AetherError) {
                guard let table = declared[name] else {
                    throw .manifestInvalid(field: field, reason: "names table '\(name)', which is not in tables")
                }
                try require(table.dtype == .float32 && table.shape == shape, "tables.\(name)", "must be float32 \(shape)")
            }
            try table(tables.embedding, "tdt.tables.embedding", [vocabSize, h])
            for (layer, name) in tables.lstmWeights.enumerated() {
                try table(name, "tdt.tables.lstmWeights.\(layer)", [4 * h, 2 * h])
            }
            for (layer, name) in tables.lstmBiases.enumerated() { try table(name, "tdt.tables.lstmBiases.\(layer)", [4 * h]) }
            try table(tables.projectorWeight, "tdt.tables.projectorWeight", [h, h])
            try table(tables.projectorBias, "tdt.tables.projectorBias", [h])
            try table(tables.jointWeight, "tdt.tables.jointWeight", [logits, h])
            try table(tables.jointBias, "tdt.tables.jointBias", [logits])
        }
    }
}
