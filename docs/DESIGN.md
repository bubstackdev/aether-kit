# Aether-Kit — Design Spec

Status: **draft v0.1**, 2026-11-05
Inputs: the coreai-kit architecture walkthrough (`../_reference/coreai-kit-architecture.md`), the Core AI SDK
interfaces in Xcode 27.2 (`MacOSX27.2.sdk`), and the `coreai-models` fork's engines as a reference for graph contracts.

Aether-Kit is a Swift package for running open-weight models on-device with Apple's Core AI framework. It is a
from-scratch re-architecture of `john-rocky/coreai-kit`. It shares no code with that repo or with `lab/`.

---

## 1. Principles

1. **Models describe themselves; code never guesses.** Every loadable bundle has a manifest that states its graphs,
   tensor roles, preprocessing, tokenizer and engine requirements. Code binds to *roles* from the manifest, not to tensor
   names, ranks, directory names or catalog ids.
2. **One of each primitive.** One graph runtime, one decode loop, one image pipeline, one tokenizer adapter, one JSON
   formatter, one RNG. A model family *parameterizes* these primitives; it doesn't copy them.
3. **Open registration, closed contracts.** Model families plug in through a registry keyed by `driver`. Adding a family
   never means editing a central `switch`. An unknown driver is reported as *unsupported*, not loaded wrongly.
4. **Ownership is explicit.** Every loaded model is owned by exactly one isolation domain. There are no
   `@unchecked Sendable` types whose safety rests on a comment, and no process-global configuration such as `setenv`.
5. **What ships is what was tested.** Catalog pins and per-file hashes are compiled into the package. There is no
   runtime catalog fetch.
6. **Pay for what you link.** Products split by task, so linking chat never pulls in vision kernels.

## 2. Settled decisions

| Topic | Decision |
|---|---|
| Bundles | The native `aether.json` manifest is the contract. Existing zoo bundles load through an **adapter** that synthesizes a manifest. |
| LLM engine | **We own it**, written directly on Core AI (`CoreAIRuntime`). No dependency on `coreai-models`. |
| v1 scope | Chat, the FoundationModels bridge, vision, embeddings, and LM-readout typed decisions; image (SD-Turbo, FLUX.2, Krea 2), speech (Kokoro) and video (H3) generation from the 0.0.x ports. |
| Catalog | Our own catalog, compiled in. No runtime fetch. Weights may come from the zoo's HF repos. |
| OS floor | `platforms: [.macOS(.v27), .iOS(.v27)]`, with no `@available` noise. |
| System One | The Swift API comes first. The wire codec, HTTP server and MCP server come later, on the same `Decider` protocol. |
| Bespoke deciders | Re-ported in `lab/`, then promoted once they fit the runtime and manifest contracts. |
| Multi-asset bundles | One catalog entry per model, listing every asset subtree with per-file hashes; installed together, manifest in `.aether/`. |
| State roles | Dynamic sequence axis → sequence state, fully static → recurrent; exceptions in a reviewed override table. |
| Context | Capacity derived from the memory budget at load; the manifest carries only the declared maximum. |
| Per-arch AOT | `ios-<arch>/` if present, else the generic JIT subtree; `unsupportedDevice` only when neither exists. |
| Compute | GPU by default for every graph class (measured); Neural Engine only per entry with a measured win. |

## 3. Module layout

```
Aether (umbrella: one-line task ops; re-exports the task modules below)
 ├── AetherText         tokenizer adapter · prompt rendering · Generator · ChatSession · constrained decoding
 │    └── AetherFoundationModels   LanguageModel/Executor bridge (separate product; FoundationModels link)
 ├── AetherVision       detection · depth · CLIP · super-resolution (image input and preprocessing: AetherRuntime, §8)
 ├── AetherImage        image generation: latent-diffusion@1 (SD-Turbo), flux2-klein@1 (FLUX.2), krea2@1 (Krea 2) (§6.5)
 ├── AetherSpeech       speech generation: kokoro@1 (Kokoro-82M) from app-supplied phonemes (§6.7)
 ├── AetherVideo        video with audio: minimax-h3@1 (MiniMax H3), macOS (§6.8)
 ├── AetherEmbeddings   text embedder · reranker · classifier
 ├── AetherDecide       Decision types · Decider protocol · LMReadoutDecider
 └── AetherHost         ModelHost: load-through-registry · residency · memory policy · capability() · StatelessPipeline
          │
     AetherRuntime      Graph · TensorBuffer · StateSet · Bindings · LanguageEngine/DecoderEngine · Registry · ImageInput/ImagePreprocessor · AetherError
          │
     AetherCore         ModelRef · Catalog (generated) · ModelStore (download/install/verify) · Manifest · Device
```

Rules:
- `AetherCore` has no Core AI import. It covers identity, manifests and bytes on disk. It can be tested anywhere.
- `AetherRuntime` is the **only** module that touches `CoreAIRuntime` types. Nothing above it sees `NDArray` or `AIModel`.
- Task modules depend on `AetherRuntime` + `AetherCore`, never on each other. The exceptions are on `AetherText`:
  `AetherDecide`, because LM readout uses the Generator's prefix machinery, and the modules whose text goes through
  its tokenizer adapter (`AetherImage`, `AetherVideo`, `AetherEmbeddings`).
- Third-party dependencies are limited to `swift-transformers` (tokenizers, Jinja chat templates), in `AetherText` only.
  Downloads use `URLSession` directly; we don't need swift-huggingface.

Products: `AetherText`, `AetherFoundationModels`, `AetherVision`, `AetherImage`, `AetherSpeech`, `AetherVideo`, `AetherEmbeddings`,
`AetherDecide`, `Aether`.
`AetherHost`, `AetherRuntime` and `AetherCore` are reachable through any of them.

## 4. The manifest (`aether.json`)

**The normative schema and the driver catalog are in [`MANIFEST.md`](MANIFEST.md).** This section is the summary.

- **One manifest per catalog variant.** A variant may span several asset subtrees of one repo (VLM towers, Gemma 4
  per-layer tables, retriever query/doc encoders) and may use a different driver from other variants of the same id
  (qwen3-0.6b on iOS is `static-chunked-lm@1`). It is generated at install into `.aether/aether.json` at the
  revision root, or shipped by our own exports. Versioned with `"schema": 1`. Unknown fields and `x-` fields are
  ignored. A catalogued driver with no registered implementation fails as `unsupported`, an uncatalogued driver
  id as `unknownDriver`, and a missing required block names its field. None of these ever falls back.
- **The manifest declares only what the graph descriptor cannot show.** Shapes, dtypes and static vs dynamic
  dimensions come from `InferenceFunctionDescriptor` at load. The manifest names *roles* and *meanings*: which input
  is tokens, which state is recurrent, which axis is sequence, which logits space, what preprocessing applies. Any
  shape written in a manifest is an assertion the driver checks, never an input.
- **Every role binding has one shape:** `name | {name, binding: perCall|static, source: table|from|fill}`. Static
  tables (Gemma 4 PLE), graph-to-graph chaining (vision tower → decoder) and generated fills are the same mechanism.
- **Graphs** declare `file` (`"<asset>:<path>"`), one of `function` / `functions` (phases such as `step` and
  `prefill` sharing states) / `functionFamily` (capacity × chunk buckets), `inputs`, `outputs` (with `rows:
  all|last|none` and `space`), `states` (`sequence[]` with a required `seqAxis`, and optional `recurrent[]`),
  `limits`, a required `compute`, and an optional `expectFrequentReshapes` and `warmup`.
- **Driver-owned blocks** at top level: `tokenizer`, `preprocess`, `image`, `decision`, `postprocess`, `labels`,
  `generation`, `calibration`. Each block belongs to the drivers that declare it in MANIFEST.md §1.
- **About 17 drivers** cover the 38 surveyed bundles, including `decoder-lm@1`, `static-chunked-lm@1`,
  `vlm-static-inject@1`, `detector-dense@1`/`detector-detr@1`, `depth-estimator@1`, `clip-joint@1`,
  `text-embedder@1`, `late-interaction-retriever@1`, `gliner-classifier@1` and `decision-lm@1`. v1 implements
  only the drivers its milestones need. The rest are reserved names with fixed contracts.

```jsonc
{ "schema": 1, "id": "qwen3.5-0.8b", "task": "text-generation", "driver": "decoder-lm@1",
  "variant": { "platform": "macos" },
  "assets": { "main": { "subtree": "gpu-pipelined/qwen3_5_0_8b_decode_int8hu_block32_sym" } },
  "graphs": { "decoder": {
      "file": "main:qwen3_5_0_8b_decode_int8hu_block32_sym.aimodel", "function": "main",
      "inputs":  { "tokens": "input_ids", "positions": "position_ids" },
      "outputs": { "logits": { "name": "logits", "rows": "last" } },
      "states":  { "sequence":  [ { "tensors": ["keyCache", "valueCache"], "seqAxis": 3 } ],
                   "recurrent": [ { "name": "convState" }, { "name": "recState" } ] },
      "limits":  { "maxContext": 4096, "staticSequence": 1 },
      "compute": "gpu", "expectFrequentReshapes": true } },
  "tokenizer": { "source": { "dir": "main:tokenizer" }, "chatTemplate": "main:tokenizer/chat_template.jinja",
                 "addBos": "template", "stop": ["<|im_end|>", "<|endoftext|>"],
                 "thinking": { "open": "<think>", "close": "</think>", "toggle": { "templateVar": "enable_thinking" } } },
  "provenance": { "source": "Qwen/Qwen3.5-0.8B", "zooRepo": "mlboydaisuke/qwen3.5-0.8B-CoreAI", "zooRevision": "1b8c020…" } }
```

**Zoo adapter.** `ZooBundleAdapter` builds a manifest from the zoo `metadata.json`, the graph descriptors, tokenizer
files and sidecars, plus a checked-in **override table** (`catalog/zoo-overrides.json`, keyed by catalog id and
variant at the pinned revision). The override table is the only place family knowledge lives. MANIFEST.md §2.9 lists
exactly which fields need an override and why. The adapter's heuristics live only there, run once per install, and
are pinned by a golden manifest per catalog entry.

**Later:** embed the manifest in our own exports through `AIModelAsset.Metadata.creatorDefinedMetadata`
(`["aether": .dictionary(…)]`). The `.aether/` sidecar stays the override.

## 5. AetherCore

- **`ModelRef`**: `{ catalogID, repo, revision, variant, assets: [(name, repo, revision, subtree, files)] }`. It is
  resolved from the catalog for the current device **before any download**: the device's `ios-<arch>/` variant
  first, else the generic JIT variant (`ios/` or `macos/`), else `unsupportedDevice`. A per-arch `.aimodelc` for
  another chip fails to load, so there is no load-time fallback across architectures. Device support is claimed only
  after a hardware gate.
- **`Catalog`**: Swift source generated from `catalog/catalog.json` by `scripts/gen-catalog`. CI fails if the two differ.
  Each entry holds `id, task, repo, revision, variants{platform[-arch]: {driver, assets{name: {repo?, revision?,
  subtree, files[{path, size, sha256}]}}, architectures?}}, license`. Assets include foreign tokenizer sources
  (Mistral-7B's tokenizer from `mistralai/…` at a pinned revision), so nothing is ever fetched unpinned at runtime. **Per-file SHA-256** comes from the HF LFS `oid`, which the gen script records. It is
  verified after download, replacing coreai-kit's size-only check.
- **`ModelStore`** (actor):
  - Root directory: `Application Support/Aether/Models/<repo>/<revision>/`. Every asset subtree of the variant
    installs there as one unit, with the generated manifest in `<revision>/.aether/`. One model is one install.
  - Installs atomically: files go into a hidden staging directory, and one rename moves the bundle into place.
  - Each file's hash is verified before it is accepted.
  - Downloads support resume through HTTP `Range` into the staging directory.
  - Concurrent requests for the same model join one download, and *every* caller gets progress (via `AsyncStream` fan-out).
  - Bundles are marked excluded from backup.
  - Offline fallback: a complete cached sibling revision is returned, but only when the caller opts in with
    `.allowStaleRevision`, and the result reports that it is stale.
- **Store safety** (ported from 0.0.x; its tests are the spec):
  - **Reader leases:** `remove` throws `inUse(resource:)` while a lease or a running install holds the location.
    A bundle the store returns remembers its store (`InstalledBundle.readLease()`), so loading takes the lease without
    the caller's help: `ResidentAdmission` (every generative and stateless pipeline) holds it from creation until
    `unload()` or deinit and takes it again on the next request, and `DecoderEngine` holds it for its lifetime. A
    bundle made by hand (a model on disk, outside a store) has none.
  - **A per-installation cross-process lock** in `.locks/`: a second process waits and then finds the bundle installed.
  - **Recovery of abandoned stages:** once, before the first install or remove, and public as
    `recoverAbandonedStages()`. Removal and replacement first rename into `.trash/`.
  - **A free-space check** for the missing bytes, which throws `capacity`.
  - **Headers:** the Hugging Face token goes to `huggingface.co` only, and app headers go only to the same host
    across redirects. An HTTPS→HTTP redirect is refused, and a 416 restarts the file once.
  - **Transports:** `HTTPTransport` gains a `download(_:progress:)` requirement, with a default built on `get`.
    `BackgroundTransport` (iOS background `URLSession`, resume data, joining after relaunch) is the second
    conformer, with one instance per session identifier and no global registry.
- **Bundle status** (`InstalledBundle.status`, `verifiedStatus`): `notPrepared`, `ready`, or `blocked` with a typed
  reason (incomplete, missing files, unsupported schema, unknown or unsupported driver, invalid manifest, corrupt
  file), for any driver's bundle in a store or a local folder. The cheap form reads the manifest and stats the files
  the reference and the manifest declare; the verified form also hashes them, with progress.
- **`Device`**: architecture name (`AIModel.deviceArchitectureName`, injected so tests can fake it), available memory,
  and free disk space.
- **`Manifest`**: the Codable schema, its validation, and the zoo adapter.

## 6. AetherRuntime

### 6.1 Graph

`Graph` wraps a loaded `AIModel` + `InferenceFunction`. Its declared I/O comes from `InferenceFunctionDescriptor`:
`inputNames`, `stateNames`, `outputNames`, and `*Descriptor(of:)` for shapes and scalar types.

```swift
public struct GraphOptions: Sendable {            // per-instance; replaces every setenv in coreai-kit
    public var specialization: SpecializationOptions = .default   // compute units etc. (CoreAIDelegates)
    public var cachePolicy: AIModelCache.Policy = .default
}

final class Graph {                               // non-Sendable; owned by one engine/pipeline actor
    init(url: URL, function: String, options: GraphOptions) async throws   // AIModel.specialize(contentsOf:…) + loadFunction
    let signature: GraphSignature                 // names, shapes (−1 = dynamic), scalar types
    func run(_ bindings: inout Bindings) async throws                       // inputs + states + outputViews, no allocation
}
```

- **Specialization comes from the manifest and is never left at `.default`.** In M0, a dynamic-shape decoder under
  `SpecializationOptions.default` decoded at 4 tok/s. With `.gpu` and `expectFrequentReshapes = true` it decoded at
  274 tok/s (qwen3-0.6b, M5 Max). The compute unit is the manifest's required `graphs.<g>.compute`.
  `expectFrequentReshapes` defaults to true when the unit is GPU and any input or state has a dynamic dimension.
  The adapter writes `gpu` for every class. This was measured on 11 graphs in 5 classes: a `.neuralEngine`
  preference gave GPU-identical output on 9 (most likely not honoured), the one graph that clearly moved was 6× slower,
  and CPU failed or was wrong on 6 of 11.
- **Functions and warmup:** a graph with `functions` or `functionFamily` loads one `InferenceFunction` per phase or
  bucket, lazily, and they all share one `StateSet`. Warmup only ever uses the declared static shapes, or nothing when
  `warmup: false`. It never assumes a fixed S (the Gemma 4 S=1 graph rejects S=256).
- **`TensorBuffer`** owns an `NDArray`, which is allocated once from a descriptor resolved with
  `resolvingDynamicDimensions`. It exposes typed read/write through `mutableView(as:)`. Callers reuse buffers across
  steps; `Graph.run` never allocates.
- **`Bindings`** maps role-resolved names to `TensorBuffer`s for inputs, states and outputs. It is built once per
  shape and rebuilt only when a dynamic dimension changes. An input or output can bind the leading extent of a larger
  buffer, so one capacity-sized positions buffer serves every step (verified against real Core AI in the M1 gates).
  Inputs with `binding: static` are bound once per engine. A `table` source is owned or copy-on-write mapped per its
  `storage` (`auto` = owned when the residency budget allows). A `from` source aliases the producing graph's output
  without a copy. A `fill` source is generated once.
- **`StateSet`** is a named group of state buffers that knows how to `zero()`, `snapshot()` and `restore()`. Snapshot
  is a host or Metal copy.
- Lifetimes: Core AI's `MutableViews` are `~Escapable`. That lifetime escape stays in **one** audited helper inside
  `AetherRuntime`, the same `_lifetime(immortal)` pattern the fork uses, and nowhere else.
- **Pipelined execution** (`InferenceFunction.encode(…, to: ComputeStream)`) is an internal optimization of
  `DecoderEngine`; the public `Graph` API doesn't change. Design, verified in the lab spike (token-exact over 1200
  greedy tokens at KV capacity 2048 and 4096, plus 3k→4k long context, on qwen3-0.6b and hybrid qwen3.5-0.8b):
  - **Depth 3, greedy, GPU argmax.** Encode step N, then commit a small argmax kernel on the *same*
    `MTLCommandQueue` that backs the `ComputeStream`. Its output is step N+1's `input_ids`.
  - **Token slots.** Each in-flight step owns a small (64 B) shared `MTLBuffer` bound at offset 0. **Never** a view
    into a large or page-aligned buffer. Core AI orders its GPU read after the argmax only for suballocated buffers;
    a page-aligned token-history buffer (as at capacity ≥ 4096) raced and produced wrong tokens. Slots are allocated
    at load, and the engine asserts none is page-aligned.
  - **No per-step sync.** Tokens reach the host only in the argmax completion handler, which also releases a
    depth-sized gate.
  - **The ordering is observed behaviour, not a documented contract.** A delayed-argmax canary (about 64 steps)
    runs before the engine's first greedy decode (between that prompt's prefill and its decode, the state kept by a
    snapshot; at load with `Options.canaryAtLoad`) and falls back to depth 1 if it fails. With
    `Options.canaryRecords` a pass is recorded (keyed by the graph's hash, the GPU, the macOS build and the kit's
    greedy-path revision) and a later load of the same graph starts at depth 3 without it. Nothing decodes deeper than
    depth 1 before it has passed on that engine; a client that never takes the pipelined path never pays it. CI runs
    it at capacity ≥ 4096 for every bundle class. We also want Core AI to document the guarantee or add an explicit fence on `ComputeStream`.
  - **Depth 1** (encode + GPU argmax, one step in flight) covers CPU or non-greedy sampling, per-token inputs, and
    anything that needs the token on the host before the next `encode`.
  - **Measured on an M5 Max:** qwen3-0.6b `run()` ≈ 270, depth 1 ≈ 370, depth 3 ≈ 500–505 tok/s against the
    fork's ≈ 535 (0.90–0.94×). The hybrid's depth 3 runs at ≈ 234 against the fork's ≈ 238 (parity; host `encode`
    cost bounds it). Prefill goes through `encode` and reads only the logits rows it needs: converting every row to
    `[Float]` made `run()` prefill 8× slower. Each prefill call is drained before the next is encoded:
    chained calls with no host sync raced on the in-place states (the Qwen3.6-27B export: 2 of 8 identical
    938-token prefills came out different; drained, 8 of 8 matched one-token calls bit for bit).

### 6.2 DecoderEngine (the owned LLM engine)

There is one engine type for every causal decoder. Chat, VLM decoders, ASR-LLMs and the decision readout all use it.
Every async entry point is non-reentrant: a call that arrives during another operation is refused, not interleaved.

The text stack reaches it only through the **`LanguageEngine` protocol** (`Sources/AetherRuntime/LanguageEngine.swift`,
B1 in docs/BACKENDS.md): an `Actor`-constrained protocol at the token level, with an opaque `EngineSnapshot`, so a
second backend (an `AetherMLX` sub-package) plugs in under `Generator`, `ChatSession`, structured output, tools, the
FoundationModels bridge and the decision readout without touching them. `DecoderEngine` is its Core AI conformer;
Core AI specifics (`Options`, the canary, `decodeMode`, `description`, `sizing`) stay on the concrete type.
`Generator.engine` is `any LanguageEngine`: an existential costs one witness-table call per actor hop, which the
decode-speed gate measures against the concrete type (no regression at depth 3).

```swift
public protocol LanguageEngine: Actor {
    nonisolated var vocab: Int { get }                         // logits row width (the head's rows)
    nonisolated var maxCapacity: Int { get }
    nonisolated var hasRecurrentState: Bool { get }            // snapshot/restore instead of a partial rewind
    var position: Int { get }                                  // tokens resident in state
    var stateRanAhead: Bool { get }                            // pipelined recurrent steps ran past `position`
    var decodeModeDescription: String { get }
    func prefill(_ tokens: [Int32], logits: LogitsSelection) async throws(AetherError) -> Logits?
    func step(_ token: Int32) async throws(AetherError) -> Logits
    func rewind(to position: Int) async throws(AetherError)   // KV: drop positions beyond; recurrent: only to 0
    func reset() async throws(AetherError)
    func snapshot() async throws(AetherError) -> EngineSnapshot // position, byteCount, the engine's own payload
    func restore(_ snapshot: EngineSnapshot) async throws(AetherError) // validates before touching state
    func beginGreedy(first: Int32, limit: Int) async throws(AetherError)
    func nextGreedy() async throws(AetherError) -> Int32?      // the pipelined greedy path
    func endGreedy() async throws(AetherError) -> (fed: Int, overshoot: Int)
}
```

The implemented engine is `Sources/AetherRuntime/Decoder/DecoderEngine.swift` (M2). `hidden(at:)` (for the decision
heads) joins the protocol as an optional capability when M5 needs it. The engine-invariant checks
(`Tests/AetherTestSupport/LanguageEngineInvariants.swift`: greedy equals stepping, chunked prefill equals
token-by-token, two-turn reuse by rewind or snapshot equals a fresh turn) take `any LanguageEngine`, so every
backend runs the same suite.

- **Graph contract** (`decoder-lm@1`):
  - Inputs are `tokens [1,S]` and `positions [1,P]`. `S` is dynamic, or static per phase (`staticSequence`, such
    as step 1 and prefill 64). `tokens` may carry ids ≥ vocab when `inputEncodings.tokens.extensionIds` is declared.
  - States are `states.sequence` entries (KV pairs or MLA latents) with a declared `seqAxis`, plus optional
    `recurrent` states. Dtype comes from the descriptor (fp16 or bf16).
  - The output is `logits [1,S,V]` (`rows: all`) or `[1,1,V]` (`rows: last`). Asking a `last` graph for another
    position is a `manifestMismatch`, not a silent misread. `V` is the vocab unless `space` says slots, options or scalar.
  - Static inputs belong to the engine. `snapshot()` records which image or table is bound, not its bytes.
  - This matches today's zoo exports. The M0 spike confirmed it on qwen3-0.6b: `input_ids`/`position_ids` int32
    `[1×?]`, `keyCache`/`valueCache` fp16 `[28×1×8×?×128]` (sequence on axis 3), and `logits` fp16 `[1×?×V]`.
    Positions carry the whole range `0..<position+S`.
  - On the hybrid qwen3.5-0.8b bundle (decode-only), `input_ids` is static `[1×1]`. KV covers only the 6 attention
    layers, and two **static recurrent states** (`convState`, `recState`) cover the 18 linear-attention layers. The
    `states.kv` / `states.recurrent` roles must come from the manifest, because shape heuristics misread `recState`
    as a KV cache.
- **KV capacity is derived from memory at load.** The default capacity is `min(maxContext, kvCapacityCap[platform],
  what fits the device memory budget after weights)`, and a dynamic axis grows geometrically up to it. "After
  weights" is the model's charge: the larger of what load measured (the files' size, or the Metal delta across the
  loads) and a declared figure, `Options.modelCharge` `.declared(bytes:)` or, for a bundle load with `.qualified` (the
  default), the kit's qualified figure for the export on the chip (`DecoderEngine.qualifiedModelBytes(for:device:)`, keyed by the manifest's `contentDigest` and the Core AI
  architecture, as H3's `qualifiedFootprints` are; docs/VLM.md §5). What must fit
  is the peak, not just the state at capacity (`KVSizing.peakBytes`): the last growth's copy holds the previous
  allocation beside the new one, and on recurrent models `Options.reservedSnapshots` host snapshots at capacity
  (default 3, `Generator.maxSnapshots`: the two it keeps plus the one it reuses while taking their replacements). The
  engine supplies a snapshot's cost; the snapshot policy stays the client's. An app may request a capacity; asking
  beyond the cap throws `capacity`. A static axis fixes the allocation; a smaller requested capacity still limits the
  tokens, and a larger one throws. `functionFamily` graphs move
  between capacity buckets by copying KV into the next bucket's state.
  Rewinding attention-only models is O(1), because the position counter just moves back and stale slots are
  overwritten. Hybrid and SSM models can't rewind partially, so they rewind by `restore(snapshot)`. The Generator takes
  a snapshot at the end of each prompt, which replaces the fork's `checkpointAfter`.
- **Prefill is always chunked, with at most `prefillChunk` tokens per call (default 512).** This is a correctness limit.
  In M0, a single 896+-token batch on qwen3-0.6b produced logits off by 7–16 from both chunked and token-by-token
  feeding, and at 2048 tokens it changed the greedy output. Batches of ≤ 768 tokens matched. Chunking is also faster
  (3.8k against 2.7k tok/s at 3072 tokens). The schedule, all from the manifest, never from a bundle name or env var:
  1. If a `prefill` phase exists with static S=C, feed full chunks on `prefill`, then the remainder on `step`.
     With `padTail`, a padded final chunk replaces the remainder; a 64-token tail fed one token at a time costs as
     much as 15 chunks. In M0, LFM3's pf64 prefill ran at 2.1–5.5k tok/s against 162 one at a time, within tolerance.
  2. Else, if `step` has static S=1, feed one token per call.
  3. Else, feed dynamic chunks of ≤ `prefillChunk`.

  The parity gate checks chunked prefill against token-by-token feeding at about 3k tokens for every model.
- **Sampling** runs on the CPU over `Logits` in v1: greedy, temperature, top-k, top-p and repetition penalty, all with a
  seeded RNG. A GPU sampler is an optimization behind the same interface.

### 6.3 Registry

```swift
public protocol ModelDriver: Sendable {
    static var id: DriverID { get }                  // "decoder-lm@1", "image-detector@1", …
    associatedtype Loaded: Sendable
    static func load(_ bundle: InstalledBundle, options: LoadOptions) async throws -> Loaded
}
```

Each task module registers its drivers when its product is linked; `Registry.default` is assembled from the linked
modules. `ModelHost.load(catalogID)` resolves the entry, checks that a driver for `entry.driver` is registered, then
installs and loads the model. A missing driver produces `AetherError.unsupported(driver:)` **before** anything downloads.

### 6.4 The generative foundation (G0)

What the image, video and speech drivers share, in `AetherRuntime/Generative/` (no driver code). It lives one layer
below every task module that needs it, beside the sampler and `MemoryBudget`, rather than in a new module.

- **Manifest blocks** (AetherCore, MANIFEST.md §5.1–§5.3): typed `schedule`, `latent` and per-graph `residency`,
  with closed vocabularies.
- **`FlowMatchSchedule`**: sigmas, timesteps and the Float Euler update, in the reference's arithmetic order, so they
  are bit-identical to 0.0.x's Krea and FLUX.2 schedules.
- **`SeededGaussianNoise`**: SplitMix64 + double Box–Muller. It is prefix-stable and the same stream 0.0.x's Krea,
  FLUX.2, H3 and Kokoro drew, so H3 reads consecutive ranges of one call.
- **`GeneratedImage`** (planar float32 `[-1, 1]`, ties-to-even RGB8, PNG) and **`GeneratedAudio`** (planar PCM, WAV).
- **Residency and measured footprints:**
  - `GraphResidency` loads graphs on demand, measures each phase and releases graphs per a `ResidencyPlan`.
  - The plan keeps everything resident if the measured peak fits, else releases per phase, else refuses before
    loading.
  - Each phase's footprint is its sampled peak and the bytes it holds at its end, read as the larger of
    `MTLDevice.currentAllocatedSize` and `phys_footprint` (0.0.x saw the footprint miss Metal memory; the H3 spike saw
    it include it, so neither alone is trusted). They go in a `FootprintLedger` keyed by model and profile, which can
    be seeded with qualified values.
  - All resident, a phase that runs again adds its growth to what it held (a new shape's specialization grows the same
    graphs). That sum assumes each occurrence began with the phase's memory counted, which `phys_footprint` doesn't
    promise: part of a resident graph's memory can drop out of it between requests and come back when the graph runs
    (Depth Anything 3's gate: ~120 MiB a request, so 15 requests recorded 1137 / 1122 MiB for a model of about 330).
    So a phase's held bytes, and its peak, are capped by the level above where the process stood before any graph
    loaded, less what the other phases hold. The measurement stays process-wide: what the caller allocates during or
    between requests can still raise it (DA3's gate now records 374 / 359 MiB; the ~30 MiB over the first request's
    343 / 328 are the gate's own images and maps), but it no longer accumulates.
  - A measurement holds only for the shapes it ran at: each distinct input shape keeps its own memory until the model
    is released (lab/h3-spike), so a profile pins its shapes.
  - Graph file sizes stand in until a phase is measured, and the plan reports `isMeasured: false`. A manifest with no
    `residency` at all (Kokoro) plans with what its driver measured under the phase it opens (`unphasedPhase`).
  - After graphs are released (per phase, or on a profile change) the next phase measures from where the released
    phase started: their memory comes back seconds late, and a baseline still holding it under-counts. That
    overestimates instead.
  - **`ResidentAdmission`** (AetherHost) is each pipeline's graphs and their admission across generations. It plans
    against a shared `ResourceCoordinator`'s available bytes plus the pipeline's own reservation, or against the
    `MemoryBudget`, adding back the resident graphs' bytes when the budget is what the process may still allocate
    (that figure already excludes them). It reserves the plan's peak for the generation, then shrinks the reservation
    to what stays resident, so another pipeline can't take memory resident graphs use; a failure, a refusal or an
    unload releases the graphs and the reservation together.
  - Graphs whose shape follows the request (Krea's unpadded text rows, in segments that load without the reshape hint)
    keep one specialization per shape; past `maximumShapes` (4) distinct shapes they are released before the next
    generation, so memory stays near what was measured.
  - A profile change releases every graph, unless the pipeline shares its graphs across profiles
    (`ResidentAdmission.Settings.profileSharing`, Krea 2 since 0.2.4). Then the phases it names (Krea 2's prompt
    phase, whose shapes follow the prompt and the pictures, never the canvas) stay resident and are measured once
    under no profile; the others stay too while every graph fits all resident with the new profile counted as one more
    specialization (each canvas a full copy until measured), and otherwise only they are released and reload for the
    new profile alone. A profile kept this way runs warm when it comes back.
- **Measured, G0 gate (qwen3-0.6b, M5 Max):**
  - A graph load allocates almost nothing (+0.4 MiB for 320 MiB of files).
  - Memory arrives with the first run: +1.33 GiB peak, held while loaded, about 4× the files. So load deltas measure
    nothing, and file sizes badly underestimate.
  - A released graph's memory comes back about 5 s later (0.0.x: 1–6 s). So the per-phase peak counts each phase on
    top of what the phase before it held.
  - That holds only if no older release is still returning: several short phases, or back-to-back generations
    (SD-Turbo's phases are sub-second), overlap more. So per phase there is a reclamation boundary: a `ReleaseLog`
    (one per `ResidentAdmission`, across its residencies and generations) keeps each release's bytes and time, and a
    phase begins only once no more than the plan's overlap for it (`ResidencyPlan.overlap`) was released within the
    last 6 s, sleeping until the oldest releases age out. The wait is by time alone, since the probe can't tell a
    returned release from other allocations; it costs latency only in per-phase mode, when memory is short. All
    resident never waits.
- **`EpsilonEulerSchedule`** (G1): Diffusers' Euler epsilon step from the manifest's captured tables, in Float in
  Diffusers' order.

### 6.5 AetherImage (G1–G3)

Image generation drivers, on the generative foundation. The first is **`latent-diffusion@1`** (SD-Turbo):
`LatentDiffusionPipeline` is an actor that encodes the prompt (`CLIPTokenizer`, in AetherRuntime since M4d so CLIP's
text tower shares it, because swift-transformers' BPE lacks CLIP's `</w>`), runs the U-Net per step with the latents on the host (seeded NCHW noise × `initNoiseSigma`,
scaled input, the table's timestep, the Euler epsilon update), then the VAE decoder.

- Before each generation it plans residency from the `FootprintLedger` (keyed by model and `<width>x<height>`), fits
  the plan's peak to a shared `ResourceCoordinator` (reserving it) or a `MemoryBudget`, and refuses before loading if
  nothing fits. Graphs that stay resident are reused across generations.
- Every generative driver loads a model value, not the pipeline: `LatentDiffusionModel`, `Flux2KleinModel`,
  `Krea2Model` (which also needs the app's filter) and `KokoroModel`. Its `options` start from the `LoadOptions` cache
  settings, and the app sets the coordinator, GPU admission (default: `GPUAdmission.shared`) and ledger there before
  making the pipeline (`LoadOptions` is AetherRuntime's and can't carry AetherHost's types).
- Each graph is checked against its manifest role when it loads (`SignatureValidator`); a request for a size the export
  doesn't have (`latent.sizes`) is refused before any work.
- Generations run one at a time, in GPU priority order (§10); cancellation stops between graph calls, and any failure
  releases every graph.
- **Measured (gate, M5 Max, float32 512²):** phase peaks 1.25 GiB (prompt), 3.5 GiB (steps), 1.25 GiB (image); 4
  steps take under a second warm. Per phase that is about 4.8 GiB, too much for an iPhone, so iOS takes a mixed-precision
  export (fp32 text encoder, fp16 U-Net and VAE): about 1.7 GiB at peak, qualified on an iPhone (docs/DEVICE.md).

The second is **`flux2-klein@1`** (FLUX.2 [klein] 4B, G2). `Flux2KleinPipeline` has the same shape (the options,
request, admission prologue and load-time contract check are shared: `ImagePipelineOptions` (an alias of AetherHost's `PipelineOptions`, which speech uses too and vision and video will), `ImageRequest`), with
FLUX.2's host recipe:

- The prompt is the bundle's Qwen3 chat template (thinking off) through AetherText's `TokenizerAdapter`, right-padded
  to 512 ids with a mask; every row, padding included, conditions the denoiser.
- The transformer is three segments chained by their carries. The driver wires them from the manifest's
  `source.from` bindings, checked once at load, and binds the same arena buffers across calls: the text rows, the
  rotary tables (built on the host per `flux2.rotary`), the carries and the shared condition.
- Packed latents start from the seeded stream in packed-token order, go in as fp16, and take the float32 Euler update on
  the host with the empirical shift's μ for the generated token count. The packed tokens, in raster order, are the
  decoder's `[rows, columns, 128]`.
- macOS only in 0.1.0: on iOS the pipeline refuses (`unsupportedDevice`) before anything loads. Reference images are
  deferred.
- **Measured (gate, M5 Max, int8 512², 4 steps):** phase peaks 3.2 GiB (prompt), 5.6 GiB (steps), 1.2 GiB (image);
  about 15 s cold (loading included) and 1.4 s warm.

The third is **`krea2@1`** (Krea 2 Turbo, vanilla and realism, G3). `Krea2Pipeline` has the same shape again, with
Krea's recipe and the content filter its license requires:

- **Content filter.** The Krea 2 Community License (§4.2) requires a deployment to filter output, and the deployer is
  the app. `Krea2Driver.load` gives a `Krea2Model`, not a pipeline; a `Krea2Pipeline` is only made with the app's
  `ContentFilter` (`model.pipeline(filter:)`, or the initializer), so there is no default and no unfiltered path. The
  filter reviews the prompt before any work (nothing loads for a refused prompt) and the finished image before it is
  returned (a refused image is discarded); a refusal is `generation(.contentRefused(stage:reason:))`, and a filter that
  throws fails the generation (fail closed). What the filter does is the app's choice; a pass-through filter is the
  app's decision, documented as such.
- The prompt is `krea2.prompt.systemPrefix + prompt + suffix`, tokenized without added specials and never padded; a
  longer rendering keeps its first 541 ids and its last 5. The text encoder drops the 34 prefix rows, so the
  conditioning is exactly the real rows.
- Four segments chained by their carries, wired from the manifest's `source.from` bindings as for FLUX.2; the host
  builds one image rotary table (`(0, row, column)`, split halves). Carries stay float32; latents go in as fp16 and take
  the float32 Euler update with the fixed exponential shift (μ 1.15).
- macOS only in 0.1.0. Reference images and refine are reserved (the first export has no vision graph or VAE encoder).
- **Specialization:** the four segments and the VAE load without `expectFrequentReshapes`. With the hint, every
  segment's carries came back non-finite on the GPU (Xcode 27.2, M5 Max), while the exporter's Python check, which
  passed no hint, was exact; the text encoder keeps the hint and is exact (row cosine 0.999999).
- **Measured (gate, M5 Max, fp16 512², 8 steps; both variants alike):** phase peaks 7.2 GiB (prompt), 26.6 GiB (steps),
  1.4 GiB (image); released per phase that plans to about 34 GiB, above `MemoryBudget.platformDefault`'s half of a
  64 GB Mac, so image pipelines default to `MemoryBudget.imageGeneration` (three quarters of RAM on macOS, about Metal's
  recommended working set). About 70 s cold (loading included) and 6–7 s warm.
- **Optional tiled VAE decode:** `try await pipeline.setDecoderTiling(tileSize: 512, overlap: 256)` uses overlapping
  tiles with cosine weights and normalized accumulation. Tile sizes and overlap are output pixels, multiples of 16;
  the tile size is at least 32 and overlap is smaller. Edge tiles shift back to keep one decoder shape, and one
  input/output buffer pair is reused throughout decode. Canvases that fit in one tile use a full decode. Passing
  `tileSize: nil` restores full decoding. Changing the setting waits for the pipeline's turn and releases its graphs
  to discard earlier decoder specializations; tile policies have separate admission profiles. Tiling approximates
  global attention and changes pixels slightly. At 1024² on the harbor reference, isolated decoder Metal allocations
  fell from 11.49 to 2.54 GiB with SSIM 0.995 / PSNR 44 dB against the full decode; decoding took about 1.4 s instead
  of 0.5 s in the Python benchmark. `Forge/krea2/bench_krea2_vae_tiles.py` reproduces the comparison under
  `scripts/gpu-lease`; `Forge/krea2/vae-tiling-report.json` records the measurements.
  A fresh-process native comparison on the masked realism export (1024², 8 steps, mug prompt) sampled a whole-render
  peak of 46.36 GiB with full decode versus 37.41 GiB with tiles; the tiled image reached SSIM 0.99992 / PSNR 66 dB
  against full decode. Native debug decode time increased from 1.08 to 2.79 s.

### 6.6 Device chains, weight banks and shape profiles (G4 step 1)

The runtime pieces H3 needs, measured in `lab/h3-spike` and built on the 0.0.x prototype's working patterns
(`Sources/AetherRuntime/Chain/`).

- **`GraphChain`:** call *i*'s output is call *i + 1*'s input with no host copy. The chain owns two slots of the
  linked tensor and alternates them (never an output over its own input), binds the head and the other slot itself,
  and refuses a call that rebinds them. On a Metal arena (`TensorArena.metal()`) every call is *encoded* on one
  `ComputeStream`, which orders consecutive calls, so the chain waits once at the end or at a `synchronize()` the
  driver places; on a host arena every call is `run()` (the unchained reference path, and the one fakes take).
  Every exit, a cancellation or an error included, waits for the encoded work before the arena is lent back.
- **`WeightBanks`:** one weights-as-inputs graph serves every block. Two banks of its weight inputs are refilled with
  `pread` from the installed bundle's files (a `WeightTable`, MANIFEST.md §5.8): no Hugging Face cache, no per-open
  re-hashing (the store verified the files at install; the driver holds the reader lease). The sync rule is
  enforced: a bank whose buffers a call since the chain's last `synchronize()` bound can't be refilled. The order is
  encode block *i*, load block *i + 1* into the other bank while the GPU runs, synchronize.
- **`ShapeProfile`:** each distinct input shape keeps its own specialization's memory until the model is released,
  so a measured footprint holds only for the shapes it was measured at. A profile names a graph role's allowed input
  shapes; a chain with a profile refuses a call outside it before anything runs, and the profile's `identity` keys its
  `FootprintLedger` entries. `Graph.distinctShapeCount` counts the shapes a graph has specialized.
- **`SerialGate`:** the runtime's one busy policy is to queue, not fail; a chain's runs take turns through a gate that
  chains sharing graphs share. No per-call byte cap: admission owns the limit, from the measured entry.
  - It is the kit's one request-serialization primitive (second review, batch C): `Generator`, `ChatSession`, the
    SD-Turbo, FLUX.2, Krea and H3 pipelines, `KokoroSpeechSession`, `StatelessPipeline` (every vision and embedding
    driver) and `GraphChain` take their turns through one, where each had its own busy flag and continuation array.
  - Semantics, the same everywhere: FIFO; a caller cancelled while it waits leaves the queue at once with
    `CancellationError` (before, most sites kept it queued until its turn came, then checked), and one already
    cancelled on arrival, or as the turn reaches it, passes the turn on and never runs; the holder's turn is released
    when its body returns or throws, cancellation included; an optional bound refuses one more waiter with
    `admission(.queueFull(limit:))`. Every site keeps its unbounded wait. `unload()` uses
    `withTurnIgnoringCancellation`, so it always waits for the running request and then runs.
  - GPU priority ordering stays separate (`GPUAdmission`, `PriorityInferenceQueue`): a pipeline takes the GPU first,
    at the request's priority, then its own turn, so priority also orders one pipeline's requests. `ModelHost`'s
    waiters are callers joining one load (keyed, already cancellable), not a turn queue, and stay as they are.
- **Measured (gate, M5 Max, the 64-wide fixture block, 6 blocks × 256 rows, float16):** chained and banked calls
  are byte-identical to the unchained path, and so are calls encoded back to back with one wait; 9.2 ms against
  49.7 ms unchained.
- **On the real H3 block graph (G4 step 2a gate, M5 Max):** the exporter's own 22-input body graph (base + dynamic
  Turbo LoRA, about 750 MB of bf16 weights a block) with seeded random weights in the real shapes, 4 blocks × 4096 rows:
  the device chain's output is within 0.0051 relative L2 of the original block on the CPU after each block, and its
  bytes equal the unchained path's (a host-arena chain). The graph itself is 32 KB; one specialization per profile.

### 6.7 AetherSpeech (G5)

**`kokoro@1`** (Kokoro-82M, MANIFEST.md §5.9). `KokoroSpeechSession` (an actor, `Registry.speech`) turns validated
phonemes into 24 kHz float32 PCM (`GeneratedAudio`):

- **Phonemes, not text.** `KokoroPhonemes` walks `unicodeScalars` against the bundle's vocabulary and refuses unknown
  symbols, an empty string or more than 510 scalars; no normalization (Swift's `String ==` treats `a` + U+0303 and
  `ã` as equal, Kokoro doesn't). Text goes through an app-supplied `SpeechPhonemizer`: no G2P ships (misaki falls back
  to espeak-ng, GPL-3.0).
- **The recipe:** the voice table's row `phonemeCount − 1` styles both graphs; `durations` gives per-token sums;
  the host rounds `max(1, roundHalfToEven(sum / speed))` in float32 and repeats each token's features for its frames,
  zero-padded to the smallest bucket (64…4096); the decoder takes the valid `frames` count and seeded harmonic noise
  (`SeededGaussianNoise`, `[1, bucket, 600, 9]`) and the host keeps the first `600·frames` samples. Segment `i` of a
  request uses seed `seed &+ i` and is delivered as soon as it decodes.
- **Frames and memory:** utterances past the session's frame cap (the manifest's per platform: 1024 on macOS, 512 on
  iOS) are refused after the durations call, before decoding. Both graphs stay resident (no `residency` phases);
  admission plans from the measured footprint keyed by the cap's bucket (the decoder keeps every bucket it ran at),
  else the files, and reserves from a shared `ResourceCoordinator` when one is set. `prewarm` runs every bucket up to
  the cap once.
- **Placement:** both graphs on the GPU (durations with the reshape hint, the bucketed decoder without). Swift's Core
  AI runtime traps loading `durations` for the CPU on macOS 27.2 (`loadFunction`), the placement 0.0.x and Python used.
- One request at a time, in order (queue, not fail); cancellation stops between graph calls; any failure releases the
  graphs and the session stays usable; `unload()` waits for the running request. Qualified on an iPhone at the
  512-frame cap (docs/DEVICE.md).
- **Measured (gate, M5 Max, 5 cases):** frames exact; rel. L2 0.0076–0.032 against upstream on the CPU; held
  3.0 GiB, peak 3.2 GiB with buckets up to 1024 specialized.

**Speech recognition (#229, in progress; first model Parakeet TDT 0.6B v3).** The shared input half lives in
AetherRuntime beside `ImageInput`, so any module that takes audio uses it:

- `AudioInput`: samples, a `GeneratedAudio` or a file (Audio Toolbox's `ExtAudioFile`; AVFAudio would leak CoreMedia conformances into the API baseline), checked against `maximumDuration` (an hour by
  default) before decoding; `monoSamples(sampleRate:)` averages the channels and resamples.
- `AudioResampler`: SciPy's `resample_poly` (Kaiser β 5 `firwin`, polyphase, in Double), the one filter the kit checks.
- `LogMelSpectrogram`: the `preprocess.audio` recipe (MANIFEST.md §2.5), one pipeline that covers NeMo/Parakeet and
  Whisper; the DFT is two `vDSP_mmul`s against a cached basis, so any `nFFT` works (Whisper's 400 is not a vDSP size).
- Known answers from Transformers' `ParakeetFeatureExtractor` and `WhisperFeatureExtractor`, librosa and SciPy
  (`Forge/audio/fixtures_preprocess.py`).
- **Parakeet TDT 0.6B v3 export (`Forge/parakeet/`, driver `tdt-transcriber@1`).** The FastConformer encoder and its
  projector are one Core AI graph, a single static function over a 40.96 s window (4096 mel frames → 512 encoder
  frames of 80 ms), fed zero-padded features and the valid count. The TDT prediction network (2-layer LSTM, 640) and
  joint (`head(relu(enc + dec))`, 8193 tokens + 5 durations) run on the host from float32 tables: a step is a few
  matrix-vector products, cheaper than a graph call. Export patches: the relative shift as a gather, integer
  subsampling lengths, and the mask applied after both attention terms with a float32 softmax (float16 padding rows
  never turn NaN). A dynamic-length graph compiled once those were in, but MPSGraph placed a region on the Neural
  Engine that fails, and Python's Core AI binding can neither forbid it nor set the reshape hint; separate static
  bucket functions each keep their own weight copy (47 GB peak for five). Gate (M5 Max, 16 LibriSpeech clips):
  float16 encoder rel. L2 ≤ 0.0063, tokens exact, no timestamp shifts, WER 3.05% as upstream float32; ~23 ms a
  window after a 0.14 s first call; bundle 1.29 GB.
- **`Transcriber` (`tdt-transcriber@1`, MANIFEST.md §5.11).** An actor on AetherHost's `StatelessPipeline`, like the
  vision drivers: `AudioInput` → mono 16 kHz → `LogMelSpectrogram` (CPU) → the encoder at its mel bucket (GPU, one
  grant per window) → the greedy TDT decode on the CPU (`vDSP_mmul` matrix-vector products over the tables, ~25 MB
  of LSTM and joint weights read once at init) → `TranscriptSegment`s with token and word times (80 ms frames).
  `transcribe(_:)` streams a segment per window and `transcript(_:)` collects them. Long-form: audio past one
  window (40.96 s) runs in windows that overlap by 2 × 4 s of context; window k starts at k × 32.96 s and keeps the
  words whose first token starts in its middle (the first from 0, the last to the end), so each word is decoded with
  context on both sides and comes from exactly one window. Each window computes its own features (per-feature
  normalization per window, as a short clip has). `Aether.transcribe` is the one-call path. Known answers for the decode and detokenizer from the Python reference
  (`Forge/parakeet/fixtures_transducer.py`); the gate (`TranscriberGateTests`) runs the bundle from upstream's
  features and from the WAV files through Kit's own features. Measured (M5 Max, 16 LibriSpeech clips): tokens exact, no
  frame shifts, the same text from the WAV files as from upstream's features, WER 3.05% as upstream; 5.9 s for the
  first request (load and specialization), then 0.07–0.22 s from audio to transcript; 1.3 GiB held.

### 6.8 AetherVideo (G4)

**`minimax-h3@1`** (MiniMax H3: FL2VA weights with the Turbo 8-step LoRA, MANIFEST.md §5.10). `MiniMaxH3Pipeline` (an
actor, `Registry.video`) turns a prompt into 24 fps RGB8 frames and 32 kHz stereo audio (`GeneratedVideo`), on §6.6's
runtime pieces:

- **Prompt:** the bundle's tokenizer without added specials; the embedding rows gathered on the host from the row
  source; 50 conditioner-layer calls as a `GraphChain` over `WeightBanks` (weights streamed from the bundle into two
  banks while the GPU runs the other), with the text rotary tables' first T rows; then the refiner (one weight block,
  a host run). The tap moves between the Metal arena and the host one as bytes (`TensorBuffer.copyBytes`).
- **Steps:** per step the host builds Diffusers' layout (`[text | audio | video]`, positions in Double narrowed once,
  `build_row_timesteps`, AdaLN tags, the 3-axis rotary), writes each block's AdaLN table, padded to the recipe's
  largest cardinality (exact; the body then specializes once a render), and the heads' padded timestep embedding;
  pack (host) → the 50-block chain (GPU, weights streamed) → heads (host) → both scheduler arms (0.0.x's data-ward
  blend in float32). A `ShapeProfile` pins the body's hidden and table shapes for the profile.
- **Decode:** per temporal window (7 latent frames at stride 5) the 256 px tiles of the source VAE's split, each a
  host run of the bf16 tile decoder, blended vertically then horizontally and cropped; windows cross-faded over 5
  frames; ImageNet-denormalized to RGB8. The audio decoder at the profile's fixed latent count gives planar PCM.
- **Noise:** Kit's seeded stream in 0.0.x's order (the source video tensor, then the audio rows).
- **Specialization:** no graph takes `expectFrequentReshapes`. With it, the GPU's bf16 numerics drift from the path
  `check_h3.py` qualifies against the original modules (the step-0 head velocities moved 5.4%, 10.8% at step 1);
  without it the driver is bit-identical to that path, step 0 and step 1 alike (gate). The conditioner specializes
  per prompt length within its phase.
- **Memory:** residency planned per profile through `ResidentAdmission`, from the ledger seeded under the pipeline's
  key with the qualified profile's measured phases (`qualifiedFootprints`); an unmeasured graph stands in as its file
  plus two banks of its largest weight block. Options are `PipelineOptions` (`VideoPipelineOptions`; absent memory
  means `MemoryBudget.videoGeneration`, three quarters of RAM), and `MiniMaxH3Driver` loads a `MiniMaxH3Model`.
- **Keyframes (FL2VA):** `VideoRequest.keyframes` (`VideoKeyframes`: `.first`, `.last`, `.firstAndLast`, each a
  `VideoKeyframe` of RGB8 at the canvas). In the prompt phase each keyframe goes through the tiled VAE encoder (host
  runs of the tile graph, then the canvas's tail) and the canvas's vision tower (one weight block on the host); the
  conditioner chain runs over the presentation (labels, vision blocks, prompt) with M-RoPE tables gathered from the
  text ones and runs in segments so DeepStack's bf16 adds happen on the host after layers 0–2. The steps lay out
  `[text | conditions | audio | video]` (MANIFEST.md §5.10), the conditions noised first from Kit's stream and left
  alone by the scheduler. A keyframed generation is admitted under its own ledger key (`<profile>/fl2va<n>`).
- **Measured admission (H2):** a generation runs only under a measured envelope for its key and recipe on this export
  and Core AI architecture (`h3.envelopes`, MANIFEST.md §5.10), on a device with the profile's minimum physical memory;
  an unmeasured one is refused before anything loads. The ledger is seeded from the envelopes. The memory gate runs
  with `VideoAdmissionPolicy.measuring` (SPI; every profile, planned from its files, nothing seeded). A refusal is a
  typed `VideoRefusal`; the envelopes are not part of the export's identity (`contentDigest`).
- **Preflight and clip limits:** `clipLimits(profile:keyframeCount:)` gives what a clip leaves its prompt
  (`VideoClipLimits`: the export's bounds, the keyframes' presentation tokens, the clip's packed rows, the longest
  and shortest prompt), before there is a prompt or keyframe pixels; `preflight(_:)` resolves a whole request as
  generation does (profile, recipe, the prompt's and presentation's tokens, packed rows, admission key and envelope)
  and throws what generation throws before waiting. A prompt too long and a clip too large at its size are
  `VideoRefusal.promptTooLong` and `.tooLargeAtSize`, thrown as `AetherError.capacity` and read back by
  `VideoRefusal(_:)`, so a host refuses early without redoing the arithmetic or matching text. Both run on the CPU with nothing loaded.
- **Streaming frames:** `generate(_:onProgress:frames:)` hands each decoded frame (`VideoFrame`) to an async sink in
  order as its window is stitched and keeps none, so the pipeline holds one window's frames, not the clip's (5 s at
  960×544 is about 190 MB of RGB8); the returned clip has empty `frames` and its `frameCount`. A sink that throws
  stops the generation between frames and releases its graphs. `generate(_:onProgress:)` keeps every frame as before.
- **Seed:** `GeneratedVideo.seed` is the seed the clip came from.
- macOS only (`unsupportedDevice` on iOS before loading).
- **Measured (gates, M5 Max, 960×544×124 turbo8, debug build):** the first two steps bit-identical to the graph
  reference; a whole clip and its repeat bit-identical, 425 s each (the debug build's host decode and stitching
  dominate); phase peaks 4.2 GiB (prompt), 9.7 GiB (steps), 1.4 GiB (image), each within the 18 GiB bar.
- **Measured, keyframes (gate, same host and build, a rendered geometric keyframe):** the anchored frame against its
  keyframe 33.8 dB (first), 34.2 dB (last alone), 34.6 and 34.6 dB (first + last), each above the 30 dB bar (0.0.x
  measured 31.9–35.5 dB); 457–506 s a clip; phase peaks 6.9–7.0 GiB (prompt, with the vision tower and encoder),
  10.7–11.2 GiB (steps), 2.0–3.0 GiB (image), within the 18 GiB bar.

## 7. AetherText

- **`TokenizerAdapter`** wraps swift-transformers' `Tokenizer`. It reads special ids (pad, eos, stop markers) from the
  bundle's tokenizer config and the manifest. Nothing is hardcoded. Three rules come from measurement:
  - **BOS:** the chat template owns BOS and the runtime adds none. swift-transformers `applyChatTemplate` is
    token-identical to HF `apply_chat_template` on 11 chat bundles × 3 message shapes, and that parity script
    becomes a per-entry adapter gate.
  - **Stops:** the source model's `generation_config.json` `eos_token_id` list, unioned with the tokenizer eos and
    pinned per entry. Gemma 4 needs `<|tool_response>`, its tool-call hand-back, besides `<eos>` and `<turn|>`.
  - **Source:** a tokenizer is loaded only from a hashed, installed asset. There is never a hub fetch at runtime.
- **`PromptRenderer`** is a protocol. `JinjaChatTemplate` is the default, and it handles `enable_thinking` along with the
  "template ignores the flag" fallback. Family-specific renderers, such as Gemma's, register by `driver` or `template`
  id rather than through a catalog-id check.
- **`Generator`** is the single decode loop shared by ChatSession, the FoundationModels executor, VLM and future audio-LLMs:
  - It keeps a token mirror of the engine state and reuses the common prefix through `rewind`/`restore`.
  - It snapshots after each prompt on hybrid models, at the end of its rendered history, and at the end of its system
    turn (the system prompt and tools), which is kept across conversations; a prompt with images at the end of the
    turn holding its last image. A snapshot records the images fed before its end (content digest and place) and is
    reused only by a prompt with the same ones there; the prompt's images are bound before the restore, and the tower
    encodes only those the engine doesn't hold, so repeated questions about one picture skip the tower and the shared
    prefill. At most four are held (`Generator.maxSnapshots`, what `Options.reservedSnapshots` reserves).
  - With thinking off it renders past assistant turns with the empty thinking block the generation prompt fed
    (`RenderOptions.preserveThinking`, the template's `preserve_thinking`), so the next turn's prompt extends the
    state the reply left instead of diverging at the previous turn's first reply.
  - It checks stop sequences, detokenizes incrementally and parses tags (`thinking`, `tool_call`), driven by
    `OutputProfile` from the manifest.
  - Constrained decoding (JSON Schema, `@Generable`) is a logits mask applied inside the same loop. It is available
    whenever the engine exposes logits, and with the owned engine it always does.
  - It emits `AsyncThrowingStream<GenerationEvent>`. Batching events for UI cadence is **not** its job; that is a
    helper in the UI layer.
- **Ported from 0.0.x and validated against its fixtures (port-language):**
  - **Sampling:** repetition penalty → constraint → temperature / top-k / top-p (no full-vocab sort) → one seeded
    draw. `SeededRandom` is xoshiro256** seeded by SplitMix64; it matches 0.0.x's draws and the 18 rows recorded from
    HF Transformers. A plain `SplitMix64` remains separate for the generative noise stream (G0).
  - **Structured output** is a `JSONSchemaConstraint` behind the `LogitsProcessor` hook
    (`begin(prompt:)` / `accept(_:)` return a `TokenConstraint`). It walks a byte trie of the vocabulary, so it needs
    a byte-level tokenizer; FoundationModels' guided generation is advertised only then.
    - **Thinking delimiters are matched by token id.** Inside a structured value, tag text is plain value text.
    - Whether the reply starts inside thinking is decided from the prompt.
    - Unenforceable schemas (`enum` or `const` on non-strings, empty `anyOf`, cycles that consume no byte) are
      refused at compile time.
    - The schema instruction goes at the end of the current user turn, so prefix reuse survives when structured
      and plain turns alternate.
  - **Text stream:** stop strings apply to response text only (not thinking or tool calls), with grapheme-safe
    hold-back. Reasoning framing drops the newlines around the tags. Special tokens contribute no text, except the
    manifest's tags.
  - **Tools:** a `ToolDialect` per manifest `toolDialect`; `hermes-json` and `qwen-xml` are implemented. A body may
    hold several calls. Hermes arguments are kept byte for byte (qwen-xml values as JSON strings, in order), so the next turn renders exactly what the model wrote. A body
    that doesn't parse is surfaced as text.
- **`ChatSession`** (actor) holds the history, configuration and a Generator, and nothing more.
- **AetherFoundationModels:**
  - `AetherLanguageModel: LanguageModel` and its executor sit on the same Generator.
  - Tool-call dialects (Hermes/ChatML, LFM3, …) are `ToolDialect` types chosen by manifest `tokenizer.toolDialect`.
    The adapter may infer this field; the runtime never probes for it.
  - Capabilities are derived from the manifest: tools if a dialect is declared, reasoning if thinking tags are, and
    guided generation always.

## 8. AetherVision and AetherEmbeddings

- **Image input and preprocessing** (M4a), in AetherRuntime (`Vision/`), one layer below the task modules, because
  AetherVision, AetherEmbeddings (page retrieval) and AetherDecide (vision towers) all take images and never depend on
  each other (§3), as with `GeneratedImage` (§6.4):
  - **`ImageInput`** is the value an app passes: `init(_ cgImage:)` or `init(contentsOf: url)` (`CVPixelBuffer` comes
    with the live-camera slice), with an alpha policy (`dropAlpha`, Pillow's `convert("RGB")`, the default; or
    `composite` over a colour). Nothing decodes until it is prepared.
  - **`ImagePreprocessor`** is the manifest-driven transform, configured by the typed `preprocess.image`
    (MANIFEST.md §2.5): ImageIO decode with **EXIF orientation** (pixels moved, never resampled) in `deviceRGB` (stored
    values, as Pillow) or `sRGB`; resize (`stretch`, `letterbox` with anchor and pad, `centerCrop`, `fitLongSide`) with
    `vImage` (fast, Accelerate's kernel) or a parity filter (`pillowBicubic`, `torchUint8Bicubic`: bit-exact, in each
    reference's fixed-point arithmetic); `(x · scale − mean) / std` in Float in RGB or BGR; layout `NCHW`, `NVCHW` or
    `patches` (block-major or row-major, `C,T,py,px` or `py,px,C`); host dtype fp32 or fp16.
  - **`PreparedImage`** is its result: the tensor plus an `ImageGeometry` (where the source sits on the canvas, to map
    boxes and maps back). `prepare` (CPU) and the graph run (GPU) are separate calls, by type rather than naming
    convention, so a real-time caller prepares the next frame while the last runs. Binding converts to the graph
    input's own dtype (an fp16 graph fed from an fp32 host) and checks its shape.
  - Known answers from Pillow and torch (`Forge/vision/fixtures_preprocess.py`): bit-exact for the parity filters and
    whole blocks; `vImage` within 2 levels of Pillow's Lanczos (99.6 % within 1) on smooth images.
- **`StatelessPipeline`** (AetherHost, M4a) is what every stateless driver's actor owns: its static graphs loaded on
  demand and checked against the driver's `DriverContract`, residency through `ResidentAdmission` (one measured
  `perStep` phase, everything resident), `PipelineOptions` (the shared type), GPU admission per request at its
  `GPUJob` priority before the pipeline's own FIFO turn, and cancellation between graph calls
  (`GraphResidency.run`). A failure releases the graphs; the pipeline stays usable.
- **Drivers** (M4b on) are each a `DriverContract`, a typed `postprocess` interpreter (§2.8: `depth`, `denseNms`,
  `detrSigmoid`, `embedding`, `gliner`, `yesNo`, `maxSim`, `superRes`, all decoded and validated since M4a) and an
  actor on `StatelessPipeline`. Graphs bind by role (`image`, `boxes`, `scores`, `depth`, `embedding`). Pad ids and
  pooling (mean or CLS) come from the manifest and tokenizer config.
  - **`DepthEstimator`** (M4b, `depth-estimator@1`, Depth Anything 3 small): `estimate(ImageInput | PreparedImage,
    DepthRequest)` → `DepthMap` (row-major values, optional confidence, the manifest's polarity, the geometry). With
    `resizeBack` (manifest default, request override) both maps are resampled to the source through the geometry:
    bilinear at pixel centres, clamped to the content rectangle, so letterbox padding is never read. The GPU grant
    covers only the graph call; the resample runs after it.
  - **`ObjectDetector`** (M4e, `detector-dense@1`, YOLOX-S): `detect(ImageInput | PreparedImage, DetectionRequest)` →
    `[Detection]` (label, score, box normalized in the source and clipped, optional mask), highest score first. The
    `denseNms` postprocess (objectness × best class, threshold, greedy NMS, top `maxDetections`) runs after the GPU
    grant; `Detection`, `DetectionRequest` and `DetectionLabels` (`coco-91` built in) are shared with the DETR driver.
    M4f adds `detector-detr@1` (RF-DETR nano, seg-nano) as a second head of the same actor: `detrSigmoid` (sigmoid,
    top-k over (query, class) pairs, no NMS) and, with `masks`, compact `DetectionMask`s at the source's resolution.
  - **`ImageTextEncoder`** (M4d, `clip-joint@1`, CLIP ViT-B/32): `embed(image:)`, `embed(texts:)` and
    `classify(_:labels:template:)` → `[LabelScore]` (`softmax(logitScale · similarity)`, template `"a photo of a {}."`
    by default). Texts run in the text graph's `batch` buckets, each bucket its own resident graph, unused rows from
    `tokenizer.text.unusedBatchRows`. `Embedding` and `LabelScore` are AetherRuntime values, shared with
    AetherEmbeddings without either module depending on the other.
  - **`TextEmbedder`** (M4c, AetherEmbeddings, `text-embedder@1`, EmbeddingGemma 300M): `embed([String], role:)` →
    `[Embedding]` (AetherRuntime's, shared with CLIP). `tokenizer.text` drives tokenization: the role's prompt plus the
    text, stripped, encoded with the tokenizer's specials, truncated keeping them, right-padded to `padTo` with a mask.
    One GPU grant per batch, one graph call per text, cancellation between them.
- Live camera: `LiveVision` wraps any `Pipeline` with frame dropping and back-pressure. Overlay geometry, mapping
  model space to view space, is part of the result type.

## 9. AetherDecide

- **Value types:** `Decision.Question` is `.choice`, `.score` or `.noul` (yes/no). The answer is a distribution over
  options. `State` is a typed enum: `.text`, `.json(JSONValue)`, `.image`, `.audio`.
- **`Decider`** is a protocol with a `capabilities` OptionSet (`readsImages`, `readsAudio`, `maxOptions`) and
  `decide(state:questions:) async throws -> [Answer]`.
- **`LMReadoutDecider`** (v1) runs on a `LanguageEngine` (§6.2):
  1. Prefill the state once and snapshot.
  2. For each question, restore, prefill the question and read the answer-slot logits.
  3. Apply calibration temperature (from the catalog).

  Prompt formats are `PromptFormat` types (slot, letter-list, shared-state, …) selected by manifest, not by
  directory name.
- **The bespoke families** (Kev, Clef, D1, D1Omni, DeciderVision) are re-ported in `lab/`. They are promoted once they
  are expressed as a driver plus a head reducer over `hidden(at:)`. Python-compatible JSON/float formatting
  (`PyCompat`) and Pillow resampling are shared primitives in `AetherCore` and `AetherVision`; they are never vendored
  per family.
- **Later:** a `SystemOneWire` codec, `aether serve` (HTTP) and `aether mcp`, all built on `Decider`.

## 10. AetherHost — residency and capability

- **`ModelHost`** (actor, injectable; `.shared` by default) is the single place models are loaded. Every entry point,
  including direct `ChatSession(catalog:)`, goes through it.
- **Residency:**
  - Each loaded model is recorded with *measured* bytes, not catalog guesses. The measure is the larger of
    Metal's `currentAllocatedSize` and `phys_footprint` after the model has run, since a load alone allocates almost
    nothing and neither counter alone is reliable (§6.4).
  - Eviction is LRU with pins (a model in use is pinned).
  - The budget is `os_proc_available_memory()` on iOS and a configurable fraction of RAM on macOS.
  - Idle models are dropped under memory pressure.
- **Lifecycle** (ported from 0.0.x, validated on an iPhone under real pressure). The entry point is
  `withModel(_:policy:load:_:)`, keyed by `ModelRef`; `Registry.withModel(_:as:)` routes every family through it
  (a `HostedDriver` makes the pipeline, session or engine the host keeps, and a `HostedModel` frees its graphs on release).
  - **Idle unload** after 60 s on iOS and 5 min on the Mac, with one release per pressure notice.
  - **A load gate under critical pressure** that throws `memoryPressure`.
  - **Easing** once 2× the recovered memory is free, or after 60 s, because iOS never sends "normal" after a
    critical notice.
  - **Unloads requested during a request** wait until it ends.
  - Pressure arrives through a `MemoryPressureMonitor` actor (`.system` or `.manual`).
- **GPU lease** (ported; wire-compatible with Atelier's `SharedGPULock`): `SharedGPULease`, `GPUAdmission` and
  `PriorityInferenceQueue`. These are `Sendable` classes over `Mutex`, not actors, because a grant must release
  synchronously and safely in `deinit`. The signal handling uses one static `Mutex`, which is forced because signal
  dispositions are process-wide.
  - **Enforced by default:** every image, speech and video pipeline and the text `Generator` admits through
    `GPUAdmission.shared` unless given another (`PipelineOptions.gpu`, `Generator(gpu:)`). One grant is one turn: a
    generation, a clip, an utterance request or a chat reply (prefill and decode), held until its native work drains.
    It is taken before the pipeline's or generator's own turn, so priority also orders one pipeline's requests. On
    unsandboxed macOS `shared` also holds the machine's `SharedGPULease` (honouring `AETHER_GPU_LEASE_HOLDER`
    hand-offs); in a sandboxed app (`APP_SANDBOX_CONTAINER_ID` set) and on iOS it is in-process only. Tests opt out
    with `@_spi(Testing) GPUAdmissionOwner.unadmitted`. The pipeline gates and the text gates hold it through the
    pipelines; the runtime gates (`GateTests`, `EngineGateTests`, the chain and generative graph gates) drive graphs and
    the engine directly and hold nothing.
  - **Priority, no queue management:** a request carries an optional `GPUJob` (`ImageRequest.job`,
    `SpeechRequest.job`, `VideoRequest.job`, `GenerationParameters.job`); without one it is `.medium`. Waiting
    requests start highest `GPUPriority` first (`.high` ahead of every waiting `.medium` and `.low`; `.low` only when
    nothing else waits, no aging), FIFO within a level; running work is never preempted. Setting `job.priority` while
    the request waits moves it; the admission reads it whenever it picks the next request, and ignores it once running.
    Cancelling the task leaves the queue. Priority is in-process only: the cross-process lease stays a plain mutex.
- **Capability and prefetch:**
  - `capability(for:)` returns `.ready`, `.needsDownload(bytes)`, `.insufficientStorage`, `.unsupportedDevice` or
    `.unsupportedDriver`.
  - `prepare(_:)` prefetches: it refuses a driver the registry lacks before anything downloads, then installs (loading
    stays lazy). Both take the store and registry to check against; `ModelStore.pendingInstall(_:)` gives the bytes left
    and the free space.
  - An `aether-doctor` CLI totals an app's downloads. These carry over from coreai-kit, the ideas worth keeping.

## 11. Concurrency and errors

- **Ownership:** each loaded model lives inside one actor (an engine or pipeline actor). `Graph`, `TensorBuffer` and
  `StateSet` are non-`Sendable` and never leave it. Public results are `Sendable` value types.
- **Concurrent use:** one model handles one request at a time, enforced by the owning actor plus an internal FIFO
  (the `ModelHost` request queue). There are no per-type mutex variants.
- **Streaming and work:** every stream is an `AsyncThrowingStream`, with cancellation that propagates through
  `onTermination`. Prewarm is `async`, so no semaphores block on tasks.
- **Errors:** one error domain, `AetherError`, with structured cases (`unsupported(driver:)`, `inUse(resource:)`,
  `admission(AdmissionFailure)`, `memoryPressure`, `invalidInput(…)` (an image that doesn't decode or lay out),
  `manifestMismatch(field:expected:found:)`, `download(…)`, `integrity(file:)`, `capacity(…)`, `runtime(underlying:)`).
  Family-specific detail goes in an associated payload, not in a separate public enum per family.
- **Debug data:** hashes, per-stage timings and gate artifacts go behind `@_spi(Diagnostics)`.

## 12. Testing

| Layer | How |
|---|---|
| Core | Pure unit tests: manifest decode/validate, catalog generation, ModelRef resolution with a faked `Device`, store install, resume and hash failure against a local HTTP fixture. |
| Runtime | A `GraphBackend` protocol lets the engine run against a **fake decoder**, a deterministic toy LM in Swift. Rewind, snapshot, chunking and KV growth are tested hermetically. |
| Text | Golden prompt renders per chat template, a stop/tag-parser corpus, and constrained-decoding grammar tests on the fake engine. |
| Parity gates | Opt-in (`AETHER_GATES=1`) on a real Mac: per-catalog-entry token-exact greedy output against a recorded reference, `cos ≥ 0.999` for embeddings and vision, plus a two-turn rewind check on one hybrid model. |
| Adapter | Golden `aether.json` for every catalog entry, generated by the adapter from the pinned zoo bundle metadata. |
| Public API | `scripts/check-api.sh` (in `ci.sh`) dumps each module `scripts/api-freeze.json` names with `swift-api-digester` and compares it with the committed `api/` baseline. Additions pass, and so does a case added to a `@nonexhaustive` enum; anything else breaks, and a compatible change still has to be recorded (`--update`). Enforced since 0.1.0 (`"enforce": true`): a breaking change, or a compatible one not recorded, fails CI. The placeholder modules join when they have API. |

## 13. Relationship with `lab/`

`lab/` is a separate repo with no code links. Experiments there answer questions the spec depends on. Promotion means
**re-implementing** the result in Aether-Kit against its contracts, never copying the code across. An experiment is
ready to promote when:

1. its graph contract is expressible as a manifest plus a driver;
2. it uses only Aether primitives (Graph, DecoderEngine, ImagePreprocessor, PyCompat), with nothing vendored;
3. it has a recorded parity reference that becomes an Aether gate.

## 14. Milestones

| # | Deliverable | Exit criterion |
|---|---|---|
| **M0** | `lab/engine-spike`: the owned decode loop on raw Core AI | qwen3-0.6b greedy output token-exact against a reference, two-turn rewind correct, logits readable at a chosen position, tok/s recorded (Mac) |
| M1 | AetherCore + AetherRuntime (Graph, TensorBuffer, StateSet, Registry) | Hermetic tests green; schema v1 per MANIFEST.md with the override table; adapter goldens for the chat entries; real-graph gates (signature + greedy parity) on one attention and one hybrid model |
| M2 | DecoderEngine + Generator + ChatSession | Parity gate on 3 chat models including one hybrid; ≥1k-token chunked-prefill parity; depth-3 pipelined decode ≥ 480 tok/s on qwen3-0.6b (Mac), token-exact, with the load-time canary |
| M3 | AetherFoundationModels | Two-turn `LanguageModelSession` recall, a tool call (Hermes), and `@Generable` guided output |
| M4 | AetherVision + AetherEmbeddings | Detector, depth, CLIP and embedder parity gates |
| M5 | AetherDecide (LM readout) | Matches recorded distributions on a decision fixture |
| M6 | AetherHost + `Aether` ops + doctor | Capability/prepare/residency tests; ops cookbook ([COOKBOOK.md](COOKBOOK.md)) |

## 15. Risks and unknowns (each should become a lab question)

- **Deep pipelining relies on undocumented ordering.** It's solved in lab (§6.1), but correctness depends on
  Core AI ordering its read of a suballocated buffer after a same-queue kernel. Mitigation: the canary before the first pipelined decode
  with fallback to depth 1. There's also a remaining 6–10 % qwen3 gap to the fork, which is GPU-bound (2.65 against
  2.40 ms per token); the next step there is a Metal System Trace of both engines. The hybrid is bounded by about
  4.1 ms of host-side `encode` per step, which is a Core AI question.
- **Hybrid prefill.** Decode-only hybrids take one token per call (164 tok/s). LFM3 shows that a `prefill` function
  fixes this (2.1–5.5k tok/s). Qwen3.5 has no prefill bundle that loads on macOS 27.2, so it needs a pf64 export
  sharing the decoder's four states.
- **Rewind on non-standard sequence states.** MLA latents (Youtu) and shared-KV layers (Gemma 4) are assumed to rewind
  like KV until a per-model two-turn gate confirms it.
- **The per-architecture AOT `.aimodelc`** loading and `AIModelCache` specialization on iPhone are untested. Only an
  h19p graph failing on an h17c Mac was observed.
- **iOS memory and power:** whether memory-derived capacity and the residency policy hold for models of 2 GB and up,
  and whether the Neural Engine wins on power on iPhone. On the iPhone the `.neuralEngine` preference gave the M4
  graphs identical outputs and equal latency; accelerator energy isn't measurable from the app (docs/DEVICE.md).
