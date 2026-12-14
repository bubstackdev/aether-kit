# Changelog

## Unreleased

### Added

- **Speech recognition on iOS (#229, part 5).** `parakeet-tdt-0.6b-v3` has a catalog `ios` variant: the macOS
  export's files with the `ios` branch's manifest (`variant.platform: ios`), as for the M4 models. Qualified on an
  iPhone 18 Pro Max (`iPhone19,3`, `h19p`) by the DeviceGate's new `parakeet` gate: all 16 clips token-exact with
  the CPU reference, WER 3.05% from features, from audio and long-form (upstream: 3.05%), 156 s of audio in 0.97 s
  (docs/DEVICE.md).
- **Long-form speech recognition and `Aether.transcribe` (#229, part 4).** Audio past one 40.96 s window runs in
  windows overlapping by 8 s, each keeping the words that start in its middle; `Aether.transcribe(_:)` installs and
  runs `parakeet-tdt-0.6b-v3` in one call. README and cookbook rows.
- **Speech recognition: `Transcriber` (#229, part 3).** `tdt-transcriber@1` (MANIFEST.md §5.11) in AetherSpeech
  (`Registry.speech`): `transcribe(_:)` streams `TranscriptSegment`s (text, words and tokens with times) from an
  `AudioInput`; `transcript(_:)` returns them whole. The encoder runs on the GPU, the token-and-duration transducer on
  the CPU. `Manifest.TDT` types the `tdt` block. API-additive.
- **Parakeet TDT 0.6B v3 exporter (#229, part 2).** `Forge/parakeet/` fetches the pinned checkpoint and LibriSpeech
  clips, records upstream float32 references, exports the encoder as one float16 Core AI graph (40.96 s window) with
  the transducer as float32 tables, and gates it: tokens exact on 16 clips, WER 3.05% (as upstream). A weight-free
  test joins `scripts/ci-forge.sh`. The Swift driver follows.
- **Audio input for speech recognition (#229, part 1).** `AudioInput` (samples, `GeneratedAudio` or an audio file,
  mixed down to mono), `AudioResampler` (SciPy's `resample_poly` filter) and `LogMelSpectrogram`, which reads a
  manifest's `preprocess.audio` block and reproduces Parakeet's (NeMo) and Whisper's feature extractors, checked
  against Transformers, librosa and SciPy by `Forge/audio/fixtures_preprocess.py`. API-additive. The Parakeet TDT
  driver follows.
- **`aether mcp`: the models as MCP tools.** `list_models`, `chat`, `generate_image` (PNG), `speak` (WAV) and `embed`
  over stdio JSON-RPC, validated by the same code as the HTTP endpoints, with tool failures returned as `isError`
  results and `notifications/cancelled` support. See [docs/SERVER.md](docs/SERVER.md#mcp-server-aether-mcp). (#227)
- **`aether serve` part 2: embeddings, images and speech.** `POST /v1/embeddings` (float or base64, `dimensions`
  truncation, a `query`/`document` `input_type`), `POST /v1/images/generations` (every image driver, Krea 2 included,
  as base64 PNG; `n`, `size`, `seed`, `steps`) and `POST /v1/audio/speech` (Kokoro as WAV or PCM; text through a
  `--phonemizer-command`, or phonemes as they are). See [docs/SERVER.md](docs/SERVER.md). (#227)
- **`aether serve`: an OpenAI-compatible local server (part 1).** A new `aether` executable serves the catalog's
  models over HTTP on this Mac: `GET /v1/models` (with each model's install status) and `POST /v1/chat/completions`
  (streaming, tools, `json_schema` structured output, images as `data:` URLs, `reasoning_content`), every model hosted
  through `ModelHost`. Binds to `127.0.0.1` by default, checks `Host` against DNS rebinding, and takes an optional API
  key and an `X-Aether-Priority` GPU priority header. Outside the frozen API. See [docs/SERVER.md](docs/SERVER.md).
  (#227)
- **One loading path per model.** `LoadOptions.init` defaults every parameter (`device: .current`, `.default` cache
  policy and cache), so `LoadOptions()` and `LoadOptions(device:)` replace the spelled-out form. New
  `InstalledBundle.local(url:)` makes a bundle from a model on disk (an H3 or Forge export) from its manifest, without
  a hand-built `ModelRef`. The README loads every family through its `Registry`; the pipelines' initialisers remain as
  the low-level path. API-additive: no frozen declaration changes. (#224)
- **`ModelHost` manages every family (M6, part 1).** `Registry.withModel(_:as:options:host:policy:_:)` loads a bundle
  through the host and runs a closure with its pipeline, session, detector, embedder or engine, so image, speech,
  video, vision, embedding and text models all get idle unload, memory-pressure release and LRU eviction. Krea 2
  takes a `make:` closure that builds its pipeline with your `ContentFilter`. The host measures each model's memory
  (the larger of Metal's allocated size and `phys_footprint`, from its load to the end of its first requests) and
  evicts idle models, least recently used first, to keep under `ModelHost.Residency.budget`; a pinned model is never
  evicted. New: `HostedDriver`, `HostedModel` (every pipeline conforms, so the host can free its graphs),
  `ModelHost.init(policy:monitor:clock:residency:)`, `residents()` and `residentBytes`. An evicted model unloads with
  reason `.memoryPressure`. API-additive. (#223)
- **`capability(for:)` and `prepare(_:)` (M6, part 2).** `ModelHost.capability(for:in:store:registry:device:)` says
  whether a catalog model can run here without downloading or reading model bytes: `.ready`,
  `.needsDownload(bytes:)` (what an interrupted download staged isn't counted again),
  `.insufficientStorage(needed:available:)`, `.unsupportedDevice` or `.unsupportedDriver(_:)`.
  `ModelHost.prepare(_:in:store:registry:device:progress:)` prefetches one: it refuses a driver the registry lacks
  before anything downloads, then installs. New `ModelStore.pendingInstall(_:)` (bytes left and free space) underneath.
  API-additive. (#223)
- **One-call ops (M6, part 3).** `ChatSession(catalog:)` resolves, installs and loads a chat model through
  `ModelHost` in one call; each turn is a host request, so the host can drop the decoder's graphs when the model is
  idle, under pressure or to make room, and the next turn loads them again with the conversation's prefix reuse kept.
  The `Aether` umbrella adds `Aether.generateImage(_:)`, `speak(_:phonemizer:)`, `embed(_:role:)` and `detect(_:)`
  (plus `capability(of:)`, `prepare(_:)` and `Aether.registry`, every linked driver): each refuses a model of another
  family before anything downloads, then runs through the host. New: `ModelStore.shared` (the default store),
  `ModelHost.load(_:policy:load:)` (a model kept by its owner, measured through its first request),
  `DecoderEngine.releaseGraphs()`, and `Generator: HostedModel`. The `Aether` module joins the API freeze. (#223)
- **Ops cookbook and a one-call quick start (M6, part 4).** [`docs/COOKBOOK.md`](docs/COOKBOOK.md) has a recipe per
  task (chat, images, speech, embeddings, detection), a settings screen with `capability`/`prepare`, memory management
  with `ModelHost`, local bundles and the errors. The README quick start now leads with `import Aether`. A new opt-in
  gate (`CatalogChatGateTests`) runs `ChatSession(catalog: "qwen3-0.6b")` end to end: install, manifest synthesis,
  host-managed turns across an unload, and token parity with the checked-in manifest. (#223)
- **Speculative decoding, greedy (part 1).** `GenerationParameters.speculation` (off by default) takes a
  `Speculation(draft:draftTokens:)`: a `DraftModel` (a small model from the target's tokenizer family, such as
  qwen3-0.6b for a Qwen3 4B) proposes a few tokens a round, and the target checks them in one feed and keeps those it
  agrees with. Replies are token-identical to the target's own greedy decode. It applies to plain greedy text replies on
  a target without recurrent state; a target whose graph returns only the last logits row falls back to its own
  greedy path. `GenerationSummary.speculation` (`SpeculationSummary`) reports rounds, drafted and accepted tokens. The
  loop is `SpeculativeGreedyDecoder` in `AetherRuntime`. API-additive. (#225)
- **Speculative decoding on a real pair (part 2).** `Forge/qwen3/export_qwen3.py --logits-rows all` exports a Qwen3
  decoder whose logits keep every fed row (`rows: all`), so a target can check a draft's tokens in one feed. On an
  M-series Mac, prefill took no longer (1,200 tokens: 0.95 s against 1.06 s for the last-row export), and a feed of up
  to 7 tokens costs about one decode step (21–22 ms on the 4B). `SpeculationGateTests` runs qwen3-0.6b drafting for the
  Forge Qwen3 4B with every row: replies equal plain greedy up to near ties, and decoding went from 51.8 to about 65 tok/s
  overall (k = 2–4, release build), up to 2× on copy edits. The draft now takes the prompt beside the target's prefill
  (`DraftModel.prefill(_:)`), and `Speculation`'s default is 3 draft tokens a round. (#225)
- **Speculative sampling (part 3).** `GenerationParameters.speculation` now also speeds up sampled replies
  (temperature > 0, with top-k, top-p and the padded head's tokenizer rows, but no repetition penalty or logits
  processor) by standard rejection sampling: the draft draws a few tokens, the target keeps each with probability
  min(1, p/q), and a rejected one is replaced from the residual, so tokens follow the target's own distribution. A
  seed gives other draws than plain sampling does (reproducible for a seed, draft and `draftTokens`). New:
  `SpeculativeSampler`, `TokenDistribution`, `DraftModel.sample(after:count:parameters:constraint:width:rng:)`. (#225)
- **Speculation on hybrid models (part 4).** Targets and drafts with recurrent state (Qwen3.5/3.6, LFM2, Granite 4
  hybrids) now speculate, greedy and sampled. A new `RecurrentCheckpointing` protocol, which `DecoderEngine` adopts,
  saves only the recurrent states (`checkpoint()`) before a verify feed and, when a drafted token is rejected, restores
  them and moves the position back (`rollback(to:)`); the KV rows past the position are never read again, so they need
  no copy. The kept tokens ride along in the next verification feed rather than costing a feed of their own. An
  engine whose graph takes one token at a time falls back to its own decode.
  `Forge/qwen3_5/export_qwen3_5.py --text-only --logits-rows all` exports a Qwen3.5/3.6 decoder that returns every fed
  row. `HybridSpeculationGateTests`: Qwen3.5 0.8B drafting for Qwen3.6 27B keeps the target's replies (up to near
  ties); greedy went from 20.9 to 22.7 tok/s overall (k = 2; copy edits 27–31 tok/s), sampled from 17.2 to 18.3 tok/s
  (k = 3). API-additive. (#225)
- **Speculation with the model's own MTP head (part 5).** Qwen3.5/3.6 checkpoints carry a one-layer multi-token
  prediction head (`mtp.*`, which transformers drops). `Forge/qwen3_5/export_qwen3_5.py --text-only --logits-rows all
  --mtp` builds it into the decoder graph: a new optional `decoder-lm@1` output, `draft` (`draft_tokens` int32 [1,S]),
  gives each row's guess for the token after its next one, and the head's keys and values are one more KV layer.
  `DraftModel(multiTokenPredictionOf:)` drafts from it: every verification feed also yields the next round's draft, so
  there is no draft model to load or step. Greedy replies stay the target's own; sampled ones keep its distribution
  (the draft is a point mass, kept with probability p). `mtp_probe_qwen3_5.py` pinned the head's wiring (the
  post-norm hidden state, the embedding first): it guesses Qwen3.5-0.8B's greedy token after next 75% of the time.
  `MTPSpeculationGateTests`: on Qwen3.6 27B greedy went from 19.4 to 29.2 tok/s (86% of drafts kept) and sampled from
  16.0 to 22.4 tok/s, against about 22 and 18 with Qwen3.5 0.8B as a draft model; on the 0.8B itself, 80.8 to 108.1
  tok/s. API-additive. (#225)
- **iPhone speculation gate (part 6).** `Tools/DeviceGate` gains a `spec` gate (`GATES=spec ./run-on-device.sh`):
  Qwen3.5 0.8B drafting with its own MTP head, five prompts greedy and sampled. On an iPhone 19,3 greedy went from
  57.1 to 81.8 tok/s (78% of drafts kept, every reply identical to plain decoding) and sampled from 49.0 to 57.8 tok/s
  (`Tools/DeviceGate/results/gate-iPhone19,3-spec.json`). The gate's report survives a non-finite measurement, and its
  log is also written to `Documents/gate.log`. (#225)

### Fixed

- **Hybrid decoders reload to release Core AI's retained memory.** The reload budget (docs/VLM.md, V6) skipped decoders
  with recurrent state, so Core AI's reshape retention grew without bound on Qwen3.5/3.6: about 550 MB per 128-token
  reply on the 0.8B, plain or speculative, until an iPhone ran out of memory on the tenth reply. A hybrid now reloads
  like any other reshaping decoder; its recurrent states live in the engine's arena and survive the reload, and the
  warming step after it rolls them back to a checkpoint. `DecoderEngine.reloadBudgetBytes` is no longer nil for them. (#225)

## 0.3.0 — 2026-12-04

### Added

- **Gemma 4 E2B text chat and thinking.** The cataloged decoder uses Google's pinned chat template for multi-turn
  prompts, binds its per-layer embedding tables, and streams reasoning separately from replies. Prompt token IDs
  match Transformers in the parity tests. The macOS chat gate covers a two-turn exchange and a thinking reply.
  Physical iOS chat qualification remains pending for the `h18p` bundle. (#216)

### Fixed

- **Krea 2 base-bundle exports preserve earlier bundles.** Inherited assets use copy-on-write clones when available
  and regular copies elsewhere. Reports and checksums are written atomically, so chaining exports keeps all
  earlier checksums valid. (#199)

## 0.2.8 — 2026-12-04

A patch release with model installation and decoder fixes, text-only Qwen3.5 exports, and expanded release checks.
The public API matches the 0.2.7 baseline.

### Added

- **Text-only Qwen3.5 exports (Forge).** `Forge/qwen3_5/export_qwen3_5.py --text-only` exports the hybrid decoder
  without its image inputs as a `decoder-lm@1` bundle: no vision tower to load, prompts still fed 32 tokens a call.
  `--step-function` adds a static one-token step beside a static 32-token prefill function, so decode skips the padded
  scan (Qwen3.5-0.8B in armada-reset's command bar: about 5.5 ms a token instead of 12; a second weight copy in Metal).
  Checkpoints that tie the head to the embedding (Qwen3.5-0.8B) now export. New `source-pins-0.8b.json` and
  `reference_qwen3_5.py` (a float32 transformers text reference); `Qwen35GateTests` takes text-only bundles and
  references and prints disagreements outside the near-tie rule. The 0.8B's numbers are in docs/QWEN3_5.md. No runtime
  or API change: the engine already ran both forms.

### Fixed

- Model installation hashes staged files in bounded memory. Cancellation during verification keeps staged bytes
  available for retry and prevents the install from being committed. (#214)
- Decoder snapshots can only be restored on the engine that created them, including across that engine's graph reloads. (#215)
- Compile-cache estimates use on-disk graph sizes for local bundles without a reference inventory and report missing
  graph data. (#217)

### Development

- Required CI runs the CPU-only Krea 2 metadata, Qwen3.5, and Qwen3-VL Forge checks. (#218)
- Release gate plans preflight fixtures, report which tests ran, and fail if a required gate has no passing result. (#219)
- The release runbook has a versioned checklist for patch and minor releases. (#220)

## 0.2.7 — 2026-11-27

A patch release: the shared GPU lease's waiter mark, stale reclaim and wrapper probe give their flock locks back
at once even while the host is spawning a process. No API change.

### Fixed

- **A released flock lock is gone at once, even while a process is being spawned.** `WaiterMark`, the stale
  reclaim's serial lock and `hasWaiters`'s wrapper probe gave their locks back with `close` alone. A process being
  spawned at that moment holds a copy of every descriptor until its program loads (`O_CLOEXEC` ones included), and a
  flock lock goes only with the last copy, so a holder's probe could see a waiter that had gone, or a second reclaimer
  a reclaim that had ended. Each now unlocks before closing (Atelier lab #160, where the same pattern made four
  Native tests flaky). New `LeaseReleaseWhileSpawningTests` fail on the old release and pass. No API change.

## 0.2.6 — 2026-11-24

A patch release for hosts that need to cancel text generation and wait for native cleanup before releasing the GPU, or reuse prepared vision inputs across requests. The new public APIs are recorded in `api/`.

### Added

- `Generator.startGeneration` exposes an owned generation request. A host can cancel it and await native cleanup and release of the admission grant.
- `Krea2Pipeline.prepareReferences` retains the exact CPU prompt and patches for its canvas-aware encode. The encode checks the export identity and applies the existing content filter.
- `ImageInput(encoded:)` reads immutable image bytes with the same orientation and color rules as the file initializer. `PreparedPromptImage.byteCount` lets hosts bound image caches.

## 0.2.5 — 2026-11-18

A patch release over 0.2.4 (#207): `DecoderEngine.Options.canaryRecords` records a passed pipelined-decode canary so
the next load of the same graph skips it (Atelier's lab: a 27B outfit read 24.0 → 17.8 s in a new process each time),
and a hybrid's picture question keeps its system turn for the next picture (prefill 2.6–3.4 → 0.6–1.4 s). Public API:
`Options.canaryRecords` and `CanaryReport.recorded` added, recorded in `api/`.

### Added

- **`DecoderEngine.Options.canaryRecords`: a passed pipelined-decode canary is recorded, and the next load of the
  same graph trusts it** (public API: `Options.canaryRecords`, `CanaryReport.recorded`; recorded in `api/`). The
  canary qualifies depth 3 by decoding 64 tokens twice; since 0.2.3 it runs inside an engine's first greedy decode,
  which a host that loads the model in a new process for each conversation pays every time. Atelier's describer
  helper does: its 27B outfit read spent about 6 s of each picture's decode on it (lab #43: 191 tokens 15.5 s →
  9.3 s, 12.3 → 20.6 tok/s; a whole read 23.8 → 18.4 s). The record is a file in the folder the host names, keyed by a
  SHA-256 of the decoder graph's `main.hash`, the depth and canary settings, the GPU's name, the macOS build and the
  kit's greedy-path revision, so a new macOS, GPU, export or greedy hand-off runs the canary again. Only passes are
  recorded; the diagnostic hand-offs never read or write one. Nil (the default) keeps 0.2.4's behaviour.

### Fixed

- **A hybrid's picture question keeps its system turn for the next picture** (`Generator`). A prompt with a picture
  and a later turn (the outfit describer's single pass: instructions, the picture, then the question) snapshotted only
  the end of the picture's turn, so the next picture with the same instructions prefilled the whole system turn again.
  It now also snapshots the end of its system turn when no image comes before it (the slot text prompts already use;
  no new memory). Lab #43, the 27B on a warm describer: 987 of ~1,200 prompt tokens reused, prefill 2.6–3.4 s →
  0.6–1.4 s per later picture, replies bit-identical.

## 0.2.4 — 2026-11-18

A patch release over 0.2.3 (#205): a Krea 2 canvas change keeps the prompt phase's graphs (the text encoder) resident,
and the other canvas's denoisers and decoder while every graph fits all resident, so alternating sizes no longer reload
everything each way (Atelier's lab: a switch +15–20 s → +0.2–0.5 s once both canvases are held; the first visit to a
canvas still pays its first-step specialization). Public API: `ResidentAdmission.Settings.profileSharing` added;
`GraphResidency.profile` is now `private(set) var`. Both recorded in `api/`.

### Fixed

- **A Krea 2 canvas change keeps the graphs that don't depend on the canvas, and the other canvas's while they fit**
  (`Krea2Pipeline`, `ResidentAdmission`; public API: `ResidentAdmission.Settings.profileSharing` added,
  `GraphResidency.profile` is now `private(set) var`). Admission plans each generation under a profile (the canvas,
  plus the tile policy), and a profile change released every graph, so a host alternating sizes reloaded the text
  encoder, the denoisers and the decoder each way and paid the denoisers' first-step specialization again. Atelier
  (app #35, Sick Ollie int8, M5 Max) interleaves 512² phone pictures with 768×1344 portraits: about 15 s each way
  (text encoder 5–6 s, denoisers and decoder 2–3 s, first step 12–13 s instead of 3.8 s). A step-count change looked
  like a cause too, but only because the generation after a size change reused its conditioning, so the text encoder
  it had released loaded at the next encode. Krea 2 now shares its prompt phase across profiles (the text encoder,
  vision tower and VAE encoder run at the prompt's and the pictures' shapes, never the canvas's): it stays resident
  and is measured once, under no profile. The denoisers and decoder stay resident too while every graph fits all
  resident with the new canvas counted as one more specialization (as a new text shape already was; a canvas not yet
  measured counts as a full copy of its graphs), so a canvas they ran at before runs warm; when that doesn't fit, only
  they are released and load again for the new canvas alone. Per phase, or past `maximumShapes` specializations,
  nothing changes. Other pipelines keep the old rule (`profileSharing` nil). Measured with Atelier's lab renderer
  (Sick Ollie int8 with its 512-row short-text twin, tiled decode, 768×1344×10 and 512²×10 alternating, same prompts
  and seeds, 2026-11-18): a switch to 768×1344 cost +14.5–17 s and now +0.2–0.5 s; the first switch to 512² +16–20 s
  and now +9.6 s (only that canvas's first-step specialization), every later one +0.2 s. Live resident memory with
  both canvases held is 43.4 GB (40.4 GiB) against 26.5–28.3 GB for one: Core AI keeps a full copy of the denoisers
  per canvas (+15.7 GB), and the plan's measured peak, 44.2–46.9 GB, is within the default image budget (75% of RAM,
  51.5 GB). A third canvas doesn't fit beside them there, so it keeps the text encoder only. Steps at 768×1344 ran
  3.41–3.44 s with both held against 3.29–3.34 s with one.

## 0.2.3 — 2026-11-13

A patch release over 0.2.2 (#202, #203): a load no longer runs the pipelined-decode canary, which now runs inside the
first greedy decode (a 27B's warm load 11.1 s → 4.8 s), and a hybrid's chat reuses more of what the engine already
holds: text snapshots survive a picture request, past turns render with their empty thinking block so the next user
turn extends the live state, the system prompt and tools are snapshotted across conversations, and a prompt that
repeats a picture reuses the snapshot after it. Public API: `DecoderEngine.Options.canaryAtLoad`,
`RenderOptions.preserveThinking` and its initializer added; `DecoderEngine.beginGreedy(first:limit:)` is now `async`
(callers add `await`); `DecoderEngine.Options.reservedSnapshots` defaults to 4. All recorded in `api/`.

### Changed

- **The pipelined-decode canary runs before the first greedy decode, not at load** (`DecoderEngine`; public API:
  `Options.canaryAtLoad` added, `beginGreedy(first:limit:)` now `async`). The delayed-argmax canary (DESIGN.md §6.1)
  only qualifies the depth-3 greedy path, but every load paid for it: about 7 s of a 27B's 11–14 s warm load, also
  for clients that never decode on that path (a repetition penalty, a constraint, sampling: Atelier's chat and
  describer). It now runs inside the first `beginGreedy`, between that prompt's prefill and its decode: the state is
  snapshotted before it and restored after it, so the decode continues the prompt, and nothing else can run on the
  engine meanwhile. Until it has passed, `decodeMode` is depth 1, so no greedy decode runs deeper unqualified, as
  before; a failing canary still falls back to depth 1. `Options.canaryAtLoad = true` runs it during load as before
  (the engine gates do, to read `canary` and `decodeMode` right after load). `canary` is nil until it has run. The
  Generator reports the decode mode after `beginGreedy`. Measured on the Qwen3.6-27B export (M5 Max), warm load
  11.1 s → 4.8 s; the first request's prefill is about 0.5 s longer, since the weights' memory now arrives with it.
  `EngineGateTests.lazyCanaryKeepsTheState` checks, on qwen3-0.6b and the qwen3.5-0.8b hybrid, that the first decode
  after a deferred canary and the logits after it are bit-identical to those of an engine whose canary ran at load;
  `aDeferredCanaryCatchesAStaleHandOffBeforeItsFirstDecode` that a failing deferred canary leaves that first decode
  at depth 1, as a failure at load does.
- **Chat prefix reuse on hybrids** (`Generator`; public API: `RenderOptions.preserveThinking` and its initializer
  added; `DecoderEngine.Options.reservedSnapshots` defaults to 4). Measured on the Qwen3.6-27B export with Atelier's
  lab chat (tools, a repetition penalty, thinking off) and outfit describer, four ways a request re-prefilled what the
  engine already held:
  - *A request with a picture dropped every snapshot.* LabChat's look_at_picture is a one-picture side request between
    chat steps; it cleared the text snapshots, so the next chat step prefilled the whole conversation again (27B: its
    prefill 1.79 s; now 0.23 s). The text snapshots now outlive it, and a text prompt after one with images unbinds
    them and restores the best one.
  - *The live state never carried over to the next user turn.* With thinking off the generation prompt feeds an empty
    `<think>\n\n</think>\n\n`, but Qwen3.6's template drops that block from assistant turns before the last user turn,
    so the next turn's prompt diverged at the previous turn's first reply. With thinking off the Generator now renders
    with the template's `preserve_thinking`, so past turns render as they were fed and the next turn extends the live
    state (27B, the next user turn's prefill: 1.92 s → 0.16 s). This changes those prompts (past turns keep their
    empty block, as Qwen3.6's own `preserve_thinking` renders them); a template without the variable is unaffected.
  - *Every conversation prefilled its system prompt and tools* (27B, the first step's prefill: 1.19 s →
    0.16–0.22 s). A hybrid now also snapshots the end of the system turn and keeps it across conversations, so a new
    conversation with the same system prompt and tools starts there.
  - *A request that repeated a picture encoded it and prefilled everything again.* Studio's outfit describer asks 8–13
    questions about one picture in a row, each from scratch. Snapshots now record the pictures fed before their end
    (by content digest and place), and a prompt with images binds them before a restore (the tower encodes only the
    pictures the engine doesn't already hold at their slots), so a prompt that repeats the picture and the text before
    it starts from the snapshot at the end of the turn holding its last image, when a later turn follows it: put the
    picture and the shared instructions first and each question in a turn of its own after them. Qwen3.6-27B: the
    tower ran once for four questions and each later prefill took 0.085 s instead of 1.49 s.
    `DecoderEngine.restore` now checks only the images that start before the snapshot's position (the state up to
    there depends on those alone), so a prompt can bind later pictures of its own first.
  At most four snapshots at once (`Generator.maxSnapshots`, and `DecoderEngine.Options.reservedSnapshots` now
  defaults to 4): the system turn's, the last image turn's and the last text prompt's two.
  Every reuse is exact: `PrefixReuseTests` checks the state after each against a fresh prefill of the same tokens (the
  next row's logits bit for bit) on the fakes; `Qwen35ReuseGateTests` (opt-in) checks every state of a tool chat with
  a picture side request, a new conversation and four describer questions about one picture on a real export against
  a fresh state fed the same calls (the same pictures bound), bit for bit (Qwen3.6-27B: 11 of 11).

## 0.2.2 — 2026-11-13

A patch release over 0.2.1 (#200): a prefill drains each chunk before encoding the next, so a chained prefill no
longer computes on half-written state (Atelier's lab chat lost short user turns), and the kit parses the `qwen-xml`
tool calls that Qwen3.5/3.6 templates write, with `Forge/qwen3_5` declaring `toolDialect: qwen-xml`. One public API
addition (`QwenXMLDialect`); nothing is removed or changed.

### Fixed

- **A prefill no longer chains its chunks on the GPU without a sync** (no public API change). `DecoderEngine`
  encoded every chunk of one prefill call back to back and drained once at the end, but Core AI does not order one
  call's in-place state writes (KV rows, a hybrid's conv and recurrent states) before the next call's reads. On the
  Qwen3.6-27B export, 2 of 8 identical 938-token prefills came out different from the same prompt fed one chunk per
  call (top logit 24.2 or 26.4 against 28.1), and a chat whose user turn was short lost it: Atelier's lab chat
  answered "I'm ready to help… which character?" to "Make Lightning's sleeve on her left arm." 0/3 (with thinking on:
  "There is no specific request yet"), and a request's reply depended on what the process had run before. Each chunk
  is now drained before the next is encoded; drained, 8 of 8 matched bit for bit. `Qwen35ScheduleGateTests`
  (opt-in, `AETHER_QWEN35_CHAT`) repeats the whole-prompt prefill, checks every call size against one-token calls,
  and the pipelined decode and the Generator against host steps.

### Added

- **The `qwen-xml` tool dialect** (`QwenXMLDialect`, public API addition). Qwen3.5 and Qwen3.6 templates teach and
  render tool calls as `<tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>`; the kit
  now parses those bodies into `ToolCall`s (values as JSON strings, in the order written) and FoundationModels
  declares tool calling for them. `Forge/qwen3_5` writes `toolDialect: qwen-xml`. Bundles it exported before declare
  `hermes-json`; for them `HermesJSONDialect` reads a body that is an XML function call as `qwen-xml`, so they need
  no re-export.

## 0.2.1 — 2026-11-12

A patch release over 0.2.0 with no public API changes: tiled Krea 2 pictures no longer reload every graph when the
host encodes for the canvas first (#193), tiled VAE stitching is faster and lighter, and Forge can export an opt-in
fp16 Krea 2 decoder.

### Added

- **Opt-in fp16 Krea 2 VAE computation.** Forge's `--vae-compute float16` exports a decoder with fp16 convolutions
  and float32 RGB output, leaving fp32 as the default and the encoder unchanged. At 1024² with 512/256 tiles on an
  M5 Max, warm isolated decoding measured about 0.71 s versus 1.00–1.02 s at the same 2.54 GiB retained Metal
  allocation. Full 512²/1024² reference checks and tiled comparison passed; see `Forge/krea2/PERFORMANCE.md` and
  `speed-report.json` for quality coverage, timings, the shorter-text/fusion/overlap experiments, and reproduction.

### Changed

- **Krea 2 tiled VAE stitching uses separable normalized weights and Accelerate row blending.** It removes the
  full-canvas weight buffer and final normalization pass, saving about 4 MiB at 1024². A release-build CPU benchmark
  of nine 512-pixel tiles measured about 1.3 ms versus 9.7 ms for the original scalar accumulator; this is stitching
  time alone. Shifted edges, high overlaps and differing tile pixels match the original within 1e-6.

### Fixed

- **A canvas-aware Krea 2 encode under decoder tiling keeps the graphs resident** (#193). `encode(prompt:width:height:)`
  and `encode(prompt:references:width:height:)` planned admission under the bare canvas (`768x1344`), while a
  generation with `setDecoderTiling(tileSize:overlap:)` set plans under the canvas plus the tile policy
  (`768x1344.vae-tiles-512-256`). Admission releases every graph when the profile changes, so a host that encodes for
  the canvas and then generates reloaded the denoisers and decoder on every tiled picture (Atelier, warm, 768×1344, 8
  steps: about 92–96 s instead of about 36 s). The canvas-aware encodes, and `encode(image:)` before any generation,
  now plan under the generation's profile, worked out in the pipeline's turn so a `setDecoderTiling` queued before the
  encode is reflected. No public API changes.

## 0.2.0 — 2026-11-12

0.2.0 builds out 0.1.0's drivers for hosts that ran the same features on 0.0.x: Krea 2 observation, prompt
preparation, conditioning reuse, residency control with planned and live resident bytes, reference images, refine and
one fixed text length; MiniMax H3 keyframes, every video profile with measured admission, clip limits and streamed
frames; our own Qwen3 language-model exports; the `vlm-static-inject@1` vision-language driver, with Qwen3-VL and
Qwen3.5 / Qwen3.6 exports and images on decoders with recurrent state; measured and
qualified model memory for the decoder engine, with a narrow prefill and a reload budget that keep the describer's
memory flat; and location-free bundle identity, status and verification, compiled-cache status and GPU waiters. It is
additive over 0.1.0 except for the entries under "Breaking". The prereleases `0.2.0-alpha.1` to `0.2.0-alpha.6`
carried it; the API freeze review renamed or hid a few of alpha.3's declarations in alpha.4 and alpha.5 (see
"Breaking" and "Changed"). Beta.1 also adds configurable masked text capacity and opt-in tiled VAE decoding for Krea 2.

**Release notes, in short:**

- **The describer trades prefill speed for flat memory.** On Core AI decoders specialized for frequent reshapes,
  prefill now runs in calls of at most 32 tokens, about twice as slow (one picture 0.51 s instead of 0.24 s; the owner
  accepted the trade on 2026-11-10). What the narrow calls still retain is released by reloading the decoder's graphs
  past a 2 GiB budget (docs/VLM.md V6): about once every 21 requests of the G5 mix, 2.7 s each, at the end of the
  request that crossed the budget. The G5 retention gate now checks the reload budget and peak retained memory (see "Fixed"). Both apply to `decoder-lm@1` exports too. See "Fixed".
- **Qualified model bytes ship for the two local 4B exports** on `h17c` (M5), each the native gate's measurement plus
  the owner's 256 MiB margin: the writer (Qwen3 `decoder-lm@1`, Qwen3 export gate) at 9,957 + 256 MiB, and the
  describer (Qwen3-VL `vlm-static-inject@1`, G5 with the 32-token prefill and the reload budget) at 12,379 + 256 MiB.
  A bundle load charges them by default (`ModelCharge.qualified`); any other export or chip charges what load
  measures. See "New".
- **MiniMax H3 admits only what was measured.** Every profile (5 s and 10 s, 704×704 to 1280×704) runs under a
  memory envelope the H2 gate measured on that export and chip, and refuses anything else before loading, with a
  typed `VideoRefusal`. Recording envelopes doesn't change an export's identity. See "Breaking" and "New".

### Breaking

- **`Manifest.ImagePreprocess.Resize.Mode` gains `smartResize`** (for `vlm-static-inject@1`), so an exhaustive
  `switch` over it no longer compiles. Add a case or a `default`. This is the only source break `swift-api-digester`
  reports against the 0.1.0 baseline.
- **MiniMax H3 refuses a profile it has no measured envelope for.** `MiniMaxH3Pipeline` admits a
  request only under an envelope for its admission key (`VideoAdmissionKey`) and recipe, measured on this export and
  this chip, on a device with the profile's minimum physical memory (`VideoAdmissionPolicy.measuredOnly`, the default,
  also for the 0.1.0 initializer). Anything else throws before anything loads, typed as a `VideoRefusal`
  (`.unmeasured`, `.recipeNotOffered` as `unsupportedOperation`; `.insufficientPhysicalMemory` as `capacity`), read
  back with `VideoRefusal(_:)`. A 0.1.0 export without `h3.envelopes` keeps only what its qualified footprints cover.
  Re-run `scripts/h3-memory-gate` on the export and record its envelopes (the gate measures with the `@_spi(Testing)` policy `.measuring`).
- **MiniMax H3 prompt-length refusals change error.** A prompt too long for the clip, or a clip no
  prompt fits, now throws `AetherError.capacity(what:needed:available:)` (read back with `VideoRefusal(_:)` as
  `.promptTooLong` or `.tooLargeAtSize`) where 0.1.0 threw `GenerationFailure.invalidParameters`. A prompt shorter than the clip's minimum is still
  `invalidParameters`.
- **For hosts on `0.2.0-alpha.1` to `0.2.0-alpha.3`: renamed or hidden by the API freeze review** (in alpha.4 and
  alpha.5). None of these was in 0.1.0, so a 0.1.0 host is unaffected (details under "Changed"):

  | 0.2.0-alpha.3 | 0.2.0 |
  | --- | --- |
  | `Krea2Pipeline.residentBytes` (the plan) | `plannedResidentBytes`; the live reading is the new `liveResidentBytes` |
  | `SharedGPULease.legacyWrapperLock` | internal: `hasWaiters(directory:)` checks the lab wrapper's lock itself |
  | `PhasedGraphBackend`, `GraphFunctionSet`, the 9-argument `DecoderEngine.init(step:prefill:graph:…)`, `ImagePromptPlan`'s planning, `ImageInputSpec.prepare(_:)`, `PreparedPromptImage`'s `init`/`values`/`rowLength`/`merge`/`geometry` | `package` |
  | `DecoderEngine.imageEncodes` | `@_spi(Diagnostics)` |
  | `gridH` / `gridW` (`PreparedPromptImage`, `ImagePromptPlan.Image`) | `gridHeight` / `gridWidth` |
  | `padId` / `openId` / `closeId` (`ImageInputSpec`, `ImagePromptPlan.padId`) | `padID` / `openID` / `closeID` (manifest JSON unchanged) |

### Migrating from 0.0.x

For a host still on `0.0.7` or a `0.0.7-atelier.N` maintenance tag. Read 0.1.0's "Breaking" below and the README's
[migration notes](README.md#migrating-from-00x) first (modules, the macOS 27 floor, `aether.json`).

- **Re-export every model.** 0.2.0 doesn't read 0.0.x bundles (prototype `aether.json`, `language-model.json`, video
  packs assembled from a source checkpoint). Export with `Forge/` and open each export from its folder with
  `InstalledBundle(ref:url:isStale:)`:
  - Krea 2 with `Forge/krea2`: the masked fixed-length denoisers (the default), plus the `vision` graph and the text
    encoder's `references` function for reference images, and `vaeEncoder` for refine.
  - MiniMax H3 with `Forge/h3`, carrying every profile you offer, then its measured envelopes from
    `scripts/h3-memory-gate`.
  - A Qwen3 decoder with `Forge/qwen3` as `decoder-lm@1`; Qwen3-VL with `Forge/qwen3vl` and Qwen3.5 / Qwen3.6 with
    `Forge/qwen3_5`, both as `vlm-static-inject@1`.
- **New identities, by design.** `InstalledBundle.contentIdentity()` is a location-free digest of the driver, the
  variant, every declared file and the manifest. It has no relation to a 0.0.x fingerprint, and nothing maps one to
  the other. Mint identities in a new version family and never carry a 0.0.x one over. For example, prefix the content
  identity with a role and a new major version: `krea2.text-only/2:<content identity>`,
  `minimax-h3.fl2va-turbo/2:<content identity>`, `writer.decoder-lm/2:<content identity>` and
  `describer.vlm-static-inject/2:<content identity>`. Use `contentIdentity(capability:)` where a reference-capable
  identity must differ from the text-only one.
- **Recipes and approvals made on 0.0.x are invalidated.** Every 0.2.0 export is a new export (Krea 2's at a fixed,
  masked text length), so a saved seed doesn't reproduce a 0.0.x picture or clip exactly, even where the noise stream
  is the same. Mark saved recipes as historical rather than rebinding them, and redo any approval bound to a 0.0.x
  identity on the new model.
- **Where 0.0.7's APIs went:**

  | 0.0.7 | 0.2.0 |
  | --- | --- |
  | `KreaGenerationSession`'s `KreaGenerationEvent` progress | `Krea2Pipeline.generate(_:observing:)`: `ImageProgress`, and `ImageGeneration.metrics` (`ImageGenerationMetrics`) |
  | prompt preflight and readiness | `Krea2Pipeline.prepare(prompt:)` → `Krea2PreparedPrompt` (`truncated`, `conditioningRows`); the host refuses a cut prompt |
  | `KreaGenerationSession.prepare(prompt:)` → `KreaPreparedPrompt` (the encoded conditioning) | `encode(prompt:job:)` → `Krea2Conditioning`, then `generate(_:reusing:observing:)`. Note the rename: 0.2.0's `prepare(prompt:)` is the CPU-only tokenization, `encode` runs the text encoder |
  | `KreaReferencePrompt`, `KreaReferencePixels` (AetherKrea) | `Krea2ReferenceImage`, `prepare(prompt:references:)`, `encode(prompt:references:job:)` |
  | `encodeImage(_:encoder:)`, `refine(configuration:preparedPrompt:start:noise:progress:)`, `KreaRefineStart` | `encode(image:job:)`, `generate(_:refining:reusing:noise:observing:)`, `Krea2RefineStart` |
  | keeping a model warm, `AetherError.memoryPressure` | `setRetention(_:)`, `releaseIfIdle()`, `plannedResidentBytes` (the plan's held bytes; 0.1.0's `ResidentAdmission.residentBytes`) and `liveResidentBytes` (the live reading); `PipelineOptions.pressure` → `AetherError.memoryPressure` |
  | the decoder's KV budget charged with the model's memory | `DecoderEngine.Options.modelCharge` (`ModelCharge`: `.qualified`, the default, `.measured`, `.declared(bytes:)`), `DecoderEngine.qualifiedModelBytes(for:device:)`, `DecoderEngine.memory` (`measuredModelBytes`, `liveResidentBytes`), `declaredModelBytes` |
  | the language engine's reload past a 2 GiB retention budget | `DecoderEngine.Options.reloadBudgetBytes` (default `defaultReloadBudgetBytes`, on by default for bundle-loaded reshaping Core AI decoders), `reloadIfRetainedPastBudget()`, `reloads`; the narrow prefill is `Options.prefillWidth` |
  | video prompt-length and admission refusals (message text) | `VideoRefusal` (`.unmeasured`, `.recipeNotOffered`, `.insufficientPhysicalMemory`, `.promptTooLong`, `.tooLargeAtSize`) and `VideoRefusal(_:)` |
  | clip limits and preflight | `clipLimits(profile:keyframeCount:)` → `VideoClipLimits`, `preflight(_:)` → `VideoPreflight` (`frameCount`, `admissionKey: VideoAdmissionKey`); measured admission per profile: `envelopes`, `envelope(for:)` → `VideoMemoryEnvelope` |
  | a clip's frames held until the end | `generate(_:onProgress:frames:)` → `VideoFrame` to an async sink; `GeneratedVideo.frameCount`, `.seed` |
  | first- and last-frame video | `VideoRequest(prompt:keyframes:…)` with `VideoKeyframes` |
  | pack status and verification | `InstalledBundle.status(supportedDrivers:)`, `verifiedStatus(…)`, `verify(progress:)` |
  | probing the compile cache's folders | `CompiledCache.status(of:manifest:device:roles:cache:)` |
  | waiting tools on the GPU lock | `SharedGPULease.hasWaiters(directory:)` (or `hasWaiters(directory:legacyWrapper:)` for another lock), `othersWaiting` |
  | `VisionLanguageSession` (AetherLanguageCoreAI) | `ChatSession` on a `vlm-static-inject@1` bundle: `ChatMessage.user(_:images:)`, `respond(to:images:)` |

### Added

- **Krea 2: a shorter masked text length (`krea2.textLength`).** `Forge/krea2/export_krea2.py --mask-text-rows N`
  exports the masked denoisers at a fixed text length of N rows instead of 1,116 (the default, unchanged). Every
  joint block attends over the image tokens plus the text length, so a 256-row export should step at about the
  exact-length 256-row speed (2.9–3.0 s at 1024², against 4.1–4.3 s at 1,116). It is for measurement first: the
  export is benchmarked and gated before anything adopts it.
  - **Manifest:** masked exports now declare their length as `krea2.textLength` (MANIFEST.md §5.6), optional,
    validated against the prompt rows and the mask. A masked export without it (the first, 1,116-row ones) keeps its
    length: the most rows a prompt of the export may have.
  - **Driver:** `Krea2Pipeline` reads the length from the manifest for admission (`denoiserShape`) and checks that the
    segments' static text axis matches it (`manifestMismatch` on `krea2.textLength`). A prompt with more conditioning
    rows is refused before anything loads, by `prepare(prompt:)`, `prepare(prompt:references:)`, both encodes and
    `generate`, with `AetherError.capacity(what: Krea2Pipeline.textCapacityResource, needed: rows, available:
    length)`, so a host can route it to the 1,116-row export. New: `Krea2Pipeline.textCapacity` (the declared
    length, nil without one) and `Krea2Pipeline.textCapacityResource` (`"krea2.textLength"`). Additive; the API
    baselines record them.
  - **Behaviour change:** rows past a masked export's static length that the manifest didn't declare (only a
    malformed export can have them) now fail with that `capacity` error instead of `invalidParameters`.
  - **Forge:** `krea2_graphs.DenoiserSegment(text_rows=)`, `krea2_graphs.text_length(manifest)`; `check_krea2.py` and
    the step benchmarks pad to the bundle's declared length; `bench_krea2_segment.py --text-length`.

### Fixed

- **Krea 2 warm sessions (Atelier issue #35).** A host that encodes, then generates from the conditioning, picture after
  picture, kept losing warm graphs. Two changes, for `ImageRetention.keepLoaded` (the default):
  - **Canvas-aware encode.** New `Krea2Pipeline.encode(prompt:width:height:job:)` plans memory against the canvas
    the generation that follows will use. Before, the first `encode(prompt:job:)` on a pipeline planned under its own
    conditioning-only profile, so the generation's canvas, another profile, released the text encoder. The next
    picture's encode then loaded it again. Now the text encoder stays resident beside that canvas's denoisers and
    decoder. The canvas is checked as a generation's would be (`invalidParameters`). `encode(prompt:job:)` is
    unchanged. `encode(prompt:references:width:height:job:)` does the same for reference prompts, so the
    denoisers the last generation kept are never released by the generation's change of canvas. Additive; the
    `AetherImage` API baseline records both.
  - **Cancellation keeps measured graphs.** A generation or encode that throws `CancellationError` (bare or as
    `AetherError.runtime(underlying:)`) now keeps its resident graphs, so the next request starts warm. Its
    reservation shrinks to what they hold, and nothing of the cut-short run is measured
    (`ResidentAdmission.keepAfterCancellation()`, package access). Graphs the interrupted phase loaded were never
    measured, so a cancelled cold load still releases everything. So does any other failure, and any cancellation
    under `releaseAfterEachGeneration`.
  - **Behaviour change:** a cancellation that lands after every phase ended (during the decoder's call, say) used to
    release the graphs; they now stay.

- **Describer memory growth (G5).** The 4B Qwen3-VL describer grew 5.6 GiB of Metal over 12 requests after warm-up.
  It was not the image path: Core AI retains memory on every decoder call wider than about 32 tokens, and on every
  decode step after one, even when the shapes repeat (text prompts of the same length grew alike). Two changes:
  - **Prefill width.** A Core AI decoder specialized with `expectFrequentReshapes` is now fed in calls of at most 32
    tokens (`DecoderEngine.Options.prefillWidth`, default `DecoderEngine.reshapeSafePrefillWidth`; the manifest's
    chunk restores the old schedule). The growth fell to 1,139 MiB. Prefill is about twice as slow (one picture 0.51 s
    instead of 0.24 s); the owner accepted that trade (2026-11-10). Applies to `decoder-lm@1` exports too.
    The 3k→4k chunked-prefill gate (`EngineGateTests.chunkedPrefillMatchesTokenByTokenAt3k`) now pins
    `prefillWidth = 512`, the schedule its lab reference was recorded with: at the 32-token default its 1,024-token
    continuation left the reference at token 115, on every run (0.1.0 passes, 3/3; 2026-11-12).
  - **Reload budget (docs/VLM.md, V6).** What the narrow calls still retain is released by reloading the decoder's
    graphs once the model retains more than `DecoderEngine.Options.reloadBudgetBytes` (default
    `DecoderEngine.defaultReloadBudgetBytes`, 2 GiB, as 0.0.x's) past its level after the first request. The
    `Generator` checks at the end of every request, inside its turn and GPU grant, before the request's stream ends;
    `DecoderEngine.reloadIfRetainedPastBudget()` does it for other callers, and `DecoderEngine.reloads` counts them.
    KV state, position and images survive a reload, so prefix reuse continues. G5 passes (see below). Over
    48 requests the engine reloaded twice (after requests 16 and 37), 2.7 s each (one run measured 9.9 s), and Metal
    stayed under 12.9 GiB.
  - **G5's memory bar.** With a reload budget, `DescriberRetentionGateTests` now checks the budget's bound, not growth
    after warm-up under 1 GiB. The old figure depended on how much the warm-up happened to retain (880 MiB passed
    because the warm-up had retained 1,209 MiB), and read only after requests, missing the 1,139 MiB peak a reload
    released. Now: after every request the model holds at most the budget past its level after the first request, and
    the peak stays under that plus one warm-up request and the engine's buffers. Both growth figures are recorded; an
    engine without a budget keeps the 1 GiB bar, on the peak. Each row records `reloads`. Test-only.

### New

- **Lower-memory Qwen 27B export.** `--embedding-bits 8` packs token embeddings per row and dequantizes after gather:
  1.27 GB smaller on disk and about 1.2 GiB less Metal memory on the existing two-picture reference gate. The variant
  passes the accuracy and repeated-request gates; fp16 remains the default pending broader quality checks. KV growth
  also keeps recurrent buffers in place, avoiding about 147 MiB of temporary allocation/copying on the 27B.
  Measurements and reproduction details are in `docs/QWEN3_5.md`.

- **Opt-in Krea 2 tiled VAE decode.** `try await pipeline.setDecoderTiling(tileSize: 512, overlap: 256)` decodes
  overlapping tiles with cosine blending, reusing one input/output buffer pair. Edge tiles shift back to keep one
  decoder shape; small canvases use a full decode. `tileSize: nil` restores full decoding. Changing the setting waits
  for the pipeline's turn and releases its graphs to discard older decoder specializations; admission profiles
  distinguish tile policies. Full decoding is the default; tiling approximates global attention and changes pixels.
  - On an M5 Max 64 GB, macOS 27.2, masked realism at 1024² / 8 steps, separate native processes under
    `scripts/gpu-lease` sampled 46.36 GiB peak with full decode and 37.41 GiB with tiles (8.96 GiB less). The mug
    prompt's tiled image reached SSIM 0.99992 / PSNR 66 dB against full decode; decode time rose from 1.08 to 2.79 s
    in the debug build. Total cold-render timings are not a speed comparison.
  - Isolated VAE measurements on the harbor reference: 11.49 → 2.54 GiB retained Metal memory, SSIM 0.995 / PSNR
    44 dB with 512-pixel tiles. 640- and 768-pixel tiles also passed SSIM 0.99 / PSNR 35 dB against full decode.
    These are two qualification images, not a guarantee for every prompt.
  - `Forge/krea2/bench_krea2_vae_tiles.py` records memory, repeats, image/error maps and seam-band error; its CPU
    selftest checks coverage, edge shifts and normalization. Raw isolated/native results are in
    `Forge/krea2/vae-tiling-report.json`. The native mask qualification accepts `_TILE`, `_OVERLAP` and, in `revisit`,
    `_PIXELS` alongside its existing `AETHER_KREA2_MASK…` variables. The API baseline adds only the opt-in setter.
- **MiniMax H3 clip limits, preflight, streamed frames and the seed.** Additive; the `AetherVideo` API baseline records it.
  - **Clip limits:** `MiniMaxH3Pipeline.clipLimits(profile:keyframeCount:)` returns a `VideoClipLimits`: the export's
    presentation-token and packed-row bounds, the keyframes' presentation tokens, the clip's own packed rows, and the
    longest and shortest prompt the clip takes (`maximumPromptTokens`, `minimumPromptTokens`, `fitsSomePrompt`,
    `refusal(promptTokens:)`). It needs no prompt and no keyframe pixels.
  - **Preflight:** `preflight(_:)` resolves a `VideoRequest` as `generate` does, on the CPU with nothing loaded, and
    returns a `VideoPreflight`: profile, recipe, seed, the prompt's tokens, the presentation tokens, the packed rows,
    the limits, the admission key, its envelope and the `frameCount`. It throws what `generate` throws before waiting.
  - **Typed length refusals:** a prompt longer than the clip leaves is `VideoRefusal.promptTooLong`, and a clip
    whose keyframes and rows leave no room for any prompt is `.tooLargeAtSize` (the same type as the admission
    refusals). Both `generate` and `preflight` throw them as `AetherError.capacity(what:needed:available:)`, with
    the counts in prompt tokens. `VideoRefusal(_:)` reads one back from an error; `what`'s text is not API.
  - **Behaviour change:** these refusals were `generation(.invalidParameters)` with a message. A prompt below the
    shortest the clip takes is still `invalidParameters`.
  - **Streamed frames:** `generate(_:onProgress:frames:)` delivers each decoded `VideoFrame` (index, size, RGB8,
    time) to an async sink in order and keeps none. The pipeline holds one decoder window's frames instead of the
    whole clip. The returned `GeneratedVideo` has empty `frames`, and its new `frameCount` counts the frames
    delivered. A sink that throws stops the generation and releases its graphs. `generate(_:onProgress:)` is
    unchanged.
  - **Seed echo:** `GeneratedVideo.seed` is the seed the clip was generated from.

- **MiniMax H3: every video profile, with measured admission (H2, the no-GPU part).** The exporter's profile table
  (`Forge/h3/profiles_h3.py`, standard library only) adds 10 s clips (243 frames) at 960×544 and 544×960, a 704×704
  square and 1280×704 / 704×1280 to the 5 s profiles. Each manifest profile now carries its `recipes`, its `memory`
  class (an 18 GiB bar; or 24 GiB plus a 64 GiB physical-memory minimum for 10 s and the large canvas) and `shapes`,
  its `ShapeProfile` entries. See MANIFEST.md §5.10.
  - **Measured admission:** `h3.envelopes` records the memory gate's measurements per admission key (`<profile>`,
    `<profile>/fl2va1`, `<profile>/fl2va2`) and Core AI architecture: each phase's peak and held bytes, the recipes
    measured, the margin, and the export they were measured on (its `Manifest.contentDigest`).
    `MiniMaxH3Pipeline` admits only under an envelope for this export and chip, on a device with the profile's
    minimum physical memory, and seeds its ledger from them. `envelopes` and `envelope(for:)` expose them
    (`VideoMemoryEnvelope`, keyed by `VideoAdmissionKey`: a profile and its keyframe count).
  - **Typed refusals:** `VideoRefusal` says why a request was refused before anything loaded: `.unmeasured` (no
    envelope for the key and recipe on this export and chip; the memory gate measures it), `.recipeNotOffered` (the
    profile's recipes or shapes don't take it), `.insufficientPhysicalMemory`. They are thrown as the usual
    `AetherError` (`unsupportedOperation`, `capacity`); `VideoRefusal(_:)` reads one back, so hosts never match text.
  - **Identity (D292):** the envelopes are measurements, not content. `Manifest.contentDigest`, and with it the
    bundle's `contentIdentity()`, leaves `h3.envelopes` out, so recording or re-measuring envelopes keeps the
    export's identity. A manifest without envelopes has the digest it always had.
  - **The memory gate's policy:** `VideoAdmissionPolicy.measuring` (`MiniMaxH3Model.admissionPolicy`, or the new
    `MiniMaxH3Pipeline.init(…, admissionPolicy:)`) admits every profile, planned from its files, and seeds nothing.
    It is SPI (`@_spi(Testing)`), for the kit's gates only; hosts get `.measuredOnly`.
  - **Tools:** `Forge/h3/extend_h3.py` extends an export into a new folder that hard-links what it reuses. With
    `--manifest-only` it names only the profiles the graphs allow. Otherwise the exporter's new `--only-missing`
    stages convert the missing audio decoder (405 latents) and the new canvases' keyframe tails and vision towers.
    `Forge/h3/record_envelopes_h3.py` writes a gate run's records into the manifest. `scripts/h3-memory-gate` runs
    the gate matrix: one render per process under `scripts/gpu-lease`, per-render JSON records, a stop below
    100 GiB free, and a prune of its compile-cache bucket at the end. The suite is `MiniMaxH3ProfileGateTests`.
  - **Behaviour change:** an H3 request without a measured envelope is refused (`VideoRefusal.unmeasured`, thrown as
    `unsupportedOperation`). On the G4
    export only 960×544×124 turbo8 text-to-video is covered (its seeded footprints). Keyframed clips, turbo4 and
    544×960 there need the H2 gate's envelopes.
  - **Measured:** the H2 gate's 33 renders recorded 21 envelopes (one per admission key measured) into the 0.2.0 H3
    export on the M5 Max (`h17c`, 2026-11-11).
- **Qwen3.5 / Qwen3.6 vision-language export (`Forge/qwen3_5/`, docs/QWEN3_5.md).** Any Qwen3_5ForConditionalGeneration
  checkpoint as a `vlm-static-inject@1` bundle: Qwen3-VL's grid-static tower without DeepStack, and the hybrid decoder
  (Gated DeltaNet and gated full attention, interleaved M-RoPE, untied head) as one function of up to 32 tokens a call
  over `keyCache`/`valueCache` and the recurrent `convState`/`recState`. Built a layer at a time from the shards, decoder
  Linears int4 and the head int8: the Qwen3.6-27B abliterated export is 18.5 GB, made in 3.6 minutes on a 64 GB Mac,
  and runs at about 20 GB of Metal (flat over mixed requests), a two-picture describer prompt in 2.6 s and 56 ms a
  token. `Qwen35GateTests` (opt-in) checks a bundle against a reference from the same checkpoint: the 27B against
  mlx-vlm at 8 bits, teacher-forced, agrees on 40 of 48 tokens with the reference's in our top five at every step.
- **Images on a decoder with recurrent state.** The `Generator` refused images on a hybrid model. It now reuses the
  live state when the prompt extends it with every bound image still in place, and otherwise starts from an empty
  state; no snapshots are kept while images are bound.

- **A live resident-bytes reading for kept graphs.** `Krea2Pipeline.liveResidentBytes` (and
  `ResidentAdmission.liveResidentBytes`, `GraphResidency.liveResidentBytes`) read the pipeline's probe at the call: the
  process's level above where it stood before the graphs loaded, Metal included, 0 when nothing is resident. It follows
  what the kept graphs retain after the plan, where `Krea2Pipeline.plannedResidentBytes` (and
  `ResidentAdmission.residentBytes`) stays the last plan's held bytes (what remains reserved on a coordinator). The
  probe reads the whole process, so models loaded after the pipeline count too. `DecoderEngine.Memory` names its live
  reading `liveResidentBytes` too. Additive; the API baselines record it.
- **Measured and declared model memory for the decoder engine** (`decoder-lm@1` and `vlm-static-inject@1`;
  docs/VLM.md §5, V5). Loading allocates almost nothing, so load charged the KV budget with the graph files' size
  (8.28 GiB for the 4B Qwen3-VL export, against 9.4–13.6 GiB of Metal measured over a session).
  - `DecoderEngine.memory` reads the engine's memory at the call: the level before load, now and at its highest, the
    engine's own buffers, the charge, `measuredModelBytes` (the model's memory above the engine's buffers) and
    `liveResidentBytes` (the level now above the level before load).
  - `DecoderEngine.Options.modelCharge` `.declared(bytes:)` declares the model's memory (an earlier session's
    measurement, or a gate's); load charges the larger of it and what it measured, and refuses with `capacity` when
    the KV no longer fits.
  - Without a declaration, the charge is as before. Additive; the API baselines record it.
  - The G5 retention gate (`DescriberRetentionGateTests`, opt-in): 20 mixed requests, the level after warm-up must
    grow by less than 1 GiB; then a second load charges the measurement. Not run yet.
- **Qualified model bytes for known decoder exports.** The kit keeps a table of measured model memory (package
  only), keyed by the export's `Manifest.contentDigest` and the chip's Core AI architecture, as H3's qualified
  footprints are; `DecoderEngine.qualifiedModelBytes(for:device:)` looks one up. A `decoder-lm@1` or
  `vlm-static-inject@1` bundle load with `Options.modelCharge` `.qualified` (the default) declares its export's entry,
  so the first load charges the measured memory without the host persisting `measuredModelBytes`; `.measured` or
  `.declared(bytes:)` wins, and an export or chip without an entry charges what load measures, as before.
  `DecoderEngine.declaredModelBytes` reports the figure load was given. The table ships empty: the G5 retention gate and the
  Qwen3 export gate now print the entry to add (`GATE qualified model bytes entry:`) and check an existing entry still
  covers what they measure. Additive; the API baselines record it.

- **Qwen3-VL references on synthetic pictures:** `Forge/qwen3vl/reference_qwen3vl.py --pictures <dir>` takes
  `synthetic_pictures.py`'s one-picture and text-only cases in place of the photographs, so pins that carry none (the
  4B pins) get CPU float32 references for `check_qwen3vl.py`.

- **Krea 2 at a fixed text length (`textMask`).** `Forge/krea2` exports the denoisers with upstream Diffusers' text
  key-padding mask, applied in the text-fusion refiner and all 28 joint blocks (`--text-mask`, the default;
  `--no-text-mask` keeps the exact-length graphs). The text axis is static at 1,116 rows, the most a reference prompt
  has, for text-only and reference prompts alike: one function per segment file and one shape for every prompt.
  - **Why one length:** on macOS 27.2, a second, shorter function in the same file slowed the first's steps about
    1.7×, and Core AI kept a separate copy of the weights for each function it ran.
  - **Contract:** `krea2@1` gains the optional `textMask` input, on all four segments or none.
  - **Driver:** `Krea2Pipeline` writes the real conditioning rows first and zero rows after, passes the mask, runs at
    the segments' static length (refusing rows past it) and keys admission on it.
  - **Rows reported:** `prepare(prompt:)`, the metrics and `Krea2Conditioning` still report the real rows.
  - **Older exports:** exact-length exports load and run as before.
- **Krea 2 reference conditioning beside resident denoisers.** A measured all-resident peak is now keyed by every
  role resident during the generation (see the admission entry below).
  - A Krea 2 reference encode releases the text-only text encoder, loads the vision tower and the text encoder's
    references function for that encode alone, and releases both after, so the denoisers stay loaded.
  - These are `package` APIs only (`GraphResidency.releasePhase`); there is no public API change.
- **Measured** on the masked realism export (1024², 8 steps, M5 Max 64 GB), all in one fresh process: prompts of 27,
  27, 8 and 258 rows, then a four-reference prompt of 621 rows.
  - Nothing reloaded after the first render. Resident memory stayed at 47.0–48.3 GB under the 48 GiB budget.
  - The first render took 118 s, with a 38.5 s first step that each process pays once. Every later render took
    35.6–36.9 s, the reference one 36.5 s.
  - Later steps took 4.1–4.3 s. Exact-length steps took 2.6–2.9 s at the prompts' own lengths; the 1,116 text rows
    cost the difference.
- **Gates against the Diffusers oracle** (SSIM ≥ 0.94; the comparison with the exact-length export is a report only):
  - 258-row prompt at 1024²: masked 0.9777 / 33.6 dB, exact length 0.9821 / 34.5 dB. The two are identical per step
    (teacher-forced cosine 0.999999); the gap builds up only over the closed loop.
  - Text-only prompt at 512²: 0.9927 / 41.6 dB. Refine: 0.99994. References: 0.9791.
  - Against the exact-length export: 43.7 dB / SSIM 0.995 at 512², and 39.3 dB / SSIM 0.991 on the 258-row prompt at
    1024².
- **Tools:** `check_krea2.py` pads and masks for masked bundles and saves its closed-loop image for
  `--compare-image`. `bench_krea2_{steps,segment,file,attention}.py` measure step and attention time.

- **Krea 2 progress and metrics** for hosts: `Krea2Pipeline.generate(_:observing:)` reports
  `ImageProgress` in order (conditioning ready with its row count, denoisers ready, each step with a copy of its packed
  latents, decoded) and returns an `ImageGeneration`: the image and its `ImageGenerationMetrics`. The metrics cover the
  wait for the GPU and the pipeline, both filter reviews, each phase, each step, the shapes, the graph roles the
  generation had to load, and the highest Metal allocation the probe read. A handler that throws stops the generation
  between graph calls and releases its graphs, which gives a host its own checks at these boundaries. `generate(_:)`
  is unchanged and renders the same image. The change is additive; the `AetherImage` API baseline records it.
- **Krea 2 prompt preparation:** `Krea2Pipeline.prepare(prompt:)` renders a prompt as `generate` does, on the CPU
  with no graph loaded and no filter call. It returns a `Krea2PreparedPrompt`: the ids the text encoder receives, the
  rendered count before truncation, the conditioning rows, whether the rendering was cut, and the export's
  `maxTokens`. A host that must not render a cut prompt can preflight it. A prompt `prepare` refuses, `generate`
  refuses too.
- **Krea 2 residency controls:** `setRetention(_:)` chooses `ImageRetention.keepLoaded` (the default, as before) or
  `.releaseAfterEachGeneration`. `releaseIfIdle()` releases every graph only while no generation is running or
  waiting: it never waits and never interrupts one, and returns `false` otherwise. `plannedResidentBytes` is the measured
  (Metal-inclusive) footprint the kept graphs hold, as the last generation planned it.
- **An opt-in memory-pressure gate for pipelines** (`PipelineOptions.pressure`, absent by default): with a
  `MemoryPressureMonitor` set, a Krea 2 generation that would have to load graphs throws `AetherError.memoryPressure`
  while the monitor reads critical, and graphs already resident still run.
- **Bundle identity and verification** for bundles opened from any folder: `InstalledBundle.contentIdentity()` is
  a location-free SHA-256 over the driver, the variant, every declared file (path, size, SHA-256) and the manifest's
  `contentDigest`. The store root, folder, repo and revision don't enter it, so a restored copy keeps its identity
  and a changed file or manifest gets a new one. `contentIdentity(capability:)` binds it to one capability of the
  bundle. `verify(progress:)` reads every declared file against its size and SHA-256 with progress and cancellation,
  as an install does, then decodes the manifest. Additive; the `AetherCore` API baseline records it.
- **Compiled-cache status:** `CompiledCache.status(of:manifest:device:roles:cache:)` asks Core AI's compile cache
  (`AIModelCache.model(for:options:)`) whether each graph already has a compiled copy for this device, using the
  specialization options a load from the manifest uses. It compiles nothing (the lookup's own cost on a large model is
  not yet measured), and returns each graph's
  declared source bytes, so a host can reserve disk before a first load (`uncompiledSourceBytes`). Additive; the
  `AetherRuntime` API baseline records it.
- **Bundle status** a host can show, for every driver's bundles: `InstalledBundle.status(supportedDrivers:)` returns
  `BundleStatus` `.notPrepared` (the folder is absent or empty), `.ready`, or `.blocked` with a `BundleBlockReason`:
  `incomplete` (files but no manifest), `missingFiles` (the declared files absent, with their total bytes),
  `unsupportedSchema`, `unknownDriver` (including a driver version this build doesn't know), `unsupportedDriver` (not
  among the caller's drivers, for example `Set(registry.ids)`), `invalidManifest` (naming the field) and `corruptFile`.
  It reads the manifest and stats every declared file, hashing nothing (52 ms for a 94 GB, 1,375-file local export).
  `verifiedStatus(supportedDrivers:progress:)` adds every declared file's SHA-256, with progress and cancellation,
  and reports a changed byte as `corruptFile`. Declared files are the reference's and the manifest's
  `assets.*.files`, each once, so a local export opened with a reference that lists no files is checked in full; a file
  both declare differently is `invalidManifest`. `InstalledBundle.status(ofLocalBundleAt:supportedDrivers:)` and
  `verifiedStatus(ofLocalBundleAt:supportedDrivers:progress:)` take a folder before there is a reference for it.
  Additive; the `AetherCore` API baseline records it.
- **Krea 2 conditioning reuse:** `Krea2Pipeline.encode(prompt:job:)` runs the text encoder alone (after the filter's
  prompt review) and returns a `Krea2Conditioning`, which the host owns. `generate(_:reusing:observing:)` renders from it
  at any seed and size without loading or running the text encoder, pixel for pixel what `generate(_:)` renders. It is
  refused for another export's conditioning or another prompt. An encode plans memory against the last generation's
  canvas, so the denoisers that generation kept stay loaded. Additive; the `AetherImage` API baseline records it.
- **Krea 2 refine (image-to-image)** for exports with the optional `vaeEncoder` graph (`DriverContract.krea2` now
  lists it; `supportsRefine` says whether an export has it). `encode(image:job:)` packs a planar RGB image on [-1, 1]
  into the decoder's `[rows, columns, 64]` latents. `generate(_:refining:reusing:noise:observing:)` runs from a
  `Krea2RefineStart`: a start step (`(1 − σ) · x0 + σ · noise`, then the remaining steps) or an off-grid last-step
  sigma. It optionally takes reused conditioning (one encode for every tile of a picture) and caller noise (tiles cut
  from one canvas-wide field). `FlowMatchSchedule` gains `replacingLastSigma(_:trainTimesteps:)` and
  `refineStart(x0:noise:step:)`. Additive; the `AetherRuntime` and `AetherImage` API baselines record it.
- **Krea 2 reference images** for exports with a `krea2.references` block, a `vision` graph and the text encoder's
  `references` function (0.0.x's `visionTokens` contract, ported exactly). `Krea2ReferenceImage` takes RGB bytes or an
  encoded image. `prepare(prompt:references:)` gives the expanded prompt's ids and conditioning rows on the CPU.
  `encode(prompt:references:job:)` runs the vision graph per image, then the references function: image rows as
  extension ids, M-RoPE positions, slot-indexed image embeddings and deepstack levels. It returns `Krea2Conditioning`
  with the images' digests in order (`referenceDigests`), for `generate(_:reusing:observing:)`. Preprocessing is
  bit-exact with 0.0.7, and the pixels and the pad expansion and positions are exact against the 0.0.x oracle's
  fixtures. For the second function: `DriverContract.GraphContract.inputsByPhase`, and multi-function graphs load as
  one specialization (`PhasedGraphBackend`, `GraphFunctionSet`). Additive; the API baselines record it.
- **GPU waiters (`AetherHost`)**: a waiting `SharedGPULease.acquire` and `scripts/gpu-lease` hold a shared flock on the
  lease's `<name>.waiters` file while they wait (this user's single-link, mode-0600 sibling, checked as `<name>.reclaim`
  is). A holder that keeps the GPU between its own jobs can ask `SharedGPULease.hasWaiters(directory:)`
  (or `othersWaiting` on its lease) and step aside. The answer also covers the lab wrapper's exclusive lock on
  `~/.cache/aether-kit/gpu.lock`; `hasWaiters(directory:legacyWrapper:)` names another wrapper lock, or none (`nil`). Never blocks. The lease protocol is otherwise unchanged. Additive; the `AetherHost`
  API baseline records it.
- **Compile-cache tooling:** `scripts/coreai-cache list [--entries]` shows Core AI's compile cache by OS build and
  bucket (one bucket per process name), with sizes, entry counts and dates. `scripts/coreai-cache prune` deletes what
  its selectors pick (`--bucket`, `--older-than DAYS`, `--other-os-builds`, `--stale --source DIR`), never a
  `--keep` bucket. It is a dry run without `--yes`, skips entries a process holds, never follows symlinks and refuses
  a root that isn't a Core AI cache. `AETHER_GATES=1 scripts/ci.sh` now prunes the test runners' buckets
  (`swiftpm-testing-helper`, `com.apple.dt.xctest.tool`) after the gates, under the GPU lease, which used to leave tens of GB behind;
  `AETHER_CI_KEEP_COMPILE_CACHE=1` keeps them. docs/RELEASE.md records what the cache keys on (the export's
  `main.hash`, the specialization options and the process's bundle identifier or executable name). It also records
  that `GraphOptions.Cache.appGroup` has no cache to open for an unsigned or ad-hoc signed tool or under `swift test`.
- **MiniMax H3 keyframes (FL2VA):** `VideoRequest.keyframes` anchors a clip to a picture at its first frame, its last
  frame or both (`VideoKeyframes.first`, `.last`, `.firstAndLast`; each a `VideoKeyframe`, RGB8 at the profile's
  canvas, not resized), with the new `VideoRequest(prompt:keyframes:…)`. The driver runs the export's FL2VA graphs:
  the tiled first-frame encoder (`videoEncoderTile`, `videoEncoderTail<W>x<H>`) for each keyframe's condition rows,
  noised to t = 0.999 from Kit's stream before the generated rows and held through every step, and Diffusers'
  conditioner presentation (a `"<Picture i>: "` label and a vision block per keyframe from `conditionerVision<W>x<H>`,
  M-RoPE positions, DeepStack after layers 0–2), with the `fl2va` recipe. Layout, presentation, the processor's
  pixels and tower tables, the M-RoPE gather and the noising are exact against Diffusers' own code
  (`Forge/h3/keyframe_fixture_h3.py`). A last frame alone is new: it is presented as one keyframe, anchored 5/3 before
  the end of the generated span. `check_h3.py --only condition` runs the keyframe-encoder check alone. `WeightBanks` now
  fills a weight input whose preferred strides pad its rows (the tower's MLP width is off Core AI's alignment) from
  the row-major extent, row by row; an extent must hold the input's logical bytes. Additive; the `AetherVideo` API
  baseline records it.
- **Our own Qwen3 language-model exports:** `Forge/qwen3/` exports any pinned Qwen3 dense decoder checkpoint in
  Hugging Face format (`Qwen3ForCausalLM`; the architecture comes from its config.json, and sliding windows, rope
  scaling, attention bias and MoE are refused) as a local `decoder-lm@1` bundle that `ChatSession` and `Generator` open
  from its folder through `InstalledBundle(ref:url:isStale:)`. The graph runs the running contract (in-place KV
  states, last-row logits, prefill chunks up to 512 tokens, up to 32,768 positions) with the 0.0.x Qwen3 recipe:
  float16 weights, KV, residual stream and head, float32 attention, norm statistics and rotary angles. The first pin
  is `huihui-ai/Huihui-Qwen3-4B-Instruct-2507-abliterated@c9bd464` (Apache-2.0; 8.06 GB bundle, exported in 26 s, peak
  RSS 27 GB). `selftest_qwen3.py` checks the graph against transformers' own Qwen3 on small random checkpoints (tied
  and untied heads; rel. L2 ≤ 7e-7 one-shot and over chunks). The gate (`DecoderLMExportGateTests`) compares greedy
  replies with the 0.0.7 export of the same checkpoint on nine synthetic chat turns (system + user and user only,
  `maxTokens` limits, prompts up to 719 tokens, several requests on one opened model, an open-only pre-warm): 7 of 9
  token-exact, and the other two fork where the 0.0.7 reference itself is tied in float16 (logit margins 0 and one
  ulp; the near-tie rule). Teacher-forced on the reference's replies, 541 of 543 positions take its token, and the
  two that don't are those ties. No kit API changes.
- **Vision-language models (`vlm-static-inject@1`)**, Qwen3-VL first (docs/VLM.md): `VLMStaticInjectDriver` loads
  a decoder and a grid-static vision tower into one `DecoderEngine`, which conforms to the new
  `ImageConditionedEngine` (`imageInput`, `boundImages`, `bindImages(_:prepared:)`). A user turn carries images
  (`ChatMessage.user(_:images:)` with `ChatImage`, rendered as content parts before its text),
  `ChatSession.respond(to:images:)` sends one, and `Generator.generate(prompt:images:parameters:)` takes a prompt
  already rendered with one placeholder per image. Several images per turn: their tokens are extension ids over
  slots packed in prompt order, and `ImagePromptPlan` writes the decoder's rotary inputs by upstream's rule (gated
  against 0.0.7's M-RoPE positions). Images are prepared on the CPU before the reply's single GPU grant; a later turn
  reuses the state past images it already holds and skips their encode, and never past an image that changed (two
  same-sized pictures render the same ids). `DecoderEngine` binds `binding: static` inputs and accepts
  `inputEncodings.tokens.extensionIds`. Manifest: `preprocess.image.resize` mode `smartResize` (`factor`,
  `minPixels`, `maxPixels`; `Resize.smartSize(width:height:)`), `graphs.<g>.kind`, `image.slots`,
  `ImageBlock.typedTokens()`, `DriverContract.vlmStaticInject`, `DriverID.vlmStaticInject` and `.visionTower`.
  `bindImages` holds the engine as its operation across the tower calls (a feed, decode, rewind or second bind
  meanwhile is refused). After a failed bind on a state that still holds earlier images' tokens, feeding, decoding and
  snapshots are refused until a rewind before them, a reset or a restore; the Generator resets on such a failure. A
  conversation's images stay in the `ChatSession` history and count against one context's limits (16 images and
  4,096 image tokens on the Qwen3-VL exports): past them every turn is refused until `clearHistory()`.
  `Forge/qwen3vl` exports any pinned Qwen3-VL checkpoint (`--pins`; 4B: `source-pins-4b-abliterated.json`) with packed
  image slots (4,096 slots, 16 images), fp16 image statics and an fp16 tied head (`--head-compute`; float32 logits).
  Adding the `smartResize` case to
  `Manifest.ImagePreprocess.Resize.Mode` breaks an exhaustive `switch` over it; the API baselines record the change.
  The FoundationModels bridge stays text-only for now.

### Changed

- **API freeze review (#180 findings 5 and 8, approved by the owner).** Renamed or hidden before 0.2.0; each was public
  only in the 0.2.0 alphas, so 0.1.0 is unaffected:
  - `Krea2Pipeline.residentBytes` is now `plannedResidentBytes`: it is the last generation's plan, and the live
    reading is a different figure. (`ResidentAdmission.residentBytes`, frozen in 0.1.0, keeps its name.)
  - `SharedGPULease.legacyWrapperLock` is no longer public. `hasWaiters(directory:)` checks the lab wrapper's lock
    itself; `hasWaiters(directory:legacyWrapper:)` stays for another lock, or `nil` for none, with no default.
- **API freeze review (#180 finding 7, approved by the owner): the VLM plumbing is mostly package-only.** All of it
  was public only in the 0.2.0 alphas.
  - Now `package`: `PhasedGraphBackend` and `GraphFunctionSet`; the 9-argument `DecoderEngine.init(step:prefill:graph:
    vision:visionGraph:image:preprocess:device:options:)` (hosts load a bundle); `ImagePromptPlan.init(rendered:images:
    spec:)`, `placeholderTokens`, `imagePositions(slots:)`, `ropeShifts(entries:)`, `reusableLimit(bound:)`,
    `unusedShiftStart` and `Image.shiftAmount`; `ImageInputSpec.prepare(_:)`; `PreparedPromptImage`'s `init`,
    `values`, `rowLength`, `merge` and `geometry`.
  - `DecoderEngine.imageEncodes` is `@_spi(Diagnostics)`.
  - Still public, so a host can stand in its own engine for the describer (Atelier's tests do):
    `ImageConditionedEngine`, `ImageInputSpec` (and its init), `ImagePromptPlan` with `tokens`, `images`, `idBase` and
    `ImagePromptPlan.Image`, and `PreparedPromptImage` with its grid, `digest` and `tokens`.
  - Those that stay are renamed to the Swift-side convention: `gridH`/`gridW` → `gridHeight`/`gridWidth`
    (`PreparedPromptImage`, `ImagePromptPlan.Image`) and `padId`/`openId`/`closeId` → `padID`/`openID`/`closeID`
    (`ImageInputSpec`, `ImagePromptPlan.padID`). `idBase` keeps its name, which already follows the convention.
    Manifest `Codable` fields (`image.tokens.padId`, …) keep their JSON spelling.

### Fixed

- **Krea 2 tensor lifetimes.** Step buffers are returned to the arena before VAE decode, text encoder inputs are
  released after encoding, and reused conditioning's staging rows are released after padding. Segment outputs reuse
  storage only after its last consumer, with matching shape, scalar type and strides; a call's inputs and outputs
  never alias. On the masked realism export at 1024², 8 steps (M5 Max, 64 GB, macOS 27.2), fresh-process renders under
  `scripts/gpu-lease` retained 480 MiB less Metal memory and sampled a peak about 919 MiB lower, with identical output
  pixels. These are single-run memory measurements, not a timing comparison; raw reports are in
  `Forge/krea2/memory-report.json`. The fake-graph regression checks live bytes at the step and decoder boundaries,
  non-aliasing within calls, the host recipe and repeat equality.

- **Bundle verification in bounded memory.** `InstalledBundle.verify(progress:)` and the verified bundle status read
  each file in 8 MiB chunks, but on Apple platforms every `FileHandle` read is an autoreleased buffer, and the loop
  kept them all until it returned. On a 94 GB local export the process reached 13.5 GB resident and was killed before
  it finished. Each read and its hashing now run in their own autorelease pool, and memory stays flat (a 256 MiB file
  grew the footprint by 257 MiB before, under 64 MiB now; `FileChunksTests`).

- **Admission counts each shape specialization a pipeline keeps.** Graphs loaded without the reshape hint keep one
  specialization per shape (Krea 2's denoisers per prompt row count: about 27 GB each for the realism export, measured
  on a 64 GB Mac). The ledger kept one footprint per phase whatever the number of shapes behind it, so a second shape
  was planned at one shape's size and ran past the budget into swap. After that, every plan at that canvas counted
  both shapes and was refused even with one. Footprints are now keyed by the specializations held
  (`FootprintLedger.Key.specializations`, `estimate(_:)` for counts not measured, a full extra copy each when only one
  is). A new shape that doesn't fit beside the others with every graph resident releases the graphs and reloads for it
  alone; only a shape that doesn't fit alone is refused.
- **Working memory that outlives its phase no longer pushes resident graphs to per-phase release.** A run's working
  memory can stay allocated after its phase ends and come back during a later phase (Krea 2's decoder at 1024²: about
  11.5 GB of activations for 52 MB of weights, returned while the next prompt's text encoder loaded). The all-resident
  accounting counted it as held, added it again on the next run although nothing had loaded, and measured nothing
  for the encoder that loaded while it came back. On a 64 GB Mac the phases' sum then exceeded the budget by 54 MB, and
  the plan fell to per phase and never returned: every render loaded every graph again. Now:
  - A phase occurrence that loads nothing at the same specialization count keeps the phase's held bytes; its rise
    above what the residency already holds is its transient.
  - Memory that comes back during a phase is taken off the held bytes of the phases before it (the one that ran last
    first), and a load is measured from the lowest level its phase reached.
  - Admission records the peak an all-resident generation actually reached, per profile, specialization count and
    the graphs resident (an export's graphs a request never uses aren't loaded). When the phases' sum doesn't fit but
    such a measured peak does, the graphs stay resident, or a per-phase residency returns to all resident. A
    measurement counts only if it held at least the graphs resident now and a graph of every phase the plan counts (an
    encode alone doesn't).
  No public API changes.
- **Krea 2 metrics and the pressure gate see admission's release.** `loadedRoles` and the `PipelineOptions.pressure`
  check now read the resident graphs after admission plans. When it released them, the generation reports, and gates
  on, loading them all.

## 0.1.0 — 2026-11-07

A from-scratch re-architecture of AetherKit on Apple's Core AI. 0.0.x continues at the `0.0.7` tag and on
`legacy/0.0.x`.

### Breaking

- **Platform floor:** macOS 27 / iOS 27 (0.0.x linked at macOS 14 / iOS 17 and reported `unsupportedOS` below 27).
- **Products renamed or replaced:** AetherCore, AetherRuntime, AetherText, AetherFoundationModels, AetherHost,
  AetherImage, AetherSpeech, AetherVideo, AetherVision, AetherEmbeddings, and the `Aether` umbrella, which re-exports
  the task modules (AetherDecide is a placeholder until M5). The 0.0.x frozen APIs (the `AetherLanguage` facade,
  `AetherAssets` preparation and readiness, `@AetherGenerable`) are not carried over; see the README's migration notes.
- **Model bundles** are described by the `aether.json` manifest (docs/MANIFEST.md, schema v1). 0.0.x prototype
  manifests are rejected (`unknownDriver`).
- **`from: "0.0.7"` resolves to 0.1.0.** Pin `exact: "0.0.7"` or `.upToNextMinor(from: "0.0.7")` to stay on 0.0.x.

### New

- **Catalog and store** (AetherCore): a compiled-in catalog pinned to Hugging Face revisions with per-file SHA-256
  (no runtime catalog fetch); manifest schema v1 with a zoo-bundle adapter and a reviewed override table. A bundle from
  `ModelStore` holds its reader lease while a model reads it (`InstalledBundle.readLease()`), so `ModelStore.remove`
  refuses with `inUse` meanwhile.
- **Runtime** (AetherRuntime):
  - manifest-driven Core AI graphs, a tensor arena, bindings, snapshot/restore state and a driver registry;
  - `DecoderEngine`: memory-sized KV (covering growth copies and hybrid snapshots), chunked prefill (≤ 512 tokens),
    O(1) rewind or hybrid snapshots, and token-exact pipelined greedy decode (about 500 tok/s on qwen3-0.6b, M5 Max)
    guarded by a load-time canary;
  - **`LanguageEngine`** (B1, docs/BACKENDS.md): the token-level seam the text stack runs on, an `Actor` protocol with
    an opaque `EngineSnapshot`. `DecoderEngine` conforms; `Generator.engine` is `any LanguageEngine`, so another
    backend's engine can run under the Generator, `ChatSession` and `AetherLanguageModel`. Core AI specifics
    (`canary`, `decodeMode`, `sizing`) are on `DecoderEngine` (`generator.engine as? DecoderEngine`);
    `ChatSession.generator(engine:bundle:manifest:gpu:)` wraps an engine you load yourself;
  - the generative foundation: seeded noise, flow-matching and epsilon schedules, `GeneratedImage` /
    `GeneratedAudio`, and residency planning from measured phase footprints (`GraphResidency`, `FootprintLedger`,
    `ResidencyPlan`, and a `ReleaseLog` that holds a per-phase phase until earlier releases have returned);
  - device chains for block-by-block models: `GraphChain` (each call's output feeds the next on the GPU),
    `WeightBanks` (per-block weights streamed from bundle files into two banks), `ShapeProfile`;
  - `SerialGate`: the one cancellation-aware, optionally bounded FIFO every request queue uses (`Generator`,
    `ChatSession`, the image, speech, video and stateless pipelines, `GraphChain`). A request cancelled while it waits
    leaves the queue at once;
  - image input for the vision and embedding drivers: `ImageInput` (a `CGImage` or a file, ImageIO decode, EXIF
    orientation, alpha policy, a `maximumPixels` limit checked before decoding), `ImagePreprocessor` and
    `PreparedImage` (the typed `preprocess.image` block: `stretch`, `letterbox`, `centerCrop`, `fitLongSide`; `vImage`
    or the bit-exact `pillowBicubic`, `pillowBilinear`, `torchUint8Bicubic` and `torchBilinear` filters; `NCHW`,
    `NVCHW` or patch layouts; an `ImageGeometry` to map results back to the source);
  - `Embedding` (`vector`, `dimension`, `dot`, `norm`, `normalized`, cosine `similarity(_:)`, Matryoshka
    `truncated(to:)`) and `LabelScore`, shared by AetherVision and AetherEmbeddings; `CLIPTokenizer`, whose added
    tokens and pad come from the tokenizer's files.
- **Text** (AetherText): the Generator (prefix reuse, stop and tag parsing, a seeded sampler, JSON-schema structured
  output, Hermes tool calls) and `ChatSession`.
- **FoundationModels** (AetherFoundationModels): `AetherLanguageModel` behind `LanguageModelSession`, with
  `@Generable` guided generation and tools.
- **An enforced GPU lock with priorities** (AetherHost):
  - `GPUAdmission.shared` is the process's default admission: every image, speech, video, vision and embedding
    pipeline and the text `Generator` (so `ChatSession` and `AetherLanguageModel`) admit through it unless given
    another (`PipelineOptions.gpu`, `Generator(gpu:)`, `ChatSession.load(gpu:)`), one grant per generation, clip,
    utterance request, chat reply or vision/embedding request. On unsandboxed macOS it also holds the machine's
    `SharedGPULease` and accepts a lease handed off through `AETHER_GPU_LEASE_HOLDER`; in sandboxed apps and on iOS it
    is in-process only. Tests opt out with `@_spi(Testing) GPUAdmissionOwner.unadmitted`.
  - `GPUPriority` (`.low`, `.medium`, `.high`) through an optional `GPUJob` on each request (`ImageRequest.job`,
    `SpeechRequest.job`, `VideoRequest.job`, `GenerationParameters.job`, and the vision and embedding requests; absent:
    `.medium`). `.high` goes ahead of every waiting request, `.low` waits until nothing else is waiting, FIFO within a
    level; running work is never preempted. Setting `job.priority` moves a waiting request; it has no effect once the
    request runs. There is no queue-management API; cancelling the task leaves the queue.
  - `PriorityInferenceQueue` replaces `FairInferenceQueue` (round-robin across owners is gone; the owner is a label for
    the per-owner limit). Pipelines and the Generator take the GPU before their own turn, so priority also orders one
    pipeline's requests.
- **Pipelines** share one `PipelineOptions` (AetherHost; `ImagePipelineOptions`, `KokoroSpeechSession.Options` and
  `VideoPipelineOptions` are its aliases): graph cache, memory budget, an optional shared `ResourceCoordinator`, GPU
  admission and a footprint ledger. Each driver's `load` gives a model value (`LatentDiffusionModel`,
  `Flux2KleinModel`, `Krea2Model`, `KokoroModel`, `MiniMaxH3Model`, `DepthEstimatorModel`, `ObjectDetectorModel`,
  `ImageTextEncoderModel`, `TextEmbedderModel`) with settable options, from which the pipeline is made. The stateless
  drivers share `StatelessPipeline` (static graphs checked against the driver's contract, residency and memory
  admission, cancellation between graph calls).
- **Image** (AetherImage): `LatentDiffusionPipeline`, `Flux2KleinPipeline` and `Krea2Pipeline`, sharing
  `ImageRequest`, measured admission (macOS default budget: three quarters of RAM) and cancellation between graph
  calls. **`ContentFilter`**: a Krea pipeline exists only with the app's filter, which reviews the prompt and the
  output; a refusal is `AetherError.GenerationFailure.contentRefused(stage:reason:)`.
- **Speech** (AetherSpeech): `KokoroSpeechSession` from phonemes or from text through an app-supplied
  `SpeechPhonemizer` (no GPL G2P ships); per-platform frame caps, prewarm, multi-segment output.
- **Video** (AetherVideo): `MiniMaxH3Pipeline` (`minimax-h3@1`), text to 24 fps video with 32 kHz stereo audio at
  960×544×124, macOS only, its 50-block transformer chained on the GPU with weights streamed from the bundle. It needs
  a bundle you export yourself with `Forge/h3/`: MiniMax H3 is not in the catalog and its bundle is not publicly
  hosted (license, below).
- **Vision** (AetherVision), on macOS and iOS, loaded through `Registry.vision`; each takes an `ImageInput` or a
  `prepare(_:)`d `PreparedImage` (real time: prepare the next frame while the last runs):
  - `DepthEstimator` (`depth-estimator@1`, Depth Anything 3 small): `estimate(_:)` → `DepthMap` (values, optional
    confidence, polarity, geometry), resized back to the source by default (`DepthRequest.resizeBack`).
  - `ObjectDetector`: YOLOX-S (`detector-dense@1`, upstream's NMS) and RF-DETR nano and seg-nano (`detector-detr@1`,
    sigmoid top-k, no NMS). `detect(_:_:)` → `[Detection]` (label, score, box normalized in the source, optional
    compact `DetectionMask` at the source's resolution), with a `DetectionRequest` (`scoreThreshold`,
    `maxDetections`) and `DetectionLabels` (`coco-91` built in).
  - `ImageTextEncoder` (`clip-joint@1`, OpenAI CLIP ViT-B/32): `embed(image:)`, `embed(texts:)` (in the text graph's
    batch buckets), `classify(_:labels:template:)` → `[LabelScore]` (template `"a photo of a {}."` by default),
    `scores(image:labels:texts:)`.
- **Embeddings** (AetherEmbeddings), on macOS and iOS, loaded through `Registry.embeddings`: `TextEmbedder`
  (`text-embedder@1`, EmbeddingGemma 300M): `embed(_:role:_:)` for one text or a batch, as a `.query` or `.document`
  (`EmbeddingRole`), with the manifest's prompts, padding and truncation (`tokenizer.text`); `tokenize(_:role:)` then
  `embed(_: [TokenizedText])` splits the CPU and GPU halves.
- **Forge exporters** (`Forge/`): reproducible, pinned exports, each with a CPU reference and a GPU gate:
  - for the kit's drivers: SD-Turbo, FLUX.2 [klein], Krea 2 (vanilla and realism, with the adapter merged before
    export), Kokoro, MiniMax H3, Depth Anything 3 small, YOLOX-S, RF-DETR nano and seg-nano, CLIP ViT-B/32 and
    EmbeddingGemma 300M; `Forge/ios_manifest.py` derives a published export's iOS manifest;
  - **Forge tooling only** (no kit driver in 0.1.0, not in the catalog): Qwen3-VL 2B (`Forge/qwen3vl/`),
    GLiNER2.5-Decide (`Forge/gliner/`), ColModernVBERT (`Forge/colmodernvbert/`), Shieldstral 1.0 3B
    (`Forge/shieldstral/`) and AdcSR ×4 (`Forge/adcsr/`, with its OpenRAIL++-M deployer notice). See "Models" and
    "After 0.1.0".
- **Public-API freeze** (`scripts/check-api.sh`, in `scripts/ci.sh`): every module with public API (AetherCore,
  AetherRuntime, AetherHost, AetherText, AetherFoundationModels, AetherImage, AetherSpeech, AetherVideo, AetherVision,
  AetherEmbeddings) is compared with the committed `api/` baseline, enforced from 0.1.0: a breaking change, or a
  compatible one not recorded with `--update`, fails CI (docs/RELEASE.md).
- **Tooling:** `scripts/gpu-lease [--timeout S] [--quiet] -- <command>` runs a command while holding the cross-process
  GPU lease (for Forge checks and other GPU work outside the kit; `AETHER_GATES=1 scripts/ci.sh` runs its gate step
  under it). `scripts/ci.sh` also builds in release with warnings as errors, and `scripts/ci-ios.sh` (CI's iOS job;
  `AETHER_CI_IOS=1 scripts/ci.sh` locally) builds every library for iOS.
- **Device qualification** (`Tools/DeviceGate`, docs/DEVICE.md): SD-Turbo, Kokoro and the six vision and embedding
  models pass their gates on a physical iPhone.

### Models

| Catalog id | Platforms | Gate (against the upstream reference) |
| --- | --- | --- |
| `sd-turbo` | macOS (float32), iOS (mixed precision: fp32 text encoder, fp16 U-Net and VAE) | from the seed vs CPU Diffusers; also on an iPhone |
| `flux2-klein-4b` | macOS | per graph vs CPU Diffusers; image from the reference's rows SSIM 0.991 |
| `krea-2-turbo`, `krea-2-turbo-realism` | macOS | from the seed vs CPU Diffusers: SSIM 0.999 / 0.988 |
| `kokoro-82m` | macOS, iOS (512-frame cap) | vs unmodified upstream on CPU: frames exact, rel. L2 ≤ 0.032; also on an iPhone |
| MiniMax H3 (not in the catalog: a locally exported bundle) | macOS | per graph vs the original modules (≤ 0.0095 rel. L2); the driver's first steps bit-identical to the graph reference; phase peaks within the 18 GiB bar |
| `depth-anything-3-small` | macOS, iOS | vs CPU float32 upstream on the same tensor: rel. L2 ≤ 0.0011 (bar 0.02); end to end from Pillow-identical decodes ≤ 0.00074; also on an iPhone |
| `yolox-s` | macOS, iOS | the same detections on all six cases: IoU ≥ 0.99999, scores within 2e-6 (bar IoU 0.95, 0.01); also on an iPhone |
| `rf-detr-nano`, `rf-detr-seg-nano` | macOS, iOS | the same detections on all six cases per variant: IoU ≥ 0.99999, scores within 4.4e-6, mask IoU 1.0 (bar 0.95, 0.01, mask 0.95); also on an iPhone |
| `clip-vit-b32` | macOS, iOS | vs transformers' `CLIPModel` on CPU in float32: image cosine ≥ 0.9999983, text ≥ 0.9999993, tokenizer 17/17 id-exact, zero-shot argmax 7/7; also on an iPhone |
| `embeddinggemma-300m` | macOS, iOS | token ids exact (7/7), cosine ≥ 0.9999999 vs CPU float32 upstream (bar 0.999); also on an iPhone |
| the language models (Qwen3, Qwen3.5, Gemma 3/4, MiniCPM, LFM2.5, Granite, Nemotron, Mistral, …) | macOS; iOS for most (the catalog lists each entry's variants) | greedy output token-exact against a same-device reference |

The catalog's bundles are hosted under `aether-models` on Hugging Face; each carries its license and NOTICE. The Krea
realism repo is gated (mature), and the EmbeddingGemma repo is gated with automatic approval (Gemma terms; install
with a token). MiniMax H3's license grants no rights in the EU, UK, South Korea or USA, so its bundle is not hosted:
export it with `Forge/h3/` where the license allows and load it from disk. The licenses differ per model; the README's
table lists their terms.

**Forge-only exporters.** These export, check against their CPU reference and gate on the GPU in Forge, but 0.1.0 has
no driver to run them and no catalog entry:

| Exporter | Model | For the driver (after 0.1.0) | License |
| --- | --- | --- | --- |
| `Forge/qwen3vl/` | Qwen3-VL 2B Instruct (vision tower + static-inject decoder) | `vlm-static-inject@1` | Apache-2.0 |
| `Forge/gliner/` | GLiNER2.5-Decide (s256/s512 buckets) | `gliner-classifier@1` | Apache-2.0 |
| `Forge/colmodernvbert/` | ColModernVBERT (query and document towers) | `late-interaction-retriever@1` | MIT |
| `Forge/shieldstral/` | Shieldstral 1.0 3B (yes/no classifier) | `yes-no-classifier@1` | Apache-2.0 |
| `Forge/adcsr/` | AdcSR ×4 super-resolution (tiled) | `image-to-image-tiled@1` | CreativeML Open RAIL++-M (weights), Apache-2.0 (code); deployer notice |

### Carried over from 0.0.x (re-implemented, validated against 0.0.x's tests and fixtures)

- **Store:** staged SHA-256 installs and resume, reader leases, stage recovery, cross-process install locks, a
  free-space check, token and redirect safety, iOS background downloads.
- **Host** (AetherHost): the GPU lease (Atelier-compatible) and admission, model lifecycle (idle unload,
  memory-pressure release, iOS easing) and `ResourceCoordinator` reservations.
- **Text:** the sampler (matching Transformers' recorded processors), the structured-output constraint, the
  text-stream rules and the tokenizer oracle cases.
- **Generative recipes:** the seeded noise stream (bit-identical to 0.0.x), the schedule arithmetic, and the SD-Turbo,
  FLUX.2, Krea, Kokoro and MiniMax H3 host recipes.
- **Image input:** 0.0.x's `VisionRGBImage` decode (EXIF orientation, alpha) and its antialiased bicubic, as
  `ImageInput` and the `pillowBicubic` / `torchUint8Bicubic` filters.

### Known limitations

- FLUX.2, Krea and MiniMax H3 are macOS-only.
- Text-to-phoneme for Kokoro is the app's.
- The image, speech, video, vision and embedding pipelines don't take part in `ModelHost`'s idle and memory-pressure
  unload; an app unloads them itself (`unload()`).
- Generative outputs are not bit-identical across devices (fp16 arithmetic differs); gates compare against the
  reference on each device.
- One bundle per platform where precision differs (SD-Turbo on iOS). The catalog picks the device's variant; a
  manifest's `variant.platform` is not checked at load.
- **Decoder capacity** is sized at load from the model's load-time Metal delta (at least its files), but memory
  arrives with the first run (G0: about 3× the files held). Re-sizing after the canary needs the engine to lower its
  capacity limit after construction.
- **Kokoro** is admitted against the measurement for its frame cap's bucket; until a cap-bucket run (or `prewarm`)
  is measured, a smaller bucket's measurement stands in and under-counts.
- **The FoundationModels adapter** renders the prompt again for its context check.
- **Depth Anything 3** takes a 504 × 504 stretch (its reference's), not upstream's aspect-preserving cv2 resize: the
  depth matches the reference on the same input, but on non-square photos it isn't upstream's end-to-end result.
- **JPEG inputs:** ImageIO decodes JPEGs differently from Pillow's libjpeg (up to tens of levels), so detections and
  embeddings from a JPEG are close to, but not exactly, the Pillow-based references. The preprocessing is gated
  bit-exact through Pillow's decode, and end to end where both decoders give the same bytes (PNGs).

### After 0.1.0

Not in this release; roadmap in docs/M4.md and docs/BACKENDS.md:

- **VLMs:** the `vlm-static-inject@1` driver (Qwen3-VL first; its exporter is in Forge), then OCR (`vlm-embeds@1`).
- **The optional M4 drivers** for the Forge-only exporters: GLiNER (`gliner-classifier@1`), Shieldstral
  (`yes-no-classifier@1`), ColModernVBERT (`late-interaction-retriever@1`) and AdcSR (`image-to-image-tiled@1`), plus
  `CVPixelBuffer` input and `LiveVision`.
- **True DA3 parity:** upstream's cv2 preprocessing (long side 504, multiples of 14, aspect kept) and a non-square
  graph.
- **RF-DETR's split chain** (`backbone.features` through `source.from`).
- **Our own language-model exports:** Forge `decoder-lm` exporters for the catalog's language models, re-hosted under
  `aether-models` one at a time (today they are pinned public Core AI conversions).
- **MLX:** the B0 lab spike, then (if it is a go) `mlx-lm@1` in an `AetherMLX` sub-package (B2–B5).
- **Generative extras:** H3's FL2VA keyframes; FLUX.2's and Krea's reference images, and Krea's refine.
- **AetherDecide** (M5) and the one-call `Aether` ops (M6).

### Changes by milestone

- **Generative foundation (G0):**
  - the seeded noise stream (bit-identical to 0.0.x);
  - the Krea and FLUX.2 flow-matching schedule arithmetic;
  - `GeneratedImage` and `GeneratedAudio`;
  - `ResourceCoordinator` reservations;
  - new on top: typed `schedule`, `latent` and `residency` manifest blocks (MANIFEST.md §5), and `GraphResidency`
    with Metal-measured phase footprints.
- **SD-Turbo (G1),** the first generative port, in the new **`AetherImage`** product:
  - the `latent-diffusion@1` driver (`LatentDiffusionPipeline`): CLIP text encoder → U-Net steps on the host Euler
    epsilon update → VAE decoder, with measured residency planning, an optional shared `ResourceCoordinator` and GPU
    admission, cancellation between graph calls, and its own CLIP BPE tokenizer;
  - `epsilonEuler` schedules (`EpsilonEulerSchedule`, tables captured from the pinned Diffusers scheduler) and
    spatial latents in the manifest;
  - a reproducible Forge exporter (`Forge/sdturbo/`, float32), a CPU Diffusers reference and a GPU graph check. The
    gate runs the driver from the seed alone: RMSE 1.0e-5 (1 step) and 3.3e-5 (4 steps) against Diffusers.
  - SD-Turbo is under the Stability AI Community License (commercial use only under USD 1M revenue, with
    registration; "Powered by Stability AI" attribution). The exported bundle carries the license and NOTICE line.
- **FLUX.2 [klein] 4B (G2)** in `AetherImage`:
  - the `flux2-klein@1` driver (`Flux2KleinPipeline`): the bundle's Qwen3 chat template, padded to 512 rows → text
    encoder → three denoiser segments chained by their carries, per step, on the host Euler update with the empirical
    shift → VAE decoder; macOS only in 0.1.0 (`unsupportedDevice` on iOS before anything loads);
  - the typed `flux2` manifest block (MANIFEST.md §5.7, now normative) and optional graph roles in driver contracts
    (the reference-image VAE encoder);
  - `ImagePipelineOptions` and `ImageRequest` shared by the image pipelines, with a `GPUMemoryProbe` (tests pass a
    fixed one); `TokenizerAdapter` can load without stop markers (`forGeneration: false`) for drivers that only
    encode prompts; `PromptRenderers.chatTemplate` reads a bundle's verified template;
  - a reproducible Forge exporter (`Forge/flux2/`): int8 per-channel weights on the text encoder and denoisers, both
    VAE graphs; its GPU gate against CPU Diffusers passes 31/31;
  - the Swift gate against CPU Diffusers from the seed: prompt ids exact, text real-row cosine ≥ 0.99921, the image
    from the reference's text rows SSIM 0.991 / PSNR 34.0 dB; the whole pipeline is recorded at SSIM 0.908 (0.0.x's
    bars; padding rows condition the denoiser, so the full path moves under any precision change).
- **Krea 2 Turbo, vanilla and realism (G3)** in `AetherImage`:
  - the `krea2@1` driver (`Krea2Pipeline`): the fixed Krea prompt, unpadded → text encoder (12 tapped layers, the
    34-row prefix dropped) → four denoiser segments chained by their carries, per step, on the host Euler update with
    the exponential shift → VAE decoder; macOS only in 0.1.0;
  - **`ContentFilter`**, required by the Krea 2 Community License (§4.2): `Krea2Driver.load` gives a `Krea2Model`, and
    a pipeline is only made with the app's filter (no default). It reviews the prompt before any work and the image
    before it is returned; a refusal is the new `AetherError.GenerationFailure.contentRefused(stage:reason:)`;
  - the typed `krea2` manifest block (MANIFEST.md §5.5–§5.6, now normative); a merged adapter's `scale` may be a
    number or a list;
  - the exporter writes the installed-revision layout (`.aether/aether.json`);
  - the Swift gate per variant against CPU Diffusers from the seed: rendered ids exact, text row cosine 0.999999, the
    whole pipeline SSIM 0.9989 / PSNR 49.9 dB (vanilla) and 0.988 / 39.6 dB (realism), repeats bit-identical;
  - the denoiser segments and VAE specialize without `expectFrequentReshapes` (with it their carries are non-finite);
  - image pipelines default to `MemoryBudget.imageGeneration`: three quarters of RAM on macOS (Krea plans about 34 GiB
    a generation), `platformDefault` on iOS.
- **H3 runtime prerequisites (G4 step 1)** (`AetherRuntime/Chain/`): `GraphChain` binds each call's output as the
  next call's input on the GPU (two slots, one stream, waits at the end or at sync points; byte-identical to the
  unchained path), `WeightBanks` streams per-block weights from bundle files into two banks with the sync rule
  enforced, `ShapeProfile` pins the shapes a measured footprint holds for, and `SerialGate` queues busy callers.
- **H3 exporter (G4 step 2a)** (`Forge/h3/`): every graph the 0.0.x prototype qualified, with the transformer block,
  the Qwen3-VL decoder layer, the text refiner and the vision tower taking their weights as inputs from per-block
  bundle files (MANIFEST.md §5.8, now normative, decoded and validated as `Manifest.GraphWeights`); the per-graph
  oracle gate `check_h3.py`; and a GPU gate running the export's own block graph through `GraphChain` and
  `WeightBanks` (4 blocks × 4096 rows: output within 0.0051 relative L2 of the CPU, chained bytes equal to the
  unchained path's). The real-weight export (94 GB, run outside the licence's Excluded Territories per the owner)
  passes `check_h3.py` at 960×544×124: every graph within 0.0095 relative L2 of the original modules (block 49 at
  0.0067). It is not publicly hosted and not in the catalog.
- **MiniMax H3 (G4)** in the new **`AetherVideo`** product: `minimax-h3@1` (`MiniMaxH3Pipeline`), text to 24 fps video
  with 32 kHz stereo audio at the qualified 960×544×124 profile, macOS only. The conditioner and the 50-block
  transformer chain on the GPU with their weights streamed from the bundle (`GraphChain`, `WeightBanks`); the host
  recipe is Diffusers' layout, row timesteps and rotary, bit-identical to the graph reference for the first two steps;
  a clip and its repeat bit-identical; phase peaks 4.2 / 9.7 / 1.4 GiB within the 18 GiB bar. The typed `h3` block
  (MANIFEST.md §5.10 normative); `TensorBuffer.readBytes`/`writeBytes`/`copyBytes` and
  `WeightBanks.load(block:into:)` for bf16 tensors between host and Metal arenas. The exporter's manifest fixes:
  `video.noise.order` is `sourceVideoThenAudio` (0.0.x's draw order), the pack's text input is named `text`, and no
  graph takes the reshape hint. FL2VA keyframes are deferred; the bundle isn't publicly hosted (license).
- **Kokoro-82M speech (G5)**, in the new **`AetherSpeech`** product:
  - the `kokoro@1` driver (`KokoroSpeechSession`): phonemes (`KokoroPhonemes`, Unicode scalars, unknown symbols
    refused) → durations → host rounding and alignment → the bucketed decoder with seeded harmonic noise →
    `GeneratedAudio`; multi-segment requests, frame caps per platform, prewarm, measured admission, cancellation;
  - text through an app-supplied `SpeechPhonemizer` (no G2P ships: misaki falls back to GPL espeak-ng);
  - the typed `kokoro` block (MANIFEST.md §5.9, normative) and a reproducible Forge exporter (`Forge/kokoro/`, float32,
    54 voices). The Swift gate against unmodified upstream on the CPU: frames exact, rel. L2 0.0076–0.032 (bars
    min(0.05, 4× the fp32-vs-fp64 floor)), log-mel ≤ 0.015, repeats bit-identical.
  - Both graphs run on the GPU: Swift's Core AI runtime traps loading the durations graph for the CPU on macOS 27.2.
- **Generative catalog:** `sd-turbo` (macOS and iOS) and `flux2-klein-4b` (macOS), from
  `aether-models/aether-kit-sd-turbo` and `aether-models/aether-kit-flux2-klein-4b` at pinned revisions, every file's
  SHA-256 recorded; `kokoro-82m` (macOS and iOS) from `aether-models/aether-kit-kokoro-82m`; `sd-turbo` on iOS takes
  the mixed-precision export from `aether-models/aether-kit-sd-turbo-ios`; `krea-2-turbo` and `krea-2-turbo-realism`
  (macOS) from `aether-models/krea-2-turbo-aether-kit` and the gated `aether-models/krea-2-turbo-realism-aether-kit`;
  catalog entries carry `mature` (the realism merge), and `scripts/gen-catalog` sends the Hugging Face token for gated
  repos.
- **On-device qualification** (`docs/DEVICE.md`, `Tools/DeviceGate`): SD-Turbo and Kokoro pass their gates on a
  physical iPhone (iPhone Duo, `h19p`, iOS 27.2). SD-Turbo's iOS bundle is mixed precision (text encoder fp32, U-Net and
  VAE fp16; the Forge exporter gained per-graph `--precision` options): 4 steps RMSE 0.012 on device (bar 0.03), 1.7 GiB
  peak. Kokoro runs at its 512-frame iOS cap (longer utterances refused before decoding).
- **The `LanguageEngine` seam (B1, docs/BACKENDS.md):** for code that tracked `main` before it, the migration:
  `generator.engine.description.maxCapacity` → `generator.engine.maxCapacity` (likewise `vocab`, `hasRecurrentState`);
  `DecoderEngine.snapshot()` returns an `EngineSnapshot` and `restore(_:)` takes one (`DecoderEngine.Snapshot` is no
  longer public; a snapshot of another engine type is refused with `unsupportedOperation`); `ChatSession.load`,
  `ChatSession.generator(bundle:…)` and `AetherLanguageModel.load` keep their `DecoderEngine.Options` parameter. No
  behaviour change.
- **The GPU lock and priorities:** `GPUAdmission.shared` by default everywhere, `GPUPriority` through `GPUJob`, and
  `PriorityInferenceQueue` replacing the fair queue (see "New").
- **Vision foundation (M4a):** `ImageInput`, `ImagePreprocessor` and `PreparedImage` (above), with known answers from
  Pillow and torch (`Forge/vision/fixtures_preprocess.py`); typed `postprocess` (`depth`, `denseNms`, `detrSigmoid`,
  `embedding`, `gliner`, `yesNo`, `maxSim`, `superRes`; an enum of typed variants) and `labels` (`{set: "coco-91"}` or
  `{file}`) blocks, decoded and validated (MANIFEST.md §2.8); `Manifest.Preprocess.image` is
  `Manifest.ImagePreprocess`; `StatelessPipeline` (AetherHost); `AetherError.invalidInput` for an image that doesn't
  decode or lay out; `GraphResidency.validating(_:manifest:contract:)` replaces the image and speech drivers' copies.
- **Depth (M4b):** AetherVision's first driver, `depth-estimator@1` (`DriverContract.depthEstimator`), for Depth
  Anything 3 small from our Forge export (`Forge/depth/`): `DepthEstimator`, `DepthMap` and the `depth` postprocess
  (`resizeBack` resamples bilinearly through the geometry, never reading letterbox padding; polarity `largerIsFarther`
  is depth, `largerIsNearer` disparity). The bundle stretches with `pillowBicubic`, its reference's resize. Gate
  `DepthEstimatorGateTests`: rel L2 0.0002–0.0011 against the CPU float32 upstream reference (bar 0.02); Pillow's
  decode through `preprocess.image` gives the reference tensor bit for bit, and the SOH frames end to end, resized
  back, are gated at 0.02 (0.00074 and 0.00041). Catalog: `depth-anything-3-small`,
  `aether-models/aether-kit-depth-anything-3-small` at `4c1fae82`, Apache-2.0.
- **Text embedding (M4c):** AetherEmbeddings' first driver, `text-embedder@1` (`DriverContract.textEmbedder`), for
  EmbeddingGemma 300M from our Forge export (`Forge/embeddinggemma/`): `TextEmbedder`, `Embedding`, and
  `tokenizer.text` (MANIFEST.md §2.4) as the typed `Manifest.Tokenizer.Text` (`padId`, `padSide`, `padTo`,
  `truncation`, `prompts`, `maskRule`): the role's prompt plus the text, stripped, encoded with the tokenizer's special
  tokens, truncated keeping them, right-padded with a mask of real ids; the `embedding` postprocess (pooling in the
  graph; `normalized: host` L2-normalizes on the CPU). AetherEmbeddings depends on AetherText (its tokenizer adapter),
  as AetherImage and AetherVideo do. Gate `TextEmbedderGateTests`: token ids and masks exact on 7 cases (one
  truncated), cosine ≥ 0.9999999 against the CPU float32 upstream reference (bar 0.999), every query's best document
  as the reference's. Catalog: `embeddinggemma-300m`, `aether-models/aether-kit-embeddinggemma-300m` at `d5016965`,
  license `gemma`; the repo is gated with automatic approval, so installing needs a Hugging Face token.
- **CLIP (M4d):** `clip-joint@1` (`DriverContract.clipJoint`) for OpenAI CLIP ViT-B/32 from our Forge export
  (`Forge/clip/`): `ImageTextEncoder`, with `Embedding` (gaining `dot`, `norm`, `normalized`) and `LabelScore` in
  AetherRuntime so AetherVision and AetherEmbeddings share both, and `CLIPTokenizer` moved there from AetherImage
  (AetherVision must not depend on AetherImage). Its added tokens and pad come from the tokenizer's files instead of a
  hard-coded `!` → 0 (SD 2.x's still pads with `!`, 0; OpenAI CLIP's encodes `hello!` as 3306, 256);
  `init(directory:length:pad:)` takes `pad: Int32?`. Graph buckets on axis `batch` (`Manifest.Graph.bucket(_:)`,
  `Buckets.values`/`smallestFitting(_:)`, `GraphResidency.graph(_:bucket:)`); manifest fields
  `preprocess.image.resize.shortestSide`, `postprocess.embedding.dimension` and `logitScale`,
  `tokenizer.text.unusedBatchRows` and the mask rules `nonPad`, `throughFirstEos` and `none` beside `realTokens`. Gate
  `ImageTextEncoderGateTests` against transformers' `CLIPModel` in float32 on the CPU. Catalog: `clip-vit-b32`,
  `aether-models/aether-kit-clip-vit-b32`, MIT.
- **Dense detection (M4e):** `detector-dense@1` (`DriverContract.detectorDense`) for YOLOX-S from our Forge export
  (`Forge/yolox/`): `ObjectDetector` and the shared `Detection`, `DetectionRequest` and `DetectionLabels`; the
  `denseNms` postprocess (objectness × best class, threshold, greedy per-class or class-agnostic NMS, the top
  `maxDetections`, exactly upstream YOLOX's `postprocess`; boxes mapped back through the letterbox geometry).
  `letterbox` sizes are YOLOX's `int(side · min(H / h, W / w))` in Double (the 2443 × 424 demo strip letterboxes to
  639 × 111, as upstream does); `padValue` also takes a bare number. The bundle letterboxes with `pillowBilinear`. Gate
  `ObjectDetectorDenseGateTests`: the host NMS reproduces the reference's detections exactly from its preds; on the
  GPU, the same detections on all six cases (IoU ≥ 0.99999, scores within 2e-6; bar IoU 0.95, 0.01); end to end from
  `ImageInput` on the PNG cases at the same bars (IoU 1.0, scores within 2e-6). Catalog: `yolox-s`,
  `aether-models/aether-kit-yolox-s` at `e57fcca8`, Apache-2.0.
- **DETR detection and instance masks (M4f):** `detector-detr@1` (`DriverContract.detectorDetr`) for RF-DETR nano
  and seg-nano from our Forge export (`Forge/rfdetr/`), as a second head of `ObjectDetector`: the `detrSigmoid`
  postprocess (sigmoid scores, the best `maxDetections` labelled (query, class) pairs strictly above the threshold, ties
  by flat index, no NMS, exactly upstream RF-DETR's `PostProcess`; a typed `selection`, `topKPairs` by default; a
  `masks` block exactly when the graph binds `masks`), with each detection's query plane resampled bilinearly to the
  source and thresholded into a compact `DetectionMask` (bounds and one bit per pixel; `foreground`, `alpha()`, `area`,
  `intersectionOverUnion(_:)`). The bundles stretch with `torchBilinear`. Gate `ObjectDetectorDetrGateTests` (both
  variants): the head reproduces upstream's detections from the reference's raw outputs; on the GPU, the same
  detections on all six cases per variant (IoU ≥ 0.99999, scores within 4.4e-6, mask IoU 1.0; bar IoU 0.95, 0.01, mask
  0.95). Catalog: `rf-detr-nano` and `rf-detr-seg-nano`, `aether-models/aether-kit-rf-detr-nano` and `-seg-nano` at
  `49e797b1` and `b7408d29`, Apache-2.0.
- **Parity resize filters:** `pillowBilinear` (Pillow's `Image.resize(BILINEAR)`, bit-exact on 8-bit output) and
  `torchBilinear` (torch's float32 `interpolate(bilinear, antialias=False)`, bit-exact in float32; `stretch` with
  `NCHW`/`NVCHW` only). The DA3, YOLOX-S and RF-DETR bundles were re-exported to name their reference's filter (graphs
  unchanged) and re-pinned; each gate checks that Pillow's decoded pixels (`decoded.png`) through `preprocess.image`
  give the reference tensor bit for bit.
- **iOS variants for the M4 models:** `depth-anything-3-small`, `embeddinggemma-300m`, `clip-vit-b32`, `yolox-s`,
  `rf-detr-nano` and `rf-detr-seg-nano` resolve on iOS with the same drivers. They passed the Mac gate bars on an
  iPhone Duo (`iPhone19,4`, `h19p`; docs/DEVICE.md). Each `ios` variant is the macOS export's files unchanged (JIT
  `.aimodel` packages, nothing per architecture) plus a manifest with `variant.platform: ios`, at `.aether/aether.json`
  on the repo's `ios` branch, which the variant's main asset pins: DA3 `43390fd4`, EmbeddingGemma `462d7f90`, CLIP
  `be0c479c`, YOLOX-S `1ff82066`, RF-DETR nano `383f4c4e`, seg-nano `1c2aba91`. `Forge/ios_manifest.py` derives the
  manifest from the published export. Covered by `CatalogTests` and the hermetic iOS load tests
  (`VisionIOSVariantTests`, `TextEmbedderIOSVariantTests`).
- **Forge-only exporters (M4g, M4i–M4l groundwork):** Qwen3-VL 2B, GLiNER2.5-Decide, ColModernVBERT, Shieldstral 1.0
  3B and AdcSR ×4, each with its pinned sources, CPU reference and GPU gate; their drivers come after 0.1.0.
- **First pre-release review fixes:**
  - `ResidentAdmission` (AetherHost) keeps a pipeline's resident graphs reserved on a shared coordinator and releases
    them on refusal; measured footprints are used for manifests without residency (Kokoro) and after late releases;
    canvases need `maxImageTokens`; drivers load model values with settable options; `KokoroVoice.Language` is open;
    `GeneratedAudio.sampleCount` (was `frameCount`).
  - Store references are validated and contained before any file operation (`AetherError.invalidReference`); an
    install is reused only for the same installation; tokenizer paths are contained and stop ids bounded; released
    bindings no longer validate; structured replies must complete their schema; exact integer schema bounds, and
    constraints beside `$ref`/`anyOf` refused; ModelHost leaks no pin on a type mismatch and cancelled callers load
    nothing; the GPU-admission timeout race; cancellation between prefill chunks; canary off means depth one; a top-k
    crash at tiny temperatures; cumulative resident footprints keyed by revision and device; float32 logits reads 377
    → 6 µs; bounded constraint cache; download backpressure; the device gate script fails on failed checks; `Aether`
    re-exports `AetherSpeech`.
- **Second pre-release review fixes:**
  - **Store, host and validation:** download flow control suspends and resumes the data task under the bookkeeping's
    lock (no stalled download); `ModelRef` validates file sizes and hashes and totals without trapping;
    `ImageInput.maximumPixels` (default 64 Mi pixels) refuses oversized images before decoding; `FlowMatchSchedule`
    refuses a non-normal shift; a cancelled `ModelHost` caller stops waiting at once and an unwanted load is dropped;
    `MemoryPressureMonitor` counts a repeated warning; footprint-ledger keys include the export's manifest digest (H3's
    seeded measurements apply only to the qualified export); `TensorBuffer.copyBytes` within one arena goes through
    the arena.
  - **Memory and pipelines:** per-phase residency frees each phase's graphs at its end (SD-Turbo, FLUX.2, Krea); a
    cancellation during the last graph call is honoured; `ResidentAdmission.finish` releases the residency when the
    measured bytes can't stay reserved.
  - **Structured output:** optional properties are omitted rather than allowed to be `null`, and constraints the
    grammar can't hold (a required name with no property, a `const` outside its `enum`, a keyword on the wrong type)
    are refused at compile time.
  - **Decoder and chat:** KV sizing covers the strategy's peak (growth copies, hybrid snapshots, every logits buffer;
    `Options.reservedSnapshots`, `Generator.maxSnapshots`), allocating upfront when growing on demand would fit fewer
    tokens (`KVSizing.initialAllocation(capacity:budget:)`); an explicit capacity limits a static sequence axis; one
    invalid-logit policy for every host path (`Logits.argmax` throws `invalidLogits` on NaN or an all `-inf` row); GPU
    completions report failure; a reply running across `ChatSession.clearHistory()` doesn't put its turn back.
  - **Reader leases in normal loading:** a bundle from `ModelStore` remembers its store and every pipeline built on
    `ResidentAdmission` (and `DecoderEngine`) holds its reader lease from creation until `unload()` or deinit; the next
    request after `unload()` takes it again (refusing with `inUse` or `unknownModel` before loading).
    `InstalledBundle` equality ignores the store. `ResidentAdmission.init` and `PipelineOptions.admission` take
    `bundle:` and throw; `StatelessPipeline.init(manifest:…)` takes `bundle:`.
  - **Per-phase overlap is enforced:** a `ReleaseLog` (one per `ResidentAdmission`) records each release, and a
    per-phase phase waits until no more than the plan's overlap (`ResidencyPlan.overlap`) was released within the
    window (6 s), so short back-to-back phases (SD-Turbo's) can't overlap more memory than planned.
    `GraphResidency.beginPhase` is `async throws`; `GraphResidency.init` takes `releases:`, and
    `ResidentAdmission.Settings` takes `releaseWindow:` and `releaseClock:`.
  - **Diffusion host steps reuse their buffers:** SD-Turbo writes `x / inputScale` straight into the U-Net's input,
    and SD-Turbo, FLUX.2 and Krea apply the Euler update in one validating pass into a reused scratch array
    (`EpsilonEulerSchedule.inputScale(step:)`, `advance(step:latents:epsilon:into:)` /
    `advance(step:latents:epsilon:scratch:)`, `velocity:` on `FlowMatchSchedule`). Images are bit-identical; host work
    per step (release build, `HostStepBenchmarkTests`): SD-Turbo 512² 822 → 76 µs, FLUX.2/Krea 1024² 2.34 →
    2.02 ms.
  - **Resident footprints no longer accumulate a phantom:** a phase's held bytes and peak are capped by the level
    above where the process stood before any graph loaded, less the other phases' held bytes (Depth Anything 3's gate:
    1137 / 1122 MiB peak / held → 374 / 359 MiB).
  - **One serialization primitive:** `SerialGate` is `Sendable`, cancellation-aware and optionally bounded, and every
    request queue uses it instead of its own busy flags. `withTurn(_:)` throws (cancellation, or
    `AetherError.AdmissionFailure.queueFull(limit:)` past `SerialGate(limit:)`); `withTurnIgnoringCancellation(_:)` is
    what `unload()` uses. GPU priority stays in `GPUAdmission`: pipelines take the GPU first, then their own turn.
  - **CI:** a release build with warnings as errors in `scripts/ci.sh`, and the iOS compile check (`scripts/ci-ios.sh`).
