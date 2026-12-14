# Ops cookbook

Recipes for the one-call path: import `Aether` and call models by catalog id, with `ModelHost` managing memory. This is
DESIGN.md §10 in practice; each recipe names the lower-level API it wraps, for when you need more control.

Every op does the same four things:

1. **Resolve** the catalog id for the device (`ModelRef.resolve`). A model with no variant here throws
   `unsupportedDevice`.
2. **Check the family** before anything downloads. `Aether.generateImage(model: "kokoro-82m")` throws a `driver`
   `manifestMismatch`, and a driver this build doesn't link throws `unsupported(driver:)`.
3. **Install** into the store if needed (`ModelHost.prepare`): pinned revision, per-file SHA-256, resumable.
4. **Load and run** through the host (`Registry.withModel`). The model is pinned while the request runs and kept
   afterwards.

Each op takes `store:` (default `ModelStore.shared`, at `ModelStore.defaultRoot()`), `host:` (default
`ModelHost.shared`), `device:` (default `.current`) and `progress:` for the download.

```swift
import Aether
```

## Chat

```swift
let chat = try await ChatSession(catalog: "qwen3-0.6b",
                                 configuration: .init(systemPrompt: "Answer briefly.",
                                                      parameters: GenerationParameters(maxTokens: 256)))
for try await event in await chat.respond(to: "Name three rivers in Japan.") {
    switch event {
    case .text(let text): print(text, terminator: "")
    case .thinking(let text): log(text)              // with parameters.thinking = true, on models that reason
    case .toolCall(let call): handle(call)
    case .finished(let summary): print("\n\(summary.tokens.count) tokens")
    }
}
let followUp = await chat.respond(to: "Which is the longest?")   // reuses the first turn's prefix
```

- **Each turn is a host request.** When the host unloads the model (idle, pressure, eviction), the decoder drops its
  graphs. The next turn loads them again and keeps the KV state, so prefix reuse survives.
- **Sessions on the same model share the host's engine** while it is resident. Turns of one session run in order.
- **Structured output:** `try await chat.respond(to: "…", generating: MyType.self)` for a `StructuredOutput`, or
  `respond(to:generating:schema:)` for any `Decodable`.
- **Images** go to a vision-language bundle (`vlm-static-inject@1`, a local Qwen3-VL export):
  `chat.respond(to: "What is this?", images: [ChatImage(…)])`.
- **Lower level:** `ChatSession.load(bundle:manifest:device:)` builds a session the host doesn't manage.

## Images

```swift
let image = try await Aether.generateImage(ImageRequest(prompt: "a lighthouse at dusk", seed: 7, steps: 4))
let png = try image.pngData()                       // or image.cgImage()

// FLUX.2 [klein] (macOS): requests need a width and height.
let flux = try await Aether.generateImage(ImageRequest(prompt: "a fox", width: 1024, height: 1024),
                                          model: "flux2-klein-4b")

// Krea 2 (macOS) generates only with your ContentFilter; what it allows is your responsibility.
let krea = try await Aether.generateImage(ImageRequest(prompt: "a birch forest"), model: "krea-2-turbo",
                                          filter: MyFilter())
```

Lower level: `Registry.image.withModel(bundle, as: LatentDiffusionDriver.self) { try await $0.generate(request) }`
keeps the host but gives you the pipeline: for progress, reusable conditioning, references and refine.

## Speech

```swift
struct MyPhonemizer: SpeechPhonemizer {
    func phonemize(_ text: String, language: KokoroVoice.Language) async throws -> [String] { /* your G2P */ [] }
}
let segments = try await Aether.speak("Hello there. How are you?", phonemizer: MyPhonemizer(),
                                      SpeechRequest(voice: .afHeart))
let wav = try GeneratedAudio.concatenating(segments.map(\.audio)).wavData()
```

Each string the phonemizer returns is one segment, synthesized in order.

## Speech recognition

```swift
// Parakeet TDT 0.6B v3 (macOS and iOS): 25 European languages, punctuation and capitals, word times.
let transcript = try await Aether.transcribe(AudioInput(contentsOf: URL(filePath: "/path/to/interview.m4a")))
for word in transcript.words { print(String(format: "%6.2f", word.start), word.text) }

// Samples you already have (any rate, mono or channels): resampled to 16 kHz and mixed down.
let fromMic = try await Aether.transcribe(AudioInput(mono: samples, sampleRate: 48_000))
```

Audio longer than 40.96 s runs in windows that overlap by 8 s; each keeps the words that start in its middle, so a
word is never cut. For results as they come, use the transcriber's stream:
`Registry.speech.withModel(bundle, as: TDTTranscriberDriver.self) { for try await segment in $0.transcribe(audio) { … } }`.
`AudioInput.maximumDuration` (an hour by default) bounds what is decoded.

## Embeddings and search

```swift
// EmbeddingGemma is a gated repo: accept the Gemma terms on Hugging Face, then use a store with your token.
let store = ModelStore(root: try ModelStore.defaultRoot(), headers: ModelStore.huggingFaceAuthorization(token: token))
let query = try await Aether.embed(["Which planet is the Red Planet?"], role: .query, store: store)[0]
let documents = try await Aether.embed(["Mars is often called the Red Planet.", "Bread goes stale."],
                                       role: .document, store: store)
let best = documents.indices.max { query.similarity(documents[$0]) < query.similarity(documents[$1]) }
```

Queries and documents use their own prompts, so embed each with its role.

## Detection

```swift
let photo = ImageInput(contentsOf: URL(filePath: "/path/to/photo.jpg"))
let objects = try await Aether.detect(photo, DetectionRequest(scoreThreshold: 0.4))             // RF-DETR nano
let masked = try await Aether.detect(photo, model: "rf-detr-seg-nano")                          // with masks
let alpha = masked.first?.mask?.alpha()
```

`yolox-s` works too. Depth, CLIP and video have no one-call op yet. Load them with `Registry.vision.withModel` (or
`Registry.video.withModel` for a local H3 export) to keep host management.

## A settings screen: capability and prefetch

```swift
switch try await Aether.capability(of: "flux2-klein-4b") {
case .ready: showReady()
case .needsDownload(let bytes): offerDownload(bytes)              // what an interrupted download staged isn't counted
case .insufficientStorage(let needed, let available): showDiskFull(needed, available)
case .unsupportedDevice: hide()                                   // no variant for this device (FLUX.2 on iOS)
case .unsupportedDriver(let driver): hide()                       // its module isn't linked
}

try await Aether.prepare("flux2-klein-4b") { progress in
    updateBar(progress.completedBytes, of: progress.totalBytes)
}
```

`capability(of:)` reads no model bytes and downloads nothing. `prepare` installs only: the first request loads the
model. Concurrent prepares and ops on one model share one download.

## Memory

The host measures each model while it first runs. The measure is the larger of Metal's allocated size and
`phys_footprint`, because a load alone allocates almost nothing. The host evicts idle models, least recently used
first, to keep what is resident under its budget: half of RAM on the Mac, and on iOS what the process may still
allocate less 512 MB.

```swift
for model in await ModelHost.shared.residents() {
    print(model.ref.catalogID, model.state, model.measuredBytes ?? model.chargedBytes, model.isPinned)
}
await ModelHost.shared.unload(ref)                 // now if idle, else when its last request ends

// A host of your own: another budget, policy or pressure monitor. Pass it to every op as host:.
let host = ModelHost(policy: ModelLifecyclePolicy(idleUnloadAfter: .seconds(120)),
                     residency: .init(budget: MemoryBudget(.fractionOfRAM(0.6))))
let states = await host.lifecycleStates(of: ref)   // .unloaded(reason), .loading, .loaded, .running
```

- **A model in use is never unloaded.** Eviction, idle unload and pressure release wait for its requests to end.
- **`.manual` opts a model out.** It isn't released under pressure or evicted; pass it as `policy:` to the low-level
  entry points.
- **The budget isn't a hard gate.** When pinned models alone exceed it, a load still goes ahead, and each pipeline's own
  admission refuses what doesn't fit (`AetherError.capacity`). Under critical memory pressure, new loads throw
  `AetherError.memoryPressure`.
- **An evicted model reports `.unloaded(.memoryPressure)`.**
- **Measurements are process-wide.** What else the app allocates during a model's first run counts towards it, which
  errs towards evicting.

## Local bundles and other hosts

A bundle on disk (a Forge export, MiniMax H3) has no catalog id. Load it through the host with its registry:

```swift
let h3 = try InstalledBundle.local(url: URL(filePath: "/path/to/minimax-h3/bundle"))
let clip = try await Registry.video.withModel(h3, as: MiniMaxH3Driver.self) {
    try await $0.generate(VideoRequest(prompt: "waves on a pebble beach at dawn", seed: 3))
}
```

`Registry.withModel(_:as:make:_:)` builds the hosted object yourself (Krea 2's `pipeline(filter:)`).
`ModelHost.withModel(_:policy:load:_:)` hosts anything `Sendable`, keyed by a `ModelRef`. Conform the object to
`HostedModel` so a release frees its native resources even if you kept a reference.

## Errors

Everything throws `AetherError`:

| Case | When |
|---|---|
| `unknownModel(id:)` | The catalog has no such id. |
| `unsupportedDevice` | No variant for this device. |
| `manifestMismatch(field: "driver", …)` | The model belongs to another op's family. |
| `unsupported(driver:)` | Its driver isn't linked. |
| `capacity(what: "disk space", …)` | The volume is too small for the download. |
| `memoryPressure` | A load was refused under critical pressure. |
| `download(…)` / `integrity(file:)` | The download itself failed. |
