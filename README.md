# Aether-Kit

On-device models for Apple silicon, built directly on Apple's Core AI framework. Requires macOS 27 / iOS 27, Xcode 27.2
and Swift 6.4.

**Status: 0.3.0, released 2026-12-04** ([CHANGELOG](CHANGELOG.md)); 0.1.0 was released
2026-11-07. This is a from-scratch re-architecture of
AetherKit 0.0.x, which lives on at the `0.0.7` tag and the `legacy/0.0.x` branch (see
[Migrating from 0.0.x](#migrating-from-00x)). Start with
[`docs/DESIGN.md`](docs/DESIGN.md) (the architecture) and [`docs/MANIFEST.md`](docs/MANIFEST.md) (the model bundle contract).
[`docs/INTEGRATION.md`](docs/INTEGRATION.md) records what was carried over from 0.0.x.

## What's here

| Module | What it provides |
| --- | --- |
| `AetherCore` | Model identity and the pinned catalog, with per-file SHA-256 and no runtime catalog fetch. Also the model store: atomic staged installs, resume, joined downloads, reader leases, stage recovery and iOS background downloads. And the `aether.json` manifest schema with the zoo-bundle adapter and its override table. No Core AI dependency. |
| `AetherRuntime` | Core AI graphs with manifest-driven specialization, a tensor arena, bindings and snapshot/restore state, plus a driver registry. `DecoderEngine` runs causal LMs with memory-sized KV charged against the model's measured (or kit-qualified) memory, the manifest's prefill schedule (in calls of at most 32 tokens on reshaping Core AI graphs, with a reload budget for what Core AI retains), O(1) rewind or hybrid snapshots, and token-exact pipelined greedy decode guarded by a canary before its first use. The `vlm-static-inject@1` driver loads a decoder and a grid-static vision tower into one `DecoderEngine` (an `ImageConditionedEngine`) for vision-language models, Qwen3-VL first. |
| `AetherText` | Tokenizer adapter (template-owned BOS, pinned sources), the Generator (prefix reuse, stop and tag parsing, a seeded sampler, JSON-schema structured output, Hermes tool calls) and `ChatSession`, whose user turns can carry images on a `vlm-static-inject@1` bundle (`ChatMessage.user(_:images:)`, `respond(to:images:)`). |
| `AetherFoundationModels` | `AetherLanguageModel`: any supported catalog model behind Apple's `LanguageModelSession`, with guided generation (`@Generable`) and tool calling. |
| `AetherHost` | The shared GPU lease (wire-compatible with Atelier's lock), GPU admission (enforced by default, with per-job priorities), `ResourceCoordinator` (an explicitly shared memory budget), the generative pipelines' `PipelineOptions`, and `ModelHost`: every family's models loaded through it (`Registry.withModel`), with idle unload, memory-pressure release, measured residency and LRU eviction under a budget. |
| `AetherImage` | Image generation from a seed, with measured residency planning: `LatentDiffusionPipeline` runs SD-Turbo (`latent-diffusion@1`), `Flux2KleinPipeline` runs FLUX.2 [klein] 4B (`flux2-klein@1`, macOS only), `Krea2Pipeline` runs Krea 2 Turbo, vanilla and realism (`krea2@1`, macOS only), with progress and metrics, CPU prompt preparation, reusable conditioning, reference images, refine and residency control. SD-Turbo is under the Stability AI Community License; check its terms before shipping it. FLUX.2 [klein] is Apache-2.0. Krea 2 is under the Krea 2 Community License, which requires a content filter: a Krea pipeline is only built with your `ContentFilter`, and what it allows is your responsibility. |
| `AetherSpeech` | Speech from phonemes: `KokoroSpeechSession` runs Kokoro-82M (`kokoro@1`, 54 voices, 24 kHz), on macOS and iOS. Text-to-phoneme is the app's (`SpeechPhonemizer`): no GPL G2P ships. Apache-2.0. Speech recognition: `Transcriber` runs Parakeet TDT 0.6B v3 (`tdt-transcriber@1`, 25 European languages with punctuation, word timestamps, any length in overlapping 40.96 s windows) from an `AudioInput` (samples or an audio file, resampled to 16 kHz), on macOS. |
| `AetherVideo` | Video with audio: `MiniMaxH3Pipeline` runs MiniMax H3 (`minimax-h3@1`, 5 s and 10 s clips from 704×704 to 1280×704 at 24 fps with 32 kHz stereo audio, each profile admitted under its measured memory envelope), from text or anchored to a first frame, a last frame or both (FL2VA keyframes), macOS only. MiniMax H3 Community License: its territory excludes the EU, UK, South Korea and USA, and the bundle is not publicly hosted: it runs from a bundle you export yourself (`Forge/h3/`). |
| `AetherVision` | Vision models on static graphs (M4): `DepthEstimator` runs Depth Anything 3 small (`depth-estimator@1`, relative depth and confidence, resized back to the source image); `ObjectDetector` runs YOLOX-S (`detector-dense@1`, the 80 COCO classes, boxes in the source image) and RF-DETR nano and seg-nano (`detector-detr@1`, COCO, seg-nano with instance masks at the source's resolution); `ImageTextEncoder` runs OpenAI CLIP ViT-B/32 (`clip-joint@1`: image and text embeddings, zero-shot classification), on macOS and iOS. Super-resolution comes later; vision-language models run through `AetherText` (`vlm-static-inject@1`). |
| `AetherEmbeddings` | Embeddings on static graphs (M4): `TextEmbedder` runs EmbeddingGemma 300M (`text-embedder@1`, 768-dimensional unit vectors, query and document prompts, 256 tokens), on macOS and iOS. The reranker, classifiers and page retrieval come after 0.1.0. Gemma is provided under and subject to the Gemma Terms of Use found at [ai.google.dev/gemma/terms](https://ai.google.dev/gemma/terms). |
| `Aether` | The umbrella: re-exports AetherText, AetherVision, AetherImage, AetherSpeech, AetherVideo, AetherEmbeddings and the AetherDecide placeholder. |
| `AetherDecide` | Planned (milestones M5–M6). |

### Models

| Catalog id | Driver | macOS | iOS | License |
| --- | --- | --- | --- | --- |
| `sd-turbo` | `latent-diffusion@1` | float32 | mixed precision (separate bundle) | Stability AI Community License: commercial use only under USD 1M revenue, with registration; "Powered by Stability AI" |
| `flux2-klein-4b` | `flux2-klein@1` | ✓ | refused (`unsupportedDevice`) | Apache-2.0 |
| `krea-2-turbo` | `krea2@1` | ✓ | refused | Krea 2 Community License: name begins with "Krea", NOTICE line, commercial use only under USD 1M revenue, **content filter required (§4.2)** |
| `krea-2-turbo-realism` | `krea2@1` | ✓ | refused | as Krea 2, plus the merged adapter's Civitai permissions. **Mature:** trained for explicit adult content; a gated Hugging Face repo (accept its terms, then install with a token) |
| `kokoro-82m` | `kokoro@1` | ✓ | ✓ (512-frame cap) | Apache-2.0 |
| `parakeet-tdt-0.6b-v3` | `tdt-transcriber@1` | ✓ | not yet qualified | CC-BY-4.0 (attribution to NVIDIA; the bundle ships the license and a modification notice) |
| `depth-anything-3-small` | `depth-estimator@1` | ✓ | ✓ | Apache-2.0 |
| `yolox-s` | `detector-dense@1` | ✓ | ✓ | Apache-2.0 |
| `rf-detr-nano` | `detector-detr@1` | ✓ | ✓ | Apache-2.0 |
| `rf-detr-seg-nano` | `detector-detr@1` | ✓ | ✓ | Apache-2.0 |
| `clip-vit-b32` | `clip-joint@1` | ✓ | ✓ | MIT. OpenAI's model card scopes CLIP to research use: deployed use untested, surveillance and face recognition out of scope (guidance, not a license term) |
| `embeddinggemma-300m` | `text-embedder@1` | ✓ | ✓ | Gemma Terms of Use and the Gemma Prohibited Use Policy, passed on to your users. A gated Hugging Face repo with automatic approval (accept the terms, then install with a token) |
| the language models: `qwen3-0.6b`, `qwen3.5-0.8b`, `gemma-3-4b-it`, `minicpm5-1b`, `lfm2.5-1.2b`, `granite-4.0-h-1b`, `nemotron-3-nano-4b`, `nanbeige4.1-3b`, `youtu-llm-2b`, `mistral-7b-v0.3` | `decoder-lm@1` | ✓ | ✓ except `gemma-3-4b-it` and `mistral-7b-v0.3` (`nemotron-3-nano-4b` only on `h18p` iPhones: per-architecture AOT bundle) | per model (Apache-2.0, Gemma terms, or the publisher's own); see its catalog entry |
| `gemma-4-e2b` | `decoder-lm@1` | Text chat and thinking | `h18p` catalog bundle, chat qualification pending | Apache-2.0 |
| none: Qwen3 dense decoders (`Forge/qwen3`), Qwen3-VL (`Forge/qwen3vl`) and Qwen3.5 / Qwen3.6 (`Forge/qwen3_5`), locally exported bundles | `decoder-lm@1`, `vlm-static-inject@1` | ✓ (qualified model bytes for the pinned 4B writer and describer exports on `h17c`) | not device-gated | the checkpoint's own (Apache-2.0 for Qwen3, Qwen3-VL, Qwen3.5 and Qwen3.6); a local export carries it |
| none: MiniMax H3, a locally exported bundle | `minimax-h3@1` | ✓ | refused | MiniMax H3 Community License: **no rights in the EU, UK, South Korea or USA**; "MiniMax H3" shown in commercial products. Not in the catalog and not publicly hosted |

Every row but MiniMax H3 is in the built-in catalog, pinned to a Hugging Face revision with per-file SHA-256. The image,
speech, speech recognition, vision and embedding models are our own exports hosted under `aether-models`; the language models are pinned
public Core AI conversions (`mlboydaisuke/*-CoreAI`, with Mistral's tokenizer from `mistralai/Mistral-7B-Instruct-v0.3`).
Gated repos (`krea-2-turbo-realism`, `embeddinggemma-300m`) approve automatically and need an HF token. H3 has no catalog
entry: export the bundle with `Forge/h3/` where its license allows, and load it from disk (below). Check each license
before you ship a model.

## Quick start

```swift
.package(url: "https://github.com/bubstackdev/aether-kit.git", from: "0.3.0")
```

Import the `Aether` umbrella and call a model by its catalog id. Each call resolves the model for this device,
downloads it on first use (pinned revision, verified file by file), loads it through `ModelHost` and runs the request.
The host keeps the model between calls and unloads it when it has been idle a while, under memory pressure, or to make
room for another model.

```swift
import Aether

// Chat: respond(to:) streams GenerationEvents (.text, .thinking, .toolCall, .finished).
let chat = try await ChatSession(catalog: "qwen3-0.6b")
for try await event in await chat.respond(to: "Name three rivers in Japan.") {
    if case .text(let text) = event { print(text, terminator: "") }
}

// An image (SD-Turbo by default; also "flux2-klein-4b", or Krea 2 with your ContentFilter).
let image = try await Aether.generateImage(ImageRequest(prompt: "a lighthouse at dusk", seed: 7, steps: 4))
let png = try image.pngData()

// Objects in a photo (RF-DETR nano by default).
let objects = try await Aether.detect(ImageInput(contentsOf: URL(filePath: "/path/to/photo.jpg")))

// Speech: text-to-phoneme is yours (no GPL G2P ships).
let speech = try await Aether.speak("Hello there.", phonemizer: MyPhonemizer())

// Speech recognition (Parakeet TDT, macOS): text with word times, from a file or samples.
let transcript = try await Aether.transcribe(AudioInput(contentsOf: URL(filePath: "/path/to/meeting.m4a")))
print(transcript.text, transcript.words.first?.start ?? 0)

// Embeddings: EmbeddingGemma's repo is gated, so pass a store with your Hugging Face token.
let gated = ModelStore(root: try ModelStore.defaultRoot(), headers: ModelStore.huggingFaceAuthorization(token: token))
let vectors = try await Aether.embed(["Mars is often called the Red Planet."], role: .document, store: gated)
```

Before a download, `Aether.capability(of:)` tells a settings screen whether a model is ready, needs a download (and how
many bytes), doesn't fit on the disk, or has no variant for this device. `Aether.prepare(_:progress:)` prefetches one
with progress. [`docs/COOKBOOK.md`](docs/COOKBOOK.md) has a recipe for each task, plus memory management, gated
models, local bundles and the lower-level paths.

Gemma 4 E2B supports multi-turn text chat. Set `GenerationParameters.thinking` to `true` to receive reasoning
in separate `.thinking` events. Its catalog entry exposes text and reasoning capabilities.

### Loading bundles yourself

Below the one-call ops, you install bundles and load them with a registry. For chat,
`ChatSession.load(bundle:manifest:device:)` takes an installed bundle and its manifest (`BundleManifest.loadOrSynthesize`
makes one for a zoo bundle); [`Tests/AetherTextTests/TextGateTests.swift`](Tests/AetherTextTests/TextGateTests.swift)
is that flow, gate-verified.

Image, speech, vision and embedding bundles carry their manifest (`.aether/aether.json`), so they load directly once
installed. Every family loads the same way: its task module's `Registry` (`.image`, `.vision`, `.speech`, `.video`,
`.embeddings`) loads the bundle with the family's driver, and an accessor (`pipeline()`, `session()`, `detector()`, …)
returns the object you call. `LoadOptions()` loads for this device with the default caches; pass `device:` to target
another. The pipelines' own initialisers (`LatentDiffusionPipeline(bundle:manifest:device:)` and the like) remain as
the low-level path.

```swift
import AetherCore
import AetherEmbeddings
import AetherImage
import AetherRuntime
import AetherSpeech
import AetherVision
import Foundation

let device = Device.current
let store = ModelStore(root: try ModelStore.defaultRoot())

// SD-Turbo (macOS and iOS)
let turbo = try await store.install("sd-turbo", for: device)
let sd = try await Registry.image.load(turbo, as: LatentDiffusionDriver.self, options: LoadOptions(device: device)).pipeline()
let image = try await sd.generate(ImageRequest(prompt: "a lighthouse at dusk", seed: 7, steps: 4))
let png = try image.pngData()            // or image.cgImage()

// Krea 2 (macOS): a pipeline exists only with your ContentFilter. What it allows is your responsibility.
struct MyFilter: ContentFilter {
    func review(prompt: String) async throws -> ContentVerdict { .allow }   // call your moderation here
    func review(image: GeneratedImage, prompt: String) async throws -> ContentVerdict { .allow }
}
let kreaBundle = try await store.install("krea-2-turbo", for: device)
let krea = try await Registry.image.load(kreaBundle, as: Krea2Driver.self, options: LoadOptions(device: device))
let kreaImage = try await krea.pipeline(filter: MyFilter()).generate(ImageRequest(prompt: "a fox in a birch forest"))

// Kokoro (macOS and iOS): text-to-phoneme is yours (no GPL G2P ships).
struct MyPhonemizer: SpeechPhonemizer {
    func phonemize(_ text: String, language: KokoroVoice.Language) async throws -> [String] { /* your G2P */ [] }
}
let kokoroBundle = try await store.install("kokoro-82m", for: device)
let speech = try await Registry.speech.load(
    kokoroBundle, as: KokoroDriver.self, options: LoadOptions(device: device)).session()
let segments = try await speech.synthesize(text: "Hello there.", phonemizer: MyPhonemizer(), SpeechRequest(voice: .afHeart))
let wav = try segments[0].audio.wavData()

// Parakeet TDT 0.6B v3 (macOS): stream a segment per 40.96 s window as it is decoded.
let parakeetBundle = try await store.install("parakeet-tdt-0.6b-v3", for: device)
let transcriber = try await Registry.speech.load(
    parakeetBundle, as: TDTTranscriberDriver.self, options: LoadOptions(device: device)).transcriber()
for try await segment in transcriber.transcribe(AudioInput(contentsOf: URL(filePath: "/path/to/talk.wav"))) {
    print(segment.start, segment.text)   // segment.words: each word's text, start and end in seconds
}

// Depth Anything 3 small (macOS and iOS): relative depth, larger is farther, at the source image's size.
let depthBundle = try await store.install("depth-anything-3-small", for: device)
let depth = try await Registry.vision.load(
    depthBundle, as: DepthEstimatorDriver.self, options: LoadOptions(device: device))
let map = try await depth.estimator().estimate(ImageInput(contentsOf: URL(filePath: "/path/to/photo.jpg")))   // map.values, map.confidence

// YOLOX-S (macOS and iOS): COCO objects, boxes normalized in the source image.
let yoloxBundle = try await store.install("yolox-s", for: device)
let yolox = try await Registry.vision.load(
    yoloxBundle, as: DenseDetectorDriver.self, options: LoadOptions(device: device))
let objects = try await yolox.detector().detect(ImageInput(contentsOf: URL(filePath: "/path/to/photo.jpg")),
                                                DetectionRequest(scoreThreshold: 0.4))   // [Detection]: label, score, box

// RF-DETR seg-nano (macOS and iOS): COCO objects with instance masks at the photo's size (rf-detr-nano: boxes only).
let segBundle = try await store.install("rf-detr-seg-nano", for: device)
let seg = try await Registry.vision.load(
    segBundle, as: DetrDetectorDriver.self, options: LoadOptions(device: device))
let instances = try await seg.detector().detect(ImageInput(contentsOf: URL(filePath: "/path/to/photo.jpg")))
let alpha = instances.first?.mask?.alpha()   // DetectionMask: bounds, bits, foreground, alpha()

// CLIP ViT-B/32 (macOS and iOS): image and text embeddings in one space, and zero-shot labels.
let clipBundle = try await store.install("clip-vit-b32", for: device)
let clip = try await Registry.vision.load(
    clipBundle, as: ImageTextEncoderDriver.self, options: LoadOptions(device: device)).encoder()
let photo = ImageInput(contentsOf: URL(filePath: "/path/to/photo.jpg"))
let scores = try await clip.classify(photo, labels: ["cat", "dog"])   // [LabelScore], template "a photo of a {}."
let similarity = try await clip.embed(image: photo).similarity(clip.embed(texts: ["a cat on a sofa"])[0])
// EmbeddingGemma 300M (macOS and iOS): queries and documents are embedded with their own prompts, then compared by cosine.
// Its repo is gated: accept the Gemma terms on Hugging Face and give the store a token (see below).
let gemmaBundle = try await store.install("embeddinggemma-300m", for: device)
let embedder = try await Registry.embeddings.load(
    gemmaBundle, as: TextEmbedderDriver.self, options: LoadOptions(device: device)
).embedder()
let query = try await embedder.embed("Which planet is known as the Red Planet?", role: .query)
let documents = try await embedder.embed(["Mars is often called the Red Planet.", "Bread goes stale."], role: .document)
let best = documents.indices.max { query.similarity(documents[$0]) < query.similarity(documents[$1]) }
```

MiniMax H3 (macOS) has no catalog entry: its license grants no rights in the EU, UK, South Korea or USA, and its
bundle is not hosted. Export it yourself with `Forge/h3/` where the license allows, then load it from disk with
`InstalledBundle.local(url:)`, which reads the bundle's manifest instead of a catalog entry:

```swift
import AetherCore
import AetherRuntime
import AetherVideo
import Foundation

let h3Bundle = try InstalledBundle.local(url: URL(filePath: "/path/to/minimax-h3/bundle"))   // your Forge/h3 export
let h3 = try await Registry.video.load(h3Bundle, as: MiniMaxH3Driver.self, options: LoadOptions()).pipeline()
let clip = try await h3.generate(VideoRequest(prompt: "waves on a pebble beach at dawn", seed: 3))
// clip.frames: 124 RGB8 frames at 24 fps; clip.audio: the 32 kHz stereo soundtrack (`wavData()`)

// Anchored to a picture (FL2VA): RGB8 at the profile's canvas; also `.last(_:)` and `.firstAndLast(_:_:)`
let start = try VideoKeyframe(rgb: pixels, width: 960, height: 544)
let anchored = try await h3.generate(VideoRequest(prompt: "waves on a pebble beach at dawn", keyframes: .first(start)))
```

To have `ModelHost` manage a model's memory, load it with the registry's `withModel(_:as:)` instead of `load`. The
host loads the bundle on first use and keeps the pipeline (or session, detector, embedder, engine) between requests.
It unloads the model when it has been idle for a while (5 min on the Mac, 60 s on iOS), when the system reports memory
pressure, or when another model needs the room. It records each model's measured memory and evicts the least
recently used idle models first. A model is never unloaded while a request is using it.

```swift
let image = try await Registry.image.withModel(turbo, as: LatentDiffusionDriver.self) { pipeline in
    try await pipeline.generate(ImageRequest(prompt: "a lighthouse at dusk", seed: 7, steps: 4))
}
let kreaImage = try await Registry.image.withModel(kreaBundle, as: Krea2Driver.self,
                                                   make: { try await $0.pipeline(filter: MyFilter()) }) {
    try await $0.generate(ImageRequest(prompt: "a fox in a birch forest"))
}
let residents = await ModelHost.shared.residents()   // each model's state, measured bytes and last use
```

Don't keep the object past the closure: ask the host for it each time. `ModelHost(residency:)` sets another memory
budget (half of RAM on the Mac by default, on iOS what the process may still allocate less 512 MB), and
`ModelHost.shared.unload(_:)` unloads a model by its `ModelRef`. A pipeline loaded with `load` is the app's to manage:
call `unload()` to release its graphs. A pipeline or engine loaded from a store's bundle holds the bundle's reader
lease until `unload()` (or until it is released), so `store.remove(_:)` throws `inUse` meanwhile; the next request
after `unload()` leases it again.

`FLUX.2` works like SD-Turbo (`Registry.image.load(_:as: Flux2KleinDriver.self, options:)`, then `pipeline()`, which
is `async`); its requests need a `width` and `height`. A gated repo needs a token: `ModelStore(root:headers: ModelStore.huggingFaceAuthorization(token:))`.

Models download from pinned Hugging Face revisions when installed, and are verified file by file. Core AI isn't available
in the iOS Simulator: run on a device or a Mac.

## Migrating from 0.0.x

0.1.0 is a **breaking** release: new modules, new APIs and a macOS 27 / iOS 27 floor (0.0.x linked down to macOS 14 /
iOS 17). Moving straight to 0.2.0? Its CHANGELOG entry adds what changes for a 0.0.x host on top of this list: every
model re-exported, new model identities, and where 0.0.7's Krea, video and vision-language APIs went.

- **To stay on 0.0.x,** depend on `exact: "0.0.7"` or `.upToNextMinor(from: "0.0.7")`. **`from: "0.0.7"` will resolve to
  0.1.0 and break,** so pin it. Fixes for 0.0.x go to the `legacy/0.0.x` branch.
- **Product names changed:**
  - `AetherLanguage*` → `AetherText` + `AetherFoundationModels`;
  - `AetherAssets` → `AetherCore`;
  - `AetherKit`'s lifecycle and GPU lease → `AetherHost`;
  - `AetherCoreAI` → `AetherRuntime`.
- **The `@AetherGenerable` macros are gone.** Use FoundationModels' `@Generable` through `AetherLanguageModel`, or
  `StructuredOutput` with `ChatSession.respond(generating:)`.
- **Model bundles:** 0.1.0 reads `aether.json` per [MANIFEST.md](docs/MANIFEST.md). The 0.0.x prototype manifests, which
  are also named `aether.json`, are rejected as `unknownDriver`.

## Local server

`swift run -c release aether serve --prepare qwen3-0.6b` serves the catalog over an OpenAI-compatible API at
`http://127.0.0.1:8080/v1`, for any OpenAI client, and `aether mcp` serves the same models as MCP tools. See
[docs/SERVER.md](docs/SERVER.md).

## Development

```bash
scripts/ci.sh                    # hermetic: catalog, warnings-as-errors build, public API, tests
scripts/ci-forge.sh              # CPU exporter checks using uv and the Forge lockfile
AETHER_GATES=1 scripts/ci.sh     # plus real-model gates (needs downloaded models and a GPU)
scripts/check-api.sh --update    # record an intended public-API change in api/ (after a build)
```

For patch and minor releases, use the [release checklist](docs/RELEASE.md#release-checklist) and the
[instructions for selecting real-model gates](docs/RELEASE.md#selected-real-model-gates).

The public API is frozen since 0.1.0: the check compares every public module with `api/`, and with `"enforce": true`
in `scripts/api-freeze.json` a breaking change, or a compatible one not recorded with `--update`, fails CI.

Licensed under Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
