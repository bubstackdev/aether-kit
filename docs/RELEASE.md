# Releasing

Use this checklist for patch and minor releases. Set `VERSION` to the intended package version and use it for the
CHANGELOG, README, Git tag, and GitHub release. The repository owner publishes the tag and release.

## Release checklist

1. Choose the version and the changes it includes. Review the final diff from the previous release and confirm the
   intended fixes and features have landed.
2. Run `scripts/ci.sh` on the release candidate. For an intentional API change, review the updated baseline from
   `scripts/check-api.sh --update` after the debug build and include the baseline in the same PR. Breaking API changes
   wait for a minor release and go in the CHANGELOG under **Breaking**.
3. Qualify the model and device paths affected by the changes. Run `scripts/ci-forge.sh` for exporter changes and use
   the selected release gates for affected real-model paths. Record the candidate commit, bundle revision or export,
   device, and results in the release PR. For affected iOS model paths, include the physical-device results.
4. For added or updated model bundles, verify the pinned catalog, generated Swift source, hosted files, and notices.
   Review the [catalog and hosting checklist](#catalog-and-hosting).
5. Date and finalize the `VERSION` section of CHANGELOG.md. Update the README status line and the quick-start
   Swift package dependency to match `VERSION`. Open the release PR and wait for the **CI passed** check on the release
   candidate.
6. Merge the release PR. Verify the resulting commit on `main` contains the reviewed version updates and has passed
   **CI passed**. If its release contents changed after qualification, rerun the affected checks on that commit.
7. The repository owner tags that commit as `VERSION`, pushes the tag, and publishes the GitHub release with the
   corresponding CHANGELOG section as the release notes. Verify the published release and tag point to the qualified commit.

## Selected real-model gates

Create a JSON plan listing the Swift Testing suites or functions required for this release. Use `Target.Suite` to
require a suite to run with at least one passing test, or `Target.Suite/testName` to require a specific function.
Include any required fixture paths under `fixtures`, keyed by the gate's existing environment variables. Paths can be
absolute or relative to the plan file. Use the gate's documented environment variables for non-path options.

```json
{
  "gates": ["AetherTextTests.Qwen35GateTests/teacherForcedAndGreedyAgainstTheReference"],
  "fixtures": {
    "AETHER_QWEN35_BUNDLE": "fixtures/qwen3.5-0.8b",
    "AETHER_QWEN35_REFERENCE": "fixtures/qwen3.5-0.8b-reference.json"
  }
}
```

```bash
AETHER_RELEASE_GATE_PLAN=path/to/plan.json scripts/ci.sh
```

The runner checks fixture paths before taking the GPU lease and writes `.build-ci/release-gates.json` with the requested
selectors and the tests that passed, skipped, failed, or did not finish. The release command fails if a required
selector has no passing result or any executed gate fails. Run `AETHER_GATES=1 scripts/ci.sh` for the general local
gate sweep, or run a single suite directly under the GPU lease as shown below. Use `scripts/h3-memory-gate` for the
full H3 profile and recipe matrix. See the [previous qualification checks](#previous-qualification-checks) for
fixture and model-specific references.

## The GPU lease

Kit processes share one cross-process lease, `/tmp/atelier-gpu.lock` (`SharedGPULease`), with
Atelier and the lab scripts. GPU work outside the kit (Forge checks and exporters, reference renders, one-off scripts)
takes it with `scripts/gpu-lease`, which waits for the lease, runs the command, and releases when it exits:

```bash
scripts/gpu-lease -- uv run --project Forge python Forge/yolox/check_yolox.py --bundle <bundle> --reference <reference>
AETHER_GATES=1 scripts/gpu-lease --timeout 600 -- swift test --filter KokoroGateTests
```

The command runs with `AETHER_GPU_LEASE_HOLDER` set to the wrapper's pid, so kit processes inside it inherit the lease
instead of waiting on it, and a nested `scripts/gpu-lease` just runs its command. The wrapper reports a busy holder
on stderr (`--quiet` hides it), passes the command's exit status through, forwards SIGINT, SIGTERM and SIGHUP to it,
and exits 75 on `--timeout`. `AETHER_GATES=1 scripts/ci.sh` already runs its gate step under it. Don't hand-roll the
`mkdir` protocol: the wrapper also does the stale-holder reclaim and the guarded release, interop-tested against the
Swift implementation in `SharedGPULeaseTests`.

## The compile cache

Core AI writes a compiled copy of every graph it specializes, and evicts nothing for an export
that was replaced or deleted. It keeps one copy per process name, so an app, a lab tool and `swift test` each hold
their own (about 30 GB for a large model). `scripts/coreai-cache` lists and prunes it:

```bash
scripts/coreai-cache list --entries                       # per OS build and bucket: size, entries, oldest/newest
scripts/coreai-cache prune --other-os-builds              # dry run: what an OS update left behind
scripts/coreai-cache prune --bucket swiftpm-testing-helper --yes
scripts/coreai-cache prune --stale --source ../lab/models --source ../forge-outputs --keep MyApp --yes
```

`prune` deletes nothing without `--yes` and needs a selector: `--bucket NAME`, `--older-than DAYS` (since last
use), `--other-os-builds` or `--stale` (no export under the `--source` folders has the entry's model). Selectors
combine with AND, and a `--keep NAME` bucket is never deleted from. It skips any entry a process holds, never follows
a symlink, and refuses a root that doesn't look like a Core AI cache. `AETHER_GATES=1 scripts/ci.sh` prunes the test
runners' buckets after its gate step, pass or fail, while holding the GPU lease (`scripts/gpu-lease`), so a load in
another leased run can't start mid-prune; `AETHER_CI_KEEP_COMPILE_CACHE=1` keeps them. An executable's bucket follows
its bundle identifier (from an embedded Info.plist), else its file name.

What the cache keys on, measured on macOS 27 (26B123) with the `Fixtures/chain` graph (the script's docstring has
the details):

- **Layout.** `~/Library/Caches/coreai-cache/<OS build>/<bucket>/<model hash>/<options hash>/model.aimodelx`
  (`~/Library/Application Support/coreai-cache` for `.persistent` entries), plus `sync/<OS build>/*.lock` and `tmp/`.
- **The model hash** is the export's `main.hash` file, verbatim. For an `.aimodel` that file is the SHA-256 of
  `main.mlirb`, which holds the graph and its weights. The path, `metadata.json` and mtimes don't enter it, so a
  copy of an export hits the same entry, and an export whose `main.mlirb` changed gets a new one (the old one stays
  until pruned).
- **The options hash** depends only on the specialization options (compute-unit preference, reshape hint,
  allowed units), not on the model or the process. Whether it also depends on the device is not established.
- **The bucket** is the process's main-bundle identifier when it has one, else the executable's file name as
  invoked (a symlink's own name). `swift test` runs Swift Testing in `swiftpm-testing-helper` and XCTest in
  `com.apple.dt.xctest.tool`, so every package's tests on a Mac already share those two buckets.
- **One cache for tests and tools.** `AIModelCache(appGroup:)` returned nil, so `GraphOptions.Cache.appGroup` throws,
  in every case tried: a linker-signed tool, an ad-hoc signed tool with the `com.apple.security.application-groups`
  entitlement (both `group.` and team-prefixed identifiers), and XCTest and Swift Testing under `swift test`. A tool
  signed with a development team and a provisioned group was not tried. What does share a cache is the bundle
  identifier. Two differently named command-line tools linked with the same embedded Info.plist
  (`-Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker Info.plist`, with a `CFBundleIdentifier`)
  land in one bucket and hit each other's entries. A test runner's bucket can't be changed.

## Device gate

Run affected iOS models on a physical device and record the results. [Device qualification](DEVICE.md)

```bash
ASC_KEY_ID=… ASC_ISSUER_ID=… DEVELOPMENT_TEAM=… Tools/DeviceGate/run-on-device.sh <udid>
```

## Catalog and hosting

- Every catalog entry is pinned to a 40-character revision with per-file SHA-256: `scripts/gen-catalog refresh`,
  then `scripts/gen-catalog check`. The CI step runs the check.
- Each hosted bundle carries its license and NOTICE.
- The Krea repos begin with "Krea", and the realism repo is gated and marked mature.
- H3 is not publicly hosted and has no catalog entry: its license excludes the EU, UK, South Korea and USA. The README
  and CHANGELOG say it needs a locally exported bundle.

## License notices

NOTICE lists only third-party work re-expressed in this repository. The per-model terms are in the
README's model table and in each bundle.

## Previous qualification checks

### 0.2.0 qualification

This release used the 0.1.0 checks and added the qualification below.

**Scope.** Every 0.2.0 workstream is merged and gated: Krea 2 observation, preparation, conditioning reuse,
residency, references and refine; MiniMax H3 keyframes, every offered profile and bundle status; the Qwen3 decoder-lm
exporter and the Qwen3-VL driver; content identity and GPU waiters. Nothing in the CHANGELOG's Unreleased section is
marked in progress.

**The new gates.** Each in a fresh process under `scripts/gpu-lease`, serially, with nothing else heavy running
(check `df` and `memory_pressure` first), then prune the test runners' buckets (`scripts/coreai-cache prune --bucket
swiftpm-testing-helper --yes`).

| Suite or tool | File | What it checks | Needs |
| --- | --- | --- | --- |
| `Krea 2 gates` on the masked export | `Tests/AetherImageTests/Krea2GateTests.swift` | the fixed-length, masked denoisers from the seed vs CPU Diffusers (SSIM ≥ 0.94), references and refine | `forge-outputs/krea-2-turbo-realism-masked` + references |
| `Krea 2 text mask qualification` | `Tests/AetherImageTests/Krea2TextMaskQualificationTests.swift` | one fresh process: first render, repeats at several prompt lengths and a four-reference render with nothing reloaded, resident and live bytes under the budget | the masked and exact-length exports |
| `Bundle status gate` | `Tests/AetherCoreTests/BundleStatusGateTests.swift` | the cheap status of a 94 GB export in well under a second; with `AETHER_GATES_FULL_VERIFY=1`, every byte hashed in bounded memory (no GPU) | a local H3 export |
| `MiniMaxH3ProfileGateTests` via `scripts/h3-memory-gate` | `Tests/AetherVideoTests/MiniMaxH3ProfileGateTests.swift` | every profile, recipe and task once: phase peaks within the profile's bar; then `Forge/h3/record_envelopes_h3.py` records the envelopes admission uses | an H3 export with every profile's graphs |
| `Qwen3 decoder-lm export gates` | `Tests/AetherTextTests/DecoderLMExportGateTests.swift` | a Forge `decoder-lm@1` export's greedy replies vs the earlier export's (near-tie rule) | a local Qwen3 export |
| `DescriberGateTests` | `Tests/AetherTextTests/DescriberGateTests.swift` | the Qwen3-VL driver's greedy output vs the earlier describer on synthetic pictures (near-tie rule) | a local Qwen3-VL export + its reference |
| `DescriberRetentionGateTests` | `Tests/AetherTextTests/DescriberRetentionGateTests.swift` | 20 mixed requests: the reload budget's bound after every request and at the peak (growth after warm-up recorded; the 1 GiB bar without a budget); decode and prefill times | the same |
| `check_qwen3vl.py` | `Forge/qwen3vl/check_qwen3vl.py` | every graph vs CPU float32 transformers (`reference_qwen3vl.py`, `--pictures` for pins without photographs) | the export + its reference |

**Device gate.** As for 0.1.0, plus any 0.2.0 driver that ships an iOS variant, recorded in docs/DEVICE.md.

**API.** `scripts/check-api.sh --update` on the release commit; the diff against 0.1.0's baseline holds only additive
changes, or breaking ones the CHANGELOG lists under "Breaking".

### 0.1.0 qualification

**Scope.** Every row of INTEGRATION.md's port table is ported and gated, including **MiniMax H3** (its exporter, its
oracle gate and the `minimax-h3@1` driver). The CHANGELOG's "In progress" items are either done or moved to a later
release.

**Gates.** The release used a Mac with the models and Forge outputs present and ran the gates serially.

```bash
AETHER_GATES=1 scripts/ci.sh
```

| Suite | File | What it checks | Needs |
| --- | --- | --- | --- |
| `Gates` (runtime) | `Tests/AetherRuntimeTests/GateTests.swift`, `EngineGateTests.swift` | the decoder engine: parity with the lab spike, chunked prefill, pipelined decode and its canary, speed | the lab models (`lab/models` or `AETHER_LAB_MODELS`) |
|  | `GenerativeGateTests.swift` | measured phase footprints see Core AI memory | qwen3-0.6b |
|  | `GraphChainGateTests.swift` | device chain and weight banks match the unchained path byte for byte | the committed fixture |
| `TextGateTests` | `Tests/AetherTextTests/TextGateTests.swift` | the chat flow, templates and stops on real models | the lab models |
| `FoundationModelsGateTests` | `Tests/AetherFoundationModelsTests/FoundationModelsGateTests.swift` | `LanguageModelSession`, `@Generable` and tools | the lab models |
| `Latent diffusion gates` | `Tests/AetherImageTests/LatentDiffusionGateTests.swift` | SD-Turbo from the seed vs CPU Diffusers | `forge-outputs/sd-turbo` + references |
| `FLUX.2 [klein] gates` | `Tests/AetherImageTests/Flux2KleinGateTests.swift` | FLUX.2 vs CPU Diffusers | `forge-outputs/flux2-klein-4b` + references |
| `Krea 2 gates` | `Tests/AetherImageTests/Krea2GateTests.swift` | Krea 2 vanilla and realism from the seed vs CPU Diffusers | `forge-outputs/krea-2-turbo*` + references (about 34 GiB a generation) |
| `Kokoro gates` | `Tests/AetherSpeechTests/KokoroGateTests.swift` | Kokoro vs unmodified upstream on CPU | `forge-outputs/kokoro-82m` + references |
| `MiniMax H3 gates` | `Tests/AetherVideoTests/MiniMaxH3GateTests.swift` | the driver's first steps vs the graph reference (0.02 rel. L2), a whole clip and its repeat, each phase's peak within the 18 GiB bar | a local `forge-outputs/minimax-h3` export (or `AETHER_H3_EXPORT`), its bundle falling back to `atelier-converted/minimax-h3` in the Hugging Face cache (or `AETHER_H3_BUNDLE`); the per-graph oracle `Forge/h3/check_h3.py` runs with the export |
|  | `Tests/AetherRuntimeTests/H3ChainGateTests.swift` | the export's block graph through `GraphChain` and `WeightBanks` vs `Forge/h3/reference_chain_h3.py`, chained bytes equal to unchained | `forge-outputs/minimax-h3-chain` (`export_h3.py --random`) or a real export (`AETHER_H3_CHAIN`) |
| `DepthEstimatorGateTests` | `Tests/AetherVisionTests/DepthEstimatorGateTests.swift` | Depth Anything 3 small vs CPU float32 upstream, preprocessing bit for bit, end to end | `forge-outputs/depth-anything-3-small` + references |
| `ObjectDetectorDenseGateTests` | `Tests/AetherVisionTests/ObjectDetectorDenseGateTests.swift` | YOLOX-S detections vs CPU float32 upstream | `forge-outputs/yolox-s` + references |
| `ObjectDetectorDetrGateTests` | `Tests/AetherVisionTests/ObjectDetectorDetrGateTests.swift` | RF-DETR nano and seg-nano detections and masks vs CPU float32 upstream | `forge-outputs/rf-detr-nano`, `rf-detr-seg-nano` + references |
| `ImageTextEncoderGateTests` | `Tests/AetherVisionTests/ImageTextEncoderGateTests.swift` | CLIP ViT-B/32 embeddings and zero-shot vs transformers on CPU | `forge-outputs/clip-vit-b32` + references |
| `TextEmbedderGateTests` | `Tests/AetherEmbeddingsTests/TextEmbedderGateTests.swift` | EmbeddingGemma token ids and embeddings vs CPU float32 upstream | `forge-outputs/embeddinggemma-300m` + references |

(`Tests/AetherCoreTests/ZooAdapterTests.swift`'s `signatures.json` fixtures are re-recorded only when a zoo bundle
changes: `AETHER_GATES=1 AETHER_RECORD_SIGNATURES=1 swift test --filter GateTests/recordSignatures`.)
