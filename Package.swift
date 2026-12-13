// swift-tools-version: 6.2
import PackageDescription

// Module layout: docs/DESIGN.md §3. AetherCore, AetherRuntime and (from M2) AetherText carry real code; the other task
// modules, AetherHost and the umbrella exist so the product graph (and its dependency rules) is fixed from the start.

/// Settings every target shares. Strict concurrency comes from Swift 6 language mode (the tools-6.2 default).
let common: [SwiftSetting] = [
    // Non-Sendable types (Graph, TensorArena, Bindings) are driven by their owning actor; nonisolated async
    // methods must run on the caller's executor rather than hop to the global one.
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    // `import X` is internal unless spelled `public import`: Core AI types cannot leak out of AetherRuntime.
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility"),
    .enableUpcomingFeature("ExistentialAny"),
]

let package = Package(
    name: "Aether",
    platforms: [.macOS("27.0"), .iOS("27.0")],
    products: [
        .library(name: "AetherText", targets: ["AetherText"]),
        .library(name: "AetherFoundationModels", targets: ["AetherFoundationModels"]),
        .library(name: "AetherVision", targets: ["AetherVision"]),
        .library(name: "AetherImage", targets: ["AetherImage"]),
        .library(name: "AetherSpeech", targets: ["AetherSpeech"]),
        .library(name: "AetherVideo", targets: ["AetherVideo"]),
        .library(name: "AetherEmbeddings", targets: ["AetherEmbeddings"]),
        .library(name: "AetherDecide", targets: ["AetherDecide"]),
        .library(name: "Aether", targets: ["Aether"]),
        // `aether serve`: the OpenAI-compatible local server (macOS). Outside the frozen library API.
        .executable(name: "aether", targets: ["AetherCLI"]),
    ],
    dependencies: [
        // The only third-party dependency (DESIGN.md §3): tokenizers and Jinja chat templates, for AetherText alone.
        // Pinned exactly: 1.4.0 is the version the lab's 33/33 HF template parity was measured with.
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
    ],
    targets: [
        // Identity, manifests and bytes on disk. No Core AI import (§3).
        .target(name: "AetherCore", swiftSettings: common),
        // The only module that touches CoreAIRuntime types.
        .target(
            name: "AetherRuntime",
            dependencies: ["AetherCore"],
            swiftSettings: common + [.enableExperimentalFeature("Lifetimes")],
            linkerSettings: [.linkedFramework("CoreAI"), .linkedFramework("Metal")]
        ),
        .target(name: "AetherHost", dependencies: ["AetherRuntime", "AetherCore"], swiftSettings: common),
        .target(
            name: "AetherText",
            dependencies: [
                "AetherHost", "AetherRuntime", "AetherCore",
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            resources: [.copy("Resources/gemma4-chat-template.jinja")],
            swiftSettings: common
        ),
        // The FoundationModels `LanguageModel` bridge (M3), on the Generator. Links FoundationModels.
        .target(name: "AetherFoundationModels", dependencies: ["AetherText"], swiftSettings: common),
        .target(name: "AetherVision", dependencies: ["AetherHost", "AetherRuntime", "AetherCore"], swiftSettings: common),
        // Image generation (G1+): `latent-diffusion@1` (SD-Turbo, its own CLIP BPE) and `flux2-klein@1` (FLUX.2, whose
        // Qwen3 prompt goes through AetherText's tokenizer and chat template).
        .target(name: "AetherImage", dependencies: ["AetherText", "AetherHost", "AetherRuntime", "AetherCore"], swiftSettings: common),
        // Speech (G5): `kokoro@1` (Kokoro-82M) over app-supplied phonemes.
        .target(name: "AetherSpeech", dependencies: ["AetherHost", "AetherRuntime", "AetherCore"], swiftSettings: common),
        // Video with audio (G4): `minimax-h3@1` (MiniMax H3), whose Qwen3-VL prompt goes through AetherText's tokenizer.
        .target(name: "AetherVideo", dependencies: ["AetherText", "AetherHost", "AetherRuntime", "AetherCore"], swiftSettings: common),
        // Embeddings (M4c+): `text-embedder@1` (EmbeddingGemma), whose text goes through AetherText's tokenizer.
        .target(name: "AetherEmbeddings", dependencies: ["AetherText", "AetherHost", "AetherRuntime", "AetherCore"], swiftSettings: common),
        .target(name: "AetherDecide", dependencies: ["AetherText", "AetherHost", "AetherRuntime", "AetherCore"], swiftSettings: common),
        .target(
            name: "Aether",
            dependencies: [
                "AetherText", "AetherVision", "AetherImage", "AetherSpeech", "AetherVideo", "AetherEmbeddings", "AetherDecide",
            ],
            swiftSettings: common
        ),
        // The local server behind `aether serve` (OpenAI-compatible HTTP over the one-call ops). Not a library product:
        // its API is not frozen (scripts/api-freeze.json).
        .target(
            name: "AetherServer",
            dependencies: [
                "Aether", "AetherText", "AetherEmbeddings", "AetherImage", "AetherSpeech", "AetherHost", "AetherRuntime",
                "AetherCore",
            ],
            swiftSettings: common
        ),
        // The `aether` command. Its folder isn't Sources/aether: that would be Sources/Aether on a case-insensitive disk.
        .executableTarget(name: "AetherCLI", dependencies: ["AetherServer", "Aether", "AetherCore"], swiftSettings: common),

        .testTarget(
            name: "AetherCoreTests",
            dependencies: ["AetherCore"],
            resources: [.copy("Fixtures")],
            swiftSettings: common
        ),
        // Test doubles shared by the test targets (the fake decoder). Not part of any product.
        .target(
            name: "AetherTestSupport",
            dependencies: ["AetherRuntime", "AetherCore", "AetherText", "AetherHost"],
            path: "Tests/AetherTestSupport",
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherHostTests",
            dependencies: ["AetherHost"],
            swiftSettings: common
        ),
        // Test-only child process for the cross-process GPU lease cases; not a product and never shipped.
        .executableTarget(
            name: "AetherGPULeaseHelper",
            dependencies: ["AetherHost"],
            path: "Tests/AetherGPULeaseHelper",
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherRuntimeTests",
            dependencies: ["AetherRuntime", "AetherCore", "AetherTestSupport"],
            // Reads AetherCoreTests/Fixtures by path: the zoo fixtures have one home. References are gate inputs,
            // read by path too.
            exclude: ["References"],
            // Fixtures: the sampler's recorded Transformers rows and RNG known answers (0.0.x).
            resources: [.copy("Fixtures")],
            swiftSettings: common + [.enableExperimentalFeature("Lifetimes")]
        ),
        .testTarget(
            name: "AetherFoundationModelsTests",
            dependencies: ["AetherFoundationModels", "AetherText", "AetherHost", "AetherRuntime", "AetherCore", "AetherTestSupport"],
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherImageTests",
            dependencies: ["AetherImage", "AetherRuntime", "AetherCore", "AetherHost"],
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherVisionTests",
            dependencies: ["AetherVision", "AetherRuntime", "AetherCore", "AetherHost"],
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherEmbeddingsTests",
            dependencies: ["AetherEmbeddings", "AetherRuntime", "AetherCore", "AetherHost"],
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherSpeechTests",
            dependencies: ["AetherSpeech", "AetherRuntime", "AetherCore", "AetherHost"],
            // The CPU known answers (tokenization, noise, rounding) recorded by 0.0.x's Forge/kokoro/make_cpu_fixtures.py.
            resources: [.copy("Fixtures")],
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherVideoTests",
            dependencies: ["AetherVideo", "AetherRuntime", "AetherCore", "AetherHost"],
            // Diffusers' own packed layout for a tiny geometry (Forge/h3/layout_fixture_h3.py).
            resources: [.copy("Fixtures")],
            swiftSettings: common
        ),
        .testTarget(
            name: "AetherTextTests",
            dependencies: ["AetherText", "AetherHost", "AetherRuntime", "AetherCore", "AetherTestSupport"],
            resources: [.copy("Fixtures")],
            swiftSettings: common
        ),
        // The umbrella's one-call ops: refusals that happen before anything downloads.
        .testTarget(name: "AetherTests", dependencies: ["Aether"], swiftSettings: common),
        // The server's HTTP parsing and OpenAI translation, against recorded OpenAI-format fixtures and a scripted
        // backend (no model, no GPU), plus one loopback round trip.
        .testTarget(
            name: "AetherServerTests",
            dependencies: ["AetherServer", "AetherText", "AetherCore"],
            resources: [.copy("Fixtures")],
            swiftSettings: common
        ),
    ]
)
