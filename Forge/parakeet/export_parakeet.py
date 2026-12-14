#!/usr/bin/env python3
"""Export NVIDIA Parakeet TDT 0.6B v3 (nvidia/parakeet-tdt-0.6b-v3, CC-BY-4.0) as an Aether-Kit `tdt-transcriber@1`
bundle.

    uv sync --frozen --project Forge
    Forge/.venv/bin/python -I Forge/parakeet/fetch_upstream.py          # pinned snapshot and gate clips, once
    Forge/.venv/bin/python -I Forge/parakeet/export_parakeet.py --output <new bundle dir> [--dtype float16|float32]
    Forge/.venv/bin/python -I Forge/parakeet/export_parakeet.py --sample-manifest

Nothing is downloaded: every file read is verified against `source-pins.json`. Conversion runs on the CPU. The output
directory is laid out as an installed revision root:

    OUTPUT/
      .aether/aether.json                 the manifest (driver `tdt-transcriber@1`)
      parakeet_tdt_encoder.aimodel        features [1, 4096, 128], length int32 [1] -> encoded [1, 512, 640] float32
      tables/*.f32                        the transducer (embedding, 2 LSTM layers, projector, joint), float32
      vocabulary.json                     8193 token pieces, the special ids, the word-boundary mark
      LICENSE, NOTICE, README.md          CC-BY-4.0 attribution and the modification notice
      SHA256SUMS, export-report.json, forge-log.jsonl

The encoder graph is one static function per mel bucket (by default one, 4096 frames: a 40.96 s window); the host pads
features with zeros to it and passes the valid count. Its attention is upstream's arithmetic with the mask applied
after both score terms and the softmax in float32 (parakeet_graphs.attention_forward), so padding never produces NaN
in float16. The transducer stays on the host (see parakeet_graphs.py). Parity: reference_parakeet.py records the
unmodified upstream model on the CPU in float32; check_parakeet.py gates the exported bundle against it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parakeet_graphs as pg  # noqa: E402

ID = "parakeet-tdt-0.6b-v3"
ASSET = "parakeet_tdt_encoder.aimodel"
FUNCTION = "main"
INPUTS, OUTPUTS = ["features", "length"], ["encoded"]
NOT_BUNDLE = {".aether/aether.json", "SHA256SUMS", "export-report.json", "forge-log.jsonl"}
COMPUTE = "gpu"
TABLE_ORDER = ["embedding", "lstm0Weight", "lstm0Bias", "lstm1Weight", "lstm1Bias", "decoderProjectorWeight",
               "decoderProjectorBias", "jointWeight", "jointBias"]


def peak_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)    # macOS reports bytes


def tree_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def tree_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in tree_files(root))


def log(stage: str, message: str, path: Path | None = None, **fields) -> None:
    record = {"stage": stage, "message": message, "t": round(time.time(), 3), **fields}
    if path is not None:
        with path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(f"[parakeet:{stage}] {message}" + (f" {fields}" if fields else ""), file=sys.stderr, flush=True)


def export_program(graph: torch.nn.Module, example_frames: int = 1024, dynamic: bool = True):
    """The encoder as an ExportedProgram: a dynamic mel-frame axis (8 · blocks, 16 to 4096 frames), or static at
    `example_frames`."""
    features = torch.zeros(1, example_frames, pg.PREPROCESS_AUDIO["nMels"], dtype=graph.dtype)
    length = torch.tensor([example_frames - 3], dtype=torch.int32)
    shapes = None
    if dynamic:
        blocks = torch.export.Dim("blocks", min=2, max=pg.MAX_MEL_FRAMES // pg.SUBSAMPLING)
        shapes = {"features": {1: pg.SUBSAMPLING * blocks}, "length": None}
    with torch.no_grad(), pg.export_patches():
        return torch.export.export(graph, (features, length), dynamic_shapes=shapes, strict=False)


def bucket_function(bucket: int) -> str:
    return f"mel{bucket}"


def convert(graph: torch.nn.Module, path: Path, dtype_name: str, static: bool) -> dict:
    """One function with a dynamic axis (`main`), or with `static` one function per mel bucket (`mel256`, …) sharing
    the weights. Core AI keeps a copy of the weights for every function that runs, so static buckets cost memory per
    bucket used."""
    import coreai_torch as ct
    from coreai.runtime import AIModelAssetMetadata

    t0 = time.monotonic()
    converter = ct.TorchConverter(mode=ct.TorchConverter.Mode.RELEASE)
    entries = [(bucket_function(b), b) for b in pg.MEL_BUCKETS] if static else [(FUNCTION, 1024)]
    for name, frames in entries:
        ep = export_program(graph, frames, dynamic=not static)
        ep = ep.run_decompositions(ct.get_decomp_table())
        converter.add_exported_program(ep, input_names=INPUTS, output_names=OUTPUTS, state_names=[],
                                       entrypoint_name=name)
        del ep
    t1 = time.monotonic()
    program = converter.to_coreai()
    del converter
    program.optimize()
    metadata = AIModelAssetMetadata()
    metadata.author = "NVIDIA (Parakeet TDT 0.6B v3); Core AI export: Aether-Kit Forge"
    metadata.license = "CC-BY-4.0"
    metadata.model_description = (f"Parakeet TDT 0.6B v3 encoder ({pg.REPO}@{pg.REVISION[:12]}), {dtype_name}: "
                                  "log-mel features [1, F, 128] and the valid frame count -> projected encoder "
                                  "output [1, F/8, 640].")
    metadata.creation_date = int(time.time())
    program.save_asset(path, metadata)
    return {"exportSeconds": round(t1 - t0, 1), "convertSeconds": round(time.monotonic() - t1, 1),
            "bytes": tree_bytes(path), "inputs": INPUTS, "outputs": OUTPUTS,
            "functions": [name for name, _ in entries]}


# MARK: the manifest (`tdt-transcriber@1`)

def manifest(files: dict[str, dict], shapes: dict[str, list[int]], config: dict, report: dict, platform_name: str,
             dtype_name: str, static: bool = False) -> dict:
    encoder = {
        "file": f"main:{ASSET}", "function": bucket_function(pg.MEL_BUCKETS[0]) if static else FUNCTION,
        "inputs": {"features": "features", "length": "length"},
        "outputs": {"encoded": "encoded"},
        "compute": COMPUTE, "expectFrequentReshapes": False,
    }
    if static:
        encoder["buckets"] = {"axis": "melFrames", "rule": "smallestFitting",
                              "entries": [{"value": b, "function": bucket_function(b)} for b in pg.MEL_BUCKETS]}
    return {
        "schema": 1,
        "id": ID,
        "task": "automatic-speech-recognition",
        "driver": "tdt-transcriber@1",
        "variant": {"platform": platform_name},
        "assets": {"main": {"subtree": "", "files": [{"path": p, **meta} for p, meta in sorted(files.items())]}},
        "graphs": {"encoder": encoder},
        "preprocess": {"audio": pg.PREPROCESS_AUDIO},
        "tables": {name: {"asset": "main", "file": f"tables/{name}.f32", "dtype": "float32", "shape": shapes[name],
                          "layout": "rowMajor littleEndian"} for name in TABLE_ORDER},
        "tdt": {
            "vocabSize": config["vocab_size"], "blankId": config["blank_token_id"],
            "durations": list(config["durations"]), "maxSymbolsPerStep": config["max_symbols_per_step"],
            "subsampling": pg.SUBSAMPLING, "frameSeconds": pg.SUBSAMPLING * pg.HOP / pg.SAMPLE_RATE,
            "melBuckets": pg.MEL_BUCKETS, "maxMelFrames": pg.MAX_MEL_FRAMES,
            "decoder": {"hidden": config["decoder_hidden_size"], "layers": config["num_decoder_layers"],
                        "gates": "i,f,g,o", "lstmWeight": "[W_ih | W_hh] as [4H, 2H]; bias = b_ih + b_hh",
                        "start": "blank"},
            "joint": {"activation": config["hidden_act"], "logits": "vocabSize tokens, then the durations"},
            "tables": {"embedding": "embedding", "lstmWeights": ["lstm0Weight", "lstm1Weight"],
                       "lstmBiases": ["lstm0Bias", "lstm1Bias"], "projectorWeight": "decoderProjectorWeight",
                       "projectorBias": "decoderProjectorBias", "jointWeight": "jointWeight", "jointBias": "jointBias"},
            "vocabulary": "main:vocabulary.json",
            "encoderLength": "three times floor((n - 1) / 2) + 1 of the valid mel frames",
        },
        "precision": {"weights": dtype_name, "activations": f"{dtype_name}; attention softmax float32",
                      "components": {"encoder": dtype_name, "transducer": "float32 tables on the host",
                                     "io": "features float32 or float16 per the graph's descriptor; encoded float32"}},
        "license": "CC-BY-4.0",
        "x-license": {"files": ["LICENSE", "NOTICE"], "modified": True},
        "provenance": {
            "source": pg.REPO, "sourceRevision": pg.REVISION,
            "producer": "aether-kit Forge/parakeet/export_parakeet.py",
            "exportScript": report["scriptSHA256"]["export_parakeet.py"],
            "refs": {"forgeLockSHA256": report["forgeLockSHA256"], "exportReport": "export-report.json"},
        },
    }


SAMPLE_CONFIG = {"vocab_size": 8193, "blank_token_id": 8192, "durations": [0, 1, 2, 3, 4], "max_symbols_per_step": 10,
                 "decoder_hidden_size": 640, "num_decoder_layers": 2, "hidden_act": "relu"}
SAMPLE_SHAPES = {"embedding": [8193, 640], "lstm0Weight": [2560, 1280], "lstm0Bias": [2560],
                 "lstm1Weight": [2560, 1280], "lstm1Bias": [2560], "decoderProjectorWeight": [640, 640],
                 "decoderProjectorBias": [640], "jointWeight": [8198, 640], "jointBias": [8198]}


def sample_manifest(platform_name: str) -> dict:
    files = {f"{ASSET}/{name}": {"bytes": 1, "sha256": "0" * 64} for name in ("main.hash", "main.mlirb", "metadata.json")}
    files.update({f"tables/{n}.f32": {"bytes": 4 * int(torch.tensor(s).prod()), "sha256": "0" * 64}
                  for n, s in SAMPLE_SHAPES.items()})
    files.update({name: {"bytes": 1, "sha256": "0" * 64} for name in ("LICENSE", "NOTICE", "README.md",
                                                                       "vocabulary.json")})
    report = {"scriptSHA256": {"export_parakeet.py": "0" * 64}, "forgeLockSHA256": "0" * 64}
    return manifest(files, SAMPLE_SHAPES, SAMPLE_CONFIG, report, platform_name, "float16", static=True)


def license_text() -> str:
    return "\n".join([
        "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "",
        "The model weights in this bundle are licensed under CC BY 4.0:",
        "https://creativecommons.org/licenses/by/4.0/legalcode",
        "",
    ])


def notice(dtype_name: str) -> str:
    return "\n".join([
        "Parakeet TDT 0.6B v3 (Aether-Kit Core AI export)",
        "",
        f"This bundle is a modified version of {pg.REPO} at revision {pg.REVISION}, by NVIDIA,",
        "licensed under CC BY 4.0 (LICENSE; https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3).",
        "",
        "Modifications: Aether-Kit's Forge exporter converted the FastConformer encoder and its projector to one Core AI",
        f"graph in {dtype_name} (attention masked after the score terms, softmax in float32; one static function per mel bucket),",
        "and wrote the TDT prediction and joint networks' weights as raw float32 tables (each LSTM layer's input and",
        "recurrent weights concatenated, their biases summed). It is not an official release of Parakeet.",
        "",
    ])


def readme(dtype_name: str) -> str:
    return "\n".join([
        "---",
        "license: cc-by-4.0",
        f"base_model: {pg.REPO}",
        "pipeline_tag: automatic-speech-recognition",
        "tags: [aether-kit, core-ai, automatic-speech-recognition, parakeet, tdt]",
        "---",
        "",
        "# Parakeet TDT 0.6B v3 for Aether-Kit (Core AI)",
        "",
        f"[{pg.REPO}](https://huggingface.co/{pg.REPO}) at revision `{pg.REVISION[:8]}`, exported by",
        "[Aether-Kit](https://github.com/bubstackdev/aether-kit)'s Forge exporter (`Forge/parakeet/`): the FastConformer",
        f"encoder as one Core AI graph ({dtype_name}) and the token-and-duration transducer as float32 tables that",
        "Aether-Kit's `tdt-transcriber@1` driver runs on the CPU. 25 European languages, punctuation and capitals,",
        "word timestamps from the transducer's frames. The manifest is `.aether/aether.json`. Gated against the upstream",
        "model on the CPU in float32 (see `export-report.json`).",
        "",
        "CC BY 4.0 (`LICENSE`), by NVIDIA. A modified version (see `NOTICE`).",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="new bundle directory")
    parser.add_argument("--platform", choices=["macos", "ios"], default="macos", help="the manifest's variant")
    parser.add_argument("--dtype", choices=sorted(pg.DTYPES), default="float16", help="the encoder's precision")
    parser.add_argument("--dynamic", action="store_true",
                        help="one function with a dynamic mel axis instead of one static function per bucket "
                             "(compiles, but fails on the Neural Engine under Python's Core AI runtime)")
    parser.add_argument("--sample-manifest", action="store_true", help="print the manifest for placeholder files")
    parser.add_argument("--snapshot", type=Path, default=pg.DEFAULT_SNAPSHOT)
    args = parser.parse_args()
    if args.sample_manifest:
        print(json.dumps(sample_manifest(args.platform), indent=2))
        return
    if args.output is None:
        parser.error("--output is required")
    if args.output.exists():
        raise SystemExit("output directory already exists; choose a new directory")
    started = time.monotonic()
    args.output.mkdir(parents=True)
    log_path = args.output / "forge-log.jsonl"
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    lock = HERE.parent / "uv.lock"
    report = {
        "schema": 1, "id": ID, "command": sys.argv,
        "exportedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": {"os": subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip(),
                 "machine": platform.machine(), "python": platform.python_version()},
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "coreai-torch", "coreai-core",
                                                                "numpy", "safetensors")},
        "forgeLockSHA256": pg.sha256_file(lock), "forgePyprojectSHA256": pg.sha256_file(HERE.parent / "pyproject.toml"),
        "scriptSHA256": {p.name: pg.sha256_file(p) for p in sorted(HERE.glob("*.py"))},
        "source": {"repository": pg.REPO, "revision": pg.REVISION, "snapshot": str(args.snapshot.resolve())},
        "precision": f"encoder {args.dtype}, attention softmax float32; transducer tables float32",
        "compute": COMPUTE, "melBuckets": pg.MEL_BUCKETS, "staticBuckets": not args.dynamic, "conversion": {},
        "stages": {},
    }
    report_path = args.output / "export-report.json"

    def save() -> None:
        report["peakRSSGB"] = peak_rss_gb()
        report["wallSeconds"] = round(time.monotonic() - started, 1)
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    t0 = time.monotonic()
    report["source"]["verified"] = pg.verify_sources(args.snapshot)
    model, processor = pg.load_model(args.snapshot), pg.load_processor(args.snapshot)
    report["stages"]["load"] = round(time.monotonic() - t0, 1)
    log("load", "done", log_path, seconds=report["stages"]["load"])
    save()

    t0 = time.monotonic()
    (args.output / "tables").mkdir()
    tables = pg.transducer_tables(model)
    shapes = {}
    for name in TABLE_ORDER:
        pg.write_f32(args.output / "tables" / f"{name}.f32", tables[name])
        shapes[name] = list(tables[name].shape)
    vocab = pg.vocabulary(processor)
    if len(vocab["pieces"]) != model.config.vocab_size - 1 and len(vocab["pieces"]) != model.config.vocab_size:
        raise SystemExit(f"the tokenizer has {len(vocab['pieces'])} pieces for vocab_size {model.config.vocab_size}")
    (args.output / "vocabulary.json").write_text(json.dumps(vocab, ensure_ascii=False) + "\n")
    report["stages"]["tables"] = round(time.monotonic() - t0, 1)
    log("tables", "done", log_path, shapes=shapes)
    save()

    t0 = time.monotonic()
    config = model.config.to_dict()
    graph = pg.EncoderGraph(model, pg.DTYPES[args.dtype]).eval()
    report["conversion"]["encoder"] = convert(graph, args.output / ASSET, args.dtype, not args.dynamic)
    del graph, model
    report["stages"]["export"] = round(time.monotonic() - t0, 1)
    log("export", "done", log_path, **report["conversion"]["encoder"])
    save()

    (args.output / "LICENSE").write_text(license_text())
    (args.output / "NOTICE").write_text(notice(args.dtype))
    (args.output / "README.md").write_text(readme(args.dtype))
    files = {str(p.relative_to(args.output)): {"bytes": p.stat().st_size, "sha256": pg.sha256_file(p)}
             for p in tree_files(args.output) if str(p.relative_to(args.output)) not in NOT_BUNDLE}
    report["bundleBytes"] = sum(f["bytes"] for f in files.values())
    (args.output / ".aether").mkdir()
    manifest_path = args.output / ".aether/aether.json"
    manifest_path.write_text(json.dumps(manifest(files, shapes, config, report, args.platform, args.dtype,
                                                      not args.dynamic), indent=2)
                             + "\n")
    report["aetherJSONSHA256"] = pg.sha256_file(manifest_path)
    save()
    sums = [f"{pg.sha256_file(p)}  {p.relative_to(args.output)}" for p in tree_files(args.output)
            if p.name not in ("SHA256SUMS", "forge-log.jsonl")]
    (args.output / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps({"conversion": report["conversion"], "bundleBytes": report["bundleBytes"],
                      "peakRSSGB": report["peakRSSGB"], "wallSeconds": report["wallSeconds"]}, indent=1))


if __name__ == "__main__":
    main()
