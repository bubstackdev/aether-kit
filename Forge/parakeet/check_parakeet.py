#!/usr/bin/env python3
"""The Parakeet TDT gate: the exported bundle (encoder graph on the GPU, transducer tables on the host) against
reference_parakeet.py's upstream float32 CPU references.

    Forge/.venv/bin/python -I Forge/parakeet/check_parakeet.py --bundle <bundle dir> --reference <reference dir> \
        --report <new check-report.json>

Using only the bundle (its manifest's roles, buckets and tables, its vocabulary), for every reference case:
- the reference features, zero-padded to the smallest `tdt.melBuckets` bucket, with the valid count, through the
  graph: the valid encoder frames' relative L2 against upstream's projected encoder output <= ENCODED_BAR;
- the greedy TDT decode of the graph's output with the bundle's tables: tokens identical to upstream's
  (token-exact greedy), each token's frame within FRAME_SLACK of upstream's (a float16 encoder can tip a duration
  decision by one frame), and `detokenize` identical to upstream's `batch_decode`;
- the same decode of upstream's own float32 encoder output: identical too (the host decoder on its own);
- a repeat graph run that is bit-identical.
Overall: the bundle's word error rate against the transcripts no worse than upstream's + WER_SLACK. Also checks the
graph's descriptor (features [1, F, 128], length [1], encoded [1, F/8, 640]) at every bucket a case uses. Exits
nonzero when a bar fails. GPU, about a minute (each bucket specializes once).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parakeet_graphs as pg  # noqa: E402

ENCODED_BAR = 0.02
WER_SLACK = 0.005
FRAME_SLACK = 1        # encoder frames (80 ms) a token's timestamp may move


class Graph:
    def __init__(self, path: Path, function: str, compute: str, reshapes: bool) -> None:
        import coreai.runtime as rt
        self.rt = rt
        options = (rt.SpecializationOptions.cpu_only() if compute == "cpu" else
                   rt.SpecializationOptions.from_preferred_compute_unit_kind(rt.ComputeUnitKind.gpu()))
        if reshapes:
            # The manifest's `expectFrequentReshapes`, as the Swift runtime sets it (Graph.swift).
            names = [n for n in ("expect_frequent_reshapes", "expectFrequentReshapes") if hasattr(options, n)]
            if not names:
                raise SystemExit("this coreai runtime's SpecializationOptions has no frequent-reshapes option: "
                                 + ", ".join(n for n in dir(options) if not n.startswith("_")))
            setattr(options, names[0], True)
        self.model = asyncio.run(rt.AIModel.load(path, options))
        self.default = function
        self.functions = {}

    def function(self, name: str | None = None):
        name = name or self.default
        if name not in self.functions:
            self.functions[name] = self.model.load_function(name)
        return self.functions[name]

    def input_dtype(self, name: str) -> str:
        return str(self.function().desc.input_descriptor(name).dtype)

    def __call__(self, function: str | None = None, **feeds: np.ndarray) -> dict[str, np.ndarray]:
        rt = self.rt
        loaded = self.function(function)

        async def go():
            out = await loaded({k: rt.NDArray(np.ascontiguousarray(v)) for k, v in feeds.items()}, {})
            return {k: v.numpy().copy() for k, v in out.items()}
        return asyncio.run(go())


def load_tables(bundle: Path, manifest: dict) -> dict[str, np.ndarray]:
    tables = {}
    for name, spec in manifest["tables"].items():
        if spec["dtype"] != "float32":
            raise SystemExit(f"table {name}: expected float32")
        tables[name] = pg.read_f32(bundle / spec["file"], spec["shape"])
    return tables


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--reshapes", choices=["on", "off"], help="override the manifest's expectFrequentReshapes")
    args = ap.parse_args()
    if args.report.exists():
        raise SystemExit("report already exists; choose a new path")
    manifest = json.loads((args.bundle / ".aether/aether.json").read_text())
    index = json.loads((args.reference / "references.json").read_text())
    spec, tdt = manifest["graphs"]["encoder"], manifest["tdt"]
    names = {"features": spec["inputs"]["features"], "length": spec["inputs"]["length"],
             "encoded": spec["outputs"]["encoded"]}
    vocab = json.loads((args.bundle / tdt["vocabulary"].split(":", 1)[1]).read_text())
    transducer = pg.Transducer(load_tables(args.bundle, manifest), tdt["blankId"], tdt["durations"])
    checks: list[dict] = []

    def record(name: str, value: float, bar: float, passed: bool, **extra) -> None:
        checks.append({"check": name, "value": value, "bar": bar, "passed": bool(passed), **extra})
        print(f"[check] {'PASS' if passed else 'FAIL'} {name}: {value} (bar {bar})", file=sys.stderr, flush=True)

    started = time.monotonic()
    t0 = time.monotonic()
    reshapes = spec.get("expectFrequentReshapes", False) if args.reshapes is None else args.reshapes == "on"
    graph = Graph(args.bundle / spec["file"].split(":", 1)[1], spec["function"], spec["compute"], reshapes)
    load_seconds = round(time.monotonic() - t0, 2)
    bucket_functions = {e["value"]: e["function"] for e in spec.get("buckets", {}).get("entries", [])}
    feature_dtype = np.float16 if graph.input_dtype(names["features"]).endswith("float16") else np.float32
    errors, words, timings, buckets_seen = 0, 0, [], set()
    for entry in index["cases"]:
        folder = args.reference / entry["name"]
        case = json.loads((folder / "case.json").read_text())
        mels = manifest["preprocess"]["audio"]["nMels"]
        features = pg.read_f32(folder / "features.f32", [case["melFrames"], mels])
        want = pg.read_f32(folder / "encoded.f32", [case["encoderFrames"], 640])
        valid_mel, valid_encoder = case["validMelFrames"], case["validEncoderFrames"]
        if pg.encoder_length(valid_mel) != valid_encoder:
            raise SystemExit(f"{case['id']}: encoder length formula disagrees with the reference")
        bucket = next((b for b in tdt["melBuckets"] if b >= valid_mel), None)
        if bucket is None:
            record(f"{case['id']}.bucket", valid_mel, tdt["maxMelFrames"], False)
            continue
        padded = np.zeros((1, bucket, mels), dtype=np.float32)
        padded[0, :valid_mel] = features[:valid_mel]
        feeds = {names["features"]: padded.astype(feature_dtype), names["length"]: np.array([valid_mel], np.int32)}
        t0 = time.monotonic()
        out = graph(bucket_functions.get(bucket), **feeds)
        timings.append({"case": case["id"], "bucket": bucket, "seconds": round(time.monotonic() - t0, 4)})
        encoded = out[names["encoded"]].astype(np.float32)
        if bucket not in buckets_seen:
            ok = list(encoded.shape) == [1, bucket // tdt["subsampling"], 640]
            record(f"descriptor.bucket{bucket}", float(ok), 1.0, ok, shape=list(encoded.shape))
            buckets_seen.add(bucket)
        encoded = encoded[0, :valid_encoder]
        e = pg.rel_l2(encoded, want[:valid_encoder])
        record(f"{case['id']}.encoded.relL2", round(e, 6), ENCODED_BAR, e <= ENCODED_BAR,
               maxAbs=float(np.abs(encoded - want[:valid_encoder]).max()))
        again = graph(bucket_functions.get(bucket), **feeds)
        same = np.array_equal(again[names["encoded"]], out[names["encoded"]])
        record(f"{case['id']}.repeat.exact", float(same), 1.0, same)

        host = transducer.greedy(want[:valid_encoder], valid_encoder, tdt["maxSymbolsPerStep"])
        exact = host["tokens"] == case["tokens"] and host["frames"] == case["frames"]
        record(f"{case['id']}.hostDecoder.tokens", float(exact), 1.0, exact)
        decoded = transducer.greedy(encoded, valid_encoder, tdt["maxSymbolsPerStep"])
        exact = decoded["tokens"] == case["tokens"]
        text = pg.detokenize(vocab, decoded["tokens"])
        record(f"{case['id']}.tokens", float(exact), 1.0, exact,
               **({} if exact else {"text": text, "reference": case["text"]}))
        # Timestamps: a reduced-precision encoder may tip a duration decision by one frame (80 ms).
        if exact:
            shifts = [abs(a - b) for a, b in zip(decoded["frames"], case["frames"])]
            worst = max(shifts, default=0)
            record(f"{case['id']}.frames.maxShift", worst, FRAME_SLACK, worst <= FRAME_SLACK,
                   shifted=sum(1 for d in shifts if d))
        same_text = text == case["text"]
        record(f"{case['id']}.text", float(same_text), 1.0, same_text)
        e, n = pg.word_errors(case["transcript"], text)
        errors, words = errors + e, words + n
    del graph
    wer = errors / max(words, 1)
    record("wer", round(wer, 4), round(index["wer"] + WER_SLACK, 4), wer <= index["wer"] + WER_SLACK,
           referenceWER=index["wer"], words=words)
    passed = all(c["passed"] for c in checks)
    args.report.write_text(json.dumps({"passed": passed, "seconds": round(time.monotonic() - started, 1),
                                       "loadSeconds": load_seconds, "runSeconds": timings,
                                       "featureDType": np.dtype(feature_dtype).name,
                                       "expectFrequentReshapes": reshapes,
                                       "bundle": str(args.bundle), "reference": str(args.reference),
                                       "aetherJSONSHA256": pg.sha256_file(args.bundle / ".aether/aether.json"),
                                       "checks": checks}, indent=2) + "\n")
    if not passed:
        raise SystemExit("parity check failed")


if __name__ == "__main__":
    main()
