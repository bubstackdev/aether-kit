#!/usr/bin/env python3
"""Fetches the pinned Parakeet TDT 0.6B v3 snapshot and the gate's audio, and verifies both against source-pins.json.

    Forge/.venv/bin/python -I Forge/parakeet/fetch_upstream.py [--snapshot DIR] [--dataset DIR] [--clips DIR] [--count N]

- The model's Transformers files at the pinned revision (not the .nemo or .gguf copies), ~2.5 GB, into `--snapshot`
  (default: the Hugging Face cache's snapshot folder for the revision).
- hf-internal-testing/librispeech_asr_dummy's parquet at its pinned revision, into `--dataset`.
- The first `--count` utterances (default 16) decoded from the parquet's FLAC to 16-bit mono WAV in `--clips`, with
  `clips.json` (id, transcript, samples, SHA-256). LibriSpeech's samples are 16-bit, so the WAVs are lossless.

Idempotent: files that already match their pins are not downloaded again. Needs the network once.
"""
import argparse
import io
import json
import sys
import wave
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parakeet_graphs as pg  # noqa: E402


def fetch(repo: str, revision: str, pins: dict[str, str], root: Path, repo_type: str) -> None:
    from huggingface_hub import hf_hub_download
    root.mkdir(parents=True, exist_ok=True)
    for name, want in sorted(pins.items()):
        path = root / name
        if path.is_file() and pg.sha256_file(path) == want:
            continue
        hf_hub_download(repo, name, revision=revision, repo_type=repo_type, local_dir=root)
    pg.verify_files(root, pins)


def extract(parquet: Path, clips: Path, count: int) -> None:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    rows = pq.read_table(parquet).to_pylist()[:count]
    clips.mkdir(parents=True, exist_ok=True)
    index = []
    for row in rows:
        samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
        if rate != pg.SAMPLE_RATE or samples.ndim != 1:
            raise SystemExit(f"{row['id']}: expected mono {pg.SAMPLE_RATE} Hz, found {samples.shape} at {rate}")
        path = clips / f"{row['id']}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
        index.append({"id": row["id"], "text": row["text"], "samples": int(samples.shape[0]),
                      "file": path.name, "sha256": pg.sha256_file(path)})
    (clips / "clips.json").write_text(json.dumps({"dataset": pg.DATASET, "revision": pg.DATASET_REVISION,
                                                  "clips": index}, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, default=pg.DEFAULT_SNAPSHOT)
    ap.add_argument("--dataset", type=Path, default=pg.DEFAULT_DATASET)
    ap.add_argument("--clips", type=Path, default=pg.DEFAULT_CLIPS)
    ap.add_argument("--count", type=int, default=16)
    args = ap.parse_args()
    fetch(pg.REPO, pg.REVISION, pg.PINS["files"], args.snapshot, "model")
    fetch(pg.DATASET, pg.DATASET_REVISION, pg.PINS["dataset"]["files"], args.dataset, "dataset")
    extract(args.dataset / "clean/validation-00000-of-00001.parquet", args.clips, args.count)
    print(json.dumps({"snapshot": str(args.snapshot), "dataset": str(args.dataset), "clips": str(args.clips)}))


if __name__ == "__main__":
    main()
