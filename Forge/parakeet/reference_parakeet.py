#!/usr/bin/env python3
"""Records the Parakeet TDT gate's references: the unmodified upstream model (Transformers' `ParakeetForTDT`,
float32, CPU) on fetch_upstream.py's clips.

    Forge/.venv/bin/python -I Forge/parakeet/reference_parakeet.py --output <new reference dir> \
        [--snapshot DIR] [--clips DIR]

For each clip: the processor's features (`ParakeetFeatureExtractor`), the projected encoder output
(`get_audio_features(...).pooler_output`), and `generate`'s greedy TDT decode (every step's token and duration),
the emitted tokens with the encoder frame each was emitted on, and `batch_decode`'s text. Also checks that the host
decoder (`Transducer.greedy` on the exported tables) reproduces upstream's tokens and frames from the float32 encoder
output exactly, and that `detokenize` reproduces `batch_decode`. Writes:

    OUTPUT/references.json            the index: versions, pins, totals (WER against the transcripts)
    OUTPUT/<clip id>/case.json        lengths, steps, tokens, frames, text, word errors
    OUTPUT/<clip id>/features.f32     [melFrames, 128]
    OUTPUT/<clip id>/encoded.f32      [encoderFrames, 640]

CPU only; about a second per clip after a few seconds' load.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parakeet_graphs as pg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, default=pg.DEFAULT_SNAPSHOT)
    ap.add_argument("--clips", type=Path, default=pg.DEFAULT_CLIPS)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("output directory already exists; choose a new directory")
    verified = pg.verify_sources(args.snapshot)
    clips = json.loads((args.clips / "clips.json").read_text())
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    model, processor = pg.load_model(args.snapshot), pg.load_processor(args.snapshot)
    config = model.config
    tables = pg.transducer_tables(model)
    transducer = pg.Transducer(tables, config.blank_token_id, list(config.durations))
    vocab = pg.vocabulary(processor)
    args.output.mkdir(parents=True)

    cases, errors, words, failures = [], 0, 0, []
    for clip in clips["clips"]:
        path = args.clips / clip["file"]
        if pg.sha256_file(path) != clip["sha256"]:
            raise SystemExit(f"{path} differs from clips.json")
        audio = pg.read_wav(path)
        t0 = time.monotonic()
        inputs = processor(audio, sampling_rate=pg.SAMPLE_RATE, return_tensors="pt")
        features, mask = inputs["input_features"], inputs["attention_mask"]
        valid_mel = int(mask.sum())
        encoded = model.get_audio_features(input_features=features, attention_mask=mask).pooler_output[0]
        valid_encoder = pg.encoder_length(valid_mel)
        generated = model.generate(**inputs)
        seconds = round(time.monotonic() - t0, 3)
        sequence = generated.sequences[0].tolist()[1:]           # drop the start (blank) token
        step_durations = generated.durations[0].tolist()[1:]     # its zero duration too
        tokens, frames, frame = [], [], 0
        for token, duration in zip(sequence, step_durations):
            if token != config.blank_token_id:
                tokens.append(int(token))
                frames.append(frame)
            frame += int(duration)
        text = processor.batch_decode(generated.sequences, skip_special_tokens=True)[0]

        host = transducer.greedy(encoded.numpy()[:valid_encoder], valid_encoder)
        if host["tokens"] != tokens or host["frames"] != frames:
            failures.append(f"{clip['id']}: the host decoder's tokens differ from upstream's")
        if pg.detokenize(vocab, tokens) != text:
            failures.append(f"{clip['id']}: detokenize gives {pg.detokenize(vocab, tokens)!r}, upstream {text!r}")
        e, n = pg.word_errors(clip["text"], text)
        errors, words = errors + e, words + n

        folder = args.output / clip["id"]
        folder.mkdir()
        pg.write_f32(folder / "features.f32", features[0].numpy())
        pg.write_f32(folder / "encoded.f32", encoded.numpy())
        case = {"id": clip["id"], "transcript": clip["text"], "samples": clip["samples"],
                "melFrames": int(features.shape[1]), "validMelFrames": valid_mel,
                "encoderFrames": int(encoded.shape[0]), "validEncoderFrames": valid_encoder,
                "steps": [[int(t), int(d)] for t, d in zip(sequence, step_durations)],
                "tokens": tokens, "frames": frames, "text": text, "wordErrors": e, "words": n, "seconds": seconds}
        (folder / "case.json").write_text(json.dumps(case, indent=1) + "\n")
        cases.append({"name": clip["id"], "melFrames": case["melFrames"], "tokens": len(tokens), "wordErrors": e})
        print(f"[reference] {clip['id']}: {valid_mel} mel frames, {len(tokens)} tokens, {e}/{n} word errors, "
              f"{seconds} s: {text}", file=sys.stderr, flush=True)

    index = {"schema": 1, "source": {"repository": pg.REPO, "revision": pg.REVISION, "verified": verified},
             "clips": {"dataset": clips["dataset"], "revision": clips["revision"]},
             "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy", "librosa")},
             "precision": "float32, CPU", "blank": config.blank_token_id, "durations": list(config.durations),
             "wer": round(errors / max(words, 1), 4), "wordErrors": errors, "words": words,
             "hostDecoderFailures": failures, "cases": cases}
    (args.output / "references.json").write_text(json.dumps(index, indent=1) + "\n")
    print(json.dumps({"wer": index["wer"], "cases": len(cases), "hostDecoderFailures": failures}))
    if failures:
        raise SystemExit("the host decoder or detokenizer disagrees with upstream")


if __name__ == "__main__":
    main()
