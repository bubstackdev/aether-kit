"""Writes the Swift known answers for `tdt-transcriber@1`'s host half (Tests/AetherSpeechTests/Fixtures/tdt-fixture.json):
small random transducer tables (seeded), encoder frames, and what the reference greedy decode
(`parakeet_graphs.Transducer`) emits from them; and a vocabulary with byte-fallback and special pieces with the text
`parakeet_graphs.detokenize` gives. No model, no network:

    Forge/.venv/bin/python -I Forge/parakeet/fixtures_transducer.py

The tables are float32 values of a few decimal places, so JSON carries them exactly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parakeet_graphs as pg  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[2] / "Tests/AetherSpeechTests/Fixtures/tdt-fixture.json"
VOCAB, HIDDEN, LAYERS, DURATIONS = 7, 8, 2, [0, 1, 2, 3, 4]
BLANK = VOCAB - 1


def rounded(rng: np.random.Generator, shape, scale: float) -> np.ndarray:
    """Values on a 1/1024 grid: exact in float32 and in JSON."""
    return (np.round(rng.normal(0, scale, shape) * 1024) / 1024).astype(np.float32)


def tables(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {"embedding": rounded(rng, (VOCAB, HIDDEN), 1.0)}
    for layer in range(LAYERS):
        out[f"lstm{layer}Weight"] = rounded(rng, (4 * HIDDEN, 2 * HIDDEN), 0.5)
        out[f"lstm{layer}Bias"] = rounded(rng, (4 * HIDDEN,), 0.2)
    out["decoderProjectorWeight"] = rounded(rng, (HIDDEN, HIDDEN), 0.5)
    out["decoderProjectorBias"] = rounded(rng, (HIDDEN,), 0.2)
    out["jointWeight"] = rounded(rng, (VOCAB + len(DURATIONS), HIDDEN), 1.0)
    bias = rounded(rng, (VOCAB + len(DURATIONS),), 0.2)
    bias[BLANK] -= 0.5           # some tokens win
    bias[VOCAB] += 0.25          # some zero-duration steps
    out["jointBias"] = bias
    return out


def main() -> None:
    cases = []
    for seed, frames, valid, max_symbols in [(1, 40, 40, 10), (2, 48, 37, 10), (3, 32, 32, 2)]:
        t = tables(seed)
        encoded = rounded(np.random.default_rng(100 + seed), (frames, HIDDEN), 1.0)
        decoded = pg.Transducer(t, BLANK, DURATIONS).greedy(encoded, valid, max_symbols=max_symbols)
        assert len(decoded["tokens"]) > 3, f"seed {seed}: too few tokens to test"
        cases.append({
            "seed": seed, "maxSymbolsPerStep": max_symbols, "frames": frames, "valid": valid,
            "tables": {k: v.flatten().tolist() for k, v in t.items()},
            "encoded": encoded.flatten().tolist(),
            "tokens": decoded["tokens"], "tokenFrames": decoded["frames"], "tokenDurations": decoded["tokenDurations"],
        })
        print(f"seed {seed}: {len(decoded['tokens'])} tokens, durations {sorted(set(decoded['tokenDurations']))}",
              file=sys.stderr)

    pieces = ["<unk>", "▁the", "▁caf", "<0xC3>", "<0xA9>", "s", "▁", "<pad>", ",", "▁cat"]
    vocab = {"pieces": pieces, "special": [0, 7], "wordBoundary": "▁"}
    texts = []
    for tokens in [[1, 2, 3, 4, 5, 8, 9], [0, 1, 7, 9], [6, 9, 6], [3], [1, 99, 9]]:
        texts.append({"tokens": tokens, "text": pg.detokenize(vocab, tokens)})
    fixture = {"vocabSize": VOCAB, "blankId": BLANK, "hidden": HIDDEN, "layers": LAYERS, "durations": DURATIONS,
               "cases": cases, "vocabulary": vocab, "texts": texts}
    OUTPUT.write_text(json.dumps(fixture, ensure_ascii=False) + "\n")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
