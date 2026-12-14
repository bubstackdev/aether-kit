#!/usr/bin/env python3
"""Hermetic CPU test of the Parakeet TDT export contract on a tiny random ParakeetForTDT (no checkpoint, no Core AI).

    Forge/.venv/bin/python -I Forge/parakeet/test_parakeet_graphs.py

Builds a randomly initialised ParakeetForTDT with the real architecture (conv subsampling by 8, relative-position
conformer blocks, 2-layer LSTM prediction network, token-and-duration joint) and every size shrunk, and checks:
- `encoder_length` and the export patch's integer `subsampling_output_length` equal upstream's
  `_get_subsampling_output_length` for every length up to 600;
- `EncoderGraph` (float32, export patches on) equals upstream's `get_audio_features(...).pooler_output` on unpadded
  input, and zero-padded to a bucket with the valid count its valid rows are unchanged (rel L2 <= 1e-5);
- in float16 the padded graph has no NaN or infinity anywhere and stays near float32 (rel L2 <= 0.02);
- `torch.export` with the dynamic mel-frame axis, and static at a bucket, succeed and equal eager at two bucket sizes;
- `Transducer.greedy` on the tables gives upstream `generate`'s tokens and frames exactly;
- `detokenize` joins pieces, maps the word boundary and byte pieces, drops special tokens;
- the sample manifest's tables and `preprocess.audio` agree with the model and Transformers' feature extractor.
Exits nonzero on a failure. A few seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_parakeet  # noqa: E402
import parakeet_graphs as pg  # noqa: E402

VOCAB, BLANK, MELS = 33, 32, 128
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[test] {'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), file=sys.stderr, flush=True)
    if not ok:
        failures.append(name)


def tiny_model():
    from transformers import ParakeetForTDT, ParakeetTDTConfig

    config = ParakeetTDTConfig(
        encoder_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
                        "num_key_value_heads": 4, "num_mel_bins": MELS, "subsampling_conv_channels": 8,
                        "conv_kernel_size": 9, "scale_input": False, "dropout": 0.0, "dropout_positions": 0.0,
                        "attention_dropout": 0.0, "activation_dropout": 0.0, "layerdrop": 0.0,
                        "attention_bias": False, "convolution_bias": False},
        vocab_size=VOCAB, blank_token_id=BLANK, decoder_hidden_size=16, num_decoder_layers=2,
        durations=[0, 1, 2, 3, 4], pad_token_id=2)
    torch.manual_seed(0)
    model = ParakeetForTDT(config).eval()
    with torch.no_grad():
        for module in model.modules():                       # non-trivial batch-norm statistics
            if isinstance(module, torch.nn.BatchNorm1d):
                module.running_mean.normal_(0, 0.1)
                module.running_var.uniform_(0.5, 1.5)
        # Mostly duration 1 and a token on most frames: a decode that walks the frames and emits, as a trained model
        # does on speech (random weights alone leave blank winning everywhere).
        model.joint.head.bias[VOCAB:] = torch.tensor([-4.0, 3.0, 0.0, -1.0, -2.0])
        model.joint.head.bias[:BLANK] += 2.0
    model.generation_config.decoder_start_token_id = BLANK
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 2
    # As the checkpoint's generation_config: `generate` picks the token from every head output, so the duration logits
    # are suppressed there (the TDT update reads durations from the raw logits).
    model.generation_config.suppress_tokens = list(range(VOCAB, VOCAB + 5))
    return model


def features(frames: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, frames, MELS, generator=g)


def main() -> None:
    torch.set_grad_enabled(False)
    model = tiny_model()

    lengths = torch.arange(1, 601)
    upstream = model.encoder._get_subsampling_output_length(lengths).tolist()
    check("encoder_length", [pg.encoder_length(int(n)) for n in lengths] == upstream)
    check("subsampling_output_length", pg.subsampling_output_length(model.encoder, lengths).tolist() == upstream)

    graph = pg.EncoderGraph(model, torch.float32).eval()
    for valid, bucket in [(301, 512), (517, 1024), (256, 256)]:
        x = features(valid, valid)
        mask = torch.ones(1, valid, dtype=torch.bool)
        want = model.get_audio_features(input_features=x, attention_mask=mask).pooler_output[0]
        n = pg.encoder_length(valid)
        with pg.export_patches():
            got = graph(x, torch.tensor([valid], dtype=torch.int32))[0]
            padded = torch.zeros(1, bucket, MELS)
            padded[0, :valid] = x[0]
            got_padded = graph(padded, torch.tensor([valid], dtype=torch.int32))[0]
        check(f"graph.unpadded.{valid}", pg.rel_l2(got[:n].numpy(), want[:n].numpy()) <= 1e-5,
              f"{pg.rel_l2(got[:n].numpy(), want[:n].numpy()):.2e}")
        check(f"graph.padded.{valid}->{bucket}", got_padded.shape[0] == bucket // 8
              and pg.rel_l2(got_padded[:n].numpy(), want[:n].numpy()) <= 1e-5,
              f"{pg.rel_l2(got_padded[:n].numpy(), want[:n].numpy()):.2e}")

    half = pg.EncoderGraph(tiny_model(), torch.float16).eval()
    valid, bucket = 301, 512
    x = torch.zeros(1, bucket, MELS)
    x[0, :valid] = features(valid, 7)[0]
    with pg.export_patches():
        got16 = half(x, torch.tensor([valid], dtype=torch.int32))[0]
        got32 = graph(x, torch.tensor([valid], dtype=torch.int32))[0]
    n = pg.encoder_length(valid)
    check("graph.float16.finite", bool(torch.isfinite(got16).all()))
    check("graph.float16.near", pg.rel_l2(got16[:n].numpy(), got32[:n].numpy()) <= 0.02,
          f"{pg.rel_l2(got16[:n].numpy(), got32[:n].numpy()):.2e}")

    program = export_parakeet.export_program(graph, example_frames=512).module()
    for valid, bucket in [(200, 256), (900, 1024)]:
        static = export_parakeet.export_program(graph, example_frames=bucket, dynamic=False).module()
        x = torch.zeros(1, bucket, MELS)
        x[0, :valid] = features(valid, valid)[0]
        length = torch.tensor([valid], dtype=torch.int32)
        with pg.export_patches():
            eager = graph(x, length)
        exported = program(x, length)
        check(f"export.dynamic.{bucket}", exported.shape == eager.shape
              and pg.rel_l2(exported.numpy(), eager.numpy()) <= 1e-6)
        fixed = static(x, length)
        check(f"export.static.{bucket}", fixed.shape == eager.shape and pg.rel_l2(fixed.numpy(), eager.numpy()) <= 1e-6)

    tables = pg.transducer_tables(model)
    transducer = pg.Transducer(tables, BLANK, [0, 1, 2, 3, 4])
    for valid in [160, 480]:
        x = features(valid, 100 + valid)
        mask = torch.ones(1, valid, dtype=torch.long)
        encoded = model.get_audio_features(input_features=x, attention_mask=mask).pooler_output[0].numpy()
        n = pg.encoder_length(valid)
        generated = model.generate(input_features=x, attention_mask=mask)
        tokens, frames, frame = [], [], 0
        for token, duration in zip(generated.sequences[0].tolist()[1:], generated.durations[0].tolist()[1:]):
            if token != BLANK:
                tokens.append(token)
                frames.append(frame)
            frame += duration
        host = transducer.greedy(encoded[:n], n, max_symbols=10**6)
        check(f"transducer.greedy.{valid}", host["tokens"] == tokens and host["frames"] == frames and len(tokens) > 3,
              f"{len(tokens)} tokens")

    vocab = {"pieces": ["<unk>", "▁he", "llo", "▁w", "orld", "<0xC3>", "<0xA9>", "<blank>"], "special": [0, 7],
             "wordBoundary": "▁"}
    check("detokenize", pg.detokenize(vocab, [1, 2, 3, 4, 0, 7, 5, 6]) == "hello worldé")

    sample = export_parakeet.sample_manifest("macos")
    shapes = {k: list(v.shape) for k, v in tables.items()}
    check("manifest.tables", sorted(sample["tables"]) == sorted(shapes)
          and all(len(sample["tables"][k]["shape"]) == len(shapes[k]) for k in shapes))
    check("manifest.roles", sample["graphs"]["encoder"]["inputs"] == {"features": "features", "length": "length"}
          and sample["graphs"]["encoder"]["outputs"] == {"encoded": "encoded"})
    from transformers import ParakeetFeatureExtractor
    fe = ParakeetFeatureExtractor(feature_size=128)
    audio = sample["preprocess"]["audio"]
    check("manifest.preprocess", (audio["nMels"], audio["hop"], audio["nFFT"], audio["windowLength"],
                                  audio["preemphasis"], audio["sampleRate"])
          == (fe.feature_size, fe.hop_length, fe.n_fft, fe.win_length, fe.preemphasis, fe.sampling_rate))
    check("buckets", all(b % pg.SUBSAMPLING == 0 for b in pg.MEL_BUCKETS) and pg.bucket_for(1) == pg.MEL_BUCKETS[0]
          and pg.bucket_for(pg.MAX_MEL_FRAMES + 1) is None)

    if failures:
        raise SystemExit(f"{len(failures)} failed: {', '.join(failures)}")
    print("all passed", file=sys.stderr)


if __name__ == "__main__":
    main()
