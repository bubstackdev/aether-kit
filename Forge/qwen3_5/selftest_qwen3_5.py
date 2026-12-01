#!/usr/bin/env python3
"""Core AI self-test of the export graphs on the tiny random Qwen3.5 of test_qwen3_5_graphs.py (no checkpoint).

    scripts/gpu-lease -- Forge/.venv/bin/python -I Forge/qwen3_5/selftest_qwen3_5.py [--compute float32|float16]
        [--text-only]

Converts the tower and the decoder (one function: the token axis 1..CALL_TOKENS, the running positions and the KV
capacity dynamic) and runs them on the GPU through the Python runtime as the Swift driver feeds them: each image
through the tower into the static slots, the prompt in calls of CALL_TOKENS (the last one shorter), then greedy tokens
one at a time. Compared with the eager graphs (the hermetic test's float32 parity
with upstream carries over): every call's logits, and every state after the prompt. This is where Core AI's own
rules show (2026-11-10 spike: an integer-index write into the conv state was dropped; a one-row matmul wrote the value
cache in the wrong layout). A tiny model: each new length re-specializes, but at kilobytes a graph; the run still
stops itself past 2 GB of MPSGraph temp.

`--text-only` checks the `--text-only` export's graphs instead (no tower): TextDecoder's one dynamic function, fed a
text prompt in calls of CALL_TOKENS, and the `--step-function` pair (a static one-token `main` and a static
CALL_TOKENS `prefill` sharing weights and states), fed whole chunks to `prefill` and the rest to `main`; each then
greedy one token at a time, against the eager graph.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen3_5_graphs as qg  # noqa: E402
import test_qwen3_5_graphs as tt  # noqa: E402

STATES = ["keyCache", "valueCache", "convState", "recState"]
INPUTS = ["input_ids", "position_ids", "image_embeds", "image_positions", "rope_shift_start", "rope_shift_amount"]
TEXT_INPUTS = INPUTS[:2]


def convert(functions: dict, path: Path, states: list[str], inputs: list[str], outputs: list[str]) -> None:
    import coreai_torch as ct
    converter = ct.TorchConverter(mode=ct.TorchConverter.Mode.RELEASE)
    for name, (module, example, dynamic) in functions.items():
        with torch.no_grad():
            ep = torch.export.export(module, example, dynamic_shapes=dynamic, strict=False)
            ep = ep.run_decompositions(ct.get_decomp_table())
        if len(ep.graph_signature.user_inputs_to_mutate) != len(states):
            raise SystemExit(f"{name}: {len(ep.graph_signature.user_inputs_to_mutate)} mutated inputs for {states}")
        converter.add_exported_program(ep, input_names=inputs, output_names=outputs, state_names=states,
                                       entrypoint_name=name)
    program = converter.to_coreai()
    program.optimize()
    program.save_asset(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", choices=["float32", "float16"], default="float32")
    ap.add_argument("--embedding-bits", type=int, choices=[8, 16], default=16)
    ap.add_argument("--text-only", action="store_true", help="the --text-only graphs (one function, and the pair)")
    args = ap.parse_args()
    import coreai.runtime as rt
    torch.set_grad_enabled(False)
    dt = {"float32": torch.float32, "float16": torch.float16}[args.compute]
    bar = 1e-4 if dt == torch.float32 else 2e-2
    failures = []

    def check(name: str, ok: bool, detail="") -> None:
        print(f"[selftest] {'PASS' if ok else 'FAIL'} {name} {detail}", file=sys.stderr, flush=True)
        if not ok:
            failures.append(name)

    if args.text_only:
        text_only(args, dt, bar, check)
        if failures:
            raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
        print("all checks passed", file=sys.stderr)
        return
    model = tt.tiny_model()
    tower = qg.VisionTower(model.model.visual, capacity=tt.CAPACITY, dtype=torch.float32, storage=dt,
                           output=dt).eval()
    decoder = qg.Decoder(model, slots=tt.SLOTS, images=tt.IMAGES, dtype=dt, attention=torch.float32,
                         storage=dt).eval()
    eager = qg.Decoder(model, slots=tt.SLOTS, images=tt.IMAGES, dtype=dt, attention=torch.float32,
                       storage=dt).eval()
    if args.embedding_bits == 8:
        decoder.quantize_embedding()
        eager.quantize_embedding()
    work = Path(tempfile.mkdtemp(prefix="qwen3_5-selftest-"))
    temp = Path(subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True).stdout.strip())
    mps = temp / "com.apple.MetalPerformanceShadersGraph"

    def guard():
        mine = sum(f.stat().st_size for d in mps.glob(f"mpsgraph-{os.getpid()}-*") for f in d.rglob("*") if f.is_file())
        if mine > 2 * 2**30:
            raise SystemExit(f"guard: {mine / 2**30:.1f} GB of MPSGraph temp")

    try:
        convert({"main": (tower, tower.example((8, 8)), None)}, work / "vision.aimodel", [], ["patches", "grid"],
                ["image_embeds"])
        convert({"main": (decoder, *decoder.example())}, work / "decoder.aimodel", STATES, INPUTS, ["logits"])
        gpu = rt.SpecializationOptions.from_preferred_compute_unit_kind(rt.ComputeUnitKind.gpu())
        vision = asyncio.run(rt.AIModel.load(work / "vision.aimodel", gpu)).load_function("main")
        graph = asyncio.run(rt.AIModel.load(work / "decoder.aimodel", gpu))
        fns = {"main": graph.load_function("main")}

        def call(fn, feeds, state=None):
            guard()

            async def go():
                o = await (fn({k: rt.NDArray(np.ascontiguousarray(v)) for k, v in feeds.items()}, state)
                           if state is not None else fn({k: rt.NDArray(np.ascontiguousarray(v)) for k, v in feeds.items()}))
                return {k: v.numpy().copy() for k, v in o.items()}
            return asyncio.run(go())

        rng = np.random.default_rng(0)
        grids = [(6, 6), (4, 16), (8, 8), (12, 8), (10, 10)]
        while True:
            ids, starts = tt.prompt(grids, rng)
            if any(st < qg.CALL_TOKENS < st + h * w // 4 for st, (h, w) in zip(starts, grids)):
                break
        npdt = np.float32 if dt == torch.float32 else np.float16
        image = np.zeros((tt.SLOTS, tt.HIDDEN), dtype=npdt)
        base = 0
        for h, w in grids:
            pv = torch.randn(h * w, 1536)
            tokens = h * w // 4
            padded = qg.pad_patches(pv.numpy(), tt.CAPACITY)
            got = call(vision, {"patches": padded, "grid": np.array([h, w], dtype=np.int32)})["image_embeds"]
            want = tower(torch.from_numpy(padded), torch.tensor([h, w], dtype=torch.int32)).float().numpy()
            check(f"vision.{h}x{w}", qg.cosine(got[:tokens], want[:tokens]) > 0.9999 and not got[tokens:].any(),
                  qg.cosine(got[:tokens], want[:tokens]))
            image[base:base + tokens] = got[:tokens]
            base += tokens
        positions, start, amount = qg.plan_images(starts, grids, slots=tt.SLOTS, images=tt.IMAGES)
        ext = qg.extension_ids(ids, tt.VOCAB, tt.PAD)
        statics = {"image_embeds": image, "image_positions": positions, "rope_shift_start": start,
                   "rope_shift_amount": amount}
        length, capacity = len(ext), len(ext) + 16
        shapes = [tuple(t.shape) for t in eager.empty_state(capacity)]
        dtypes = [t.dtype for t in eager.empty_state(capacity)]
        state = {n: rt.NDArray(np.zeros(s, dtype=np.float32 if d == torch.float32 else np.float16))
                 for n, s, d in zip(STATES, shapes, dtypes)}
        mine = eager.empty_state(capacity)
        torch_statics = [torch.from_numpy(image), torch.from_numpy(positions), torch.from_numpy(start),
                         torch.from_numpy(amount)]

        def both(fn, lo, hi):
            feeds = {"input_ids": ext[lo:hi][None], "position_ids": np.arange(hi, dtype=np.int32)[None], **statics}
            got = call(fns[fn], feeds, state)["logits"][0, 0]
            want = eager(torch.from_numpy(ext[lo:hi])[None], torch.arange(hi, dtype=torch.int32)[None],
                         *torch_statics, *mine)[0, 0].numpy()
            return got, want

        i, worst = 0, 0.0
        while i < length:
            n = min(qg.CALL_TOKENS, length - i)
            got, want = both("main", i, i + n)
            worst = max(worst, qg.rel_l2(got, want))
            i += n
        check("decoder.prompt.logits", worst <= bar, f"worst rel L2 {worst:.3g}")
        for name, t in zip(STATES, mine):
            g_, w_ = state[name].numpy().astype(np.float32), t.float().numpy()
            rows = slice(None) if name in ("convState", "recState") else (slice(None),) * 3 + (slice(0, length),)
            check(f"state.{name}", qg.rel_l2(g_[rows], w_[rows]) <= bar, qg.rel_l2(g_[rows], w_[rows]))
        for step in range(6):
            token = int(got.argmax())
            if token != int(want.argmax()):
                check(f"greedy.step{step}.argmax", False)
            ext = np.append(ext, np.int32(token))
            got, want = both("main", len(ext) - 1, len(ext))
            check(f"greedy.step{step}", qg.rel_l2(got, want) <= bar, qg.rel_l2(got, want))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
    print("all checks passed", file=sys.stderr)


def text_only(args, dt, bar, check) -> None:
    import coreai.runtime as rt
    model = tt.tiny_model(tie=True)
    decoder = qg.TextDecoder(model, dtype=dt, attention=torch.float32, storage=dt).eval()
    eager = qg.TextDecoder(model, dtype=dt, attention=torch.float32, storage=dt).eval()
    if args.embedding_bits == 8:
        decoder.quantize_embedding()
        eager.quantize_embedding()
    work = Path(tempfile.mkdtemp(prefix="qwen3_5-selftest-text-"))
    temp = Path(subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True).stdout.strip())
    mps = temp / "com.apple.MetalPerformanceShadersGraph"

    def guard():
        mine = sum(f.stat().st_size for d in mps.glob(f"mpsgraph-{os.getpid()}-*") for f in d.rglob("*") if f.is_file())
        if mine > 2 * 2**30:
            raise SystemExit(f"guard: {mine / 2**30:.1f} GB of MPSGraph temp")

    try:
        convert({"main": (decoder, *decoder.example())}, work / "one.aimodel", STATES, TEXT_INPUTS, ["logits"])
        step, prefill = qg.StaticCalls(decoder, 1), qg.StaticCalls(decoder, qg.CALL_TOKENS)
        convert({"main": (step, *step.example()), "prefill": (prefill, *prefill.example())}, work / "pair.aimodel",
                STATES, TEXT_INPUTS, ["logits"])
        gpu = rt.SpecializationOptions.from_preferred_compute_unit_kind(rt.ComputeUnitKind.gpu())
        ids = np.random.default_rng(2).integers(100, 5000, size=3 * qg.CALL_TOKENS + 11).astype(np.int32)
        length, capacity = len(ids), len(ids) + 16
        npdt = np.float32 if dt == torch.float32 else np.float16
        for form in ("one", "pair"):
            graph = asyncio.run(rt.AIModel.load(work / f"{form}.aimodel", gpu))
            fns = {n: graph.load_function(n) for n in (["main"] if form == "one" else ["main", "prefill"])}
            empty = eager.empty_state(capacity)
            state = {n: rt.NDArray(np.zeros(tuple(t.shape), dtype=np.float32 if t.dtype == torch.float32 else npdt))
                     for n, t in zip(STATES, empty)}
            mine = eager.empty_state(capacity)
            seq = ids.copy()

            def both(fn, lo, hi):
                guard()
                feeds = {"input_ids": seq[lo:hi][None], "position_ids": np.arange(hi, dtype=np.int32)[None]}

                async def go():
                    o = await fns[fn]({k: rt.NDArray(np.ascontiguousarray(v)) for k, v in feeds.items()}, state)
                    return o["logits"].numpy().copy()
                got = asyncio.run(go())[0, 0]
                want = eager(torch.from_numpy(seq[lo:hi])[None], torch.arange(hi, dtype=torch.int32)[None],
                             *mine)[0, 0].float().numpy()
                return got, want

            i, worst = 0, 0.0
            while i < length:
                if form == "one":
                    n, fn = min(qg.CALL_TOKENS, length - i), "main"
                else:
                    n = qg.CALL_TOKENS if length - i >= qg.CALL_TOKENS else 1
                    fn = "prefill" if n > 1 else "main"
                got, want = both(fn, i, i + n)
                worst = max(worst, qg.rel_l2(got, want))
                i += n
            check(f"text.{form}.prompt.logits", worst <= bar, f"worst rel L2 {worst:.3g}")
            for name, t in zip(STATES, mine):
                g_, w_ = state[name].numpy().astype(np.float32), t.float().numpy()
                rows = slice(None) if name in ("convState", "recState") else (slice(None),) * 3 + (slice(0, length),)
                check(f"text.{form}.state.{name}", qg.rel_l2(g_[rows], w_[rows]) <= bar, qg.rel_l2(g_[rows], w_[rows]))
            for k in range(6):
                token = int(got.argmax())
                if token != int(want.argmax()):
                    check(f"text.{form}.greedy.step{k}.argmax", False)
                seq = np.append(seq, np.int32(token))
                got, want = both("main", len(seq) - 1, len(seq))
                check(f"text.{form}.greedy.step{k}", qg.rel_l2(got, want) <= bar, qg.rel_l2(got, want))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
