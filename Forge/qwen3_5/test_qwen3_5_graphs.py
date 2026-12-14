#!/usr/bin/env python3
"""Hermetic CPU test of the export graphs' contract on a tiny random Qwen3.5 (no checkpoint, no Core AI).

    Forge/.venv/bin/python -I Forge/qwen3_5/test_qwen3_5_graphs.py

Builds a randomly initialised Qwen3_5ForConditionalGeneration with a small config (the real architecture: three Gated
DeltaNet layers to a gated full-attention layer, partial interleaved M-RoPE, untied head; every size shrunk) and
checks, in float32:
- `delta_scan` on a block equals the one-token recurrence, piece by piece, on large values (the case that broke a
  64-token block in float32), and padded to CALL_TOKENS rows its padding leaves the state exactly as it was;
- `plan_images` + `mrope_positions` equal upstream's `get_rope_index` for prompts with zero to three images;
- `VisionTower` on zero-padded patches equals upstream's tower per image, padding rows zero;
- `Decoder`, fed upstream's tower outputs packed into the slots, gives upstream's last-row logits for a five-image
  prompt as the runtime feeds it (calls of CALL_TOKENS, the last one shorter, a call boundary inside an image), and in
  calls of irregular sizes, and then greedy tokens one at a time (rel L2 <= 1e-4);
- `TextDecoder` (the `--text-only` graph, no image inputs) gives upstream's text-only logits the same way, on an untied
  and on a tied-embedding model (Qwen3.5-0.8B ties its head to the embedding); its `StaticCalls` (`--step-function`)
  the same, fed as the runtime feeds a two-function graph (whole CALL_TOKENS chunks to prefill, the rest one at a time);
  with `rows="all"` it gives upstream's logits at every fed position, and with an MTP head (random `mtp.*` weights)
  each row's draft token equals a plain reference of the head.
Exits nonzero on a failure. A few seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen3_5_graphs as qg  # noqa: E402

VOCAB = 248320
PAD, START, END = 248056, 248053, 248054
SLOTS, IMAGES = 96, 8
CAPACITY = 128                                    # tower patch rows: up to 32 tokens an image
HIDDEN = 64


def tiny_model(tie: bool = False):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config={"vocab_size": VOCAB, "hidden_size": HIDDEN, "intermediate_size": 96, "num_hidden_layers": 8,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-6,
                     "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3
                     + ["full_attention"],
                     "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
                     "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
                     "rope_parameters": {"rope_type": "default", "rope_theta": 10_000_000.0,
                                         "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
                                         "mrope_interleaved": True}},
        vision_config={"depth": 3, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "patch_size": 16,
                       "spatial_merge_size": 2, "temporal_patch_size": 2, "out_hidden_size": HIDDEN,
                       "num_position_embeddings": 64},
        image_token_id=PAD, vision_start_token_id=START, vision_end_token_id=END, tie_word_embeddings=tie)
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    with torch.no_grad():                         # visible logits: random init is near-flat otherwise
        model.model.language_model.embed_tokens.weight.mul_(20)
    return model


def prompt(grids, rng):
    ids = [248045, 846, 198]
    starts = []
    for h, w in grids:
        ids += rng.integers(100, 5000, size=int(rng.integers(2, 6))).tolist()
        ids.append(START)
        starts.append(len(ids))
        ids += [PAD] * (h * w // 4)
        ids.append(END)
    ids += rng.integers(100, 5000, size=7).tolist() + [248046, 198, 248045, 74455, 198]
    return np.array(ids, dtype=np.int64), starts


def main() -> None:
    torch.set_grad_enabled(False)
    failures = []

    def check(name: str, ok: bool, detail="") -> None:
        print(f"[test] {'PASS' if ok else 'FAIL'} {name} {detail}", file=sys.stderr, flush=True)
        if not ok:
            failures.append(name)

    # The packed table must remain int8 through gather, including zeros and outlier rows.
    # Use a small stand-in: quantize_embedding depends only on the vocabulary and table.
    embedding = qg.Decoder.__new__(qg.Decoder)
    torch.nn.Module.__init__(embedding)
    embedding.vocab = 7
    torch.manual_seed(5)
    source = torch.randn(7, 64)
    source[0] = 0
    source[1] *= 100
    source[2] *= 1e-8
    embedding.register_buffer("embed", source.clone())
    embedding.register_buffer("embed_scale", None)
    embedding.quantize_embedding()
    ids = torch.tensor([2, 0, 6, 1, 2])
    restored = torch.nn.functional.embedding(ids, embedding.embed).float() * torch.nn.functional.embedding(ids, embedding.embed_scale)
    error = (restored - source[ids]).abs()
    check("int8.embedding", embedding.embed.dtype == torch.int8 and
          bool((error <= embedding.embed_scale[ids] * 0.501).all()) and bool(torch.isfinite(restored).all()))
    check("int8.embedding.zero", not bool(restored[1].any()))
    packed = embedding.embed
    embedding.quantize_embedding()
    check("int8.embedding.idempotent", embedding.embed is packed)

    # The block scan against the recurrence, on values like Qwen3.6-27B's layer 0 (|v| ~ 35, slow decay).
    torch.manual_seed(1)
    hv, dk, dv, n = 4, 16, 16, 4 * qg.SCAN_PIECE + 5
    q = qg.l2norm(torch.randn(1, hv, n, dk)) * dk ** -0.5
    k = qg.l2norm(torch.randn(1, hv, n, dk) + 3.0)           # near-parallel keys
    v = torch.randn(1, hv, n, dv) * 35
    g = -torch.rand(1, hv, n) * 0.05
    beta = torch.sigmoid(torch.randn(1, hv, n) + 2)
    state0 = torch.randn(1, hv, dk, dv)
    state, outs = state0, []
    for t in range(n):
        o, state = qg.delta_step(q[:, :, t:t + 1], k[:, :, t:t + 1], v[:, :, t:t + 1], g[:, :, t:t + 1],
                                 beta[:, :, t:t + 1], state)
        outs.append(o)
    want_out, want_state = torch.cat(outs, 2), state
    got_out, got_state = qg.delta_scan(q, k, v, g, beta, state0)
    check("scan.out", qg.rel_l2(got_out.numpy(), want_out.numpy()) <= 1e-4,
          qg.rel_l2(got_out.numpy(), want_out.numpy()))
    check("scan.state", qg.rel_l2(got_state.numpy(), want_state.numpy()) <= 1e-4,
          qg.rel_l2(got_state.numpy(), want_state.numpy()))
    # The same data as one 64-token block (the size that failed on the 27B): the reason for SCAN_PIECE.
    _, whole = qg.delta_block(q[:, :, :64], k[:, :, :64], v[:, :, :64], g[:, :, :64], beta[:, :, :64], state0)
    _, pieces = qg.delta_scan(q[:, :, :64], k[:, :, :64], v[:, :, :64], g[:, :, :64], beta[:, :, :64], state0)
    # Padded: the first 20 tokens in a CALL_TOKENS-row call equal their recurrence, state included.
    state, outs = state0, []
    for t in range(20):
        o, state = qg.delta_step(q[:, :, t:t + 1], k[:, :, t:t + 1], v[:, :, t:t + 1], g[:, :, t:t + 1],
                                 beta[:, :, t:t + 1], state)
        outs.append(o)
    got_out, got_state = qg.delta_scan(q[:, :, :20], k[:, :, :20], v[:, :, :20], g[:, :, :20], beta[:, :, :20], state0,
                                       rows=qg.CALL_TOKENS)
    check("scan.padded.out", qg.rel_l2(got_out.numpy(), torch.cat(outs, 2).numpy()) <= 1e-4,
          qg.rel_l2(got_out.numpy(), torch.cat(outs, 2).numpy()))
    check("scan.padded.state", qg.rel_l2(got_state.numpy(), state.numpy()) <= 1e-4,
          qg.rel_l2(got_state.numpy(), state.numpy()))
    print(f"[test] info scan: one 64-token block rel L2 {qg.rel_l2(whole.numpy(), pieces.numpy()):.3g} against "
          f"{qg.SCAN_PIECE}-token pieces", file=sys.stderr)

    model = tiny_model()
    rng = np.random.default_rng(0)
    cases = {"text-only": [], "one": [(8, 12)], "two": [(8, 12), (10, 6)], "three": [(6, 6), (4, 16), (8, 8)]}
    for name, grids in cases.items():
        ids, starts = prompt(grids, rng)
        thw = torch.tensor([[1, h, w] for h, w in grids], dtype=torch.long) if grids else None
        mm = torch.from_numpy((ids == PAD).astype(np.int32))[None]
        want, _ = model.model.get_rope_index(torch.from_numpy(ids)[None], mm, image_grid_thw=thw)
        positions, start, amount = qg.plan_images(starts, grids, slots=SLOTS, images=IMAGES)
        ext = qg.extension_ids(ids, VOCAB, PAD)
        got = qg.mrope_positions(torch.from_numpy(ext), torch.arange(len(ids), dtype=torch.int32),
                                 torch.from_numpy(positions), torch.from_numpy(start), torch.from_numpy(amount),
                                 VOCAB, SLOTS)
        check(f"{name}.mrope", np.array_equal(torch.stack(got).numpy(), want[:, 0].numpy()))

    tower = qg.VisionTower(model.model.visual, capacity=CAPACITY, dtype=torch.float32, storage=torch.float32,
                           output=torch.float32).eval()
    decoder = qg.Decoder(model, slots=SLOTS, images=IMAGES, dtype=torch.float32, attention=torch.float32,
                         storage=torch.float32).eval()
    grids = [(6, 6), (4, 16), (8, 8), (12, 8), (10, 10)]
    while True:                                    # a prompt whose first prefill boundary falls inside an image
        ids, starts = prompt(grids, rng)
        if any(st < qg.CALL_TOKENS < st + h * w // 4 for st, (h, w) in zip(starts, grids)):
            break
    pixels = [torch.randn(h * w, 1536) for h, w in grids]
    image = torch.zeros(SLOTS, HIDDEN)
    base = 0
    for (h, w), pv in zip(grids, pixels):
        up = model.model.visual(pv, grid_thw=torch.tensor([[1, h, w]])).pooler_output
        tokens = h * w // 4
        padded = torch.zeros(CAPACITY, 1536)
        padded[:h * w] = pv
        got = tower(padded, torch.tensor([h, w], dtype=torch.int32))
        check(f"tower.{h}x{w}", qg.cosine(got[:tokens].numpy(), up.numpy()) > 0.99999)
        check(f"tower.{h}x{w}.paddingZero", not got[tokens:].any())
        image[base:base + tokens] = up
        base += tokens

    inputs = {"input_ids": torch.from_numpy(ids)[None], "pixel_values": torch.cat(pixels),
              "image_grid_thw": torch.tensor([[1, h, w] for h, w in grids]),
              "mm_token_type_ids": torch.from_numpy((ids == PAD).astype(np.int32))[None]}
    out = model(**inputs, use_cache=True)
    want = out.logits[0, -1].numpy()
    positions, start, amount = qg.plan_images(starts, grids, slots=SLOTS, images=IMAGES)
    statics = (image, torch.from_numpy(positions), torch.from_numpy(start), torch.from_numpy(amount))
    ext = torch.from_numpy(qg.extension_ids(ids, VOCAB, PAD))[None]
    length = ext.shape[1]
    if length <= 2 * qg.CALL_TOKENS:
        raise SystemExit(f"the test prompt ({length}) must take several calls")

    def feed(sizes, state):
        i, out = 0, None
        for n in sizes:
            out = decoder(ext[:, i:i + n], torch.arange(i + n, dtype=torch.int32)[None], *statics, *state)
            i += n
        assert i == length
        return out[0, 0].numpy()

    state = decoder.empty_state(length + 8)
    runtime = [qg.CALL_TOKENS] * (length // qg.CALL_TOKENS) + ([length % qg.CALL_TOKENS] if length % qg.CALL_TOKENS else [])
    got = feed(runtime, state)
    check("decoder.prompt.relL2 (calls of CALL_TOKENS, a boundary inside an image)", qg.rel_l2(got, want) <= 1e-4,
          qg.rel_l2(got, want))
    irregular, left = [], length
    for n in [1, 7, qg.CALL_TOKENS, 3, 19, qg.CALL_TOKENS, 2] * 20:
        if left == 0:
            break
        irregular.append(min(n, left))
        left -= irregular[-1]
    other = feed(irregular, decoder.empty_state(length + 8))
    check("decoder.irregularCalls.relL2", qg.rel_l2(other, want) <= 1e-4, qg.rel_l2(other, want))
    past, row = out.past_key_values, out.logits[0, -1]
    for step in range(4):
        token = int(row.argmax())
        upstream = model(input_ids=torch.tensor([[token]]), past_key_values=past, use_cache=True)
        past, row = upstream.past_key_values, upstream.logits[0, -1]
        t = length + step + 1
        mine = decoder(torch.tensor([[token]], dtype=torch.int32), torch.arange(t, dtype=torch.int32)[None],
                       *statics, *state)[0, 0].numpy()
        check(f"decoder.step{step}.relL2", qg.rel_l2(mine, row.numpy()) <= 1e-4, qg.rel_l2(mine, row.numpy()))
    text_only(model, "untied", check)
    text_only(tiny_model(tie=True), "tied", check)
    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
    print("all checks passed", file=sys.stderr)


def text_only(model, name: str, check) -> None:
    """TextDecoder against upstream on a text prompt of several calls: CALL_TOKENS calls, irregular calls, then steps."""
    decoder = qg.TextDecoder(model, dtype=torch.float32, attention=torch.float32, storage=torch.float32).eval()
    tied = model.config.tie_word_embeddings
    check(f"text.{name}.head", torch.equal(decoder.head.weight, decoder.embed) == tied)
    rng = np.random.default_rng(1)
    ids = torch.from_numpy(rng.integers(100, 5000, size=3 * qg.CALL_TOKENS + 11).astype(np.int64))[None]
    length = ids.shape[1]
    model.model.rope_deltas = None                # upstream keeps an earlier image prompt's shift for later steps
    out = model(input_ids=ids, use_cache=True)
    want = out.logits[0, -1].numpy()
    ids32 = ids.to(torch.int32)

    def feed(sizes, state):
        i, got = 0, None
        for n in sizes:
            got = decoder(ids32[:, i:i + n], torch.arange(i + n, dtype=torch.int32)[None], *state)
            i += n
        assert i == length
        return got[0, 0].numpy()

    state = decoder.empty_state(length + 8)
    runtime = [qg.CALL_TOKENS] * (length // qg.CALL_TOKENS) + [length % qg.CALL_TOKENS]
    got = feed(runtime, state)
    check(f"text.{name}.prompt.relL2", qg.rel_l2(got, want) <= 1e-4, qg.rel_l2(got, want))
    other = feed([1, 7, qg.CALL_TOKENS, 3, 19, qg.CALL_TOKENS, length - 94], decoder.empty_state(length + 8))
    check(f"text.{name}.irregularCalls.relL2", qg.rel_l2(other, want) <= 1e-4, qg.rel_l2(other, want))
    step_fn, prefill_fn = qg.StaticCalls(decoder, 1), qg.StaticCalls(decoder, qg.CALL_TOKENS)
    two = decoder.empty_state(length + 8)
    i = 0
    while i < length:
        n = qg.CALL_TOKENS if length - i >= qg.CALL_TOKENS else 1
        fn = prefill_fn if n > 1 else step_fn
        last = fn(ids32[:, i:i + n], torch.arange(i + n, dtype=torch.int32)[None], *two)
        i += n
    two_got = last[0, 0].numpy()
    check(f"text.{name}.twoFunctions.relL2", qg.rel_l2(two_got, want) <= 1e-4, qg.rel_l2(two_got, want))
    check(f"text.{name}.twoFunctions.scanRowsRestored",
          all(m.scan_rows == qg.CALL_TOKENS + 1 for m in decoder.mixers if isinstance(m, qg.LinearAttention)))
    # `rows="all"` (`--logits-rows all`): one row per fed token, each upstream's, in irregular calls.
    every = qg.TextDecoder(model, dtype=torch.float32, attention=torch.float32, storage=torch.float32, rows="all").eval()
    all_state, i, worst, shapes = every.empty_state(length + 8), 0, 0.0, True
    for n in [qg.CALL_TOKENS, 5, 1, 3, qg.CALL_TOKENS, length - 2 * qg.CALL_TOKENS - 11, 2]:
        rows = every(ids32[:, i:i + n], torch.arange(i + n, dtype=torch.int32)[None], *all_state)[0].numpy()
        shapes = shapes and rows.shape[0] == n
        worst = max([worst] + [qg.rel_l2(rows[r], out.logits[0, i + r].numpy()) for r in range(min(n, rows.shape[0]))])
        i += n
    check(f"text.{name}.rowsAll.shape", shapes)
    check(f"text.{name}.rowsAll.worstRelL2", worst <= 1e-4, worst)
    mtp_drafts(model, name, ids32, out, check)
    past, row = out.past_key_values, out.logits[0, -1]
    for step in range(3):
        token = int(row.argmax())
        upstream = model(input_ids=torch.tensor([[token]]), past_key_values=past, use_cache=True)
        past, row = upstream.past_key_values, upstream.logits[0, -1]
        t = length + step + 1
        mine = decoder(torch.tensor([[token]], dtype=torch.int32), torch.arange(t, dtype=torch.int32)[None],
                       *state)[0, 0].numpy()
        check(f"text.{name}.step{step}.relL2", qg.rel_l2(mine, row.numpy()) <= 1e-4, qg.rel_l2(mine, row.numpy()))
        mine = step_fn(torch.tensor([[token]], dtype=torch.int32), torch.arange(t, dtype=torch.int32)[None],
                       *two)[0, 0].numpy()
        check(f"text.{name}.twoFunctions.step{step}.relL2", qg.rel_l2(mine, row.numpy()) <= 1e-4,
              qg.rel_l2(mine, row.numpy()))


def random_mtp(cfg, seed: int = 3) -> dict[str, torch.Tensor]:
    """`mtp.*` tensors (names without the prefix) with the checkpoints' layout, random."""
    g = torch.Generator().manual_seed(seed)
    h, heads, kv, hd, inter = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, \
        cfg.intermediate_size

    def r(*shape, scale=0.08):
        return torch.randn(*shape, generator=g) * scale
    return {"fc.weight": r(h, 2 * h), "layers.0.self_attn.q_proj.weight": r(2 * heads * hd, h),
            "layers.0.self_attn.k_proj.weight": r(kv * hd, h), "layers.0.self_attn.v_proj.weight": r(kv * hd, h),
            "layers.0.self_attn.o_proj.weight": r(h, heads * hd), "layers.0.self_attn.q_norm.weight": r(hd),
            "layers.0.self_attn.k_norm.weight": r(hd), "layers.0.mlp.gate_proj.weight": r(inter, h),
            "layers.0.mlp.up_proj.weight": r(inter, h), "layers.0.mlp.down_proj.weight": r(h, inter),
            "layers.0.input_layernorm.weight": r(h), "layers.0.post_attention_layernorm.weight": r(h),
            "norm.weight": r(h), "pre_fc_norm_embedding.weight": r(h), "pre_fc_norm_hidden.weight": r(h)}


def mtp_drafts(model, name: str, ids32, out, check) -> None:
    """`TextDecoder(mtp=...)` (`--mtp`): fed in irregular calls, each row's `draft_tokens` equals a plain reference of
    the head over the whole sequence, where a row's next token is the fed token after it in its call and the last row
    of a call takes its own argmax; the logits are unchanged by the head."""
    import torch.nn.functional as F

    cfg = model.config.text_config
    weights = random_mtp(cfg)
    lm = model.model.language_model
    captured = {}
    hook = lm.norm.register_forward_hook(lambda mod, inp, o: captured.update(post=o[0]))
    model.model.rope_deltas = None
    model(input_ids=ids32.long())
    hook.remove()
    hidden = captured["post"]
    length = ids32.shape[1]
    sizes = [qg.CALL_TOKENS, 5, 1, 3, qg.CALL_TOKENS, length - 2 * qg.CALL_TOKENS - 11, 2]
    argmax = out.logits[0].argmax(-1)
    nxt, i = [], 0
    for n in sizes:
        for r in range(n):
            nxt.append(int(ids32[0, i + r + 1]) if r < n - 1 else int(argmax[i + r]))
        i += n
    nxt = torch.tensor(nxt)

    def norm(x, key):
        return qg.rms_norm_plus_one(x, weights[key], cfg.rms_norm_eps)
    e = norm(F.embedding(nxt, lm.embed_tokens.weight), "pre_fc_norm_embedding.weight")
    x = F.linear(torch.cat([e, norm(hidden, "pre_fc_norm_hidden.weight")], -1), weights["fc.weight"])
    a = norm(x, "layers.0.input_layernorm.weight")
    heads, kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q, gate = F.linear(a, weights["layers.0.self_attn.q_proj.weight"]).view(length, heads, 2 * hd).chunk(2, -1)
    q = norm(q, "layers.0.self_attn.q_norm.weight").transpose(0, 1)
    k = norm(F.linear(a, weights["layers.0.self_attn.k_proj.weight"]).view(length, kv, hd),
             "layers.0.self_attn.k_norm.weight").transpose(0, 1)
    v = F.linear(a, weights["layers.0.self_attn.v_proj.weight"]).view(length, kv, hd).transpose(0, 1)
    freqs = torch.arange(length).float()[:, None] * lm.rotary_emb.inv_freq.float()[None]
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = emb.cos(), emb.sin()
    rd = cos.shape[-1]
    q = torch.cat([q[..., :rd] * cos + qg.rotate_half(q[..., :rd]) * sin, q[..., rd:]], -1)
    k = torch.cat([k[..., :rd] * cos + qg.rotate_half(k[..., :rd]) * sin, k[..., rd:]], -1)
    att = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, enable_gqa=True)[0]
    att = att.transpose(0, 1).reshape(length, -1) * torch.sigmoid(gate.reshape(length, -1))
    x = x + F.linear(att, weights["layers.0.self_attn.o_proj.weight"])
    m = norm(x, "layers.0.post_attention_layernorm.weight")
    x = x + F.linear(F.silu(F.linear(m, weights["layers.0.mlp.gate_proj.weight"]))
                     * F.linear(m, weights["layers.0.mlp.up_proj.weight"]), weights["layers.0.mlp.down_proj.weight"])
    want = model.lm_head(norm(x, "norm.weight")).argmax(-1)

    decoder = qg.TextDecoder(model, dtype=torch.float32, attention=torch.float32, storage=torch.float32, rows="all",
                             mtp=weights).eval()
    state, i, got, worst = decoder.empty_state(length + 8), 0, [], 0.0
    check(f"text.{name}.mtp.kvLayers", state[0].shape[0] == decoder.full_layers + 1, state[0].shape)
    for n in sizes:
        logits, drafts = decoder(ids32[:, i:i + n], torch.arange(i + n, dtype=torch.int32)[None], *state)
        check(f"text.{name}.mtp.call{i}.dtype", drafts.dtype == torch.int32 and drafts.shape == (1, n), drafts.shape)
        got += drafts[0].tolist()
        worst = max([worst] + [qg.rel_l2(logits[0, r].numpy(), out.logits[0, i + r].numpy()) for r in range(n)])
        i += n
    same = sum(int(a == b) for a, b in zip(got, want.tolist()))
    check(f"text.{name}.mtp.drafts", same == length, f"{same} of {length} rows equal the reference")
    check(f"text.{name}.mtp.logitsUnchanged", worst <= 1e-4, worst)


if __name__ == "__main__":
    main()
