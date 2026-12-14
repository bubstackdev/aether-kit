#!/usr/bin/env python3
"""Probe a Qwen3.5/3.6 checkpoint's MTP head (issue #225, part 5): how often it predicts the token after next.

transformers has no MTP module (it drops `mtp.*` at load), so this is a plain-torch reference of the head as the
checkpoints lay it out (Qwen3-Next style, one layer, sharing the embedding and the head):

    x  = fc(cat(pre_fc_norm_embedding(embed(token[t+1])), pre_fc_norm_hidden(h[t])))
    x  = x + gated_attention(input_layernorm(x))        # causal over the MTP's own sequence, rotary at t
    x  = x + mlp(post_attention_layernorm(x))
    logits[t] = lm_head(norm(x))                         # predicts token[t+2]

`h[t]` is the target's last hidden state at t. Which one (before or after the final norm) and the concat order are
not documented, so the probe measures each variant: the share of positions where the head's argmax equals the token
the target itself chose two steps on (greedy), and a second chained step (the head's own pre-norm output as `h`).
Runs on the CPU in float32 from the Hugging Face cache at the pins' revision (0.8B to 9B fit).

    Forge/.venv/bin/python -I Forge/qwen3_5/mtp_probe_qwen3_5.py --pins Forge/qwen3_5/source-pins-0.8b.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen3_5_graphs as qg  # noqa: E402

PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a short Python function that returns the n-th Fibonacci number, with a docstring.",
    "Fix the grammar: 'Me and him goes to the store yesterday and buyed three apple.'",
    "List five European capitals and one fact about each.",
    "Summarize the plot of a heist story you invent, in one paragraph.",
]


def mtp_weights(snapshot: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    out = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                if name.startswith("mtp."):
                    out[name[4:]] = f.get_tensor(name).float()
    if not out:
        raise SystemExit("no mtp.* tensors in the snapshot")
    return out


def norm(x, w, eps):
    return qg.rms_norm_plus_one(x, w, eps)


class Head:
    def __init__(self, w, cfg, inv_freq, embed, lm_head):
        self.w, self.eps = w, cfg.rms_norm_eps
        self.heads, self.kv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.inv_freq, self.embed, self.lm_head = inv_freq, embed, lm_head

    def block(self, tokens, hidden, positions, hidden_first: bool):
        """tokens [S] (t+1), hidden [S, H] (at t), positions [S] (t) -> (pre-norm output [S, H], logits [S, V])."""
        w, eps = self.w, self.eps
        e = norm(F.embedding(tokens, self.embed), w["pre_fc_norm_embedding.weight"], eps)
        h = norm(hidden, w["pre_fc_norm_hidden.weight"], eps)
        x = F.linear(torch.cat([h, e] if hidden_first else [e, h], dim=-1), w["fc.weight"])
        s = x.shape[0]
        a = norm(x, w["layers.0.input_layernorm.weight"], eps)
        q, gate = F.linear(a, w["layers.0.self_attn.q_proj.weight"]).view(s, self.heads, 2 * self.hd).chunk(2, -1)
        q = norm(q, w["layers.0.self_attn.q_norm.weight"], eps).transpose(0, 1)
        k = norm(F.linear(a, w["layers.0.self_attn.k_proj.weight"]).view(s, self.kv, self.hd),
                 w["layers.0.self_attn.k_norm.weight"], eps).transpose(0, 1)
        v = F.linear(a, w["layers.0.self_attn.v_proj.weight"]).view(s, self.kv, self.hd).transpose(0, 1)
        freqs = positions.float()[:, None] * self.inv_freq[None]
        emb = torch.cat([freqs, freqs], -1)
        cos, sin = emb.cos(), emb.sin()
        rd = cos.shape[-1]
        q = torch.cat([q[..., :rd] * cos + qg.rotate_half(q[..., :rd]) * sin, q[..., rd:]], -1)
        k = torch.cat([k[..., :rd] * cos + qg.rotate_half(k[..., :rd]) * sin, k[..., rd:]], -1)
        att = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, enable_gqa=True)[0]
        att = att.transpose(0, 1).reshape(s, -1) * torch.sigmoid(gate.reshape(s, -1))
        x = x + F.linear(att, w["layers.0.self_attn.o_proj.weight"])
        m = norm(x, w["layers.0.post_attention_layernorm.weight"], eps)
        x = x + F.linear(F.silu(F.linear(m, w["layers.0.mlp.gate_proj.weight"])) * F.linear(m, w["layers.0.mlp.up_proj.weight"]),
                         w["layers.0.mlp.down_proj.weight"])
        return x, self.lm_head(norm(x, w["norm.weight"], eps))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    qg.use_pins(args.pins)
    snapshot = args.snapshot or qg.DEFAULT_SNAPSHOT
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snapshot), dtype=torch.float32).eval()
    cfg = model.config.text_config
    lm = model.model.language_model
    captured = {}
    lm.norm.register_forward_hook(lambda mod, inp, out: captured.update(pre=inp[0][0], post=out[0]))
    head = Head(mtp_weights(snapshot), cfg, lm.rotary_emb.inv_freq.float(), lm.embed_tokens.weight.float(), model.lm_head)

    variants = [(hidden, first) for hidden in ("post", "pre") for first in (False, True)]
    hits = {f"{h}-{'hidden' if f else 'embed'}First": [0, 0, 0, 0] for h, f in variants}  # step1 hit, n, step2 hit, n
    for prompt in PROMPTS:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                            enable_thinking=False, tokenize=True, return_dict=False)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = [int(i) for i in ids]
        prompt_len = len(ids)
        # Greedy reply, then one pass over the whole sequence for every position's hidden states.
        out = model.generate(input_ids=torch.tensor([ids]), max_new_tokens=args.steps, do_sample=False)
        seq = out[0]
        model.model.rope_deltas = None
        model(input_ids=seq[None])
        n = seq.shape[0]
        positions = torch.arange(n - 1)
        for h_kind, first in variants:
            key = f"{h_kind}-{'hidden' if first else 'embed'}First"
            hidden = captured[h_kind][: n - 1]
            # Step 1: at t, feed token t+1 and h[t]; predicts token t+2.
            x1, logits1 = head.block(seq[1:n], hidden, positions, first)
            pred1 = logits1.argmax(-1)  # pred1[t] guesses seq[t+2]
            span = range(prompt_len - 1, n - 2)
            hits[key][0] += sum(int(pred1[t] == seq[t + 2]) for t in span)
            hits[key][1] += len(span)
            # Step 2 (chained): at t, feed token t+2 and the head's own output at t; predicts token t+3.
            x2, logits2 = head.block(seq[2:n], x1[: n - 2], positions[1: n - 1], first)
            pred2 = logits2.argmax(-1)
            span2 = range(prompt_len - 1, n - 3)
            hits[key][2] += sum(int(pred2[t] == seq[t + 3]) for t in span2)
            hits[key][3] += len(span2)
        print(f"[probe] {prompt[:40]!r}: {n - prompt_len} reply tokens", flush=True)
    report = {k: {"step1": v[0] / max(v[1], 1), "step2Chained": v[2] / max(v[3], 1), "positions": v[1]}
              for k, v in hits.items()}
    report["checkpoint"] = f"{qg.REPO}@{qg.REVISION[:12]}"
    print(json.dumps(report, indent=1))
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
