#!/usr/bin/env python3
"""A text-only reference for `Qwen35GateTests`: upstream transformers in float32 on the CPU, greedy, from a pinned
Qwen3.5 checkpoint (sizes that fit: 0.8B to 9B), recorded in the gate's reference format with no pictures.

    Forge/.venv/bin/python -I Forge/qwen3_5/reference_qwen3_5.py --pins Forge/qwen3_5/source-pins-0.8b.json \
        --instructions-file <system prompt> --question <user turn> --steps 48 --output <reference.json>

The prompt is the checkpoint's chat template with thinking off (`enable_thinking: false`, as the Generator renders it)
and the generation prompt. Each step records the greedy token, the top 20 ids and their log-probabilities (the gate's
KL and the near-tie rule read them); a stop token ends the reply (it is a step, not one of `tokens`). Nothing is
downloaded: the snapshot is read from the Hugging Face cache at the pins' revision, its files checked against the pins.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen3_5_graphs as qg  # noqa: E402

TOP = 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, help="default: the pins' revision in the Hugging Face cache")
    ap.add_argument("--instructions-file", type=Path, required=True, help="the system turn (UTF-8 text)")
    ap.add_argument("--question", required=True, help="the user turn")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    qg.use_pins(args.pins)
    snapshot = args.snapshot or qg.DEFAULT_SNAPSHOT
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if qg.sha256_file(snapshot / name) != qg.PINS["files"][name]:
            raise SystemExit(f"{name} differs from the pinned {qg.REVISION[:12]} file")
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(snapshot), dtype=torch.float32).eval()
    instructions = args.instructions_file.read_text()
    messages = [{"role": "system", "content": instructions}, {"role": "user", "content": args.question}]
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=True,
                                        return_dict=False)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    ids = [int(i) for i in ids]
    stops = {int(k) for k in qg.PINS["stop"]}
    out = model(input_ids=torch.tensor([ids]), use_cache=True)
    past, row = out.past_key_values, out.logits[0, -1]
    steps, tokens = [], []
    for _ in range(args.steps):
        logprobs = torch.log_softmax(row.double(), dim=-1)
        top = torch.topk(logprobs, TOP)
        token = int(top.indices[0])
        steps.append({"token": token, "top": [int(i) for i in top.indices],
                      "logprobs": [float(v) for v in top.values]})
        if token in stops:
            break
        tokens.append(token)
        out = model(input_ids=torch.tensor([[token]]), past_key_values=past, use_cache=True)
        past, row = out.past_key_values, out.logits[0, -1]
    reference = {
        "reference": f"transformers {__import__('transformers').__version__} float32 CPU, {qg.REPO}@{qg.REVISION[:12]}",
        "instructions": instructions, "question": args.question, "pictures": [], "grids": [],
        "promptTokens": len(ids), "renderedTokenIDs": ids, "tokens": tokens,
        "text": tokenizer.decode(tokens), "steps": steps,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reference, indent=1) + "\n")
    print(json.dumps({"promptTokens": len(ids), "steps": len(steps), "text": reference["text"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
