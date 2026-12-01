# Qwen3.5 / Qwen3.6: the hybrid VLM export

Status (2026-11-10): `Forge/qwen3_5/` exports any Qwen3_5ForConditionalGeneration checkpoint as a
`vlm-static-inject@1` bundle; the Generator takes images on its recurrent decoder; the Qwen3.6-27B abliterated export
passes `Qwen35GateTests`. The first user is Atelier's outfit describer (owner's choice, 2026-11-09).
2026-12-01: `--text-only` exports the decoder alone as a `decoder-lm@1` bundle (below); Qwen3.5-0.8B's passes the gate
against float32 transformers, for armada-reset's command bar.

## The model

A ViT tower (Qwen3-VL's: patch 16, temporal patch 2, 2x2 merge, bilinear-resampled position table, axial 2-D rotary;
no DeepStack) and a hybrid decoder: three Gated DeltaNet (linear attention, a causal conv and a delta-rule state) to
each gated full-attention layer, untied head, interleaved 3-axis M-RoPE over a quarter of each head. 27B: 64 layers
(48 DeltaNet, 16 attention), hidden 5,120, vocabulary 248,320, tower 27 blocks.

## The bundle

| Graph | Contract |
|---|---|
| `vision` (`vision-tower@1`) | Forge/qwen3vl's: `patches` f32 [2048, 1536] + `grid` i32 [2] → `image_embeds` f16 [512, H]; fp16 weights, fp32 compute |
| `decoder` | `decoder-lm@1`'s running contract, one function: `input_ids` [1, S] (S 1..32), `position_ids` [1, T]; static `image_embeds` [N, H], `image_positions` [N, 3], `rope_shift_start`/`amount` [M] (`qwen3vl-mrope`); states `keyCache`/`valueCache` (sequence) and `convState`/`recState` (recurrent, fp32 delta-rule state); logits f32, last row; `prefillChunk` 32 |

Decoder Linears int4 (blocks of 32, symmetric, coreai-opt), the head int8 per channel; embedding fp16. 27B: 18.5 GB.

`--embedding-bits 8` is an opt-in memory variant: symmetric int8 per vocabulary row with float32 scales. The graph
gathers packed rows and their scales before dequantizing, so the full table stays packed. Quantization runs in
1,024-row pieces to avoid a full float32 copy during export. `--embedding-bits 16` remains the default.

Why one function of up to 32 tokens rather than a one-token function and a wider prefill function sharing the states:
Core AI keeps a copy of the weights for every function that runs (27B: 16.6 GB of Metal after the first one-token
call, 33.0 GB once a 64-token prefill function had also run), and calls wider than 32 tokens on a reshaping graph
retain Metal (docs/VLM.md, G5).

The DeltaNet scan runs in float32, in 16-token pieces: the chunked form's triangular inverse (a fixed product of
doublings) is exact in arithmetic but wrong in float32 at 64 tokens (27B layer 0: a state of 2.1e6 against 32). A graph
can't loop a dynamic number of times, so a call's tokens are written into 33-row buffers whose padding rows are made
exactly inert (decay and beta 0) by a mask, not by the buffer's initial zeros: the converted graph fills the buffer in
place, and an unmasked export read leftover memory there (27B: NaN logits on the third one-token call). 33 rather
than 32 because torch.export refuses a call that fills the buffer exactly.

Two more Core AI rules the graphs follow (both from the 2026-11-10 spike): state writes are slice assignments at a
slice layer index (an integer-index `copy_` into the conv state was dropped), and nothing writes through a matmul
with a one-row operand (the value cache landed in the wrong rows).

## The runtime

The engine needed nothing new. The Generator refused images on a model with recurrent state; it now reuses only the
live state there (a prompt that extends what was fed, with every bound image still the plan's at the same place),
otherwise it starts from an empty state, and keeps no snapshots while images are bound (`Generator.prepareRecurrent`).
`VisionGeneratorTests` covers it on `FakeVLM`'s new recurrent state.

KV growth now allocates and copies only sequence states, keeping recurrent buffers in place. At 27B this avoids
146.8 MiB of temporary allocation and copying on each growth (144 MiB delta-rule state, 2.8 MiB conv state).
`DecoderEngineTests.kvGrowthKeepsRecurrentStorageAndValues` checks storage reuse and output after growth.

## Measured (27B abliterated, M5 Max 64 GB, macOS 26B123)

| | |
|---|---|
| Export | 3.6 minutes, 55 GB peak RSS (swap to 20 GB): layers are read from the shards, quantized and released one at a time |
| Load | 18 s; Metal 17.1 GB |
| Two-picture describer prompt (1,071 tokens) | bind 1.1 s, prompt 2.6 s, 55 ms a generated token |
| Metal over 7 mixed requests | 19.8 GB (int4 head; 20.0 GB with the int8 head), 2 MiB of growth after the first, no reloads |
| Against mlx-vlm 8-bit, teacher-forced 48 steps | int8 head: argmax 40/48, the reference's token in our top five 48/48, KL 0.081; int4 head: 38/48, KL 0.103 (MLX's own 4-bit: 42/48, KL 0.077) |

### Int8 embedding experiment (2026-11-11)

Compared against the bundle Atelier currently resolves through `~/Atelier/Models/qwen3.6-27b-abliterated`, keeping
the decoder int4 and head int8. Every GPU run held `scripts/gpu-lease`. Same M5 Max 64 GB, macOS 26B123;
`Qwen35GateTests`, capacity 2048, two pictures, 1,071 prompt tokens and 48 teacher-forced steps.

| Metric | Atelier baseline (fp16 embedding) | Int8 embedding |
|---|---:|---:|
| Bundle bytes (export report) | 18,466,061,600 | 17,195,657,178 |
| Metal after load | 17,603 MiB | 16,392 MiB |
| Metal after teacher-forced prompt/steps (first / repeat) | 19,970 / 19,970 MiB | 18,757 / 18,753 MiB |
| Reference argmax agreement | 40/48 | 41/48 |
| Reference token in top five | 48/48 | 48/48 |
| KL mean | 0.0813 | 0.0818 |
| Prefill seconds (first / repeat) | 2.57 / 4.87 | 3.37 / 4.08 |
| Median decode milliseconds (first / repeat) | 49.3 / 50.7 | 49.7 / 50.7 |
| Metal across seven mixed requests | 20,334–20,346 MiB | 18,849–19,117 MiB |
| Reloads across those requests | 0 | 0 |

The table saves 1.27 GB on disk and about 1.2 GiB of Metal. Neither variant accumulated memory over seven requests.
Timing varied enough that these two runs do not establish a speed improvement or regression. The accuracy gate is
one fixture, not a broad quality evaluation; greedy wording changes. The fp16 embedding remains the default.
`MTLDevice.currentAllocatedSize` measures Metal allocation, not process RSS.

Export a candidate with the usual exporter command plus `--embedding-bits 8`; run the existing gate with
`AETHER_QWEN35_BUNDLE=<candidate>` and `AETHER_QWEN35_REFERENCE=<same reference>`, adding
`AETHER_QWEN35_RETENTION=1` for mixed requests and call-size NaN checks, under `scripts/gpu-lease`.
The tested candidate is `/private/tmp/qwen35-memory-int8-bundle` (a temporary experiment, not installed into Atelier).
The CPU graph/quantization checks, GPU float16 selftest with `--embedding-bits 8`, all three 27B gates, and
`scripts/ci.sh` passed. Machine-readable measurements: [qwen35-memory-2026-11-11.json](evidence/qwen35-memory-2026-11-11.json).

## Text-only export (`--text-only`, 2026-12-01)

A host that only chats should not load a vision tower or bind 4,096 rows of image inputs. `--text-only` exports
`TextDecoder`: the same layers, states and logits without the static image inputs (with no image in the context, the
qwen3vl-mrope rule gives every token t = h = w = its position, so the M-RoPE is the plain rotary), as a `decoder-lm@1`
bundle with no vision graph, image block or preprocessing. The runtime needed nothing new: `decoder-lm@1` already
feeds a dynamic token axis in chunks of `prefillChunk`, and a `step` + `prefill` function pair.

Two more pieces, both for Qwen3.5-0.8B:

- **Tied head.** The 0.8B ties its head to the embedding and has no `lm_head.weight`; the exporter then reads the head
  from the embedding (`export-report.json` `headSource`) and quantizes it on its own (`--head-bits`).
- **`--step-function`.** The one dynamic function scans a padded CALL_TOKENS + 1 rows on every call, which a decode
  step pays too. `--step-function` exports two functions over one set of weights and the same states: `main`, a static
  one-token step (one unpadded scan row), and `prefill`, a static 32-token chunk (two exact 16-token pieces). The
  runtime feeds a prompt's whole chunks to `prefill` and the rest, and every decode step, to `main`
  (`staticSequence {step: 1, prefill: 32}`). Core AI keeps a weight copy per function that runs, so this costs a second
  copy in Metal: worth it for a small model that decodes often, not for the 27B.

```
scripts/gpu-lease -- Forge/.venv/bin/python -I Forge/qwen3_5/export_qwen3_5.py \
    --pins Forge/qwen3_5/source-pins-0.8b.json --text-only --step-function --weight-bits 8 --head-bits 8 --output <dir>
```

22 s and 1.29 GB (decoder Linears and head int8 per channel, fp16 embedding). Measured on M5 Max 64 GB, macOS 26B131,
`Qwen35GateTests` against float32 transformers references (`reference_qwen3_5.py`) of armada-reset's order prompt
(about 3,500 characters of instructions, 978–985 tokens) and three orders, 36–64 greedy steps, capacity 2048, every GPU
run under `scripts/gpu-lease`:

| Export | Teacher-forced argmax | KL mean | Prompt | Teacher-forced step (median) | Metal after the prompt |
|---|---:|---:|---:|---:|---:|
| catalog zoo export (`gpu-pipelined`, one token a call) | 138/138 | 0.0002 | 4.9–5.0 s | 30.5 ms | 1,298–1,310 MiB |
| `--text-only`, one function | 138/138 | 0.0003–0.0006 | 0.68–1.15 s | 17.2 ms | 1,765–1,777 MiB |
| `--text-only --step-function` | 138/138 | 0.0003–0.0006 | 0.51–0.74 s | 13.1 ms | 2,996–3,127 MiB |
| the same with `--embedding-bits 8` | 138/138 | 0.0002–0.0006 | 0.51–0.70 s | 13.1 ms | 2,513–2,644 MiB |

Every export's greedy reply equals the reference's; the reference's token is in the top five at every step. The
teacher-forced step is the engine's host path (a 248k-row logits copy each step). In armada-reset's command bar
(release, the Generator's constrained JSON decode) the one-function export decodes about 12 ms a token and the pair about
5.5, as the zoo export does. Over seven mixed requests the pair's Metal did not grow (0 MiB, no reloads).

## Checks

- `Forge/qwen3_5/test_qwen3_5_graphs.py` (CPU, a tiny random model): positions, tower and decoder against transformers
  to 2e-7, fed as the runtime feeds them.
- `Forge/qwen3_5/selftest_qwen3_5.py` (Core AI GPU, the tiny model): converted against eager, every call and state.
- `Qwen35GateTests` (Swift, opt-in): a bundle against a reference from the same checkpoint (`AETHER_QWEN35_*`), with
  Metal across requests and NaN checks by call size behind `AETHER_QWEN35_RETENTION=1`. A text-only bundle takes a
  reference without pictures; the gate prints any teacher-forced disagreement outside INTEGRATION.md's near-tie rule.
- `Forge/qwen3_5/reference_qwen3_5.py` (CPU): a text-only reference in the gate's format, float32 transformers, greedy,
  top 20 log-probabilities a step.
- `test_qwen3_5_graphs.py` and `selftest_qwen3_5.py --text-only` cover `TextDecoder` (tied and untied) and the
  `--step-function` pair on CPU and on the GPU.

## Open

- The int4 recipe: symmetric without zero points; the int8 head closed most of the gap to MLX's affine 4-bit, affine
  int4 for the decoder Linears is the next knob.
- The int8 embedding variant needs broader picture/prompt quality checks before becoming the default.
- A float reference gate on a size transformers runs on the CPU (Qwen3.5-9B).
- Image-aware snapshots for a recurrent model (prefix reuse across different picture sets).
