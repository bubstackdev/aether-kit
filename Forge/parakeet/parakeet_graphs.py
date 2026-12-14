"""Shared pieces of the Parakeet TDT harness (Forge/parakeet): pinned sources, the export graph, the host-side TDT
decoder's tables, and the greedy TDT decode the Swift driver ports.

The model is Transformers' `ParakeetForTDT` (nvidia/parakeet-tdt-0.6b-v3): a FastConformer encoder (2-D conv
subsampling by 8, 24 conformer blocks with relative-position attention) and a projector to the joint width, then a
token-and-duration transducer: a 2-layer LSTM prediction network over the emitted tokens and a joint network
`head(relu(encoder + decoder))` that scores 8193 tokens (the last is blank) and 5 durations (0-4 encoder frames).

Split for Aether-Kit (`tdt-transcriber@1`):
- **graph `encoder`** (Core AI, GPU): log-mel features `[1, F, 128]` (F a multiple of 8, zero past the valid frames)
  and the valid mel-frame count → `encoded [1, F / 8, 640]`, the projected encoder output. One static function per
  bucket (`MEL_BUCKETS`); the host pads to it.
- **the transducer on the host** (Accelerate in Swift, numpy here): the embedding, both LSTM layers, the decoder
  projector and the joint head as float32 tables. Each step is a few matrix-vector products; a graph call per step
  would cost more than the arithmetic.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "source-pins.json").read_text())
REPO, REVISION = PINS["repository"], PINS["revision"]
DATASET, DATASET_REVISION = PINS["dataset"]["repository"], PINS["dataset"]["revision"]
DEFAULT_SNAPSHOT = Path.home() / f".cache/huggingface/hub/models--nvidia--parakeet-tdt-0.6b-v3/snapshots/{REVISION}"
DEFAULT_DATASET = (Path.home() / ".cache/huggingface/hub/datasets--hf-internal-testing--librispeech_asr_dummy/snapshots/"
                   f"{DATASET_REVISION}")
DEFAULT_CLIPS = Path.home() / ".cache/aether-kit/parakeet/clips"

SAMPLE_RATE = 16_000
HOP = 160
SUBSAMPLING = 8
# Mel-frame buckets (10 ms each). One static window of 40.96 s: Core AI keeps a copy of the weights (1.2 GB in float16)
# for every function that runs, and a padded window costs ~15 ms once specialized, so more buckets would buy little and
# cost a weight copy each. Longer audio is chunked by the driver. (The dynamic-axis graph compiles, but MPSGraph puts a
# region of it on the Neural Engine, which fails, and Python's Core AI binding can't forbid that or set the reshape
# hint; see export_parakeet.py --dynamic.)
MEL_BUCKETS = [4096]
MAX_MEL_FRAMES = MEL_BUCKETS[-1]
DTYPES = {"float32": torch.float32, "float16": torch.float16}

# `preprocess.audio` for this model (MANIFEST.md §2.5): Transformers' ParakeetFeatureExtractor, as LogMelSpectrogram
# reads it.
PREPROCESS_AUDIO = {
    "sampleRate": SAMPLE_RATE, "nFFT": 512, "windowLength": 400, "hop": HOP, "periodic": False, "padMode": "constant",
    "preemphasis": 0.97, "nMels": 128, "log": "ln", "logGuard": "add", "logEpsilon": 2.0 ** -24,
    "normalize": "perFeature", "validFrames": "samplesOverHop",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_files(root: Path, pins: dict[str, str]) -> dict[str, str]:
    verified = {}
    for name, want in sorted(pins.items()):
        path = root / name
        if not path.is_file():
            raise SystemExit(f"{path} is missing; run Forge/parakeet/fetch_upstream.py")
        got = sha256_file(path)
        if got != want:
            raise SystemExit(f"{path}: SHA-256 {got} differs from the pinned {want}")
        verified[name] = got
    return verified


def verify_sources(snapshot: Path) -> dict[str, str]:
    return verify_files(snapshot, PINS["files"])


def load_model(snapshot: Path):
    from transformers import ParakeetForTDT
    model = ParakeetForTDT.from_pretrained(snapshot, dtype=torch.float32)
    return model.eval()


def load_processor(snapshot: Path):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(snapshot)


def encoder_length(mel_frames: int) -> int:
    """The encoder frames `mel_frames` valid mel frames give: three stride-2 convolutions (kernel 3, padding 1)."""
    length = mel_frames
    for _ in range(int(math.log2(SUBSAMPLING))):
        length = (length - 1) // 2 + 1
    return length


def bucket_for(mel_frames: int) -> int | None:
    return next((b for b in MEL_BUCKETS if b >= mel_frames), None)


# MARK: the export graph

def _rel_shift(scores: torch.Tensor) -> torch.Tensor:
    """Upstream's Transformer-XL shift (pad, view as [2T, T], drop a row, view back, keep T columns) as a gather:
    query i and key j read relative-position column T - 1 - i + j. The views' symbolic sizes (T · (2T − 1)) fail MPS
    type inference with a dynamic T; the gather has no reshape."""
    length = scores.shape[2]
    rows = torch.arange(length, device=scores.device)
    index = (length - 1 - rows[:, None] + rows[None, :]).expand(scores.shape[0], scores.shape[1], length, length)
    return torch.gather(scores, 3, index)


def attention_forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
    """`ParakeetEncoderAttention.forward` with the same arithmetic, but the masked scores filled after both terms are
    added and the softmax in float32: upstream adds `finfo(dtype).min` to the positional term first, which overflows to
    -inf in float16 and turns fully masked (padding) rows into NaN that then reach valid rows through the values."""
    batch, length = hidden_states.shape[:2]
    heads, head_dim = self.config.num_attention_heads, self.head_dim
    shape = (batch, length, -1, head_dim)
    query = self.q_proj(hidden_states).view(shape).transpose(1, 2)
    key = self.k_proj(hidden_states).view(shape).transpose(1, 2)
    value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
    query_u = query + self.bias_u.view(1, heads, 1, head_dim)
    query_v = query + self.bias_v.view(1, heads, 1, head_dim)
    relative = self.relative_k_proj(position_embeddings).view(batch, -1, heads, head_dim)
    bd = _rel_shift(query_v @ relative.permute(0, 2, 3, 1)) * self.scaling
    ac = (query_u @ key.transpose(2, 3)) * self.scaling
    scores = (ac + bd).float()
    if attention_mask is not None:
        scores = scores.masked_fill(attention_mask.logical_not(), torch.finfo(torch.float32).min)
    probs = torch.softmax(scores, dim=-1).to(value.dtype)
    out = (probs @ value).transpose(1, 2).reshape(batch, length, -1)
    return self.o_proj(out), None


def subsampling_output_length(self, input_lengths: torch.Tensor) -> torch.Tensor:
    """`ParakeetPreTrainedModel._get_subsampling_output_length` in integers: upstream's float division and floor
    over the summed dynamic mask fail MPS type inference (a reshape of the symbolic length); `(n − 1) // 2 + 1` per
    stride-2 layer is the same for every non-negative length."""
    lengths = input_lengths.to(torch.int32)
    for _ in range(int(math.log2(SUBSAMPLING))):
        lengths = torch.div(lengths - 1, 2, rounding_mode="floor") + 1
    return lengths


@contextlib.contextmanager
def export_patches():
    from transformers.models.parakeet import modeling_parakeet as mp
    attention = mp.ParakeetEncoderAttention.forward
    length = mp.ParakeetPreTrainedModel._get_subsampling_output_length
    mp.ParakeetEncoderAttention.forward = attention_forward
    mp.ParakeetPreTrainedModel._get_subsampling_output_length = subsampling_output_length
    try:
        yield
    finally:
        mp.ParakeetEncoderAttention.forward = attention
        mp.ParakeetPreTrainedModel._get_subsampling_output_length = length


class EncoderGraph(nn.Module):
    """features [1, F, 128] (zero past `length`), length int32 [1] (valid mel frames) → encoded [1, F/8, 640] float32."""

    def __init__(self, model, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.dtype = dtype
        self.encoder = model.encoder.to(dtype)
        self.projector = model.encoder_projector.to(dtype)

    def forward(self, features: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        frames = features.shape[1]
        mask = torch.arange(frames, dtype=torch.int32, device=features.device)[None, :] < length.to(torch.int32)[:, None]
        hidden = self.encoder(input_features=features.to(self.dtype), attention_mask=mask).last_hidden_state
        return self.projector(hidden).to(torch.float32)


# MARK: the transducer's tables and greedy decode

def transducer_tables(model) -> dict[str, np.ndarray]:
    """float32 arrays the host decoder reads (MANIFEST.md `tables`). Each LSTM layer packs `[W_ih | W_hh]` as one
    `[4H, 2H]` matrix (gate order i, f, g, o, as torch) and sums its two biases."""
    decoder, joint = model.decoder, model.joint
    out = {"embedding": decoder.embedding.weight}
    for layer in range(decoder.lstm.num_layers):
        w_ih = getattr(decoder.lstm, f"weight_ih_l{layer}")
        w_hh = getattr(decoder.lstm, f"weight_hh_l{layer}")
        b = getattr(decoder.lstm, f"bias_ih_l{layer}") + getattr(decoder.lstm, f"bias_hh_l{layer}")
        out[f"lstm{layer}Weight"] = torch.cat([w_ih, w_hh], dim=1)
        out[f"lstm{layer}Bias"] = b
    out["decoderProjectorWeight"] = decoder.decoder_projector.weight
    out["decoderProjectorBias"] = decoder.decoder_projector.bias
    out["jointWeight"] = joint.head.weight
    out["jointBias"] = joint.head.bias
    return {k: np.ascontiguousarray(v.detach().to(torch.float32).numpy()) for k, v in out.items()}


class Transducer:
    """The TDT prediction and joint networks on float32 tables, step by step (the Swift driver's algorithm)."""

    def __init__(self, tables: dict[str, np.ndarray], blank: int, durations: list[int]) -> None:
        self.t = tables
        self.blank, self.durations = blank, durations
        self.layers = sum(1 for k in tables if k.startswith("lstm") and k.endswith("Weight"))
        self.hidden = tables["embedding"].shape[1]
        self.vocab = tables["embedding"].shape[0]

    def initial(self):
        zeros = np.zeros((self.layers, self.hidden), np.float32)
        return zeros, zeros.copy()

    def predict(self, token: int, h: np.ndarray, c: np.ndarray):
        x = self.t["embedding"][token]
        h, c = h.copy(), c.copy()
        for layer in range(self.layers):
            gates = self.t[f"lstm{layer}Weight"] @ np.concatenate([x, h[layer]]) + self.t[f"lstm{layer}Bias"]
            i, f, g, o = np.split(gates, 4)
            sigmoid = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
            c[layer] = sigmoid(f) * c[layer] + sigmoid(i) * np.tanh(g)
            h[layer] = sigmoid(o) * np.tanh(c[layer])
            x = h[layer]
        out = self.t["decoderProjectorWeight"] @ x + self.t["decoderProjectorBias"]
        return out.astype(np.float32), h.astype(np.float32), c.astype(np.float32)

    def joint(self, encoded: np.ndarray, decoded: np.ndarray) -> np.ndarray:
        return self.t["jointWeight"] @ np.maximum(encoded + decoded, 0) + self.t["jointBias"]

    def greedy(self, encoded: np.ndarray, valid: int, max_symbols: int = 10) -> dict:
        """Transformers' TDT greedy decode (`ParakeetTDTGenerationMixin`): the prediction network starts from blank;
        each step takes the joint's best token and best duration at the current frame; a blank advances by its
        duration (at least 1), a token is emitted, fed to the prediction network, and advances by its duration (0
        stays on the frame). As NeMo does, `max_symbols` tokens in a row on one frame force an advance by 1
        (Transformers bounds the loop by length instead; the guard only fires on degenerate input)."""
        h, c = self.initial()
        decoded, h, c = self.predict(self.blank, h, c)
        frame, run = 0, 0
        tokens, frames, durations, token_durations = [], [], [], []
        while frame < valid:
            logits = self.joint(encoded[frame], decoded)
            token = int(np.argmax(logits[:self.vocab]))
            duration = self.durations[int(np.argmax(logits[self.vocab:]))]
            if token == self.blank:
                duration, run = max(duration, 1), 0
            else:
                tokens.append(token)
                frames.append(frame)
                decoded, h, c = self.predict(token, h, c)
                run = run + 1 if duration == 0 else 0
                if run >= max_symbols:
                    duration, run = 1, 0
                token_durations.append(duration)
            durations.append(duration)
            frame += duration
        return {"tokens": tokens, "frames": frames, "stepDurations": durations, "tokenDurations": token_durations}


# MARK: text

def vocabulary(processor) -> dict:
    """The token pieces, their special ids, and how pieces become text (the driver's detokenizer)."""
    tokenizer = processor.tokenizer
    size = len(tokenizer)
    pieces = tokenizer.convert_ids_to_tokens(list(range(size)))
    return {"pieces": pieces, "special": sorted(int(i) for i in tokenizer.all_special_ids), "wordBoundary": "▁"}


def detokenize(vocab: dict, tokens: list[int]) -> str:
    """Pieces of the non-special tokens joined; `▁` is a space; `<0xHH>` pieces are bytes; leading space dropped."""
    special = set(vocab["special"])
    out = bytearray()
    for t in tokens:
        if t in special or t >= len(vocab["pieces"]):
            continue
        piece = vocab["pieces"][t]
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            out.append(int(piece[3:5], 16))
        else:
            out.extend(piece.replace(vocab["wordBoundary"], " ").encode())
    return out.decode("utf-8", errors="replace").strip()


def normalize_words(text: str) -> list[str]:
    """For WER: lower case, letters, digits and apostrophes only."""
    kept = "".join(ch if ch.isalnum() or ch in "' " else " " for ch in text.lower())
    return kept.split()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edit distance in words, reference words)."""
    r, h = normalize_words(reference), normalize_words(hypothesis)
    row = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, row[0] = row[0], i
        for j, hw in enumerate(h, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
    return row[len(h)], len(r)


# MARK: files

def rel_l2(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm((got - want).ravel()) / max(np.linalg.norm(want.ravel()), 1e-30))


def write_f32(path: Path, x: np.ndarray) -> None:
    path.write_bytes(np.ascontiguousarray(x, dtype="<f4").tobytes())


def read_f32(path: Path, shape) -> np.ndarray:
    return np.frombuffer(path.read_bytes(), dtype="<f4").reshape(shape).copy()


def read_wav(path: Path) -> np.ndarray:
    """A 16-bit mono WAV as float32 (`int16 / 32768`)."""
    import wave
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != SAMPLE_RATE:
            raise SystemExit(f"{path}: expected 16-bit mono {SAMPLE_RATE} Hz")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / np.float32(32768)
