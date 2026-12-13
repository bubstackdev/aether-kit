# `aether serve`: the local OpenAI-compatible server

`aether serve` runs the catalog's models behind an OpenAI-compatible HTTP API on this Mac, so editors, agents,
notebooks and any OpenAI client can use them without Swift. It hosts every model through `ModelHost`: a model loads
on its first request, stays resident between requests, and unloads when idle, under memory pressure, or to make room
for another one.

The server lives in the `AetherServer` target and the `aether` executable. Neither is part of the frozen library API.

## Running it

```bash
swift run -c release aether serve --prepare qwen3-0.6b
# aether serve: listening on http://127.0.0.1:8080/v1
```

| Option | Default | What it does |
| --- | --- | --- |
| `--host ADDRESS` | `127.0.0.1` | Address to bind. The default serves this machine only. |
| `--port N` | `8080` | Port; `0` picks a free one. |
| `--api-key KEY` | `$AETHER_API_KEY`, else none | Require `Authorization: Bearer KEY`. |
| `--prepare ID` | none | Install a catalog model before serving (repeatable). |
| `--allow-downloads` | off | Let a request download a model that isn't installed. |
| `--store PATH` | `Application Support/Aether/Models` | The model store's folder. |
| `--hf-token TOKEN` | `$HF_TOKEN` | Hugging Face token for gated models (`embeddinggemma-300m`, Krea 2). |
| `--phonemizer-command CMD` | none | Text-to-phoneme command for speech (see below). Without it, speech takes phonemes only. |

A request for a model that isn't installed fails with `404 model_not_installed` unless the server was started with
`--allow-downloads`: a request should not start a multi-gigabyte download by surprise.

### Security

- It binds to `127.0.0.1` by default. Then it only answers requests whose `Host` header is a loopback name, so a web
  page can't reach it through DNS rebinding.
- A `POST` must be `application/json`. A web page can't send one without a CORS preflight, and the server never
  grants one.
- Binding another address (`--host 0.0.0.0`) accepts any `Host`. Set `--api-key` then; the server warns when you
  don't.
- Images in chat requests must be base64 `data:` URLs. The server fetches no URLs.

## Pointing a client at it

Use `http://127.0.0.1:8080/v1` as the base URL. The API key is any string unless you set `--api-key`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="qwen3-0.6b",
    messages=[{"role": "user", "content": "Name three moons of Jupiter."}],
    reasoning_effort="none",
)
print(reply.choices[0].message.content)

for chunk in client.chat.completions.create(model="qwen3-0.6b", stream=True,
                                            messages=[{"role": "user", "content": "Count to five."}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-0.6b", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Endpoints

### `GET /v1/models`

Lists the catalog. Each model carries an `aether` object with its catalog `task` and its `status` here: `ready`,
`needs_download` (with `download_bytes`), `insufficient_storage`, `unsupported_device` or `unsupported_driver`.
`GET /v1/models/{id}` returns one.

### `POST /v1/chat/completions`

Runs on catalog text models (`decoder-lm@1`, and `vlm-static-inject@1` for images).

| Field | Support |
| --- | --- |
| `messages` | `system`, `developer` (as system), `user`, `assistant` (with `tool_calls`), `tool`. User content may be parts: `text`, and `image_url` with a base64 `data:` URL for a model that takes images. |
| `stream`, `stream_options.include_usage` | Server-sent events, ending with `data: [DONE]`. An error after the stream starts arrives as an event with an `error` object. |
| `max_tokens`, `max_completion_tokens` | The reply's token limit (default 512). |
| `temperature`, `top_p`, `seed` | Sampling. Without `temperature` the reply is greedy, unlike OpenAI's default of 1. |
| `stop` | A string or up to four. |
| `tools`, `tool_choice` | Function tools, for models whose manifest names a tool dialect. `tool_choice` may be `auto` or `none`. |
| `response_format` | `text`, or `json_schema`: the reply is held to the schema by the JSON-schema constraint, and the schema is described at the end of the last user turn. Objects must list their properties (closed schemas only), so `json_object` is refused. |
| `reasoning_effort` | `none` turns thinking off; any other effort turns it on. Without it, the template's default applies. Thinking is returned as `reasoning_content`. |
| `n`, `logprobs` | `n` must be 1; `logprobs` is refused. |

Other OpenAI fields (`user`, `frequency_penalty`, …) are accepted and ignored.

`finish_reason` is `stop` for a stop token or sequence, `length` for the token limit or the context capacity, and
`tool_calls` when the reply called tools. Usage counts the prompt and generated tokens.

### `POST /v1/embeddings`

Runs on `text-embedder@1` models (`embeddinggemma-300m`).

| Field | Support |
| --- | --- |
| `input` | A string, or an array of up to 2048 strings. Token arrays are refused. |
| `encoding_format` | `float` (default) or `base64` (little-endian float32). |
| `dimensions` | Keeps the first N values and renormalizes (Matryoshka). EmbeddingGemma supports 768, 512, 256 and 128. |
| `input_type` (extension) | `document` (default) or `query`. Retrieval models embed the two differently, so embed searches as `query`. |

Usage counts each text's tokens.

### `POST /v1/images/generations`

Runs on every image driver the kit links: `sd-turbo`, `flux2-klein-4b` and the Krea 2 models. Krea 2 runs
through a content filter that allows everything. What you generate, and the model licenses, are yours to manage.

| Field | Support |
| --- | --- |
| `prompt` | Required. |
| `n` | 1 to 4. Image *i* uses `seed + i`. |
| `size` | `WIDTHxHEIGHT`, or `auto` (the default) for the export's own size. |
| `response_format` | `b64_json` only (PNG). The server keeps no files, so it can't return URLs. |
| `seed`, `steps` (extensions) | Seed (default 0) and denoising steps (default: the model's). |

### `POST /v1/audio/speech`

Runs on `kokoro@1` (`kokoro-82m`) and returns `audio/wav` (16-bit), or `audio/pcm` (raw 16-bit little-endian mono
at 24 kHz) with `"response_format": "pcm"`. `voice` is a Kokoro voice such as `af_heart` or `bf_emma`. OpenAI's
voice names (`alloy`, `nova`, …) map to `af_heart`. `speed` ranges from 0.25 to 4.

Kokoro reads phonemes, and the kit ships no grapheme-to-phoneme converter (the usual one, espeak-ng, is GPL).
Two ways in:

- **Text**, through `--phonemizer-command`. The server runs the command with `/bin/sh -c`, writes the text to its
  standard input, and reads Kokoro phonemes from its standard output, one utterance per line. `AETHER_LANGUAGE`
  holds the voice's Kokoro language letter (`a`, `b`, …) and `AETHER_BCP47` its tag (`en-US`, …). For example,
  with misaki installed: `--phonemizer-command 'python3 -m my_misaki_wrapper'`.
- **Phonemes**, with `"input_format": "phonemes"`. The input is used as it is, split at spaces into
  utterances of at most 510 scalars.

Without a phonemizer command, a text request is refused with a message that names both options.

### `GET /health`

`{"status": "ok"}`.

### GPU priority

`X-Aether-Priority: low | medium | high` sets the request's GPU priority (`GPUJob`). Waiting requests start highest
priority first, in arrival order within a priority. Requests on one model run one at a time.

## MCP server: `aether mcp`

`aether mcp` serves the same models as MCP tools over standard input and output (JSON-RPC, one message per line),
for an MCP client to launch. It takes the same model options as `serve` (`--prepare`, `--allow-downloads`,
`--store`, `--hf-token`, `--phonemizer-command`). Status lines go to standard error, because standard output carries
the protocol.

| Tool | Arguments | Returns |
| --- | --- | --- |
| `list_models` | none | The catalog as JSON text, each model with its status here. |
| `chat` | `model`, `prompt`, and optionally `system`, `max_tokens`, `temperature`, `thinking` | The reply as text. |
| `generate_image` | `model`, `prompt`, and optionally `size`, `seed`, `steps` | A PNG image. |
| `speak` | `model`, `input`, and optionally `input_format`, `voice`, `speed` | WAV audio. |
| `embed` | `model`, `input` (an array of strings), and optionally `input_type`, `dimensions` | One vector per text, as JSON text. |

The tools check their arguments with the same code as the HTTP endpoints. A failure comes back as a tool result
with `isError: true` and the same message, so the model can see what went wrong. Requests run concurrently, and
`notifications/cancelled` stops one.

To add it to a client that reads an `mcpServers` config (Claude Desktop, for example), build it once with
`swift build -c release` and point the client at the binary:

```json
{
  "mcpServers": {
    "aether": {
      "command": "/path/to/aether-kit/.build/release/aether",
      "args": ["mcp", "--prepare", "qwen3-0.6b"]
    }
  }
}
```

## Errors

Errors use OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`, with these statuses:

| Status | When |
| --- | --- |
| 400 | An invalid or unsupported request; `param` names the field. |
| 401 | `--api-key` is set and the request doesn't carry it. |
| 404 | An unknown model (`model_not_found`), a model that isn't installed (`model_not_installed`), or an unknown path. |
| 403 | A gated model's download was refused (`model_gated`): pass `--hf-token` or set `HF_TOKEN`. |
| 415 | A `POST` body that isn't `application/json`. |
| 421 | A `Host` the server doesn't answer for. |
| 503 | Memory pressure or GPU admission refused the request; retry later. |
