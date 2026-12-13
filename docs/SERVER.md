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

### `GET /health`

`{"status": "ok"}`.

### GPU priority

`X-Aether-Priority: low | medium | high` sets the request's GPU priority (`GPUJob`). Waiting requests start highest
priority first, in arrival order within a priority. Requests on one model run one at a time.

## Errors

Errors use OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`, with these statuses:

| Status | When |
| --- | --- |
| 400 | An invalid or unsupported request; `param` names the field. |
| 401 | `--api-key` is set and the request doesn't carry it. |
| 404 | An unknown model (`model_not_found`), a model that isn't installed (`model_not_installed`), or an unknown path. |
| 415 | A `POST` body that isn't `application/json`. |
| 421 | A `Host` the server doesn't answer for. |
| 503 | Memory pressure or GPU admission refused the request; retry later. |
