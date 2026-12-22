# Server, API and configuration

[← README](../README.md)

## Run it as a service

```bash
ontology-anything serve      # HTTP on :8080, gRPC on :50051 (configure with ONTOLOGY_CONFIG)
```

Or with Docker, which bundles `ffmpeg`:

```bash
docker build -t ontology-anything .
docker run -p 8080:8080 -p 50051:50051 -e OPENROUTER_API_KEY ontology-anything
```

**Extract synchronously** (documents, images, short clips; up to 20 MB / 60 s):

```bash
curl -X POST http://localhost:8080/v1/ontology/extract \
  -F "file=@datasets/sample/files/architecture_meeting.txt;type=text/plain" \
  -F 'options={
    "schema_mode": "hybrid",
    "output_format": "property_graph",
    "extraction_strategy": "grounded_v17",
    "provider": { "name": "openrouter", "model": "google/gemini-2.5-flash-lite" }
  }'
```

Tables and nested documents (CSV, TSV, spreadsheets, JSON, YAML, TOML, XML) are read without a model here too, with or without a schema and whatever the provider: 0 model calls, a few milliseconds, and sources down to the line, cell, JSON Pointer or XML path. In archives and e-mails that mix prose with tables or nested attachments, the structured parts are read without a model and only the prose goes to the model. Send `"read_tables_with_model": true` to have the model read tables and nested documents instead. To never call a model, pick `"provider": {"name": "offline"}` in a request, a job or gRPC `options_json`, or set `default_provider = "offline"` in the config.

## Large files: async jobs (long video and audio, up to 512 MB)

```bash
# Submit; the upload streams to a disk spool
JOB_ID=$(curl -s -X POST http://localhost:8080/v1/ontology/jobs \
  -F "file=@datasets/sample/files/demo_walkthrough.mp4;type=video/mp4" \
  -F 'options={"schema_mode":"hybrid","output_format":"auto_ontology_mcp"}' | jq -r '.job_id')

curl -s "http://localhost:8080/v1/ontology/jobs/${JOB_ID}" | jq          # status and stage progress
curl -s "http://localhost:8080/v1/ontology/jobs/${JOB_ID}/result" | jq   # final ontology
```

## Built for bursts

Semaphore backpressure answers `429` instead of queuing forever. Large media streams to disk through the async Job API.

## HTTP REST (default `0.0.0.0:8080`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/healthz` | Liveness probe |
| `GET` | `/readyz` | Readiness, default provider, cache entry count |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/v1/strategies` | Extraction strategies, built-in and yours, with the default |
| `POST` | `/v1/ontology/extract` | Synchronous extraction (`multipart/form-data`: `file`, `options`) |
| `POST` | `/v1/ontology/jobs` | Submit an async job (streamed spool, returns `job_id`) |
| `GET` | `/v1/ontology/jobs/{job_id}` | Job status and stage progress |
| `GET` | `/v1/ontology/jobs/{job_id}/result` | Completed ontology JSON |
| `DELETE` | `/v1/ontology/jobs/{job_id}` | Cancel a job and clean up its spool file |

## gRPC (default `0.0.0.0:50051`, schema in [proto/ontology.proto](../proto/ontology.proto))

| RPC (`ontology.v1.OntologyService`) | Request → Response | Description |
|---|---|---|
| `ExtractOntology` | `ExtractOntologyRequest` → `ExtractOntologyResponse` | Synchronous extraction |
| `SubmitExtractionJob` | `stream SubmitJobChunk` → `JobStatusResponse` | Client-streaming upload for async jobs |
| `GetJobStatus` | `JobIdRequest` → `JobStatusResponse` | Job status |
| `WatchJob` | `JobIdRequest` → `stream JobStatusResponse` | Live job updates |
| `GetJobResult` | `JobIdRequest` → `ExtractOntologyResponse` | Final ontology payload |
| `CancelJob` | `JobIdRequest` → `JobStatusResponse` | Cancel a job |

## Configuration (TOML or YAML via `ONTOLOGY_CONFIG`)

Excerpt from [config.example.toml](../config.example.toml):

```toml
[server]
http_addr = "0.0.0.0:8080"
grpc_addr = "0.0.0.0:50051"

[limits]
sync_max_bytes = 20971520       # 20 MB
async_max_bytes = 536870912     # 512 MB
sync_max_media_secs = 60
max_concurrent_requests = 16
max_concurrent_ai_calls = 8
max_concurrent_jobs = 8
job_ttl_secs = 3600

[cache]
max_entries = 1024

[preprocessing]
text_chunk_chars = 3000
text_overlap_ratio = 0.12
image_max_dimension = 1280
audio_window_secs = 30
audio_overlap_secs = 3
video_keyframe_interval_secs = 5

[provider]
default_provider = "openrouter"

[provider.openrouter]
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
text_model = "google/gemini-3-flash-preview"
vision_model = "google/gemini-3-flash-preview"
audio_model = "google/gemini-3-flash-preview"
fallback_models = ["openai/gpt-4o-mini", "google/gemini-2.5-flash-lite"]
decision_model = "typesafe/jev-1.14"   # Decisions API model; optional
decisions_enabled = true               # false: never call the Decisions API
timeout_secs = 60
max_retries = 3
base_backoff_ms = 200

# A local OpenAI-compatible server (Ollama, vLLM, LM Studio): no key, nothing leaves the
# machine. Pick it with --provider ollama, "provider": {"name": "ollama"}, or
# default_provider = "ollama". Fallbacks stay on this server.
[[providers]]
name = "ollama"
kind = "openai_compatible"
base_url = "http://localhost:11434/v1"
text_model = "llama3.1"
# vision_model = "llava"            # left out: text_model
# api_key_env = "VLLM_API_KEY"      # left out: no Authorization header
# fallback_models = ["qwen2.5"]
# timeout_secs = 300
```

For Ollama's native API, use `kind = "ollama"`. `base_url` is the server root without `/v1`, and these keys are added:

```toml
[[providers]]
name = "ollama-native"
kind = "ollama"
base_url = "http://localhost:11434"
text_model = "qwen3.5:4b"
# vision_model = "qwen2.5vl:7b"     # images; left out: image input fails with a clear error
# decision_model = "d3"             # local System One model (/v1/systemone); left out: LLM-only
# num_ctx = 16384                   # options.num_ctx; left out: 16384
# keep_alive = "10m"                # left out: Ollama's default
# think = false                     # left out: the model's default
# api_key_env = "OLLAMA_API_KEY"    # optional, for a gateway in front of Ollama
```

`audio_model` and `fallback_models` are rejected for this kind, and so are `num_ctx`, `keep_alive`, `think` and `decision_model` on `openai_compatible`. Built-in OpenRouter model ids (`google/gemini-3-flash-preview`, `typesafe/jev-1.14`, ...) are replaced by the configured model, so a strategy's cloud default never reaches Ollama as a 404. `decision_model` answers the same `noul` / `choice` / `score` questions as the Decisions API, and every reply is range- and key-checked; its scores are not calibrated like Jev's. `pin_models` is rejected with this kind, because the benchmark models it pins are not local. Redirects are not followed, so requests stay on `base_url`, and an error names only the HTTP status and the kind of failure, never the server's own text, which can quote the document. `base_url` is trimmed of whitespace and trailing slashes once; the result cache key and `doctor` use that same address. `doctor` checks `GET /api/tags` and that `text_model` is pulled.

For `kind = "openai_compatible"`, a server that rejects `response_format: json_schema` is asked for `json_object`, then for plain JSON, once; the provider remembers what worked and logs the switch. `fallback_models` are tried on that same server. `doctor` checks that each `openai_compatible` server answers `GET /models` and serves its `text_model`.

## Models

Point `--base-url` at Ollama, vLLM, LM Studio or any OpenAI-compatible server and extract with no API key, nothing leaving your machine. OpenRouter is built in, with `decide()` logprob scoring and the TypeSafe Jev Decisions API. Name more servers as `[[providers]]`, pick one with `--provider`, pin any model with `--model`, or implement `ModelProvider` yourself ([Rust traits](extending.md#rust-traits)).
