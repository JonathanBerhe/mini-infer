# Run mini-infer behind LiteLLM Proxy for hybrid cloud burst

LiteLLM Proxy routes OpenAI chat and completion requests across local mini-infer workers and cloud mini-infer workers. Local GPUs serve normal team traffic at zero API cost. When local memory or queues fill up, the local worker returns HTTP 429 and LiteLLM spills new requests to Modal GPUs or Google Cloud TPUs. [ADR-069](decisions/ADR-069-litellm-hybrid-burst-worker.md) records the reasons for this design.

## Start the local worker

Start a local mini-infer worker with prefix caching (reusing KV blocks from earlier prompts) and overload rejection (returning HTTP 429 before admission). Set the same served model name on both local and cloud workers so LiteLLM treats them as one model group.

| Variable | Example | Effect |
|---|---|---|
| `MINI_INFER_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Loads this Hugging Face checkpoint on the worker. |
| `MINI_INFER_SERVED_MODEL_NAME` | `qwen-coder` | Names the model in `/v1/models` and `/metrics`. |
| `MINI_INFER_API_KEY` | `<secret>` | Requires `Authorization: Bearer <secret>` on `/v1/*` routes. |
| `MINI_INFER_PREFIX_CACHE` | `1` | Reuses KV blocks for prompts that share a start. |
| `MINI_INFER_OVERLOAD_KV_USAGE` | `0.90` | Rejects admissions when KV-cache use reaches this fraction (0.0 to 1.0). |
| `MINI_INFER_OVERLOAD_MAX_WAITING` | `4` | Rejects admissions when waiting requests reach this count (1 or more). |
| `MINI_INFER_OVERLOAD_RETRY_AFTER` | `5` | Sets the `Retry-After` header in seconds on HTTP 429 responses. |
| `MINI_INFER_OVERLOAD_MODE` | `header` | Rejects only requests with `X-Mini-Infer-Reject-On-Overload: 1`. Set `always` to reject every request during overload. |

Run this command on the local GPU host to start the primary worker:

```bash
MINI_INFER_MODEL=Qwen/Qwen2.5-7B-Instruct \
MINI_INFER_SERVED_MODEL_NAME=qwen-coder \
MINI_INFER_HOST=0.0.0.0 \
MINI_INFER_API_KEY="<local-secret>" \
MINI_INFER_PREFIX_CACHE=1 \
MINI_INFER_OVERLOAD_KV_USAGE=0.90 \
MINI_INFER_OVERLOAD_MAX_WAITING=4 \
MINI_INFER_OVERLOAD_MODE=header \
  uv run python -m mini_infer.api.server
```

## Deploy the Modal GPU burst worker

Use Modal for elastic bursts because Modal containers scale to zero when idle. The wrapper in `scripts/deploy/modal_serve.py` runs `mini_infer.api.server` with FlashInfer and stores checkpoints on the `hf-cache` Modal Volume.

1. Create a Modal Secret named `mini-infer-worker` that holds `MINI_INFER_API_KEY`. Add `HF_TOKEN` to the same secret if the checkpoint is gated.
2. Deploy the burst worker with your model, GPU type, and container cap:

```bash
MINI_INFER_MODEL=Qwen/Qwen2.5-7B-Instruct \
MINI_INFER_SERVED_MODEL_NAME=qwen-coder \
MINI_INFER_MODAL_GPU=H100 \
MINI_INFER_MODAL_MAX_CONTAINERS=2 \
MINI_INFER_MODAL_SCALEDOWN_WINDOW=240 \
MINI_INFER_MODAL_SECRET=mini-infer-worker \
  uv run modal deploy scripts/deploy/modal_serve.py
```

3. Copy the HTTPS URL that Modal prints and append `/v1` when you set `MODAL_MINI_INFER_URL` for LiteLLM.

Make sure that `MINI_INFER_MODAL_MAX_CONTAINERS` stays low on your first deployment. A low cap limits cloud spend if an automated loop sends many requests.

## Deploy the Google Cloud TPU worker

Use a Google Cloud TPU VM for scheduled workday overflow or for large models that do not fit on local GPUs. The script in `scripts/deploy/gcp_tpu_serve.sh` installs TorchTPU (`torch_tpu`), enables `tpu_pallas`, configures a persistent XLA compilation cache at `/var/cache/mini-infer/xla`, and runs `mini-infer-worker.service` under systemd.

1. Create the TPU worker on a project and zone that have TPU quota. A single `v5litepod-1` has 16 GB of HBM and fits `Qwen/Qwen2.5-0.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct`. Use `v6e-1` (32 GB HBM) for 7B models:

```bash
PROJECT=<gcp-project> \
ZONE=europe-west4-a \
ACCEL=v5litepod-1 \
MINI_INFER_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
MINI_INFER_SERVED_MODEL_NAME=qwen-coder \
MINI_INFER_TPU_COMPILE=1 \
MINI_INFER_API_KEY="<tpu-secret>" \
  bash scripts/deploy/gcp_tpu_serve.sh create
```

2. Stop the VM outside work hours and start it in the morning. Compute charges pause while the disk and XLA cache stay on the VM:

```bash
PROJECT=<gcp-project> ZONE=europe-west4-a bash scripts/deploy/gcp_tpu_serve.sh stop
PROJECT=<gcp-project> ZONE=europe-west4-a bash scripts/deploy/gcp_tpu_serve.sh start
```

3. Keep `MINI_INFER_HOST=127.0.0.1` on the TPU VM and connect LiteLLM through an SSH tunnel (`bash scripts/deploy/gcp_tpu_serve.sh tunnel 8001`), Tailscale, or Google Cloud Private Service Connect. Do not expose port 8000 directly to the public internet. Use `scripts/deploy/litellm_gcp_config.yaml` when bursting only to Google Cloud TPUs without Modal.

## Configure LiteLLM Proxy

The reference configuration in `scripts/deploy/litellm_config.yaml` defines three model aliases for a development team:

- `team-coder` sends traffic to the local GPU worker (`order: 1`) with `X-Mini-Infer-Reject-On-Overload: 1`. When the local worker returns HTTP 429, LiteLLM retries against the Modal GPU worker (`order: 2`).
- `team-coder-local` points only to the local GPU worker and omits `X-Mini-Infer-Reject-On-Overload`. Sensitive prompts queue locally during load spikes and never leave the office network.
- `team-deep` routes large reasoning models to a dedicated cloud worker on Google Cloud TPUs or multi-GPU Modal.

Set `cooldown_time: 5` and `allowed_fails: 1` in `router_settings`. A short cooldown lets the local GPU reclaim traffic five seconds after a burst ends. Set a longer timeout (such as `120` seconds) on the Modal deployment so the first burst request waits through a container cold start.

Export the endpoint URLs and API keys, then start LiteLLM Proxy:

```bash
export LOCAL_MINI_INFER_URL="http://127.0.0.1:8000/v1"
export LOCAL_MINI_INFER_API_KEY="<local-secret>"
export MODAL_MINI_INFER_URL="https://<your-modal-endpoint>/v1"
export MODAL_MINI_INFER_API_KEY="<modal-secret>"
export LITELLM_MASTER_KEY="<proxy-master-key>"

litellm --config scripts/deploy/litellm_config.yaml --port 4000
```

## Endpoints and metrics

Every mini-infer worker serves the same OpenAI-compatible HTTP surface across CUDA, Apple Silicon, Modal, and Google Cloud TPUs:

| Endpoint | API key | Content |
|---|---|---|
| `GET /health` | No | Returns 200 while the engine thread runs and 503 after it stops. |
| `GET /metrics` | No | Exports queue gauges, KV-cache use, and `mini_infer_overload_rejections_total`. |
| `GET /v1/models` | Yes | Lists `MINI_INFER_SERVED_MODEL_NAME`. |
| `POST /v1/completions` | Yes | Text completions with SSE streaming, `stop` sequences, and `stream_options.include_usage`. |
| `POST /v1/chat/completions` | Yes | Chat completions with model chat templates, OpenAI `tools` and `tool_calls` (ADR-070), SSE streaming, `stop`, and `stream_options.include_usage`. |

All three server schedulers (`ContinuousScheduler`, `StateCacheContinuousScheduler`, and `PDScheduler`) expose `load_stats()`. Scrape `/metrics` in Prometheus to compare local capacity against `mini_infer_overload_rejections_total`.

## Limits

- Tool calling parses model tags after generation rather than masking tokens with a grammar. Set `MINI_INFER_TOOL_CALL_PARSER` (`auto`, `hermes`, `mistral`, or `json`) to pin one format.
- LiteLLM `least-busy` routing does not track KV-cache prefixes across multiple local GPUs. Run one tensor-parallel local endpoint or add a custom LiteLLM routing hook if you need prefix stickiness across several local hosts.
- Google Cloud TPU workers need a warm start or a saved XLA cache. Use them for scheduled overflow rather than sudden short spikes.

## What the tests cover

The CPU unit tests cover the worker contract and spillover path with no model download:

- `tests/unit/api/test_chat_completions.py`: chat template encoding, pre-tokenized prompt handling, `stop` buffers, and `stream_options.include_usage`.
- `tests/unit/api/test_overload.py`: `OverloadPolicy` parsing, HTTP 429 admission rejection in `header` and `always` modes, and `load_stats()` on `StateCacheContinuousScheduler` and `PDScheduler`.
- `tests/unit/api/test_burst_spillover.py`: two-worker spillover on HTTP 429, local-only routing isolation, Modal worker environment rules, and LiteLLM configuration checks.

On 2026-12-30 we also ran a live spillover test with `scripts/deploy/burst_smoke.py` and LiteLLM Proxy 1.116.0:

- The primary worker ran `Qwen/Qwen2.5-0.5B-Instruct` locally with `MINI_INFER_OVERLOAD_MAX_WAITING=1` and `MINI_INFER_OVERLOAD_MODE=header`.
- The secondary worker ran the same checkpoint on a Spot Google Cloud TPU `v5litepod-1` in `europe-west4-b` with `tpu_pallas` and `MINI_INFER_TPU_COMPILE=1` over an SSH tunnel.
- Both workers returned the exact same answer (`The capital of France is Paris.`) on the baseline prompt.
- During a six-request concurrent burst (five `team-coder` requests and one `team-coder-local` request), all six returned HTTP 200. The local worker rejected four burst requests with HTTP 429, LiteLLM spilled those four to the TPU worker, and `team-coder-local` stayed on the local worker.
