# mini-infer

> mini-infer is a research project. It is not production software, and its APIs can change without notice.

mini-infer is an LLM inference engine, written from scratch. It ports new model architectures soon after they are published. Each port matches the upstream reference implementation bit for bit.

## Features

mini-infer has these features:

* Thirteen model families, from Qwen2 and Gemma to DeepSeek-V4, GLM-5.2, MiniMax-M3, Inkling, Kimi Linear, and Kimi K3. See [Supported models](#supported-models).
* A continuous-batching scheduler. New requests join the running batch at each step.
* A paged KV cache (the attention memory, stored in fixed-size blocks), with prefix caching and chunked prefill.
* An HTTP server that is compatible with the OpenAI Completions API, with SSE streaming.
* INT8 weight quantization, and KV-cache quantization in FP8, NVFP4, and TurboQuant (3-bit and 4-bit).
* Tensor parallelism across GPUs and Google TPUs, and separate workers for prefill and decode.
* Speculative decoding with a draft model, and DSpark (a drafter that proposes a block of tokens at a time). DSpark also works with many requests in flight.
* Custom kernels for NVIDIA GPUs (Triton), Google TPUs (Pallas), and AWS Trainium (NKI). Other devices use a PyTorch reference path.

Benchmark results are in [docs/benchmarks/](docs/benchmarks/). Design decisions are in [docs/decisions/](docs/decisions/), one ADR (architecture decision record) per decision.

## Performance

Each model below ran on one NVIDIA H100 and one B200 on 2026-12-03. Each request has a 1,024-token prompt of real text and up to 128 output tokens, with bf16 weights and greedy sampling.

- TTFT (time to first token) and decode speed are for one request at a time.
- Throughput is the total output speed of 16 requests that start together, prefill included.

Each cell shows H100 / B200. The [2026-12-03 report](docs/benchmarks/2026-12-03-model-metrics.md) has the method, gains vs the [2026-11-05 baseline](docs/benchmarks/2026-11-05-model-metrics.md), and the command that reproduces the numbers. The speedup of each kernel optimization is in [docs/benchmarks](docs/benchmarks/README.md) and the [GPU optimization report](docs/benchmarks/2026-12-02-nvidia-gpu-kernel-optimizations.md).

| Model | Path | TTFT (ms) | Decode (tok/s) | Throughput, 16 requests (tok/s) |
|---|---|---|---|---|
| Qwen2.5-7B | Paged, FlashInfer, CUDA graphs | 37 / 28 | 164 / 300 | 1,598 / 2,890 |
| Qwen3-8B | Paged, FlashInfer, CUDA graphs | 44 / 34 | 151 / 245 | 1,432 / 2,343 |
| Llama 3.1 8B | Paged, FlashInfer, CUDA graphs | 43 / 35 | 163 / 272 | 1,558 / 2,601 |
| Mistral 7B v0.3 | Paged, FlashInfer, CUDA graphs | 44 / 33 | 171 / 287 | 1,601 / 2,690 |
| Gemma 3 1B | Paged, FlashInfer, multi-window CUDA graphs | 21 / 17 | 539 / 584 | 5,564 / 6,963 |
| Gemma 4 31B | Paged, FlashInfer + 512-dim Triton, CUDA graphs | out of memory / 118 | - / 77 | - / 665 |
| Mixtral 8x7B | Paged, FlashInfer, CUDA graphs | does not fit / 131 | - / 99 | - / 541 |
| DeepSeek-V2-Lite | Paged, absorbed MLA + Flash SDPA, no graph | 211 / 109 | 28 / 57 | 377 / 742 |
| Qwen3.8-27B | Own cache, Triton GDN, decode graph | 160 / 120 | 43 / 71 | 353 / 534 |
| Nemotron 3.5 Lightning 30B-A3B | Own cache, Triton Mamba-2, decode graph | 74 / 54 | 117 / 152 | 615 / 869 |
| Kimi Linear 48B-A3B | Own cache, Triton KDA, decode graph | does not fit / 126 | - / 133 | - / 571 |
| DeepSeek-V4-Flash | 2x B200, tensor parallel, decode graph | - / 182 | - / 30.7 | - / 269 |

Not measured, because they need more GPUs than this setup or a streaming multi-GPU loader: Kimi K3 and K3.1 Pro (2.8T), Inkling (975B), GLM-5.2 and GLM-5.3 (753B), MiniMax-M3 (428B), DeepSeek-V4-Pro, DeepSeek-V3 and Kimi-K2. The report lists the reason for each.

### Google Cloud TPU

The runs below used native TorchTPU (`torch_tpu`), Pallas paged attention (`tpu_pallas`), and static shape buckets (`torch.compile(backend="tpu")`) on Spot Google Cloud TPUs in bf16. The backend supports sliding-window attention, absorbed MLA, static-shape MoE dispatch, hybrid state-cache decode, and async `DeviceTokens`. Full tables, page-size sweeps, and XProf traces are in [docs/benchmarks/2026-11-29-torchtpu-v5e-v6e.md](docs/benchmarks/2026-11-29-torchtpu-v5e-v6e.md) and [docs/benchmarks/2026-12-02-torchtpu-model-coverage.md](docs/benchmarks/2026-12-02-torchtpu-model-coverage.md).

| Model | Hardware | Context | Batch 1 (tok/s) | Batch 16 (tok/s) | Batch 32 (tok/s) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 1x TPU v5e (`v5litepod-1`, `bs=16`) | Short | 393.7 | 5,169.2 | 7,338.7 |
| Gemma 3 1B (SWA + full) | 1x TPU v5e (`v5litepod-1`, `bs=16`) | Short | 223.3 | 3,549.4 | 6,966.4 |
| Qwen2.5-0.5B | 1x TPU v6e (`v6e-1`, `bs=128`) | 1,024 / 2,048 | 168.1 / 166.7 | 1,554.2 / 1,137.2 | 2,351.2 / 1,427.7 |
| Qwen2.5-7B | 4x TPU v5e (`v5litepod-4`, `TP=4`, `bs=16`) | Short | 180.2 | 2,602.6 | 4,620.0 |
| Qwen2.5-7B | 4x TPU v6e (`v6e-4`, `TP=4`, `bs=128`) | Short | 145.5 | 3,003.5 | 5,928.2 |
| Qwen2.5-7B | 4x TPU v6e (`v6e-4`, `TP=4`, `bs=128`) | 1,024 / 2,048 | 145.5 / 144.5 | 2,935.8 / 2,305.1 | 4,423.5 / 3,017.9 |

## Quickstart

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Run the unit tests. They run on the CPU and do not download a model.

```bash
uv run pytest tests/unit/ -q
```

Start the API server. The first start downloads `Qwen/Qwen2.5-0.5B-Instruct`.

```bash
uv run python -m mini_infer.api.server
```

In a second shell, send a request to the server:

```bash
curl -N http://localhost:8000/v1/completions -H 'Content-Type: application/json' -d '{"model":"qwen","prompt":"The capital of France is","max_tokens":8,"stream":true}'
```

The engine selects the device automatically: CUDA, then TPU, then MPS, then CPU.

## Supported models

The engine selects the model class from `config.architectures[0]` in the Hugging Face configuration. It loads Hugging Face safetensors directly.

| Hugging Face architecture | Examples | Notes |
|---|---|---|
| `Qwen2ForCausalLM` | Qwen2.5 0.5B to 32B | |
| `Qwen3ForCausalLM` | Qwen3 0.6B to 32B | [doc](docs/architectures/qwen3.md) |
| `Qwen3_5ForConditionalGeneration` | Qwen3.8-27B, Qwen3.5, Qwen3.6 (text only) | [doc](docs/architectures/qwen3-5.md) |
| `LlamaForCausalLM` | Llama 2/3/4, SmolLM2, TinyLlama, Nemotron | [doc](docs/architectures/llama.md) |
| `MistralForCausalLM` | Mistral 7B, Small, Large | [doc](docs/architectures/mistral.md) |
| `Gemma3ForCausalLM` | Gemma 3 1B, 4B | [doc](docs/architectures/gemma-3.md) |
| `Gemma4ForConditionalGeneration` | Gemma 4 31B (text only) | [doc](docs/architectures/gemma-4.md) |
| `MixtralForCausalLM` | Mixtral 8x7B, 8x22B | [doc](docs/architectures/mixtral.md) |
| `DeepseekV2ForCausalLM` | DeepSeek-V2, V3, Kimi-K2 | [doc](docs/architectures/deepseek-v2-mla.md) |
| `DeepseekV4ForCausalLM` | DeepSeek-V4-Pro, V4-Flash | [doc](docs/architectures/deepseek-v4.md) |
| `GlmMoeDsaForCausalLM` | GLM-5.2, GLM-5.3 | [doc](docs/architectures/glm-moe-dsa.md) |
| `MiniMaxM3SparseForConditionalGeneration` | MiniMax-M3 (text only) | [doc](docs/architectures/minimax-m3.md) |
| `InklingForConditionalGeneration` | Inkling (text only) | [doc](docs/architectures/inkling.md) |
| `KimiLinearForCausalLM` | Kimi Linear 48B | [doc](docs/architectures/kimi-linear.md) |
| `KimiK3ForConditionalGeneration` | Kimi K3 (text only) | [doc](docs/architectures/kimi-k3.md) |
| `KimiK31ForConditionalGeneration` | Kimi K3.1 Pro (text only) | [doc](docs/architectures/kimi-k3.md) |
| `NemotronHForCausalLM` | Nemotron 3.5 Lightning 30B-A3B, Nemotron 3 Nano 4B (text only) | [doc](docs/architectures/nemotron-h.md) |

To add a model family, add a folder in `src/mini_infer/models/`. Build the model from the shared blocks in `src/mini_infer/models/blocks/` (RMSNorm, RoPE, attention, MoE). Decorate the class with `@register_model`, and import its module in `_register_builtin_models()` in [`models/__init__.py`](src/mini_infer/models/__init__.py). [mistral.py](src/mini_infer/models/mistral/mistral.py) is the shortest example.

Tests compare each port with the Hugging Face reference. Small models load a real checkpoint. Models too large for a laptop run on Modal GPUs, or each block runs against the reference block on synthetic input.

## Usage

### Python

```python
from mini_infer.engine.model_runner import ModelRunner
from mini_infer.engine.sampler import SamplingParams
from mini_infer.scheduler import ContinuousScheduler, Request

runner = ModelRunner.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct",
    quant=None,                       # "int8" enables W8A16 weight-only quant
    kv_quant=None,                    # "turbo4" | "turbo3" | "fp8" | "nvfp4"
    attention_backend="flash_attn",   # "flashinfer" required for fp8/nvfp4
)

scheduler = ContinuousScheduler(runner)
scheduler.start()
try:
    result = scheduler.run(Request(
        prompt="The capital of France is",
        sampling_params=SamplingParams(temperature=0.0),  # greedy
        max_tokens=32,
    ))
    print(result.text)
finally:
    scheduler.stop()
```

### KV-cache modes

| `kv_quant` | `attention_backend` | KV size vs bf16 | Hardware |
|---|---|---|---|
| `None` (default) | `flash_attn` or `flashinfer` | 100% | All CUDA GPUs |
| `None` | `tpu_pallas` (`heads_first`) | 100% | Google TPU v5e, v6e |
| `turbo4` | `flash_attn` or Triton | 38% | All CUDA GPUs |
| `turbo3` | `flash_attn` or Triton | 26% | All CUDA GPUs |
| `fp8` | `flashinfer` (with CUDA graphs) | 50% | H100, H200, B200 |
| `nvfp4` | `flashinfer` | 28% | B200 |

### HTTP server

The `/v1/completions` endpoint supports a subset of the OpenAI Completions API. You set the server configuration with environment variables:

* `MINI_INFER_MODEL`: the Hugging Face model ID. The default is `Qwen/Qwen2.5-0.5B-Instruct`.
* `MINI_INFER_USE_PD=1`: use separate prefill and decode workers.
* `MINI_INFER_PD_MODE`: `serial` or `parallel`.
* `MINI_INFER_PREFIX_CACHE=1`: reuse the KV blocks of an earlier prompt with the same start.
* `MINI_INFER_KV_EVENTS_ENDPOINT`: publish KV-cache events for a KV-cache-aware router, such as the llm-d router.

The server also has `/health`, `/metrics` (with vLLM's metric names) and `/v1/models`. [docs/llm-d.md](docs/llm-d.md) tells how to run mini-infer behind the llm-d router. [docs/litellm.md](docs/litellm.md) tells how to run mini-infer behind LiteLLM Proxy with local-first and cloud-burst routing on Modal and Google Cloud TPUs.

```bash
MINI_INFER_MODEL="Qwen/Qwen2.5-7B-Instruct" uv run python -m mini_infer.api.server
```

For quantization or a different attention backend, build the runner in Python and pass it to `make_app(...)`.

## Project layout

* `src/mini_infer/models/`: one folder for each model family, for example `deepseek_v4/` and `qwen/`. A file that only one family uses is in the folder of that family. The `blocks/` folder holds the parts that two or more families use.
* `src/mini_infer/engine/`: model loading, prefill, decode, sampling, and speculative decoding.
* `src/mini_infer/scheduler/`: the engine thread, request admission, and the running batch.
* `src/mini_infer/cache/`: the block pool, the paged KV cache, and the paged attention kernels.
* `src/mini_infer/api/`: the FastAPI server.
* `src/mini_infer/backends/`: the TPU kernels.
* `tests/unit/`: the same folders as `src/mini_infer/`. A test named after one model is in the folder of that model.
* `scripts/`: one folder for each model family, with its GPU smoke tests and tools. The `bench/`, `smoke/`, `dspark/`, and `tpu/` folders hold the other scripts.

[docs/architectures/](docs/architectures/README.md#where-the-code-is) lists the code, test, and script folders of each model family.

## Tests

```bash
uv run pytest tests/unit/ -q
uv run pytest tests/golden/ -q
uv run pytest -m requires_model -v
```

The unit tests run on the CPU on each push. The golden tests compare the output token by token with Hugging Face. The `requires_model` tests download models and compare them bit for bit. A weekly workflow runs them against pinned Hugging Face revisions. Tests marked `large_model` download several GB, so they run only when you add `--run-large-models`.

## Out of scope

* Images, audio, and video. mini-infer runs the text decoder only.
* Training and fine-tuning.
* Kernels that a vendor library already supplies. mini-infer uses flash-attn, FlashInfer, PyTorch SDPA, and XLA where they exist.

## License

MIT. See [LICENSE](LICENSE).
