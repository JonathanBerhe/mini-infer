"""Prometheus metrics for the `/metrics` endpoint.

The queue and KV-cache gauges use vLLM metric names so routers configured for
vLLM can read mini-infer servers with no change (ADR-060). The overload
rejection counter tracks HTTP 429 responses for burst routing (ADR-069). The
text uses the Prometheus text exposition format, version 0.0.4.
"""

from mini_infer.scheduler.load import SchedulerLoad

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _label_value(value: str) -> str:
    """Escape a label value as the exposition format requires."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _gauge(name: str, help_text: str, labels: dict[str, str], value: float) -> list[str]:
    label_text = ",".join(f'{key}="{_label_value(val)}"' for key, val in labels.items())
    return [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} gauge",
        f"{name}{{{label_text}}} {float(value)!r}",
    ]


def _counter(name: str, help_text: str, labels: dict[str, str], value: int) -> list[str]:
    label_text = ",".join(f'{key}="{_label_value(val)}"' for key, val in labels.items())
    return [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} counter",
        f"{name}{{{label_text}}} {int(value)}",
    ]


def render_metrics(
    load: SchedulerLoad | None,
    model_name: str,
    *,
    overload_rejections: int = 0,
) -> str:
    """Return the metrics text. With no load snapshot and zero rejections, return empty text.

    `model_name` is the name that clients send in the `model` field, as in
    vLLM's `model_name` label.
    """
    if load is None and overload_rejections == 0:
        return ""
    model = {"model_name": model_name}
    lines: list[str] = []
    if load is not None:
        lines.extend(
            [
                *_gauge(
                    "vllm:num_requests_waiting",
                    "Number of requests waiting to be processed.",
                    model,
                    load.num_waiting,
                ),
                *_gauge(
                    "vllm:num_requests_running",
                    "Number of requests in model execution batches.",
                    model,
                    load.num_running,
                ),
                *_gauge(
                    "vllm:kv_cache_usage_perc",
                    "KV-cache usage. 1 means 100 percent usage.",
                    model,
                    load.kv_cache_usage,
                ),
                *_gauge(
                    "vllm:cache_config_info",
                    "Information of the KV-cache configuration.",
                    {"block_size": str(load.block_size), "num_gpu_blocks": str(load.num_blocks)},
                    1,
                ),
            ]
        )
    lines.extend(
        _counter(
            "mini_infer_overload_rejections_total",
            "Total requests rejected with HTTP 429 due to worker overload.",
            model,
            overload_rejections,
        )
    )
    return "\n".join(lines) + "\n"
