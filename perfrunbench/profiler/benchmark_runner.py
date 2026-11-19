from __future__ import annotations

import csv
import json
from statistics import quantiles
from pathlib import Path

from perfrunbench.resource.budget import ResourceBudget
from perfrunbench.resource.guard import check_memory_start_guard
from perfrunbench.resource.monitor import ResourceMonitor
from perfrunbench.tuner.search_space import InferenceConfig
from perfrunbench.utils.config import ensure_parent


def synthetic_profile(config: InferenceConfig, model_config: dict | None = None) -> dict:
    params = (model_config or {}).get("parameter_count", 10_000_000)
    model_factor = params / 10_000_000
    backend_factor = 0.82 if config.backend == "onnxruntime" else 1.0
    precision_factor = 0.72 if config.precision == "int8" else 1.0
    graph_factor = {
        "disable": 1.0,
        "basic": 0.94,
        "extended": 0.89,
        "all": 0.86,
    }.get(config.graph_optimization, 1.0)
    thread_factor = max(0.52, 1.0 / (config.thread_count ** 0.35))
    batch_efficiency = 0.78 + 0.22 / max(config.batch_size, 1)
    latency_ms = 7.5 * model_factor * backend_factor * precision_factor * graph_factor
    latency_ms *= thread_factor * config.batch_size * batch_efficiency
    throughput = (config.batch_size * 1000.0) / latency_ms
    memory_mb = 180 + model_factor * 85 + config.batch_size * 18
    if config.precision == "int8":
        memory_mb *= 0.72
    samples = [latency_ms * (0.96 + i * 0.004) for i in range(20)]
    p50, p95, p99 = quantiles(samples, n=100)[49], quantiles(samples, n=100)[94], quantiles(samples, n=100)[98]
    return {
        "mode": "synthetic",
        "model": (model_config or {}).get("name", "unknown"),
        **config.__dict__,
        "latency_ms": round(latency_ms, 3),
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
        "latency_p99_ms": round(p99, 3),
        "throughput": round(throughput, 3),
        "memory_mb": round(memory_mb, 3),
    }


def real_profile(
    config: InferenceConfig,
    model_config: dict,
    profiler_config: dict | None = None,
    model_cache: dict | None = None,
    resource_budget: ResourceBudget | None = None,
    resource_context: dict | None = None,
) -> dict:
    if config.precision != "fp32":
        raise ValueError("real profiling currently supports fp32 only")

    from perfrunbench.backends.onnxruntime_backend import ONNXRuntimeBackend, summarize_onnx_latencies
    from perfrunbench.backends.pytorch_backend import PyTorchBackend, summarize_latencies
    from perfrunbench.models.model_loader import load_torchvision_model
    from perfrunbench.models.onnx_exporter import export_to_onnx

    profiler = profiler_config or {}
    budget = resource_budget or ResourceBudget()
    warmup = int(profiler.get("warmup", 5))
    repeat = int(profiler.get("repeat", 20))
    model_cache = model_cache if model_cache is not None else {}
    resource_context = resource_context or {}

    model_name = model_config.get("name", "resnet18")
    input_shape = [int(item) for item in model_config.get("input_shape", [1, 3, 224, 224])]
    input_shape[0] = 1

    start_guard = check_memory_start_guard(budget)
    with ResourceMonitor(budget) as monitor:
        model = model_cache.get("torch_model")
        if model is None:
            model = load_torchvision_model(model_name)
            model_cache["torch_model"] = model

        if config.backend == "pytorch":
            backend = PyTorchBackend(model, input_shape, config.thread_count)
            latencies = backend.run(config.batch_size, warmup, repeat)
            summary = summarize_latencies(latencies)
        elif config.backend == "onnxruntime":
            onnx_path = _onnx_path(model_name, profiler)
            if not onnx_path.exists():
                export_to_onnx(model, input_shape, onnx_path)
            backend = ONNXRuntimeBackend(str(onnx_path), input_shape, config.thread_count, config.graph_optimization)
            latencies = backend.run(config.batch_size, warmup, repeat)
            summary = summarize_onnx_latencies(latencies)
        else:
            raise ValueError(f"Unsupported real backend: {config.backend}")
    resource_summary = monitor.summary()
    latency_ms = summary["latency_ms"]
    throughput = (config.batch_size * 1000.0) / latency_ms if latency_ms else 0.0
    total_cores = resource_context.get("logical_cpu_count")
    total_memory_mb = start_guard.get("total_memory_mb")
    return {
        "mode": "real",
        "model": model_name,
        **config.__dict__,
        **summary,
        "throughput": round(throughput, 3),
        "memory_mb": resource_summary["peak_rss_mb"],
        **budget.to_record(total_cores, total_memory_mb),
        **resource_context,
        **start_guard,
        **resource_summary,
    }


def filter_real_configs(configs: list[InferenceConfig]) -> list[InferenceConfig]:
    return [config for config in configs if config.precision == "fp32"]


def write_records(records: list[dict], output: str, csv_output: str | None = None) -> None:
    output_path = ensure_parent(output)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
    if csv_output:
        write_csv_records(records, csv_output)


def write_csv_records(records: list[dict], output: str) -> None:
    if not records:
        return
    output_path = ensure_parent(output)
    fieldnames = list(records[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _onnx_path(model_name: str, profiler: dict) -> Path:
    onnx_dir = Path(profiler.get("onnx_dir", "artifacts/onnx"))
    return onnx_dir / f"{model_name}.onnx"
