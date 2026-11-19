from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from perfrunbench.command_benchmark import benchmark_command, compare_benchmarks
from perfrunbench.payback import estimate_payback
from perfrunbench.profiler.hardware_info import collect_hardware_info, write_hardware_info
from perfrunbench.gpu.nvidia_tuner import (
    NvidiaTuningError,
    apply_nvidia_tuning,
    available_nvidia_profiles,
    recommend_nvidia_tuning,
    restore_nvidia_tuning,
)
from perfrunbench.resource.advanced_tuning import (
    AdvancedRunOptions,
    AdvancedTuningError,
    parse_extra_env,
    validate_advanced_confirmation,
)
from perfrunbench.report.run_report import generate_run_report
from perfrunbench.report.comparison_report import generate_comparison_report
from perfrunbench.report.training_tuning_report import generate_training_tuning_report
from perfrunbench.report.arm_inference_report import generate_arm_inference_report
from perfrunbench.report.arm_size_scaling_report import generate_arm_size_scaling_report
from perfrunbench.recommendation.optimizer import (
    LATEST_RECOMMENDATION,
    OPTIMIZATION_TARGETS,
    budget_from_recommendation,
    load_recommendation,
    optimize_recommendation,
)
from perfrunbench.resource.budget import ResourceBudget
from perfrunbench.resource.comparison_runner import compare_budget_modes, compare_profiles, compare_tuning
from perfrunbench.resource.executor_capabilities import collect_executor_capabilities
from perfrunbench.resource.memory_calibration import calibrate_memory
from perfrunbench.resource.run_analysis import analyze_run, format_analysis
from perfrunbench.resource.run_state import ACTIVE_TUNING_STATE, RUNS_DIR, clear_active_tuning_state, list_runs, load_active_tuning_state, load_manifest
from perfrunbench.resource.workload_runner import launch_performance, run_with_budget
from perfrunbench.runtime_tuner.env import available_runtime_profiles, recommend_runtime_env
from perfrunbench.source_tuner.transaction import SourceTuningError, restore_changed_files
from perfrunbench.system_tuner.runtime import (
    SystemTuningError,
    apply_system_tuning,
    available_profiles,
    recommend_system_tuning,
    restore_system_tuning,
)
from perfrunbench.system_tuner.profile_selector import select_system_profile
from perfrunbench.training_tuner.batch_size import BatchSizeTuningError, tune_batch_size
from perfrunbench.training_tuner.multi_knob import parse_knob_specs, tune_training_knobs
from perfrunbench.golden_path.cli import (
    add_cache_parser,
    add_tune_parser,
    positive_minutes,
    run_auto_from_args,
    run_best_from_args,
)
from perfrunbench.golden_path.config import PUBLIC_PRESETS
from perfrunbench.golden_path.doctor import format_doctor_result, run_doctor
from perfrunbench.platform_validation import add_platform_parser
from perfrunbench.serving.cli import add_serve_parser
from perfrunbench.system_profiles.cli import add_system_parser
from perfrunbench.contention.__main__ import add_contention_parser
from perfrunbench.resource_allocation.cli import add_allocation_parser
from perfrunbench.training_adapter.errors import TrainingConfigError
from perfrunbench.training_adapter.init_config import write_init_config
from perfrunbench.arm_tune.experience import (
    CONCEPTS as ARM_TUNE_CONCEPTS,
    STARTER_PRESETS as ARM_TUNE_PRESETS,
    STARTER_TARGET_TYPES as ARM_TUNE_TARGET_TYPES,
    concept_payload as arm_tune_concept_payload,
    create_starter_bundle as create_arm_tune_starter_bundle,
    format_concepts as format_arm_tune_concepts,
    format_guided_status as format_arm_tune_guided_status,
    format_starter_result as format_arm_tune_starter_result,
    guided_project_status as arm_tune_guided_project_status,
)
from perfrunbench.arm_tune.errors import ArmTuneError

DEMO_WORKLOAD = ["python", "examples/dummy_train.py"]
DEMO_CONFIG = "examples/train_config.yaml"
WORKLOAD_PROFILE_CHOICES = ["auto", "training", "memory", "throughput", "performance", "low-latency", "cpu-conservative"]


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv and Path(sys.argv[0]).stem.casefold() == "perfrunbench":
        argv = ["guide"]
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 2
    return args.handler(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perfrunbench",
        description="PerfRunbench reproducible benchmarking, autotuning, comparison, and guarded recommendation toolkit.",
    )
    subparsers = parser.add_subparsers(dest="command")

    init = subparsers.add_parser("init", help="Create a workload configuration without choosing a CPU architecture.")
    init.add_argument("--adapter", required=True, choices=["pytorch-training", "llama-bench", "llama-server"])
    init.add_argument("--output")
    init.add_argument("--target", choices=ARM_TUNE_TARGET_TYPES, help="Execution target for inference adapters; defaults to SSH.")
    init.add_argument("--preset", choices=ARM_TUNE_PRESETS, default="quick", help="Bounded search budget for inference adapters.")
    init.add_argument("--json", action="store_true")
    init.add_argument("--overwrite", "--force", dest="overwrite", action="store_true", help="Overwrite an existing output config.")
    init.set_defaults(handler=_cmd_init)

    guide = subparsers.add_parser("guide", help="Show the shortest safe workflow for this controller or project.")
    guide.add_argument("--project", help="Optional generated inference project directory.")
    guide.add_argument("--json", action="store_true")
    guide.set_defaults(handler=_cmd_guide)

    explain = subparsers.add_parser("explain", help="Explain inference workloads, metrics, and statistical guards.")
    explain.add_argument("term", nargs="?", choices=sorted(ARM_TUNE_CONCEPTS))
    explain.add_argument("--json", action="store_true")
    explain.set_defaults(handler=_cmd_explain)

    doctor = subparsers.add_parser("doctor", help="Check PerfRunbench readiness without running or tuning the workload.")
    doctor.add_argument("--config", help="Command or training workload configuration.")
    doctor.add_argument("--target-config", help="Local or SSH target configuration for inference validation.")
    doctor.add_argument("--project", help="Generated inference project directory; uses its target.json.")
    doctor.add_argument("--require-production", action="store_true", help="Require a measured-production-ready Linux Arm64 target.")
    doctor.add_argument("--summary", action="store_true", help="Print a concise target summary.")
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument("--debug", action="store_true")
    doctor.add_argument("workload", nargs=argparse.REMAINDER)
    doctor.set_defaults(handler=_cmd_doctor)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect hardware, runtime, limits, and recommendations.")
    inspect_parser.add_argument("--output", default="results/reports/system_info.json")
    inspect_parser.add_argument("--no-write", action="store_true")
    inspect_parser.set_defaults(handler=_cmd_inspect)

    executors = subparsers.add_parser("executors", help="Inspect resource executor capabilities.")
    executors.add_argument("--probe-docker", action="store_true")
    executors.add_argument("--probe-systemd", action="store_true")
    executors.add_argument("--check-sudo-cache", action="store_true")
    executors.set_defaults(handler=_cmd_executors)

    arm = subparsers.add_parser(
        "arm",
        help="Run ArmTune Arm inspection, AI benchmarking, build/runtime tuning, and Passport commands.",
        add_help=False,
    )
    arm.add_argument("--help", action="store_true", dest="arm_help")
    arm.add_argument("arm_args", nargs=argparse.REMAINDER)
    arm.set_defaults(handler=_cmd_arm)

    inference = subparsers.add_parser(
        "inference",
        help="Run inference target inspection, benchmarking, build/runtime tuning, and Passport commands.",
        add_help=False,
    )
    inference.add_argument("--help", action="store_true", dest="inference_help")
    inference.add_argument("inference_args", nargs=argparse.REMAINDER)
    inference.set_defaults(handler=_cmd_inference)

    recommendation = subparsers.add_parser("recommendation", help="Validate and apply guarded PerfRunbench recommendations.", add_help=False)
    recommendation.add_argument("--help", action="store_true", dest="recommendation_help")
    recommendation.add_argument("recommendation_args", nargs=argparse.REMAINDER)
    recommendation.set_defaults(handler=_cmd_recommendation)

    add_system_parser(subparsers)
    add_contention_parser(subparsers)
    add_allocation_parser(subparsers)
    add_serve_parser(subparsers)
    add_platform_parser(subparsers)

    bench = subparsers.add_parser("bench", aliases=["benchmark"], help="Repeat a local command and save raw runs with timing statistics.")
    bench.add_argument("--warmup", type=int, default=1, help="Untimed warmup runs (default: 1).")
    bench.add_argument("--runs", type=int, default=5, help="Measured runs (default: 5).")
    bench.add_argument("--timeout", type=float, default=300.0, help="Per-run timeout in seconds (default: 300).")
    bench.add_argument("--output", help="JSON result path; defaults to a timestamped file in results/reports.")
    bench.add_argument("workload", nargs=argparse.REMAINDER)
    bench.set_defaults(handler=_cmd_bench)

    compare_bench = subparsers.add_parser("compare", help="Compare two saved command benchmark results.")
    compare_bench.add_argument("baseline", help="Baseline benchmark JSON.")
    compare_bench.add_argument("candidate", help="Candidate benchmark JSON.")
    compare_bench.add_argument("--json", action="store_true", help="Print machine-readable comparison.")
    compare_bench.set_defaults(handler=_cmd_compare_bench)

    payback = subparsers.add_parser("payback", help="Estimate when measured tuning time is recovered across repeated jobs.")
    payback.add_argument("--baseline-minutes", type=float, required=True, help="Complete untuned job duration.")
    payback.add_argument("--tuned-minutes", type=float, required=True, help="Complete tuned job duration.")
    payback.add_argument("--search-minutes", type=float, required=True, help="Search, warm-up, confirmation, and apply time.")
    payback.add_argument("--jobs", type=int, required=True, help="Number of comparable jobs sharing this setting.")
    payback.add_argument("--json", action="store_true", help="Print a machine-readable scenario.")
    payback.set_defaults(handler=_cmd_payback)

    run = subparsers.add_parser("run", help="Run a command with resource monitoring and optional limits.")
    _add_budget_args(run)
    run.add_argument("workload", nargs=argparse.REMAINDER)
    run.add_argument("--tune-system", choices=available_profiles(), help="Apply a runtime system tuning profile before running.")
    run.add_argument(
        "--auto-tune-system",
        action="store_true",
        help="Automatically apply the recommended runtime system tuning profile when supported.",
    )
    run.add_argument(
        "--no-restore-system-after",
        action="store_true",
        help="Keep runtime system tuning after the workload instead of restoring the before snapshot.",
    )
    run.add_argument("--system-tuning-sudo", action="store_true", help="Use sudo for runtime sysctl tuning writes.")
    run.add_argument("--workload-profile", choices=WORKLOAD_PROFILE_CHOICES, default="auto")
    run.add_argument("--tune-gpu", choices=available_nvidia_profiles(), help="Apply an NVIDIA runtime tuning profile first.")
    run.add_argument("--auto-tune-gpu", action="store_true", help="Apply the default NVIDIA performance runtime profile when nvidia-smi is available.")
    run.add_argument("--gpu-tuning-sudo", action="store_true", help="Use sudo for NVIDIA runtime tuning writes.")
    run.add_argument("--no-restore-gpu-after", action="store_true")
    run.add_argument("--runtime-profile", choices=available_runtime_profiles(), help="Apply workload runtime environment variables to the child process.")
    run.add_argument("--apply-recommendation", action="store_true", help="Apply the cached empirical tuning recommendation.")
    run.add_argument("--recommendation", default=str(LATEST_RECOMMENDATION), help="Recommendation JSON to use with --apply-recommendation.")
    run.add_argument("--config", help="Golden-path config for --best or --auto.")
    run.add_argument("--best", action="store_true", help="Apply the best eligible cached recommendation for this command.")
    run.add_argument("--auto", action="store_true", help="Reuse an eligible cached recommendation or retune according to policy.")
    run.add_argument("--preset", choices=PUBLIC_PRESETS, help="Bound auto-tuning cost; defaults to quick without --config.")
    run.add_argument("--budget-minutes", type=positive_minutes, help="Override the preset wall-clock tuning budget.")
    run.add_argument(
        "--save-config",
        nargs="?",
        const="perfrunbench.generated.json",
        help="Persist the effective auto configuration; defaults to perfrunbench.generated.json.",
    )
    run.set_defaults(handler=_cmd_run)

    add_tune_parser(subparsers)
    add_cache_parser(subparsers)

    launch_performance_parser = subparsers.add_parser(
        "launch-performance",
        help="Apply a cached performance recommendation, run the workload without resource monitoring, then restore tuning.",
    )
    _add_budget_executor_args(launch_performance_parser)
    launch_performance_parser.add_argument("--apply-recommendation", action="store_true", help="Required: apply the cached empirical performance recommendation.")
    launch_performance_parser.add_argument("--recommendation", default=str(LATEST_RECOMMENDATION), help="Recommendation JSON to use with --apply-recommendation.")
    launch_performance_parser.add_argument("--system-tuning-sudo", action="store_true")
    launch_performance_parser.add_argument("--gpu-tuning-sudo", action="store_true")
    launch_performance_parser.add_argument("--runtime-profile", choices=available_runtime_profiles(), help="Override the cached runtime profile.")
    launch_performance_parser.add_argument("workload", nargs=argparse.REMAINDER)
    launch_performance_parser.set_defaults(handler=_cmd_launch_performance)

    analyze = subparsers.add_parser("analyze", help="Analyze a run's resource guard behavior.")
    analyze.add_argument("--run-id", required=True)
    analyze.add_argument("--json", action="store_true")
    analyze.set_defaults(handler=_cmd_analyze)

    report = subparsers.add_parser("report", help="Generate a Markdown report for a run.")
    report.add_argument("--run-id", required=True)
    report.add_argument("--output")
    report.set_defaults(handler=_cmd_report)

    report_comparison = subparsers.add_parser("report-comparison", help="Generate a visual Markdown/HTML report for a comparison JSON.")
    report_comparison.add_argument("--input", default="results/reports/tuning_comparison.json")
    report_comparison.add_argument("--output")
    report_comparison.set_defaults(handler=_cmd_report_comparison)

    report_training = subparsers.add_parser(
        "report-training",
        help="Export visual evidence from a PyTorch training tuning result.",
    )
    report_training.add_argument("--input", required=True)
    report_training.add_argument("--output-dir")
    report_training.add_argument("--cloudwatch", help="Optional normalized CloudWatch metric JSON.")
    report_training.set_defaults(handler=_cmd_report_training)

    report_arm_inference = subparsers.add_parser(
        "report-arm-inference",
        help="Export visual evidence from a measured Arm inference tuning result.",
    )
    report_arm_inference.add_argument("--input", required=True)
    report_arm_inference.add_argument("--output-dir")
    report_arm_inference.set_defaults(handler=_cmd_report_arm_inference)

    report_arm_size_scaling = subparsers.add_parser(
        "report-arm-size-scaling",
        help="Export sanitized visual evidence from comparable measured Arm instance results.",
    )
    report_arm_size_scaling.add_argument(
        "--input",
        action="append",
        required=True,
        help="Measured per-instance summary JSON. Repeat once per instance.",
    )
    report_arm_size_scaling.add_argument(
        "--controller-revalidation",
        action="append",
        required=True,
        help="Controller artifact revalidation JSON paired by argument order with --input.",
    )
    report_arm_size_scaling.add_argument("--output-dir", required=True)
    report_arm_size_scaling.set_defaults(handler=_cmd_report_arm_size_scaling)

    calibrate = subparsers.add_parser("calibrate-memory", help="Measure memory budget behavior on this machine.")
    calibrate.add_argument("--budget-gb", nargs="+", type=float, required=True)
    calibrate.add_argument("--workload-memory-mb", type=int, default=1024)
    calibrate.add_argument("--duration-seconds", type=float, default=5.0)
    calibrate.add_argument("--workers", type=int, default=2)
    calibrate.add_argument("--output", default="results/reports/memory_calibration.json")
    _add_budget_executor_args(calibrate)
    calibrate.add_argument("--sample-interval-seconds", type=float, default=0.1)
    calibrate.add_argument("--hard-kill", action="store_true")
    calibrate.set_defaults(handler=_cmd_calibrate_memory)

    compare = subparsers.add_parser("compare-tuning", help="Run baseline and tuned workloads and compare metrics.")
    _add_budget_args(compare)
    compare.add_argument("--profile", choices=available_profiles(), default=None)
    compare.add_argument("--workload-profile", choices=WORKLOAD_PROFILE_CHOICES, default="auto")
    compare.add_argument("--system-tuning-sudo", action="store_true")
    compare.add_argument("--gpu-profile", choices=available_nvidia_profiles(), default=None)
    compare.add_argument("--gpu-tuning-sudo", action="store_true")
    compare.add_argument("--runtime-profile", choices=available_runtime_profiles(), default=None)
    compare.add_argument("--repeat", type=int, default=1, help="Run baseline/tuned pairs multiple times and report medians.")
    compare.add_argument("--cooldown-seconds", type=float, default=0.0, help="Sleep between runs to reduce thermal carryover.")
    compare.add_argument("--no-alternate-order", action="store_true", help="Do not alternate baseline/tuned execution order across repeats.")
    compare.add_argument("--output", default="results/reports/tuning_comparison.json")
    compare.add_argument("workload", nargs=argparse.REMAINDER)
    compare.set_defaults(handler=_cmd_compare_tuning)

    compare_profiles_parser = subparsers.add_parser("compare-profiles", help="Benchmark multiple tuning profiles and rank them against baseline.")
    _add_budget_args(compare_profiles_parser)
    compare_profiles_parser.add_argument("--profiles", nargs="+", choices=available_profiles())
    compare_profiles_parser.add_argument("--system-tuning-sudo", action="store_true")
    compare_profiles_parser.add_argument("--gpu-profile", choices=available_nvidia_profiles(), default=None)
    compare_profiles_parser.add_argument("--gpu-tuning-sudo", action="store_true")
    compare_profiles_parser.add_argument("--runtime-profile", choices=available_runtime_profiles(), default=None)
    compare_profiles_parser.add_argument("--repeat", type=int, default=3)
    compare_profiles_parser.add_argument("--cooldown-seconds", type=float, default=0.0)
    compare_profiles_parser.add_argument("--no-alternate-order", action="store_true")
    compare_profiles_parser.add_argument("--output", default="results/reports/profile_comparison_summary.json")
    compare_profiles_parser.add_argument("workload", nargs=argparse.REMAINDER)
    compare_profiles_parser.set_defaults(handler=_cmd_compare_profiles)

    compare_budgets_parser = subparsers.add_parser("compare-budgets", help="Compare the current budgeted run against an unbounded run.")
    _add_budget_args(compare_budgets_parser)
    compare_budgets_parser.add_argument("--profile", choices=available_profiles(), default=None)
    compare_budgets_parser.add_argument("--workload-profile", choices=WORKLOAD_PROFILE_CHOICES, default="auto")
    compare_budgets_parser.add_argument("--system-tuning-sudo", action="store_true")
    compare_budgets_parser.add_argument("--gpu-profile", choices=available_nvidia_profiles(), default=None)
    compare_budgets_parser.add_argument("--gpu-tuning-sudo", action="store_true")
    compare_budgets_parser.add_argument("--runtime-profile", choices=available_runtime_profiles(), default=None)
    compare_budgets_parser.add_argument("--repeat", type=int, default=3)
    compare_budgets_parser.add_argument("--cooldown-seconds", type=float, default=0.0)
    compare_budgets_parser.add_argument("--no-alternate-order", action="store_true")
    compare_budgets_parser.add_argument("--output", default="results/reports/budget_comparison.json")
    compare_budgets_parser.add_argument("workload", nargs=argparse.REMAINDER)
    compare_budgets_parser.set_defaults(handler=_cmd_compare_budgets)

    compare_runs = subparsers.add_parser("compare-runs", help="Compare two existing runs by run id.")
    compare_runs.add_argument("--baseline-run-id", required=True)
    compare_runs.add_argument("--tuned-run-id", required=True)
    compare_runs.add_argument("--profile", default="manual")
    compare_runs.add_argument("--output", default="results/reports/run_comparison.json")
    compare_runs.set_defaults(handler=_cmd_compare_runs)

    optimize = subparsers.add_parser("optimize", help="Empirically find and cache the best guard/system/runtime/GPU configuration.")
    _add_budget_args(optimize)
    optimize.add_argument("--system-tuning-sudo", action="store_true")
    optimize.add_argument("--gpu-tuning-sudo", action="store_true")
    optimize.add_argument("--repeat", type=int, default=1)
    optimize.add_argument("--warmup-runs", type=int, default=0, help="Run unbounded baseline warmup trial(s) before measurement and discard them.")
    optimize.add_argument("--cooldown-seconds", type=float, default=0.0)
    optimize.add_argument("--max-candidates", type=int)
    optimize.add_argument("--target", choices=sorted(OPTIMIZATION_TARGETS), default="auto", help="Prioritize candidate order for a CPU, memory, GPU, mixed, or auto sweep target.")
    optimize.add_argument("--no-gpu", action="store_true")
    optimize.add_argument("--output", help="Recommendation JSON path. Defaults to a target-specific path when --target is not auto.")
    optimize.add_argument("--cache", help="Recommendation cache path. Defaults to a target-specific cache when --target is not auto.")
    optimize.add_argument("workload", nargs=argparse.REMAINDER)
    optimize.set_defaults(handler=_cmd_optimize)

    optimize_performance = subparsers.add_parser(
        "optimize-performance",
        help="Find and cache the fastest unbounded performance configuration without CPU/memory guard limits.",
    )
    _add_budget_executor_args(optimize_performance)
    optimize_performance.add_argument(
        "--sample-interval-seconds",
        type=float,
        default=5.0,
        help="Low-frequency resource sampling interval. Ranking should come from workload metrics when available.",
    )
    optimize_performance.add_argument("--system-tuning-sudo", action="store_true")
    optimize_performance.add_argument("--gpu-tuning-sudo", action="store_true")
    optimize_performance.add_argument("--repeat", type=int, default=2)
    optimize_performance.add_argument("--warmup-runs", type=int, default=1)
    optimize_performance.add_argument("--cooldown-seconds", type=float, default=8.0)
    optimize_performance.add_argument(
        "--time-budget-hours",
        type=float,
        default=8.0,
        help="Maximum wall-clock hours for the sweep; completed candidates are flushed as partial results.",
    )
    optimize_performance.add_argument("--monitor-mode", choices=["minimal", "full"], default="minimal")
    optimize_performance.add_argument(
        "--no-thermal-control",
        action="store_true",
        help="Disable paired baseline controls; faster but less reliable when GPU clocks or thermals drift.",
    )
    optimize_performance.add_argument("--max-candidates", type=int)
    optimize_performance.add_argument("--target", choices=sorted(OPTIMIZATION_TARGETS), default="auto", help="Prioritize candidate order for a CPU, memory, GPU, mixed, or auto performance target.")
    optimize_performance.add_argument("--no-gpu", action="store_true")
    optimize_performance.add_argument("--output", help="Recommendation JSON path. Defaults to a target-specific path when --target is not auto.")
    optimize_performance.add_argument("--cache", help="Recommendation cache path. Defaults to a target-specific cache when --target is not auto.")
    optimize_performance.add_argument("workload", nargs=argparse.REMAINDER)
    optimize_performance.set_defaults(handler=_cmd_optimize_performance)

    demo = subparsers.add_parser("demo", help="Run built-in repo demo workflows against the dummy workload.")
    _add_budget_args(demo)
    demo.add_argument(
        "--scenario",
        choices=["run", "tune-batch", "compare-tuning", "all"],
        default="run",
    )
    demo.add_argument("--workload-profile", choices=WORKLOAD_PROFILE_CHOICES, default="auto")
    demo.add_argument("--system-tuning-sudo", action="store_true")
    demo.add_argument("--batch-values", nargs="+", type=int, default=[128, 64, 32])
    demo.add_argument("--output-dir", default="results/reports")
    demo.set_defaults(handler=_cmd_demo)

    tune_system = subparsers.add_parser("tune-system", help="Recommend or apply reversible runtime system tuning.")
    tune_system.add_argument("--profile", default=None, choices=available_profiles())
    tune_system.add_argument("--recommend-all", action="store_true", help="Print recommendations for every profile supported on this platform.")
    tune_system.add_argument("--apply", action="store_true")
    tune_system.add_argument("--sudo", action="store_true")
    tune_system.add_argument("--confirm-advanced-tuning", action="store_true")
    tune_system.set_defaults(handler=_cmd_tune_system)

    tune_gpu = subparsers.add_parser("tune-gpu", help="Recommend or apply reversible NVIDIA runtime tuning.")
    tune_gpu.add_argument("--profile", default="nvidia-throughput", choices=available_nvidia_profiles())
    tune_gpu.add_argument("--apply", action="store_true")
    tune_gpu.add_argument("--sudo", action="store_true")
    tune_gpu.set_defaults(handler=_cmd_tune_gpu)

    tune_runtime = subparsers.add_parser("tune-runtime", help="Recommend workload runtime environment variable tuning.")
    tune_runtime.add_argument("--profile", default="runtime-pytorch-max-performance", choices=available_runtime_profiles())
    tune_runtime.set_defaults(handler=_cmd_tune_runtime)

    tune_batch = subparsers.add_parser("tune-batch", help="Tune a numeric batch-size style config key.")
    tune_batch.add_argument("--file", required=True)
    tune_batch.add_argument("--key", default=None, help="Numeric config key to tune, for example batch_size or num_workers.")
    tune_batch.add_argument("--batch-size-key", default=None, help="Backward-compatible alias for --key.")
    tune_batch.add_argument("--values", nargs="+", type=int, required=True)
    tune_batch.add_argument("--output", default="results/reports/training_tuning_summary.json")
    _add_budget_args(tune_batch)
    tune_batch.add_argument("workload", nargs=argparse.REMAINDER)
    tune_batch.set_defaults(handler=_cmd_tune_batch)

    tune_training = subparsers.add_parser("tune-training", help="Tune multiple numeric training knobs sequentially.")
    tune_training.add_argument("--file", required=True)
    tune_training.add_argument("--knob", action="append", required=True, help="Key and candidate values, for example batch_size=128,64,32")
    tune_training.add_argument("--objective", choices=["throughput", "duration", "memory"], default="throughput")
    tune_training.add_argument("--min-final-accuracy", type=float, default=None)
    tune_training.add_argument("--output", default="results/reports/training_plan_summary.json")
    _add_budget_args(tune_training)
    tune_training.add_argument("workload", nargs=argparse.REMAINDER)
    tune_training.set_defaults(handler=_cmd_tune_training)

    list_parser = subparsers.add_parser("list-runs", help="List PerfRunbench runs.")
    list_parser.set_defaults(handler=_cmd_list_runs)

    restore = subparsers.add_parser("restore", help="Restore files and runtime system settings changed by a run.")
    restore.add_argument("--run-id")
    restore.add_argument("--latest", action="store_true", help="Restore the most recent run with recorded changes.")
    restore.add_argument("--active", action="store_true", help="Restore the currently active tuning state recorded before a run.")
    restore.add_argument("--sudo", action="store_true")
    restore.add_argument("--gpu-sudo", action="store_true")
    restore.set_defaults(handler=_cmd_restore)
    return parser


def _add_budget_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--memory-budget-gb", type=float)
    parser.add_argument("--reserve-memory-gb", type=float, default=0.0)
    parser.add_argument("--reserve-cores", type=int, default=0)
    parser.add_argument("--cpu-quota-percent", type=float)
    parser.add_argument("--sample-interval-seconds", type=float, default=0.5)
    parser.add_argument("--hard-kill", action="store_true")
    _add_budget_executor_args(parser)


def _add_budget_executor_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--executor", choices=["auto", "local", "systemd", "docker"], default="local")
    parser.add_argument("--sudo", action="store_true", help="Use sudo for privileged executor operations.")
    parser.add_argument(
        "--allow-sudo-auto",
        action="store_true",
        help="Allow --executor auto to use sudo when capability detection says systemd requires it.",
    )
    parser.add_argument(
        "--docker-image",
        default="python:3.12-slim",
        help="Docker image to use when --executor docker is selected.",
    )
    parser.add_argument("--confirm-advanced-tuning", action="store_true", help="Required when using advanced NUMA bindings, aggressive runtime profiles, or extra child env overrides.")
    parser.add_argument("--numa-node", type=int, help="Bind both CPU and memory allocation to a NUMA node with numactl.")
    parser.add_argument("--numa-cpu-nodes", help="numactl CPU node selection string, for example 0 or 0-1.")
    parser.add_argument("--numa-memory-nodes", help="numactl memory node selection string, for example 0 or 0-1.")
    parser.add_argument("--extra-env", action="append", default=[], help="Extra child environment override in KEY=VALUE form. Repeat for multiple values.")


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = collect_hardware_info()
    print(json.dumps(info, indent=2, sort_keys=True))
    if not args.no_write:
        path = write_hardware_info(args.output, info)
        print(f"Wrote system info to {path}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    if args.adapter in {"llama-bench", "llama-server"}:
        try:
            result = create_arm_tune_starter_bundle(
                args.output or ".autotuneai/perfrunbench-project",
                target_type=args.target or "ssh",
                workload=args.adapter,
                preset_name=args.preset,
                overwrite=bool(args.overwrite),
            )
        except ArmTuneError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            json.dumps(result, indent=2, sort_keys=True)
            if args.json
            else format_arm_tune_starter_result(result, guide_command="perfrunbench guide")
        )
        return 0
    if args.target is not None:
        raise SystemExit("--target is available only for llama-bench and llama-server adapters")
    try:
        path = write_init_config(args.output or "perfrunbench.yaml", adapter=args.adapter, force=bool(args.overwrite))
    except TrainingConfigError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Created {path}")
    print("")
    print("Check readiness:")
    print(f"  perfrunbench doctor --config {path} -- python train.py")
    print("")
    print("Run automatically:")
    print(f"  perfrunbench run --auto --config {path} -- python train.py")
    return 0


def _cmd_guide(args: argparse.Namespace) -> int:
    if args.project:
        status = arm_tune_guided_project_status(args.project, command_prefix="perfrunbench inference")
        print(json.dumps(status, indent=2, sort_keys=True) if args.json else format_arm_tune_guided_status(status))
        return 0 if status["readiness"] in {"needs_configuration", "ready_for_doctor"} else 1
    payload = _controller_guide_payload()
    print(json.dumps(payload, indent=2, sort_keys=True) if args.json else _format_controller_guide(payload))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    payload = arm_tune_concept_payload(args.term)
    print(json.dumps(payload, indent=2, sort_keys=True) if args.json else format_arm_tune_concepts(payload))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    if args.target_config or args.project:
        if args.config or args.workload or args.debug:
            raise SystemExit("target doctor cannot be combined with command workload --config, --debug, or -- <command>")
        if args.summary and args.json:
            raise SystemExit("choose either --summary or --json")
        target_config = Path(args.target_config) if args.target_config else Path(args.project) / "target.json"
        arm_args = ["doctor", "--target-config", str(target_config)]
        if args.require_production:
            arm_args.append("--require-production")
        if args.summary:
            arm_args.append("--summary")
        return _run_arm_cli(arm_args)
    if not args.config:
        raise SystemExit(
            "doctor requires --config for a command workload, or --target-config/--project for inference target validation"
        )
    if args.require_production or args.summary:
        raise SystemExit("--require-production and --summary apply only to inference target validation")
    command = _command_after_separator(args.workload, "Usage: perfrunbench doctor --config <config> -- <command>")
    result = run_doctor(args.config, command, debug=bool(args.debug))
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_doctor_result(result))
    return 0 if result.get("ready") else 1


def _cmd_executors(args: argparse.Namespace) -> int:
    capabilities = collect_executor_capabilities(
        probe_docker=args.probe_docker,
        probe_systemd=args.probe_systemd,
        check_sudo_cache=args.check_sudo_cache,
    )
    print(json.dumps(capabilities, indent=2, sort_keys=True))
    return 0


def _cmd_arm(args: argparse.Namespace) -> int:
    arm_args = list(args.arm_args)
    if getattr(args, "arm_help", False):
        arm_args.insert(0, "--help")
    return _run_arm_cli(arm_args)


def _cmd_inference(args: argparse.Namespace) -> int:
    inference_args = list(args.inference_args)
    if getattr(args, "inference_help", False):
        inference_args.insert(0, "--help")
    return _run_arm_cli(inference_args, prog="perfrunbench inference")


def _run_arm_cli(arm_args: list[str], *, prog: str = "perfrunbench arm") -> int:
    from perfrunbench.arm_tune.cli import main as arm_main

    try:
        return arm_main(arm_args, prog=prog)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0


def _controller_guide_payload() -> dict[str, object]:
    system = platform.system() or "unknown"
    machine = platform.machine() or "unknown"
    normalized_machine = machine.lower().replace("-", "_")
    local_arm_target_ready = system.lower() == "linux" and normalized_machine in {"aarch64", "arm64"}
    return {
        "schema_version": "1.0",
        "kind": "perfrunbench_guided_start",
        "controller": {"system": system, "machine": machine, "ready": True},
        "local_command_workloads_supported": True,
        "local_arm_target_ready": local_arm_target_ready,
        "workflows": [
            {
                "name": "measure-command",
                "command": "perfrunbench bench --warmup 1 --runs 5 -- <command>",
                "description": "Measure a local command repeatedly and save raw runs.",
            },
            {
                "name": "any-command",
                "command": "perfrunbench run --auto --preset quick -- <command>",
                "description": "Benchmark and tune a local command on the current platform.",
            },
            {
                "name": "llama-inference",
                "command": "perfrunbench init --adapter llama-bench --target ssh --preset quick",
                "description": "Create an inference project; measured Arm claims require a Linux Arm64 target.",
            },
            {
                "name": "pytorch-training",
                "command": "perfrunbench init --adapter pytorch-training",
                "description": "Create a bounded PyTorch training adapter configuration.",
            },
        ],
        "notes": [
            "Choose a workload adapter, not a CPU architecture.",
            "An x86 controller can run local workloads and control a remote Arm target.",
            "ArmTune activates for Arm target inspection and architecture-aware inference tuning.",
        ],
    }


def _format_controller_guide(payload: dict[str, object]) -> str:
    controller = payload["controller"]
    assert isinstance(controller, dict)
    arm_status = "ready" if payload["local_arm_target_ready"] else "remote Linux Arm64 target required for measured Arm evidence"
    lines = [
        "PerfRunbench guided start",
        f"controller: {controller['system']} {controller['machine']} (ready)",
        "local_command_workloads: supported",
        f"armtune_local_target: {arm_status}",
        "",
        "Choose the workload, not the CPU architecture:",
    ]
    for workflow in payload["workflows"]:
        assert isinstance(workflow, dict)
        lines.append(f"  {workflow['name']}: {workflow['command']}")
        lines.append(f"    {workflow['description']}")
    lines.extend(["", "ArmTune is the Arm architecture-aware inference subsystem inside PerfRunbench."])
    return "\n".join(lines)


def _cmd_recommendation(args: argparse.Namespace) -> int:
    from perfrunbench.recommendation.cli import main as recommendation_main

    recommendation_args = list(args.recommendation_args)
    if getattr(args, "recommendation_help", False):
        recommendation_args.insert(0, "--help")
    try:
        return recommendation_main(recommendation_args)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench bench [--warmup N] [--runs N] -- <command>")
    try:
        code, _ = benchmark_command(
            command,
            warmup=args.warmup,
            runs=args.runs,
            timeout_seconds=args.timeout,
            output=args.output,
        )
        return code
    except (ValueError, FileExistsError, OSError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2


def _cmd_compare_bench(args: argparse.Namespace) -> int:
    try:
        result = compare_benchmarks(args.baseline, args.candidate)
    except (ValueError, OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"Comparison error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Baseline median: {result['baseline_median_seconds']:.6f} s")
        print(f"Candidate median: {result['candidate_median_seconds']:.6f} s")
        print(f"Speedup: {result['speedup']:.3f}x  Time change: {result['time_change_percent']:+.2f}%")
        if not result["same_platform"]:
            print("Different platforms: treat this comparison as descriptive.")
    return 0


def _cmd_payback(args: argparse.Namespace) -> int:
    try:
        result = estimate_payback(
            baseline_minutes=args.baseline_minutes,
            tuned_minutes=args.tuned_minutes,
            search_minutes=args.search_minutes,
            jobs=args.jobs,
        )
    except ValueError as exc:
        print(f"Payback input error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Untuned total: {result['baseline_total_minutes']:.2f} min")
        print(f"Search + tuned jobs: {result['tune_then_reuse_total_minutes']:.2f} min")
        print(f"Net time saved: {result['net_minutes_saved']:+.2f} min")
        count = result["first_job_count_with_net_saving"]
        print(f"First job count with net saving: {count if count is not None else 'never at these job times'}")
        print("Scenario only: use complete-job times and verify the setting still applies.")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if getattr(args, "best", False) and getattr(args, "auto", False):
        raise SystemExit("--best and --auto cannot be used together")
    if getattr(args, "best", False) and any(
        value is not None
        for value in (getattr(args, "preset", None), getattr(args, "budget_minutes", None), getattr(args, "save_config", None))
    ):
        raise SystemExit("--preset, --budget-minutes, and --save-config are only supported with --auto")
    if not getattr(args, "auto", False) and not getattr(args, "best", False) and any(
        value is not None
        for value in (getattr(args, "preset", None), getattr(args, "budget_minutes", None), getattr(args, "save_config", None))
    ):
        raise SystemExit("--preset, --budget-minutes, and --save-config require --auto")
    if getattr(args, "best", False) or getattr(args, "auto", False):
        if getattr(args, "best", False) and not getattr(args, "config", None):
            raise SystemExit("--config is required with --best")
        if getattr(args, "apply_recommendation", False):
            raise SystemExit("--apply-recommendation cannot be combined with --best or --auto")
        if getattr(args, "best", False):
            return run_best_from_args(args.config, args.workload)
        return run_auto_from_args(
            args.config,
            args.workload,
            preset=args.preset,
            budget_minutes=args.budget_minutes,
            save_config=args.save_config,
        )
    command = _command_after_separator(args.workload, "Usage: perfrunbench run [budget args] -- <command>")
    budget = _budget_from_args(args)
    recommendation = _resolve_cached_recommendation(args)
    if recommendation is not None:
        budget = budget_from_recommendation(recommendation, budget)
        tune_system_profile = recommendation.get("system_profile")
        tune_gpu_profile = recommendation.get("gpu_profile")
        runtime_env_profile = recommendation.get("runtime_profile")
        print(
            "Applying cached recommendation: "
            f"label={recommendation.get('label')} "
            f"guard={recommendation.get('guard_mode')} "
            f"system={tune_system_profile} "
            f"runtime={runtime_env_profile} "
            f"gpu={tune_gpu_profile}"
        )
    else:
        tune_system_profile = _resolve_system_tuning_profile(args)
        tune_gpu_profile = _resolve_gpu_tuning_profile(args)
        runtime_env_profile = args.runtime_profile
    advanced_options = _advanced_options_from_args(args)
    _require_advanced_confirmation(
        args,
        tune_system_profile=tune_system_profile,
        runtime_env_profile=runtime_env_profile,
        advanced_options=advanced_options,
    )
    try:
        return_code, run_dir = run_with_budget(
            command,
            budget,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            tune_system_profile=tune_system_profile,
            restore_system_after=not args.no_restore_system_after,
            system_tuning_sudo=args.system_tuning_sudo,
            docker_image=args.docker_image,
            tune_gpu_profile=tune_gpu_profile,
            restore_gpu_after=not args.no_restore_gpu_after,
            gpu_tuning_sudo=args.gpu_tuning_sudo,
            runtime_env_profile=runtime_env_profile,
            advanced_options=advanced_options,
        )
    except (RuntimeError, AdvancedTuningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Run directory: {run_dir}")
    html_path = _auto_run_report_html(run_dir)
    print(f"HTML report: {html_path}")
    return return_code


def _cmd_analyze(args: argparse.Namespace) -> int:
    analysis = analyze_run(args.run_id)
    if args.json:
        print(json.dumps(analysis, indent=2, sort_keys=True))
    else:
        print(format_analysis(analysis))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        report_path = generate_run_report(args.run_id, args.output)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Wrote run report to {report_path}")
    return 0


def _cmd_report_comparison(args: argparse.Namespace) -> int:
    report_path = generate_comparison_report(args.input, args.output)
    print(f"Wrote tuning comparison report to {report_path}")
    return 0


def _cmd_report_training(args: argparse.Namespace) -> int:
    try:
        outputs = generate_training_tuning_report(
            args.input,
            args.output_dir,
            cloudwatch_path=args.cloudwatch,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


def _cmd_report_arm_inference(args: argparse.Namespace) -> int:
    try:
        outputs = generate_arm_inference_report(
            args.input,
            args.output_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


def _cmd_report_arm_size_scaling(args: argparse.Namespace) -> int:
    try:
        outputs = generate_arm_size_scaling_report(
            args.input,
            args.controller_revalidation,
            args.output_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(outputs, indent=2, sort_keys=True))
    return 0


def _cmd_calibrate_memory(args: argparse.Namespace) -> int:
    try:
        result = calibrate_memory(
            args.budget_gb,
            workload_memory_mb=args.workload_memory_mb,
            duration_seconds=args.duration_seconds,
            workers=args.workers,
            output=args.output,
            executor=args.executor,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            docker_image=args.docker_image,
        )
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote memory calibration to {args.output}")
    return 0


def _cmd_compare_tuning(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench compare-tuning [budget args] -- <command>")
    budget = _budget_from_args(args)
    profile = args.profile or select_system_profile(budget, workload_profile=args.workload_profile).profile
    advanced_options = _advanced_options_from_args(args)
    _require_advanced_confirmation(
        args,
        tune_system_profile=profile,
        runtime_env_profile=args.runtime_profile,
        advanced_options=advanced_options,
    )
    try:
        result = compare_tuning(
            command,
            budget,
            tuned_profile=profile,
            output=args.output,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            system_tuning_sudo=args.system_tuning_sudo,
            tuned_gpu_profile=args.gpu_profile,
            gpu_tuning_sudo=args.gpu_tuning_sudo,
            tuned_runtime_env_profile=args.runtime_profile,
            docker_image=args.docker_image,
            repeat=args.repeat,
            alternate_order=not args.no_alternate_order,
            cooldown_seconds=args.cooldown_seconds,
            advanced_options=advanced_options,
        )
    except (RuntimeError, AdvancedTuningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote tuning comparison to {args.output}")
    html_path = _auto_comparison_report_html(args.output)
    print(f"HTML report: {html_path}")
    return 0


def _cmd_compare_profiles(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench compare-profiles [budget args] -- <command>")
    budget = _budget_from_args(args)
    advanced_options = _advanced_options_from_args(args)
    _require_advanced_confirmation(
        args,
        runtime_env_profile=args.runtime_profile,
        advanced_options=advanced_options,
    )
    try:
        result = compare_profiles(
            command,
            budget,
            profiles=args.profiles,
            output=args.output,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            system_tuning_sudo=args.system_tuning_sudo,
            tuned_gpu_profile=args.gpu_profile,
            gpu_tuning_sudo=args.gpu_tuning_sudo,
            tuned_runtime_env_profile=args.runtime_profile,
            docker_image=args.docker_image,
            repeat=args.repeat,
            alternate_order=not args.no_alternate_order,
            cooldown_seconds=args.cooldown_seconds,
            advanced_options=advanced_options,
        )
    except (RuntimeError, AdvancedTuningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote profile comparison summary to {args.output}")
    html_paths = _auto_profile_comparison_reports(result, args.output)
    print(f"HTML summary: {html_paths['summary']}")
    return 0


def _cmd_compare_budgets(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench compare-budgets [budget args] -- <command>")
    budget = _budget_from_args(args)
    profile = args.profile
    if profile is None and args.workload_profile != "auto":
        profile = select_system_profile(budget, workload_profile=args.workload_profile).profile
    advanced_options = _advanced_options_from_args(args)
    _require_advanced_confirmation(
        args,
        tune_system_profile=profile,
        runtime_env_profile=args.runtime_profile,
        advanced_options=advanced_options,
    )
    try:
        result = compare_budget_modes(
            command,
            budget,
            tuned_profile=profile,
            output=args.output,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            system_tuning_sudo=args.system_tuning_sudo,
            tuned_gpu_profile=args.gpu_profile,
            gpu_tuning_sudo=args.gpu_tuning_sudo,
            tuned_runtime_env_profile=args.runtime_profile,
            docker_image=args.docker_image,
            repeat=args.repeat,
            alternate_order=not args.no_alternate_order,
            cooldown_seconds=args.cooldown_seconds,
            advanced_options=advanced_options,
        )
    except (RuntimeError, AdvancedTuningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote budget comparison to {args.output}")
    html_path = _auto_comparison_report_html(args.output)
    print(f"HTML report: {html_path}")
    return 0


def _cmd_compare_runs(args: argparse.Namespace) -> int:
    from perfrunbench.resource.comparison_runner import build_comparison_result

    result = build_comparison_result(
        args.baseline_run_id,
        args.tuned_run_id,
        tuned_profile=args.profile,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote run comparison to {args.output}")
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench optimize [budget args] -- <command>")
    output_path, cache_path = _recommendation_paths(
        args,
        default_output="results/reports/auto_recommendation.json",
        cache_kind="guarded",
    )
    advanced_options = _advanced_options_from_args(args)
    _require_advanced_confirmation(args, advanced_options=advanced_options)
    try:
        result = optimize_recommendation(
            command,
            _budget_from_args(args),
            output=output_path,
            cache_path=cache_path,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            system_tuning_sudo=args.system_tuning_sudo,
            gpu_tuning_sudo=args.gpu_tuning_sudo,
            docker_image=args.docker_image,
            repeat=args.repeat,
            warmup_runs=args.warmup_runs,
            cooldown_seconds=args.cooldown_seconds,
            include_gpu=not args.no_gpu,
            max_candidates=args.max_candidates,
            optimization_mode="guarded",
            optimization_target=args.target,
            monitor_mode="full",
            time_budget_hours=None,
            advanced_options=advanced_options,
        )
    except (RuntimeError, AdvancedTuningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote auto recommendation to {output_path}")
    print(f"Cached recommendation at {cache_path}")
    html_path = _auto_comparison_report_html(output_path)
    print(f"HTML report: {html_path}")
    if result.get("recommendation"):
        print(f"Best recommendation: {result['recommendation'].get('label')}")
    return 0


def _cmd_optimize_performance(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench optimize-performance [executor args] -- <command>")
    output_path, cache_path = _recommendation_paths(
        args,
        default_output="results/reports/performance_recommendation.json",
        cache_kind="performance",
    )
    advanced_options = _advanced_options_from_args(args)
    _require_advanced_confirmation(args, advanced_options=advanced_options)
    try:
        result = optimize_recommendation(
            command,
            ResourceBudget(enforce=False),
            output=output_path,
            cache_path=cache_path,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=False,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            system_tuning_sudo=args.system_tuning_sudo,
            gpu_tuning_sudo=args.gpu_tuning_sudo,
            docker_image=args.docker_image,
            repeat=args.repeat,
            warmup_runs=args.warmup_runs,
            cooldown_seconds=args.cooldown_seconds,
            include_gpu=not args.no_gpu,
            max_candidates=args.max_candidates,
            optimization_mode="performance",
            optimization_target=args.target,
            monitor_mode=args.monitor_mode,
            time_budget_hours=args.time_budget_hours,
            thermal_control=not args.no_thermal_control,
            advanced_options=advanced_options,
        )
    except (RuntimeError, AdvancedTuningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote performance recommendation to {output_path}")
    print(f"Cached recommendation at {cache_path}")
    html_path = _auto_comparison_report_html(output_path)
    print(f"HTML report: {html_path}")
    if result.get("recommendation"):
        print(f"Best performance recommendation: {result['recommendation'].get('label')}")
    return 0


def _cmd_launch_performance(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench launch-performance --apply-recommendation -- <command>")
    if not args.apply_recommendation:
        raise SystemExit("launch-performance requires --apply-recommendation")
    recommendation = _resolve_cached_recommendation(args)
    tune_system_profile = recommendation.get("system_profile")
    tune_gpu_profile = recommendation.get("gpu_profile")
    runtime_env_profile = args.runtime_profile or recommendation.get("runtime_profile")
    advanced_options = _advanced_options_from_args(args)
    _require_advanced_confirmation(
        args,
        tune_system_profile=str(tune_system_profile) if tune_system_profile is not None else None,
        runtime_env_profile=str(runtime_env_profile) if runtime_env_profile is not None else None,
        advanced_options=advanced_options,
    )
    print(
        "Launching performance workload without resource monitoring: "
        f"label={recommendation.get('label')} "
        f"system={tune_system_profile} "
        f"runtime={runtime_env_profile} "
        f"gpu={tune_gpu_profile}"
    )
    try:
        return_code, run_dir = launch_performance(
            command,
            ResourceBudget(enforce=False),
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            tune_system_profile=tune_system_profile,
            restore_system_after=True,
            system_tuning_sudo=args.system_tuning_sudo,
            docker_image=args.docker_image,
            tune_gpu_profile=tune_gpu_profile,
            restore_gpu_after=True,
            gpu_tuning_sudo=args.gpu_tuning_sudo,
            runtime_env_profile=runtime_env_profile,
            advanced_options=advanced_options,
        )
    except (RuntimeError, AdvancedTuningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Run directory: {run_dir}")
    html_path = _auto_run_report_html(run_dir)
    print(f"HTML report: {html_path}")
    return return_code


def _cmd_demo(args: argparse.Namespace) -> int:
    budget = _budget_from_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = ["run", "tune-batch", "compare-tuning"] if args.scenario == "all" else [args.scenario]
    results: dict[str, object] = {}

    if "run" in scenarios:
        try:
            return_code, run_dir = run_with_budget(
                DEMO_WORKLOAD,
                budget,
                sample_interval_seconds=args.sample_interval_seconds,
                hard_kill=args.hard_kill,
                executor=args.executor,
                use_sudo=args.sudo,
                allow_sudo_auto=args.allow_sudo_auto,
                docker_image=args.docker_image,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        results["run"] = {"return_code": return_code, "run_dir": str(run_dir)}
        results["run"]["html_report"] = str(_auto_run_report_html(run_dir))

    if "tune-batch" in scenarios:
        try:
            summary = tune_batch_size(
                DEMO_CONFIG,
                "batch_size",
                args.batch_values,
                DEMO_WORKLOAD,
                budget,
                output_dir / "demo_tune_batch_summary.json",
                sample_interval_seconds=args.sample_interval_seconds,
                hard_kill=args.hard_kill,
                executor=args.executor,
                use_sudo=args.sudo,
                allow_sudo_auto=args.allow_sudo_auto,
                docker_image=args.docker_image,
            )
        except (BatchSizeTuningError, RuntimeError) as exc:
            raise SystemExit(str(exc)) from exc
        results["tune_batch"] = {
            "recommended_value": summary.get("recommended_value"),
            "output": str(output_dir / "demo_tune_batch_summary.json"),
        }

    if "compare-tuning" in scenarios:
        profile = select_system_profile(budget, workload_profile=args.workload_profile).profile
        try:
            comparison = compare_tuning(
                DEMO_WORKLOAD,
                budget,
                tuned_profile=profile,
                output=output_dir / "demo_tuning_comparison.json",
                sample_interval_seconds=args.sample_interval_seconds,
                hard_kill=args.hard_kill,
                executor=args.executor,
                use_sudo=args.sudo,
                allow_sudo_auto=args.allow_sudo_auto,
                system_tuning_sudo=args.system_tuning_sudo,
                docker_image=args.docker_image,
            )
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        results["compare_tuning"] = {
            "tuned_profile": comparison.get("tuned_profile"),
            "output": str(output_dir / "demo_tuning_comparison.json"),
        }
        results["compare_tuning"]["html_report"] = str(_auto_comparison_report_html(output_dir / "demo_tuning_comparison.json"))

    print(json.dumps({"kind": "demo", "scenario": args.scenario, "results": results}, indent=2, sort_keys=True))
    return 0


def _cmd_tune_system(args: argparse.Namespace) -> int:
    profile = args.profile or select_system_profile(ResourceBudget()).profile
    try:
        _require_advanced_confirmation(args, tune_system_profile=profile)
        if args.recommend_all:
            recommendations = [
                item
                for item in (recommend_system_tuning(candidate) for candidate in available_profiles())
                if item.get("supported")
            ]
            print(json.dumps({"profiles": recommendations}, indent=2, sort_keys=True))
            return 0
        if not args.apply:
            print(json.dumps(recommend_system_tuning(profile), indent=2, sort_keys=True))
            return 0
        run_dir, result = apply_system_tuning(profile, use_sudo=args.sudo)
    except SystemTuningError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Run directory: {run_dir}")
    print(f"Before snapshot: {run_dir / 'system_tuning_before.json'}")
    print(f"After snapshot: {run_dir / 'system_tuning_after.json'}")
    print(f"Diff: {run_dir / 'system_tuning_diff.json'}")
    return 0


def _cmd_tune_gpu(args: argparse.Namespace) -> int:
    try:
        if not args.apply:
            print(json.dumps(recommend_nvidia_tuning(args.profile), indent=2, sort_keys=True))
            return 0
        run_dir, result = apply_nvidia_tuning(args.profile, use_sudo=args.sudo)
    except NvidiaTuningError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Run directory: {run_dir}")
    print(f"Before snapshot: {run_dir / 'gpu_tuning_before.json'}")
    print(f"After snapshot: {run_dir / 'gpu_tuning_after.json'}")
    print(f"Diff: {run_dir / 'gpu_tuning_diff.json'}")
    return 0


def _cmd_tune_runtime(args: argparse.Namespace) -> int:
    print(json.dumps(recommend_runtime_env(args.profile, ResourceBudget()), indent=2, sort_keys=True))
    return 0


def _cmd_tune_batch(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench tune-batch --file CONFIG --values ... -- <command>")
    key = args.key or args.batch_size_key or "batch_size"
    try:
        result = tune_batch_size(
            args.file,
            key,
            args.values,
            command,
            _budget_from_args(args),
            args.output,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            docker_image=args.docker_image,
        )
    except (BatchSizeTuningError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2))
    print(f"Wrote training tuning summary to {args.output}")
    return 0


def _cmd_tune_training(args: argparse.Namespace) -> int:
    command = _command_after_separator(args.workload, "Usage: perfrunbench tune-training --file CONFIG --knob key=v1,v2 -- <command>")
    try:
        result = tune_training_knobs(
            args.file,
            parse_knob_specs(args.knob),
            command,
            _budget_from_args(args),
            args.output,
            objective=args.objective,
            min_final_accuracy=args.min_final_accuracy,
            sample_interval_seconds=args.sample_interval_seconds,
            hard_kill=args.hard_kill,
            executor=args.executor,
            use_sudo=args.sudo,
            allow_sudo_auto=args.allow_sudo_auto,
            docker_image=args.docker_image,
        )
    except (BatchSizeTuningError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2))
    print(f"Wrote training plan summary to {args.output}")
    return 0


def _cmd_list_runs(args: argparse.Namespace) -> int:
    runs = list_runs()
    if not runs:
        print("No PerfRunbench runs found.")
        return 0
    for run in runs:
        print(
            f"{run['run_id']}  status={run.get('status')}  "
            f"return_code={run.get('return_code')}  command={' '.join(run.get('command', []))}"
        )
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    run_id = _resolve_restore_run_id(args)
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists():
        raise SystemExit(f"Run not found: {run_dir}")
    manifest = load_manifest(run_dir)
    restored_any = False
    changed_files = manifest.get("changed_files", [])
    if changed_files:
        try:
            restored = restore_changed_files(run_dir)
        except SourceTuningError as exc:
            raise SystemExit(str(exc)) from exc
        for path in restored:
            print(f"Restored {path}")
        restored_any = True
    for item in restore_system_tuning(run_dir, use_sudo=args.sudo):
        if item["return_code"] == 0:
            print(f"Restored system setting {item['key']}={item['restored_value']}")
        else:
            print(f"Failed to restore system setting {item['key']}: {item['error']}")
        restored_any = True
    for item in restore_nvidia_tuning(run_dir, use_sudo=args.gpu_sudo):
        if item["return_code"] == 0:
            print(f"Restored NVIDIA setting with command: {' '.join(item['command'])}")
        else:
            print(f"Failed to restore NVIDIA setting: {item['error']}")
        restored_any = True
    active_state = load_active_tuning_state()
    if active_state and active_state.get("run_id") == run_id:
        clear_active_tuning_state()
        print(f"Cleared active tuning state: {ACTIVE_TUNING_STATE}")
    if not restored_any:
        print(f"Run {run_id} has no changed files or system settings to restore.")
    return 0


def _resolve_restore_run_id(args: argparse.Namespace) -> str:
    if args.active:
        active_state = load_active_tuning_state()
        if not active_state:
            raise SystemExit("No active tuning state was found.")
        return str(active_state["run_id"])
    if args.latest:
        runs = list_runs()
        if not runs:
            raise SystemExit("No PerfRunbench runs found.")
        return str(runs[0]["run_id"])
    if not args.run_id:
        raise SystemExit("Usage: perfrunbench restore --run-id <run_id> [--sudo], perfrunbench restore --latest [--sudo], or perfrunbench restore --active [--sudo]")
    return args.run_id


def _budget_from_args(args: argparse.Namespace) -> ResourceBudget:
    return ResourceBudget(
        memory_budget_gb=args.memory_budget_gb,
        reserve_memory_gb=args.reserve_memory_gb,
        reserve_cores=args.reserve_cores,
        cpu_quota_percent=args.cpu_quota_percent,
        enforce=True,
    )


def _recommendation_paths(args: argparse.Namespace, *, default_output: str, cache_kind: str) -> tuple[str, str]:
    output = args.output or _targeted_report_path(default_output, args.target)
    cache = args.cache or _targeted_cache_path(cache_kind, args.target)
    return output, cache


def _targeted_report_path(default_output: str, target: str) -> str:
    if target == "auto":
        return default_output
    path = Path(default_output)
    return str(path.with_name(f"{path.stem}_{target}{path.suffix}"))


def _targeted_cache_path(cache_kind: str, target: str) -> str:
    if target == "auto":
        return str(LATEST_RECOMMENDATION)
    return str(LATEST_RECOMMENDATION.with_name(f"latest_{cache_kind}_{target}.json"))


def _resolve_system_tuning_profile(args: argparse.Namespace) -> str | None:
    if args.tune_system and args.auto_tune_system:
        raise SystemExit("--tune-system and --auto-tune-system cannot be used together")
    if args.tune_system:
        return args.tune_system
    if not args.auto_tune_system:
        return None
    return select_system_profile(_budget_from_args(args), workload_profile=args.workload_profile).profile


def _resolve_gpu_tuning_profile(args: argparse.Namespace) -> str | None:
    if args.tune_gpu and args.auto_tune_gpu:
        raise SystemExit("--tune-gpu and --auto-tune-gpu cannot be used together")
    if args.tune_gpu:
        return args.tune_gpu
    if args.auto_tune_gpu:
        profile = "nvidia-guard" if _budget_from_args(args).enabled else "nvidia-performance"
        if not recommend_nvidia_tuning(profile).get("supported"):
            return None
        return profile
    return None


def _resolve_cached_recommendation(args: argparse.Namespace) -> dict[str, object] | None:
    if not getattr(args, "apply_recommendation", False):
        return None
    try:
        payload = load_recommendation(args.recommendation)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    recommendation = payload.get("recommendation")
    if not isinstance(recommendation, dict):
        raise SystemExit(f"recommendation cache has no recommendation: {args.recommendation}")
    return recommendation


def _advanced_options_from_args(args: argparse.Namespace) -> AdvancedRunOptions:
    try:
        extra_env = parse_extra_env(getattr(args, "extra_env", []))
    except AdvancedTuningError as exc:
        raise SystemExit(str(exc)) from exc
    return AdvancedRunOptions(
        numa_node=getattr(args, "numa_node", None),
        numa_cpu_nodes=getattr(args, "numa_cpu_nodes", None),
        numa_memory_nodes=getattr(args, "numa_memory_nodes", None),
        extra_env=extra_env,
    )


def _require_advanced_confirmation(
    args: argparse.Namespace,
    *,
    tune_system_profile: str | None = None,
    runtime_env_profile: str | None = None,
    advanced_options: AdvancedRunOptions | None = None,
) -> None:
    try:
        validate_advanced_confirmation(
            confirm_advanced_tuning=getattr(args, "confirm_advanced_tuning", False),
            tune_system_profile=tune_system_profile,
            runtime_env_profile=runtime_env_profile,
            advanced_options=advanced_options,
        )
    except AdvancedTuningError as exc:
        raise SystemExit(str(exc)) from exc


def _command_after_separator(command: list[str], usage: str) -> list[str]:
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit(usage)
    return command


def _auto_run_report_html(run_dir: str | Path) -> Path:
    run_path = Path(run_dir)
    output_path = run_path / "report.html"
    try:
        return generate_run_report(run_path.name, output_path)
    except FileNotFoundError:
        return output_path


def _auto_comparison_report_html(json_path: str | Path) -> Path:
    path = Path(json_path)
    output_path = path.with_suffix(".html")
    try:
        return generate_comparison_report(path, output_path)
    except FileNotFoundError:
        return output_path


def _auto_profile_comparison_reports(result: dict[str, object], summary_path: str | Path) -> dict[str, object]:
    html_outputs: dict[str, object] = {"summary": _auto_comparison_report_html(summary_path), "profiles": []}
    for item in result.get("comparisons", []):
        if isinstance(item, dict) and item.get("output"):
            html_outputs["profiles"].append(_auto_comparison_report_html(str(item["output"])))
    return html_outputs


if __name__ == "__main__":
    raise SystemExit(main())
