"""Identity-bound nearest-context selector with held-out leakage checks."""
from __future__ import annotations

import math
from statistics import median
from typing import Any

from perfrunbench.recommendation.schemas import stable_digest


FEATURES = ("runqueue_fraction", "futex_sleep_fraction", "cache_misses_per_ki", "memory_stall_cycles_fraction")


def _vector(features: dict[str, Any]) -> list[float] | None:
    values = [features.get(key) for key in FEATURES]
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0 for v in values):
        return None
    return [math.log1p(float(v)) for v in values]


def fit_selector(rows: list[dict[str, Any]], *, identity_digest: str, default: str,
                 heldout_ids: list[str], minimum_gain: float = 0.03,
                 max_distance: float = 3.0) -> dict[str, Any]:
    """Fit only registered training rows with repeated matched candidate timings.

    Features come from the same default-profile probe for every candidate. Useful
    work, correctness and CPU allocation must match within a training scenario.
    Candidate scores are median positive wall seconds. Probe costs are paid when
    deploying the policy, and are excluded from this per-execution fit target.
    """
    if not rows or not heldout_ids or len(set(heldout_ids)) != len(heldout_ids):
        raise ValueError("Nonempty training rows and unique held-out IDs are required")
    if not 0 <= minimum_gain < 1 or not max_distance > 0:
        raise ValueError("Invalid gain or context-distance threshold")
    training = {r["workload_id"] for r in rows}
    if training & set(heldout_ids):
        raise ValueError("Training and held-out workloads overlap")
    examples = []
    candidate_set = {r["configuration"] for r in rows}
    for workload in sorted(training):
        group = [r for r in rows if r["workload_id"] == workload]
        if any(r.get("split") != "train" or r.get("identity_digest") != identity_digest for r in group):
            raise ValueError("Training split or host identity mismatch")
        vectors = [_vector(r["features"]) for r in group]
        if any(v is None for v in vectors) or any(v != vectors[0] for v in vectors):
            raise ValueError("A valid common default probe is required per training scenario")
        scores: dict[str, list[float]] = {}
        for row in group:
            seconds = row["seconds"]
            if row.get("correct") is not True or isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Training evidence requires correct, finite positive timings")
            scores.setdefault(row["configuration"], []).append(seconds)
        if default not in scores or set(scores) != candidate_set or any(len(values) < 3 for values in scores.values()):
            raise ValueError("Each candidate including default requires at least three training trials")
        medians = {name: median(values) for name, values in scores.items()}
        best = min(medians, key=medians.get)
        if medians[best] > medians[default] * (1 - minimum_gain):
            best = default
        examples.append({"workload_id": workload, "vector": vectors[0], "configuration": best,
                         "median_seconds": medians})
    scales = []
    for i in range(len(FEATURES)):
        values = [row["vector"][i] for row in examples]
        center = median(values)
        scales.append(max(0.05, median(abs(v - center) for v in values)))
    model = {"schema_version": "1.0", "algorithm": "nearest-context-v1", "identity_digest": identity_digest,
             "default": default, "features": list(FEATURES), "scales": scales, "examples": examples,
             "heldout_ids": sorted(heldout_ids), "minimum_gain": minimum_gain, "max_distance": max_distance}
    model["model_digest"] = stable_digest(model)
    return model


def select_configuration(model: dict[str, Any], features: dict[str, Any], *, identity_digest: str,
                         expected_executions: int, probe_seconds: float = 0.0,
                         application_seconds: float = 0.0) -> dict[str, Any]:
    """Recommend only when measured training savings can amortize the current probe."""
    if model.get("model_digest") != stable_digest({k: v for k, v in model.items() if k != "model_digest"}):
        raise ValueError("Selector model digest mismatch")
    if isinstance(expected_executions, bool) or not isinstance(expected_executions, int) or expected_executions < 1:
        raise ValueError("expected_executions must be a positive integer")
    if any(not math.isfinite(v) or v < 0 for v in (probe_seconds, application_seconds)):
        raise ValueError("Probe and application costs must be finite and nonnegative")
    result = {"configuration": model["default"], "reason": "fallback", "model_digest": model["model_digest"]}
    if identity_digest != model["identity_digest"]:
        return {**result, "reason": "identity_mismatch"}
    vector = _vector(features)
    if vector is None:
        return {**result, "reason": "missing_or_invalid_signals"}
    def distance(example: dict[str, Any]) -> float:
        return math.sqrt(sum(((a - b) / s) ** 2 for a, b, s in zip(vector, example["vector"], model["scales"])))
    nearest = min(model["examples"], key=distance)
    dist = distance(nearest)
    if dist > model["max_distance"]:
        return {**result, "reason": "unseen_context", "distance": dist}
    chosen = nearest["configuration"]
    savings = nearest["median_seconds"][model["default"]] - nearest["median_seconds"][chosen]
    net = expected_executions * savings - probe_seconds - application_seconds
    if chosen != model["default"] and net <= 0:
        return {**result, "reason": "probe_not_amortized", "predicted_net_seconds": net}
    return {**result, "configuration": chosen, "reason": "matched_training_context", "distance": dist,
            "training_workload_id": nearest["workload_id"], "predicted_net_seconds": net}


def plan_observation(model: dict[str, Any], *, identity_digest: str, expected_executions: int,
                     probe_cost_upper_seconds: float) -> dict[str, Any]:
    """Gate an expensive observation before paying its cost.

    This uses the median training opportunity, including zero-gain contexts. It
    does not guarantee that a probe will pay off on the next workload. The caller
    supplies a measured, conservative full-call probe cost. A refused observation
    leaves the default unchanged. This path needs fresh held-out validation and
    must not be retroactively credited to an earlier campaign.
    """
    if model.get("model_digest") != stable_digest({k: v for k, v in model.items() if k != "model_digest"}):
        raise ValueError("Selector model digest mismatch")
    if isinstance(expected_executions, bool) or not isinstance(expected_executions, int) or expected_executions < 1:
        raise ValueError("expected_executions must be a positive integer")
    if not math.isfinite(probe_cost_upper_seconds) or probe_cost_upper_seconds <= 0:
        raise ValueError("A measured positive full-call probe cost bound is required")
    if identity_digest != model["identity_digest"]:
        return {"observe": False, "configuration": model["default"], "reason": "identity_mismatch"}
    opportunities = [max(0.0, e["median_seconds"][model["default"]] - e["median_seconds"][e["configuration"]])
                     for e in model["examples"]]
    expected_savings = expected_executions * median(opportunities)
    return {"observe": expected_savings > probe_cost_upper_seconds, "configuration": model["default"],
            "reason": "training_opportunity_covers_probe" if expected_savings > probe_cost_upper_seconds else "observation_not_amortized",
            "estimated_training_savings_seconds": expected_savings, "probe_cost_upper_seconds": probe_cost_upper_seconds,
            "model_digest": model["model_digest"], "validation_status": "not_evaluated_in_campaign_v1"}
