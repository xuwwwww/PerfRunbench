from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class Allocation:
    allocation_id: str
    llm_cpus: tuple[int, ...]
    background_cpus: tuple[int, ...]
    llm_l3: dict[int, int]
    background_l3: dict[int, int]
    cpu_policy: str = "partitioned"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Allocation":
        return cls(raw["allocation_id"], tuple(raw["llm_cpus"]), tuple(raw["background_cpus"]),
                   {int(k): int(v) for k, v in raw["llm_l3"].items()},
                   {int(k): int(v) for k, v in raw["background_l3"].items()}, raw.get("cpu_policy", "partitioned"))


@dataclass(frozen=True)
class Window:
    allocation_id: str
    duration_seconds: float
    output_tokens: int
    background_job_seconds: tuple[float, ...]
    isolated_background_seconds: float
    correct: bool
    measurement_valid: bool = True
    control_seconds: float = 0.0
    phase: str = "steady"
    request_count: int | None = None

    def validate(self) -> None:
        if not isinstance(self.correct, bool) or not isinstance(self.measurement_valid, bool):
            raise ValueError("Correctness and measurement validity must be explicit booleans")
        if self.request_count is not None and (isinstance(self.request_count, bool) or not isinstance(self.request_count, int) or self.request_count < 1):
            raise ValueError("Request count must be an observed positive integer")
        if isinstance(self.output_tokens, bool) or not isinstance(self.output_tokens, int) or self.output_tokens < 0:
            raise ValueError("Output tokens must be a nonnegative integer")
        for value in (self.duration_seconds, self.isolated_background_seconds, *self.background_job_seconds):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("Window durations and background timings must be finite and positive")
        if not self.background_job_seconds or not math.isfinite(self.control_seconds) or self.control_seconds < 0:
            raise ValueError("Completed background jobs and finite nonnegative control cost are required")

    @property
    def throughput(self) -> float:
        return self.output_tokens / self.duration_seconds

    @property
    def background_slowdown(self) -> float:
        return sum(self.background_job_seconds) / len(self.background_job_seconds) / self.isolated_background_seconds - 1


def parse_cpu_list(text: str) -> tuple[int, ...]:
    result = set()
    for part in text.strip().split(","):
        if not part:
            continue
        edges = part.split("-")
        if len(edges) > 2:
            raise ValueError("Invalid CPU list")
        start, end = int(edges[0]), int(edges[-1])
        if start < 0 or end < start or end - start > 65536:
            raise ValueError("Invalid CPU range")
        result.update(range(start, end + 1))
    return tuple(sorted(result))


def validate_mask(mask: int, allowed: int, minimum_bits: int) -> None:
    if isinstance(mask, bool) or not isinstance(mask, int) or mask <= 0 or mask & ~allowed:
        raise ValueError("LLC mask must be a nonzero subset of cbm_mask")
    trimmed = mask >> ((mask & -mask).bit_length() - 1)
    if trimmed & (trimmed + 1) or mask.bit_count() < minimum_bits:
        raise ValueError("LLC mask must be contiguous and satisfy min_cbm_bits")


def validate_allocation(allocation: Allocation, *, allowed_cpus: set[int], domains: set[int], cbm_mask: int,
                        minimum_bits: int, require_disjoint_cache: bool = False) -> None:
    if not allocation.allocation_id or any(not isinstance(cpu, int) or isinstance(cpu, bool) for cpu in (*allocation.llm_cpus, *allocation.background_cpus)):
        raise ValueError("Allocation identity and integer CPUs are required")
    a, b = set(allocation.llm_cpus), set(allocation.background_cpus)
    if not a or not b or not (a | b) <= allowed_cpus:
        raise ValueError("Placement requires nonempty allowed CPU sets")
    if allocation.cpu_policy not in {"partitioned", "shared"}:
        raise ValueError("Unsupported CPU placement policy")
    if allocation.cpu_policy == "partitioned" and a & b:
        raise ValueError("Partitioned placement requires disjoint CPU sets")
    if allocation.cpu_policy == "shared" and a != b:
        raise ValueError("Shared baseline must give both roles the same declared CPU pool")
    if set(allocation.llm_l3) != domains or set(allocation.background_l3) != domains:
        raise ValueError("Every active L3 domain needs an explicit mask for both groups")
    for domain in domains:
        left, right = allocation.llm_l3[domain], allocation.background_l3[domain]
        validate_mask(left, cbm_mask, minimum_bits)
        validate_mask(right, cbm_mask, minimum_bits)
        if require_disjoint_cache and left & right:
            raise ValueError("LLC masks overlap between experimental groups")
