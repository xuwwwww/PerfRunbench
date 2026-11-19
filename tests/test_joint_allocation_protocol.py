import json

import pytest

from experiments.joint_allocation.analyze import analyze
from experiments.joint_allocation.protocol import build_registry, task_bank
from experiments.joint_allocation.driver import JobReader, first_job_cohort
from experiments.joint_allocation.analyze_overhead import analyze as analyze_overhead


def test_192_cases_are_distinct_scenarios_not_trials(tmp_path):
    registry = build_registry(tmp_path / "protocol")
    assert registry["case_count"] == 192
    assert len({case["case_id"] for case in registry["cases"]}) == 192
    assert sum(case["platform_id"] == "server_A" for case in registry["cases"]) == 96
    assert registry["status"] == "planned_not_measured"
    assert all(value is None for value in registry["platform_identities"].values())


def test_task_splits_and_probe_validation_prompts_are_disjoint():
    training, heldout = task_bank("train", 2026111801), task_bank("heldout", 2026111802)
    assert not {task["prompt_sha256"] for task in training} & {task["prompt_sha256"] for task in heldout}
    for rows in (training, heldout):
        assert len(rows) == 64
        assert len({row["task_id"] for row in rows}) == 64
        assert all(isinstance(row["expected_integer"], int) for row in rows)
        assert not {r["task_id"] for r in rows if r["phase"] == "probe"} & {r["task_id"] for r in rows if r["phase"] == "validation"}


def test_missing_hardware_runs_do_not_become_target_percentages(tmp_path):
    build_registry(tmp_path / "protocol")
    result = analyze(tmp_path / "protocol/registry.json", tmp_path / "missing-results", tmp_path / "derived")
    assert result["status"] == "incomplete_no_primary_claim"
    assert result["fully_matched_measured_cases"] == 0
    assert all(value is None for value in result["primary_results"].values())


def test_background_reader_retains_incomplete_line(tmp_path):
    path = tmp_path / "jobs.jsonl"
    path.write_text('{"job":1}\n{"job":')
    reader = JobReader([str(path)])
    assert reader.rows() == [{"job": 1}]
    with path.open("a") as handle:
        handle.write("2}\n")
    assert reader.rows() == [{"job": 2}]
    reader.close()


def test_fixture_results_are_rejected_from_primary_analysis(tmp_path):
    registry = build_registry(tmp_path / "protocol")
    case = registry["cases"][0]
    results = tmp_path / "results/example"
    results.mkdir(parents=True)
    (results / "case.json").write_text(json.dumps({"status": "completed", "case_id": case["case_id"],
        "block": 0, "result_origin": "fixture"}))
    with pytest.raises(ValueError, match="Fixture"):
        analyze(tmp_path / "protocol/registry.json", tmp_path / "results", tmp_path / "derived")


def test_missing_overhead_data_remains_unavailable(tmp_path):
    result = analyze_overhead(tmp_path / "missing", tmp_path / "summary.json")
    assert result["matched_pairs"] == 0
    assert result["amortized_median_percent"] is None
    assert result["monitoring_median_percent"] is None


def test_fixed_background_cohort_cannot_hide_a_slow_job():
    rows = [{"worker": worker, "job": job, "start_ns": job + 10, "end_ns": job + 20}
            for worker in (0, 1) for job in range(10)]
    rows[11]["end_ns"] = 1000  # worker 1's second selected job is slow
    selected, complete = first_job_cohort(rows, start_ns=0, end_ns=100, workers=2, jobs_per_worker=2)
    assert not complete and len(selected) == 3
    selected, complete = first_job_cohort(rows, start_ns=0, end_ns=1100, workers=2, jobs_per_worker=2)
    assert complete and len(selected) == 4
    assert any(row["end_ns"] == 1000 for row in selected)
