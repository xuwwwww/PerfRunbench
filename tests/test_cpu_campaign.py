"""CPU-campaign protocol tests. Numeric fixtures are not performance evidence."""
import json
import pytest
from experiments.joint_allocation.cpu_campaign import cells, choose, features, sched_delta
from experiments.joint_allocation.analyze_cpu import analyze
from experiments.joint_allocation.service_groups import EqualCpuWeights
from experiments.joint_allocation.analyze_capacity import service_equivalence
from experiments.joint_allocation.sample_group_cpu import cohort_usage, parse_process_cpu


def test_train_and_heldout_shapes_and_ids_are_disjoint():
    train, heldout = cells("train"), cells("heldout")
    assert len(train) == 24 and len(heldout) == 36
    assert len({r["id"] for r in heldout}) == 36
    assert not {r["id"] for r in train} & {r["id"] for r in heldout}
    assert not {(r["input"],r["output"]) for r in train} & {(r["input"],r["output"]) for r in heldout}


def test_missing_scheduler_signal_is_not_imputed_to_zero():
    case = cells("heldout")[0]
    assert features(case,None)[2] is None
    example = {"case":{**case,"id":"training-fixture"},"features":features(case,None),
               "normalized_rates":{"4":1.2,"8":1.1,"16":1}}
    decision = choose(case,None,[example])
    assert decision["threads"] == 4
    assert not decision["queue_signal_available"]
    assert decision["features"][2] is None


def test_scheduler_delta_reports_coverage_and_excludes_new_threads():
    result=sched_delta({"1":[100,200,1],"2":[50,100,1]},
                       {"1":[300,300,2],"3":[999999,999999,1]})
    assert result["common_threads"] == 1 and result["new_threads"] == ["3"]
    assert result["queue_fraction"] == 1/3


def test_incomplete_cpu_campaign_has_no_primary_performance_claim(tmp_path):
    result=analyze(tmp_path/"missing",tmp_path/"analysis")
    assert result["status"]=="incomplete_no_primary_claim"
    assert result["primary"] is None
    assert result["matched_cells"]==0


def test_cpu_analyzer_rejects_fixture_origin(tmp_path):
    path=tmp_path/"heldout/block0/example"
    path.mkdir(parents=True)
    (path/"cell.json").write_text(json.dumps({"result_origin":"fixture","status":"completed"}))
    with pytest.raises(ValueError,match="origin"):
        analyze(tmp_path,tmp_path/"analysis")


def test_service_control_never_enables_the_system_root_cpu_controller(tmp_path):
    cgroup=tmp_path/'cgroup';cgroup.mkdir()
    control=cgroup/'cgroup.subtree_control';control.write_text('memory pids')
    with pytest.raises(RuntimeError,match='No global controller change'):
        with EqualCpuWeights(tmp_path/'journal.json',root=cgroup):
            raise AssertionError('Unsupported root must not enter a mutable session')
    assert control.read_text()=='memory pids'
    assert list(cgroup.iterdir())==[control]


def test_similar_mean_service_does_not_hide_large_paired_variability():
    assert service_equivalence([1,1,1])['established']
    assert not service_equivalence([.9,1,1.1])['established']
    assert not service_equivalence([.8,.8,.8])['established']
    assert not service_equivalence([1,1])['established']


def test_cpu_service_requires_bracketing_samples_and_preserves_counter_reset():
    rows=[{'time':t,'usage_usec':{'llm':int(t*2000000)}} for t in (0.,.2,.8,1.)]
    result=cohort_usage(rows,.25,.75)
    assert result['cpu_seconds']['llm']==pytest.approx(1.)
    assert result['cpu_seconds_bounds']['llm'][0]<=1<=result['cpu_seconds_bounds']['llm'][1]
    with pytest.raises(ValueError,match='bracket'):cohort_usage(rows,-1,.75)
    rows[2]['usage_usec']['llm']=0
    with pytest.raises(ValueError,match='reset'):cohort_usage(rows,.25,.75)


def test_process_counter_parsing_handles_parentheses_in_process_name():
    fields=['S']+['0']*19
    fields[11]='20';fields[12]='10';fields[19]='777'
    assert parse_process_cpu('42 (name with ) bracket) '+' '.join(fields))==(30,777)
