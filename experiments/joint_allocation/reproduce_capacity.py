"""Prospective rerun of the archived C7g eight-versus-sixteen-thread contrast."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import sys
import time

from perfrunbench.contention.collector import collect, host_identity
from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256
from experiments.joint_allocation.service_groups import EqualCpuWeights
from experiments.joint_allocation.cpu_campaign import MODEL_SHA, SERVER_SHA
from experiments.joint_allocation.sample_group_cpu import GroupCpuSampler, cohort_usage


def main(root: Path, support: Path, output: Path, deadline: float, balanced: bool | None=False) -> None:
    if os.geteuid()!=0:raise ValueError("Root required for the dedicated-host tracing runs")
    if file_sha256(root/'qwen2.5-7b-instruct-q4_k_m.gguf')!=MODEL_SHA or file_sha256(root/'bin/llama-server')!=SERVER_SHA:
        raise ValueError('Historical model/runtime mismatch')
    sys.path.insert(0,str(support))
    from run_n_sweep import job_worker
    output.mkdir(parents=True,exist_ok=False)
    protocol={"scope":"Original Python XOR background and archived single-request 512-input/16-output contrast",
        "identity":host_identity(),"model_sha256":MODEL_SHA,"server_sha256":SERVER_SHA,
        "source_sha256":file_sha256(Path(__file__)),"group_control_sha256":file_sha256(Path(__file__).with_name('service_groups.py')),
        "controller_cgroup":Path('/proc/self/cgroup').read_text(),
        "sched_autogroup_enabled":Path('/proc/sys/kernel/sched_autogroup_enabled').read_text().strip() if Path('/proc/sys/kernel/sched_autogroup_enabled').exists() else None,
        "threads":[8,16],"llm_cpus":list(range(8,16)),"background_cpus":list(range(8,16)),
        "background_workers":16,"blocks":3,"modes":["off","combined"],
        "equal_sibling_cpu_groups":"randomized_flat_and_equal" if balanced is None else balanced,
        "archived_sources":{p.name:file_sha256(p) for p in support.glob('*.py')},
        "limitations":["New host and current OS/kernel, not the historical host",
            "Off includes framework process polling", "Traced counters include the complete request process tree",
            "Reproduction of a ranking does not attribute its historical cause"]}
    atomic_write_json(output/"protocol.json",protocol)
    wrapper=output/'group_exec.py'
    wrapper.write_text("from pathlib import Path\nimport os,sys,json,time\nif sys.argv[1]!='-':\n p=Path(sys.argv[1]).resolve()\n if not str(p).startswith('/sys/fs/cgroup/prb_service_'):raise ValueError('Unexpected group')\n (p/'cgroup.procs').write_text(str(os.getpid()))\n if str(os.getpid()) not in (p/'cgroup.procs').read_text().split():raise ValueError('Group membership mismatch')\n"
        +f"Path({str(output)!r},'membership-'+str(time.time_ns())+'.json').write_text(json.dumps({{'pid':os.getpid(),'requested_group':sys.argv[1],'actual':Path('/proc/self/cgroup').read_text(),'autogroup':Path('/proc/self/autogroup').read_text() if Path('/proc/self/autogroup').exists() else None}}))\n"
        +"os.execv(sys.executable,[sys.executable,*sys.argv[2:]])\n")
    ledger=[];rng=random.Random(20261120)
    old_mask=os.sched_getaffinity(0)
    old_env={key:os.environ.get(key) for key in ["PRB_EXPERIMENT_ROOT","PRB_WORKLOAD","PRB_CONCURRENCY","PRB_OUTPUT_TOKENS","LLM_THREADS","LLM_THREADS_BATCH"]}
    try:
        os.environ.update(PRB_EXPERIMENT_ROOT=str(root),PRB_WORKLOAD="long",PRB_CONCURRENCY="1",PRB_OUTPUT_TOKENS="16")
        for block in range(3):
            arrangements=(False,True) if balanced is None else (balanced,)
            conditions=[(t,m,b) for t in (8,16) for m in ("off","combined") for b in arrangements];rng.shuffle(conditions)
            for threads,mode,use_groups in conditions:
                if time.time()+240>deadline:raise TimeoutError("Retrieval margin reached")
                path=output/f"block{block}-threads{threads}-{mode}-groups{int(use_groups)}";path.mkdir()
                ctx=mp.get_context("spawn");go=ctx.Event();stop=ctx.Event()
                ready,active,done=ctx.Queue(),ctx.Queue(),ctx.Queue();workers=[]
                groups=None
                sampler=None
                try:
                    if use_groups:
                        groups=EqualCpuWeights(path/'cpu-groups.json').__enter__()
                    for index in range(16):
                        p=ctx.Process(target=job_worker,args=(index,8+index%8,go,stop,ready,active,done,path))
                        p.start();workers.append(p)
                    masks=[ready.get(timeout=90) for _ in workers]
                    if any(r["affinity"]!=[8+r["worker_id"]%8] for r in masks):raise ValueError("Worker mask mismatch")
                    if groups:
                        for worker in workers:groups.attach_background(worker.pid)
                    go.set();active_rows=[active.get(timeout=30) for _ in workers]
                    os.sched_setaffinity(0,set(range(8,16)))
                    os.environ.update(LLM_THREADS=str(threads),LLM_THREADS_BATCH=str(threads))
                    started=time.perf_counter()
                    before=groups.snapshot() if groups else None
                    command=[sys.executable,str(wrapper),str(groups.groups['llm']) if groups else '-',str(support/'llm_command.py')]
                    current_group=Path('/sys/fs/cgroup')/next(line.split(':',2)[2].lstrip('/') for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0:'))
                    sampler=GroupCpuSampler(groups.groups if groups else {'unattributed_a':current_group,'unattributed_b':current_group},
                        path/'group-cpu-samples.json',[p.pid for p in workers],path/'runs')
                    sampler.start()
                    try:
                        value=collect(command,path/'runs',mode=mode,
                            timeout_seconds=180,allow_system_trace=True,memory_stall_event="r4005:u" if mode=="combined" else None,
                            extra_events=["r17:u"] if mode=="combined" else None,
                            event_definition="https://documentation-service.arm.com/static/66ace927882fec713ef4819f")
                    finally:sampler.stop()
                    stdout=(Path(value["run_dir"])/"stdout.txt").read_text()
                    metrics=[json.loads(line.split(' ',1)[1]) for line in stdout.splitlines() if line.startswith('PERFRUNBENCH_METRIC ')]
                    valid=bool(value["return_code"]==0 and len(metrics)==1 and metrics[0]["protocol_or_task_correct"]==1
                        and metrics[0]["cpu_mask"]==list(range(8,16)) and metrics[0]["effective_threads"]==threads
                        and all(p.is_alive() for p in workers))
                    row={"block":block,"threads":threads,"mode":mode,"balanced_groups":use_groups,"valid":valid,"metrics":metrics,
                         "collection":value,"worker_masks":masks,"worker_active":active_rows,
                         "full_call_seconds":time.perf_counter()-started}
                    command_record=None
                    if valid and not sampler.errors:
                        command_path=Path(metrics[0]['raw_command_dir'])/'command.json'
                        if not command_path.resolve().is_relative_to((root/'commands').resolve()):raise ValueError('Unexpected raw-command path')
                        command_record=json.loads(command_path.read_text())
                        try:
                            service=cohort_usage(sampler.process_samples,command_record['cohort_begin'],command_record['cohort_end'])
                            for role,counts in sampler.process_tracker.counters.items():
                                quantum=2*len(counts)/sampler.process_tracker.ticks
                                limits=service['cpu_seconds_bounds'][role]
                                service['cpu_seconds_bounds'][role]=[max(0,limits[0]-quantum),limits[1]+quantum]
                            row['process_service']=service
                        except ValueError as exc:row['process_service_error']=str(exc)
                    if groups:
                        after=groups.snapshot()
                        row['cpu_groups']={'before':before,'after':after,
                            'cpu_seconds':{name:(after[name]['cpu_stat']['usage_usec']-before[name]['cpu_stat']['usage_usec'])/1e6
                                           for name in ('llm','background')},
                            'throttled_periods':{name:(after[name]['cpu_stat']['nr_throttled']-before[name]['cpu_stat']['nr_throttled']
                                                      if 'nr_throttled' in after[name]['cpu_stat'] and 'nr_throttled' in before[name]['cpu_stat'] else None)
                                                 for name in ('llm','background')}}
                        if command_record is not None:
                            try:
                                row['useful_service']=cohort_usage(sampler.samples,command_record['cohort_begin'],command_record['cohort_end'])
                            except ValueError as exc:row['service_measurement_error']=str(exc)
                finally:
                    if sampler and sampler.thread.is_alive():sampler.stop()
                    stop.set()
                    for p in workers:
                        p.join(timeout=10)
                        if p.is_alive():p.terminate();p.join(timeout=10)
                    os.sched_setaffinity(0,old_mask)
                    if groups:groups.close()
                row["workers_exited"]=all(not p.is_alive() for p in workers)
                ledger.append(row);atomic_write_json(output/'ledger.json',ledger)
                print(json.dumps({"block":block,"threads":threads,"mode":mode,"valid":valid}),flush=True)
                if not valid and mode=='off':raise ValueError("Original perf-off contrast failed protocol, retain raw evidence")
        atomic_write_json(output/'complete.json',{"complete":True,"observations":len(ledger)})
    finally:
        os.sched_setaffinity(0,old_mask)
        for key,value in old_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--support',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    flags=parser.add_mutually_exclusive_group();flags.add_argument('--balanced',action='store_true');flags.add_argument('--service-control',action='store_true');args=parser.parse_args()
    def interrupt(sig,frame):raise KeyboardInterrupt(f'Received signal {sig}')
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupt)
    main(args.root.resolve(),args.support.resolve(),args.output.resolve(),args.deadline,None if args.service_control else args.balanced)
