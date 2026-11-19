"""Read-only cgroup CPU samples aligned to archived request-cohort timestamps."""
from __future__ import annotations

from pathlib import Path
import os
import threading
import time
import json
import psutil

from perfrunbench.recommendation.schemas import atomic_write_json


def parse_process_cpu(text: str) -> tuple[int,int]:
    fields=text[text.rfind(')')+2:].split()
    return int(fields[11])+int(fields[12]),int(fields[19])


class ProcessRoleCpu:
    def __init__(self, background_pids: list[int], markers: Path) -> None:
        self.background=background_pids;self.markers=markers;self.target=None;self.target_identity=None
        self.ticks=os.sysconf('SC_CLK_TCK')
        self.counters={'llm':{},'background':{}}

    def read(self) -> dict:
        if self.target is None:
            paths=list(self.markers.glob('*/target.json'))
            if len(paths)>1:raise ValueError('Multiple workload markers for one observation')
            if paths:
                try:self.target=int(json.loads(paths[0].read_text())['pid'])
                except (ValueError,KeyError):pass  # a marker write may still be completing
        llm=[]
        if self.target is not None:
            try:
                _,start=parse_process_cpu(Path(f'/proc/{self.target}/stat').read_text())
                if self.target_identity is None:self.target_identity=start
                if start!=self.target_identity:raise ValueError('Target PID reused')
                llm=[self.target]+[p.pid for p in psutil.Process(self.target).children(recursive=True)]
            except (FileNotFoundError,psutil.NoSuchProcess):pass
        for role,pids in (('llm',llm),('background',self.background)):
            for pid in pids:
                try:cpu,start=parse_process_cpu(Path(f'/proc/{pid}/stat').read_text())
                except FileNotFoundError:continue
                key=f'{pid}:{start}'
                if cpu<self.counters[role].get(key,cpu):raise ValueError('Process CPU counter moved backward')
                self.counters[role][key]=cpu
        return {role:(sum(rows.values())*1e6/self.ticks if rows else None) for role,rows in self.counters.items()}


def cohort_usage(samples: list[dict], start: float, end: float) -> dict:
    if not start<end or len(samples)<2 or samples[0]['time']>start or samples[-1]['time']<end:
        raise ValueError('Samples must bracket both complete cohort boundaries')
    def bracket(value):
        left=[s for s in samples if s.get('read_end',s['time'])<=value]
        right=[s for s in samples if s.get('read_start',s['time'])>=value]
        if not left or not right:raise ValueError('Boundary not bracketed')
        a,b=left[-1],right[0]
        if b['time']<=a['time']:raise ValueError('Non-increasing sample clock')
        return a,b
    a,b=bracket(start);c,d=bracket(end)
    result={'duration_seconds':end-start,'cpu_seconds':{},'cpu_seconds_bounds':{},
            'boundary_max_gap_seconds':max(b.get('read_end',b['time'])-a.get('read_start',a['time']),
                                           d.get('read_end',d['time'])-c.get('read_start',c['time']))}
    for role in samples[0]['usage_usec']:
        relevant=[s for s in samples if a['time']<=s['time']<=d['time']]
        if any(s['usage_usec'].get(role) is None for s in relevant):
            raise ValueError('Role CPU attribution unavailable at a cohort boundary')
        if any(right['usage_usec'][role]<left['usage_usec'][role] for left,right in zip(relevant,relevant[1:])):
            raise ValueError('CPU counter reset or discontinuity')
        def interpolate(left,right,value):
            fraction=(value-left['time'])/(right['time']-left['time'])
            return left['usage_usec'][role]+fraction*(right['usage_usec'][role]-left['usage_usec'][role])
        result['cpu_seconds'][role]=(interpolate(c,d,end)-interpolate(a,b,start))/1e6
        result['cpu_seconds_bounds'][role]=[max(0,c['usage_usec'][role]-b['usage_usec'][role])/1e6,
                                            (d['usage_usec'][role]-a['usage_usec'][role])/1e6]
    return result


class GroupCpuSampler:
    def __init__(self, groups: dict[str,Path], output: Path, background_pids: list[int], markers: Path) -> None:
        self.groups=groups;self.output=output;self.samples=[];self.errors=[]
        self.process_tracker=ProcessRoleCpu(background_pids,markers);self.process_samples=[]
        self.event=threading.Event();self.cpu_seconds=None
        self.thread=threading.Thread(target=self._sample,daemon=True)

    def _sample(self) -> None:
        started=time.thread_time()
        try:
            # Only this owned observer thread changes its mask. Both workload
            # roles remain on CPUs 8-15 in this diagnostic.
            os.sched_setaffinity(0,{0})
            def read_sample():
                before=time.perf_counter();values={}
                for role,group in self.groups.items():
                    stats={line.split()[0]:int(line.split()[1]) for line in (group/'cpu.stat').read_text().splitlines()}
                    values[role]=stats['usage_usec']
                group_end=time.perf_counter()
                process_before=time.perf_counter()
                process_values=self.process_tracker.read()
                process_end=time.perf_counter()
                self.process_samples.append({'time':(process_before+process_end)/2,'usage_usec':process_values,
                                             'read_start':process_before,'read_end':process_end})
                return {'time':(before+group_end)/2,'usage_usec':values,'read_start':before,'read_end':group_end}
            while True:
                self.samples.append(read_sample())
                if self.event.wait(.025):
                    self.samples.append(read_sample())
                    break
        except BaseException as exc:self.errors.append(f'{type(exc).__name__}: {exc}')
        finally:self.cpu_seconds=time.thread_time()-started

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.event.set();self.thread.join(timeout=5)
        if self.thread.is_alive():self.errors.append('Observer did not finish within five seconds')
        atomic_write_json(self.output,{'groups':{k:str(v) for k,v in self.groups.items()},
            'samples':self.samples,'errors':self.errors,'observer_thread_cpu_seconds':self.cpu_seconds,
            'process_samples':self.process_samples,'process_clock_ticks_per_second':self.process_tracker.ticks,
            'process_lifetimes':{role:list(rows) for role,rows in self.process_tracker.counters.items()},
            'observer_cpu':0,'interval_seconds':.025,
            'scope':'Observer CPU time is not a paired latency-overhead measurement'})
