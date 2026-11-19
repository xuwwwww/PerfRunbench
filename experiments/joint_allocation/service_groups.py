"""Owned sibling CPU groups for a causal diagnostic, never a global policy edit."""
from __future__ import annotations

from pathlib import Path
import uuid

from perfrunbench.recommendation.schemas import atomic_write_json


class EqualCpuWeights:
    def __init__(self, journal: Path, root: Path=Path('/sys/fs/cgroup')) -> None:
        self.root=root.resolve()
        self.parent=self.root/('prb_service_'+uuid.uuid4().hex)
        self.groups={name:self.parent/name for name in ('llm','background')}
        self.created=[]
        self.journal=journal
        self.record={'scope':'owned experiment processes only','parent':str(self.parent),
                     'groups':{k:str(v) for k,v in self.groups.items()},'state':'pending'}

    def __enter__(self) -> 'EqualCpuWeights':
        if 'cpu' not in (self.root/'cgroup.subtree_control').read_text().split():
            raise RuntimeError('System root CPU controller is not enabled. No global controller change was made.')
        atomic_write_json(self.journal,self.record)
        try:
            self.parent.mkdir();self.created.append(self.parent)
            (self.parent/'cgroup.subtree_control').write_text('+cpu')
            for group in self.groups.values():
                group.mkdir();self.created.append(group)
                (group/'cpu.weight').write_text('100')
                if (group/'cpu.weight').read_text().strip()!='100' or (group/'cpu.max').read_text().split()[0]!='max':
                    raise RuntimeError('CPU weight/quota readback mismatch')
            self.record.update(state='active',readback=self.snapshot())
            atomic_write_json(self.journal,self.record)
            return self
        except BaseException:
            self.close()
            raise

    def attach_background(self, pid: int) -> None:
        (self.groups['background']/'cgroup.procs').write_text(str(pid))
        if str(pid) not in (self.groups['background']/'cgroup.procs').read_text().split():
            raise RuntimeError('Background group membership readback mismatch')

    def snapshot(self) -> dict:
        result={}
        for name,group in self.groups.items():
            stats={line.split()[0]:int(line.split()[1]) for line in (group/'cpu.stat').read_text().splitlines()}
            result[name]={'cpu_stat':stats,'weight':(group/'cpu.weight').read_text().strip(),
                          'quota':(group/'cpu.max').read_text().strip(),
                          'pids':(group/'cgroup.procs').read_text().split()}
        return result

    def close(self) -> None:
        errors=[]
        for path in reversed(self.created):
            try:path.rmdir()
            except OSError as exc:errors.append(f'{path}: {exc}')
        self.record.update(state='cleanup_incomplete' if errors else 'closed',cleanup_errors=errors)
        atomic_write_json(self.journal,self.record)
        if errors:raise RuntimeError('Owned CPU groups remain populated or unavailable, evidence retained')

    def __exit__(self,*args) -> None:
        self.close()
