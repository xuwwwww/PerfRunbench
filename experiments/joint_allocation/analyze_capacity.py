"""Analyze new-host rank reproduction and the prospective service intervention."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from experiments.joint_allocation.analyze_cpu import gm, interval
from perfrunbench.recommendation.schemas import atomic_write_json


def service_equivalence(ratios: list[float]) -> dict:
    if len(ratios)!=3 or any(not math.isfinite(value) or value<=0 for value in ratios):
        return {'established':False,'reason':'Three finite positive paired block ratios required'}
    logs=[math.log(value) for value in ratios]
    # Exact t(2) 0.95 quantile. A 90% CI implements two one-sided 5% tests.
    half=math.sqrt(162/19)*stdev(logs)/math.sqrt(3)
    low,high=math.exp(mean(logs)-half),math.exp(mean(logs)+half)
    return {'established':low>=.95 and high<=1.05,'geometric_ratio':math.exp(mean(logs)),
            'paired_log_t_ci_90':[low,high],'margin':[.95,1.05],
            'assumption':'Independent approximately normal paired log ratios across three blocks'}


def contrasts(rows: list[dict], grouped: bool) -> dict:
    values=[];pairs=[]
    for block in range(3):
        found={r['threads']:r for r in rows if r['block']==block and r['mode']=='off'
               and r.get('balanced_groups',False)==grouped and r['valid']}
        if set(found)!={8,16}:return {'status':'incomplete','paired_blocks':len(values)}
        a,b=found[8]['metrics'][0]['throughput'],found[16]['metrics'][0]['throughput']
        values.append(a/b);pairs.append({'block':block,'threads8_output_tokens_per_second':a,
                                        'threads16_output_tokens_per_second':b,'ratio_8_over_16':a/b})
    return {'status':'measured','paired_blocks':3,'ratio_8_over_16':gm(values),
            'descriptive_paired_block_bootstrap_95':interval(values),
            'all_three_ratios_below_one':all(value<1 for value in values),'pairs':pairs}


def process_services(rows: list[dict], grouped: bool) -> dict:
    result={}
    for threads in (8,16):
        chosen=[r for r in rows if r['mode']=='off' and r['threads']==threads and
                r.get('balanced_groups',False)==grouped and r['valid'] and 'process_service' in r]
        result[str(threads)]={'observations':len(chosen),'mean_cpu_core_equivalents':{
            role:mean(r['process_service']['cpu_seconds'][role]/r['process_service']['duration_seconds'] for r in chosen)
            if chosen else None for role in ('llm','background')}}
    return result


def analyze(reproduction: Path, control: Path | None, output: Path) -> dict:
    output.mkdir(parents=True,exist_ok=True)
    rows=json.loads((reproduction/'ledger.json').read_text())
    result={'scope':'New C7g and OS with the exact historical model, runtime, requests and XOR worker code',
            'reproduction':contrasts(rows,False),'service_control':None,
            'historical_cache_failure_attribution':'unresolved'}
    result['reproduction']['process_service']=process_services(rows,False)
    if control is not None and (control/'ledger.json').exists():
        data=json.loads((control/'ledger.json').read_text())
        flat,equal=contrasts(data,False),contrasts(data,True)
        flat['process_service']=process_services(data,False);equal['process_service']=process_services(data,True)
        services={};equivalence=True
        agreement=[]
        for row in sorted(data,key=lambda row:(row['block'],row['threads'])):
            if row['mode']!='off' or not row.get('balanced_groups') or not row['valid']:
                continue
            for role in ('llm','background'):
                group_bounds=row.get('useful_service',{}).get('cpu_seconds_bounds',{}).get(role)
                process_bounds=row.get('process_service',{}).get('cpu_seconds_bounds',{}).get(role)
                overlap=(max(group_bounds[0],process_bounds[0])<=min(group_bounds[1],process_bounds[1])
                         if group_bounds is not None and process_bounds is not None else None)
                agreement.append({'block':row['block'],'threads':row['threads'],'role':role,
                                  'group_cpu_seconds_bounds':group_bounds,
                                  'process_cpu_seconds_bounds':process_bounds,'overlap':overlap})
        agreement_valid=len(agreement)==12 and all(row['overlap'] is True for row in agreement)
        for role in ('llm','background'):
            by_threads={}
            for threads in (8,16):
                selected=[r for r in data if r['threads']==threads and r['mode']=='off'
                          and r.get('balanced_groups') and r['valid']]
                if len(selected)!=3 or not all('useful_service' in r for r in selected):
                    equivalence=False;by_threads[str(threads)]=None;continue
                by_threads[str(threads)]={'mean_cpu_seconds_per_wall_second':mean(
                    r['useful_service']['cpu_seconds'][role]/r['useful_service']['duration_seconds'] for r in selected),
                    'values':[r['useful_service']['cpu_seconds'][role]/r['useful_service']['duration_seconds'] for r in selected],
                    'measurement_bounds':[[value/r['useful_service']['duration_seconds'] for value in r['useful_service']['cpu_seconds_bounds'][role]] for r in selected],
                    'throttled_periods':[r['cpu_groups']['throttled_periods'][role] for r in selected]}
            if all(by_threads.values()) and all(row['mean_cpu_seconds_per_wall_second']>0 for row in by_threads.values()):
                ratio=by_threads['8']['mean_cpu_seconds_per_wall_second']/by_threads['16']['mean_cpu_seconds_per_wall_second']
                periods=[v for row in by_threads.values() for v in row['throttled_periods']]
                pairs=[]
                for block in range(3):
                    matching={r['threads']:r for r in data if r['block']==block and r['mode']=='off' and r.get('balanced_groups') and r['valid']}
                    a=matching[8]['useful_service']['cpu_seconds'][role]/matching[8]['useful_service']['duration_seconds']
                    b=matching[16]['useful_service']['cpu_seconds'][role]/matching[16]['useful_service']['duration_seconds']
                    pairs.append(a/b)
                test=service_equivalence(pairs)
                low=mean(v[0] for v in by_threads['8']['measurement_bounds'])/mean(v[1] for v in by_threads['16']['measurement_bounds'])
                denominator=mean(v[0] for v in by_threads['16']['measurement_bounds'])
                high=mean(v[1] for v in by_threads['8']['measurement_bounds'])/denominator if denominator>0 else None
                test['counter_boundary_ratio_bounds']=[low,high]
                valid=.95<=ratio<=1.05 and test['established'] and low>=.95 and high is not None and high<=1.05 and all(value==0 for value in periods)
            else:ratio=None;valid=False;test=None
            equivalence=equivalence and valid
            services[role]={'by_threads':by_threads,'ratio_8_over_16':ratio,'within_predeclared_5_percent':valid,'paired_equivalence':test}
        journals=[json.loads(p.read_text()) for p in control.glob('*/cpu-groups.json')]
        clean=bool(journals and all(j['state']=='closed' and not j['cleanup_errors'] for j in journals))
        result['service_control']={'flat':flat,'equal_groups':equal,'actual_service':services,
            'service_matching_criterion_met':equivalence and agreement_valid,
            'counter_agreement':agreement,'counter_agreement_established':agreement_valid,
            'owned_groups_cleanup_complete':clean,
            'cpu_usage_scope':'Cgroup counters sampled on a separate CPU and aligned to the native request cohort. Startup and cleanup are excluded from this service criterion. Whole-call counters remain in raw records.'}
        if flat['status']=='measured' and equal['status']=='measured':
            change=[g['ratio_8_over_16']/f['ratio_8_over_16'] for f,g in zip(flat['pairs'],equal['pairs'])]
            result['service_control']['rank_ratio_interaction']={'ratio':gm(change),
                'descriptive_paired_block_bootstrap_95':interval(change)}
    result['limits']=['Three paired blocks on one new host do not reconstruct historical PMU state',
        'Equal configured weights do not guarantee equal CPU service. Actual service is separately reported.',
        'Changing CPU service can also change generated memory traffic. This is not an exclusive cache intervention.']
    atomic_write_json(output/'summary.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--reproduction',type=Path,required=True)
    parser.add_argument('--service-control',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(analyze(args.reproduction,args.service_control,args.output),indent=2))
