"""Plot only complete measured CPU-campaign records with Matplotlib."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
from statistics import mean
from experiments.joint_allocation.analyze_cpu import hierarchical_interval, gm


def plot(root: Path, analysis: Path, output: Path) -> None:
    import matplotlib.pyplot as plt
    summary=json.loads((analysis/"summary.json").read_text())
    if summary["status"]!="complete":raise ValueError("Complete matched measurements required")
    records=[json.loads(p.read_text()) for p in (root/"heldout").glob("block*/*/cell.json")]
    output.mkdir(parents=True,exist_ok=True)
    colors=["#C19A76","#94633C","#8FB7AA","#246D62"]
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.constrained_layout.use":True,"savefig.dpi":200})
    fig,axes=plt.subplots(1,2,figsize=(9,4.2))
    labels=["Shared\n16 threads","Shared\nSelected","Guard\n16 threads","Guard\nSelected"]
    contexts=sorted({(r['case']['family'],r['case']['workers'],r['case']['input'],r['case']['output']) for r in records})
    for index,(placement,tuned) in enumerate((("shared",False),("shared",True),("guard",False),("guard",True))):
        llm_groups=[];job_groups=[]
        for context in contexts:
            rates=[];jobs=[]
            for block in range(3):
                pair={r['case']['placement']:r for r in records if r['block']==block and
                      (r['case']['family'],r['case']['workers'],r['case']['input'],r['case']['output'])==context}
                data=pair[placement]
                rows={x['threads']:x['window'] for x in data['rows'] if x['role']=='scoring'}
                selected=rows[data['decision']['threads'] if tuned else 16]
                base=next(x['window'] for x in pair['shared']['rows'] if x['role']=='scoring' and x['threads']==16)
                rates.append((selected['output_tokens']/selected['duration_seconds'])/(base['output_tokens']/base['duration_seconds']))
                jobs.append(mean(selected['background_job_seconds'])/selected['isolated_background_seconds'])
            llm_groups.append(rates);job_groups.append(jobs)
        for ax,groups in zip(axes,(llm_groups,job_groups)):
            value=gm([v for group in groups for v in group]);low,high=hierarchical_interval(groups)
            ax.bar(index,value,color=colors[index],width=.6)
            mid=(low+high)/2
            ax.errorbar(index,mid,yerr=[[mid-low],[high-mid]],fmt='none',ecolor='black',capsize=3)
            ax.text(index,max(value,high)+.035,f'{value:.2f}x',ha='center',fontsize=10)
    axes[0].set_ylabel("End-to-end LLM output rate\n/ Shared, 16-thread rate")
    axes[1].set_ylabel("Background job time / isolated 16-CPU time\n(first fixed cohort)")
    for ax in axes:
        ax.axhline(1,color='#777777',linewidth=.8,linestyle=':')
        ax.set_xticks(range(4),labels);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True);ax.margins(y=.15)
    for suffix in ("png","pdf","svg"):fig.savefig(output/f"guard_tuning.{suffix}")
    plt.close(fig)
    primary=summary["primary"]
    names=["Capacity rule","Training-selected fixed profile","Fixed 16 threads"]
    keys=["vs_capacity","vs_static","vs_fixed16"]
    values=[primary[k]["geometric_speedup"] for k in keys]
    bounds=[primary[k]["descriptive_hierarchical_scenario_repeat_bootstrap_95"] for k in keys]
    fig,ax=plt.subplots(figsize=(7.3,3.8))
    for index,(value,(low,high),color) in enumerate(zip(values,bounds,["#246D62","#3974A0","#AB7547"])):
        midpoint=(low+high)/2
        ax.errorbar(midpoint,index,xerr=(high-low)/2,fmt="none",ecolor=color,capsize=4,linewidth=2)
        ax.scatter(value,index,color=color,s=55,zorder=3)
        ax.annotate(f"{100*(value-1):+.1f}%",(high,index),xytext=(8,0),textcoords="offset points",va="center")
    ax.axvline(1,color="#777777",linestyle=":",linewidth=.9)
    ax.set_yticks(range(3),names);ax.invert_yaxis()
    ax.margins(x=.18,y=.25)
    ax.set_xlabel("Selector geometric speedup over comparator")
    for suffix in ("png","pdf","svg"):fig.savefig(output/f"heldout_selector.{suffix}")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--analysis",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();plot(args.root,args.analysis,args.output)
