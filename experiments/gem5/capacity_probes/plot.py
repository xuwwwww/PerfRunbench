"""Plot completed probe, safeguard, and information ablations."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def draw(summary, out):
    data=json.loads(summary.read_text())
    if data["status"]!="complete":
        raise ValueError("Complete audited results required")
    comparisons=data["comparisons"]
    colors=["#276E62","#4A739D","#98704F","#6D747B","#4F8774"]
    names=["Fixed 4/4 ways","Shared cache","No capacity probes","Probe data hidden","No throughput safeguard"]
    keys=["fixed","shared","no_probe","probe_blind","no_safeguard"]
    out.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":200}):
        fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained",
                                 gridspec_kw={"width_ratios":[1.2,1]})
        for i,(name,key,color) in enumerate(zip(names,keys,colors)):
            item=comparisons["full_vs_"+key]["total_rate"]
            value=100*(item["ratio"]-1)
            low,high=[100*(v-1) for v in item["paired_case_bootstrap_95"]]
            ax.hlines(i,low,high,color=color,linewidth=2)
            ax.scatter(value,i,color=color,s=40,zorder=3)
            ax.annotate(f"{value:+.2f}%",(high,i),xytext=(7,0),textcoords="offset points",va="center",fontsize=9)
        ax.axvline(0,color="#777777",linestyle=":",linewidth=1)
        ax.set_yticks(range(len(names)),names)
        ax.invert_yaxis()
        ax.set_xlabel("Full controller total-throughput change (%)")
        ax.margins(x=.2,y=.2)
        ax.grid(axis="x",alpha=.2)
        arm_names=["Fixed","No probes","Probe data\nhidden","No\nsafeguard","Full"]
        arms=["fixed","no_probe","probe_blind","no_safeguard","full"]
        values=[100*data["worst_slowdown"][k]["fraction"] for k in arms]
        bx.bar(range(len(arms)),values,color=["#98704F","#4A739D","#6D747B","#4F8774","#276E62"],width=.65)
        for i,v in enumerate(values):
            bx.text(i,v+1.5,f"{v:.1f}%",ha="center",fontsize=9)
        bx.set_ylabel("Worst client slowdown vs matched solo (%)")
        bx.set_xticks(range(len(arms)),arm_names,rotation=20,ha="right")
        bx.set_ylim(0,max(values)*1.14)
        bx.grid(axis="y",alpha=.2)
        bx.set_axisbelow(True)
        for extension in ("png","pdf","svg"):
            fig.savefig(out/f"capacity_probe_ablation.{extension}")
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    draw(args.summary,args.out)
