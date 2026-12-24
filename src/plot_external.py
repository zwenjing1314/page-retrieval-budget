"""Plot locked score contrasts with their paired intervals and absolute metrics."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

from .utils.files import digest, load


def plot(out, summary, audit):
    if load(audit)["summary"] != digest(summary):
        raise ValueError("Audit does not cover this set of results")
    out.mkdir(exist_ok=False,parents=True)
    results = load(summary)
    models = results["methods"]
    labels = {"full":"完整表示", "ward128":"Ward 128", "magic":"MAGIC 128 适配",
              "ward64":"Ward 64", "ward34":"Ward 34"}
    comparisons = [("magic_minus_ward128","MAGIC 128 适配 − Ward 128"),
                   ("ward128_minus_full","Ward 128 − 完整表示"),
                   ("ward64_minus_full","Ward 64 − 完整表示"),
                   ("ward34_minus_full","Ward 34 − 完整表示")]
    contrasts = results["contrasts"]
    with (out/"metrics.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.writer(f)
        keys = ["nDCG@5","nDCG@10","Recall@5","Recall@10","Recall@100"]
        w.writerow(["method","capacity","index_bytes",*keys,"build_seconds","qps"])
        for key in labels:
            r = models[key]
            w.writerow([key,r["capacity"],r["index_bytes"],*(r["mean"][m] for m in keys),r["build_seconds"],r["qps"]])
    font = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
    plt.rcParams.update({"font.family":font, "pdf.fonttype":42,"axes.unicode_minus":False})
    fig = plt.figure(figsize=(12,7.3),facecolor="white")
    navy,teal,gray,light = "#17324C","#007C72","#53697D","#DFE7EE"
    def label(x,y,s,sz=11,c=navy,b=False,ha="left"):
        fig.text(x,y,s,fontsize=sz,color=c,fontweight="bold" if b else "normal",ha=ha,va="center")
    def line(y):
        fig.add_artist(plt.Line2D([.045,.955],[y,y],transform=fig.transFigure,color=light,lw=1))
    label(.045,.94,"HR 英语检索的索引开销与排名质量",20,navy,True)
    label(.045,.88,"ViDoRe v3 HR    /    318 条英语问题    /    1,110 页    /    冻结 ColPali-v1.3 与标准 MaxSim",11,gray)
    xs = [.045,.324,.475,.622,.773,.946]
    for j,name in enumerate(["页面表示","索引 MB","nDCG@5","nDCG@10","Recall@5","Recall@10"]):
        label(xs[j],.81,name,11,gray,True,"right" if j else "left")
    line(.784)
    for i,key in enumerate(labels):
        y = .751-i*.05
        r = models[key]
        color = teal if key in ("magic","ward128") else navy
        values = [labels[key],f'{r["index_bytes"]/1e6:.2f}',*(f'{r["mean"][m]:.4f}' for m in keys[:4])]
        for j,v in enumerate(values):
            label(xs[j],y,v,11,color,j==2,"right" if j else "left")
    line(.516)
    label(.045,.462,"逐题 nDCG@5 差值",14,navy,True)
    label(.946,.462,"均差与 95% 配对区间",11,gray,True,"right")
    ax = fig.add_axes([.34,.155,.338,.26])
    lows = [contrasts[k]["interval"][0] for k,_ in comparisons]
    highs = [contrasts[k]["interval"][1] for k,_ in comparisons]
    lo,hi = min(0,min(lows)), max(0,max(highs))
    pad = max((hi-lo)*.09,.002)
    ax.set(xlim=(lo-pad,hi+pad),ylim=(-.5,3.5),yticks=[])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axvline(0,ls="--",lw=1.2,c=gray,zorder=1)
    ax.grid(axis="x",lw=.8,color=light)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="x",length=0,colors=gray,labelsize=9)
    for i,(key,name) in enumerate(comparisons):
        r = contrasts[key]
        mean = r["mean"]
        left,right = r["interval"]
        y = .155+.26*(3.5-i)/4
        c = teal if i==0 else navy
        label(.045,y,name,10.5,c,i==0)
        ax.plot([left,right],[3-i]*2,lw=2,color=c,marker="|",ms=8,zorder=3)
        ax.plot(mean,3-i,marker="o",color=c,ms=7,zorder=4)
        label(.946,y,f"{mean:+.4f}   [{left:+.4f}, {right:+.4f}]",10.5,c,i==0,"right")
    label(.045,.051,"正值表示前者更高。区间按问题配对重采样 10,000 次，仅反映本库抽题波动。1 MB = 1,000,000 字节。",10,gray)
    for ext in ("png","pdf"):
        fig.savefig(out/("comparison."+ext),dpi=170)
    plt.close(fig)
    (out/"source.json").write_text(json.dumps(dict(command=sys.argv, matplotlib=matplotlib.__version__,
        source=digest(Path(__file__)),summary=digest(summary),audit=digest(audit)),indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("summary",type=Path)
    parser.add_argument("audit",type=Path)
    args=parser.parse_args()
    plot(args.output,args.summary,args.audit)
