"""Validate complete designs, summarize the paired experiments and draw the manuscript figures."""
import argparse
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from cca_real.sampling import PILOT_RULE
from rank_study import designs, budgets, METHODS, P, M, M0, N, K

KEY=["N","example","law","k","p","q","m0","m"]
METRICS=["L_full","L_pop","root_se","D1","D2","D3","D4","D5"]
COLORS={"PF":"#9b281e","PL":"#bc781a","U_m":"#60479a","SRS_m":"#337553","U_B":"#60479a","SRS_B":"#337553","CS_B":"#59727d","F":"#266391","OF":"#333333"}
MARKERS=dict(zip(COLORS,["o","s","^","D","^","D","v","x","+"]))
NAMES={"PF":"PF","PL":"PL","U_m":"U(m)","SRS_m":"SRS(m)","U_B":"U(B)","SRS_B":"SRS(B)","CS_B":"CS(B)","F":"F","OF":"OF"}
DRAW=("PF","PL","U_B","SRS_B","F")

def read_parts(files):
    if not files:
        raise ValueError("No result shards were found")
    frames=[]
    for batch in np.array_split(np.array(files,dtype=object), min(30,len(files))):
        with BytesIO() as buf:
            for j,path in enumerate(batch):
                with path.open("rb") as f:
                    if j: f.readline()
                    buf.write(f.read())
            buf.seek(0)
            frames.append(pd.read_csv(buf))
    return pd.concat(frames,ignore_index=True)

def check_stats(raw, reps):
    if "pilot_rule" not in raw or not raw.pilot_rule.eq(PILOT_RULE).all():
        raise ValueError("Use final-only simulation shards, including the small setting.")
    actual=set(raw[["example","law","p","q","m0","m"]].itertuples(index=False,name=None))
    expected={(e,l,p,30,a,m) for e,l,p in designs() for a,m in budgets(e,p)}
    expected.update([("small",l,20,12,128,512) for l in ("Gaussian","t5")])
    counts=raw.groupby(KEY+["method"],observed=True).size()
    if (actual!=expected or set(raw.N)!={N} or set(raw.method)!=set(METHODS) or
        set(raw.rep)!=set(range(1,reps+1)) or len(counts)!=len(expected)*len(METHODS) or
        not counts.eq(reps).all() or raw.duplicated(KEY+["rep","method"]).any()):
        raise ValueError("Incomplete or duplicated simulation grid")
    if not raw.status.eq("ok").all() or not np.isfinite(raw[METRICS[:3]]).all().all():
        raise ValueError("Inspect irregular fits or missing loss before summarizing")
    for j in range(1,6):
        present=(raw.k>=j)&(raw.example!="tie5")
        if not np.array_equal(present,raw[f"D{j}"].notna()):raise ValueError("Direction mask")
    if raw.loc[raw.method=="F","L_full"].max()!=0:raise ValueError("Incorrect empirical reference")

def stats(a):
    raw=read_parts(sorted(a.parts.glob("*.csv")))
    raw=pd.concat([raw,pd.read_csv(a.small)],ignore_index=True)
    check_stats(raw,a.reps)
    raw.sort_values(KEY+["rep","method"],inplace=True)
    raw.to_csv(a.out/"replicates.csv.gz",index=False)
    long=raw.melt(id_vars=KEY+["rep","method"],value_vars=METRICS,var_name="metric").dropna(subset=["value"])
    groups=long.groupby(KEY+["method","metric"])["value"]
    agg=groups.agg(mean="mean",mcse="sem",n="size").reset_index()
    agg.to_csv(a.out/"estimates.csv",index=False)
    base=long[long.method=="PF"][KEY+["metric","rep","value"]].rename(columns={"value":"PF"})
    contrast=long.loc[long.method!="PF"].merge(base,on=KEY+["metric","rep"],validate="many_to_one")
    contrast["delta"]=contrast.PF-contrast.value
    c=contrast.groupby(KEY+["method","metric"]).agg(difference=("delta","mean"),mcse=("delta","sem"),n=("delta","size"),comparator=("value","mean")).reset_index()
    margin=t.ppf(.975,c.n-1)*c.mcse
    c["lower"]=c.difference-margin;c["upper"]=c.difference+margin
    c["reduction_percent"]=-100*c.difference/c.comparator.where(c.comparator>0)
    c.to_csv(a.out/"paired_contrasts.csv",index=False)
    diag=raw.assign(fallback_count=raw.fallback.notna().astype(int)).groupby(KEY+["method"]).agg(
        n=("rep","size"),pilot_fallbacks=("fallback_count","sum"),mean_pilot_count=("pilot_count","mean"),
        mean_final_rows=("final_count","mean")).reset_index()
    diag.to_csv(a.out/"diagnostics.csv",index=False)
    figures(agg,a.figures)

def style():
    plt.rcParams.update({"font.family":"DejaVu Serif","mathtext.fontset":"stix","font.size":8.4,
        "axes.labelsize":8.6,"axes.titlesize":9.1,"axes.spines.top":False,"axes.spines.right":False,
        "axes.linewidth":.6,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":8.5,
        "pdf.fonttype":42,"axes.unicode_minus":False})
def plot(ax,ds,x,methods,metric):
    for method in methods:
        g=ds.loc[(ds.method==method)&(ds.metric==metric)].sort_values(x)
        if g.empty:raise ValueError((method,metric))
        ax.plot(g[x],g["mean"],label=NAMES[method],color=COLORS[method],marker=MARKERS[method],
                markersize=3.0,markeredgewidth=.65,lw=1.05,
                markerfacecolor="white" if method!="PF" else COLORS[method],
                ls=(0,(3,1.6)) if method in {"SRS_m","SRS_B","F"} else "-")
    ax.grid(axis="y",color="#dedede",lw=.4)
    ax.tick_params(length=2.5,width=.55,pad=2)
    ax.set_xticks({"m":[1200,1800,2400,3000],"m0":M0,"p":P}[x])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
    fmt=ScalarFormatter(useMathText=True,useOffset=False);fmt.set_powerlimits((-2,4))
    ax.yaxis.set_major_formatter(fmt);ax.yaxis.get_offset_text().set_fontsize(7)
    ax.set_ylim(bottom=0)
def legend(fig,ax):
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=len(handles),frameon=False,
               columnspacing=1.4,handlelength=2.3,borderaxespad=.15,bbox_to_anchor=(.52,.999))
def finish(fig,path,top=.83,bottom=.14,cols=3):
    fig.subplots_adjust(left=.105,right=.98,top=top,bottom=bottom,wspace=.35 if cols>2 else .23,hspace=.55)
    fig.savefig(path);plt.close(fig)
def sweeps(agg,e,out):
    metrics=["D1","root_se"] if e=="rank1" else ["D1","D2","root_se"]
    for sweep,x,mask in [("final","m",(agg.p==50)&(agg.m0==500)),
                         ("pilot","m0",(agg.p==50)&(agg.m==2000)),
                         ("dimension","p",(agg.m0==500)&(agg.m==2000))]:
        ds=agg.loc[(agg.example==e)&mask]
        fig,axes=plt.subplots(2,len(metrics),figsize=(6.72,3.1),squeeze=False)
        for r,law in enumerate(("Gaussian","t5")):
            for c,metric in enumerate(metrics):
                ax=axes[r,c];plot(ax,ds.loc[ds.law==law],x,DRAW,metric)
                if not r:ax.set_title(r"$E_{\rho}$" if metric=="root_se" else f"$D_{metric[1:]}$",pad=3)
                if not c:ax.set_ylabel(law if not r else "$t_5$")
                if r:ax.set_xlabel({"m":"$m$","m0":"$m_0$","p":"$p$"}[x],labelpad=1)
        legend(fig,axes[0,0]);finish(fig,out/f"{e}_{sweep}.pdf",cols=len(metrics))
def subspace_sweeps(agg,out):
    ds=agg[(agg.example=="rank2")&(agg.metric=="L_full")]
    fig,axes=plt.subplots(2,3,figsize=(6.72,3.15))
    methods=("PF","PL","U_m","U_B","CS_B","OF")
    conditions=[("m",ds[(ds.p==50)&(ds.m0==500)],"Final size"),
                ("m0",ds[(ds.p==50)&(ds.m==2000)],"Pilot size"),
                ("p",ds[(ds.m0==500)&(ds.m==2000)],"Dimension")]
    for r,law in enumerate(("Gaussian","t5")):
        for c,(x,sub,title) in enumerate(conditions):
            ax=axes[r,c]
            plot(ax,sub.loc[sub.law==law],x,methods,"L_full")
            # Use a distinct color and dash pattern for the second uniform budget.
            uniform_budget=ax.lines[methods.index("U_B")]
            uniform_budget.set_color("#337553");uniform_budget.set_linestyle("--")
            uniform_budget.set_marker("D")
            if not r:ax.set_title(title,pad=3)
            if not c:ax.set_ylabel("Gaussian" if not r else "$t_5$")
            if r:ax.set_xlabel({"m":"$m$","m0":"$m_0$","p":"$p$"}[x],labelpad=1)
    legend(fig,axes[0,0]);finish(fig,out/"rank2_subspace.pdf",top=.82,bottom=.14)

def figures(agg,out):
    style();out.mkdir(parents=True,exist_ok=True)
    for e in ["rank1","rank2"]:sweeps(agg,e,out)
    subspace_sweeps(agg,out)
    for law in ("Gaussian","t5"):
        ds=agg[(agg.example=="rank5")&(agg.law==law)]
        fig,axes=plt.subplots(2,3,figsize=(6.72,3.28))
        for j,ax in enumerate(axes.ravel()):
            metric=f"D{j+1}" if j<5 else "root_se"
            plot(ax,ds,"m",DRAW,metric)
            ax.set_title(f"$D_{j+1}$" if j<5 else r"$E_{\rho}$",pad=1)
            if j>=3:ax.set_xlabel("$m$",labelpad=1)
        legend(fig,axes[0,0]);finish(fig,out/f"rank5_{law}.pdf",top=.84,bottom=.13)
    ds=agg[agg.example=="tie5"]
    fig,axes=plt.subplots(1,2,figsize=(6.72,2.62),sharey=True)
    for ax,title,methods in zip(axes,["Uniform sample size $m$","Total budget $B=m_0+m$"],[("PF","PL","U_m","SRS_m","F"),("PF","PL","U_B","SRS_B","CS_B")]):
        plot(ax,ds,"m",methods,"L_pop");ax.set_xlabel("$m$",labelpad=1)
        ax.set_title(title,pad=4)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.32),ncol=3,frameon=False,fontsize=7.5,
                  handlelength=1.5,columnspacing=.8,handletextpad=.35,borderaxespad=0)
    axes[0].set_ylabel(r"$L_{\mathrm{pop}}$")
    finish(fig,out/"tie5_final.pdf",top=.89,bottom=.35,cols=2)
def timing(a):
    raw=read_parts(sorted(a.parts.glob("timing-*.csv")))
    if "pilot_rule" not in raw or not raw.pilot_rule.eq(PILOT_RULE).all():
        raise ValueError("Use timings from final-only fits.")
    keys=["N","k","p","q","m0","m","method"]
    counts=raw.groupby(keys).size()
    if len(counts)!=80 or not counts.eq(a.timing_reps).all() or set(raw.rep)!=set(range(1,a.timing_reps+1)) or raw.duplicated(keys+["rep"]).any() or set(raw.N)!={N} or not raw.status.eq("ok").all() or not raw.seconds.gt(0).all():
        raise ValueError("Invalid time grid")
    agg=raw.groupby(keys).seconds.agg(mean="mean",mcse="sem",median="median",n="size").reset_index()
    raw.to_csv(a.out/"timings.csv.gz",index=False);agg.to_csv(a.out/"timing_means.csv",index=False)
    style();fig,axes=plt.subplots(1,2,figsize=(6.72,2.37),sharey=True)
    methods=("PF","PL","U_B","SRS_B","CS_B","F")
    for ax,k in zip(axes,(1,5)):
        for method in methods:
            g=agg[(agg.k==k)&(agg.method==method)].sort_values("p")
            ax.plot(g.p,g["mean"],label=NAMES[method],color=COLORS[method],
                    marker=MARKERS[method],markersize=3.5,lw=1.15,markerfacecolor="white")
        ax.set_title(f"$k={k}$",pad=4);ax.set_xlabel("$p$",labelpad=1);ax.set_xticks(P)
        ax.set_yscale("log");ax.grid(axis="y",lw=.4,alpha=.45)
    axes[0].set_ylabel("Mean time (s)");legend(fig,axes[0]);finish(fig,a.figures/"time_dimension.pdf",top=.76,bottom=.19,cols=2)
if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("mode",choices=["stats","timing"])
    cli.add_argument("--reps",type=int,default=200)
    cli.add_argument("--timing-reps",type=int,default=10)
    cli.add_argument("--parts",type=Path,required=True);cli.add_argument("--small",type=Path)
    cli.add_argument("--out",type=Path,required=True);cli.add_argument("--figures",type=Path,required=True)
    args=cli.parse_args()
    if args.mode == "stats" and args.small is None:
        cli.error("--small is required in stats mode")
    args.out.mkdir(parents=True,exist_ok=True);args.figures.mkdir(parents=True,exist_ok=True)
    (stats if args.mode=="stats" else timing)(args)
