"""Improve presentation label placement without changing numerical results."""
from pathlib import Path
import argparse
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="results/ml32m")
    args=parser.parse_args();output=Path(args.output_dir);figures=output/"figures"
    results=json.loads((output/"results.json").read_text(encoding="utf-8"))
    cold=results["cold_start_fixed_traits"]
    fig,ax=plt.subplots(figsize=(8,4.8),dpi=150)
    x=np.arange(4)
    for offset,kind,label,color in [(-.18,"ordinal","Ordinal probit","#0284c7"),(.18,"feature_ordinal","Ordinal + metadata","#059669")]:
        values=[row["mae"] if row["mae"] is not None else np.nan for row in cold[kind]]
        ax.bar(x+offset,values,width=.36,label=label,color=color)
    ax.set_xticks(x,[row["bucket"] for row in cold["ordinal"]])
    ax.set_ylim(0,max(row["mae"] or 0 for row in cold["ordinal"])*1.16)
    ax.set_xlabel("Training observations per movie");ax.set_ylabel("Test MAE (expected stars)")
    ax.set_title(f"Equal-dimension cold-item comparison (T={cold['traits']})",pad=43)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.12),ncol=2,frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();fig.savefig(figures/"cold_start.png",bbox_inches="tight");plt.close(fig)
    # Dot plots expose small validation differences without truncated bars.
    if results.get("ablations"):
        names=["constant_only","constant_year","constant_genres","constant_year_genres"]
        labels=["Constant only","Constant + year","Constant + genres","Constant + year + genres"]
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),dpi=150,sharey=True)
        for ax,key,title,color in [(axes[0],"ndcg5","NDCG@5 (higher is better)","#059669"),(axes[1],"mae","Expected-star MAE (lower is better)","#0284c7")]:
            values=np.array([results["ablations"][name][key] for name in names])
            ax.scatter(values,np.arange(4),color=color,s=48,zorder=3)
            span=max(float(np.ptp(values)),.0001)
            ax.set_xlim(values.min()-.2*span,values.max()+.6*span)
            for y,value in enumerate(values):ax.annotate(f"{value:.5f}",(value,y),xytext=(7,0),textcoords="offset points",va="center",fontsize=9)
            ax.set_yticks(range(4),labels);ax.set_title(title,fontsize=11)
            ax.grid(axis="y",color="#e2e8f0");ax.spines[["top","right"]].set_visible(False)
            ax.ticklabel_format(axis="x",style="plain",useOffset=False)
        axes[0].invert_yaxis()
        fig.suptitle("Metadata ablations at a fixed dimension: validation point estimates")
        fig.text(.5,.02,"Zoomed axes show small differences; uncertainty intervals are not shown.",ha="center",fontsize=9,color="#475569")
        fig.tight_layout(rect=(0,.05,1,.95));fig.savefig(figures/"ablations.png",bbox_inches="tight");plt.close(fig)
    # Separate target spaces so binary NLL is never visually compared to ordinal NLL.
    fig,axes=plt.subplots(1,3,figsize=(13,4),dpi=150)
    for ax,kind,title in zip(axes,["binary","ordinal","feature_ordinal"],["Binary probit","Ordinal probit","Ordinal + metadata"]):
        t=results["selection"][kind]["traits"]
        record=json.loads((output/f"{kind}_t{t}_history.json").read_text(encoding="utf-8"))
        history=record["history"];epochs=[row["epoch"] for row in history]
        ax.plot(epochs,[row["train_online_nll"] for row in history],"o-",label="Online train",color="#0284c7")
        ax.plot(epochs,[row["validation_nll"] for row in history],"o--",label="Fixed validation sample",color="#7c3aed")
        ax.set_xticks(epochs);ax.set_xlabel("Epoch");ax.set_ylabel("NLL per observation")
        ax.set_title(f"{title}, T={t}");ax.legend(fontsize=7);ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Training diagnostics: separate target spaces and vertical scales")
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(figures/"training_curves.png",bbox_inches="tight");plt.close(fig)
    path=output/"trait_space.npz"
    if not path.exists():return
    with np.load(path,allow_pickle=False) as space:
        traits,counts,titles,anchors=space["traits"],space["counts"],space["titles"],space["anchors"]
        chosen=np.argsort(-counts)[:120]
        fig,ax=plt.subplots(figsize=(11,8),dpi=150)
        ax.scatter(traits[chosen,0],traits[chosen,1],alpha=.6,s=23,color="#0284c7")
        ax.scatter(traits[anchors,0],traits[anchors,1],s=55,color="#dc2626",zorder=5)
        ax.set_xlabel("Trait 1");ax.set_ylabel("Trait 2")
        ax.set_title("Anchored binary trait space: popular movies shown")
        ax.margins(x=.25,y=.15);ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout();fig.canvas.draw();renderer=fig.canvas.get_renderer()
        allowed=ax.get_window_extent(renderer).padded(-5)
        placed=[]
        indices=list(map(int,anchors))+[int(idx) for idx in chosen[:12] if idx not in anchors]
        offsets=[(dx,dy) for dy in [0,22,-22,44,-44,70,-70,100,-100] for dx in [12,-12,70,-70,135,-135]]
        for idx in indices:
            is_anchor=idx in anchors
            label=textwrap.fill(("Anchor: " if is_anchor else "")+str(titles[idx]),34)
            color="#b91c1c" if is_anchor else "#0f172a"
            artist=ax.annotate(label,traits[idx],xytext=(12,0),textcoords="offset points",fontsize=7.5,color=color,ha="left",va="center",bbox={"facecolor":"white","edgecolor":"none","alpha":.88,"pad":1.5},arrowprops={"arrowstyle":"-","color":color,"alpha":.5,"linewidth":.6})
            for dx,dy in offsets:
                artist.set_position((dx,dy));artist.set_ha("left" if dx>=0 else "right")
                fig.canvas.draw()
                box=artist.get_bbox_patch().get_window_extent(renderer).padded(3)
                inside=allowed.contains(box.x0,box.y0) and allowed.contains(box.x1,box.y1)
                if inside and not any(box.overlaps(previous) for previous in placed):break
            placed.append(box)
        fig.savefig(figures/"trait_space.png",bbox_inches="tight");plt.close(fig)
    print("Presentation labels polished; underlying model arrays and metrics unchanged.")


if __name__=="__main__":main()
