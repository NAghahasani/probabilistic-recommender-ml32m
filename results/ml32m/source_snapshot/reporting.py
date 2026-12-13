"""Generate offline English reports and presentation figures from real results."""

from html import escape
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _table(rows, columns):
    def fmt(value):
        return f"{value:.5f}" if isinstance(value, float) else str(value)
    return ("<table><thead><tr>" + "".join(f"<th>{escape(label)}</th>" for _,label in columns)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{escape(fmt(row.get(key,'-')))}</td>" for key,_ in columns) + "</tr>" for row in rows) + "</tbody></table>")


def generate_report(output_dir):
    output=Path(output_dir)
    results=json.loads((output/"results.json").read_text(encoding="utf-8"))
    data=json.loads((output/"data_manifest.json").read_text(encoding="utf-8"))
    run=json.loads((output/"run_manifest.json").read_text(encoding="utf-8"))
    figures=output/"figures"; figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140})
    palette={"binary":"#7c3aed","ordinal":"#0284c7","feature_ordinal":"#059669"}
    labels={"binary":"Binary probit","ordinal":"Ordinal probit","feature_ordinal":"Ordinal + metadata"}
    def save(name):
        plt.tight_layout();plt.savefig(figures/(name+".png"),bbox_inches="tight");plt.close()
    histogram=data["rating_histogram"]
    plt.figure(figsize=(8,4));plt.bar(list(histogram),np.array(list(histogram.values()))/1e6,color="#0284c7")
    plt.xlabel("Observed rating (stars)");plt.ylabel("Ratings (millions)");plt.title("MovieLens rating distribution");save("rating_distribution")
    counts=np.sort(np.array(data["all_item_counts"]))[::-1]
    plt.figure(figsize=(8,4));plt.plot(np.arange(1,len(counts)+1),np.maximum(counts,1),color="#0284c7")
    plt.xscale("log");plt.yscale("log");plt.xlabel("Movie rank");plt.ylabel("Observed ratings (log scale)");plt.title("Long tail of movie coverage; zero counts plotted at one");save("long_tail")
    plt.figure(figsize=(8,4))
    for kind,rows in results["validation"].items():
        plt.plot([r["traits"] for r in rows],[r["ndcg5"] for r in rows],marker="o",label=labels[kind],color=palette[kind])
    plt.xlabel("Latent dimensions");plt.ylabel("Mean user NDCG@5");plt.title("Complete seen-validation ranking comparison");plt.legend();save("validation_ndcg")
    plt.figure(figsize=(8,4))
    for kind in ["ordinal","feature_ordinal"]:
        rows=results["validation"][kind]
        plt.plot([r["traits"] for r in rows],[r["mae"] for r in rows],marker="o",label=labels[kind],color=palette[kind])
    plt.xlabel("Latent dimensions");plt.ylabel("MAE of expected stars");plt.title("Complete seen-validation rating error");plt.legend();save("validation_mae")
    plt.figure(figsize=(8,4))
    rows=results["validation"]["binary"]
    plt.plot([r["traits"] for r in rows],[r["accuracy"] for r in rows],marker="o",color=palette["binary"],label="Binary model")
    baseline=results["baselines"]["validation_seen"]["always_like"]["accuracy"]
    plt.axhline(baseline,linestyle="--",color="#64748b",label="Always-like baseline")
    plt.ylabel("Binary accuracy");plt.xlabel("Latent dimensions");plt.title("Accuracy relative to the class imbalance baseline");plt.legend();save("binary_accuracy")
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for kind in labels:
        rows=results["validation"][kind];best=results["selection"][kind]["traits"]
        history=json.loads((output/f"{kind}_t{best}_history.json").read_text())["history"]
        for ax,key in zip(axes,["train_online_nll","validation_nll"]):
            ax.plot([h["epoch"] for h in history],[h[key] for h in history],marker="o",label=labels[kind],color=palette[kind]);ax.set_xlabel("Epoch");ax.set_ylabel("NLL per observation")
    axes[0].set_title("Online training NLL (different targets)");axes[1].set_title("Fixed validation-sample NLL (different targets)");axes[1].legend(fontsize=8);save("training_curves")
    selected_t=results["selection"]["feature_ordinal"]["traits"]
    thresholds=json.loads((output/f"feature_ordinal_t{selected_t}_thresholds.json").read_text())
    plt.figure(figsize=(8,4));plt.plot(np.arange(1,5.01,.5),thresholds,"o-",color="#059669");plt.axhline(0,color="#64748b",linestyle="--")
    plt.xticks(np.arange(1,5.01,.5));plt.xlabel("Threshold for at least this many stars");plt.ylabel("Affinity");plt.title(f"Ordered thresholds; three-star boundary fixed at zero (T={selected_t})");save("thresholds")
    cold=results["cold_start_fixed_traits"]
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(4)
    for offset,kind in [(-.18,"ordinal"),(.18,"feature_ordinal")]:
        ax.bar(x+offset,[r["mae"] if r["mae"] is not None else np.nan for r in cold[kind]],width=.36,label=labels[kind],color=palette[kind])
    ax.set_xticks(x,[r["bucket"] for r in cold["ordinal"]]);ax.set_xlabel("Training observations per movie");ax.set_ylabel("Test MAE (expected stars)");ax.set_title(f"Equal-dimension cold-item comparison (T={cold['traits']})");ax.legend();save("cold_start")
    calibration=results.get("calibration",[])
    plt.figure(figsize=(5,5));plt.plot([0,1],[0,1],"--",color="#94a3b8")
    nonempty=[r for r in calibration if r["count"]]
    plt.plot([r["predicted"] for r in nonempty],[r["observed"] for r in nonempty],"o-",color="#7c3aed")
    plt.xlabel("Mean predicted like probability");plt.ylabel("Observed like frequency");plt.title("Binary reliability on the locked test set");plt.xlim(0,1);plt.ylim(0,1);save("calibration")
    if results.get("ablations"):
        plt.figure(figsize=(9,4));rows=results["ablations"]
        plt.bar(range(len(rows)),[r["ndcg5"] for r in rows.values()],color="#059669");plt.xticks(range(len(rows)),[n.replace("constant_","+ ").replace("_"," ") for n in rows],rotation=10);plt.ylabel("Seen-validation NDCG@5");plt.title("Metadata ablation at a fixed latent dimension");save("ablations")
    if (output/"trait_space.npz").exists():
        with np.load(output/"trait_space.npz",allow_pickle=False) as space:
            traits,counts,titles,anchors=space["traits"],space["counts"],space["titles"],space["anchors"]
            chosen=np.argsort(-counts)[:120]
            plt.figure(figsize=(10,7));plt.scatter(traits[chosen,0],traits[chosen,1],alpha=.5,s=25,color="#0284c7")
            for idx in chosen[:25]: plt.annotate(str(titles[idx])[:44],traits[idx],fontsize=7,xytext=(3,3),textcoords="offset points")
            for idx in anchors:
                plt.scatter(*traits[idx],color="#dc2626",zorder=4);plt.annotate(str(titles[idx]),traits[idx],fontsize=8,color="#b91c1c")
            plt.xlabel("Trait 1");plt.ylabel("Trait 2");plt.title("Anchored binary trait space; popular movies shown");save("trait_space")
    validation_rows=[dict(model=labels[kind],**row) for kind,rows in results["validation"].items() for row in rows]
    test_rows=[dict(model=labels[kind],**results["test"][kind]) for kind in labels]
    cold_rows=[dict(model=labels[kind],**row) for kind in ["ordinal","feature_ordinal"] for row in cold[kind]]
    uncertainty_rows=[dict(comparison=name,**row,lower=row["ci95"][0],upper=row["ci95"][1]) for name,row in results.get("uncertainty",{}).items()]
    figures_html="".join(f'<figure><img src="figures/{name}.png" alt="{escape(name.replace("_"," "))}"><figcaption>{escape(caption)}</figcaption></figure>' for name,caption in [
        ("rating_distribution","EDA: observed feedback is not balanced."),("long_tail","Coverage differs substantially across movies."),
        ("binary_accuracy","Always-like is a necessary baseline."),("validation_ndcg","Dimension selection uses validation only."),
        ("validation_mae","The point estimate shown is the predictive mean."),("training_curves","Training NLL is an online average during updates; binary and ordinal NLLs use different targets and must not be compared as the same task."),
        ("thresholds","Thresholds are learned parameters, not Bayesian posterior distributions."),("cold_start","Both models use the same latent dimension and identical test observations."),
        ("calibration","Calibration is descriptive; no test-based calibration fitting is performed.")]+([("ablations","Ablation comparisons use validation only.")] if results.get("ablations") else [])+([("trait_space","Hard anchoring follows the book; popularity filtering is not an uncertainty filter.")] if (output/"trait_space.npz").exists() else []))
    title="Chapter 5: Making Recommendations - MovieLens 32M"
    body=f'''<header><p class="eyebrow">MODEL-BASED MACHINE LEARNING · COURSE PROJECT</p><h1>{title}</h1><p>Reproducible MAP experiments with binary preferences, ordinal ratings and feature-dependent movie priors.</p></header>
<section><h2>Scope and evidence</h2><p>This report is generated from executed experiment artifacts. The run used <strong>{data['used_rows']:,} ratings</strong>, {data['users']:,} users and {data['catalog_movies']:,} catalog movies. Full dataset: <strong>{data['is_full_dataset']}</strong>. Training, validation and test contain {data['split_counts']['train']:,}, {data['split_counts']['validation']:,} and {data['split_counts']['test']:,} observations respectively. Both supplied CSV MD5 checksums passed.</p><p>The assignment asks for a chapter implementation and a video of at most 20 minutes. This implementation covers the Chapter 5 progression; the repository includes an English presentation script. Recording and submitting the video remains a human deliverable.</p></section>
<section><h2>Model and experimental protocol</h2><p>Affinity is a user bias plus a movie bias plus a latent dot product. Binary feedback uses a probit likelihood. Ordinal feedback uses ten half-star categories separated by nine ordered boundaries, with the boundary for at least three stars fixed at zero. The metadata model places the movie prior mean at a linear combination of a constant, release-year bins and normalized genres, with movie-specific Gaussian residuals.</p><p>These are MAP point estimates. The book uses expectation propagation and posterior distributions; therefore this project does not reproduce its uncertainty estimates. The latent Gaussian variance is 1/(reg_scale × sqrt(T)), where reg_scale={run['config']['reg_scale']}; bias and feature-weight precisions are one. Thresholds have no Gaussian prior. Stable log-CDF and log-interval calculations avoid clamped-likelihood dead gradients.</p><p>Each user has a seeded {escape(data['split_strategy'])} 70/15/15 split with floor rounding and at least one observation per partition. A maximum of {run['config']['epochs']} epochs, batch size {run['config']['batch_size']:,}, learning rate {run['config']['lr']}, and seed {run['config']['seed']} were used. Each batch minimizes mean NLL plus prior divided by the full training count. Epochs are selected by NLL on a fixed validation sample of at most 200,000 rows. Dimensions are selected by NDCG@5 on the entire seen-validation set. Final test results use those locked selections.</p></section>
<section><h2>Validation dimension sweep</h2>{_table(validation_rows,[("model","Model"),("traits","T"),("best_epoch","Epoch"),("accuracy","Accuracy"),("mae","Mean MAE"),("median_mae","Median MAE"),("ndcg5","NDCG@5")])}</section>
<section><h2>Locked test comparison</h2>{_table(test_rows,[("model","Model"),("traits","Selected T"),("rows","Rows"),("accuracy","Accuracy"),("mae","Mean MAE"),("median_mae","Median MAE"),("rmse","RMSE"),("ndcg5","NDCG@5"),("brier","Brier")])}<p>Expected stars are used for ranking and the primary MAE; median predictions are also reported because a predictive median minimizes expected absolute loss. The mean minimizes expected squared loss.</p><h3>Baselines on seen test movies</h3>{_table([dict(model=name,**values) for name,values in results['baselines']['test_seen'].items()],[("model","Baseline"),("accuracy","Accuracy"),("mae","MAE"),("rmse","RMSE"),("ndcg5","NDCG@5"),("brier","Brier")])}</section>
<section><h2>Cold-item diagnosis at equal dimension</h2><p>Both models use T={cold['traits']}. Counts below describe validation-free training coverage; errors are measured on all test movies, including movies with zero training ratings. This addresses known-user / metadata-known cold movies. It does not establish support for entirely new users.</p>{_table(cold_rows,[("model","Model"),("bucket","Train count"),("rows","Test ratings"),("movies","Distinct test movies"),("mae","MAE")])}</section>
<section><h2>Uncertainty of the ranking comparison</h2>{_table(uncertainty_rows,[("comparison","Comparison"),("mean_after_minus_before","Mean user NDCG difference"),("lower","95% lower"),("upper","95% upper"),("users","Users")])}<p>Paired bootstrap resamples users and measures conditional test-user variability. It does not include uncertainty from retraining seeds, alternate splits, or model selection. A narrow interval is not evidence of an important practical effect.</p></section>
<section><h2>Figures and interpretation</h2>{figures_html}</section>
<section><h2>Limitations and honest conclusions</h2><ul><li>Observed ratings are selected by user exposure and willingness to rate; missing ratings are not negative labels.</li><li>NDCG ranks each user's held-out rated candidates. It does not measure retrieval from the full unseen catalog.</li><li>A random rating split is a rating-completion experiment, not a causal or future-production evaluation. Temporal splitting is implemented as an optional within-user sensitivity study.</li><li>The compute budget is finite. Curves ending at the maximum epoch do not establish convergence; this is documented rather than hidden.</li><li>One training seed and one split do not establish robustness across initialization or cohorts.</li><li>Metadata gains must be interpreted together with constant-only, year and genre ablations. Improvements are empirical, not guaranteed.</li><li>Feature access uses catalog metadata, including zero-training movies, but never their held-out rating labels.</li><li>Dataset research terms apply; commercial use requires checking the supplied GroupLens license before a future production phase.</li></ul></section>
<section><h2>Reproducibility</h2><p>Runtime: Python {escape(run['python'])}, NumPy {escape(run['numpy'])}, pandas {escape(run['pandas'])}, PyTorch {escape(run['torch'])}; CPU, {run['threads']} threads. Total elapsed: {results['elapsed_seconds']/60:.1f} minutes. Complete configuration and input/split/source hashes are in run_manifest.json and data_manifest.json. Checkpoints use NumPy arrays with allow_pickle=False on load.</p><pre>python -B -m unittest discover -s tests -v\npython run_experiments.py --data-dir ml-32m --output-dir results/ml32m --epochs {run['config']['epochs']} --batch-size {run['config']['batch_size']} --threads {run['threads']}</pre><p>Ratings SHA256: <code>{data['sha256']['ratings.csv']}</code><br>Movies SHA256: <code>{data['sha256']['movies.csv']}</code></p></section>
<footer>References: John Winn et al., Model-Based Machine Learning, Chapter 5 (Making Recommendations). F. Maxwell Harper and Joseph A. Konstan (2015), The MovieLens Datasets: History and Context, DOI 10.1145/2827872. Source methods: <a href="https://www.mbmlbook.com/Recommender.html">MBML Chapter 5</a>; dataset: <a href="https://grouplens.org/datasets/movielens/32m/">MovieLens 32M</a>.</footer>'''
    style='''body{margin:0;background:#f1f5f9;color:#0f172a;font:16px/1.7 system-ui,sans-serif}main{max-width:1120px;margin:auto;background:white;padding:48px}header{border-bottom:4px solid #0284c7;padding-bottom:22px}h1{font-size:36px;line-height:1.2}h2{margin-top:42px;font-size:25px}h3{margin-top:28px}.eyebrow{font-size:12px;letter-spacing:2px;color:#0369a1}table{border-collapse:collapse;width:100%;font-size:12px;margin:20px 0}td,th{border-bottom:1px solid #cbd5e1;text-align:left;padding:9px}th{background:#e0f2fe}figure{margin:30px 0}img{max-width:100%;height:auto}figcaption,footer{font-size:13px;color:#475569}pre{background:#f1f5f9;padding:20px;white-space:pre-wrap}code{overflow-wrap:anywhere}footer{margin-top:40px;border-top:1px solid #cbd5e1;padding-top:20px}@media(max-width:700px){main{padding:18px}table{display:block;overflow-x:auto}h1{font-size:27px}}@media print{body{background:white}main{padding:0}figure,table{break-inside:avoid}h2{break-after:avoid}}'''
    (output/"report.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style><main>{body}</main></html>',encoding="utf-8")
    rows=[]
    for partition in ["validation","test"]:
        for kind,value in results[partition].items():
            for row in value if isinstance(value,list) else [value]: rows.append({"partition":partition,"model":kind,**row})
    import pandas as pd
    pd.DataFrame(rows).to_csv(output/"metrics.csv",index=False)
    return output/"report.html"


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("output_dir",nargs="?",default="results/ml32m")
    generate_report(parser.parse_args().output_dir)
