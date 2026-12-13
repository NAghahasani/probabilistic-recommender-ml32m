"""Write an English interpretation from completed results; no invented metrics."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"results/ml32m"


def main():
    r=json.loads((OUTPUT/"results.json").read_text(encoding="utf-8"))
    d=json.loads((OUTPUT/"data_manifest.json").read_text(encoding="utf-8"))
    run=json.loads((OUTPUT/"run_manifest.json").read_text(encoding="utf-8"))
    if run["status"]!="complete" or not d["is_full_dataset"]:
        raise RuntimeError("Only completed full-data results may populate the course summary")
    lines=["# Executed MovieLens 32M results", "", "## Provenance and scope", "",
        f"The run used all **{d['used_rows']:,} ratings** from **{d['users']:,} users**, with **{d['catalog_movies']:,} catalog movies** ({d['rated_movies']:,} actually rated). Both provided rating/movie CSV MD5 checks passed.", "",
        f"Training / validation / test counts are **{d['split_counts']['train']:,} / {d['split_counts']['validation']:,} / {d['split_counts']['test']:,}**. The split is per-user {d['split_strategy']}, seed {d['seed']}. The configured budget was at most {run['config']['epochs']} epochs per model, batch size {run['config']['batch_size']:,}, learning rate {run['config']['lr']}, and {run['threads']} CPU threads.", "",
        "These are MAP, observed-rating-completion results. They are not an exact reproduction of the book's EP posteriors, not results from the old Small dataset, and not a full-catalog online recommendation evaluation.", "",
        "## Validation sweep", "", "Dimension selection uses complete seen-validation NDCG@5; the best epoch uses validation-sample NLL.", "",
        "| Model | T | Epoch | Accuracy | Expected-star MAE | Median MAE | NDCG@5 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for kind,rows in r["validation"].items():
        for row in rows:
            mae=f"{row['mae']:.5f}" if "mae" in row else "not defined"
            median=f"{row['median_mae']:.5f}" if "median_mae" in row else "not defined"
            lines.append(f"| {kind} | {row['traits']} | {row['best_epoch']} | {row['accuracy']:.5f} | {mae} | {median} | {row['ndcg5']:.5f} |")
    lines += ["", "## Locked test comparison", "", "| Model | Selected T | Accuracy | Expected-star MAE | Median MAE | RMSE | NDCG@5 | Brier |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for kind in ["binary","ordinal","feature_ordinal"]:
        row=r["test"][kind]
        vals=[f"{row[name]:.5f}" if name in row else "not defined" for name in ["accuracy","mae","median_mae","rmse","ndcg5","brier"]]
        lines.append("| "+" | ".join([kind,str(row["traits"]),*vals])+" |")
    baseline=r["baselines"]["test_seen"]["always_like"]["accuracy"]
    binary=r["test"]["binary"]["accuracy"]
    lines += ["",f"Always-like accuracy on the same seen-test rows is **{baseline:.5f}**. The selected binary model changes accuracy by **{100*(binary-baseline):+.3f} percentage points**. This baseline uses no movie differentiation and is shown to expose imbalance, not as a fitted model.", "",
        "## Is the gain from latent traits visible?", ""]
    for kind in ["binary","ordinal","feature_ordinal"]:
        rows=r["validation"][kind]
        zero=next((row for row in rows if row["traits"]==0),None)
        best=max(rows,key=lambda row:row["ndcg5"])
        if zero:
            lines.append(f"- {kind}: selected T={best['traits']}; validation NDCG changes from {zero['ndcg5']:.5f} at T=0 to {best['ndcg5']:.5f}, a difference of {best['ndcg5']-zero['ndcg5']:+.5f}.")
    lines += ["", "## Cold-item comparison at equal dimension", "",f"Both models below use **T={r['cold_start_fixed_traits']['traits']}**. Errors cover the same all-test observations and are stratified using training counts only.","", "| Train ratings per movie | Test ratings | Distinct test movies | Plain ordinal MAE | Metadata ordinal MAE | Change (metadata - plain) |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    cold=r["cold_start_fixed_traits"]
    for a,b in zip(cold["ordinal"],cold["feature_ordinal"]):
        numbers=[f"{v:.5f}" if v is not None else "empty bucket" for v in [a["mae"],b["mae"],None if a["mae"] is None or b["mae"] is None else b["mae"]-a["mae"]]]
        lines.append("| "+" | ".join([a["bucket"],str(a["rows"]),str(a["movies"]),*numbers])+" |")
    lines += ["", "Negative MAE changes favor metadata. A zero-training item is still a known catalog movie with metadata and a known user; this is not a new-user experiment.","", "## Metadata ablations (validation only)", "", "| Features | T | Feature columns | MAE | NDCG@5 |", "| --- | ---: | ---: | ---: | ---: |"]
    for name,row in r["ablations"].items():
        lines.append(f"| {name} | {row['traits']} | {row['feature_dim']} | {row['mae']:.5f} | {row['ndcg5']:.5f} |")
    if r["ablations"]:
        full=r["ablations"]["constant_year_genres"];constant=r["ablations"]["constant_only"]
        lines += ["",f"Combined metadata versus constant-only changes validation NDCG by **{full['ndcg5']-constant['ndcg5']:+.5f}** and expected-star MAE by **{full['mae']-constant['mae']:+.5f}**. These are descriptive effects at the fixed selected dimension. Year and genre do not need to help equally, and no favorable effect is assumed in advance."]
    lines += ["", "## Paired user-bootstrap differences", "", "Intervals below describe test-user sampling conditional on this fitted split and seed.", ""]
    for name,row in r["uncertainty"].items():
        lines.append(f"- {name}: mean user NDCG difference **{row['mean_after_minus_before']:+.6f}**, 95% percentile interval **[{row['ci95'][0]:+.6f}, {row['ci95'][1]:+.6f}]**, {row['users']:,} paired users and {row['draws']} resamples.")
    plain=r["test"]["ordinal"]; feature=r["test"]["feature_ordinal"]
    delta=feature["ndcg5"]-plain["ndcg5"]
    interval=r["uncertainty"]["feature_ordinal_minus_ordinal"]["ci95"]
    interval_note="excludes zero" if interval[0]>0 or interval[1]<0 else "includes zero"
    size_note="The NDCG effect is small." if abs(delta)<.001 else "Interpret the effect relative to the matched baselines."
    lines += ["", "## Practical size of the metadata effect", "",
        f"On the locked seen-test comparison, metadata changes NDCG@5 by **{delta:+.6f}** and expected-star MAE by **{feature['mae']-plain['mae']:+.5f} stars**. {size_note} Its conditional user-bootstrap interval {interval_note} in this run. Statistical uncertainty and practical importance are separate questions; do not describe the result as a universal ranking improvement. The cold-item error reductions and ablation table explain where metadata helps.", "",
        "Validation and test use the same floor-rounded per-user protocol, but the remainder makes the test candidate lists slightly larger on average. Their absolute NDCG values should not be treated as a pure overfitting diagnostic; compare models on matched candidates within each partition.", "",
        "## Optimization evidence", ""]
    boundary=[]
    for kind,selection in r["selection"].items():
        path=OUTPUT/f"{kind}_t{selection['traits']}_history.json"
        hist=json.loads(path.read_text(encoding="utf-8"))
        first,last=hist["history"][0],hist["history"][-1]
        lines.append(f"- {kind}, T={selection['traits']}: validation-sample NLL changes from {first['validation_nll']:.5f} to {last['validation_nll']:.5f}; selected epoch {hist['best_epoch']} of {len(hist['history'])} executed epochs.")
        if hist["best_epoch"]==run["config"]["epochs"]:boundary.append(kind)
    if boundary:
        lines += ["", "**Budget-bound selections:** "+", ".join(boundary)+". Their best epoch is at the configured limit. This leaves convergence and the effect of more training unresolved; do not describe these curves as proof of convergence."]
    lines += ["", "## Interpretation and limitations", "",
        "1. The result supports only the effects visible in the tables; a sophisticated model is not automatically better on every metric.",
        "2. Binary and ordinal NLLs score different target spaces and cannot be directly compared as one task.",
        "3. Median and mean decisions target different losses; report both rather than selecting a test-favored decision rule after the fact.",
        "4. One seed and one split do not establish retraining robustness. The bootstrap does not solve this limitation.",
        "5. Ratings are selected by exposure and willingness to rate. A random split does not establish future behavior or causal user benefit.",
        "6. NDCG candidates are the user's held-out observed items; it does not measure retrieval over every unseen catalog movie.",
        "7. MAP omits posterior uncertainty. The two-dimensional figure's popularity filter is not uncertainty quantification.",
        "8. The qualitative heatmaps are validation-only illustrations, not a second test-selection procedure.", "",
        f"Total experiment elapsed time: **{r['elapsed_seconds']/60:.1f} minutes**. See the generated report, metrics.csv, histories and manifests for auditable values.", "",
        "## Suggested final spoken conclusion", "",
        "Our experiment demonstrates the chapter's progression from binary preferences to ordinal stars and metadata-dependent priors on a much larger benchmark. We report the observed gains and any failures relative to baselines, retain an untouched final test, and document the approximation and compute limits. The next scientific steps are additional training budgets, repeated seeds and a chronological sensitivity study. Production design follows after the course video is recorded and submitted.", ""]
    (ROOT/"docs/RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    rows=r["validation"]["binary"]
    export={"dataset":"MovieLens 32M","partition":"validation_seen","run_identity_sha256":run["identity_sha256"],"source_results":"results/ml32m/results.json","traits":[x["traits"] for x in rows],"accuracy":[x["accuracy"] for x in rows],"ndcg5":[x["ndcg5"] for x in rows]}
    (ROOT/"part1_results.json").write_text(json.dumps(export,indent=2),encoding="utf-8")
    print("English results interpretation and provenance-labelled binary export written.")


if __name__=="__main__":main()
