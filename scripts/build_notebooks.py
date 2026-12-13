"""Build and execute lightweight presentation notebooks from a completed run.

Execution uses normal Python plus Matplotlib capture; it does not require a
Jupyter kernel merely to verify the artifact-reading cells. These notebooks do
not retrain models. Use run_experiments.py for model training.
"""
from pathlib import Path
import base64
import contextlib
import hashlib
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def markdown(text):
    text=text.replace(chr(92)*2,chr(92))
    return {"cell_type":"markdown","metadata":{},"source":text.splitlines(keepends=True)}


def code(text):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":text.splitlines(keepends=True)}


SETUP="""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "run_experiments.py").exists():
    raise RuntimeError("Open this notebook from the repository root.")
RESULTS = ROOT / "results" / "ml32m"
run = json.loads((RESULTS / "run_manifest.json").read_text(encoding="utf-8"))
data = json.loads((RESULTS / "data_manifest.json").read_text(encoding="utf-8"))
results = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
assert run["status"] == "complete", "Run is incomplete; do not present partial results."
assert data["is_full_dataset"], "This notebook presents the full-data study."
pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 140)

def show_figure(name):
    path = RESULTS / "figures" / (name + ".png")
    if not path.exists():
        print("Optional illustration not generated:", name)
        return
    image = plt.imread(path)
    plt.figure(figsize=(12, max(4, image.shape[0] / image.shape[1] * 12)))
    plt.imshow(image)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

print(f"MovieLens 32M: {data['used_rows']:,} ratings, {data['users']:,} users, {data['catalog_movies']:,} catalog movies")
print("Split:", data["split_counts"])
print("Checksum checks:", data["provided_md5_verified"])
print("Run identity:", run["identity_sha256"])
"""


def part1():
    return [
        markdown("""# Part 1 - From movie ratings to binary recommendations

**Course project: Model-Based Machine Learning, Chapter 5.**

This notebook explains the executed **MovieLens 32M** study. It reads versioned
experiment artifacts; it does not silently retrain 32 million observations.
Run `python run_experiments.py --help` for training options. See
`docs/ASSIGNMENT.md`, `docs/METHODS.md` and `docs/REPRODUCIBILITY.md`.

The goal is to explain model assumptions, evaluation and limitations in a
20-minute video. Add the real team members to the recorded introduction.
"""),
        code(SETUP),
        markdown("""## 1. Understand the observations

Users choose which movies to watch and rate. Missing ratings are not dislikes.
Whole-star and half-star frequencies differ, and the rating distribution is
imbalanced. Movie coverage is long-tailed. The dataset is the user-supplied
MovieLens 32M benchmark, rather than the old Latest Small sample.
"""),
        code('show_figure("rating_distribution")\nshow_figure("long_tail")\n'),
        markdown(r"""## 2. Make the assumptions explicit

For user $u$ and movie $i$, affinity is

$$a_{ui}=b_u+c_i+\mathbf p_u^\top\mathbf q_i.$$

Each user and movie has a continuous latent vector. Trait effects add; tastes
are static and context is omitted. At $T=0$ the biases remain. The model therefore
has a meaningful baseline without latent personalization.

We binarize ratings into like ($r\geq3$) and dislike ($r\leq2.5$). With standard
normal noise, $P(\mathrm{like}\mid a)=\Phi(a)$. Stable training uses
`torch.special.log_ndtr((2*y-1)*affinity)` rather than a clipped probability.

The implementation estimates **MAP parameters**. It does not reproduce the
book's expectation-propagation parameter posteriors. Gaussian penalties encode
priors, but point estimates do not provide epistemic uncertainty.
"""),
        code("""from models import BinaryRecommender
from training import fit_minibatch
print("Shared implementation:", BinaryRecommender.__module__, "and", fit_minibatch.__module__)
print("Training configuration:", run["config"])
print("Exact input fingerprints:", data["sha256"])
"""),
        markdown("""## 3. Baselines and experimental protocol

Each user contributes approximately 70% training, 15% validation and 15% test
ratings, with floor rounding. Every model sees the complete training partition.
Epoch selection uses NLL on a fixed validation sample. Dimension selection uses
the complete seen-validation NDCG@5. Test is evaluated after configurations lock.

Always-like accuracy exposes class imbalance. The global mean and a movie mean
shrunk with ten training pseudo-observations are additional baselines. All their
statistics are fit on training only.
"""),
        code('print(pd.DataFrame(results["baselines"]["validation_seen"]).T.to_string())\n'),
        markdown("""## 4. How many binary traits?

Accuracy thresholds like probabilities at 0.5. NDCG@5 orders each user's held-out
rated candidates, applies linear star gains and logarithmic discount, normalizes
by ideal DCG, then averages over users. Predicted-score ties are averaged exactly.
This measures observed-item ranking, not full-catalog discovery.
"""),
        code('print(pd.DataFrame(results["validation"]["binary"]).to_string(index=False))\nshow_figure("binary_accuracy")\n'),
        code("""binary = pd.DataFrame(results["validation"]["binary"])
plt.figure(figsize=(8,4))
plt.plot(binary.traits, binary.ndcg5, "o-", color="#7c3aed")
plt.xlabel("Number of latent traits")
plt.ylabel("Seen-validation mean user NDCG@5")
plt.title("Binary ranking dimension sweep")
plt.grid(alpha=.2)
plt.tight_layout()
plt.show()
"""),
        markdown("""## 5. Symmetry breaking and movie trait space

Joint rotations/reflections of user and movie vectors preserve dot products.
The book illustrates a two-dimensional model with two movies fixed to (1,0)
and (0,1). The separate anchored run below uses that construction.

We show popular movies for legibility. This is not the book's posterior-variance
filter because MAP does not estimate those variances. Anchors modify this
illustration's model and are not applied to every dimension-comparison run.
"""),
        code('print(results.get("anchors", "Anchored illustration not run"))\nshow_figure("trait_space")\nshow_figure("binary_examples")\n'),
        markdown("""## 6. Locked binary test and probability reliability

The chosen dimension comes from validation only. Reliability compares probability
bins with observed likes without fitting a calibrator on test. The heatmap above
is validation-only and its columns are positions within each user's own list,
not the same global movies in every row.
"""),
        code('print("Selection:", results["selection"]["binary"])\nprint(pd.Series(results["test"]["binary"]).to_string())\nshow_figure("calibration")\n'),
        markdown("""## Transition to Part 2

Binarization discards the difference between three and five stars. The ordinal
extension recovers that information; metadata then addresses low-data movies.
The next notebook tests those extensions and explains where the evidence stops.
"""),
    ]


def part2():
    return [
        markdown("""# Part 2 - Ordinal stars, cold movies and metadata priors

**Course project: Chapter 5, Making Recommendations.**

This notebook continues the executed full-MovieLens-32M study. It reads completed
artifacts produced by `run_experiments.py`; the old small-data results live under
`legacy/` and are never used in these comparisons.
"""),
        code(SETUP),
        markdown(r"""## 1. Extend binary preferences to ordered star ratings

There are ten half-star categories and nine boundaries. Positive softplus gaps
ensure ordering; the threshold for at least three stars is fixed to zero.
For class $k$ and noisy affinity $a+\epsilon$,

$$P(R=k\mid a)=\Phi(\tau_k-a)-\Phi(\tau_{k-1}-a),$$

with infinite exterior boundaries. The implementation uses stable log-CDF and
log-survival differences in float64. It never trains through independently
clamped class probabilities.

The primary prediction is expected stars. A predictive median is also evaluated:
means minimize expected squared loss; medians minimize expected absolute loss.
These statements concern the conditional distribution at the MAP parameters.
"""),
        code('show_figure("thresholds")\nprint(pd.DataFrame(results["validation"]["ordinal"]).to_string(index=False))\n'),
        markdown("""## 2. Compare model families on validation

The same training and validation observations are used for every family.
Dimensions maximize complete seen-validation NDCG@5; epochs minimize fixed-sample
validation NLL. Binary and ordinal NLL values describe different label spaces
and must not be read as the same scoring task.
"""),
        code('show_figure("validation_ndcg")\nshow_figure("validation_mae")\nshow_figure("training_curves")\n'),
        markdown("""## 3. Diagnose cold movies

Group test observations by each movie's number of training ratings: zero, one,
two through seven, or at least eight. Report both the number of rating events
and the number of distinct movies. Compare both models at an equal dimension
so a change of dimension cannot explain this particular contrast.
"""),
        code("""cold = results["cold_start_fixed_traits"]
print("Fixed dimension:", cold["traits"])
for family in ["ordinal", "feature_ordinal"]:
    print("\\n", family)
    print(pd.DataFrame(cold[family]).to_string(index=False))
show_figure("cold_start")
"""),
        markdown(r"""## 4. Predict the movie prior mean using metadata

For known metadata vector $x_i$,

$$\mathbf q_i=W x_i+\delta\mathbf q_i,\qquad
c_i=\mathbf w_b^\top x_i+\delta c_i.$$

The constant, year bins and normalized genre indicators contain no rating
labels. A zero-training movie keeps zero MAP residuals and receives metadata
prior means. The experiment addresses known users and metadata-known catalog
movies; it does not cover arbitrary new users or a deployed live catalog API.

The effective latent prior variance is $1/(\mathrm{reg\_scale}\sqrt T)$.
At reg_scale=5 this differs from the book's unscaled choice. The differences from
EP and the absence of Gaussian threshold priors are documented explicitly.
"""),
        code('print(pd.DataFrame(results["validation"]["feature_ordinal"]).to_string(index=False))\nshow_figure("star_examples")\n'),
        markdown("""## 5. Which metadata group helps?

Constant-only, constant+year, constant+genre, and combined configurations are
compared at a fixed dimension using validation only. The constant changes shared
bias/prior structure; the total feature-model gain cannot automatically be
attributed to release year and genre. Interpret positive or negative ablation
results as observed, without promising that all metadata always helps.
"""),
        code('print(pd.DataFrame(results["ablations"]).T.to_string())\nshow_figure("ablations")\n'),
        markdown("""## 6. Locked test results and paired uncertainty

Test is evaluated after dimension and epoch selection. The paired user bootstrap
resamples the same users across models. Its interval describes test-user sampling
conditional on one fitted seed and split. It does not include retraining-seed or
selection uncertainty and does not by itself establish practical importance.
"""),
        code("""rows = []
for family in ["binary", "ordinal", "feature_ordinal"]:
    rows.append({"model": family, **results["test"][family]})
print(pd.DataFrame(rows).to_string(index=False))
print("\\nPaired user-bootstrap comparisons:")
print(json.dumps(results["uncertainty"], indent=2))
"""),
        markdown("""## 7. Limitations and next research steps

- Selected observed ratings are not representative of all possible movie exposure.
- Held-out-item ranking does not establish full-catalog retrieval performance.
- This random rating-completion protocol is not a future-production evaluation.
- MAP omits the book's parameter uncertainty. Popularity is not posterior confidence.
- One seed and a finite epoch budget leave optimization and robustness uncertain.
- If the validation curve is improving at the budget limit, convergence is unproven.
- Metadata-known cold items do not cover entirely new users.

A chronological sensitivity study and repeated seeds would extend this evidence.
They are available/planned research directions, not results claimed here. The
English report, assignment map and presentation script distinguish completed
software work from the human tasks of recording and submitting the final video.

References: Winn et al., *Model-Based Machine Learning*, Chapter 5; Harper and
Konstan (2015), DOI 10.1145/2827872; the supplied MovieLens 32M README and license.
"""),
    ]


def build(name,cells):
    namespace={"__name__":"__notebook__"}
    count=0
    for cell in cells:
        text="".join(cell["source"])
        cell["id"]=hashlib.sha256(text.encode()).hexdigest()[:12]
        if cell["cell_type"]!="code":continue
        count+=1;cell["execution_count"]=count
        stream=io.StringIO();images=[]
        def capture():
            for number in plt.get_fignums():
                buffer=io.BytesIO()
                plt.figure(number).savefig(buffer,format="png",bbox_inches="tight")
                images.append(base64.b64encode(buffer.getvalue()).decode())
                plt.close(number)
        previous_show=plt.show;plt.show=capture
        try:
            with contextlib.redirect_stdout(stream):
                exec(compile(text,name+f":cell{count}","exec"),namespace)
        finally:
            plt.show=previous_show
        if stream.getvalue(): cell["outputs"].append({"output_type":"stream","name":"stdout","text":stream.getvalue().splitlines(keepends=True)})
        for png in images:
            cell["outputs"].append({"output_type":"display_data","metadata":{},"data":{"image/png":png,"text/plain":["<Matplotlib figure>"]}})
    notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":sys.version.split()[0]},"course_run_identity":namespace["run"]["identity_sha256"]},"nbformat":4,"nbformat_minor":5}
    path=ROOT/name
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding="utf-8")
    print(f"Executed {count} artifact-reading code cells: {name}")


if __name__=="__main__":
    os.chdir(ROOT)
    build("part1_binary.ipynb",part1())
    build("part2_stars_features.ipynb",part2())
