# Chapter 5 Recommender Study - MovieLens 32M

A documented course implementation of the modeling progression in **Chapter 5,
Making Recommendations**, from *Model-Based Machine Learning* by John Winn et al.
The study fits binary probit, ordinal probit and metadata-augmented ordinal
recommenders on the complete user-supplied **MovieLens 32M** dataset.

The immediate goal is the professor's chapter project and a narrated video of at
most 20 minutes. Production deployment is a later phase. Models use **MAP point
estimation**, not the book's expectation-propagation posterior inference.

## Start here

- [Assignment mapping](docs/ASSIGNMENT.md): requested deliverable and chapter coverage.
- [Mathematical methods](docs/METHODS.md): likelihoods, priors, stable numerics and evaluation.
- [Reproduction guide](docs/REPRODUCIBILITY.md): complete commands, data and provenance.
- [Architecture](docs/ARCHITECTURE.md): module responsibilities and data contracts.
- [Testing](docs/TESTING.md): meaningful numerical and integration checks.
- [Presentation guide](docs/PRESENTATION_GUIDE.md): a timed English narration scaffold.
- [Executed results](docs/RESULTS.md): interpretation of the completed 32M study.
- [Offline report](results/ml32m/report.html): generated tables and figures.

## Repository layout

```text
ml-recommender-ch5/
  ml-32m/                       # local supplied dataset; excluded from Git
  large_data.py                 # chunked validation and disk-backed 70/15/15 split
  data_utils.py                 # validated historical 70/30 small-data helper
  models.py                     # binary, ordinal and feature-ordinal models
  features.py                   # deterministic metadata features and ablations
  training.py                   # stable full-batch reference and scalable mini-batches
  metrics.py                    # checked reference metrics, including exact tie averaging
  evaluation.py                 # fast batched inference and large-scale ranking metrics
  run_experiments.py            # sweeps, validation selection and locked test evaluation
  reporting.py                  # English HTML report, figures and CSV export
  part1_binary.ipynb             # EDA, binary model, symmetry and baseline narrative
  part2_stars_features.ipynb     # ordinal, cold items, metadata and limitations narrative
  scripts/generate_examples.py  # validation-only illustrative predictions
  tests/                        # synthetic unit and integration tests
  docs/                         # English course documentation
  results/ml32m/                # executed metrics, provenance, histories and figures
  legacy/                       # original MovieLens Small notebooks and results
  requirements*.txt             # runtime, recorded versions and optional notebooks
```

## Install and verify

From the repository root, on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

The runtime was checked with Python 3.13. requirements-lock.txt records the exact
runtime dependency versions used for the delivered Windows study. See the
reproduction guide for notebook dependencies and portability limits.

## Run the course experiment

Keep ratings.csv, movies.csv, README.txt and checksums.txt in ml-32m/. The official
archive is approximately 239 MB; extracted ratings.csv is approximately 877 MB.
No external download or smaller substitute is used by the runner.

```powershell
python -B -u run_experiments.py --data-dir ml-32m --output-dir results/ml32m --epochs 3 --batch-size 262144 --threads 6
python scripts/generate_examples.py --output-dir results/ml32m
python scripts/polish_figures.py --output-dir results/ml32m
python scripts/summarize_results.py
python scripts/build_notebooks.py
python scripts/verify_artifacts.py
```

The first preparation verifies checksums and creates disk-backed caches. The full
run evaluates T in {0,1,2,4,8,16}, metadata ablations and an anchored 2D illustration.
The recorded three-epoch budget is explicit; longer training uses a new output
directory. Every included model visits every training observation each epoch.

To resume an interrupted **identical** run, append --resume. An incompatible
configuration or source fingerprint is rejected. Use a fresh output directory
for any new configuration. Local checkpoints are excluded from Git but are
created during the run; the JSON metrics and report remain inspectable without
loading them. The full-data run is complete only when its manifest says complete.

To regenerate the report from completed artifacts:

```powershell
python reporting.py results/ml32m
```

The current notebooks explain and display saved 32M artifacts. The original
small-data notebooks are preserved under legacy/ and are never silently mixed
with new results.

## Git contents

Git includes source code, tests, English documentation, executed notebooks and
the compact experiment evidence described in [results/README.md](results/README.md).
Raw datasets and archives, caches, model arrays, per-entity ID/feature mappings
and individual prediction JSON exports stay local through .gitignore. Aggregate
metrics.csv exports are intentionally tracked; they are experiment summaries.
The notebooks and offline report can be read without the local dataset or weights.

## Scientific scope

- Seeded per-user 70/15/15 train/validation/test split; dimension selection uses
  validation NDCG@5, and test is evaluated after selection is locked.
- NDCG uses linear star gains, exact predicted-score tie averaging, and each
  user's held-out rated candidates. It is not full-catalog retrieval evaluation.
- MAE of expected ratings, MAE of medians, RMSE, binary accuracy, NLL, Brier score
  and reliability diagrams provide complementary views.
- Cold-item strata use training counts only and report both rating and movie counts.
- A paired user bootstrap describes test-user sampling uncertainty conditional on
  one fitted seed and split. It is not a repeated-training confidence guarantee.
- MAP priors, threshold assumptions, limited epoch budget and differences from
  the book are documented. No claim of convergence or exact EP reproduction is made.

## References and dataset terms

- [Model-Based Machine Learning, Chapter 5](https://www.mbmlbook.com/Recommender.html).
- [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/).
- F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History
  and Context*. ACM TiiS 5(4), 19. DOI: [10.1145/2827872](https://doi.org/10.1145/2827872).

The supplied ml-32m/README.txt (also preserved as docs/DATASET_README.txt) contains the dataset's research-use conditions,
including its commercial-use restriction. Dataset terms must be resolved before
any later commercial product. This repository does not grant a new data license.
