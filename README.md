# Probabilistic Recommender System (Matchbox) — MovieLens 32M

A scalable PyTorch implementation and empirical study of the probabilistic
recommender progression from **Chapter 5 (*Making Recommendations*)** of
*Model-Based Machine Learning* (John Winn et al.). This repository evaluates
binary probit, ordinal probit, and metadata-augmented ordinal matrix
factorization models on the full **MovieLens 32M** benchmark (32,000,204
ratings, 200,948 users, 87,585 catalog movies).

All models are trained using scalable mini-batch **Maximum A Posteriori (MAP)**
estimation with Gaussian priors rather than the textbook's full
Expectation Propagation (EP) posterior inference; this approximation and its
implications are documented explicitly throughout the analysis.

## Key Results (Locked Test Set, MovieLens 32M)

Models were tuned over latent dimensions $T \in \{0, 1, 2, 4, 8, 16\}$ on a
seeded per-user 70/15/15 split (22.31M train / 4.71M validation / 4.98M test).
Best dimensions were selected strictly via validation `NDCG@5` before
evaluating on the locked test partition.

| Model | Selected $T$ | Accuracy | Expected MAE | Median MAE | RMSE | NDCG@5 | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Always-Like Baseline | — | 0.82330 | — | — | — | — | — |
| Binary Probit | 16 | 0.86333 | — | — | — | 0.90495 | 0.09978 |
| Ordinal Probit | 16 | 0.86344 | 0.59546 | 0.57327 | 0.78686 | 0.92213 | 0.10160 |
| Metadata-Augmented Ordinal | 16 | **0.86368** | **0.59213** | **0.57051** | **0.78411** | **0.92238** | 0.10132 |

### Cold-Start Item Analysis (All Test Ratings, $T = 16$)

| Train Ratings per Movie | Test Ratings | Distinct Movies | Plain Ordinal MAE | Metadata Ordinal MAE | Delta (MAE) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 4,192 | 3,746 | 0.77662 | **0.73340** | -0.04322 |
| **1** | 4,369 | 3,634 | 0.73422 | **0.68438** | -0.04984 |
| **2–7** | 20,253 | 12,858 | 0.71532 | **0.66549** | -0.04983 |
| **8+** | 4,952,887 | 29,028 | 0.59485 | **0.59175** | -0.00310 |

## Documentation

- [Mathematical methods](docs/METHODS.md): likelihoods, priors, numerically stable objectives, and evaluation protocols.
- [Executed results](docs/RESULTS.md): full validation sweeps, ablations, paired user-bootstrap intervals, and limitations.
- [Architecture](docs/ARCHITECTURE.md): module responsibilities and data contracts.
- [Reproducibility guide](docs/REPRODUCIBILITY.md): end-to-end commands, checksums, and provenance verification.
- [Testing](docs/TESTING.md): unit and integration verification checks.
- [Offline HTML report](results/ml32m/report.html): generated summary tables and diagnostic figures.

## Repository Layout

```text
.
├── ml-32m/                       # Local MovieLens 32M dataset (excluded from Git)
├── large_data.py                 # Chunked validation and disk-backed 70/15/15 split
├── data_utils.py                 # Reproducible 70/30 small-data helper
├── models.py                     # Binary, ordinal, and feature-ordinal PyTorch models
├── features.py                   # Deterministic metadata features (year bins, genres) & ablations
├── training.py                   # Full-batch reference and scalable mini-batch trainers
├── metrics.py                    # Reference metrics, including exact tie-averaged NDCG@5
├── evaluation.py                 # Batched inference and large-scale ranking evaluation
├── run_experiments.py            # Dimension sweeps, validation selection, and locked test runs
├── reporting.py                  # HTML report, figures, and CSV summary generator
├── part1_binary.ipynb            # EDA, binary model, symmetry breaking, and calibration analysis
├── part2_stars_features.ipynb    # Ordinal stars, cold-start diagnosis, ablations, and limitations
├── scripts/                      # Artifact verification, figure polishing, and notebook builders
├── tests/                        # Synthetic unit and integration test suite
├── docs/                         # Methodology, architecture, reproducibility, and results docs
├── results/ml32m/                # Executed metrics, manifests, histories, and figures
├── legacy/                       # Initial MovieLens Latest Small notebooks and baseline results
└── requirements*.txt             # Runtime, locked versions, and optional notebook dependencies
```

## Installation and Verification

From the repository root (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

The runtime was verified on Python 3.13. `requirements-lock.txt` records the
exact dependency versions used to produce the benchmark artifacts. See
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for notebook dependencies
and environment details.

## Running the Benchmark

Download and extract the official [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/)
archive (~239 MB; extracted `ratings.csv` ~877 MB) so that `ratings.csv`,
`movies.csv`, `README.txt`, and `checksums.txt` reside in `ml-32m/`.

```powershell
python -B -u run_experiments.py --data-dir ml-32m --output-dir results/ml32m --epochs 3 --batch-size 262144 --threads 6
python scripts/generate_examples.py --output-dir results/ml32m
python scripts/polish_figures.py --output-dir results/ml32m
python scripts/summarize_results.py
python scripts/build_notebooks.py
python scripts/verify_artifacts.py
```

The initial pass verifies input MD5 checksums and constructs disk-backed split
caches. The full suite sweeps $T \in \{0, 1, 2, 4, 8, 16\}$, runs metadata
ablations (`constant`, `year`, `genres`, combined), and fits a separate
anchored 2D model for symmetry-breaking visualization. Every model processes
all training observations in each epoch.

- Append `--resume` to continue an interrupted **identical** run (incompatible
  configs or source fingerprints are rejected).
- Use a fresh `--output-dir` for different epoch budgets or hyperparameters.
- To regenerate only the HTML report and tables from completed artifacts:

```powershell
python reporting.py results/ml32m
```

## Repository Contents & Artifact Policy

Git tracks source code, automated tests, documentation, executed notebooks, and
compact scientific evidence as detailed in [results/README.md](results/README.md).
The initial exploratory implementation on MovieLens Latest Small is archived
separately under [legacy/](legacy/) and is never mixed with the 32M benchmark
results.

Raw datasets, disk caches, model checkpoints, NPZ arrays, per-entity ID/feature
mappings, and per-user prediction exports remain local via `.gitignore`.
Committed notebooks and the offline HTML report can be inspected directly
without downloading the dataset or checkpoints.

## Scientific Scope & Limitations

- **Evaluation protocol:** Seeded per-user 70/15/15 split; latent dimension is
  selected on complete seen-validation `NDCG@5`, and test metrics are computed
  once after locking all choices.
- **Ranking metric scope:** `NDCG@5` uses linear star gains with exact
  predicted-score tie averaging over each user's held-out rated items (observed
  rating completion, not full-catalog retrieval).
- **Complementary metrics:** Reports expected-star MAE, predictive-median MAE,
  RMSE, binary accuracy, NLL, Brier score, and test reliability (calibration)
  curves.
- **Cold-start scope:** Item strata use training-count buckets only (`0`, `1`,
  `2–7`, `8+`) for known users and catalog items with metadata; new-user cold
  start is out of scope.
- **Uncertainty bounds:** Paired user-bootstrap intervals capture test-user
  sampling variability conditional on a single fitted seed and split, not
  retraining variance across seeds.
- **Inference & budget:** Uses MAP point estimation (no epistemic posterior
  variance) under an explicit 3-epoch CPU budget; no claim of full convergence
  or exact EP reproduction is made.

## References & Dataset Terms

- John Winn, Christopher M. Bishop, Thomas Diethe, John Guiver, and Yordan Zaykov.
  [*Model-Based Machine Learning*, Chapter 5: Making Recommendations](https://www.mbmlbook.com/Recommender.html).
- [MovieLens 32M Dataset (GroupLens)](https://grouplens.org/datasets/movielens/32m/).
- F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets:
  History and Context*. ACM TiiS 5(4), 19. DOI: [10.1145/2827872](https://doi.org/10.1145/2827872).

MovieLens 32M is governed by GroupLens's research-use terms (preserved in
`docs/DATASET_README.txt`), including restrictions on commercial use. This
repository contains source code and aggregate experimental summaries only and
does not redistribute or re-license the dataset.

## Contributors

- **Narjes Aghahasani** ([@NAghahasani](https://github.com/NAghahasani))
- **Mohammad Javad [Last Name]** ([@mjavadzare](https://github.com/mjavadzare))

## License

This project's source code is released under the [MIT License](LICENSE).