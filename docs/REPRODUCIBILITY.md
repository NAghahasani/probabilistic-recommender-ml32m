# Reproducing the MovieLens 32M study

## Environment

The executed run uses Python 3.13 on Windows and CPU PyTorch. Exact versions are
recorded in results/ml32m/run_manifest.json; requirements-lock.txt records the
installed runtime dependency closure. requirements.txt gives supported major
version ranges. A different CPU, BLAS implementation, operating system, library
release or thread count can produce small numeric changes. The seed and hashes
make the protocol inspectable; they do not promise bitwise identity everywhere. Python source files retain exact line-ending bytes in Git so an ordinary checkout
does not silently alter the executed-source fingerprints.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

For the recorded versions, install requirements-lock.txt instead of the range
file. It was resolved on Windows/Python 3.13 and is not a universal cross-platform
lockfile. Notebook viewing is optional:

```powershell
python -m pip install -r requirements-notebooks.txt
python -m jupyter lab
```

## Data layout

Place the user-supplied extracted benchmark in ml-32m/:

```text
ml-32m/
  ratings.csv
  movies.csv
  checksums.txt
  README.txt
  links.csv       # supplied, unused in this experiment
  tags.csv        # supplied, unused in this experiment
```

The official archive is about 239 MB; the extracted ratings.csv is 877,076,222
bytes. It contains 32,000,204 observations. There are 200,948 users and 87,585
catalog movies. Some catalog movies have no ratings. The loader verifies the
provided MD5 for ratings.csv and movies.csv, records SHA256 fingerprints and
checks the input ordering and content. It does not download or substitute a
smaller dataset. The large data directory and caches are excluded from Git.

References: https://grouplens.org/datasets/movielens/32m/ and the supplied
ml-32m/README.txt. Acknowledge Harper and Konstan (2015), DOI 10.1145/2827872.
The research dataset's commercial-use conditions must be reviewed before a
later production phase; this course experiment makes no commercial deployment.

## Full recorded experiment

From the repository root:

```powershell
python -B -u run_experiments.py --data-dir ml-32m --output-dir results/ml32m --epochs 3 --batch-size 262144 --threads 6
```

The recorded run evaluates T=0,1,2,4,8,16 for binary, ordinal and feature-ordinal
models; three metadata ablations at a validation-selected dimension; an anchored
2D illustration; and an equal-dimension cold-item comparison. Every model sees
the complete training partition. The three-epoch budget is a recorded compute
choice, not a claim of convergence. To study convergence with a larger budget,
use a NEW output directory, for example results/ml32m-extended with --epochs 12.

The default CLI epoch limit is six. The exact command above intentionally
reproduces the three-epoch executed study; do not silently compare runs with
different budgets as if all settings were equal.

An interrupted matching run can reuse completed checkpoints:

```powershell
python -B -u run_experiments.py --data-dir ml-32m --output-dir results/ml32m --epochs 3 --batch-size 262144 --threads 6 --resume
```

Resume verifies configuration, input hashes, split hashes and top-level Python
source hashes. Changed code or a changed configuration requires a fresh output
directory. Completion is indicated by status=complete in run_manifest.json and
results.json, not merely by a partial result or a checkpoint file.

## Disk-backed preparation and memory

large_data.py streams CSV in 250,000-row chunks and builds numeric NumPy memmaps
in .cache/. It avoids materializing Python lists of 32 million row indices.
Split arrays use int32; identifiers in the source must fit the MovieLens int32
schema. Numeric parameters and feature tables remain in memory. Caches and
checkpoints need several GB of free disk space, in addition to the input files.

The first training call packs a globally shuffled training-only table into a
separate disk-backed cache. Later epochs and models read small mixed-user blocks,
shuffle block order and shuffle within each block. This is an I/O optimization;
it does not subsample training observations. The physical batch grouping stays
fixed while its visit order changes across epochs, a documented departure from
an independently reshuffled full index permutation each epoch.

Cache identity includes source fingerprints, split seed, split strategy and any
explicit development subset. Caches are local regenerable files, not trusted
portable artifacts. Do not edit them or share them between different input runs.
If a cache is damaged, remove that specific cache folder and rebuild it after
confirming that the folder is inside this repository's .cache/ directory.

## Small development runs

```powershell
python run_experiments.py --data-dir ml-32m --output-dir results/development-100-users --max-users 100 --traits 0 2 --epochs 2 --batch-size 4096 --skip-anchors --skip-ablations
```

This uses the first 100 source users for development and labels is_full_dataset
as false. It must never be reported as a 32M experiment. First-N sampling is not
a representative population study. The delivered main results use no such cap.

## Optional chronological sensitivity study

```powershell
python run_experiments.py --data-dir ml-32m --output-dir results/ml32m-temporal --split temporal --epochs 3 --batch-size 262144 --threads 6
```

This is an optional separate experiment, not an already-executed result in the
main report. It is chronological within each user, not globally time-disjoint.

## Outputs and provenance

- data_manifest.json: counts, input SHA256, provided MD5 checks, split fingerprints,
  rating histogram and full/subset label.
- run_manifest.json: configuration, source fingerprints, runtime, base Git commit,
  run identity, elapsed time and completion status. The base commit alone does not
  identify uncommitted code; source hashes record the actual executed modules.
- feature_schema.json (local, ignored by Git): ordered movie IDs and feature names.
- id_maps.npz (local, ignored by Git): raw user/movie ID arrays generated by the examples script; index
  positions match checkpoint embedding rows (load with allow_pickle=False).
- source_snapshot/: exact executed Python module bytes matching the manifest,
  preserved so future edits do not erase the numerical implementation history.
- *_history.json: online training NLL, fixed validation-sample NLL and selected epoch.
- checkpoints/*.npz (local, ignored by Git): tensor arrays loaded with allow_pickle=False and strict state
  matching; the feature schema and source model classes are also required.
- results.json: validation sweeps, locked test scores, baselines, cold-item buckets,
  ablations and paired user-bootstrap intervals.
- metrics.csv: tabular export for checking and plotting.
- figures/*.png: presentation-ready figures from the recorded outputs.
- report.html: offline English report with evidence, methods and limitations.

Raw source observations, caches, all result NPZ arrays, feature_schema.json,
prediction_examples.json and partial progress files are excluded from Git.
Recreate these local artifacts by running the training and example-generation
commands with the dataset available. The committed summaries, figures and
notebooks remain readable without them; see [the artifact policy](../results/README.md).

Rebuild figures/report without retraining:

```powershell
python reporting.py results/ml32m
python scripts/generate_examples.py --output-dir results/ml32m
python scripts/polish_figures.py --output-dir results/ml32m
python scripts/summarize_results.py
python scripts/build_notebooks.py
```

The two current notebooks read these artifacts and explain them. They do not
silently retrain 32 million ratings when opened. Historical small-data notebooks
and their original JSON are preserved under legacy/ and are not read by the runner.

## Verification scope

Unit/integration tests cover stable likelihood tails and gradients, ordinal
normalization, threshold ordering, feature ablations, unknown-item prior residuals,
metric input validation, exact tie handling, fast/reference NDCG agreement,
disjoint cached splits, chronological ordering, checksums and checkpoint roundtrip.
CI runs synthetic fixtures; the 32M data and full training are intentionally not
required for unit tests. A full executed run is a separate verification artifact.
