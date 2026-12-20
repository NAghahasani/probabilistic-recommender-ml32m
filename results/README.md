# Experiment Artifact Policy

The `ml32m/` directory contains the completed MovieLens 32M benchmark
artifacts. Only compact, reviewable scientific evidence is tracked in Git:

- Aggregate metrics, validation sweeps, training histories, and learned thresholds.
- Data and run manifests with counts, checksums, split fingerprints, and configuration.
- Diagnostic figures, the offline HTML report, and recorded verification evidence.
- Executed Python source snapshots matching the recorded source hashes.

The data manifest stores aggregate distributions and item frequency counts; it
does not contain individual user-rating rows. `metrics.csv` is an aggregate
summary table rather than the MovieLens ratings dataset, and figures/notebooks
include only small illustrative validation excerpts.

Raw datasets and archives, disk-backed caches, model checkpoints, and all
result NPZ arrays remain local. Per-entity feature/ID mappings
(`feature_schema.json`, `id_maps.npz`), individual prediction exports
(`prediction_examples.json`), and partial progress files are excluded via
`.gitignore` and should not be force-added.

The committed notebooks and HTML report can be read directly without the
ignored files. Retraining, checkpoint loading, and regenerating model-based
examples require the local dataset and generated arrays; follow
[the reproduction guide](../docs/REPRODUCIBILITY.md) to recreate them.