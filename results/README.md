# Experiment artifact policy

The `ml32m/` directory contains the completed course experiment. Keep compact,
reviewable scientific evidence in Git:

- Aggregate metrics, validation sweeps, training histories and learned thresholds.
- Data/run manifests with counts, checksums, split fingerprints and configuration.
- Figures, the offline HTML report and recorded verification evidence.
- Exact executed Python source snapshots matching the recorded source hashes.

The data manifest includes aggregate distributions and item frequency counts;
it does not contain the source user-rating rows. `metrics.csv` is a summary
table, not the MovieLens ratings dataset. Figures and notebooks contain selected
illustrative examples for the assignment, not an export of the underlying data.

Keep raw datasets and archives, disk-backed caches, checkpoint weights and all
result NPZ arrays local. Per-entity feature/ID mappings (`feature_schema.json`,
`id_maps.npz`), individual prediction exports (`prediction_examples.json`) and
partial progress files are also ignored. Do not force-add these files.

The committed notebooks and HTML report can be read without the ignored files.
Retraining, checkpoint loading and regenerating model-based examples require
the local dataset and generated arrays. Follow
[the reproduction guide](../docs/REPRODUCIBILITY.md) to recreate them.
