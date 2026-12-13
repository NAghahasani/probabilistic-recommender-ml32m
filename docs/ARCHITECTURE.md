# Course-oriented modular architecture

The repository uses small flat Python modules so the mathematical progression
remains easy to follow during a 20-minute course presentation. It is not a web
service or a generic multi-tenant product framework.

```text
MovieLens CSVs
    -> large_data.prepare_data       validation, hashes, disk-backed split
    -> features.build_movie_features constant / year / genre schema
    -> models                       binary / ordinal / feature ordinal
    -> training.fit_minibatch        train only, validation epoch selection
    -> evaluation                    batched predictions and test metrics
    -> run_experiments               sweeps, locked selection, ablations
    -> reporting                     offline report, figures and CSV
    -> notebooks                     explanation and presentation
```

## Module contracts

| Module | Main interface | Responsibility |
| --- | --- | --- |
| large_data.py | prepare_data(data_dir, seed=42, strategy="random", max_users=None) | Return PreparedData with arrays and provenance; full 32M path |
| data_utils.py | load_and_split_data(data_dir="data", train_ratio=.7, seed=42) | Validated original 70/30 helper for historical small experiments |
| features.py | build_movie_features(movies, include_year=True, include_genres=True, include_constant=True) | Deterministic FeatureData with matrix, names and sorted movie IDs |
| models.py | BinaryRecommender / OrdinalRecommender / FeatureOrdinalRecommender | Affinity, stable likelihood, predictions and explicit Gaussian penalties |
| training.py | fit_model(...) | Historical full-batch reference for small fixtures |
| training.py | fit_minibatch(model, data, ...) | Complete-data bounded-memory training and validation-state restoration |
| metrics.py | compute_accuracy, compute_mae, compute_rmse, compute_brier_score, per_user_ndcg | Checked reference metric APIs |
| evaluation.py | predict, summarize_predictions, cold_start_table, fast_user_ndcg, bootstrap_difference | Batched inference and large-scale evaluation |
| run_experiments.py | main(argv=None) | CLI, identity checks, controlled experiments and NumPy checkpoints |
| reporting.py | generate_report(output_dir) | Build presentation figures and an English report from executed artifacts |

## Indexing and feature semantics

Raw MovieLens user and movie IDs are positive identifiers, not embedding offsets.
PreparedData.users and items are zero-based int32 indices. user_ids maps user
indices back to source IDs; movies sorted by movieId defines the movie-index map.
All catalog movies have indices, including movies with zero training observations.

Model methods accept batches of integer user/movie indices. Feature model methods
receive the FULL feature matrix with shape (number_of_catalog_movies, feature_dim)
and gather rows internally by movie index. Training targets are float 0/1 for
binary models and integer classes 0..9 for ordinal models. Half-star ratings are
converted by class=2*rating-1. Plain models accept features=None.

No model reads CSV files. No metric trains parameters. No feature builder reads
rating targets. Reporting reads completed JSON artifacts and saved illustration
arrays. These boundaries allow mathematical checks without the full benchmark.

## Preserved learning history

legacy/ contains the original notebooks and small-data result JSON for reference.
The current top-level notebooks describe and visualize the 32M artifacts. Existing
small-data numbers are not mixed with the new split or the new dataset.

## Future work after course completion

A later production phase can add data adapters, artifact lifecycle, ranking serving,
unknown-user/new-item policies, access control, monitoring and temporal online
validation. Those require a selected audience and product contract. They are not
presented as completed by this course refactor.
