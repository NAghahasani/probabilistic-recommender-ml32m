# Executed MovieLens 32M results

## Provenance and scope

The run used all **32,000,204 ratings** from **200,948 users**, with **87,585 catalog movies** (84,432 actually rated). Both provided rating/movie CSV MD5 checks passed.

Training / validation / test counts are **22,310,197 / 4,708,306 / 4,981,701**. The split is per-user random, seed 42. The configured budget was at most 3 epochs per model, batch size 262,144, learning rate 0.02, and 6 CPU threads.

These are MAP, observed-rating-completion results. They are not an exact reproduction of the book's EP posteriors, not results from the old Small dataset, and not a full-catalog online recommendation evaluation.

## Validation sweep

Dimension selection uses complete seen-validation NDCG@5; the best epoch uses validation-sample NLL.

| Model | T | Epoch | Accuracy | Expected-star MAE | Median MAE | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| binary | 0 | 3 | 0.84880 | not defined | not defined | 0.89748 |
| binary | 1 | 3 | 0.85324 | not defined | not defined | 0.90209 |
| binary | 2 | 3 | 0.85658 | not defined | not defined | 0.90662 |
| binary | 4 | 3 | 0.85886 | not defined | not defined | 0.90855 |
| binary | 8 | 3 | 0.86112 | not defined | not defined | 0.91078 |
| binary | 16 | 3 | 0.86206 | not defined | not defined | 0.91208 |
| ordinal | 0 | 3 | 0.84651 | 0.64953 | 0.62917 | 0.90296 |
| ordinal | 1 | 3 | 0.85210 | 0.63370 | 0.61305 | 0.90734 |
| ordinal | 2 | 3 | 0.85505 | 0.62138 | 0.60056 | 0.91483 |
| ordinal | 4 | 3 | 0.85748 | 0.61203 | 0.59094 | 0.91947 |
| ordinal | 8 | 3 | 0.86010 | 0.60118 | 0.57961 | 0.92478 |
| ordinal | 16 | 3 | 0.86218 | 0.59300 | 0.57106 | 0.92813 |
| feature_ordinal | 0 | 3 | 0.84657 | 0.64846 | 0.62852 | 0.90283 |
| feature_ordinal | 1 | 3 | 0.84853 | 0.64407 | 0.62442 | 0.90568 |
| feature_ordinal | 2 | 3 | 0.85353 | 0.62553 | 0.60505 | 0.91270 |
| feature_ordinal | 4 | 3 | 0.85665 | 0.61313 | 0.59243 | 0.91886 |
| feature_ordinal | 8 | 3 | 0.86014 | 0.59943 | 0.57824 | 0.92458 |
| feature_ordinal | 16 | 3 | 0.86252 | 0.58991 | 0.56851 | 0.92824 |

## Locked test comparison

| Model | Selected T | Accuracy | Expected-star MAE | Median MAE | RMSE | NDCG@5 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| binary | 16 | 0.86333 | not defined | not defined | not defined | 0.90495 | 0.09978 |
| ordinal | 16 | 0.86344 | 0.59546 | 0.57327 | 0.78686 | 0.92213 | 0.10160 |
| feature_ordinal | 16 | 0.86368 | 0.59213 | 0.57051 | 0.78411 | 0.92238 | 0.10132 |

Always-like accuracy on the same seen-test rows is **0.82330**. The selected binary model changes accuracy by **+4.003 percentage points**. This baseline uses no movie differentiation and is shown to expose imbalance, not as a fitted model.

## Is the gain from latent traits visible?

- binary: selected T=16; validation NDCG changes from 0.89748 at T=0 to 0.91208, a difference of +0.01460.
- ordinal: selected T=16; validation NDCG changes from 0.90296 at T=0 to 0.92813, a difference of +0.02517.
- feature_ordinal: selected T=16; validation NDCG changes from 0.90283 at T=0 to 0.92824, a difference of +0.02541.

## Cold-item comparison at equal dimension

Both models below use **T=16**. Errors cover the same all-test observations and are stratified using training counts only.

| Train ratings per movie | Test ratings | Distinct test movies | Plain ordinal MAE | Metadata ordinal MAE | Change (metadata - plain) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 4192 | 3746 | 0.77662 | 0.73340 | -0.04322 |
| 1 | 4369 | 3634 | 0.73422 | 0.68438 | -0.04984 |
| 2-7 | 20253 | 12858 | 0.71532 | 0.66549 | -0.04983 |
| 8+ | 4952887 | 29028 | 0.59485 | 0.59175 | -0.00310 |

Negative MAE changes favor metadata. A zero-training item is still a known catalog movie with metadata and a known user; this is not a new-user experiment.

## Metadata ablations (validation only)

| Features | T | Feature columns | MAE | NDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| constant_only | 16 | 1 | 0.59569 | 0.92679 |
| constant_year | 16 | 16 | 0.59401 | 0.92714 |
| constant_genres | 16 | 20 | 0.59132 | 0.92812 |
| constant_year_genres | 16 | 35 | 0.58991 | 0.92824 |

Combined metadata versus constant-only changes validation NDCG by **+0.00145** and expected-star MAE by **-0.00579**. These are descriptive effects at the fixed selected dimension. Year and genre do not need to help equally, and no favorable effect is assumed in advance.

## Paired user-bootstrap differences

Intervals below describe test-user sampling conditional on this fitted split and seed.

- ordinal_minus_binary: mean user NDCG difference **+0.017184**, 95% percentile interval **[+0.016940, +0.017422]**, 200,948 paired users and 1000 resamples.
- feature_ordinal_minus_ordinal: mean user NDCG difference **+0.000247**, 95% percentile interval **[+0.000088, +0.000412]**, 200,948 paired users and 1000 resamples.

## Practical size of the metadata effect

On the locked seen-test comparison, metadata changes NDCG@5 by **+0.000247** and expected-star MAE by **-0.00333 stars**. The NDCG effect is small. Its conditional user-bootstrap interval excludes zero in this run. Statistical uncertainty and practical importance are separate questions; do not describe the result as a universal ranking improvement. The cold-item error reductions and ablation table explain where metadata helps.

Validation and test use the same floor-rounded per-user protocol, but the remainder makes the test candidate lists slightly larger on average. Their absolute NDCG values should not be treated as a pure overfitting diagnostic; compare models on matched candidates within each partition.

## Optimization evidence

- binary, T=16: validation-sample NLL changes from 0.34340 to 0.32455; selected epoch 3 of 3 executed epochs.
- ordinal, T=16: validation-sample NLL changes from 1.75892 to 1.70618; selected epoch 3 of 3 executed epochs.
- feature_ordinal, T=16: validation-sample NLL changes from 1.74484 to 1.70202; selected epoch 3 of 3 executed epochs.

**Budget-bound selections:** binary, ordinal, feature_ordinal. Their best epoch is at the configured limit. This leaves convergence and the effect of more training unresolved; do not describe these curves as proof of convergence.

## Interpretation and limitations

1. The result supports only the effects visible in the tables; a sophisticated model is not automatically better on every metric.
2. Binary and ordinal NLLs score different target spaces and cannot be directly compared as one task.
3. Median and mean decisions target different losses; report both rather than selecting a test-favored decision rule after the fact.
4. One seed and one split do not establish retraining robustness. The bootstrap does not solve this limitation.
5. Ratings are selected by exposure and willingness to rate. A random split does not establish future behavior or causal user benefit.
6. NDCG candidates are the user's held-out observed items; it does not measure retrieval over every unseen catalog movie.
7. MAP omits posterior uncertainty. The two-dimensional figure's popularity filter is not uncertainty quantification.
8. The qualitative heatmaps are validation-only illustrations, not a second test-selection procedure.

Total experiment elapsed time: **28.6 minutes**. See the generated report, metrics.csv, histories and manifests for auditable values.

## Suggested final spoken conclusion

Our experiment demonstrates the chapter's progression from binary preferences to ordinal stars and metadata-dependent priors on a much larger benchmark. We report the observed gains and any failures relative to baselines, retain an untouched final test, and document the approximation and compute limits. The next scientific steps are additional training budgets, repeated seeds and a chronological sensitivity study. Production design follows after the course video is recorded and submitted.
