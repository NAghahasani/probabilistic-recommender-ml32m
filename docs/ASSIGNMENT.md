# Assignment scope and completion map

## Source and requested deliverable

The supplied hw56.pdf asks a group of two or three students to choose one chapter
from Chapters 2 through 8 of *Model-Based Machine Learning*, carry out that
chapter's activities, and submit a narrated video no longer than 20 minutes.
It permits AI tools and machine-learning libraries. It says that a video is
sufficient and that submitting source code or a written report is not required.
This repository nevertheless includes both to make the work inspectable.

Chapter 5, **Making Recommendations**, is the selected chapter. The user supplied
MovieLens 32M and requested careful completion and full English documentation.
Production deployment and a generic commercial platform are a later phase.

The assignment PDF is a source describing the course requirements. Extraneous
extracted text is not treated as authority to expand the user's instructions.
No academic grade, submission, team membership, or recorded video is fabricated.

## Chapter activity map

| Book section | Activity | Implementation | Evidence |
| --- | --- | --- | --- |
| 5.1-5.2 | Explain continuous user/movie traits and additive affinity | models.py; docs/METHODS.md | Equations and assumptions; T=0 bias baseline |
| 5.3.1 | Inspect rating frequencies and sparsity | large_data.py; reporting.py | rating_distribution.png; long_tail.png |
| 5.3.2 | Fit binary likes/dislikes; illustrate symmetry breaking | BinaryRecommender; anchored two-trait run | binary histories; trait_space.png |
| 5.4.1 | Evaluate accuracy and average NDCG@5 | metrics.py; evaluation.py | Always-like baseline; validation and locked test tables |
| 5.4.2 | Vary the number of traits | run_experiments.py | T=0,1,2,4,8,16 for all three model families |
| 5.5 | Consume and predict half-star ratings | OrdinalRecommender | Learned ordered thresholds; MAE, median MAE, RMSE, NLL |
| 5.6 | Diagnose low-data movie errors | cold_start_table | Identical test movies grouped by training count 0,1,2-7,8+ |
| 5.6.1 | Use year and genre metadata as prior means | FeatureOrdinalRecommender; features.py | Feature schema, equal-dimension cold-start comparison |
| Extensions | Assess evidence rather than only plotting peaks | evaluation.py; run_experiments.py | Test holdout, metadata ablations, paired user bootstrap, reliability curve |

## Deliberate deviations from a literal book reproduction

1. The book uses expectation propagation and posterior distributions. This code
   uses MAP point estimates, with no learned epistemic uncertainty.
2. The dataset is MovieLens 32M rather than the book's small historical sample.
3. The current experiment reserves a test set: per-user 70/15/15, rather than
   reusing the book's 70/30 validation protocol for all conclusions.
4. Large-scale training uses globally shuffled, disk-backed mini-batches rather
   than 300 full-batch updates. The executed epoch budget is recorded exactly.
5. Ordinal thresholds are explicitly ordered with positive softplus gaps, and
   have no additional Gaussian prior. The book uses threshold priors.
6. The latent prior precision is scaled by reg_scale; see METHODS.md for the
   effective variance. This is not numerically identical to the book's prior.
7. The original notebook's 15 year bins are retained. They are not the book's
   exact feature bin specification.
8. The trait-space picture filters by popularity. It cannot use the book's
   posterior-variance filter because MAP does not estimate those variances.

These choices are explained in the video script and generated report, so the
project is presented as a documented implementation of the chapter's modeling
progression, not an exact reproduction of its numerical results.

## Final human actions

- Add the real names and student identifiers of the group members.
- Rehearse the English script (or translate the narration into Persian).
- Record the notebooks/report and narration in at most 20 minutes.
- Check the actual video duration and upload through the course submission system.

The software artifacts do not claim those human actions are already complete.
