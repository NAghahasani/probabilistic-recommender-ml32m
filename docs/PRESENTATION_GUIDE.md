# Twenty-minute presentation and recording guide

## Purpose

Tell the Chapter 5 modeling story: assumptions, model, observed failure, extension,
evidence and remaining uncertainty. Show the generated report and the two
notebooks. Do not spend the video reading implementation files line by line.
The assignment's duration limit includes introductions and the final summary.
Aim for 18-19 minutes so recording pauses do not take the final file over 20.

## Time plan

| Time | Topic | Visual evidence |
| --- | --- | --- |
| 00:00-00:45 | Team, selected chapter and prediction problem | Report title; real team names added by students |
| 00:45-02:15 | Dataset, imbalance and long tail | Rating histogram; long-tail plot; verified full-data counts |
| 02:15-04:30 | User/movie traits, biases, probit likelihood and MAP | Affinity equation; METHODS.md; explicit MAP-versus-EP distinction |
| 04:30-05:45 | Symmetry and anchored 2D illustration | trait_space.png; two anchor titles |
| 05:45-08:00 | Binary accuracy, baseline and ranking | Binary accuracy figure; validation NDCG curve |
| 08:00-10:30 | Why full ordinal stars help | Threshold figure; ordinal equation; mean versus median |
| 10:30-12:15 | Dimension comparison and locked test results | Validation table; locked test table |
| 12:15-14:30 | Cold-item diagnosis and metadata prior | Equal-T cold-start chart and counts |
| 14:30-16:00 | Which features help? | Constant/year/genre ablation chart; honest positive or negative effects |
| 16:00-17:15 | Reliability and uncertainty | Calibration curve; paired bootstrap interval |
| 17:15-18:30 | Limitations and reproducibility | Finite budget, selected observed ratings, one seed, provenance |
| 18:30-19:15 | Final interpretation and next research question | Actual effect sizes; future temporal/repeated-seed study |

## English narration scaffold

### Opening

"We selected Chapter 5, Making Recommendations, from Model-Based Machine
Learning. Our goal is to connect a probabilistic model to a real rating-prediction
problem and explain why successive model extensions help or fail. We used the
MovieLens 32M dataset supplied with our project. This is a course study; the
production phase is separate."

### Data and task

"The data contain about 32 million explicit ratings. Ratings range from half a
star to five stars, but their distribution is not balanced. People also choose
which films they watch and rate. A missing rating therefore does not mean a
dislike. The long tail shows why many movies have much less information than
popular titles."

"We split each user's ratings into approximately seventy percent training,
fifteen percent validation and fifteen percent test. Validation selects model
dimensions and training epochs; test results are reported after those choices
are locked. This is a random rating-completion experiment, not a simulation of
predicting every future event."

### Binary model

"The affinity combines a user bias, a movie bias and a dot product between their
latent vectors. We add standard normal noise and threshold the result. This gives
a probit probability that the user likes the movie. A like is defined as at least
three stars, matching the book. With zero latent traits, the model retains the
user and movie biases, giving a useful baseline for personalization."

"We estimate MAP parameters. The book uses expectation propagation to maintain
posterior distributions. Our Gaussian penalties encode prior preferences, but
our point estimates do not provide the book's uncertainty about movie positions.
We explicitly document that difference."

### Symmetry

"Rotating or reflecting all latent vectors together preserves dot products. To
illustrate the book's symmetry-breaking construction in two dimensions, we fix
two movies to the coordinate axes. This plot is a separate anchored model, and
we display popular movies for legibility. Popularity is not a posterior confidence
measure."

### Binary results

"Accuracy must be compared to an always-like predictor because the class
frequencies are imbalanced. Ranking provides another view: we order each user's
held-out rated movies and compute NDCG at five. The candidate list consists of
observed held-out items, so this metric does not establish whole-catalog discovery
quality. Here are the actual validation results for zero through sixteen traits."

Read the actual effect relative to T=0 and the always-like baseline from the
report. Do not substitute the original small-data results or the book's numbers.

### Ordinal extension

"Binarization treats three stars and five stars alike, discarding information.
The ordinal model represents all ten half-star levels using nine ordered
boundaries on the same noisy affinity. The boundary for at least three stars is
fixed at zero. Positive softplus gaps guarantee ordering."

"We report expected stars, which are appropriate for expected-score ranking and
squared error. We also evaluate the predictive median because it is optimal for
expected absolute error. Stable log probabilities preserve useful gradients even
for very unlikely observed ratings."

### Selection and test

"The validation NDCG criterion selects one dimension for each family. We then use
those fixed configurations on test data. The reported confidence interval
resamples test users in pairs across models. It measures conditional user-level
variability; it does not include variation from retraining with another seed."

### Cold items and metadata

"We group movies by how many training ratings they have. The zero-count group is
particularly informative because the plain model has no learned item evidence.
The feature model predicts movie trait and bias prior means from release-year
bins and normalized genres, while retaining movie-specific residuals. For an
unobserved training movie, those residuals remain exactly zero."

"The cold-start comparison keeps the latent dimension equal across models. It
covers known users and catalog movies with known metadata but few or no training
ratings. It does not solve every case, such as a completely new user."

### Ablation and closing

"The constant-only baseline matters: adding a constant changes the shared bias
structure even without year or genre information. The ablation compares this
with year, genre and combined metadata. We describe whichever effects actually
appear, including any degradation."

"The main limitations are selected observed ratings, a single training seed,
MAP rather than posterior inference, and a finite CPU training budget. Curves
that improve at the final epoch leave convergence uncertain. The repository
records data and split hashes, exact settings, checkpoints and meaningful tests.
Our next research step would be repeated seeds and a temporal sensitivity study,
followed by production design only after the course submission is complete."

## Recording checklist

1. Replace the title introduction with the real group members and identifiers.
2. Open results/ml32m/report.html locally; keep the notebooks ready for equations.
3. Verify that the report says Full dataset: True and the run manifest says complete.
4. Use the generated final tables; rehearse effect sizes from docs/RESULTS.md.
5. Explain limitations while their relevant result is visible, not only at the end.
6. Record narration and screen at a readable resolution; disable notification popups.
7. Check audio, visible plots, team names and the final video duration.
8. Upload the video through the professor's actual course submission channel.

The guide supports recording; it is not a claim that a video has already been
recorded, submitted or graded.
