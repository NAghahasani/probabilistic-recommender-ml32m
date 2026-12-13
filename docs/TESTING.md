# Verification and test design

Run from the repository root:

```text
python -B -m unittest discover -s tests -v
```

Tests use Python's standard unittest module and synthetic data. The supplied
MovieLens CSVs are not needed for automated tests. Test files write temporary
fixtures only under .cache/test-tmp/ and verify that cleanup stays inside that
workspace. They release NumPy memmaps before removing files on Windows.

## What is checked

- Binary likelihood at a confidently wrong affinity retains a finite nonzero
  corrective gradient and agrees with a known stable normal-log-CDF value.
- Ordinal probabilities sum to one, predictions stay in the star range, and
  extreme wrong labels or narrow intervals retain finite losses and gradients.
- Ordered thresholds are strictly increasing and the three-star boundary is zero.
- Stable interval likelihood agrees with direct CDF differences where the latter
  are numerically safe.
- Gaussian penalties agree with the declared prior, rather than a second
  implementation of an unrelated regularization convention.
- Feature rows follow movie indices; missing metadata and multi-genre normalization
  behave as documented; target columns cannot change constructed features.
- An unobserved movie's feature residual stays exactly zero during training.
- Hard anchors remain fixed and malformed training inputs are rejected.
- Metrics reject broadcasting, empty vectors, invalid probabilities and nonfinite
  inputs; known values are verified independently.
- Tie averaging is checked against exhaustive permutations for a small ranking,
  including a tie spanning the cutoff.
- The fast vectorized NDCG implementation agrees with the reference implementation
  for unsorted users and tied scores at multiple cutoffs.
- Disk-backed splits are complete, disjoint, reproducible and retain training
  observations for every user. Temporal mode preserves within-user order.
- Source checksum mismatches and duplicate rating pairs are rejected. A subset
  run is explicitly labelled as a subset.
- Checkpoint roundtrip preserves predictions across different inference batch sizes.
- Changing only test labels leaves learned parameters bitwise unchanged on a
  deterministic fixture, guarding against accidental use of test targets in training.
- A simple training fixture lowers the objective; the mini-batch path restores a
  validation-selected state.

## Integration and full-data evidence

A small synthetic end-to-end run exercises all model families, both reporting
paths, metadata ablations, checkpoint reuse and JSON/CSV generation. Its metrics
are development evidence only. The complete 32M run separately records the source
checksums, complete row counts, split fingerprints, runtime configuration and
training histories in results/ml32m/.

CI configuration is provided in .github/workflows/tests.yml. Local tests can be
verified here; a successful hosted GitHub Actions run is not claimed before the
branch is pushed and the workflow actually executes.
