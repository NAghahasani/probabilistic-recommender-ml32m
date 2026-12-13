"""Validated metrics for explicit MovieLens ratings and per-user ranking.

NDCG uses linear rating gains, matching the original assignment. Predicted-score
ties receive their expected DCG over every permutation of the tied items, so the
answer does not depend on the incoming row order.
"""

import numpy as np
import pandas as pd


def _vector(values, name):
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric one-dimensional array") from exc
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _paired(y_true, y_pred):
    y_true = _vector(y_true, "y_true")
    y_pred = _vector(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    return y_true, y_pred


def _probabilities(values):
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Predicted probabilities must lie between 0 and 1")


def _cutoff(k):
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer")
    return int(k)


def compute_accuracy(y_true_ratings, pred_like_probs, threshold=0.5):
    """Binary accuracy with a like defined as a rating of at least 3.0."""
    y_true, y_pred = _paired(y_true_ratings, pred_like_probs)
    _probabilities(y_pred)
    if not np.isscalar(threshold) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite number between 0 and 1")
    return float(np.mean((y_true >= 3.0) == (y_pred >= threshold)))


def compute_mae(y_true_ratings, y_pred_ratings):
    y_true, y_pred = _paired(y_true_ratings, y_pred_ratings)
    return float(np.mean(np.abs(y_pred - y_true)))


def compute_rmse(y_true_ratings, y_pred_ratings):
    y_true, y_pred = _paired(y_true_ratings, y_pred_ratings)
    errors = np.abs(y_pred - y_true)
    # Scaling avoids overflow when squaring otherwise representable errors.
    scale = float(errors.max())
    return 0.0 if scale == 0 else float(scale * np.sqrt(np.mean((errors / scale) ** 2)))


def compute_brier_score(y_true_ratings, pred_like_probs, threshold=3.0):
    """Mean squared probability error; lower is better, and zero is perfect.

    ``threshold`` defines a positive observed rating (default: rating >= 3.0).
    """
    y_true, y_pred = _paired(y_true_ratings, pred_like_probs)
    _probabilities(y_pred)
    if not np.isscalar(threshold) or not np.isfinite(threshold):
        raise ValueError("threshold must be a finite number")
    return float(np.mean((y_pred - (y_true >= threshold).astype(float)) ** 2))


def _dcg_at_k(scores, k=5):
    k = _cutoff(k)
    scores = _vector(scores, "scores")[:k]
    if (scores < 0).any():
        raise ValueError("NDCG gains must be nonnegative")
    return float(np.sum(scores / np.log2(np.arange(2, len(scores) + 2))))


def _tie_averaged_dcg(gains, predictions, k):
    order = np.argsort(-predictions, kind="stable")
    sorted_predictions = predictions[order]
    sorted_gains = gains[order]
    limit = min(k, len(gains))
    discounts = 1.0 / np.log2(np.arange(2, limit + 2))
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_predictions) != 0) + 1, len(gains)]
    dcg = 0.0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if start >= limit:
            break
        # Include all gains in a tie that crosses k; each is equally likely to
        # occupy one of the surviving top-k positions.
        dcg += float(sorted_gains[start:stop].mean() * discounts[start:min(stop, limit)].sum())
    return dcg


def per_user_ndcg(user_ids, y_true_ratings, pred_scores, k=5):
    """Return a Series of tie-averaged NDCG indexed by userId.

    Users with zero ideal gain are omitted, as in the original implementation.
    An all-zero-gain input raises ValueError because no mean NDCG is defined.
    The candidate set is the supplied rated items, not the entire catalogue.
    """
    k = _cutoff(k)
    y_true, y_pred = _paired(y_true_ratings, pred_scores)
    users = np.asarray(user_ids)
    if users.ndim != 1 or len(users) != len(y_true):
        raise ValueError("user_ids must be one-dimensional and match the rating count")
    if pd.isna(users).any():
        raise ValueError("user_ids must not contain missing values")
    if np.issubdtype(users.dtype, np.number) and not np.isfinite(users).all():
        raise ValueError("user_ids must contain only finite IDs")
    if (y_true < 0).any():
        raise ValueError("NDCG gains must be nonnegative")

    frame = pd.DataFrame({"userId": users, "gain": y_true, "prediction": y_pred})
    results = {}
    for user, group in frame.groupby("userId", sort=False):
        gains = group["gain"].to_numpy()
        ideal = _dcg_at_k(np.sort(gains)[::-1], k)
        if ideal > 0:
            actual = _tie_averaged_dcg(gains, group["prediction"].to_numpy(), k)
            results[user] = float(np.clip(actual / ideal, 0.0, 1.0))
    if not results:
        raise ValueError("NDCG is undefined when every user has zero ideal gain")
    return pd.Series(results, name=f"ndcg@{k}", dtype=float).rename_axis("userId")


def compute_average_ndcg(user_ids, y_true_ratings, pred_scores, k=5):
    """Mean NDCG across users, with equal weight for each eligible user."""
    return float(per_user_ndcg(user_ids, y_true_ratings, pred_scores, k).mean())
