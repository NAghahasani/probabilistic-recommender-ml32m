"""Batched prediction, vectorized ranking metrics and user-level uncertainty."""

import numpy as np
import torch

from models import BinaryRecommender
from training import tensor_batch


def fast_user_ndcg(users, ratings, scores, k=5):
    """Linear-gain NDCG with tie averaging, returned in sorted user order.

    All candidate items are supplied held-out rated items. Sorting is O(n log n)
    and reductions operate on NumPy arrays instead of a DataFrame per user.
    """
    users, ratings, scores = np.asarray(users), np.asarray(ratings), np.asarray(scores)
    if (users.ndim != 1 or ratings.shape != users.shape or scores.shape != users.shape
            or not len(users) or not np.isfinite(ratings).all() or not np.isfinite(scores).all()
            or (ratings < 0).any() or not isinstance(k, int) or k < 1):
        raise ValueError("Expected finite matching vectors, nonnegative gains and positive k")
    unique, counts = np.unique(users, return_counts=True)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    ranks = np.arange(len(users)) - np.repeat(offsets, counts)
    discounts = np.where(ranks < k, 1 / np.log2(ranks + 2), 0)
    ideal_order = np.lexsort((-ratings, users))
    ideal = np.add.reduceat(ratings[ideal_order] * discounts, offsets)
    order = np.lexsort((-scores, users))
    ranked_users, ranked_scores = users[order], scores[order]
    starts = np.r_[0, np.flatnonzero((ranked_users[1:] != ranked_users[:-1]) |
                                   (ranked_scores[1:] != ranked_scores[:-1])) + 1]
    sizes = np.diff(np.r_[starts, len(users)])
    means = np.add.reduceat(ratings[order].astype(float), starts) / sizes
    tied_discounts = np.add.reduceat(discounts, starts)
    group_users = ranked_users[starts]
    user_starts = np.r_[0, np.flatnonzero(group_users[1:] != group_users[:-1]) + 1]
    actual = np.add.reduceat(means * tied_discounts, user_starts)
    valid = ideal > 0
    return unique[valid], np.clip(actual[valid] / ideal[valid], 0, 1)


def predict(model, data, indices, *, features=None, batch_size=131072):
    """Return expected stars/like scores, medians, probabilities and NLL per row."""
    binary = isinstance(model, BinaryRecommender)
    n = len(indices)
    out = {name: np.empty(n, dtype=np.float32) for name in ["scores", "like_probs", "nll"]}
    if not binary:
        out["median"] = np.empty(n, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start+batch_size, n)
            u, m, y = tensor_batch(data, indices[start:stop], binary)
            out["nll"][start:stop] = -model.log_likelihood(u, m, y, features).numpy()
            if binary:
                probabilities = model(u, m).numpy()
                out["scores"][start:stop] = probabilities
                out["like_probs"][start:stop] = probabilities
            else:
                probabilities = model.class_probs(u, m, features)
                out["scores"][start:stop] = (probabilities * model.rating_values).sum(1).numpy()
                median_indices = (probabilities.cumsum(1) < .5).sum(1).clamp_max(9)
                out["median"][start:stop] = model.rating_values[median_indices].numpy()
                out["like_probs"][start:stop] = probabilities[:, 5:].sum(1).numpy()
    return out


def summarize_predictions(data, indices, predictions):
    users, ratings = data.users[indices], data.ratings[indices]
    user_ids, ndcgs = fast_user_ndcg(users, ratings, predictions["scores"])
    scores, probabilities = predictions["scores"], predictions["like_probs"]
    metrics = {"rows": len(indices), "users": len(user_ids), "ndcg5": float(ndcgs.mean()),
               "accuracy": float(((ratings >= 3) == (probabilities >= .5)).mean()),
               "brier": float(np.square(probabilities - (ratings >= 3)).mean()),
               "nll": float(np.mean(predictions["nll"], dtype=np.float64))}
    if "median" in predictions:
        metrics.update(mae=float(np.abs(scores-ratings).mean()),
                       median_mae=float(np.abs(predictions["median"]-ratings).mean()),
                       rmse=float(np.sqrt(np.square(scores-ratings).mean())))
    return metrics, (user_ids, ndcgs)


def cold_start_table(data, indices, predictions):
    counts = data.train_item_counts[data.items[indices]]
    result = []
    for name, mask in [("0", counts == 0), ("1", counts == 1),
                       ("2-7", (counts >= 2) & (counts <= 7)), ("8+", counts >= 8)]:
        row = {"bucket": name, "rows": int(mask.sum()),
               "movies": int(np.unique(data.items[indices][mask]).size)}
        row["mae"] = float(np.abs(predictions["scores"][mask] - data.ratings[indices][mask]).mean()) if mask.any() else None
        result.append(row)
    return result


def bootstrap_difference(before, after, seed=42, draws=2000):
    """Paired user bootstrap of the mean after-before difference (95% interval)."""
    differences = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if differences.ndim != 1 or not len(differences) or not np.isfinite(differences).all():
        raise ValueError("Expected finite matching user-level observations")
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    # Bound temporary allocation even for 200k users.
    for i in range(draws):
        estimates[i] = differences[rng.integers(len(differences), size=len(differences))].mean()
    return {"mean_after_minus_before": float(differences.mean()),
            "ci95": np.quantile(estimates, [.025, .975]).tolist(),
            "unit": "user", "users": len(differences), "draws": draws, "seed": seed}
