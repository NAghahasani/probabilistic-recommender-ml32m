import numpy as np
import pandas as pd


def compute_accuracy(y_true_ratings, pred_like_probs, threshold=0.5):
    y_true = (np.asarray(y_true_ratings) >= 3.0).astype(int)
    y_pred = (np.asarray(pred_like_probs) >= threshold).astype(int)
    return float(np.mean(y_true == y_pred))


def compute_mae(y_true_ratings, y_pred_ratings):
    y_true = np.asarray(y_true_ratings, dtype=float)
    y_pred = np.asarray(y_pred_ratings, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true)))


def _dcg_at_k(scores, k=5):
    scores = np.asarray(scores, dtype=float)[:k]
    if len(scores) == 0:
        return 0.0
    positions = np.arange(1, len(scores) + 1)
    discounts = 1.0 / np.log2(positions + 1.0)
    return float(np.sum(scores * discounts))


def compute_average_ndcg(user_ids, y_true_ratings, pred_scores, k=5):
    df = pd.DataFrame({
        "userId": user_ids,
        "true_rating": y_true_ratings,
        "pred_score": pred_scores,
    })

    ndcg_values = []
    for _, group in df.groupby("userId"):
        pred_ordered = group.sort_values("pred_score", ascending=False)["true_rating"].values
        ideal_ordered = group.sort_values("true_rating", ascending=False)["true_rating"].values

        dcg = _dcg_at_k(pred_ordered, k=k)
        idcg = _dcg_at_k(ideal_ordered, k=k)

        if idcg > 0:
            ndcg_values.append(dcg / idcg)

    return float(np.mean(ndcg_values))