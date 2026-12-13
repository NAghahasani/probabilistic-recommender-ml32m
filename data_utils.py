"""Validated MovieLens loading with the assignment's reproducible 70/30 split."""

from pathlib import Path

import numpy as np
import pandas as pd


def _require_columns(frame, required, name):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{name} must not be empty")


def _numeric_column(frame, column, name, *, identifier=False):
    try:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}.{column} must contain numeric values") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{name}.{column} must contain finite, non-null values")
    if identifier:
        if (values <= 0).any() or (values != np.floor(values)).any():
            raise ValueError(f"{name}.{column} must contain positive integer IDs")
        # MovieLens IDs are small integers; refuse an unsafe integer conversion.
        if (values > np.iinfo(np.int64).max - 1024).any():
            raise ValueError(f"{name}.{column} contains IDs outside the supported integer range")
        frame[column] = values.astype(np.int64)
    else:
        frame[column] = values


def load_and_split_data(data_dir="data", train_ratio=0.7, seed=42):
    """Return ``train, validation_seen, validation_all, movies``.

    Ratings must use the MovieLens half-star scale, 0.5 through 5.0, and each
    user/movie pair must occur once. Every rated movie must exist in movies.csv.
    Each user needs enough rows for ``floor(n * train_ratio)`` to leave at least
    one training and one validation observation; invalid inputs raise ValueError.

    The grouped order, RNG, shuffle and floor rule deliberately match the original
    notebook experiment. This is a random rating-completion split, not a temporal
    evaluation. Unseen validation movies remain in validation_all and are removed
    only from validation_seen.
    """
    if isinstance(train_ratio, (bool, np.bool_)):
        raise ValueError("train_ratio must be a finite number strictly between 0 and 1")
    try:
        train_ratio = float(train_ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError("train_ratio must be a finite number strictly between 0 and 1") from exc
    if not np.isfinite(train_ratio) or not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be a finite number strictly between 0 and 1")

    data_dir = Path(data_dir)
    ratings = pd.read_csv(data_dir / "ratings.csv")
    movies = pd.read_csv(data_dir / "movies.csv")
    _require_columns(ratings, ["userId", "movieId", "rating"], "ratings.csv")
    _require_columns(movies, ["movieId", "title", "genres"], "movies.csv")
    ratings = ratings.copy()
    movies = movies.copy()
    for column in ["userId", "movieId"]:
        _numeric_column(ratings, column, "ratings.csv", identifier=True)
    _numeric_column(movies, "movieId", "movies.csv", identifier=True)
    _numeric_column(ratings, "rating", "ratings.csv")

    allowed_ratings = np.arange(0.5, 5.01, 0.5)
    if not np.isin(ratings["rating"].to_numpy(), allowed_ratings).all():
        raise ValueError("ratings.csv.rating must be one of 0.5, 1.0, ..., 5.0")
    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("ratings.csv contains duplicate userId/movieId pairs")
    if movies["movieId"].duplicated().any():
        raise ValueError("movies.csv contains duplicate movieId values")
    missing_movies = set(ratings["movieId"]) - set(movies["movieId"])
    if missing_movies:
        sample = sorted(missing_movies)[:5]
        raise ValueError(f"Rated movie IDs are missing from movies.csv: {sample}")

    counts = ratings.groupby("userId").size()
    training_counts = np.floor(counts.to_numpy() * train_ratio).astype(int)
    invalid = (training_counts < 1) | (training_counts >= counts.to_numpy())
    if invalid.any():
        sample = counts.index[invalid].tolist()[:5]
        raise ValueError(
            "Every user needs at least two ratings and the selected train_ratio "
            f"must leave at least one training and one validation row; invalid users: {sample}"
        )

    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []
    for _, group in ratings.groupby("userId"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        split_point = int(len(idx) * train_ratio)
        train_indices.extend(idx[:split_point])
        val_indices.extend(idx[split_point:])

    train_df = ratings.loc[train_indices].reset_index(drop=True)
    val_all_df = ratings.loc[val_indices].reset_index(drop=True)
    seen_movies = set(train_df["movieId"].unique())
    val_seen_df = val_all_df[val_all_df["movieId"].isin(seen_movies)].reset_index(drop=True)
    return train_df, val_seen_df, val_all_df, movies
