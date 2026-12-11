import pandas as pd
import numpy as np


def load_and_split_data(data_dir="data", train_ratio=0.7, seed=42):
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    movies = pd.read_csv(f"{data_dir}/movies.csv")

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