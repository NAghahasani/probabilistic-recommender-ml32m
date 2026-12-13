"""Memory-conscious preparation of the complete MovieLens 32M rating table.

The course experiment uses a per-user random 70/15/15 split. Validation selects
the latent dimension; test observations are never used by the optimizer. The
original 70/30 helper remains in data_utils.py for historical small-data work.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


@dataclass
class PreparedData:
    users: np.ndarray
    items: np.ndarray
    ratings: np.ndarray
    timestamps: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    user_ids: np.ndarray
    movies: pd.DataFrame
    train_item_counts: np.ndarray
    manifest: dict


def file_hash(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_data(data_dir="ml-32m", seed=42, strategy="random", max_users=None):
    """Stream CSV to disk-backed arrays, retaining every row in the full profile.

    Input must be ordered by userId then movieId, as distributed by GroupLens.
    max_users is a development-only first-N-user slice, never a full-data result.
    Cache identities include source SHA256, seed, split and subset. Existing valid
    caches can be reopened without rebuilding arrays. The cache is regenerable.
    """
    if strategy not in {"random", "temporal"}:
        raise ValueError("strategy must be random or temporal")
    if max_users is not None and (not isinstance(max_users, int) or max_users < 1):
        raise ValueError("max_users must be a positive integer or None")
    root = Path(data_dir)
    hashes, verified = {}, {}
    expected = {}
    if (root / "checksums.txt").exists():
        for line in (root / "checksums.txt").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2: expected[parts[1].lstrip("*")] = parts[0].lower()
    for name in ["ratings.csv", "movies.csv"]:
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with (root / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b""):
                sha.update(block); md5.update(block)
        hashes[name] = sha.hexdigest()
        if name in expected:
            verified[name] = md5.hexdigest() == expected[name]
            if not verified[name]: raise ValueError(f"Dataset checksum mismatch: {name}")
    identity = dict(sha256=hashes, seed=seed, strategy=strategy, max_users=max_users, version=2)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    cache = root.parent / ".cache" / ("ch5-" + key)
    cache.mkdir(parents=True, exist_ok=True)
    movies = pd.read_csv(root / "movies.csv").sort_values("movieId").reset_index(drop=True)
    if not {"movieId", "title", "genres"}.issubset(movies):
        raise ValueError("movies.csv requires movieId,title,genres")
    if movies.movieId.isna().any() or movies.movieId.duplicated().any():
        raise ValueError("Movie IDs must be non-null and unique")
    if (cache / "manifest.json").exists():
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        user_ids = np.load(cache / "user_ids.npy", allow_pickle=False)
    else:
        movie_ids = movies.movieId.to_numpy()
        handles = {name: (cache / (name + ".bin")).open("wb") for name in ["users","items","ratings","timestamps"]}
        user_counts, source_rows, rows = {}, 0, 0
        histogram = np.zeros(10, dtype=np.int64)
        last_pair, minimum_time, maximum_time = None, None, None
        selected = set()
        try:
            for frame in pd.read_csv(root / "ratings.csv", chunksize=250000,
                    dtype={"userId":"int32", "movieId":"int32", "rating":"float32", "timestamp":"int64"}):
                source_rows += len(frame)
                if max_users is not None:
                    for uid in frame.userId.unique():
                        if len(selected) < max_users: selected.add(int(uid))
                    frame = frame[frame.userId.isin(selected)]
                if frame.empty: continue
                if frame.isna().any().any() or not np.isfinite(frame.to_numpy()).all():
                    raise ValueError("Ratings contain missing or nonfinite values")
                raw_users, raw_items = frame.userId.to_numpy(), frame.movieId.to_numpy()
                if (raw_users <= 0).any() or (raw_items <= 0).any():
                    raise ValueError("MovieLens identifiers must be positive")
                if not np.isin(frame.rating, np.arange(.5, 5.01, .5)).all():
                    raise ValueError("Ratings must use the half-star grid 0.5..5")
                bad_order = (raw_users[1:] < raw_users[:-1]) | ((raw_users[1:] == raw_users[:-1]) & (raw_items[1:] <= raw_items[:-1]))
                pair = (int(raw_users[0]), int(raw_items[0]))
                if bad_order.any() or (last_pair is not None and pair <= last_pair):
                    raise ValueError("Expected unique pairs sorted by userId then movieId")
                last_pair = (int(raw_users[-1]), int(raw_items[-1]))
                items = np.searchsorted(movie_ids, raw_items)
                if (items >= len(movie_ids)).any() or not np.array_equal(movie_ids[items], raw_items):
                    raise ValueError("Rated movie missing from catalog")
                for uid, count in zip(*np.unique(raw_users, return_counts=True)):
                    user_counts[int(uid)] = user_counts.get(int(uid), 0) + int(count)
                arrays = {"users":raw_users, "items":items.astype(np.int32),
                          "ratings":frame.rating.to_numpy(), "timestamps":frame.timestamp.to_numpy()}
                for name, values in arrays.items(): values.tofile(handles[name])
                histogram += np.bincount((arrays["ratings"]*2-1).astype(int), minlength=10)
                lo, hi = int(arrays["timestamps"].min()), int(arrays["timestamps"].max())
                minimum_time = lo if minimum_time is None else min(lo,minimum_time)
                maximum_time = hi if maximum_time is None else max(hi,maximum_time)
                rows += len(frame)
        finally:
            for handle in handles.values(): handle.close()
        if rows == 0: raise ValueError("No ratings were loaded")
        user_ids = np.array(sorted(user_counts), dtype=np.int32)
        counts = np.array([user_counts[int(uid)] for uid in user_ids])
        if (counts < 3).any(): raise ValueError("Every user needs at least three ratings")
        np.save(cache / "user_ids.npy", user_ids, allow_pickle=False)
        raw_users = np.memmap(cache / "users.bin", dtype=np.int32, mode="r+", shape=(rows,))
        for start in range(0, rows, 250000):
            raw_users[start:start+250000] = np.searchsorted(user_ids, raw_users[start:start+250000]).astype(np.int32)
        raw_users.flush(); del raw_users
        times = np.memmap(cache / "timestamps.bin", dtype=np.int64, mode="r", shape=(rows,))
        split_handles = [(cache / (name+".bin")).open("wb") for name in ["train","validation","test"]]
        split_counts = np.zeros(3, dtype=np.int64)
        rng = np.random.default_rng(seed)
        start = 0
        try:
            for count in counts:
                order = np.arange(start, start+count, dtype=np.int32)
                if strategy == "random": rng.shuffle(order)
                else: order = order[np.argsort(times[order], kind="stable")]
                n_train = min(max(1,int(count*.7)),count-2)
                n_val = min(max(1,int(count*.15)),count-n_train-1)
                for i, values in enumerate([order[:n_train],order[n_train:n_train+n_val],order[n_train+n_val:]]):
                    values.sort(); values.tofile(split_handles[i]); split_counts[i] += len(values)
                start += count
        finally:
            for handle in split_handles: handle.close()
        manifest = {"dataset_directory":str(root.resolve()),"source_rows":source_rows,"used_rows":rows,
            "users":len(user_ids),"catalog_movies":len(movies),"max_users":max_users,
            "is_full_dataset":rows==source_rows,"seed":seed,"split_strategy":strategy,
            "split_ratios":[.7,.15,.15],"split_counts":dict(zip(["train","validation","test"],map(int,split_counts))),
            "rating_histogram":{str((i+1)/2):int(n) for i,n in enumerate(histogram)},
            "sha256":hashes,"provided_md5_verified":verified,
            "timestamp_min":minimum_time,"timestamp_max":maximum_time,"cache_version":2}
        for name in ["train","validation","test"]:
            manifest[name+"_indices_sha256"] = file_hash(cache/(name+".bin"))
        (cache / "manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    arrays = {name:np.memmap(cache/(name+".bin"),mode="r",dtype=dtype,shape=(manifest["used_rows"],))
              for name,dtype in [("users",np.int32),("items",np.int32),("ratings",np.float32),("timestamps",np.int64)]}
    splits = {name:np.memmap(cache/(name+".bin"),mode="r",dtype=np.int32,
               shape=(manifest["split_counts"][name],)) for name in ["train","validation","test"]}
    item_counts = np.zeros(len(movies),dtype=np.int64)
    rated_counts = np.zeros(len(movies),dtype=np.int64)
    for start in range(0,len(arrays["items"]),250000):
        rated_counts += np.bincount(arrays["items"][start:start+250000],minlength=len(movies))
    for start in range(0,len(splits["train"]),250000):
        item_counts += np.bincount(arrays["items"][splits["train"][start:start+250000]],minlength=len(movies))
    manifest["rated_movies"] = int((rated_counts>0).sum())
    manifest["all_item_counts"] = rated_counts.tolist()
    return PreparedData(**arrays, **splits, user_ids=user_ids, movies=movies,
                        train_item_counts=item_counts,manifest=manifest)
