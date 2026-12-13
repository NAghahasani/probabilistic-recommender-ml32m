"""Deterministic movie metadata features for the Chapter 5 experiments.

Only ``movieId``, ``title`` and ``genres`` are read. Rating labels and rating
counts are deliberately not inputs to the feature construction. The catalog may
include movies without training ratings: their metadata is available at inference.
"""

from dataclasses import dataclass
import re
from typing import Any

import numpy as np
import pandas as pd


# These are the original notebook's bins, including its first/last open tails.
YEAR_BINS = (-np.inf, 1920, 1930, 1940, 1950, 1960, 1970, 1980,
             1985, 1990, 1995, 2000, 2005, 2010, 2015, np.inf)
_NO_GENRES = "(no genres listed)"


@dataclass
class FeatureData:
    """Feature rows indexed by ``movie_ids``; ``names`` labels matrix columns."""

    movie_ids: list
    movie2idx: dict
    matrix: np.ndarray
    names: list[str]


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    missing = pd.isna(value)
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _genres(value: Any) -> list[str]:
    if _is_missing(value):
        return []
    if not isinstance(value, str):
        raise ValueError("Movie genres must be strings or missing values.")
    # Duplicated tokens are malformed metadata; treating them once keeps the
    # intended total genre mass equal to one, while preserving normal MovieLens.
    return sorted({token.strip() for token in value.split("|")
                   if token.strip() and token.strip() != _NO_GENRES})


def _year_name(lower: float, upper: float) -> str:
    if np.isneginf(lower):
        return f"year_before_{int(upper)}"
    if np.isposinf(upper):
        return f"year_from_{int(lower)}"
    return f"year_{int(lower)}_{int(upper) - 1}"


def build_movie_features(
    movies: pd.DataFrame,
    include_year: bool = True,
    include_genres: bool = True,
    include_constant: bool = True,
) -> FeatureData:
    """Build Chapter 5 constant, release-year and normalized genre features.

    Rows use sorted movie IDs, independent of catalog row order. A missing or
    unparseable release year has all-zero year features; missing genres and the
    MovieLens ``(no genres listed)`` sentinel have all-zero genre features.
    Required metadata columns depend on the enabled feature groups. Extra columns
    are ignored. Disabling every group returns a matrix with zero columns, useful
    for explicitly recording a no-features ablation.

    The year regex and half-open bins reproduce the original notebook. Vocabulary
    is fit to the supplied complete movie catalog, without reading any ratings.
    """
    if not isinstance(movies, pd.DataFrame):
        raise TypeError("movies must be a pandas DataFrame.")
    if not movies.columns.is_unique:
        raise ValueError("Movie catalog column names must be unique.")
    for name, enabled in (("include_year", include_year),
                          ("include_genres", include_genres),
                          ("include_constant", include_constant)):
        if not isinstance(enabled, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean.")
    required = {"movieId"}
    if include_year:
        required.add("title")
    if include_genres:
        required.add("genres")
    missing_columns = required - set(movies.columns)
    if missing_columns:
        raise ValueError("Movie catalog is missing columns: "
                         + ", ".join(sorted(missing_columns)))

    ids = movies["movieId"].tolist()
    for movie_id in ids:
        if _is_missing(movie_id):
            raise ValueError("movieId values must not be missing.")
        if isinstance(movie_id, str) and not movie_id.strip():
            raise ValueError("movieId values must not be empty strings.")
        try:
            hash(movie_id)
        except TypeError as exc:
            raise ValueError("movieId values must be scalar identifiers.") from exc
    if len(set(ids)) != len(ids):
        raise ValueError("movieId values must be unique.")
    try:
        movie_ids = sorted(ids)
    except TypeError as exc:
        raise ValueError("movieId values must have mutually sortable types.") from exc
    movie2idx = {movie_id: index for index, movie_id in enumerate(movie_ids)}

    genre_rows = ([_genres(value) for value in movies["genres"]]
                  if include_genres else [[] for _ in ids])
    genre_names = sorted({genre for genres in genre_rows for genre in genres})
    names = ["constant"] if include_constant else []
    year_offset = len(names)
    if include_year:
        names.extend(_year_name(low, high)
                     for low, high in zip(YEAR_BINS[:-1], YEAR_BINS[1:]))
    genre_offset = len(names)
    names.extend(f"genre:{genre}" for genre in genre_names)
    genre2idx = {genre: index for index, genre in enumerate(genre_names)}
    matrix = np.zeros((len(movie_ids), len(names)), dtype=np.float32)

    titles = movies["title"].tolist() if include_year else [None] * len(ids)
    for movie_id, title, genres in zip(ids, titles, genre_rows):
        row_index = movie2idx[movie_id]
        if include_constant:
            matrix[row_index, 0] = 1.0
        if include_year and not _is_missing(title):
            # Same first parenthesized year convention as the source notebook.
            match = re.search(r"\((\d{4})\)", str(title))
            if match:
                year = int(match.group(1))
                bin_index = int(np.digitize(year, YEAR_BINS)) - 1
                matrix[row_index, year_offset + bin_index] = 1.0
        if genres:
            weight = 1.0 / len(genres)
            for genre in genres:
                matrix[row_index, genre_offset + genre2idx[genre]] = weight

    return FeatureData(movie_ids, movie2idx, matrix, names)
