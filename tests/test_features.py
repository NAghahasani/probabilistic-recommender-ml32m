"""Behavior checks for metadata features, including target independence."""

import unittest

import numpy as np
import pandas as pd

from features import YEAR_BINS, build_movie_features


class MovieFeatureTests(unittest.TestCase):
    def setUp(self):
        self.movies = pd.DataFrame({
            "movieId": [30, 10, 20],
            "title": ["Example C (2015)", "Example A (1995)", "Example B (1919)"],
            "genres": ["(no genres listed)", "Action|Comedy", "Drama"],
        })

    def test_dimensions_names_order_and_year_boundaries(self):
        features = build_movie_features(self.movies)
        self.assertEqual(features.movie_ids, [10, 20, 30])
        self.assertEqual(features.movie2idx, {10: 0, 20: 1, 30: 2})
        self.assertEqual(features.matrix.dtype, np.float32)
        self.assertEqual(features.matrix.shape, (3, 1 + 15 + 3))
        self.assertEqual(len(features.names), features.matrix.shape[1])
        self.assertEqual(len(set(features.names)), len(features.names))
        self.assertEqual(features.names[-3:], ["genre:Action", "genre:Comedy", "genre:Drama"])
        for movie, column in [(10, "year_1995_1999"),
                              (20, "year_before_1920"), (30, "year_from_2015")]:
            self.assertEqual(features.matrix[features.movie2idx[movie],
                                             features.names.index(column)], 1.0)
        np.testing.assert_array_equal(features.matrix[:, 0], np.ones(3))
        np.testing.assert_array_equal(features.matrix[:, 1:16].sum(axis=1), np.ones(3))

    def test_genres_split_one_unit_of_mass(self):
        features = build_movie_features(self.movies, include_year=False,
                                         include_constant=False)
        np.testing.assert_array_equal(features.matrix,
                                      [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])

    def test_metadata_only_and_catalog_order_independent(self):
        with_targets = self.movies.assign(rating=[0.5, 5.0, 2.0],
                                          train_count=[0, 100, 1], timestamp=[9, 8, 7])
        first = build_movie_features(with_targets)
        with_targets["rating"] = [5.0, 0.5, 4.5]
        with_targets["train_count"] = [9999, 0, 0]
        second = build_movie_features(with_targets.iloc[::-1])
        self.assertEqual(first.movie_ids, second.movie_ids)
        self.assertEqual(first.names, second.names)
        np.testing.assert_array_equal(first.matrix, second.matrix)

    def test_missing_metadata_has_zero_year_and_genre_features(self):
        movies = pd.DataFrame({"movieId": [1, 2, 3, 4],
                               "title": [None, "No release year", pd.NA, np.nan],
                               "genres": [None, "(no genres listed)", pd.NA, np.nan]})
        features = build_movie_features(movies)
        self.assertEqual(features.matrix.shape, (4, 16))
        np.testing.assert_array_equal(features.matrix[:, 0], np.ones(4))
        np.testing.assert_array_equal(features.matrix[:, 1:], np.zeros((4, 15)))

    def test_ablation_needs_only_enabled_columns(self):
        catalog = self.movies[["movieId"]]
        intercept = build_movie_features(catalog, include_year=False, include_genres=False)
        self.assertEqual(intercept.names, ["constant"])
        np.testing.assert_array_equal(intercept.matrix, np.ones((3, 1)))
        empty = build_movie_features(catalog, False, False, False)
        self.assertEqual(empty.matrix.shape, (3, 0))
        self.assertEqual(empty.names, [])

    def test_original_notebook_feature_parity(self):
        # Independent, direct transcription of the old notebook on clean data.
        import re
        movie_ids = sorted(self.movies["movieId"].unique())
        movie2idx = {m: i for i, m in enumerate(movie_ids)}
        genres = sorted({g for text in self.movies["genres"].dropna()
                         for g in text.split("|") if g != "(no genres listed)"})
        expected = np.zeros((len(movie_ids), 1 + len(YEAR_BINS) - 1 + len(genres)),
                            dtype=np.float32)
        for _, row in self.movies.iterrows():
            idx = movie2idx[row["movieId"]]
            expected[idx, 0] = 1
            year = int(re.search(r"\((\d{4})\)", row["title"]).group(1))
            expected[idx, int(np.digitize(year, YEAR_BINS))] = 1
            active = [g for g in row["genres"].split("|") if g in genres]
            for genre in active:
                expected[idx, len(YEAR_BINS) + genres.index(genre)] = 1 / len(active)
        np.testing.assert_array_equal(build_movie_features(self.movies).matrix, expected)

    def test_invalid_catalog_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            build_movie_features(pd.concat([self.movies, self.movies.iloc[:1]]))
        invalid_id = self.movies.copy()
        invalid_id.loc[0, "movieId"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            build_movie_features(invalid_id)
        with self.assertRaisesRegex(ValueError, "title"):
            build_movie_features(self.movies.drop(columns="title"))
        invalid_genre = self.movies.copy()
        invalid_genre["genres"] = invalid_genre["genres"].astype(object)
        invalid_genre.loc[0, "genres"] = 100
        with self.assertRaisesRegex(ValueError, "strings"):
            build_movie_features(invalid_genre)

    def test_duplicate_genre_tokens_are_counted_once(self):
        movies = pd.DataFrame({"movieId": [1], "title": ["Film (2000)"],
                               "genres": ["Action|Action|Comedy"]})
        features = build_movie_features(movies, include_year=False, include_constant=False)
        np.testing.assert_array_equal(features.matrix, [[0.5, 0.5]])


if __name__ == "__main__":
    unittest.main()
