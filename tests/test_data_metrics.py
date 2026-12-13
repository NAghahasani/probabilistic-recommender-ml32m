import itertools
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_utils import load_and_split_data
from metrics import (
    compute_accuracy,
    compute_average_ndcg,
    compute_brier_score,
    compute_mae,
    compute_rmse,
    per_user_ndcg,
)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.ratings = pd.DataFrame({
            "userId": [2] * 7 + [1] * 4 + [3] * 3,
            "movieId": [1, 2, 3, 4, 5, 6, 7, 1, 2, 8, 9, 1, 10, 11],
            "rating": [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 3, 4, 2, 5],
            "timestamp": np.arange(14),
        })
        self.movies = pd.DataFrame({
            "movieId": np.arange(1, 12),
            "title": [f"Movie {i} (2000)" for i in range(1, 12)],
            "genres": ["Drama"] * 11,
        })

    def load(self, ratings=None, movies=None, **kwargs):
        with patch("data_utils.pd.read_csv", side_effect=[
            self.ratings if ratings is None else ratings,
            self.movies if movies is None else movies,
        ]):
            return load_and_split_data(**kwargs)

    def test_original_rng_and_split_are_preserved(self):
        # This is the original algorithm, kept as an independent compatibility
        # reference for row membership and ordering, not just partition sizes.
        rng = np.random.default_rng(42)
        train_indices, val_indices = [], []
        for _, group in self.ratings.groupby("userId"):
            indices = group.index.to_numpy().copy()
            rng.shuffle(indices)
            split_point = int(len(indices) * 0.7)
            train_indices.extend(indices[:split_point])
            val_indices.extend(indices[split_point:])
        train, seen, all_val, _ = self.load()
        pd.testing.assert_frame_equal(train, self.ratings.loc[train_indices].reset_index(drop=True))
        pd.testing.assert_frame_equal(all_val, self.ratings.loc[val_indices].reset_index(drop=True))
        expected_seen = all_val[all_val.movieId.isin(train.movieId)].reset_index(drop=True)
        pd.testing.assert_frame_equal(seen, expected_seen)
        self.assertEqual(set(train.timestamp) & set(all_val.timestamp), set())
        self.assertEqual(set(train.timestamp) | set(all_val.timestamp), set(self.ratings.timestamp))
        self.assertEqual(set(train.userId), set(all_val.userId))
        again = self.load()
        pd.testing.assert_frame_equal(train, again[0])
        pd.testing.assert_frame_equal(all_val, again[2])

    def test_unseen_movies_remain_in_all_validation(self):
        train, seen, all_val, _ = self.load()
        self.assertGreater(len(all_val), len(seen))
        self.assertTrue(set(seen.movieId) <= set(train.movieId))

    def test_invalid_ratios_fail(self):
        for ratio in [0, 1, -0.2, 1.1, np.nan, np.inf, True, "bad"]:
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                self.load(train_ratio=ratio)

    def test_singleton_or_ratio_without_training_rows_fails(self):
        ratings = self.ratings.copy()
        ratings.loc[0, "userId"] = 99
        with self.assertRaisesRegex(ValueError, "Every user"):
            self.load(ratings=ratings)
        with self.assertRaisesRegex(ValueError, "Every user"):
            self.load(train_ratio=0.1)

    def test_bad_rating_values_and_ids_fail(self):
        for column, bad_value in [
            ("rating", np.nan), ("rating", np.inf), ("rating", 0),
            ("rating", 5.5), ("rating", 3.2), ("rating", "oops"),
            ("userId", np.nan), ("userId", np.inf), ("userId", 1.5),
            ("movieId", 0),
        ]:
            ratings = self.ratings.astype({column: object})
            ratings.loc[0, column] = bad_value
            with self.subTest(column=column, value=bad_value), self.assertRaises(ValueError):
                self.load(ratings=ratings)

    def test_duplicates_missing_metadata_and_columns_fail(self):
        with self.assertRaisesRegex(ValueError, "duplicate userId/movieId"):
            self.load(ratings=pd.concat([self.ratings, self.ratings.iloc[:1]], ignore_index=True))
        with self.assertRaisesRegex(ValueError, "duplicate movieId"):
            self.load(movies=pd.concat([self.movies, self.movies.iloc[:1]], ignore_index=True))
        with self.assertRaisesRegex(ValueError, "missing from movies.csv"):
            self.load(movies=self.movies.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            self.load(ratings=self.ratings.drop(columns="rating"))
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            self.load(ratings=self.ratings.iloc[:0])


class MetricTests(unittest.TestCase):
    def test_known_regression_and_classification_values(self):
        self.assertAlmostEqual(compute_mae([1, 5], [2, 3]), 1.5)
        self.assertAlmostEqual(compute_rmse([1, 5], [2, 3]), np.sqrt(2.5))
        self.assertEqual(compute_rmse([1, 5], [1, 5]), 0)
        self.assertEqual(compute_accuracy([2.5, 3], [0.1, 0.9]), 1)
        self.assertAlmostEqual(compute_brier_score([2.5, 3], [0.1, 0.9]), 0.01)

    def test_broadcasting_is_rejected_instead_of_silently_scored(self):
        for metric in [compute_accuracy, compute_mae, compute_rmse, compute_brier_score]:
            with self.subTest(metric=metric.__name__), self.assertRaises(ValueError):
                metric([1, 5], [[0], [1]])

    def test_empty_mismatched_nonfinite_arrays_are_rejected(self):
        for true, predicted in [([], []), ([1], [1, 2]), ([np.nan], [1]), ([1], [np.inf])]:
            for metric in [compute_accuracy, compute_mae, compute_rmse, compute_brier_score]:
                with self.subTest(metric=metric.__name__, true=true), self.assertRaises(ValueError):
                    metric(true, predicted)
        for metric in [compute_accuracy, compute_brier_score]:
            with self.assertRaises(ValueError):
                metric([1], [1.1])

    def test_ndcg_perfect_and_known_reversed_order(self):
        self.assertAlmostEqual(compute_average_ndcg([1, 1], [5, 1], [2, 1], k=1), 1)
        self.assertAlmostEqual(compute_average_ndcg([1, 1], [5, 1], [1, 2], k=1), 0.2)

    def test_ties_crossing_cutoff_match_all_permutations(self):
        gains = np.array([5., 1., 3.])
        discounts = 1 / np.log2(np.array([2., 3.]))
        ideal = float(np.sum(np.sort(gains)[::-1][:2] * discounts))
        exact = np.mean([np.sum(np.array(p)[:2] * discounts) / ideal
                         for p in itertools.permutations(gains)])
        for order in itertools.permutations(range(3)):
            actual = compute_average_ndcg([1] * 3, gains[list(order)], [0.5] * 3, k=2)
            self.assertAlmostEqual(actual, exact)

    def test_mixed_ties_and_unequal_user_sizes(self):
        # User 1 is perfect. User 2 has a top-score tie: expected top gain is 3,
        # versus ideal gain 5. Every user contributes equally, not every row.
        users = [1, 1, 1, 2, 2]
        gains = [5, 3, 1, 5, 1]
        predictions = [3, 2, 1, 1, 1]
        individual = per_user_ndcg(users, gains, predictions, k=1)
        self.assertAlmostEqual(individual.loc[1], 1)
        self.assertAlmostEqual(individual.loc[2], 0.6)
        self.assertAlmostEqual(compute_average_ndcg(users, gains, predictions, k=1), 0.8)

    def test_bad_ndcg_inputs(self):
        for k in [0, -1, 1.5, True]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                compute_average_ndcg([1, 1], [1, 2], [2, 1], k=k)
        for users, gains, predictions in [
            ([1], [1, 2], [2, 1]), ([None], [1], [1]),
            ([np.inf], [1], [1]), ([1], [-1], [1]),
            ([1], [0], [1]), ([1], [1], [np.nan]),
        ]:
            with self.subTest(users=users, gains=gains), self.assertRaises(ValueError):
                compute_average_ndcg(users, gains, predictions)

    def test_zero_gain_user_is_omitted(self):
        result = per_user_ndcg([1, 1, 2], [0, 0, 5], [1, 2, 1])
        self.assertEqual(result.index.tolist(), [2])
        self.assertEqual(result.iloc[0], 1)


if __name__ == "__main__":
    unittest.main()
