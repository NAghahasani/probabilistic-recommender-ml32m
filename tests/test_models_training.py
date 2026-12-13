import unittest

import torch

from models import BinaryRecommender, OrdinalRecommender, FeatureOrdinalRecommender
from training import fit_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_binary_confident_mistake_keeps_gradient(self):
        model = BinaryRecommender(1, 1, 0)
        with torch.no_grad():
            model.user_bias.weight.fill_(5)
            model.movie_bias.weight.zero_()
        loss = -model.log_likelihood(torch.tensor([0]), torch.tensor([0]), torch.tensor([0.])).sum()
        loss.backward()
        self.assertAlmostEqual(float(loss.detach()), 15.064998, places=4)
        self.assertGreater(float(model.user_bias.weight.grad[0]), 5)

    def test_ordinal_normalizes_and_predictions_stay_in_range(self):
        model = OrdinalRecommender(5, 1, 0)
        with torch.no_grad():
            model.user_bias.weight[:, 0].copy_(torch.tensor([-100., -5., 0., 5., 100.]))
            model.movie_bias.weight.zero_()
        u, m = torch.arange(5), torch.zeros(5, dtype=torch.long)
        probs = model.class_probs(u, m)
        torch.testing.assert_close(probs.sum(1), torch.ones(5, dtype=probs.dtype), atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.all(probs >= 0))
        self.assertTrue(torch.all((model.predict_expected_rating(u, m) >= .5) & (model.predict_expected_rating(u, m) <= 5)))
        medians = model.predict_median_rating(u, m)
        self.assertTrue(torch.all(torch.isin(medians, model.rating_values.to(medians))))
        self.assertEqual(float(medians[0]), .5)
        self.assertEqual(float(medians[-1]), 5.)

    def test_ordinal_extreme_wrong_classes_keep_finite_gradients(self):
        model = OrdinalRecommender(2, 1, 0)
        with torch.no_grad():
            model.user_bias.weight[:, 0].copy_(torch.tensor([-100., 100.]))
            model.movie_bias.weight.zero_()
        loss = -model.log_likelihood(torch.tensor([0, 1]), torch.tensor([0, 0]), torch.tensor([9, 0])).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertLess(float(model.user_bias.weight.grad[0]), -100)
        self.assertGreater(float(model.user_bias.weight.grad[1]), 100)

    def test_narrow_intervals_remain_finite_and_ordered(self):
        model = OrdinalRecommender(1, 1, 0)
        with torch.no_grad():
            model.neg_raw.fill_(-20)
            model.pos_raw.fill_(-20)
            model.user_bias.weight.fill_(20)
            model.movie_bias.weight.zero_()
        thresholds = model.get_thresholds()
        self.assertTrue(torch.all(torch.diff(thresholds) > 0))
        self.assertEqual(float(thresholds[4]), 0)
        logs = model.log_class_probs(torch.tensor([0]), torch.tensor([0]))
        self.assertTrue(torch.isfinite(logs).all())
        (-logs[0, 4]).backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(float(model.user_bias.weight.grad[0]), 19)

    def test_matches_direct_cdf_in_nonextreme_region(self):
        model = OrdinalRecommender(3, 2, 2).double()
        u, m = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 0])
        cdf = torch.special.ndtr(model.get_thresholds()[None, :] - model.compute_affinity(u, m)[:, None])
        padded = torch.cat((torch.zeros(3, 1), cdf, torch.ones(3, 1)), dim=1)
        torch.testing.assert_close(model.class_probs(u, m), torch.diff(padded, dim=1), atol=1e-12, rtol=1e-12)

    def test_prior_matches_original_formula(self):
        model = OrdinalRecommender(2, 3, 4)
        expected = .5 * (model.user_bias.weight.square().sum() + model.movie_bias.weight.square().sum())
        expected += 5.0 * (model.user_pref.weight.square().sum() + model.movie_trait.weight.square().sum())
        torch.testing.assert_close(model.prior_loss(5), expected)

    def test_feature_table_is_gathered_by_movie(self):
        model = FeatureOrdinalRecommender(1, 3, 0, 2)
        with torch.no_grad():
            model.user_bias.weight.zero_()
            model.bias_feature_weights.weight.copy_(torch.tensor([[1., 2.]]))
        features = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
        torch.testing.assert_close(model.compute_affinity(torch.tensor([0, 0]), torch.tensor([2, 0]), features), torch.tensor([3., 1.]))
        with self.assertRaises(ValueError):
            model.class_probs(torch.tensor([0]), torch.tensor([0]), features[:1])

    def test_invalid_targets_are_rejected(self):
        u = m = torch.tensor([0])
        for target in (-1, 10, 1.5):
            with self.assertRaises(ValueError):
                OrdinalRecommender(1, 1, 0).log_likelihood(u, m, torch.tensor([target]))
        with self.assertRaises(ValueError):
            BinaryRecommender(1, 1, 0).log_likelihood(u, m, torch.tensor([.5]))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_training_lowers_objective_and_records_history(self):
        model = BinaryRecommender(2, 2, 0)
        u = torch.tensor([0, 0, 1, 1] * 4)
        m = torch.tensor([0, 1, 0, 1] * 4)
        y = torch.tensor([1., 1., 0., 0.] * 4)
        returned = fit_model(model, u, m, y, epochs=40, lr=.05)
        self.assertIs(returned, model)
        self.assertEqual(len(model.training_history), 40)
        self.assertLess(model.training_history[-1]["objective"], model.training_history[0]["objective"])
        self.assertFalse(model.training)

    def test_unseen_feature_residuals_remain_zero(self):
        model = FeatureOrdinalRecommender(2, 3, 2, 2)
        features = torch.tensor([[1., 0.], [1., 1.], [1., .5]])
        fit_model(model, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]),
                  torch.tensor([9, 7, 2, 4]), epochs=5, features=features)
        torch.testing.assert_close(model.delta_movie_bias.weight[2], torch.zeros(1), atol=0, rtol=0)
        torch.testing.assert_close(model.delta_movie_trait.weight[2], torch.zeros(2), atol=0, rtol=0)
        self.assertTrue(torch.isfinite(model.class_probs(torch.tensor([0]), torch.tensor([2]), features)).all())

    def test_anchors_stay_fixed(self):
        model = BinaryRecommender(2, 3, 2)
        fit_model(model, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([1., 0.]),
                  epochs=5, anchor_movies=[(0, [1., 0.]), (1, [0., 1.])])
        torch.testing.assert_close(model.movie_trait.weight[:2], torch.eye(2), atol=0, rtol=0)

    def test_invalid_training_data_rejected(self):
        model = BinaryRecommender(1, 1, 0)
        for u, m, target in (([], [], []), ([.5], [0], [1]), ([0], [3], [1]), ([0], [0], [float('nan')])):
            with self.assertRaises(ValueError):
                fit_model(model, u, m, target, epochs=1)


if __name__ == "__main__":
    unittest.main()
