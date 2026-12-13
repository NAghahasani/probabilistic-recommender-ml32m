"""MAP versions of the three Chapter 5 recommendation models.

The Gaussian priors match the original notebooks.  These models estimate point
parameters, not the EP posterior distributions discussed in the book.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _validate_sizes(num_users, num_movies, num_traits):
    for name, value in (("num_users", num_users), ("num_movies", num_movies)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(num_traits, int) or isinstance(num_traits, bool) or num_traits < 0:
        raise ValueError("num_traits must be a nonnegative integer")


def _validate_reg_scale(reg_scale):
    if not math.isfinite(reg_scale) or reg_scale < 0:
        raise ValueError("reg_scale must be finite and nonnegative")


def _log_normal_interval(lower, upper):
    """Log P(lower < Z <= upper) without subtracting rounded CDF values.

Use the survival function in the positive tail and log-CDF in the negative
tail.  expm1 protects small log-CDF differences for narrow intervals.
Inputs must have finite, strictly ordered bounds; tails are handled separately.
"""
    use_survival = lower >= 0
    larger_arg = torch.where(use_survival, -lower, upper)
    smaller_arg = torch.where(use_survival, -upper, lower)
    log_larger = torch.special.log_ndtr(larger_arg)
    log_smaller = torch.special.log_ndtr(smaller_arg)
    return log_larger + torch.log(-torch.expm1(log_smaller - log_larger))


class _PlainAffinity(nn.Module):
    def __init__(self, num_users, num_movies, num_traits):
        super().__init__()
        _validate_sizes(num_users, num_movies, num_traits)
        self.num_users = num_users
        self.num_movies = num_movies
        self.num_traits = num_traits
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)
        nn.init.normal_(self.user_bias.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.movie_bias.weight, mean=0.0, std=0.1)
        if num_traits > 0:
            self.user_pref = nn.Embedding(num_users, num_traits)
            self.movie_trait = nn.Embedding(num_movies, num_traits)
            nn.init.normal_(self.user_pref.weight, mean=0.0, std=0.1)
            nn.init.normal_(self.movie_trait.weight, mean=0.0, std=0.1)

    def compute_affinity(self, u, m, features=None):
        affinity = self.user_bias(u).squeeze(-1) + self.movie_bias(m).squeeze(-1)
        if self.num_traits > 0:
            affinity = affinity + (self.user_pref(u) * self.movie_trait(m)).sum(-1)
        return affinity

    def prior_loss(self, reg_scale=5.0):
        """Negative log prior up to a constant, as in the original notebook.

        Bias precision is 1; latent precision is reg_scale * sqrt(T).
        Ordered thresholds have no additional penalty (the original choice).
        """
        _validate_reg_scale(reg_scale)
        penalty = 0.5 * (self.user_bias.weight.square().sum() + self.movie_bias.weight.square().sum())
        if self.num_traits > 0:
            penalty = penalty + 0.5 * reg_scale * math.sqrt(self.num_traits) * (
                self.user_pref.weight.square().sum() + self.movie_trait.weight.square().sum()
            )
        return penalty


class BinaryRecommender(_PlainAffinity):
    """Probit model of a like (rating >= 3 stars)."""

    def forward(self, u, m, features=None):
        return torch.special.ndtr(self.compute_affinity(u, m, features))

    def log_likelihood(self, u, m, targets, features=None):
        affinity = self.compute_affinity(u, m, features)
        targets = torch.as_tensor(targets, device=affinity.device, dtype=affinity.dtype)
        if targets.shape != affinity.shape or not torch.all((targets == 0) | (targets == 1)):
            raise ValueError("binary targets must be a matching vector of 0 and 1")
        return torch.special.log_ndtr((2 * targets - 1) * affinity)


class _OrdinalLikelihood:
    def _init_thresholds(self):
        self.neg_raw = nn.Parameter(torch.full((4,), -0.5))
        self.pos_raw = nn.Parameter(torch.full((4,), -0.5))
        self.register_buffer("rating_values", torch.arange(0.5, 5.01, 0.5))

    def get_thresholds(self):
        # Double precision also preserves closely spaced learned thresholds.
        neg = -torch.cumsum(F.softplus(self.neg_raw.double()), dim=0).flip(0)
        pos = torch.cumsum(F.softplus(self.pos_raw.double()), dim=0)
        return torch.cat((neg, neg.new_zeros(1), pos))

    def log_class_probs(self, u, m, features=None):
        affinity = self.compute_affinity(u, m, features).double().unsqueeze(-1)
        bounds = self.get_thresholds().unsqueeze(0) - affinity
        left_tail = torch.special.log_ndtr(bounds[:, :1])
        middle = _log_normal_interval(bounds[:, :-1], bounds[:, 1:])
        right_tail = torch.special.log_ndtr(-bounds[:, -1:])
        return torch.cat((left_tail, middle, right_tail), dim=-1)

    def class_probs(self, u, m, features=None):
        return self.log_class_probs(u, m, features).exp()

    def log_likelihood(self, u, m, targets, features=None):
        affinity = self.compute_affinity(u, m, features).double()
        targets = torch.as_tensor(targets, device=affinity.device)
        if (targets.ndim != 1 or targets.shape != affinity.shape
                or not torch.isfinite(targets).all()
                or not torch.all((targets >= 0) & (targets < 10) & (targets == targets.long()))):
            raise ValueError("ordinal targets must be class indices 0 through 9")
        targets = targets.long()
        thresholds = self.get_thresholds()
        result = torch.empty_like(affinity)
        first, last = targets == 0, targets == 9
        middle = ~(first | last)
        result[first] = torch.special.log_ndtr(thresholds[0] - affinity[first])
        result[last] = torch.special.log_ndtr(affinity[last] - thresholds[-1])
        lower = thresholds[targets[middle] - 1] - affinity[middle]
        upper = thresholds[targets[middle]] - affinity[middle]
        result[middle] = _log_normal_interval(lower, upper)
        return result

    def predict_expected_rating(self, u, m, features=None):
        probs = self.class_probs(u, m, features)
        return (probs * self.rating_values.to(probs)).sum(-1)

    def predict_median_rating(self, u, m, features=None):
        """A posterior-predictive median minimizes expected absolute error."""
        probs = self.class_probs(u, m, features)
        indices = (probs.cumsum(-1) < 0.5).sum(-1).clamp_max(9)
        return self.rating_values.to(probs)[indices]

    def forward(self, u, m, features=None):
        return self.class_probs(u, m, features)


class OrdinalRecommender(_OrdinalLikelihood, _PlainAffinity):
    """Ten half-star classes and nine shared ordered probit boundaries."""

    def __init__(self, num_users, num_movies, num_traits):
        super().__init__(num_users, num_movies, num_traits)
        self._init_thresholds()


class FeatureOrdinalRecommender(_OrdinalLikelihood, nn.Module):
    """Feature-predicted movie means plus movie-specific Gaussian residuals.

    Every public method receives the FULL feature table, one row per movie.
    Unobserved movie residuals start at zero and remain zero during MAP fitting.
    """

    def __init__(self, num_users, num_all_movies, num_traits, feature_dim):
        super().__init__()
        _validate_sizes(num_users, num_all_movies, num_traits)
        if not isinstance(feature_dim, int) or isinstance(feature_dim, bool) or feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer")
        self.num_users = num_users
        self.num_movies = num_all_movies
        self.num_traits = num_traits
        self.feature_dim = feature_dim
        self.user_bias = nn.Embedding(num_users, 1)
        self.delta_movie_bias = nn.Embedding(num_all_movies, 1)
        self.bias_feature_weights = nn.Linear(feature_dim, 1, bias=False)
        nn.init.normal_(self.user_bias.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.delta_movie_bias.weight)
        nn.init.normal_(self.bias_feature_weights.weight, mean=0.0, std=0.05)
        if num_traits > 0:
            self.user_pref = nn.Embedding(num_users, num_traits)
            self.delta_movie_trait = nn.Embedding(num_all_movies, num_traits)
            self.trait_feature_weights = nn.Linear(feature_dim, num_traits, bias=False)
            nn.init.normal_(self.user_pref.weight, mean=0.0, std=0.1)
            nn.init.zeros_(self.delta_movie_trait.weight)
            nn.init.normal_(self.trait_feature_weights.weight, mean=0.0, std=0.05)
        self._init_thresholds()

    def compute_affinity(self, u, m, features=None):
        if features is None or tuple(features.shape) != (self.num_movies, self.feature_dim):
            raise ValueError("features must be the full (num_movies, feature_dim) table")
        features = features.to(device=self.user_bias.weight.device, dtype=self.user_bias.weight.dtype)
        m_features = features[m]
        movie_bias = self.bias_feature_weights(m_features).squeeze(-1) + self.delta_movie_bias(m).squeeze(-1)
        affinity = self.user_bias(u).squeeze(-1) + movie_bias
        if self.num_traits > 0:
            movie_traits = self.trait_feature_weights(m_features) + self.delta_movie_trait(m)
            affinity = affinity + (self.user_pref(u) * movie_traits).sum(-1)
        return affinity

    def prior_loss(self, reg_scale=5.0):
        """Original priors: bias/feature precision 1, latent precision scale*sqrt(T)."""
        _validate_reg_scale(reg_scale)
        penalty = 0.5 * (
            self.user_bias.weight.square().sum()
            + self.delta_movie_bias.weight.square().sum()
            + self.bias_feature_weights.weight.square().sum()
        )
        if self.num_traits > 0:
            penalty = penalty + 0.5 * reg_scale * math.sqrt(self.num_traits) * (
                self.user_pref.weight.square().sum() + self.delta_movie_trait.weight.square().sum()
            ) + 0.5 * self.trait_feature_weights.weight.square().sum()
        return penalty
