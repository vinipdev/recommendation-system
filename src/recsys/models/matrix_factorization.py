from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from recsys.models.base import Recommender
from recsys.rating_scale import MAX_RATING, MIN_RATING

REQUIRED_COLUMNS = {"userIdx", "movieIdx", "rating"}


class BiasedMFRecommender(Recommender):
    """Biased matrix factorization trained by SGD (Funk-SVD style).

    predicted_rating = global_bias + user_bias[u] + item_bias[i] + user_factors[u] . item_factors[i]
    """

    def __init__(
        self,
        n_factors: int = 20,
        n_epochs: int = 20,
        learning_rate: float = 0.01,
        regularization: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.seed = seed

        self.global_bias_: float | None = None
        self.user_bias_: np.ndarray | None = None
        self.item_bias_: np.ndarray | None = None
        self.user_factors_: np.ndarray | None = None
        self.item_factors_: np.ndarray | None = None

    def fit(
        self,
        train_ratings: pd.DataFrame,
        n_users: int | None = None,
        n_items: int | None = None,
    ) -> "BiasedMFRecommender":
        missing = REQUIRED_COLUMNS - set(train_ratings.columns)
        if missing:
            raise ValueError(f"train_ratings missing required columns: {sorted(missing)}")

        rng = np.random.default_rng(self.seed)
        n_users = n_users if n_users is not None else int(train_ratings["userIdx"].max()) + 1
        n_items = n_items if n_items is not None else int(train_ratings["movieIdx"].max()) + 1

        self.global_bias_ = float(train_ratings["rating"].mean())
        self.user_bias_ = np.zeros(n_users)
        self.item_bias_ = np.zeros(n_items)
        self.user_factors_ = rng.normal(scale=0.1, size=(n_users, self.n_factors))
        self.item_factors_ = rng.normal(scale=0.1, size=(n_items, self.n_factors))

        user_indices = train_ratings["userIdx"].to_numpy()
        item_indices = train_ratings["movieIdx"].to_numpy()
        ratings = train_ratings["rating"].to_numpy(dtype=float)

        for _ in range(self.n_epochs):
            for idx in rng.permutation(len(ratings)):
                u, i, r = user_indices[idx], item_indices[idx], ratings[idx]
                error = r - self._raw_score(u, i)

                self.user_bias_[u] += self.learning_rate * (
                    error - self.regularization * self.user_bias_[u]
                )
                self.item_bias_[i] += self.learning_rate * (
                    error - self.regularization * self.item_bias_[i]
                )

                user_factor = self.user_factors_[u].copy()
                self.user_factors_[u] += self.learning_rate * (
                    error * self.item_factors_[i] - self.regularization * self.user_factors_[u]
                )
                self.item_factors_[i] += self.learning_rate * (
                    error * user_factor - self.regularization * self.item_factors_[i]
                )

        return self

    def predict(self, user_idx: int, item_idx: int) -> float:
        self._check_fitted()
        score = self._raw_score(user_idx, item_idx)
        return float(np.clip(score, MIN_RATING, MAX_RATING))

    def recommend(
        self, user_idx: int, n: int = 10, exclude_seen: Iterable[int] | None = None
    ) -> list[int]:
        if n < 1:
            raise ValueError(f"n must be a positive integer, got {n}")
        self._check_fitted()
        exclude = set(exclude_seen) if exclude_seen is not None else set()

        scores = (
            self.global_bias_
            + self.user_bias_[user_idx]
            + self.item_bias_
            + self.item_factors_ @ self.user_factors_[user_idx]
        )
        ranked_items = np.argsort(-scores)
        recommendations = [int(item) for item in ranked_items if int(item) not in exclude]
        return recommendations[:n]

    def _raw_score(self, user_idx: int, item_idx: int) -> float:
        return (
            self.global_bias_
            + self.user_bias_[user_idx]
            + self.item_bias_[item_idx]
            + self.user_factors_[user_idx] @ self.item_factors_[item_idx]
        )

    def _check_fitted(self) -> None:
        if self.user_factors_ is None:
            raise RuntimeError("model is not fitted yet; call fit() first")
