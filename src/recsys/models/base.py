from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import pandas as pd


class Recommender(ABC):
    @abstractmethod
    def fit(
        self,
        train_ratings: pd.DataFrame,
        n_users: int | None = None,
        n_items: int | None = None,
    ) -> "Recommender":
        """Train on a DataFrame with userIdx, movieIdx, rating columns.

        n_users/n_items size the model's user/item universe explicitly; pass them
        whenever train_ratings may not contain every id (e.g. an evaluation split),
        otherwise they're inferred from the max index present in train_ratings.
        """

    @abstractmethod
    def predict(self, user_idx: int, item_idx: int) -> float:
        """Predict the rating a user would give an item."""

    @abstractmethod
    def recommend(
        self, user_idx: int, n: int = 10, exclude_seen: Iterable[int] | None = None
    ) -> list[int]:
        """Return up to n item indices ranked by predicted preference for the user."""
