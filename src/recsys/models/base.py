from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import pandas as pd


class Recommender(ABC):
    @abstractmethod
    def fit(self, train_ratings: pd.DataFrame) -> "Recommender":
        """Train on a DataFrame with userIdx, movieIdx, rating columns."""

    @abstractmethod
    def predict(self, user_idx: int, item_idx: int) -> float:
        """Predict the rating a user would give an item."""

    @abstractmethod
    def recommend(
        self, user_idx: int, n: int = 10, exclude_seen: Iterable[int] | None = None
    ) -> list[int]:
        """Return up to n item indices ranked by predicted preference for the user."""
