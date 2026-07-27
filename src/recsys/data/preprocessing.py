from __future__ import annotations

import numpy as np
import pandas as pd


def build_id_mappings(ratings: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    user_ids = np.sort(ratings["userId"].unique())
    movie_ids = np.sort(ratings["movieId"].unique())
    user_id_to_index = {int(uid): idx for idx, uid in enumerate(user_ids)}
    movie_id_to_index = {int(mid): idx for idx, mid in enumerate(movie_ids)}
    return user_id_to_index, movie_id_to_index


def apply_id_mappings(
    ratings: pd.DataFrame,
    user_id_to_index: dict[int, int],
    movie_id_to_index: dict[int, int],
) -> pd.DataFrame:
    result = ratings.copy()
    user_idx = result["userId"].map(user_id_to_index)
    movie_idx = result["movieId"].map(movie_id_to_index)

    if user_idx.isna().any() or movie_idx.isna().any():
        raise KeyError("ratings contain userId/movieId not present in the provided mapping")

    result["userIdx"] = user_idx.astype(int)
    result["movieIdx"] = movie_idx.astype(int)
    return result


def train_test_split(
    ratings: pd.DataFrame,
    test_fraction: float = 0.2,
    min_ratings_per_user: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts = []
    test_parts = []

    for _, group in ratings.groupby("userId", sort=False):
        if len(group) < min_ratings_per_user:
            train_parts.append(group)
            continue

        ordered = group.sort_values("timestamp", kind="stable")
        if test_fraction <= 0:
            n_test = 0
        else:
            n_test = min(max(1, round(len(ordered) * test_fraction)), len(ordered) - 1)
        train_parts.append(ordered.iloc[: len(ordered) - n_test])
        test_parts.append(ordered.iloc[len(ordered) - n_test :])

    train = pd.concat(train_parts).sort_index() if train_parts else ratings.iloc[0:0]
    test = pd.concat(test_parts).sort_index() if test_parts else ratings.iloc[0:0]
    return train, test


def group_items_by_user(
    mapped_ratings: pd.DataFrame,
    user_col: str = "userIdx",
    item_col: str = "movieIdx",
) -> dict[int, set[int]]:
    """Map each user index to the set of item indices they rated."""
    if mapped_ratings.empty:
        return {}
    return mapped_ratings.groupby(user_col)[item_col].apply(set).to_dict()
