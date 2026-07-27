from pathlib import Path

import pandas as pd
import pytest

from recsys.data.loader import load_ratings
from recsys.data.preprocessing import (
    apply_id_mappings,
    build_id_mappings,
    group_items_by_user,
    train_test_split,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture
def ratings() -> pd.DataFrame:
    return load_ratings(FIXTURES / "tiny_ratings.csv")


def test_build_id_mappings_produces_contiguous_zero_based_indices(ratings):
    user_map, movie_map = build_id_mappings(ratings)

    assert sorted(user_map.values()) == list(range(ratings["userId"].nunique()))
    assert sorted(movie_map.values()) == list(range(ratings["movieId"].nunique()))
    assert set(user_map.keys()) == set(ratings["userId"].unique().tolist())
    assert set(movie_map.keys()) == set(ratings["movieId"].unique().tolist())


def test_build_id_mappings_is_reversible(ratings):
    user_map, movie_map = build_id_mappings(ratings)
    inverse_user_map = {idx: uid for uid, idx in user_map.items()}

    for user_id, idx in user_map.items():
        assert inverse_user_map[idx] == user_id


def test_apply_id_mappings_adds_contiguous_index_columns(ratings):
    user_map, movie_map = build_id_mappings(ratings)

    mapped = apply_id_mappings(ratings, user_map, movie_map)

    assert (mapped["userIdx"] == mapped["userId"].map(user_map)).all()
    assert (mapped["movieIdx"] == mapped["movieId"].map(movie_map)).all()
    assert pd.api.types.is_integer_dtype(mapped["userIdx"])
    assert pd.api.types.is_integer_dtype(mapped["movieIdx"])


def test_apply_id_mappings_raises_on_unknown_id(ratings):
    user_map, movie_map = build_id_mappings(ratings)
    unknown_movie_map = {k: v for k, v in movie_map.items() if k != 1}

    with pytest.raises(KeyError):
        apply_id_mappings(ratings, user_map, unknown_movie_map)


def test_train_test_split_keeps_low_activity_users_entirely_in_train(ratings):
    # users 1, 2, 3 have 5 ratings each; users 4 (6) and 5 (8) clear the threshold of 6.
    train, test = train_test_split(ratings, test_fraction=0.2, min_ratings_per_user=6)

    for user_id in (1, 2, 3):
        assert (test["userId"] == user_id).sum() == 0
        assert (train["userId"] == user_id).sum() == (ratings["userId"] == user_id).sum()


def test_train_test_split_with_zero_test_fraction_keeps_everything_in_train(ratings):
    train, test = train_test_split(ratings, test_fraction=0.0, min_ratings_per_user=1)

    assert len(test) == 0
    assert len(train) == len(ratings)


def test_train_test_split_never_leaks_a_single_rating_into_test():
    single_rating_ratings = pd.DataFrame(
        {
            "userId": [1],
            "movieId": [1],
            "rating": [4.0],
            "timestamp": [1000000000],
        }
    )

    train, test = train_test_split(single_rating_ratings, test_fraction=0.5, min_ratings_per_user=1)

    assert len(test) == 0
    assert len(train) == 1


def test_train_test_split_holds_out_most_recent_ratings_per_user(ratings):
    train, test = train_test_split(ratings, test_fraction=0.2, min_ratings_per_user=6)

    for user_id in (4, 5):
        user_test = test[test["userId"] == user_id]
        user_train = train[train["userId"] == user_id]
        assert user_test["timestamp"].min() > user_train["timestamp"].max()


def test_train_test_split_preserves_all_rows_with_no_overlap(ratings):
    train, test = train_test_split(ratings, test_fraction=0.2, min_ratings_per_user=6)

    assert len(train) + len(test) == len(ratings)
    assert set(train.index).isdisjoint(set(test.index))


def test_group_items_by_user_maps_each_user_to_their_item_set(ratings):
    user_map, movie_map = build_id_mappings(ratings)
    mapped = apply_id_mappings(ratings, user_map, movie_map)

    grouped = group_items_by_user(mapped)

    assert grouped[0] == {0, 1, 2, 3, 4}  # user 1 rated movies 1-5 -> movieIdx 0-4
    assert set(grouped) == set(mapped["userIdx"].unique())


def test_group_items_by_user_returns_empty_dict_for_empty_input():
    empty = pd.DataFrame({"userIdx": [], "movieIdx": []})
    assert group_items_by_user(empty) == {}
