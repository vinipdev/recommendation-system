from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recsys.data.loader import load_ratings
from recsys.data.preprocessing import apply_id_mappings, build_id_mappings
from recsys.evaluation.metrics import rmse
from recsys.models.base import Recommender
from recsys.models.matrix_factorization import BiasedMFRecommender

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture
def train_ratings() -> pd.DataFrame:
    ratings = load_ratings(FIXTURES / "tiny_ratings.csv")
    user_map, movie_map = build_id_mappings(ratings)
    return apply_id_mappings(ratings, user_map, movie_map)


def _fit_model(train_ratings, **overrides) -> BiasedMFRecommender:
    params = dict(n_factors=5, n_epochs=10, learning_rate=0.05, regularization=0.02, seed=42)
    params.update(overrides)
    return BiasedMFRecommender(**params).fit(train_ratings)


def test_is_a_recommender(train_ratings):
    model = _fit_model(train_ratings)
    assert isinstance(model, Recommender)


def test_fit_returns_self(train_ratings):
    model = BiasedMFRecommender(n_factors=5, n_epochs=10, seed=42)
    assert model.fit(train_ratings) is model


def test_fit_raises_on_missing_columns():
    bad_df = pd.DataFrame({"userId": [1], "movieId": [1], "rating": [4.0]})
    model = BiasedMFRecommender(n_factors=2, n_epochs=1)

    with pytest.raises(ValueError):
        model.fit(bad_df)


def test_fit_accepts_explicit_universe_size_larger_than_observed_indices():
    # simulates evaluating on a held-out split where some item never appears in train
    train_df = pd.DataFrame(
        {
            "userIdx": [0, 0, 1],
            "movieIdx": [0, 1, 0],
            "rating": [4.0, 3.0, 5.0],
        }
    )
    model = BiasedMFRecommender(n_factors=2, n_epochs=1, seed=1)

    model.fit(train_df, n_users=2, n_items=5)

    # movieIdx 4 was never seen in train_df but must still be predictable
    prediction = model.predict(0, 4)
    assert 0.5 <= prediction <= 5.0


def test_predict_raises_if_not_fitted():
    model = BiasedMFRecommender()
    with pytest.raises(RuntimeError):
        model.predict(0, 0)


def test_recommend_raises_if_not_fitted():
    model = BiasedMFRecommender()
    with pytest.raises(RuntimeError):
        model.recommend(0)


def test_predict_returns_float_within_rating_range(train_ratings):
    model = _fit_model(train_ratings)

    prediction = model.predict(0, 0)

    assert isinstance(prediction, float)
    assert 0.5 <= prediction <= 5.0


def test_predict_is_deterministic_with_fixed_seed(train_ratings):
    model_a = _fit_model(train_ratings, seed=7)
    model_b = _fit_model(train_ratings, seed=7)

    for user_idx in range(train_ratings["userIdx"].nunique()):
        for item_idx in range(train_ratings["movieIdx"].nunique()):
            assert model_a.predict(user_idx, item_idx) == pytest.approx(
                model_b.predict(user_idx, item_idx)
            )


def test_fit_lowers_training_rmse_via_learning(train_ratings):
    naive_rmse = rmse(
        train_ratings["rating"], np.full(len(train_ratings), train_ratings["rating"].mean())
    )

    model = _fit_model(train_ratings, n_factors=5, n_epochs=200, learning_rate=0.05)
    predictions = [
        model.predict(row.userIdx, row.movieIdx) for row in train_ratings.itertuples()
    ]
    trained_rmse = rmse(train_ratings["rating"], predictions)

    assert trained_rmse < naive_rmse


def test_recommend_excludes_seen_items_and_respects_n(train_ratings):
    model = _fit_model(train_ratings)
    seen = {0, 1, 2}

    recommendations = model.recommend(0, n=3, exclude_seen=seen)

    assert len(recommendations) == 3
    assert set(recommendations).isdisjoint(seen)
    assert all(0 <= item < train_ratings["movieIdx"].nunique() for item in recommendations)


def test_recommend_raises_on_non_positive_n(train_ratings):
    model = _fit_model(train_ratings)
    with pytest.raises(ValueError):
        model.recommend(0, n=-1)
