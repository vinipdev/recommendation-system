from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recsys.data.loader import load_ratings
from recsys.data.preprocessing import apply_id_mappings, build_id_mappings
from recsys.models.matrix_factorization import BiasedMFRecommender
from recsys.serving.api import app
from recsys.serving.cache import TTLCache
from recsys.serving.dependencies import ModelContext, get_cache, get_model_context

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _build_context() -> ModelContext:
    ratings = load_ratings(FIXTURES / "tiny_ratings.csv")
    user_map, movie_map = build_id_mappings(ratings)
    mapped = apply_id_mappings(ratings, user_map, movie_map)

    model = BiasedMFRecommender(n_factors=5, n_epochs=20, seed=42).fit(mapped)
    seen_items_by_user = mapped.groupby("userIdx")["movieIdx"].apply(set).to_dict()

    return ModelContext(
        model=model,
        user_id_to_index=user_map,
        movie_id_to_index=movie_map,
        seen_items_by_user=seen_items_by_user,
    )


@pytest.fixture
def client():
    context = _build_context()
    cache = TTLCache(ttl_seconds=60)
    app.dependency_overrides[get_model_context] = lambda: context
    app.dependency_overrides[get_cache] = lambda: cache

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_returns_503_when_model_not_loaded():
    app.dependency_overrides.clear()
    with TestClient(app) as test_client:
        response = test_client.get("/health")
    assert response.status_code == 503


def test_predict_returns_503_when_model_not_loaded():
    app.dependency_overrides.clear()
    with TestClient(app) as test_client:
        response = test_client.post("/predict", json={"user_id": 1, "movie_id": 1})
    assert response.status_code == 503


def test_get_recommendations_for_known_user_excludes_seen_movies(client):
    response = client.get("/users/1/recommendations", params={"n": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == 1
    assert len(body["recommendations"]) == 3

    seen_movie_ids = {1, 2, 3, 4, 5}
    recommended_ids = {item["movie_id"] for item in body["recommendations"]}
    assert recommended_ids.isdisjoint(seen_movie_ids)


def test_get_recommendations_rejects_non_positive_n(client):
    response = client.get("/users/1/recommendations", params={"n": -1})
    assert response.status_code == 422


def test_get_recommendations_for_unknown_user_returns_404(client):
    response = client.get("/users/9999/recommendations")
    assert response.status_code == 404


def test_predict_for_known_user_and_movie(client):
    response = client.post("/predict", json={"user_id": 1, "movie_id": 6})

    assert response.status_code == 200
    body = response.json()
    assert body == {"user_id": 1, "movie_id": 6, "predicted_rating": pytest.approx(body["predicted_rating"])}
    assert 0.5 <= body["predicted_rating"] <= 5.0


def test_predict_for_unknown_user_returns_404(client):
    response = client.post("/predict", json={"user_id": 9999, "movie_id": 1})
    assert response.status_code == 404


def test_predict_for_unknown_movie_returns_404(client):
    response = client.post("/predict", json={"user_id": 1, "movie_id": 9999})
    assert response.status_code == 404


def test_recommendations_are_served_from_cache_on_repeat_calls():
    context = _build_context()

    class CountingModel:
        def __init__(self, model):
            self._model = model
            self.recommend_calls = 0

        def recommend(self, *args, **kwargs):
            self.recommend_calls += 1
            return self._model.recommend(*args, **kwargs)

        def predict(self, *args, **kwargs):
            return self._model.predict(*args, **kwargs)

    counting_model = CountingModel(context.model)
    context.model = counting_model

    cache = TTLCache(ttl_seconds=60)
    app.dependency_overrides[get_model_context] = lambda: context
    app.dependency_overrides[get_cache] = lambda: cache

    try:
        with TestClient(app) as test_client:
            first = test_client.get("/users/1/recommendations", params={"n": 2})
            second = test_client.get("/users/1/recommendations", params={"n": 2})
    finally:
        app.dependency_overrides.clear()

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    assert counting_model.recommend_calls == 1
