from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query

from recsys.config import settings
from recsys.serving.cache import TTLCache
from recsys.serving.dependencies import ModelContext, get_cache, get_model_context, load_model_context
from recsys.serving.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    RecommendationItem,
    RecommendationsResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_context = load_model_context()
    app.state.cache = TTLCache(ttl_seconds=settings.cache_ttl_seconds)
    yield


app = FastAPI(title="MovieLens Recommender", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(context: ModelContext = Depends(get_model_context)) -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/users/{user_id}/recommendations", response_model=RecommendationsResponse)
def get_recommendations(
    user_id: int,
    n: int = Query(default=10, ge=1),
    context: ModelContext = Depends(get_model_context),
    cache: TTLCache = Depends(get_cache),
) -> RecommendationsResponse:
    if user_id not in context.user_id_to_index:
        raise HTTPException(status_code=404, detail=f"unknown user_id: {user_id}")

    user_idx = context.user_id_to_index[user_id]

    def compute() -> list[RecommendationItem]:
        seen = context.seen_items_by_user.get(user_idx, set())
        item_indices = context.model.recommend(user_idx, n=n, exclude_seen=seen)
        # Recomputed via predict() rather than reusing recommend()'s internal ranking
        # score: predict() clips to the valid rating range, so the score shown here
        # always matches what /predict would return for the same pair. The extra
        # dot products are cheap (O(n * n_factors) for the typical n<=~50).
        return [
            RecommendationItem(
                movie_id=context.index_to_movie_id[item_idx],
                score=context.model.predict(user_idx, item_idx),
            )
            for item_idx in item_indices
        ]

    recommendations = cache.get_or_set(("recommendations", user_id, n), compute)
    return RecommendationsResponse(user_id=user_id, recommendations=recommendations)


@app.post("/predict", response_model=PredictResponse)
def predict(
    request: PredictRequest, context: ModelContext = Depends(get_model_context)
) -> PredictResponse:
    if request.user_id not in context.user_id_to_index:
        raise HTTPException(status_code=404, detail=f"unknown user_id: {request.user_id}")
    if request.movie_id not in context.movie_id_to_index:
        raise HTTPException(status_code=404, detail=f"unknown movie_id: {request.movie_id}")

    user_idx = context.user_id_to_index[request.user_id]
    movie_idx = context.movie_id_to_index[request.movie_id]
    predicted_rating = context.model.predict(user_idx, movie_idx)

    return PredictResponse(
        user_id=request.user_id,
        movie_id=request.movie_id,
        predicted_rating=predicted_rating,
    )
