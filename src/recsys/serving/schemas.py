from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class RecommendationItem(BaseModel):
    movie_id: int
    score: float


class RecommendationsResponse(BaseModel):
    user_id: int
    recommendations: list[RecommendationItem]


class PredictRequest(BaseModel):
    user_id: int
    movie_id: int


class PredictResponse(BaseModel):
    user_id: int
    movie_id: int
    predicted_rating: float
