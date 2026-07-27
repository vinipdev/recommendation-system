from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
from fastapi import HTTPException, Request

from recsys.config import settings
from recsys.models.base import Recommender
from recsys.serving.cache import TTLCache


@dataclass
class ModelContext:
    model: Recommender
    user_id_to_index: dict[int, int]
    movie_id_to_index: dict[int, int]
    seen_items_by_user: dict[int, set[int]] = field(default_factory=dict)
    index_to_movie_id: dict[int, int] = field(init=False)

    def __post_init__(self) -> None:
        self.index_to_movie_id = {
            index: movie_id for movie_id, index in self.movie_id_to_index.items()
        }


def load_model_context(artifact_path: Path | None = None) -> ModelContext | None:
    """Load a serialized ModelContext, or None if no trained artifact exists yet."""
    path = artifact_path or (settings.data_processed_dir / "model.joblib")
    if not path.exists():
        return None
    return joblib.load(path)


def get_model_context(request: Request) -> ModelContext:
    context: ModelContext | None = getattr(request.app.state, "model_context", None)
    if context is None:
        raise HTTPException(
            status_code=503,
            detail="model context not initialized; train and load a model first",
        )
    return context


def get_cache(request: Request) -> TTLCache:
    return request.app.state.cache
