from __future__ import annotations

from pathlib import Path

import pandas as pd

from recsys.rating_scale import MAX_RATING, MIN_RATING, RATING_STEP

RATINGS_COLUMNS = ["userId", "movieId", "rating", "timestamp"]
MOVIES_COLUMNS = ["movieId", "title", "genres"]


class DataValidationError(ValueError):
    pass


def load_ratings(path: str | Path) -> pd.DataFrame:
    path = _resolve_alternate_name(Path(path), "rating.csv")
    _require_exists(path)
    df = pd.read_csv(path)
    _require_columns(df, RATINGS_COLUMNS, path)

    numeric_rating = pd.to_numeric(df["rating"], errors="coerce")
    if numeric_rating.isna().any():
        raise DataValidationError(f"{path}: rating column contains non-numeric values")
    df["rating"] = numeric_rating

    if not df["rating"].between(MIN_RATING, MAX_RATING).all():
        raise DataValidationError(
            f"{path}: ratings must be between {MIN_RATING} and {MAX_RATING}"
        )
    if not (((df["rating"] / RATING_STEP) % 1 == 0)).all():
        raise DataValidationError(f"{path}: ratings must be in {RATING_STEP}-star increments")

    return df


def load_movies(path: str | Path) -> pd.DataFrame:
    path = _resolve_alternate_name(Path(path), "movie.csv")
    _require_exists(path)
    df = pd.read_csv(path)
    _require_columns(df, MOVIES_COLUMNS, path)
    return df


def _resolve_alternate_name(path: Path, alternate_name: str) -> Path:
    """Fall back to a sibling file named `alternate_name` if `path` doesn't exist.

    Some Kaggle MovieLens mirrors ship singular file names (`rating.csv`,
    `movie.csv`) instead of the original GroupLens names (`ratings.csv`,
    `movies.csv`) the rest of the codebase defaults to.
    """
    if path.exists():
        return path
    alternate = path.with_name(alternate_name)
    return alternate if alternate.exists() else path


def _require_exists(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")


def _require_columns(df: pd.DataFrame, expected: list[str], path: Path) -> None:
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise DataValidationError(f"{path}: missing columns {missing}")
