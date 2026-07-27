from pathlib import Path

import pandas as pd
import pytest

from recsys.data.loader import DataValidationError, load_movies, load_ratings

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_load_ratings_returns_expected_columns_and_dtypes():
    df = load_ratings(FIXTURES / "tiny_ratings.csv")

    assert list(df.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert pd.api.types.is_integer_dtype(df["userId"])
    assert pd.api.types.is_integer_dtype(df["movieId"])
    assert pd.api.types.is_float_dtype(df["rating"])
    assert pd.api.types.is_integer_dtype(df["timestamp"])
    assert len(df) == 29


def test_load_ratings_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ratings(tmp_path / "does_not_exist.csv")


def test_load_ratings_raises_on_missing_column(tmp_path):
    bad_csv = tmp_path / "bad_ratings.csv"
    bad_csv.write_text("userId,movieId,timestamp\n1,1,1000000000\n")

    with pytest.raises(DataValidationError):
        load_ratings(bad_csv)


def test_load_ratings_raises_on_out_of_range_rating(tmp_path):
    bad_csv = tmp_path / "bad_ratings.csv"
    bad_csv.write_text("userId,movieId,rating,timestamp\n1,1,6.0,1000000000\n")

    with pytest.raises(DataValidationError):
        load_ratings(bad_csv)


def test_load_ratings_raises_on_invalid_half_star_increment(tmp_path):
    bad_csv = tmp_path / "bad_ratings.csv"
    bad_csv.write_text("userId,movieId,rating,timestamp\n1,1,3.3,1000000000\n")

    with pytest.raises(DataValidationError):
        load_ratings(bad_csv)


def test_load_ratings_raises_on_non_numeric_rating(tmp_path):
    bad_csv = tmp_path / "bad_ratings.csv"
    bad_csv.write_text("userId,movieId,rating,timestamp\n1,1,abc,1000000000\n")

    with pytest.raises(DataValidationError):
        load_ratings(bad_csv)


def test_load_ratings_raises_on_directory_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ratings(tmp_path)


def test_load_ratings_falls_back_to_singular_kaggle_filename(tmp_path):
    singular_csv = tmp_path / "rating.csv"
    singular_csv.write_text("userId,movieId,rating,timestamp\n1,1,4.0,1000000000\n")

    df = load_ratings(tmp_path / "ratings.csv")

    assert len(df) == 1


def test_load_ratings_prefers_exact_path_over_alternate(tmp_path):
    (tmp_path / "rating.csv").write_text("userId,movieId,rating,timestamp\n1,1,4.0,1000000000\n")
    (tmp_path / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n1,1,4.0,1000000000\n2,2,3.5,1000000001\n"
    )

    df = load_ratings(tmp_path / "ratings.csv")

    assert len(df) == 2


def test_load_movies_returns_expected_columns():
    df = load_movies(FIXTURES / "tiny_movies.csv")

    assert list(df.columns) == ["movieId", "title", "genres"]
    assert pd.api.types.is_integer_dtype(df["movieId"])
    assert len(df) == 8


def test_load_movies_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_movies(tmp_path / "does_not_exist.csv")


def test_load_movies_falls_back_to_singular_kaggle_filename(tmp_path):
    singular_csv = tmp_path / "movie.csv"
    singular_csv.write_text("movieId,title,genres\n1,Toy Story (1995),Animation\n")

    df = load_movies(tmp_path / "movies.csv")

    assert len(df) == 1


def test_load_movies_raises_on_missing_column(tmp_path):
    bad_csv = tmp_path / "bad_movies.csv"
    bad_csv.write_text("movieId,title\n1,Toy Story (1995)\n")

    with pytest.raises(DataValidationError):
        load_movies(bad_csv)
