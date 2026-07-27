from pathlib import Path

import joblib
import pytest

from recsys.cli.train import main, parse_args, train
from recsys.config import settings
from recsys.serving.dependencies import ModelContext

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def test_parse_args_uses_settings_defaults():
    args = parse_args([])

    assert args.n_factors == settings.mf_n_factors
    assert args.n_epochs == settings.mf_n_epochs
    assert args.seed == settings.random_seed


def test_parse_args_overrides_from_argv():
    args = parse_args(
        ["--ratings-path", "some/ratings.csv", "--n-factors", "7", "--n-epochs", "3", "--seed", "1"]
    )

    assert args.ratings_path == Path("some/ratings.csv")
    assert args.n_factors == 7
    assert args.n_epochs == 3
    assert args.seed == 1


def test_train_returns_model_context_fitted_on_fixture():
    args = parse_args(
        [
            "--ratings-path",
            str(FIXTURES / "tiny_ratings.csv"),
            "--n-factors",
            "3",
            "--n-epochs",
            "2",
        ]
    )

    context = train(args)

    assert isinstance(context, ModelContext)
    assert len(context.user_id_to_index) == 5
    assert len(context.movie_id_to_index) == 8
    prediction = context.model.predict(0, 0)
    assert 0.5 <= prediction <= 5.0


def test_main_writes_artifact_to_output_path(tmp_path):
    output_path = tmp_path / "model.joblib"

    main(
        [
            "--ratings-path",
            str(FIXTURES / "tiny_ratings.csv"),
            "--output-path",
            str(output_path),
            "--n-factors",
            "3",
            "--n-epochs",
            "2",
        ]
    )

    assert output_path.exists()
    loaded = joblib.load(output_path)
    assert isinstance(loaded, ModelContext)
