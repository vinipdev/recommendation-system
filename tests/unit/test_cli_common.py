import argparse

import pytest

from recsys.cli.common import add_mf_hyperparameter_args, build_mf_model, positive_int
from recsys.config import settings
from recsys.models.matrix_factorization import BiasedMFRecommender


def test_add_mf_hyperparameter_args_uses_settings_defaults():
    parser = argparse.ArgumentParser()
    add_mf_hyperparameter_args(parser)

    args = parser.parse_args([])

    assert args.n_factors == settings.mf_n_factors
    assert args.n_epochs == settings.mf_n_epochs
    assert args.learning_rate == settings.mf_learning_rate
    assert args.regularization == settings.mf_regularization
    assert args.seed == settings.random_seed


def test_add_mf_hyperparameter_args_overrides_from_argv():
    parser = argparse.ArgumentParser()
    add_mf_hyperparameter_args(parser)

    args = parser.parse_args(["--n-factors", "7", "--seed", "1"])

    assert args.n_factors == 7
    assert args.seed == 1


def test_build_mf_model_uses_parsed_hyperparameters():
    parser = argparse.ArgumentParser()
    add_mf_hyperparameter_args(parser)
    args = parser.parse_args(["--n-factors", "9", "--n-epochs", "3", "--seed", "5"])

    model = build_mf_model(args)

    assert isinstance(model, BiasedMFRecommender)
    assert model.n_factors == 9
    assert model.n_epochs == 3
    assert model.seed == 5


def test_positive_int_accepts_positive_values():
    assert positive_int("3") == 3


def test_positive_int_rejects_non_positive_values():
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int("0")
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int("-1")
