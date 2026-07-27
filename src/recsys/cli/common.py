from __future__ import annotations

import argparse

from recsys.config import settings
from recsys.models.matrix_factorization import BiasedMFRecommender


def add_mf_hyperparameter_args(parser: argparse.ArgumentParser) -> None:
    """Add the matrix factorization hyperparameter flags shared by train/evaluate CLIs."""
    parser.add_argument("--n-factors", type=int, default=settings.mf_n_factors)
    parser.add_argument("--n-epochs", type=int, default=settings.mf_n_epochs)
    parser.add_argument("--learning-rate", type=float, default=settings.mf_learning_rate)
    parser.add_argument("--regularization", type=float, default=settings.mf_regularization)
    parser.add_argument("--seed", type=int, default=settings.random_seed)


def build_mf_model(args: argparse.Namespace) -> BiasedMFRecommender:
    """Construct a BiasedMFRecommender from args parsed via add_mf_hyperparameter_args."""
    return BiasedMFRecommender(
        n_factors=args.n_factors,
        n_epochs=args.n_epochs,
        learning_rate=args.learning_rate,
        regularization=args.regularization,
        seed=args.seed,
    )


def positive_int(value: str) -> int:
    """argparse type that rejects zero/negative integers with a clean CLI error."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return parsed
