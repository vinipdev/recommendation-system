from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from recsys.config import settings
from recsys.data.loader import load_ratings
from recsys.data.preprocessing import apply_id_mappings, build_id_mappings, train_test_split
from recsys.evaluation.metrics import mae, ndcg_at_k, precision_at_k, recall_at_k, rmse
from recsys.models.matrix_factorization import BiasedMFRecommender


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the matrix factorization recommender on a held-out split."
    )
    parser.add_argument("--ratings-path", type=Path, default=settings.data_raw_dir / "ratings.csv")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--min-ratings-per-user", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n-factors", type=int, default=settings.mf_n_factors)
    parser.add_argument("--n-epochs", type=int, default=settings.mf_n_epochs)
    parser.add_argument("--learning-rate", type=float, default=settings.mf_learning_rate)
    parser.add_argument("--regularization", type=float, default=settings.mf_regularization)
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    return parser.parse_args(argv)


def evaluate(args: argparse.Namespace) -> dict[str, float]:
    ratings = load_ratings(args.ratings_path)
    train_df, test_df = train_test_split(
        ratings,
        test_fraction=args.test_fraction,
        min_ratings_per_user=args.min_ratings_per_user,
    )

    if len(test_df) == 0:
        raise ValueError(
            "the held-out test split is empty; lower --min-ratings-per-user or raise "
            "--test-fraction so at least one user qualifies for evaluation"
        )

    user_map, movie_map = build_id_mappings(ratings)
    train_mapped = apply_id_mappings(train_df, user_map, movie_map)
    test_mapped = apply_id_mappings(test_df, user_map, movie_map)

    model = BiasedMFRecommender(
        n_factors=args.n_factors,
        n_epochs=args.n_epochs,
        learning_rate=args.learning_rate,
        regularization=args.regularization,
        seed=args.seed,
    ).fit(train_mapped, n_users=len(user_map), n_items=len(movie_map))

    y_true = test_mapped["rating"].tolist()
    y_pred = [model.predict(row.userIdx, row.movieIdx) for row in test_mapped.itertuples()]

    relevant_by_user: dict[int, set[int]] = {}
    for row in test_mapped.itertuples():
        relevant_by_user.setdefault(row.userIdx, set()).add(row.movieIdx)

    seen_by_user: dict[int, set[int]] = {}
    for row in train_mapped.itertuples():
        seen_by_user.setdefault(row.userIdx, set()).add(row.movieIdx)

    precisions, recalls, ndcgs = [], [], []
    for user_idx, relevant in relevant_by_user.items():
        recommended = model.recommend(
            user_idx, n=args.k, exclude_seen=seen_by_user.get(user_idx, set())
        )
        precisions.append(precision_at_k(recommended, relevant, args.k))
        recalls.append(recall_at_k(recommended, relevant, args.k))
        ndcgs.append(ndcg_at_k(recommended, relevant, args.k))

    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        f"precision_at_{args.k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall_at_{args.k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg_at_{args.k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "n_test_ratings": len(test_mapped),
        "n_eval_users": len(relevant_by_user),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metrics = evaluate(args)

    print("Evaluation results:")
    for key, value in metrics.items():
        formatted = f"{value:.4f}" if isinstance(value, float) else str(value)
        print(f"  {key}: {formatted}")


if __name__ == "__main__":
    main()
