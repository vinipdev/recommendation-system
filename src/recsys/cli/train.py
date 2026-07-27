from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib

from recsys.cli.common import add_mf_hyperparameter_args, build_mf_model
from recsys.config import settings
from recsys.data.loader import load_ratings
from recsys.data.preprocessing import apply_id_mappings, build_id_mappings, group_items_by_user
from recsys.serving.dependencies import ModelContext


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the matrix factorization recommender on MovieLens ratings."
    )
    parser.add_argument("--ratings-path", type=Path, default=settings.data_raw_dir / "ratings.csv")
    parser.add_argument(
        "--output-path", type=Path, default=settings.data_processed_dir / "model.joblib"
    )
    add_mf_hyperparameter_args(parser)
    parser.add_argument("--sample-fraction", type=float, default=settings.sample_fraction)
    return parser.parse_args(argv)


def train(args: argparse.Namespace) -> ModelContext:
    ratings = load_ratings(args.ratings_path)
    if args.sample_fraction < 1.0:
        ratings = ratings.sample(frac=args.sample_fraction, random_state=args.seed).reset_index(
            drop=True
        )

    user_map, movie_map = build_id_mappings(ratings)
    mapped = apply_id_mappings(ratings, user_map, movie_map)

    model = build_mf_model(args).fit(mapped, n_users=len(user_map), n_items=len(movie_map))

    seen_items_by_user = group_items_by_user(mapped)
    return ModelContext(
        model=model,
        user_id_to_index=user_map,
        movie_id_to_index=movie_map,
        seen_items_by_user=seen_items_by_user,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    start = time.monotonic()
    context = train(args)
    elapsed = time.monotonic() - start

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(context, args.output_path)

    n_users = len(context.user_id_to_index)
    n_items = len(context.movie_id_to_index)
    print(
        f"Trained BiasedMFRecommender on {n_users} users x {n_items} items "
        f"in {elapsed:.1f}s -> {args.output_path}"
    )


if __name__ == "__main__":
    main()
