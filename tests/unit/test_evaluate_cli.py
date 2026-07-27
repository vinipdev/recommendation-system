from pathlib import Path

import pytest

from recsys.evaluation.evaluate import evaluate, main, parse_args

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _fixture_args(**overrides):
    argv = [
        "--ratings-path",
        str(FIXTURES / "tiny_ratings.csv"),
        "--n-factors",
        "3",
        "--n-epochs",
        "2",
        "--k",
        "3",
        "--min-ratings-per-user",
        "5",
    ]
    for key, value in overrides.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return parse_args(argv)


def test_parse_args_defaults():
    args = parse_args([])
    assert args.test_fraction == 0.2
    assert args.k == 10


def test_evaluate_returns_expected_metric_keys_and_valid_ranges():
    args = _fixture_args()

    metrics = evaluate(args)

    assert set(metrics) == {
        "rmse",
        "mae",
        "precision_at_3",
        "recall_at_3",
        "ndcg_at_3",
        "n_test_ratings",
        "n_eval_users",
    }
    assert metrics["rmse"] >= 0
    assert metrics["mae"] >= 0
    assert 0.0 <= metrics["precision_at_3"] <= 1.0
    assert 0.0 <= metrics["recall_at_3"] <= 1.0
    assert 0.0 <= metrics["ndcg_at_3"] <= 1.0
    assert metrics["n_test_ratings"] > 0
    assert metrics["n_eval_users"] > 0


def test_evaluate_raises_clear_error_on_empty_test_split():
    # min_ratings_per_user above every user's rating count in the fixture forces
    # everyone into train, leaving zero rows in the held-out test split.
    args = _fixture_args(min_ratings_per_user=100)

    with pytest.raises(ValueError, match="test split"):
        evaluate(args)


def test_main_prints_evaluation_report(capsys):
    main(
        [
            "--ratings-path",
            str(FIXTURES / "tiny_ratings.csv"),
            "--n-factors",
            "3",
            "--n-epochs",
            "2",
            "--k",
            "3",
        ]
    )

    output = capsys.readouterr().out
    assert "Evaluation results" in output
    assert "rmse" in output
