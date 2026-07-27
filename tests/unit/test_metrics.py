import math

import pytest

from recsys.evaluation.metrics import mae, ndcg_at_k, precision_at_k, recall_at_k, rmse


def test_rmse_hand_computed_example():
    y_true = [3.0, 4.0, 2.0, 5.0]
    y_pred = [2.5, 4.5, 2.0, 4.0]

    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(0.375))


def test_mae_hand_computed_example():
    y_true = [3.0, 4.0, 2.0, 5.0]
    y_pred = [2.5, 4.5, 2.0, 4.0]

    assert mae(y_true, y_pred) == pytest.approx(0.5)


def test_rmse_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])


def test_mae_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        mae([1.0, 2.0], [1.0])


def test_precision_at_k_raises_on_non_positive_k():
    with pytest.raises(ValueError):
        precision_at_k([1, 2, 3], {1}, k=-1)


def test_recall_at_k_raises_on_non_positive_k():
    with pytest.raises(ValueError):
        recall_at_k([1, 2, 3], {1}, k=0)


def test_ndcg_at_k_raises_on_non_positive_k():
    with pytest.raises(ValueError):
        ndcg_at_k([1, 2, 3], {1}, k=-1)


def test_precision_at_k_hand_computed_example():
    recommended = [10, 20, 30, 40, 50]
    relevant = {20, 40, 60}

    assert precision_at_k(recommended, relevant, k=2) == pytest.approx(0.5)


def test_precision_at_k_uses_available_items_when_fewer_than_k():
    recommended = [10, 20]
    relevant = {20}

    assert precision_at_k(recommended, relevant, k=5) == pytest.approx(0.5)


def test_precision_at_k_returns_zero_for_empty_recommendations():
    assert precision_at_k([], {1, 2}, k=5) == 0.0


def test_recall_at_k_hand_computed_example():
    recommended = [10, 20, 30, 40, 50]
    relevant = {20, 40, 60}

    assert recall_at_k(recommended, relevant, k=2) == pytest.approx(1 / 3)


def test_recall_at_k_returns_zero_when_no_relevant_items():
    assert recall_at_k([1, 2, 3], set(), k=3) == 0.0


def test_ndcg_at_k_hand_computed_example():
    recommended = [1, 2, 3, 4, 5]
    relevant = {2, 4, 6}

    dcg = 1 / math.log2(2 + 1)  # item 2 is the only hit, at 0-based rank index 1
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), 3)))

    assert ndcg_at_k(recommended, relevant, k=3) == pytest.approx(dcg / idcg)


def test_ndcg_at_k_is_one_for_perfect_ranking():
    recommended = [2, 4, 6, 1, 3]
    relevant = {2, 4, 6}

    assert ndcg_at_k(recommended, relevant, k=3) == pytest.approx(1.0)


def test_ndcg_at_k_returns_zero_when_no_relevant_items():
    assert ndcg_at_k([1, 2, 3], set(), k=3) == 0.0
