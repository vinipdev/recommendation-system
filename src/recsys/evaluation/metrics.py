from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_arr, y_pred_arr = _as_equal_length_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


def mae(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_arr, y_pred_arr = _as_equal_length_arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr)))


def precision_at_k(recommended: Sequence, relevant: set, k: int) -> float:
    _require_positive_k(k)
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(top_k)


def recall_at_k(recommended: Sequence, relevant: set, k: int) -> float:
    _require_positive_k(k)
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence, relevant: set, k: int) -> float:
    _require_positive_k(k)
    if not relevant:
        return 0.0

    top_k = recommended[:k]
    dcg = sum(
        (1.0 if item in relevant else 0.0) / math.log2(rank + 2)
        for rank, item in enumerate(top_k)
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def _require_positive_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be a positive integer, got {k}")


def _as_equal_length_arrays(
    y_true: Iterable[float], y_pred: Iterable[float]
) -> tuple[np.ndarray, np.ndarray]:
    y_true_arr = np.asarray(list(y_true), dtype=float)
    y_pred_arr = np.asarray(list(y_pred), dtype=float)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {y_true_arr.shape[0]} "
            f"and {y_pred_arr.shape[0]}"
        )
    return y_true_arr, y_pred_arr
