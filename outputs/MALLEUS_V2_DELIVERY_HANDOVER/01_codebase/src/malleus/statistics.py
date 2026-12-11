"""Paired model comparison: DeLong, bootstrap, McNemar, seed tests, Holm correction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from malleus.metrics import metric_function
from malleus.predictions import select_run


def _midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    n = len(values)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_values[j] == sorted_values[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    result = np.empty(n, dtype=float)
    result[order] = midranks
    return result


def _fast_delong(predictions: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Covariance of correlated DeLong AUC estimators, rows ordered positives first."""
    m = label_1_count
    n = predictions.shape[1] - m
    if m < 2 or n < 2:
        raise ValueError(
            "DeLong requires at least two positive and two negative studies for covariance estimation"
        )
    k = predictions.shape[0]
    positive = predictions[:, :m]
    negative = predictions[:, m:]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(positive[r])
        ty[r] = _midrank(negative[r])
        tz[r] = _midrank(predictions[r])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01, bias=False))
    sy = np.atleast_2d(np.cov(v10, bias=False))
    covariance = sx / m + sy / n
    return aucs, covariance


def delong_test(y_true: np.ndarray, probability_a: np.ndarray, probability_b: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(probability_a, dtype=float)
    b = np.asarray(probability_b, dtype=float)
    if not (len(y) == len(a) == len(b)) or not np.isin(y, [0, 1]).all():
        raise ValueError("DeLong inputs must be aligned binary labels and probabilities")
    order = np.argsort(-y, kind="stable")
    ordered_y = y[order]
    m = int(ordered_y.sum())
    aucs, covariance = _fast_delong(np.vstack([a[order], b[order]]), m)
    difference = float(aucs[0] - aucs[1])
    variance = float(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    if variance <= np.finfo(float).eps:
        z_score = 0.0 if abs(difference) <= np.finfo(float).eps else np.sign(difference) * np.inf
        p_value = 1.0 if z_score == 0 else 0.0
    else:
        z_score = difference / np.sqrt(variance)
        p_value = float(2 * stats.norm.sf(abs(z_score)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "auc_difference": difference,
        "delong_variance": variance,
        "delong_z": float(z_score),
        "delong_p": p_value,
    }


def paired_bootstrap(
    y_true: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 43,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(probability_a, dtype=float)
    b = np.asarray(probability_b, dtype=float)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("Paired bootstrap inputs must have equal lengths")
    observed = float(statistic(y, a) - statistic(y, b))
    if n_bootstrap < 1:
        return {"difference": observed, "ci_low": np.nan, "ci_high": np.nan, "bootstrap_p": np.nan}
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y), len(y))
        if len(np.unique(y[indices])) < 2:
            continue
        value = float(statistic(y[indices], a[indices]) - statistic(y[indices], b[indices]))
        if np.isfinite(value):
            differences.append(value)
    if not differences:
        return {"difference": observed, "ci_low": np.nan, "ci_high": np.nan, "bootstrap_p": np.nan}
    values = np.asarray(differences)
    alpha = (1 - confidence_level) / 2
    low, high = np.quantile(values, [alpha, 1 - alpha])
    # Plus-one correction prevents a finite Monte Carlo run from claiming p=0.
    left = (np.count_nonzero(values <= 0) + 1) / (len(values) + 1)
    right = (np.count_nonzero(values >= 0) + 1) / (len(values) + 1)
    return {
        "difference": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_p": float(min(1.0, 2 * min(left, right))),
        "bootstrap_valid": float(len(values)),
    }


def mcnemar_exact(
    y_true: np.ndarray, probability_a: np.ndarray, probability_b: np.ndarray, threshold: float
) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=int)
    pred_a = np.asarray(probability_a) >= threshold
    pred_b = np.asarray(probability_b) >= threshold
    correct_a = pred_a == y
    correct_b = pred_b == y
    b = int(np.count_nonzero(correct_a & ~correct_b))
    c = int(np.count_nonzero(~correct_a & correct_b))
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    odds_ratio = b / c if c else (np.inf if b else np.nan)
    return {"a_correct_b_wrong": b, "a_wrong_b_correct": c, "mcnemar_odds_ratio": odds_ratio, "mcnemar_p": p}


def compare_two_models(
    frame: pd.DataFrame,
    model_a: str,
    model_b: str,
    seed: int | None = None,
    split: str | None = None,
    threshold: float = 0.5,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    bootstrap_seed: int = 43,
) -> dict[str, Any]:
    left = select_run(frame, model_a, seed, split)
    right = select_run(frame, model_b, seed, split)
    merged = left[["study_id", "label", "probability"]].merge(
        right[["study_id", "label", "probability"]],
        on="study_id",
        how="inner",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    if merged.empty or len(merged) != len(left) or len(merged) != len(right):
        raise ValueError("Paired comparison requires identical study sets for both models")
    if not merged["label_a"].equals(merged["label_b"]):
        raise ValueError("Ground-truth labels differ between models")
    y = merged["label_a"].to_numpy()
    a = merged["probability_a"].to_numpy()
    b = merged["probability_b"].to_numpy()
    result: dict[str, Any] = {
        "model_a": model_a,
        "model_b": model_b,
        "seed": seed,
        "split": split or str(left["split"].iloc[0]),
        "n_paired": int(len(merged)),
        "threshold": threshold,
    }
    result.update(delong_test(y, a, b))
    for name in ("roc_auc", "pr_auc", "f1", "brier", "ece"):
        bootstrap = paired_bootstrap(
            y, a, b, metric_function(name, threshold), n_bootstrap, confidence_level, bootstrap_seed
        )
        result[f"{name}_difference"] = bootstrap["difference"]
        result[f"{name}_ci_low"] = bootstrap["ci_low"]
        result[f"{name}_ci_high"] = bootstrap["ci_high"]
        result[f"{name}_bootstrap_p"] = bootstrap["bootstrap_p"]
    result.update(mcnemar_exact(y, a, b, threshold))
    return result


def compare_across_seeds(
    per_seed_metrics: pd.DataFrame,
    model_a: str,
    model_b: str,
    metric: str = "roc_auc",
    alpha: float = 0.05,
) -> dict[str, Any]:
    required = {"model", "seed", metric}
    if not required.issubset(per_seed_metrics.columns):
        raise ValueError(f"Seed table requires columns {sorted(required)}")
    a = per_seed_metrics.loc[per_seed_metrics["model"].eq(model_a), ["seed", metric]]
    b = per_seed_metrics.loc[per_seed_metrics["model"].eq(model_b), ["seed", metric]]
    paired = a.merge(b, on="seed", suffixes=("_a", "_b"), validate="one_to_one").dropna()
    n = len(paired)
    if n < 2:
        raise ValueError("At least two matched seeds are required; three or more are strongly recommended")
    values_a = paired[f"{metric}_a"].to_numpy(float)
    values_b = paired[f"{metric}_b"].to_numpy(float)
    differences = values_a - values_b
    t_result = stats.ttest_rel(values_a, values_b)
    if np.allclose(differences, differences[0]):
        shapiro_p = np.nan
        normal = abs(differences[0]) == 0
    elif n >= 3:
        shapiro_p = float(stats.shapiro(differences).pvalue)
        normal = bool(shapiro_p >= alpha)
    else:
        shapiro_p = np.nan
        normal = False
    wilcoxon_p = np.nan
    if not np.allclose(differences, 0):
        wilcoxon_p = float(stats.wilcoxon(values_a, values_b, alternative="two-sided").pvalue)
    else:
        wilcoxon_p = 1.0
    selected = "paired_t" if n >= 5 and normal else "wilcoxon"
    if n < 5:
        selection_reason = (
            "Fewer than five seed pairs: Wilcoxon selected because normality is not reliably diagnosable"
        )
    else:
        selection_reason = "Shapiro-Wilk normality diagnostic on paired seed differences"
    sd = float(np.std(differences, ddof=1))
    cohens_dz = float(np.mean(differences) / sd) if sd > 0 else (0.0 if np.mean(differences) == 0 else np.inf)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "metric": metric,
        "n_matched_seeds": n,
        "mean_a": float(np.mean(values_a)),
        "mean_b": float(np.mean(values_b)),
        "mean_difference": float(np.mean(differences)),
        "paired_t_statistic": float(t_result.statistic),
        "paired_t_p": float(t_result.pvalue),
        "shapiro_p": shapiro_p,
        "wilcoxon_p": wilcoxon_p,
        "selected_test": selected,
        "selected_p": float(t_result.pvalue) if selected == "paired_t" else wilcoxon_p,
        "selection_reason": selection_reason,
        "cohens_dz": cohens_dz,
        "warning": "Seed-level inference has low power with few seeds; report effect sizes and study-level paired CIs together.",
    }


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    valid_indices = np.flatnonzero(np.isfinite(p))
    if not len(valid_indices):
        return adjusted
    valid = np.clip(p[valid_indices], 0, 1)
    order = np.argsort(valid)
    running = 0.0
    m = len(valid)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * valid[index])
        adjusted[valid_indices[index]] = min(1.0, running)
    return adjusted


def compare_all_to_reference(
    frame: pd.DataFrame, reference: str, models: list[str] | None = None, **kwargs: Any
) -> pd.DataFrame:
    candidates = models or sorted(model for model in frame["model"].unique() if model != reference)
    rows = [compare_two_models(frame, reference, candidate, **kwargs) for candidate in candidates]
    result = pd.DataFrame(rows)
    for column in ("delong_p", "roc_auc_bootstrap_p", "f1_bootstrap_p", "mcnemar_p"):
        if column in result:
            result[f"{column}_holm"] = holm_adjust(result[column].to_numpy())
    return result
