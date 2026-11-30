"""Discrimination, clinical decision, and calibration metrics with uncertainty."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

Array = np.ndarray


def _arrays(y_true: Array | list, probability: Array | list) -> tuple[Array, Array]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(probability, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and probability must be nonempty, equally sized 1-D arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid binary labels or probabilities")
    return y, p


def expected_calibration_error(
    y_true: Array | list,
    probability: Array | list,
    n_bins: int = 10,
    strategy: str = "uniform",
    return_mce: bool = False,
) -> float | tuple[float, float]:
    y, p = _arrays(y_true, probability)
    if n_bins < 2:
        raise ValueError("n_bins must be >=2")
    if strategy == "uniform":
        # Right-inclusive final edge ensures p=1 is retained.
        bin_ids = np.minimum((p * n_bins).astype(int), n_bins - 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            bin_ids = np.zeros(len(p), dtype=int)
        else:
            bin_ids = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    ece = 0.0
    mce = 0.0
    for bin_id in np.unique(bin_ids):
        mask = bin_ids == bin_id
        gap = abs(float(y[mask].mean()) - float(p[mask].mean()))
        ece += float(mask.mean()) * gap
        mce = max(mce, gap)
    return (float(ece), float(mce)) if return_mce else float(ece)


def _calibration_regression(y: Array, p: Array) -> tuple[float, float, float]:
    if len(np.unique(y)) < 2 or np.all(p == p[0]):
        return np.nan, np.nan, np.nan
    # Logistic calibration coefficients are not finite under complete/quasi-complete separation.
    if max(p[y == 0]) < min(p[y == 1]) or max(p[y == 1]) < min(p[y == 0]):
        return np.nan, np.nan, np.nan
    logits = logit(np.clip(p, 1e-6, 1 - 1e-6))

    def objective(params: Array) -> float:
        intercept, slope = params
        q = np.clip(expit(intercept + slope * logits), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    fit = minimize(objective, x0=np.array([0.0, 1.0]), method="BFGS")
    intercept, slope = fit.x if fit.success else (np.nan, np.nan)

    def intercept_only(a: Array) -> float:
        q = np.clip(expit(a[0] + logits), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    citl_fit = minimize(intercept_only, x0=np.array([0.0]), method="BFGS")
    citl = float(citl_fit.x[0]) if citl_fit.success else np.nan
    return citl, float(intercept), float(slope)


def binary_metrics(
    y_true: Array | list,
    probability: Array | list,
    threshold: float = 0.5,
    n_bins: int = 10,
    calibration_binning: str = "uniform",
) -> dict[str, Any]:
    y, p = _arrays(y_true, probability)
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between 0 and 1")
    prediction = (p >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    balanced_accuracy = (
        float(np.mean([sensitivity, specificity]))
        if np.isfinite(sensitivity) and np.isfinite(specificity)
        else np.nan
    )
    mcc_denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else 0.0
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    log_loss = -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
    ece, mce = expected_calibration_error(y, p, n_bins, calibration_binning, True)
    citl, calibration_intercept, calibration_slope = _calibration_regression(y, p)
    both_classes = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int(len(y) - y.sum()),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if y.sum() else np.nan,
        "accuracy": float((prediction == y).mean()),
        "balanced_accuracy": balanced_accuracy,
        "f1": float(f1),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "npv": float(npv),
        "mcc": float(mcc),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss),
        "ece": ece,
        "mce": mce,
        "calibration_in_the_large": citl,
        "calibration_intercept": calibration_intercept,
        "calibration_slope": calibration_slope,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def metric_function(name: str, threshold: float = 0.5) -> Callable[[Array, Array], float]:
    def compute(y: Array, p: Array) -> float:
        return float(binary_metrics(y, p, threshold=threshold)[name])

    return compute


def bootstrap_interval(
    y_true: Array | list,
    probability: Array | list,
    statistic: Callable[[Array, Array], float],
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 43,
) -> dict[str, float]:
    y, p = _arrays(y_true, probability)
    if n_bootstrap < 1:
        return {"ci_low": np.nan, "ci_high": np.nan, "bootstrap_valid": 0.0}
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    # Resampling is at study level. Invalid one-class replicates are skipped, never silently zero-filled.
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y), len(y))
        if len(np.unique(y[indices])) < 2:
            continue
        value = float(statistic(y[indices], p[indices]))
        if np.isfinite(value):
            estimates.append(value)
    if not estimates:
        return {"ci_low": np.nan, "ci_high": np.nan, "bootstrap_valid": 0.0}
    alpha = (1 - confidence_level) / 2
    low, high = np.quantile(estimates, [alpha, 1 - alpha])
    return {"ci_low": float(low), "ci_high": float(high), "bootstrap_valid": float(len(estimates))}


def metrics_with_intervals(
    y_true: Array | list,
    probability: Array | list,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    n_bins: int = 10,
    calibration_binning: str = "uniform",
    seed: int = 43,
    interval_metrics: tuple[str, ...] = (
        "roc_auc",
        "pr_auc",
        "f1",
        "sensitivity",
        "specificity",
        "brier",
        "ece",
    ),
) -> dict[str, Any]:
    result = binary_metrics(y_true, probability, threshold, n_bins, calibration_binning)
    result["confidence_level"] = confidence_level
    for index, name in enumerate(interval_metrics):
        interval = bootstrap_interval(
            y_true,
            probability,
            metric_function(name, threshold),
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed + index,
        )
        result[f"{name}_ci_low"] = interval["ci_low"]
        result[f"{name}_ci_high"] = interval["ci_high"]
    result["bootstrap_samples_requested"] = n_bootstrap
    return result
