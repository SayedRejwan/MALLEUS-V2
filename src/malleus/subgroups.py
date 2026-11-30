"""Transparent subgroup and intersectional evaluation; no demographic inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from malleus.metrics import metrics_with_intervals


def _display_value(value: Any) -> str:
    return "MISSING" if pd.isna(value) else str(value)


def subgroup_metrics(
    frame: pd.DataFrame,
    group_column: str,
    threshold: float = 0.5,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    min_group_size: int = 30,
    seed: int = 43,
) -> pd.DataFrame:
    if group_column not in frame.columns:
        raise ValueError(
            f"Subgroup column {group_column!r} is unavailable. Supply --metadata with this column; "
            "MALLEUS never infers sex or demographics from images or names."
        )
    rows: list[dict[str, Any]] = []
    values = frame[group_column].where(frame[group_column].notna(), "MISSING").astype(str)
    for offset, value in enumerate(sorted(values.unique())):
        selected = frame.loc[values.eq(value)]
        metrics = metrics_with_intervals(
            selected["label"].to_numpy(),
            selected["probability"].to_numpy(),
            threshold=threshold,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed + offset,
        )
        metrics.update(
            {
                "group_column": group_column,
                "group_value": _display_value(value),
                "coverage": float(len(selected) / len(frame)),
                "small_sample": bool(len(selected) < min_group_size),
                "estimable": bool(selected["label"].nunique() == 2 and len(selected) >= 2),
            }
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def intersectional_metrics(
    frame: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    **kwargs: Any,
) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Intersectional columns unavailable: {missing}")
    if not columns:
        raise ValueError("At least one intersectional column is required")
    combined = frame.copy()
    name = " × ".join(columns)
    combined[name] = combined[list(columns)].apply(
        lambda row: " × ".join(_display_value(value) for value in row), axis=1
    )
    return subgroup_metrics(combined, name, **kwargs)


def disparity_summary(table: pd.DataFrame) -> dict[str, Any]:
    """Descriptive disparities only; this is not an EEOC or legal fairness determination."""
    result: dict[str, Any] = {
        "interpretation": "Descriptive subgroup disparities only; not an EEOC or legal fairness determination.",
        "groups": [],
    }
    if table.empty:
        return result
    for column, group in table.groupby("group_column", dropna=False):
        eligible = group.loc[group["estimable"] & ~group["group_value"].eq("MISSING")]
        entry: dict[str, Any] = {"group_column": column, "n_groups": int(len(eligible))}
        for metric in ("roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "brier", "ece"):
            if metric not in eligible.columns:
                entry[metric] = {"status": "unavailable"}
                continue
            values = pd.to_numeric(eligible[metric], errors="coerce").dropna()
            if values.empty:
                entry[metric] = {"status": "unavailable"}
                continue
            higher_is_better = metric not in {"brier", "ece"}
            worst_index = values.idxmin() if higher_is_better else values.idxmax()
            best_index = values.idxmax() if higher_is_better else values.idxmin()
            entry[metric] = {
                "higher_is_better": higher_is_better,
                "min": float(values.min()),
                "max": float(values.max()),
                "absolute_gap": float(values.max() - values.min()),
                "min_max_ratio": float(values.min() / values.max()) if values.max() != 0 else np.nan,
                "worst_group": str(eligible.loc[worst_index, "group"]),
                "best_group": str(eligible.loc[best_index, "group"]),
            }
        result["groups"].append(entry)
    return result


def audit_subgroups(
    frame: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    intersections: tuple[str, ...] | list[str] = (),
    **kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    tables: list[pd.DataFrame] = []
    warnings: list[str] = []
    for column in columns:
        if column not in frame.columns:
            warnings.append(f"{column}: metadata unavailable; subgroup result not computed")
            continue
        table = subgroup_metrics(frame, column, **kwargs)
        table.insert(2, "group", table["group_value"])
        tables.append(table)
    if intersections:
        if len(intersections) < 2:
            warnings.append("Intersection audit needs at least two columns")
        else:
            try:
                table = intersectional_metrics(frame, intersections, **kwargs)
                table.insert(2, "group", table["group_value"])
                tables.append(table)
            except ValueError as exc:
                warnings.append(str(exc))
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    for table in tables:
        small = table.loc[table["small_sample"], "group"].tolist()
        if small:
            warnings.append(f"Small subgroup(s), interpret with caution: {small}")
    return combined, disparity_summary(combined), warnings
