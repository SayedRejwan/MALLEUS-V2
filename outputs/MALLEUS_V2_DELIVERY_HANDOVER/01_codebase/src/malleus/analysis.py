"""Multi-seed summaries and paired inference for ablation and baseline collections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from malleus.metrics import binary_metrics
from malleus.reporting import write_html_report
from malleus.statistics import compare_across_seeds, compare_two_models, holm_adjust

CORE_METRICS = ("roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "brier", "ece")


def summarize_seed_metrics(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, group in per_seed.groupby("model"):
        row: dict[str, Any] = {"model": model, "n_seeds": int(group["seed"].nunique())}
        for metric in CORE_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_prediction_runs(
    frame: pd.DataFrame,
    reference: str,
    split: str,
    threshold: float = 0.5,
    n_bootstrap: int = 2000,
) -> dict[str, pd.DataFrame]:
    selected_split = frame.loc[frame["split"].eq(split)]
    if selected_split.empty:
        raise ValueError(f"No prediction rows for split {split!r}")
    if reference not in set(selected_split["model"]):
        raise ValueError(f"Reference model {reference!r} is absent from {split!r} predictions")
    per_seed_rows = []
    for (model, seed), selected in selected_split.groupby(["model", "seed"]):
        metrics = binary_metrics(selected["label"].to_numpy(), selected["probability"].to_numpy(), threshold)
        per_seed_rows.append({"model": model, "seed": int(seed), "split": split, **metrics})
    per_seed = pd.DataFrame(per_seed_rows)
    summary = summarize_seed_metrics(per_seed)
    candidates = sorted(set(selected_split["model"]) - {reference})
    paired_rows = []
    seed_rows = []
    for candidate in candidates:
        common_seeds = sorted(
            set(per_seed.loc[per_seed["model"].eq(reference), "seed"])
            & set(per_seed.loc[per_seed["model"].eq(candidate), "seed"])
        )
        for seed in common_seeds:
            paired_rows.append(
                compare_two_models(
                    selected_split,
                    reference,
                    candidate,
                    seed=int(seed),
                    split=split,
                    threshold=threshold,
                    n_bootstrap=n_bootstrap,
                    bootstrap_seed=int(seed),
                )
            )
        seed_comparison = compare_across_seeds(per_seed, reference, candidate, "roc_auc")
        seed_comparison["split"] = split
        seed_rows.append(seed_comparison)
    paired = pd.DataFrame(paired_rows)
    if not paired.empty:
        for column in ("delong_p", "roc_auc_bootstrap_p", "f1_bootstrap_p", "mcnemar_p"):
            paired[f"{column}_holm"] = holm_adjust(paired[column].to_numpy())
    seeds = pd.DataFrame(seed_rows)
    if not seeds.empty:
        seeds["selected_p_holm"] = holm_adjust(seeds["selected_p"].to_numpy())
    return {
        "per_seed_metrics": per_seed,
        "multi_seed_summary": summary,
        "paired_comparisons": paired,
        "seed_comparisons": seeds,
    }


def save_run_analysis(analysis: dict[str, pd.DataFrame], output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in analysis.items():
        table.to_csv(output / f"{name}.csv", index=False)
    write_html_report(output)
