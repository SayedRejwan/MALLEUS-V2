"""Reproducible experiment artifact serialization and publication-ready figures."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def save_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def plot_roc_pr(frame: pd.DataFrame, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    y = frame["label"].to_numpy()
    p = frame["probability"].to_numpy()
    if len(np.unique(y)) < 2:
        return
    for name, x, y_values, xlabel, ylabel in (
        ("roc", *roc_curve(y, p)[:2], "False positive rate", "True positive rate"),
        ("pr", precision_recall_curve(y, p)[1], precision_recall_curve(y, p)[0], "Recall", "Precision"),
    ):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(x, y_values, color="#0b6e69")
        if name == "roc":
            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
        sns.despine()
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=180)
        plt.close(fig)


def plot_reliability(frame: pd.DataFrame, output_dir: str | Path, n_bins: int = 10) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    p = frame["probability"].to_numpy()
    y = frame["label"].to_numpy()
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    centers, observed, counts = [], [], []
    for index in range(n_bins):
        mask = bins == index
        if mask.any():
            centers.append(float(p[mask].mean()))
            observed.append(float(y[mask].mean()))
            counts.append(int(mask.sum()))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(centers, observed, "o-", color="#0b6e69", label="MALLEUS")
    for x, y_value, count in zip(centers, observed, counts):
        ax.annotate(f"n={count}", (x, y_value), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed event rate", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    sns.despine()
    fig.tight_layout()
    fig.savefig(output / "reliability.png", dpi=180)
    plt.close(fig)


def plot_robustness(table: pd.DataFrame, output_dir: str | Path) -> None:
    if table.empty:
        return
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for metric in ("roc_auc", "f1", "brier", "ece"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.lineplot(data=table, x="severity", y=metric, hue="corruption", marker="o", ax=ax)
        ax.set(xlabel="Corruption severity", ylabel=metric.replace("_", " ").upper())
        sns.despine()
        fig.tight_layout()
        fig.savefig(output / f"robustness_{metric}.png", dpi=180)
        plt.close(fig)


def plot_subgroup(table: pd.DataFrame, output_dir: str | Path) -> None:
    if table.empty:
        return
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plot_data = table.loc[table["estimable"] & ~table["group_value"].eq("MISSING")]
    if plot_data.empty:
        return
    fig, ax = plt.subplots(figsize=(max(7, len(plot_data) * 0.65), 4.5))
    sns.barplot(data=plot_data, x="group", y="roc_auc", hue="group_column", ax=ax)
    ax.tick_params(axis="x", rotation=35)
    ax.set(ylim=(0, 1), ylabel="ROC-AUC", xlabel="")
    sns.despine()
    fig.tight_layout()
    fig.savefig(output / "subgroup_roc_auc.png", dpi=180)
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows available._"
    safe = frame.copy()
    for column in safe.select_dtypes(include=["float"]).columns:
        safe[column] = safe[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    columns = [str(column) for column in safe.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in safe.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(value.replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def write_markdown_report(
    output_dir: str | Path,
    overall: dict[str, Any],
    subgroups: pd.DataFrame,
    robustness: pd.DataFrame,
    comparisons: pd.DataFrame,
    warnings: list[str],
) -> None:
    output = Path(output_dir)
    key_order = ["n", "roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "brier", "ece", "mce"]
    lines = ["# MALLEUS-V2 evaluation report", "", "## Overall", ""]
    lines.extend(
        f"- **{key}**: {overall[key]:.4f}"
        for key in key_order
        if isinstance(overall.get(key), (float, int)) and np.isfinite(overall[key])
    )
    lines.extend(
        [
            "",
            "## Subgroup performance",
            "",
            _markdown_table(
                subgroups[
                    [
                        c
                        for c in [
                            "group_column",
                            "group",
                            "n",
                            "roc_auc",
                            "f1",
                            "sensitivity",
                            "specificity",
                            "brier",
                            "ece",
                            "small_sample",
                        ]
                        if c in subgroups
                    ]
                ]
            ),
        ]
    )
    lines.extend(["", "## Noise and corruption robustness", "", _markdown_table(robustness)])
    lines.extend(["", "## Paired statistical comparisons", "", _markdown_table(comparisons)])
    lines.extend(
        [
            "",
            "## Protocol notes",
            "",
            "- Thresholds and calibration are validation-derived and frozen before test evaluation.",
            "- Confidence intervals use study-level resampling.",
            "- Seed-level tests are reported with effect sizes; few seeds limit statistical power.",
            "- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.",
        ]
    )
    if warnings:
        lines.extend(["", "## Warnings", ""] + [f"- {warning}" for warning in warnings])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html_report(output_dir: str | Path) -> None:
    """Small standalone HTML index over generated CSV/JSON/PNG artifacts."""
    output = Path(output_dir)
    sections = []
    for csv in sorted(output.glob("*.csv")):
        frame = pd.read_csv(csv)
        sections.append(
            f"<h2>{csv.stem.replace('_', ' ').title()}</h2>{frame.to_html(index=False, border=0)}"
        )
    figures = [
        f"<figure><img src='{image.name}'><figcaption>{image.stem}</figcaption></figure>"
        for image in sorted(output.glob("*.png"))
    ]
    html = (
        """<!doctype html><html><head><meta charset='utf-8'><title>MALLEUS-V2 Evaluation</title>
<style>body{font:15px system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#172526}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px;border-bottom:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}img{max-width:48%;margin:1%}figure{display:inline-block;margin:0}h1,h2{color:#0b6e69}</style></head>
<body><h1>MALLEUS-V2 evaluation report</h1><p>Generated from reconciled study-level predictions. Empty cells indicate unavailable or non-estimable metrics.</p>"""
        + "".join(sections + figures)
        + "</body></html>"
    )
    (output / "report.html").write_text(html, encoding="utf-8")
