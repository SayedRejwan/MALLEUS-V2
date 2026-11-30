"""Single reconciled evaluation path used by CLI, reports, baselines, and ablations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from malleus.calibration import TemperatureScaler, fit_temperature
from malleus.config import EvaluationConfig
from malleus.metrics import metrics_with_intervals
from malleus.predictions import load_predictions, select_run
from malleus.reporting import (
    git_commit,
    plot_reliability,
    plot_roc_pr,
    plot_subgroup,
    save_json,
    write_html_report,
    write_markdown_report,
)
from malleus.subgroups import audit_subgroups


def evaluate_run(
    predictions_path: str | Path,
    output_dir: str | Path,
    model: str,
    seed: int | None = None,
    split: str = "test",
    metadata_path: str | Path | None = None,
    validation_predictions_path: str | Path | None = None,
    calibrate: bool = False,
    config: EvaluationConfig | None = None,
) -> dict[str, Any]:
    settings = config or EvaluationConfig()
    settings.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = load_predictions(predictions_path, metadata_path)
    selected = select_run(frame, model, seed, split).copy()
    resolved_seed = int(selected["seed"].iloc[0])
    warnings: list[str] = []
    scaler: TemperatureScaler | None = None
    if calibrate:
        if validation_predictions_path is None:
            raise ValueError(
                "--calibrate requires --validation-predictions; test labels are never used for fitting"
            )
        validation = load_predictions(validation_predictions_path)
        validation = select_run(validation, model, resolved_seed, "validation")
        scaler = fit_temperature(
            validation["label"].to_numpy(),
            validation["probability"].to_numpy(),
            model=model,
            seed=resolved_seed,
        )
        selected["probability"] = scaler.transform(selected["probability"].to_numpy())
        scaler.save(output / "calibration.json")
    overall = metrics_with_intervals(
        selected["label"].to_numpy(),
        selected["probability"].to_numpy(),
        threshold=settings.threshold,
        n_bootstrap=settings.bootstrap_samples,
        confidence_level=settings.confidence_level,
        n_bins=settings.calibration_bins,
        calibration_binning=settings.calibration_binning,
        seed=resolved_seed,
    )
    overall.update(
        {
            "model": model,
            "seed": resolved_seed,
            "split": split,
            "calibrated": calibrate,
            "git_commit": git_commit(),
        }
    )
    selected.to_csv(output / "evaluated_predictions.csv", index=False)
    pd.DataFrame([overall]).to_csv(output / "overall.csv", index=False)
    save_json(output / "overall.json", overall)
    subgroup_table, disparity, subgroup_warnings = audit_subgroups(
        selected,
        settings.subgroup_columns,
        settings.intersectional_columns,
        threshold=settings.threshold,
        n_bootstrap=settings.bootstrap_samples,
        confidence_level=settings.confidence_level,
        min_group_size=settings.min_group_size,
        seed=resolved_seed,
    )
    warnings.extend(subgroup_warnings)
    subgroup_table.to_csv(output / "subgroups.csv", index=False)
    save_json(output / "disparities.json", disparity)
    save_json(
        output / "protocol.json",
        {
            "model": model,
            "seed": resolved_seed,
            "split": split,
            "threshold": settings.threshold,
            "threshold_origin": "externally supplied and frozen; no test-set optimization",
            "calibration": "validation-fitted temperature scaling" if calibrate else "none",
            "subgroup_policy": "observed metadata only; no demographic inference",
            "git_commit": overall["git_commit"],
        },
    )
    plot_roc_pr(selected, output)
    plot_reliability(selected, output, settings.calibration_bins)
    plot_subgroup(subgroup_table, output)
    empty = pd.DataFrame()
    write_markdown_report(output, overall, subgroup_table, empty, empty, warnings)
    write_html_report(output)
    save_json(output / "warnings.json", warnings)
    return {"overall": overall, "subgroups": subgroup_table, "disparities": disparity, "warnings": warnings}
