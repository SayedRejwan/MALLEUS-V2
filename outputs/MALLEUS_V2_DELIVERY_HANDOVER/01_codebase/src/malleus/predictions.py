"""Strict prediction/metadata schema shared by every evaluation entrypoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("study_id", "label", "probability", "model", "seed", "split")
IDENTITY_COLUMNS = ("model", "seed", "split", "study_id")


def _read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    if source.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    raise ValueError("Only CSV and Parquet prediction files are supported")


def validate_predictions(frame: pd.DataFrame, require_unique: bool = True) -> pd.DataFrame:
    """Validate values and uniqueness; return a defensive, normalized copy."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Prediction file is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Prediction table is empty")
    result = frame.copy()
    if result["study_id"].isna().any() or result["study_id"].astype(str).str.strip().eq("").any():
        raise ValueError("study_id cannot be blank or missing")
    result["study_id"] = result["study_id"].astype(str)
    try:
        numeric_labels = pd.to_numeric(result["label"], errors="raise")
        numeric_seeds = pd.to_numeric(result["seed"], errors="raise")
        result["probability"] = pd.to_numeric(result["probability"], errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid numeric prediction field: {exc}") from exc
    if not numeric_labels.isin([0, 1]).all():
        raise ValueError("label must contain only binary 0/1 values without fractional coercion")
    if (
        not np.isfinite(numeric_seeds.to_numpy(float)).all()
        or not numeric_seeds.eq(np.floor(numeric_seeds)).all()
    ):
        raise ValueError("seed must contain finite integer values")
    result["label"] = numeric_labels.astype(int)
    result["seed"] = numeric_seeds.astype(int)
    probabilities = result["probability"].to_numpy()
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("probability must be finite and in [0, 1]")
    for column in ("model", "split"):
        result[column] = result[column].astype(str)
        if result[column].str.strip().eq("").any():
            raise ValueError(f"{column} cannot be blank")
    if require_unique:
        duplicated = result.duplicated(list(IDENTITY_COLUMNS), keep=False)
        if duplicated.any():
            examples = result.loc[duplicated, list(IDENTITY_COLUMNS)].head(3).to_dict("records")
            raise ValueError(f"Duplicate model/seed/split/study rows: {examples}")
    return result.reset_index(drop=True)


def load_predictions(path: str | Path, metadata_path: str | Path | None = None) -> pd.DataFrame:
    frame = validate_predictions(_read_table(path))
    if metadata_path is None:
        return frame
    metadata = _read_table(metadata_path)
    if "study_id" not in metadata.columns:
        raise ValueError("Metadata must include study_id")
    metadata = metadata.copy()
    metadata["study_id"] = metadata["study_id"].astype(str)
    if metadata["study_id"].duplicated().any():
        raise ValueError("Metadata study_id values must be unique")
    overlap = (set(metadata.columns) & set(frame.columns)) - {"study_id"}
    if overlap:
        raise ValueError(f"Metadata columns already present in predictions: {sorted(overlap)}")
    # One metadata record per study; validation below rejects conflicting study attributes.
    conflicts = metadata.columns.difference(["study_id"])
    merged = frame.merge(metadata, on="study_id", how="left", validate="many_to_one", indicator=True)
    for column in conflicts:
        non_missing = merged.loc[merged[column].notna(), ["study_id", column]].drop_duplicates()
        if non_missing["study_id"].duplicated().any():
            raise ValueError(f"Metadata attribute {column!r} varies within a study")
    merged["metadata_available"] = merged["_merge"].eq("both")
    return merged.drop(columns="_merge")


def select_run(
    frame: pd.DataFrame,
    model: str,
    seed: int | None = None,
    split: str | None = None,
) -> pd.DataFrame:
    selected = frame.loc[frame["model"].eq(model)]
    if seed is not None:
        selected = selected.loc[selected["seed"].eq(seed)]
    if split is not None:
        selected = selected.loc[selected["split"].eq(split)]
    if selected.empty:
        raise ValueError(f"No predictions for model={model!r}, seed={seed}, split={split}")
    if seed is None and selected["seed"].nunique() > 1:
        raise ValueError("Multiple seeds found; select one seed for study-level comparison")
    if split is None and selected["split"].nunique() > 1:
        raise ValueError("Multiple splits found; select one split explicitly")
    return validate_predictions(selected)
