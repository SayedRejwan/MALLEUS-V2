"""Deterministic radiograph corruption and clean-to-corrupted robustness evaluation."""

from __future__ import annotations

import importlib
import io
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from malleus.metrics import binary_metrics

SUPPORTED_CORRUPTIONS = ("gaussian_noise", "shot_noise", "blur", "contrast", "brightness", "jpeg")
Predictor = Callable[[np.ndarray], np.ndarray]


def _validate_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim not in {2, 3} or not np.isfinite(array).all():
        raise ValueError("Images must be finite 2-D or 3-D arrays")
    if array.size and (array.min() < 0 or array.max() > 1):
        raise ValueError("Images must be normalized to [0, 1]")
    return array


def corrupt_image(image: np.ndarray, kind: str, severity: int, seed: int = 43) -> np.ndarray:
    """Apply a deterministic severity 0–5 corruption without changing image shape."""
    x = _validate_image(image).copy()
    if kind not in SUPPORTED_CORRUPTIONS:
        raise ValueError(f"Unknown corruption {kind!r}; choose from {SUPPORTED_CORRUPTIONS}")
    if severity not in range(0, 6):
        raise ValueError("severity must be an integer from 0 to 5")
    if severity == 0:
        return x
    rng = np.random.default_rng(seed)
    if kind == "gaussian_noise":
        x += rng.normal(0, 0.04 * severity, x.shape).astype(np.float32)
    elif kind == "shot_noise":
        photons = max(4.0, 256.0 / (severity**1.5))
        x = rng.poisson(np.clip(x, 0, 1) * photons) / photons
    elif kind == "blur":
        sigma = 0.45 * severity
        if x.ndim == 3:
            x = np.stack([gaussian_filter(x[..., c], sigma=sigma) for c in range(x.shape[-1])], axis=-1)
        else:
            x = gaussian_filter(x, sigma=sigma)
    elif kind == "contrast":
        mean = float(x.mean())
        factor = max(0.2, 1.0 - 0.14 * severity)
        x = (x - mean) * factor + mean
    elif kind == "brightness":
        x = x + 0.07 * severity
    elif kind == "jpeg":
        quality = max(5, 96 - 18 * severity)
        pil = Image.fromarray(np.uint8(np.clip(x, 0, 1) * 255))
        buffer = io.BytesIO()
        pil.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        x = np.asarray(Image.open(buffer), dtype=np.float32) / 255.0
    return np.clip(x, 0, 1).astype(np.float32)


def _batches(images: np.ndarray, batch_size: int) -> Sequence[np.ndarray]:
    return [images[start : start + batch_size] for start in range(0, len(images), batch_size)]


def _predict(predict_fn: Predictor, images: np.ndarray, batch_size: int) -> np.ndarray:
    outputs = [
        np.asarray(predict_fn(batch), dtype=float).reshape(-1) for batch in _batches(images, batch_size)
    ]
    probability = np.concatenate(outputs)
    if (
        len(probability) != len(images)
        or not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Predictor must return one finite probability in [0, 1] per image")
    return probability


def robustness_sweep(
    images: np.ndarray,
    labels: np.ndarray,
    predict_fn: Predictor,
    corruptions: Sequence[str] = SUPPORTED_CORRUPTIONS,
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    threshold: float = 0.5,
    batch_size: int = 16,
    seed: int = 43,
) -> pd.DataFrame:
    x = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    if x.ndim not in {3, 4} or len(x) != len(y) or len(y) == 0:
        raise ValueError("Expected images N×H×W[×C] and equally sized nonempty labels")
    clean_probability = _predict(predict_fn, x, batch_size)
    rows: list[dict[str, Any]] = []
    clean = binary_metrics(y, clean_probability, threshold)
    rows.append({"corruption": "clean", "severity": 0, **clean})
    for kind in corruptions:
        for severity in severities:
            corrupted = np.stack(
                [corrupt_image(image, kind, int(severity), seed + index) for index, image in enumerate(x)]
            )
            probability = _predict(predict_fn, corrupted, batch_size)
            metrics = binary_metrics(y, probability, threshold)
            rows.append(
                {
                    "corruption": kind,
                    "severity": int(severity),
                    **metrics,
                    "roc_auc_drop": clean["roc_auc"] - metrics["roc_auc"],
                    "f1_drop": clean["f1"] - metrics["f1"],
                    "brier_increase": metrics["brier"] - clean["brier"],
                    "ece_increase": metrics["ece"] - clean["ece"],
                }
            )
    return pd.DataFrame(rows)


def robustness_summary(table: pd.DataFrame) -> pd.DataFrame:
    clean = table.loc[table["corruption"].eq("clean")].iloc[0]
    corrupted = table.loc[~table["corruption"].eq("clean")].copy()
    rows = []
    for kind, group in corrupted.groupby("corruption"):
        finite_auc = group["roc_auc"].dropna()
        rows.append(
            {
                "corruption": kind,
                "n_conditions": int(len(group)),
                "mean_roc_auc_drop": float((clean["roc_auc"] - finite_auc).mean())
                if len(finite_auc)
                else np.nan,
                "worst_roc_auc": float(finite_auc.min()) if len(finite_auc) else np.nan,
                "mean_f1_drop": float(clean["f1"] - group["f1"].mean()),
                "mean_brier_increase": float(group["brier"].mean() - clean["brier"]),
                "mean_ece_increase": float(group["ece"].mean() - clean["ece"]),
            }
        )
    return pd.DataFrame(rows)


def load_predictor(spec: str) -> Predictor:
    """Load 'package.module:function'; callable accepts an N×H×W[×C] float batch."""
    if ":" not in spec:
        raise ValueError("Predictor must use the format 'package.module:function'")
    module_name, function_name = spec.split(":", 1)
    predictor = getattr(importlib.import_module(module_name), function_name)
    if not callable(predictor):
        raise TypeError(f"{spec} is not callable")
    return predictor


def load_image_manifest(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    manifest = pd.read_csv(path)
    required = {"study_id", "image_path", "label"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Image manifest requires {sorted(required)}")
    images = []
    root = Path(path).parent
    for item in manifest["image_path"]:
        source = Path(item)
        if not source.is_absolute():
            source = root / source
        image = np.asarray(Image.open(source), dtype=np.float32) / 255.0
        images.append(image)
    shapes = {image.shape for image in images}
    if len(shapes) != 1:
        raise ValueError(f"All robustness images must have one shape; found {sorted(shapes)}")
    return manifest, np.stack(images)
