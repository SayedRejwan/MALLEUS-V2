"""Direct multi-view checkpoint stress testing on frozen study tensors."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from malleus.config import ExperimentConfig
from malleus.metrics import binary_metrics
from malleus.models import MultiViewFractureModel
from malleus.robustness import SUPPORTED_CORRUPTIONS, corrupt_image
from malleus.training import NPZStudyDataset

StudyPredictor = Callable[[np.ndarray, np.ndarray], np.ndarray]


def multiview_robustness_sweep(
    images: np.ndarray,
    view_mask: np.ndarray,
    labels: np.ndarray,
    predict_fn: StudyPredictor,
    corruptions: Sequence[str] = SUPPORTED_CORRUPTIONS,
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    threshold: float = 0.5,
    seed: int = 43,
) -> pd.DataFrame:
    """Corrupt each valid view in N×V×C×H×W tensors and evaluate study-level outputs."""
    x = np.asarray(images, dtype=np.float32)
    mask = np.asarray(view_mask, dtype=bool)
    y = np.asarray(labels, dtype=int)
    if x.ndim != 5 or mask.shape != x.shape[:2] or len(x) != len(y) or not len(y):
        raise ValueError("Expected images N×V×C×H×W, view_mask N×V, and aligned nonempty labels")
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Study images must be finite and normalized to [0, 1]")

    def predict(studies: np.ndarray) -> np.ndarray:
        probabilities = np.asarray(predict_fn(studies, mask), dtype=float).reshape(-1)
        if len(probabilities) != len(y) or not np.isfinite(probabilities).all():
            raise ValueError("Study predictor must return one finite probability per study")
        if ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Study predictor probabilities must lie in [0, 1]")
        return probabilities

    clean_probability = predict(x)
    clean = binary_metrics(y, clean_probability, threshold)
    rows: list[dict[str, Any]] = [{"corruption": "clean", "severity": 0, **clean}]
    for kind in corruptions:
        for severity in severities:
            corrupted = np.zeros_like(x)
            for study_index, study in enumerate(x):
                for view_index, view in enumerate(study):
                    if not mask[study_index, view_index]:
                        continue
                    channels_first = np.moveaxis(view, 0, -1)
                    damaged = corrupt_image(
                        channels_first,
                        kind,
                        int(severity),
                        seed + study_index * x.shape[1] + view_index,
                    )
                    corrupted[study_index, view_index] = np.moveaxis(damaged, -1, 0)
            metrics = binary_metrics(y, predict(corrupted), threshold)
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


def evaluate_checkpoint_robustness(
    data_path: str | Path,
    checkpoint_path: str | Path,
    split: str,
    corruptions: Sequence[str] = SUPPORTED_CORRUPTIONS,
    severities: Sequence[int] = (1, 2, 3, 4, 5),
    threshold: float = 0.5,
    batch_size: int = 4,
    device: str = "auto",
    seed: int = 43,
) -> pd.DataFrame:
    dataset = NPZStudyDataset(data_path, split)
    indices = dataset.indices
    images = dataset.images[indices]
    mask = dataset.view_mask[indices]
    labels = dataset.labels[indices].astype(int)
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    config = ExperimentConfig.from_dict(checkpoint["config"])
    model = MultiViewFractureModel(config.model)
    model.load_state_dict(checkpoint["model"])
    resolved_device = (
        torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    model.to(resolved_device).eval()

    def predict(studies: np.ndarray, masks: np.ndarray) -> np.ndarray:
        outputs = []
        with torch.no_grad():
            for start in range(0, len(studies), batch_size):
                end = start + batch_size
                result = model(
                    torch.from_numpy(studies[start:end]).to(resolved_device),
                    torch.from_numpy(masks[start:end]).to(resolved_device),
                )
                outputs.extend(result["logits"].sigmoid().cpu().numpy())
        return np.asarray(outputs)

    return multiview_robustness_sweep(images, mask, labels, predict, corruptions, severities, threshold, seed)
