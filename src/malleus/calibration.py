"""Validation-only temperature scaling with explicit serialization and application."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit


@dataclass(frozen=True)
class TemperatureScaler:
    temperature: float
    fitted_on_split: str = "validation"
    model: str | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        if self.fitted_on_split != "validation":
            raise ValueError("Temperature scaling must be fitted on validation data only")

    def transform(self, probability: np.ndarray | list[float]) -> np.ndarray:
        p = np.asarray(probability, dtype=float)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Probabilities must be finite and in [0, 1]")
        return expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) / self.temperature)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> TemperatureScaler:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def fit_temperature(
    validation_label: np.ndarray | list[int],
    validation_probability: np.ndarray | list[float],
    model: str | None = None,
    seed: int | None = None,
) -> TemperatureScaler:
    y = np.asarray(validation_label, dtype=int)
    p = np.asarray(validation_probability, dtype=float)
    if len(y) != len(p) or len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("Validation labels/probabilities must be aligned, nonempty binary arrays")
    logits = logit(np.clip(p, 1e-6, 1 - 1e-6))

    def nll(log_temperature: float) -> float:
        temperature = np.exp(log_temperature)
        q = np.clip(expit(logits / temperature), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    result = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    if not result.success:
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    return TemperatureScaler(float(np.exp(result.x)), model=model, seed=seed)
