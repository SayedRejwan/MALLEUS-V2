"""Versioned experiment configuration. No hidden hyperparameters in entrypoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_BACKBONES = {"swin_t", "swin_b", "resnet18", "resnet50", "densenet121", "vit_t"}
SUPPORTED_FUSIONS = {"cva2", "mean", "max", "mlp"}


@dataclass(frozen=True)
class ModelConfig:
    backbone: str = "swin_t"
    fusion: str = "cva2"
    image_size: int = 320
    max_views: int = 4
    localization_head: bool = True
    typing_head: bool = True
    pcgrad: bool = True
    ema: bool = True
    pretrained: bool = False
    dropout: float = 0.1

    def validate(self) -> None:
        if self.backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone {self.backbone!r}; choose from {sorted(SUPPORTED_BACKBONES)}"
            )
        if self.fusion not in SUPPORTED_FUSIONS:
            raise ValueError(f"Unsupported fusion {self.fusion!r}; choose from {sorted(SUPPORTED_FUSIONS)}")
        if self.image_size < 32 or self.max_views < 1:
            raise ValueError("image_size must be >=32 and max_views must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 1
    gradient_accumulation: int = 16
    learning_rate: float = 5e-5
    weight_decay: float = 1e-5
    focal_alpha: float = 0.5
    focal_gamma: float = 2.0
    classification_weight: float = 1.0
    localization_weight: float = 0.0
    typing_weight: float = 0.5
    ema_decay: float = 0.999
    warmup_epochs: int = 5
    early_stopping_patience: int = 7
    min_delta: float = 0.001
    amp: bool = True
    device: str = "auto"


@dataclass(frozen=True)
class EvaluationConfig:
    threshold: float = 0.5
    thresholds_file: str | None = None
    bootstrap_samples: int = 1000
    confidence_level: float = 0.95
    calibration_bins: int = 10
    calibration_binning: str = "uniform"
    min_group_size: int = 30
    subgroup_columns: tuple[str, ...] = ("sex", "anatomy")
    intersectional_columns: tuple[str, ...] = ()
    statistical_alpha: float = 0.05

    def validate(self) -> None:
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must lie strictly between 0 and 1")
        if self.bootstrap_samples < 0 or self.calibration_bins < 2:
            raise ValueError("bootstrap_samples must be nonnegative and calibration_bins >=2")
        if not 0 < self.confidence_level < 1 or not 0 < self.statistical_alpha < 1:
            raise ValueError("confidence levels must lie strictly between 0 and 1")
        if self.calibration_binning not in {"uniform", "quantile"}:
            raise ValueError("calibration_binning must be 'uniform' or 'quantile'")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "malleus_full"
    seeds: tuple[int, ...] = (43, 44, 45)
    split: str = "test"
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def validate(self) -> None:
        if not self.name or not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Experiment requires a name and unique, nonempty seeds")
        if self.split not in {"train", "validation", "test", "external"}:
            raise ValueError("split must be train, validation, test, or external")
        self.model.validate()
        self.evaluation.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: str | Path) -> None:
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        config = cls(
            name=raw.get("name", "malleus_full"),
            seeds=tuple(raw.get("seeds", (43, 44, 45))),
            split=raw.get("split", "test"),
            model=ModelConfig(**raw.get("model", {})),
            training=TrainingConfig(**raw.get("training", {})),
            evaluation=EvaluationConfig(
                **{
                    **raw.get("evaluation", {}),
                    "subgroup_columns": tuple(
                        raw.get("evaluation", {}).get("subgroup_columns", ("sex", "anatomy"))
                    ),
                    "intersectional_columns": tuple(
                        raw.get("evaluation", {}).get("intersectional_columns", ())
                    ),
                }
            ),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("Experiment YAML must contain a mapping")
        return cls.from_dict(raw)


ABLATION_VARIANTS: dict[str, dict[str, Any]] = {
    "malleus_full": {},
    "no_cva2": {"model": {"fusion": "mean"}},
    "max_pool": {"model": {"fusion": "max"}},
    "mlp_fusion": {"model": {"fusion": "mlp"}},
    "no_localization": {"model": {"localization_head": False}, "training": {"localization_weight": 0.0}},
    "no_typing": {"model": {"typing_head": False}, "training": {"typing_weight": 0.0}},
    "classification_only": {
        "model": {"localization_head": False, "typing_head": False},
        "training": {"localization_weight": 0.0, "typing_weight": 0.0},
    },
    "no_pcgrad": {"model": {"pcgrad": False}},
    "no_ema": {"model": {"ema": False}},
}


def ablation_config(base: ExperimentConfig, variant: str) -> ExperimentConfig:
    """Apply one named variant without changing any other protocol setting."""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation {variant!r}; choose from {sorted(ABLATION_VARIANTS)}")
    raw = base.to_dict()
    raw["name"] = variant
    changes = ABLATION_VARIANTS[variant]
    for section in ("model", "training", "evaluation"):
        raw[section].update(changes.get(section, {}))
    return ExperimentConfig.from_dict(raw)
