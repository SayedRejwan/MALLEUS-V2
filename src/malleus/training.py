"""Shared training and inference path for full models, baselines, and ablations."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from malleus.config import ABLATION_VARIANTS, ExperimentConfig, ablation_config
from malleus.models import MultiViewFractureModel


class NPZStudyDataset(Dataset):
    """Study tensor contract: images N×V×C×H×W plus patient-safe split labels."""

    def __init__(self, path: str | Path, split: str | None = None) -> None:
        archive = np.load(Path(path), allow_pickle=False)
        required = {"images", "view_mask", "labels", "splits", "study_ids", "patient_ids"}
        if not required.issubset(archive.files):
            raise ValueError(f"NPZ requires arrays {sorted(required)}")
        image_value = archive["images"]
        if image_value.ndim == 0 and image_value.dtype.kind in {"U", "S"}:
            stored_path = Path(str(image_value.item()))
            image_path = stored_path if stored_path.is_absolute() else Path(path).parent / stored_path
            self.images = np.load(image_path, mmap_mode="r", allow_pickle=False)
            self.image_path = image_path
        else:
            self.images = image_value
            self.image_path = None
        self.view_mask = archive["view_mask"].astype(bool)
        self.labels = archive["labels"].astype(np.float32)
        self.splits = archive["splits"].astype(str)
        self.study_ids = archive["study_ids"].astype(str)
        self.patient_ids = archive["patient_ids"].astype(str)
        self.anatomies = archive["anatomies"].astype(str) if "anatomies" in archive else None
        self.anatomy_labels = (
            archive["anatomy_labels"].astype(np.int64) if "anatomy_labels" in archive else None
        )
        self.boxes = archive["boxes"].astype(np.float32) if "boxes" in archive else None
        self.box_mask = archive["box_mask"].astype(bool) if "box_mask" in archive else None
        n = len(self.labels)
        if any(
            len(array) != n
            for array in (self.images, self.view_mask, self.splits, self.study_ids, self.patient_ids)
        ):
            raise ValueError("All NPZ study arrays must have the same first dimension")
        if self.images.ndim != 5 or self.view_mask.shape != self.images.shape[:2]:
            raise ValueError("images must be N×V×C×H×W and view_mask N×V")
        if not np.isin(self.labels, [0, 1]).all():
            raise ValueError("Invalid binary labels")
        # Full memmaps are validated during preparation; checking all images here would read many GiB twice.
        probe = np.asarray(self.images[: min(len(self.images), 4)])
        if not np.isfinite(probe).all() or probe.min() < 0 or probe.max() > 1:
            raise ValueError("Images must be finite and normalized to [0, 1]")
        if len(set(self.study_ids)) != n:
            raise ValueError("study_ids must be unique")
        patient_splits: dict[str, set[str]] = {}
        for patient, study_split in zip(self.patient_ids, self.splits):
            patient_splits.setdefault(patient, set()).add(study_split)
        leaked = sorted(patient for patient, split_names in patient_splits.items() if len(split_names) > 1)
        if leaked:
            raise ValueError(f"Patient-level split leakage detected for patient IDs: {leaked[:5]}")
        indices = np.flatnonzero(self.splits == split) if split else np.arange(n)
        if not len(indices):
            raise ValueError(f"No studies in split {split!r}")
        self.indices = indices

    def fingerprint(self) -> str:
        """Cheap immutable-contract fingerprint: identity arrays, shape/dtype, and image store size."""
        digest = hashlib.sha256()
        for array in (
            self.study_ids,
            self.labels,
            self.splits,
            self.patient_ids,
            self.view_mask,
        ):
            digest.update(hashlib.sha256(np.ascontiguousarray(array).tobytes()).digest())
        if self.images.ndim == 5:
            digest.update(str(self.images.shape).encode())
            digest.update(str(self.images.dtype).encode())
        if self.image_path is not None:
            digest.update(str(self.image_path.resolve()).encode())
            digest.update(str(self.image_path.stat().st_size).encode())
        return digest.hexdigest()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        index = self.indices[item]
        result: dict[str, Any] = {
            "images": torch.from_numpy(np.asarray(self.images[index], dtype=np.float32)),
            "view_mask": torch.from_numpy(self.view_mask[index]),
            "label": torch.tensor(self.labels[index]),
            "study_id": self.study_ids[index],
            "index": index,
        }
        if self.anatomy_labels is not None:
            result["anatomy_label"] = torch.tensor(self.anatomy_labels[index])
        if self.boxes is not None:
            result["boxes"] = torch.from_numpy(self.boxes[index])
            if self.box_mask is not None:
                result["box_mask"] = torch.from_numpy(self.box_mask[index])
        return result


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float, gamma: float) -> torch.Tensor:
    targets = targets.to(logits.dtype)
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = logits.sigmoid()
    p_t = probability * targets + (1 - probability) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t).pow(gamma) * bce).mean()


def _pcgrad(losses: list[torch.Tensor], parameters: list[nn.Parameter]) -> None:
    if not losses:
        return
    gradients: list[list[torch.Tensor]] = []
    for loss in losses:
        grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        gradients.append(
            [torch.zeros_like(p) if g is None else g.detach().clone() for p, g in zip(parameters, grads)]
        )
    projected = [[g.clone() for g in task] for task in gradients]
    for i in range(len(projected)):
        for j in range(len(gradients)):
            if i == j:
                continue
            dot = sum((projected[i][k] * gradients[j][k]).sum() for k in range(len(parameters)))
            norm = sum((g * g).sum() for g in gradients[j]).clamp_min(1e-12)
            if dot < 0:
                for k in range(len(parameters)):
                    projected[i][k] -= dot / norm * gradients[j][k]
    for index, parameter in enumerate(parameters):
        parameter.grad = sum(task[index] for task in projected) / len(projected)


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def train_model(
    data_path: str | Path,
    config: ExperimentConfig,
    seed: int,
    output_dir: str | Path,
    resume: bool = True,
) -> Path:
    """One code path for every variant. Validation selects checkpoints; test is inference-only."""
    config.validate()
    seed_everything(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config.save(output / "config.yaml")
    (output / "provenance.json").write_text(
        json.dumps({"config_hash": config.config_hash(), "seed": seed, "protocol": config.name}, indent=2),
        encoding="utf-8",
    )
    train_data = NPZStudyDataset(data_path, "train")
    validation_data = NPZStudyDataset(data_path, "validation")
    if config.training.typing_weight > 0 and train_data.anatomy_labels is None:
        raise ValueError("Typing loss is active but anatomy_labels are absent")
    if config.training.localization_weight > 0 and train_data.boxes is None:
        raise ValueError("Localization loss is active but boxes are absent")
    device = _resolve_device(config.training.device)
    print(
        f"Training {config.name} seed={seed} on {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )
    print(f"Studies: train={len(train_data)} validation={len(validation_data)}")
    generator = torch.Generator().manual_seed(seed)
    loader_options = {"pin_memory": device.type == "cuda", "num_workers": 0}
    train_loader = DataLoader(
        train_data,
        batch_size=config.training.batch_size,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    validation_loader = DataLoader(validation_data, batch_size=config.training.batch_size, **loader_options)
    model = MultiViewFractureModel(config.model)
    model.to(device)
    ema_model = copy.deepcopy(model).eval() if config.model.ema else None
    if ema_model is not None:
        for parameter in ema_model.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay
    )
    total_epochs = config.training.epochs
    warmup = min(config.training.warmup_epochs, max(0, total_epochs - 1))
    use_amp = bool(config.training.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_factor(epoch: int) -> float:
        if warmup and epoch < warmup:
            return max(1e-6 / config.training.learning_rate, (epoch + 1) / warmup)
        progress = (epoch - warmup) / max(1, total_epochs - warmup - 1)
        return 0.5 * (1 + math.cos(math.pi * min(1, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    best_auc = -np.inf
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    start_epoch = 0
    checkpoint = output / "best.pt"
    latest_checkpoint = output / "last.pt"
    dataset_fingerprint = train_data.fingerprint()
    if resume and latest_checkpoint.exists():
        state = torch.load(latest_checkpoint, map_location="cpu", weights_only=False)
        if state.get("config_hash") != config.config_hash():
            raise ValueError(
                "Cannot resume: configuration changed. Use a new --output or delete runs/<run>/last.pt."
            )
        if int(state.get("seed", -1)) != seed:
            raise ValueError("Cannot resume: checkpoint seed does not match the requested seed")
        if state.get("dataset_fingerprint") != dataset_fingerprint:
            raise ValueError("Cannot resume: prepared study data changed since the saved epoch")
        model.load_state_dict(state["model"])
        if ema_model is not None:
            if "ema_model" not in state:
                raise ValueError("Cannot resume: saved run lacks EMA weights required by this configuration")
            ema_model.load_state_dict(state["ema_model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if hasattr(scaler, "load_state_dict"):
            scaler.load_state_dict(state.get("scaler", {}))
        best_auc = float(state["best_auc"])
        stale_epochs = int(state["stale_epochs"])
        history = list(state.get("history", []))
        start_epoch = int(state["completed_epochs"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if "cuda_rng_state" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_rng_state"])
        print(
            f"Resumed from completed epoch {start_epoch}/{total_epochs}; remaining={total_epochs - start_epoch}"
        )
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
    ) as progress:
        epoch_task = progress.add_task(
            f"Epochs [{config.name} seed {seed}]",
            total=total_epochs,
            completed=start_epoch,
        )
        for epoch in range(start_epoch, total_epochs):
            model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            batch_task = progress.add_task(
                f"Epoch {epoch + 1}/{total_epochs} loss=--", total=len(train_loader)
            )
            for step, batch in enumerate(train_loader):
                images = batch["images"].to(device, non_blocking=True)
                mask = batch["view_mask"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    outputs = model(images, mask)
                    losses = [
                        config.training.classification_weight
                        * focal_loss(
                            outputs["logits"],
                            labels,
                            config.training.focal_alpha,
                            config.training.focal_gamma,
                        )
                    ]
                    if config.training.localization_weight > 0:
                        if "boxes" not in outputs:
                            raise ValueError(
                                "Localization weight is active but the localization head is disabled"
                            )
                        box_loss = nn.functional.smooth_l1_loss(
                            outputs["boxes"], batch["boxes"].to(device), reduction="none"
                        ).mean(-1)
                        box_mask = batch.get("box_mask", mask).to(device)
                        losses.append(
                            config.training.localization_weight
                            * (box_loss * box_mask).sum()
                            / box_mask.sum().clamp_min(1)
                        )
                    if config.training.typing_weight > 0:
                        if "anatomy_logits" not in outputs:
                            raise ValueError("Typing weight is active but the typing head is disabled")
                        losses.append(
                            config.training.typing_weight
                            * nn.functional.cross_entropy(
                                outputs["anatomy_logits"], batch["anatomy_label"].to(device)
                            )
                        )
                if config.model.pcgrad and len(losses) > 1:
                    _pcgrad([scaler.scale(loss) for loss in losses], list(model.parameters()))
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad /= config.training.gradient_accumulation
                else:
                    scaler.scale(sum(losses) / config.training.gradient_accumulation).backward()
                running_loss += float(sum(losses).detach())
                if (step + 1) % config.training.gradient_accumulation == 0 or step + 1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if ema_model is not None:
                        with torch.no_grad():
                            for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
                                ema_parameter.lerp_(parameter, 1 - config.training.ema_decay)
                            for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
                                ema_buffer.copy_(buffer)
                progress.update(
                    batch_task,
                    advance=1,
                    description=f"Epoch {epoch + 1}/{total_epochs} loss={running_loss / (step + 1):.4f}",
                )
            progress.remove_task(batch_task)
            scheduler.step()
            evaluation_model = ema_model or model
            val_prob, val_labels = _predict_loader(evaluation_model, validation_loader, device)
            val_auc = roc_auc_score(val_labels, val_prob) if len(np.unique(val_labels)) == 2 else 0.5
            record = {
                "epoch": epoch + 1,
                "train_loss": running_loss / len(train_loader),
                "validation_auc": float(val_auc),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "gpu_memory_mib": float(torch.cuda.max_memory_allocated() / 1024**2)
                if device.type == "cuda"
                else 0.0,
            }
            history.append(record)
            (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if val_auc > best_auc + config.training.min_delta:
                best_auc = val_auc
                stale_epochs = 0
                best_temporary = output / "best.pt.tmp"
                torch.save(
                    {
                        "model": evaluation_model.state_dict(),
                        "config": config.to_dict(),
                        "seed": seed,
                        "validation_auc": val_auc,
                    },
                    best_temporary,
                )
                best_temporary.replace(checkpoint)
            else:
                stale_epochs += 1
            state = {
                "completed_epochs": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if hasattr(scaler, "state_dict") else {},
                "best_auc": best_auc,
                "stale_epochs": stale_epochs,
                "history": history,
                "config_hash": config.config_hash(),
                "seed": seed,
                "dataset_fingerprint": dataset_fingerprint,
                "torch_rng_state": torch.get_rng_state(),
            }
            if ema_model is not None:
                state["ema_model"] = ema_model.state_dict()
            if device.type == "cuda":
                state["cuda_rng_state"] = torch.cuda.get_rng_state()
            state_temporary = output / "last.pt.tmp"
            torch.save(state, state_temporary)
            state_temporary.replace(latest_checkpoint)
            progress.advance(epoch_task)
            progress.console.print(
                f"Epoch {epoch + 1}/{total_epochs}: loss={record['train_loss']:.5f} "
                f"val_AUC={val_auc:.5f} best={best_auc:.5f} patience={stale_epochs}/{config.training.early_stopping_patience}"
            )
            if stale_epochs >= config.training.early_stopping_patience:
                break
    return checkpoint


def _predict_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for batch in loader:
            output = model(batch["images"].to(device), batch["view_mask"].to(device))
            probabilities.extend(output["logits"].sigmoid().cpu().numpy())
            labels.extend(batch["label"].numpy())
    return np.asarray(probabilities), np.asarray(labels)


def predict_studies(
    data_path: str | Path,
    checkpoint_path: str | Path,
    split: str,
    device: str = "auto",
) -> pd.DataFrame:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    config = ExperimentConfig.from_dict(checkpoint["config"])
    dataset = NPZStudyDataset(data_path, split)
    loader = DataLoader(dataset, batch_size=config.training.batch_size)
    model = MultiViewFractureModel(config.model)
    model.load_state_dict(checkpoint["model"])
    resolved = _resolve_device(device)
    model.to(resolved)
    probabilities, labels = _predict_loader(model, loader, resolved)
    result = pd.DataFrame(
        {
            "study_id": dataset.study_ids[dataset.indices],
            "label": labels.astype(int),
            "probability": probabilities,
            "model": config.name,
            "seed": int(checkpoint["seed"]),
            "split": split,
        }
    )
    if dataset.anatomies is not None:
        result["anatomy"] = dataset.anatomies[dataset.indices]
    return result


def run_ablations(
    data_path: str | Path,
    base_config: ExperimentConfig,
    output_root: str | Path,
    variants: list[str] | None = None,
) -> pd.DataFrame:
    """Train/evaluate named variants through the identical engine and preserve run provenance."""
    selected = variants or list(ABLATION_VARIANTS)
    prediction_frames = []
    for variant in selected:
        config = ablation_config(base_config, variant)
        for seed in base_config.seeds:
            run_dir = Path(output_root) / variant / f"seed_{seed}"
            checkpoint = train_model(data_path, config, seed, run_dir)
            for split in ("validation", base_config.split):
                prediction_frames.append(
                    predict_studies(data_path, checkpoint, split, config.training.device)
                )
    result = pd.concat(prediction_frames, ignore_index=True)
    target = Path(output_root)
    target.mkdir(parents=True, exist_ok=True)
    result.to_csv(target / "ablation_predictions.csv", index=False)
    return result


def baseline_config(base: ExperimentConfig, backbone: str, fusion: str = "cva2") -> ExperimentConfig:
    if backbone not in {"resnet18", "resnet50", "densenet121", "vit_t", "swin_t", "swin_b"}:
        raise ValueError(f"Unsupported baseline {backbone}")
    raw = base.to_dict()
    raw["name"] = f"{backbone}_{fusion}"
    raw["model"]["backbone"] = backbone
    raw["model"]["fusion"] = fusion
    return ExperimentConfig.from_dict(raw)
