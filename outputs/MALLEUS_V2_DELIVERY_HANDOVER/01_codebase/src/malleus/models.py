"""Clean-room multi-view model with interchangeable backbones and matched ablation switches."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchvision import models as tv_models
from torchvision.models.vision_transformer import VisionTransformer

from malleus.config import ModelConfig


def build_backbone(config: ModelConfig) -> tuple[nn.Module, int]:
    """Construct without pretrained downloads unless explicitly requested."""
    name = config.backbone
    if name == "resnet18":
        model = tv_models.resnet18(weights="DEFAULT" if config.pretrained else None)
        width = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "resnet50":
        model = tv_models.resnet50(weights="DEFAULT" if config.pretrained else None)
        width = model.fc.in_features
        model.fc = nn.Identity()
    elif name == "densenet121":
        model = tv_models.densenet121(weights="DEFAULT" if config.pretrained else None)
        width = model.classifier.in_features
        model.classifier = nn.Identity()
    elif name in {"swin_t", "swin_b"}:
        factory = tv_models.swin_t if name == "swin_t" else tv_models.swin_b
        model = factory(weights="DEFAULT" if config.pretrained else None)
        width = model.head.in_features
        model.head = nn.Identity()
    elif name == "vit_t":
        model = VisionTransformer(
            image_size=config.image_size,
            patch_size=max(4, config.image_size // 20),
            num_layers=12,
            num_heads=3,
            hidden_dim=192,
            mlp_dim=768,
            num_classes=1000,
        )
        width = model.hidden_dim
        model.heads = nn.Identity()
    else:  # Config validation normally catches this.
        raise ValueError(f"Unsupported backbone {name}")
    return model, width


class CVA2Fusion(nn.Module):
    """Learned study query attends over view embeddings; padding is strictly masked."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(width) * 0.02)
        self.projection = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout)
        )
        self.width = width

    def forward(self, tokens: torch.Tensor, view_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.einsum("bvd,d->bv", tokens, self.query) / (self.width**0.5)
        scores = scores.masked_fill(~view_mask, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=1)
        pooled = torch.einsum("bv,bvd->bd", attention, tokens)
        return self.projection(pooled) + pooled, attention


class MultiViewFractureModel(nn.Module):
    def __init__(self, config: ModelConfig, n_anatomies: int = 7) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.backbone, width = build_backbone(config)
        self.fusion_module = CVA2Fusion(width, config.dropout) if config.fusion == "cva2" else None
        self.mlp_fusion = (
            nn.Sequential(
                nn.Flatten(),
                nn.Linear(width * config.max_views, width),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            if config.fusion == "mlp"
            else None
        )
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Dropout(config.dropout), nn.Linear(width, 1))
        self.localization = nn.Linear(width, 4) if config.localization_head else None
        self.typing = nn.Linear(width, n_anatomies) if config.typing_head else None

    def fuse(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fusion_module is not None:
            return self.fusion_module(tokens, mask)
        if self.config.fusion == "mean":
            weights = mask.to(tokens.dtype)
            return (tokens * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1), None
        if self.config.fusion == "max":
            return tokens.masked_fill(~mask.unsqueeze(-1), -torch.inf).max(1).values, None
        if self.mlp_fusion is not None:
            return self.mlp_fusion(tokens.masked_fill(~mask.unsqueeze(-1), 0)), None
        raise RuntimeError("No fusion module configured")

    def forward(self, views: torch.Tensor, view_mask: torch.Tensor | None = None) -> dict[str, Any]:
        if views.ndim != 5:
            raise ValueError("views must have shape batch×views×channels×height×width")
        batch, n_views, channels, height, width = views.shape
        if n_views != self.config.max_views:
            raise ValueError(f"Expected exactly {self.config.max_views} padded views, received {n_views}")
        if view_mask is None:
            view_mask = torch.ones((batch, n_views), dtype=torch.bool, device=views.device)
        view_mask = view_mask.bool()
        if not view_mask.any(dim=1).all():
            raise ValueError("Every study needs at least one valid view")
        flat = views.reshape(batch * n_views, channels, height, width)
        # Backbone work on padded views is masked at fusion; zero their outputs to avoid NaN propagation.
        tokens = self.backbone(flat).reshape(batch, n_views, -1)
        tokens = tokens * view_mask.unsqueeze(-1).to(tokens.dtype)
        study, attention = self.fuse(tokens, view_mask)
        result: dict[str, Any] = {
            "logits": self.classifier(study).squeeze(-1),
            "study_embedding": study,
            "view_tokens": tokens,
            "view_attention": attention,
        }
        if self.localization is not None:
            result["boxes"] = self.localization(tokens).sigmoid()
        if self.typing is not None:
            result["anatomy_logits"] = self.typing(study)
        return result
