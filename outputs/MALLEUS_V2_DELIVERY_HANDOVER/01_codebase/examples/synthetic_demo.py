"""Generate an explicitly synthetic, deterministic demo for pipeline verification.

The generated values are software fixtures, never MURA or clinical performance results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def mean_predictor(images: np.ndarray) -> np.ndarray:
    """Predictor used by the robustness demo: normalized mean intensity."""
    return images.mean(axis=tuple(range(1, images.ndim)))


def generate(output: Path, n_test: int = 120, n_validation: int = 60) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261130)
    rows = []
    for split, n in (("validation", n_validation), ("test", n_test)):
        for index in range(n):
            label = index % 2
            # Decouple sex/anatomy from labels so every demo subgroup remains estimable.
            sex = ("female", "male", "female", "male")[(index // 2) % 4]
            anatomy = ("WRIST", "ELBOW", "HAND", "SHOULDER")[(index // 4) % 4]
            latent = rng.normal(0.9 if label else -0.9, 1.0)
            for model, shift, scale in (("malleus_full", 0.0, 1.0), ("resnet18_cva2", -0.2, 0.8)):
                probability = float(1 / (1 + np.exp(-scale * (latent + shift))))
                for seed in (43, 44, 45):
                    seeded_probability = np.clip(probability + rng.normal(0, 0.015), 1e-5, 1 - 1e-5)
                    rows.append(
                        {
                            "study_id": f"{split}_{index:04d}",
                            "label": label,
                            "probability": seeded_probability,
                            "model": model,
                            "seed": seed,
                            "split": split,
                            "sex": sex,
                            "anatomy": anatomy,
                        }
                    )
    pd.DataFrame(rows).to_csv(output / "synthetic_predictions.csv", index=False)

    image_dir = output / "images"
    image_dir.mkdir(exist_ok=True)
    manifest = []
    for index in range(24):
        label = index % 2
        image = np.clip(rng.normal(0.8 if label else 0.2, 0.08, (32, 32)), 0, 1)
        name = f"study_{index:03d}.png"
        Image.fromarray(np.uint8(image * 255)).save(image_dir / name)
        manifest.append(
            {
                "study_id": f"image_{index:03d}",
                "image_path": f"images/{name}",
                "label": label,
                "sex": "female" if (index // 2) % 2 == 0 else "male",
            }
        )
    pd.DataFrame(manifest).to_csv(output / "image_manifest.csv", index=False)
    (output / "SYNTHETIC_DATA_NOTICE.txt").write_text(
        "Synthetic software fixtures only. Not patient data and not clinical/model performance evidence.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.output)
    print(f"Synthetic verification fixtures written to {args.output}")
