import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def prediction_frame() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    rows = []
    for split, n in (("validation", 40), ("test", 80)):
        for index in range(n):
            label = index % 2
            signal = rng.normal(0.75 if label else -0.75, 0.8)
            base = float(1 / (1 + np.exp(-signal)))
            sex = "female" if index % 4 < 2 else "male"
            anatomy = ["WRIST", "ELBOW", "HAND", "SHOULDER"][index % 4]
            for model, shift in (("malleus_full", 0.0), ("resnet18_cva2", -0.18)):
                probability = float(1 / (1 + np.exp(-(signal + shift))))
                rows.append(
                    {
                        "study_id": f"{split}_{index:03d}",
                        "label": label,
                        "probability": probability
                        if model == "malleus_full"
                        else min(0.99, max(0.01, probability)),
                        "model": model,
                        "seed": 43,
                        "split": split,
                        "sex": sex,
                        "anatomy": anatomy,
                        "base_probability": base,
                    }
                )
    return pd.DataFrame(rows)
