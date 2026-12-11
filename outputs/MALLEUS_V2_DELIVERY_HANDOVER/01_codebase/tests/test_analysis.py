import numpy as np
import pandas as pd

from malleus.analysis import analyze_prediction_runs


def test_multi_model_multi_seed_analysis_emits_all_tables(tmp_path):
    rows = []
    rng = np.random.default_rng(9)
    for model in ("malleus_full", "resnet18_cva2"):
        for seed in (43, 44, 45):
            for index in range(30):
                label = index % 2
                shift = 0.4 if model == "malleus_full" else 0.0
                probability = 1 / (1 + np.exp(-(label * 2 - 1 + shift + rng.normal(0, 0.2))))
                rows.append(
                    {
                        "study_id": f"s{index}",
                        "label": label,
                        "probability": probability,
                        "model": model,
                        "seed": seed,
                        "split": "test",
                    }
                )
    analysis = analyze_prediction_runs(pd.DataFrame(rows), "malleus_full", "test", n_bootstrap=5)
    assert len(analysis["per_seed_metrics"]) == 6
    assert analysis["multi_seed_summary"]["n_seeds"].eq(3).all()
    assert len(analysis["paired_comparisons"]) == 3
    assert len(analysis["seed_comparisons"]) == 1
    assert "delong_p_holm" in analysis["paired_comparisons"]
    assert "selected_p_holm" in analysis["seed_comparisons"]
