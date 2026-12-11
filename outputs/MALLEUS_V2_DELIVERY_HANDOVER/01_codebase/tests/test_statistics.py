import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from malleus.metrics import metric_function
from malleus.statistics import (
    compare_across_seeds,
    compare_two_models,
    delong_test,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap,
)


def test_delong_matches_sklearn_auc_and_identical_models():
    rng = np.random.default_rng(12)
    y = np.arange(100) % 2
    a = np.clip(y * 0.6 + 0.2 + rng.normal(0, 0.15, 100), 0, 1)
    b = np.clip(y * 0.5 + 0.25 + rng.normal(0, 0.2, 100), 0, 1)
    result = delong_test(y, a, b)
    assert result["auc_a"] == pytest.approx(roc_auc_score(y, a))
    assert result["auc_b"] == pytest.approx(roc_auc_score(y, b))
    identical = delong_test(y, a, a)
    assert identical["auc_difference"] == 0
    assert identical["delong_p"] == 1


def test_paired_bootstrap_direction_and_mcnemar_counts():
    y = np.array([0, 0, 1, 1] * 20)
    a = np.where(y == 1, 0.9, 0.1)
    b = np.where(y == 1, 0.6, 0.4)
    result = paired_bootstrap(y, a, b, metric_function("roc_auc"), 100, seed=5)
    assert result["difference"] == pytest.approx(0)
    f1 = paired_bootstrap(y, a, b, metric_function("f1", threshold=0.7), 100, seed=5)
    assert f1["difference"] > 0
    decisions = mcnemar_exact(y, a, b, threshold=0.7)
    assert decisions["a_correct_b_wrong"] == 40
    assert decisions["a_wrong_b_correct"] == 0
    assert decisions["mcnemar_p"] < 1e-6


def test_compare_two_models_validates_pairing(prediction_frame):
    result = compare_two_models(prediction_frame, "malleus_full", "resnet18_cva2", 43, "test", n_bootstrap=20)
    assert result["n_paired"] == 80
    assert "delong_p" in result and "roc_auc_ci_low" in result
    missing = prediction_frame.loc[
        ~((prediction_frame["model"] == "resnet18_cva2") & (prediction_frame["study_id"] == "test_001"))
    ]
    with pytest.raises(ValueError, match="identical study sets"):
        compare_two_models(missing, "malleus_full", "resnet18_cva2", 43, "test", n_bootstrap=5)


def test_seed_tests_are_paired_and_report_effect_size():
    table = pd.DataFrame(
        {
            "model": ["a"] * 5 + ["b"] * 5,
            "seed": [1, 2, 3, 4, 5] * 2,
            "roc_auc": [0.80, 0.82, 0.81, 0.83, 0.82, 0.75, 0.77, 0.76, 0.78, 0.77],
        }
    )
    result = compare_across_seeds(table, "a", "b")
    assert result["n_matched_seeds"] == 5
    assert result["mean_difference"] == pytest.approx(0.05)
    assert result["selected_test"] in {"paired_t", "wilcoxon"}
    assert np.isfinite(result["cohens_dz"])


def test_holm_known_answer_and_nan_preservation():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])
    with_nan = holm_adjust([0.01, np.nan])
    assert with_nan[0] == 0.01 and np.isnan(with_nan[1])
