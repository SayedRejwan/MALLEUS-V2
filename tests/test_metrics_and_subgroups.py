import numpy as np
import pandas as pd
import pytest

from malleus.calibration import TemperatureScaler, fit_temperature
from malleus.config import EvaluationConfig, ExperimentConfig, ablation_config
from malleus.metrics import binary_metrics, bootstrap_interval, expected_calibration_error, metric_function
from malleus.predictions import load_predictions, select_run, validate_predictions
from malleus.subgroups import audit_subgroups, disparity_summary, subgroup_metrics


def test_known_binary_metrics():
    result = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], threshold=0.5)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["sensitivity"] == pytest.approx(0.5)
    assert result["specificity"] == pytest.approx(1.0)
    assert result["brier"] == pytest.approx(0.158125)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (2, 0, 1, 1)


def test_calibration_known_answers_and_single_class_behavior():
    assert expected_calibration_error([0, 1], [0, 1]) == 0
    assert expected_calibration_error([0, 0, 1, 1], [0.25, 0.25, 0.75, 0.75], n_bins=4) == 0.25
    one_class = binary_metrics([1, 1], [0.8, 0.9])
    assert np.isnan(one_class["roc_auc"])
    assert one_class["specificity"] != one_class["specificity"]  # NaN, not fake zero
    separated = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert np.isnan(separated["calibration_slope"])


def test_bootstrap_is_reproducible():
    y = np.array([0, 0, 1, 1] * 20)
    p = np.linspace(0.05, 0.95, len(y))
    a = bootstrap_interval(y, p, metric_function("roc_auc"), 25, seed=8)
    b = bootstrap_interval(y, p, metric_function("roc_auc"), 25, seed=8)
    assert a == b
    assert a["ci_low"] <= a["ci_high"]


def test_prediction_schema_and_pair_selection(prediction_frame):
    validated = validate_predictions(prediction_frame)
    assert len(select_run(validated, "malleus_full", 43, "test")) == 80
    with pytest.raises(ValueError, match="Duplicate"):
        validate_predictions(pd.concat([prediction_frame, prediction_frame.iloc[[0]]]))
    broken = prediction_frame.iloc[:2].copy()
    broken.loc[:, "probability"] = 1.2
    with pytest.raises(ValueError, match="probability"):
        validate_predictions(broken)
    fractional = prediction_frame.iloc[:2].copy()
    fractional["label"] = fractional["label"].astype(float)
    fractional.loc[:, "label"] = [0, 0.5]
    with pytest.raises(ValueError, match="without fractional coercion"):
        validate_predictions(fractional)
    missing_id = prediction_frame.iloc[:2].copy()
    missing_id.loc[:, "study_id"] = None
    with pytest.raises(ValueError, match="blank or missing"):
        validate_predictions(missing_id)


def test_metadata_join_and_missing_sex_are_explicit(prediction_frame, tmp_path):
    source = prediction_frame.drop(columns=["sex"])
    predictions_path = tmp_path / "predictions.csv"
    metadata_path = tmp_path / "metadata.csv"
    source.to_csv(predictions_path, index=False)
    metadata = prediction_frame[["study_id", "sex"]].drop_duplicates().reset_index(drop=True)
    metadata.to_csv(metadata_path, index=False)
    joined = load_predictions(predictions_path, metadata_path)
    assert joined["metadata_available"].all()
    with pytest.raises(ValueError, match="never infers sex"):
        subgroup_metrics(source, "sex")


def test_subgroup_and_intersectional_audit(prediction_frame):
    selected = select_run(prediction_frame, "malleus_full", 43, "test")
    table, disparity, warnings = audit_subgroups(
        selected, ("sex", "anatomy"), ("sex", "anatomy"), n_bootstrap=10, min_group_size=5
    )
    assert set(table["group_column"]) == {"sex", "anatomy", "sex × anatomy"}
    assert not warnings
    assert table.loc[table["group_column"].eq("sex"), "estimable"].all()
    # The fixture's anatomy is label-confounded by construction; those AUCs must stay non-estimable.
    assert not table.loc[~table["group_column"].eq("sex"), "estimable"].any()
    sex_gap = next(item for item in disparity["groups"] if item["group_column"] == "sex")
    assert sex_gap["roc_auc"]["absolute_gap"] >= 0
    assert "not an EEOC" in disparity["interpretation"]
    empty = disparity_summary(pd.DataFrame())
    assert empty["groups"] == []
    errors = pd.DataFrame(
        {
            "group_column": ["sex", "sex"],
            "group_value": ["female", "male"],
            "group": ["female", "male"],
            "estimable": [True, True],
            "brier": [0.2, 0.1],
        }
    )
    error_summary = disparity_summary(errors)["groups"][0]["brier"]
    assert error_summary["worst_group"] == "female"
    assert error_summary["best_group"] == "male"
    assert not error_summary["higher_is_better"]


def test_temperature_scaling_validation_only_and_serialization(tmp_path):
    rng = np.random.default_rng(4)
    latent_labels = np.arange(400) % 2
    logits = (latent_labels * 2 - 1) * 4 + rng.normal(0, 0.3, len(latent_labels))
    labels = latent_labels.copy()
    flip_indices = rng.choice(len(labels), size=80, replace=False)
    labels[flip_indices] = 1 - labels[flip_indices]
    probabilities = 1 / (1 + np.exp(-logits))
    scaler = fit_temperature(labels, probabilities, model="malleus_full", seed=43)
    assert scaler.temperature > 1
    before = binary_metrics(labels, probabilities)["brier"]
    after = binary_metrics(labels, scaler.transform(probabilities))["brier"]
    assert after < before
    path = tmp_path / "temperature.json"
    scaler.save(path)
    loaded = TemperatureScaler.load(path)
    np.testing.assert_allclose(loaded.transform(probabilities), scaler.transform(probabilities))
    with pytest.raises(ValueError, match="validation"):
        TemperatureScaler(1.0, fitted_on_split="test")


def test_ablation_changes_only_named_components():
    base = ExperimentConfig()
    variant = ablation_config(base, "no_cva2")
    assert variant.model.fusion == "mean"
    assert variant.training == base.training
    assert variant.evaluation == base.evaluation
    assert variant.config_hash() != base.config_hash()
    no_heads = ablation_config(base, "classification_only")
    assert not no_heads.model.localization_head and not no_heads.model.typing_head
    assert no_heads.training.typing_weight == 0
    with pytest.raises(ValueError, match="Unknown ablation"):
        ablation_config(base, "different_training_recipe")
    EvaluationConfig(subgroup_columns=("sex",)).validate()
