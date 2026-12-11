import json

import numpy as np
import pytest
import torch

from malleus import training as training_module
from malleus.config import EvaluationConfig, ExperimentConfig, ModelConfig, TrainingConfig
from malleus.evaluation import evaluate_run
from malleus.models import MultiViewFractureModel
from malleus.robustness import SUPPORTED_CORRUPTIONS, corrupt_image, robustness_summary, robustness_sweep
from malleus.robustness_model import evaluate_checkpoint_robustness
from malleus.training import NPZStudyDataset, predict_studies, train_model


def test_corruptions_are_deterministic_bounded_and_shape_preserving():
    rng = np.random.default_rng(5)
    image = rng.uniform(0.1, 0.9, (32, 40)).astype(np.float32)
    for kind in SUPPORTED_CORRUPTIONS:
        first = corrupt_image(image, kind, 3, seed=7)
        second = corrupt_image(image, kind, 3, seed=7)
        np.testing.assert_array_equal(first, second)
        assert first.shape == image.shape
        assert first.dtype == np.float32
        assert first.min() >= 0 and first.max() <= 1
    np.testing.assert_array_equal(corrupt_image(image, "blur", 0), image)
    with pytest.raises(ValueError, match="severity"):
        corrupt_image(image, "blur", 6)


def test_robustness_sweep_real_predictor_and_summary():
    images = np.stack([np.zeros((16, 16), dtype=np.float32), np.ones((16, 16), dtype=np.float32)] * 8)
    labels = np.array([0, 1] * 8)

    def predictor(batch):
        return batch.mean(axis=tuple(range(1, batch.ndim)))

    table = robustness_sweep(
        images, labels, predictor, corruptions=("gaussian_noise", "blur"), severities=(1, 3)
    )
    assert len(table) == 5
    assert table.iloc[0]["corruption"] == "clean"
    assert "roc_auc_drop" in table
    assert len(robustness_summary(table)) == 2


def test_model_forward_masking_and_heads():
    config = ModelConfig(backbone="resnet18", image_size=32, max_views=2, dropout=0)
    model = MultiViewFractureModel(config).eval()
    views = torch.randn(2, 2, 3, 32, 32)
    mask = torch.tensor([[True, False], [True, True]])
    with torch.no_grad():
        output = model(views, mask)
    assert output["logits"].shape == (2,)
    assert output["boxes"].shape == (2, 2, 4)
    assert output["anatomy_logits"].shape == (2, 7)
    assert output["view_attention"][0, 1] == 0
    with pytest.raises(ValueError, match="at least one"):
        model(views[:1], torch.tensor([[False, False]]))


def _write_npz(path, leaked=False):
    rng = np.random.default_rng(43)
    n = 24
    splits = np.array(["train"] * 12 + ["validation"] * 6 + ["test"] * 6)
    patients = np.array([f"p{index}" for index in range(n)])
    if leaked:
        patients[1] = patients[-1]
    np.savez(
        path,
        images=1 / (1 + np.exp(-rng.normal(size=(n, 2, 3, 32, 32)))).astype(np.float32),
        view_mask=np.ones((n, 2), dtype=bool),
        labels=(np.arange(n) % 2).astype(int),
        splits=splits,
        study_ids=np.array([f"s{index}" for index in range(n)]),
        patient_ids=patients,
        anatomy_labels=(np.arange(n) % 7),
    )


def test_patient_leakage_is_rejected(tmp_path):
    path = tmp_path / "leaked.npz"
    _write_npz(path, leaked=True)
    with pytest.raises(ValueError, match="leakage"):
        NPZStudyDataset(path, "train")


def test_training_and_inference_same_path(tmp_path):
    data = tmp_path / "studies.npz"
    _write_npz(data)
    config = ExperimentConfig(
        name="smoke_resnet",
        seeds=(43,),
        model=ModelConfig(
            backbone="resnet18", image_size=32, max_views=2, localization_head=False, typing_head=False
        ),
        training=TrainingConfig(
            epochs=1,
            batch_size=4,
            gradient_accumulation=1,
            warmup_epochs=0,
            early_stopping_patience=1,
            typing_weight=0,
            localization_weight=0,
            device="cpu",
        ),
    )
    checkpoint = train_model(data, config, 43, tmp_path / "run")
    assert checkpoint.exists()
    predictions = predict_studies(data, checkpoint, "validation", "cpu")
    assert len(predictions) == 6
    assert predictions["probability"].between(0, 1).all()
    stress = evaluate_checkpoint_robustness(
        data,
        checkpoint,
        "validation",
        corruptions=("gaussian_noise",),
        severities=(1,),
        batch_size=2,
        device="cpu",
    )
    assert len(stress) == 2
    assert stress["brier"].notna().all()
    provenance = json.loads((tmp_path / "run" / "provenance.json").read_text())
    assert provenance["config_hash"] == config.config_hash()


def test_cuda_amp_training_when_available(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    data = tmp_path / "studies.npz"
    _write_npz(data)
    config = ExperimentConfig(
        name="cuda_smoke",
        seeds=(43,),
        model=ModelConfig(
            backbone="resnet18", image_size=32, max_views=2, localization_head=False, typing_head=True
        ),
        training=TrainingConfig(
            epochs=1,
            batch_size=4,
            gradient_accumulation=1,
            warmup_epochs=0,
            early_stopping_patience=1,
            typing_weight=0.5,
            localization_weight=0,
            amp=True,
            device="cuda",
        ),
    )
    checkpoint = train_model(data, config, 43, tmp_path / "cuda_run")
    assert checkpoint.exists()
    history = json.loads((tmp_path / "cuda_run" / "history.json").read_text())
    assert history[0]["gpu_memory_mib"] > 0


def test_resume_from_last_completed_epoch(tmp_path, monkeypatch):
    data = tmp_path / "studies.npz"
    _write_npz(data)
    config = ExperimentConfig(
        name="resume_model",
        seeds=(43,),
        model=ModelConfig(backbone="resnet18", image_size=32, max_views=2, localization_head=False),
        training=TrainingConfig(
            epochs=2,
            batch_size=4,
            gradient_accumulation=1,
            warmup_epochs=0,
            early_stopping_patience=2,
            typing_weight=0,
            localization_weight=0,
            amp=False,
            device="cpu",
        ),
    )
    run = tmp_path / "resume_run"
    calls = {"n": 0}

    class CrashAfterValidation(MultiViewFractureModel):
        def forward(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 6:
                raise RuntimeError("simulated interruption after first epoch")
            return super().forward(*args, **kwargs)

    monkeypatch.setattr(training_module, "MultiViewFractureModel", CrashAfterValidation)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_model(data, config, 43, run)
    first_state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert first_state["completed_epochs"] == 1
    assert first_state["optimizer"]["state"]
    monkeypatch.undo()
    train_model(data, config, 43, run)
    resumed_state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert resumed_state["completed_epochs"] == 2
    assert resumed_state["best_auc"] > first_state["best_auc"]
    assert len(resumed_state["history"]) == 2
    assert resumed_state["history"][0] == first_state["history"][0]
    changed_raw = config.to_dict()
    changed_raw["name"] = "changed_protocol"
    changed = ExperimentConfig.from_dict(changed_raw)
    assert changed.config_hash() != config.config_hash()
    with pytest.raises(ValueError, match="configuration changed"):
        training_module.train_model(data, changed, 43, run)


def test_end_to_end_evaluation_report_and_calibration_gate(prediction_frame, tmp_path):
    source = tmp_path / "predictions.csv"
    prediction_frame.to_csv(source, index=False)
    config = EvaluationConfig(
        bootstrap_samples=20,
        subgroup_columns=("sex", "anatomy"),
        intersectional_columns=("sex", "anatomy"),
        min_group_size=5,
    )
    result = evaluate_run(source, tmp_path / "result", "malleus_full", 43, "test", config=config)
    assert result["overall"]["n"] == 80
    assert len(result["subgroups"]) == 10
    for name in (
        "overall.json",
        "subgroups.csv",
        "disparities.json",
        "protocol.json",
        "report.md",
        "report.html",
        "roc.png",
        "pr.png",
        "reliability.png",
    ):
        assert (tmp_path / "result" / name).exists(), name
    with pytest.raises(ValueError, match="validation-predictions"):
        evaluate_run(source, tmp_path / "bad", "malleus_full", 43, "test", calibrate=True, config=config)
    calibrated = evaluate_run(
        source,
        tmp_path / "calibrated",
        "malleus_full",
        43,
        "test",
        validation_predictions_path=source,
        calibrate=True,
        config=config,
    )
    assert calibrated["overall"]["calibrated"]
    assert (tmp_path / "calibrated" / "calibration.json").exists()
