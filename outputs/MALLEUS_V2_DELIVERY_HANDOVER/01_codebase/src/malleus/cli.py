"""Command-line entrypoints for reproducible MALLEUS experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from malleus.analysis import analyze_prediction_runs, save_run_analysis
from malleus.config import ABLATION_VARIANTS, EvaluationConfig, ExperimentConfig
from malleus.evaluation import evaluate_run
from malleus.metrics import metrics_with_intervals
from malleus.mura import prepare_mura
from malleus.predictions import load_predictions
from malleus.reporting import plot_robustness, save_json, write_html_report
from malleus.robustness import (
    SUPPORTED_CORRUPTIONS,
    load_image_manifest,
    load_predictor,
    robustness_summary,
    robustness_sweep,
)
from malleus.robustness_model import evaluate_checkpoint_robustness
from malleus.statistics import compare_across_seeds, compare_all_to_reference, holm_adjust
from malleus.training import baseline_config, predict_studies, run_ablations, train_model

app = typer.Typer(
    help="MALLEUS-V2 matched-protocol training, evaluation, and statistical comparison.", no_args_is_help=True
)


@app.command()
def evaluate(
    predictions: Path = typer.Argument(..., help="CSV/Parquet study-level predictions."),
    output: Path = typer.Option(..., "--output", "-o"),
    model: str = typer.Option(...),
    seed: int | None = typer.Option(None),
    split: str = typer.Option("test"),
    metadata: Path | None = typer.Option(None, help="Optional study_id + sex/anatomy/site/custom columns."),
    threshold: float = typer.Option(0.5),
    bootstrap: int = typer.Option(1000),
    calibration_bins: int = typer.Option(10),
    calibration_binning: str = typer.Option("uniform"),
    subgroups: str = typer.Option("sex,anatomy"),
    intersections: str = typer.Option("", help="Comma-separated intersection, e.g. sex,anatomy."),
    min_group_size: int = typer.Option(30),
    calibrate: bool = typer.Option(False),
    validation_predictions: Path | None = typer.Option(None),
) -> None:
    settings = EvaluationConfig(
        threshold=threshold,
        bootstrap_samples=bootstrap,
        calibration_bins=calibration_bins,
        calibration_binning=calibration_binning,
        subgroup_columns=tuple(item.strip() for item in subgroups.split(",") if item.strip()),
        intersectional_columns=tuple(item.strip() for item in intersections.split(",") if item.strip()),
        min_group_size=min_group_size,
    )
    result = evaluate_run(
        predictions,
        output,
        model,
        seed,
        split,
        metadata,
        validation_predictions,
        calibrate,
        settings,
    )
    typer.echo(f"Evaluation written to {output}")
    typer.echo(
        f"ROC-AUC={result['overall']['roc_auc']:.4f} F1={result['overall']['f1']:.4f} Brier={result['overall']['brier']:.4f} ECE={result['overall']['ece']:.4f}"
    )


@app.command()
def compare(
    predictions: Path = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    reference: str = typer.Option(..., help="Reference model name."),
    models: str | None = typer.Option(None, help="Comma-separated alternatives; default all others."),
    seed: int | None = typer.Option(None),
    split: str = typer.Option("test"),
    threshold: float = typer.Option(0.5),
    bootstrap: int = typer.Option(2000),
) -> None:
    frame = load_predictions(predictions)
    alternatives = [item.strip() for item in models.split(",")] if models else None
    if seed is None and frame["seed"].nunique() == 1:
        seed = int(frame["seed"].iloc[0])
    if seed is None:
        raise typer.BadParameter(
            "Select --seed for paired study-level tests; use compare-seeds for multi-seed inference"
        )
    table = compare_all_to_reference(
        frame,
        reference,
        alternatives,
        seed=seed,
        split=split,
        threshold=threshold,
        n_bootstrap=bootstrap,
    )
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "statistical_comparisons.csv", index=False)
    write_html_report(output)
    typer.echo(
        table[["model_a", "model_b", "auc_difference", "delong_p", "delong_p_holm"]].to_string(index=False)
    )


@app.command("compare-seeds")
def compare_seeds(
    predictions: Path = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    reference: str = typer.Option(...),
    models: str | None = typer.Option(None),
    split: str = typer.Option("test"),
    metric: str = typer.Option("roc_auc"),
    threshold: float = typer.Option(0.5),
) -> None:
    frame = load_predictions(predictions)
    candidates = (
        [item.strip() for item in models.split(",")] if models else sorted(set(frame["model"]) - {reference})
    )
    rows = []
    for (model, seed), selected in frame.loc[frame["split"].eq(split)].groupby(["model", "seed"]):
        result = metrics_with_intervals(
            selected["label"].to_numpy(), selected["probability"].to_numpy(), threshold, n_bootstrap=0
        )
        rows.append({"model": model, "seed": int(seed), metric: result[metric]})
    per_seed = pd.DataFrame(rows)
    results = [compare_across_seeds(per_seed, reference, candidate, metric) for candidate in candidates]
    table = pd.DataFrame(results)
    table["selected_p_holm"] = holm_adjust(table["selected_p"].to_numpy())
    output.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(output / "per_seed_metrics.csv", index=False)
    table.to_csv(output / "seed_comparisons.csv", index=False)
    write_html_report(output)
    typer.echo(table.to_string(index=False))


@app.command()
def robustness(
    manifest: Path = typer.Argument(..., help="CSV with study_id,image_path,label and optional groups."),
    predictor: str = typer.Option(..., help="Python predictor 'package.module:function'."),
    output: Path = typer.Option(..., "--output", "-o"),
    corruptions: str = typer.Option(",".join(SUPPORTED_CORRUPTIONS)),
    severities: str = typer.Option("1,2,3,4,5"),
    threshold: float = typer.Option(0.5),
    batch_size: int = typer.Option(16),
    seed: int = typer.Option(43),
) -> None:
    metadata, images = load_image_manifest(manifest)
    table = robustness_sweep(
        images,
        metadata["label"].to_numpy(),
        load_predictor(predictor),
        tuple(item.strip() for item in corruptions.split(",") if item.strip()),
        tuple(int(item) for item in severities.split(",")),
        threshold,
        batch_size,
        seed,
    )
    summary = robustness_summary(table)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "robustness.csv", index=False)
    summary.to_csv(output / "robustness_summary.csv", index=False)
    plot_robustness(table, output)
    save_json(
        output / "protocol.json",
        {"predictor": predictor, "seed": seed, "threshold": threshold, "data": str(manifest)},
    )
    write_html_report(output)
    typer.echo(summary.to_string(index=False))


@app.command("robustness-model")
def robustness_model(
    data: Path = typer.Argument(..., help="NPZ multi-view study tensors."),
    checkpoint: Path = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    split: str = typer.Option("test"),
    corruptions: str = typer.Option(",".join(SUPPORTED_CORRUPTIONS)),
    severities: str = typer.Option("1,2,3,4,5"),
    threshold: float = typer.Option(0.5),
    batch_size: int = typer.Option(4),
    device: str = typer.Option("auto"),
    seed: int = typer.Option(43),
) -> None:
    table = evaluate_checkpoint_robustness(
        data,
        checkpoint,
        split,
        tuple(item.strip() for item in corruptions.split(",") if item.strip()),
        tuple(int(item) for item in severities.split(",")),
        threshold,
        batch_size,
        device,
        seed,
    )
    summary = robustness_summary(table)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "robustness.csv", index=False)
    summary.to_csv(output / "robustness_summary.csv", index=False)
    plot_robustness(table, output)
    save_json(
        output / "protocol.json",
        {
            "checkpoint": str(checkpoint),
            "data": str(data),
            "split": split,
            "seed": seed,
            "threshold": threshold,
        },
    )
    write_html_report(output)
    typer.echo(summary.to_string(index=False))


@app.command("prepare-mura")
def prepare_mura_command(
    mura_root: Path = typer.Option(Path(r"G:\Downloads\archive\MURA-v1.1"), "--mura-root"),
    data: Path = typer.Option(Path(r"data\studies.npz"), "--data"),
    image_size: int = typer.Option(320),
    max_views: int = typer.Option(4),
    test_fraction: float = typer.Option(0.10),
    seed: int = typer.Option(43),
    force: bool = typer.Option(False),
) -> None:
    prepare_mura(mura_root, data, image_size, max_views, test_fraction, seed, force)


@app.command()
def start(
    mura_root: Path = typer.Option(Path(r"G:\Downloads\archive\MURA-v1.1"), "--mura-root"),
    data: Path = typer.Option(Path(r"data\studies.npz"), "--data"),
    config: Path = typer.Option(Path(r"configs\malleus_full.yaml"), "--config"),
    output: Path = typer.Option(Path(r"runs\malleus_full"), "--output"),
    seed: int | None = typer.Option(None, help="Run one seed; default runs every seed in the config."),
    force_prepare: bool = typer.Option(False),
    skip_completed: bool = typer.Option(True),
) -> None:
    """Prepare MURA if needed, then train all configured seeds with live progress."""
    settings = ExperimentConfig.load(config)
    prepare_mura(
        mura_root,
        data,
        image_size=settings.model.image_size,
        max_views=settings.model.max_views,
        seed=settings.seeds[0],
        force=force_prepare,
    )
    seeds = (seed,) if seed is not None else settings.seeds
    prediction_files = []
    for current_seed in seeds:
        run_output = output / f"seed_{current_seed}"
        prediction_file = run_output / "validation_predictions.csv"
        completed = (run_output / "best.pt").exists() and prediction_file.exists()
        if skip_completed and completed:
            typer.echo(f"Skipping completed seed {current_seed}: {run_output / 'best.pt'}")
        else:
            # Preserve automatic resume for unfinished runs; --no-skip-completed means a true restart
            # for completed runs so the same seed can be retrained in place without stale optimizer state.
            force_restart = completed and not skip_completed
            checkpoint = train_model(data, settings, current_seed, run_output, resume=not force_restart)
            predictions = predict_studies(data, checkpoint, "validation", settings.training.device)
            predictions.to_csv(prediction_file, index=False)
            typer.echo(f"Seed {current_seed} checkpoint: {checkpoint}")
        prediction_files.append(prediction_file)
    combined = pd.concat([pd.read_csv(path) for path in prediction_files], ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output / "all_validation_predictions.csv", index=False)
    typer.echo(
        f"Training complete. Combined validation predictions: {output / 'all_validation_predictions.csv'}"
    )


@app.command()
def train(
    data: Path = typer.Argument(..., help="NPZ study tensors with train/validation/test split labels."),
    config: Path = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    seed: int = typer.Option(43),
) -> None:
    settings = ExperimentConfig.load(config)
    checkpoint = train_model(data, settings, seed, output)
    predictions = predict_studies(data, checkpoint, "validation", settings.training.device)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    typer.echo(f"Checkpoint: {checkpoint}")


@app.command()
def ablate(
    data: Path = typer.Argument(...),
    config: Path = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    variants: str | None = typer.Option(None, help=f"Default: {','.join(ABLATION_VARIANTS)}"),
) -> None:
    settings = ExperimentConfig.load(config)
    selected = [item.strip() for item in variants.split(",")] if variants else None
    if selected is not None and "malleus_full" not in selected:
        raise typer.BadParameter(
            "Ablation comparison requires 'malleus_full' as the matched reference variant"
        )
    predictions = run_ablations(data, settings, output, selected)
    analysis = analyze_prediction_runs(
        predictions,
        reference="malleus_full",
        split=settings.split,
        threshold=settings.evaluation.threshold,
        n_bootstrap=settings.evaluation.bootstrap_samples,
    )
    save_run_analysis(analysis, output)
    typer.echo(f"{len(predictions)} prediction rows and statistical tables written to {output}")


@app.command()
def baselines(
    data: Path = typer.Argument(...),
    config: Path = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o"),
    backbones: str = typer.Option("resnet18,resnet50,densenet121,vit_t"),
) -> None:
    base = ExperimentConfig.load(config)
    frames = []
    experiment_configs = [base] + [baseline_config(base, item.strip()) for item in backbones.split(",")]
    for settings in experiment_configs:
        for seed in settings.seeds:
            run_output = output / settings.name / f"seed_{seed}"
            checkpoint = train_model(data, settings, seed, run_output)
            for split in ("validation", settings.split):
                frames.append(predict_studies(data, checkpoint, split, settings.training.device))
    predictions = pd.concat(frames, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "baseline_predictions.csv", index=False)
    analysis = analyze_prediction_runs(
        predictions,
        reference=base.name,
        split=base.split,
        threshold=base.evaluation.threshold,
        n_bootstrap=base.evaluation.bootstrap_samples,
    )
    save_run_analysis(analysis, output)
    typer.echo(f"{len(predictions)} prediction rows and matched statistical tables written to {output}")


@app.command()
def report(results: Path = typer.Argument(...)) -> None:
    write_html_report(results)
    typer.echo(f"HTML report: {results / 'report.html'}")


if __name__ == "__main__":
    app()
