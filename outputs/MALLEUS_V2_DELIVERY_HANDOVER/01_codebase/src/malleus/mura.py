"""Deterministic MURA study preprocessing into memory-mapped multi-view tensors."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn
from sklearn.model_selection import StratifiedShuffleSplit

ANATOMIES = ("ELBOW", "FINGER", "FOREARM", "HAND", "HUMERUS", "SHOULDER", "WRIST")
ANATOMY_TO_ID = {name: index for index, name in enumerate(ANATOMIES)}


def _study_parts(path: str) -> tuple[str, str, str, str]:
    parts = PurePosixPath(path).parts
    anatomy_index = next((index for index, part in enumerate(parts) if part.startswith("XR_")), None)
    if anatomy_index is None or len(parts) <= anatomy_index + 2:
        raise ValueError(f"Cannot parse MURA study path: {path}")
    anatomy = parts[anatomy_index].removeprefix("XR_")
    patient = parts[anatomy_index + 1]
    study = parts[anatomy_index + 2].rstrip("/")
    return anatomy, patient, study, f"{anatomy}/{patient}"


def _resolve_image(mura_root: Path, relative_path: str) -> Path:
    path = PurePosixPath(relative_path)
    parts = path.parts
    anatomy_index = next(index for index, part in enumerate(parts) if part.startswith("XR_"))
    return mura_root.joinpath(*parts[anatomy_index - 1 :])


def _image_order(path: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", PurePosixPath(path).stem)
    return (int(match.group(1)) if match else 0, path)


def read_mura_studies(mura_root: str | Path) -> pd.DataFrame:
    root = Path(mura_root)
    if not root.exists():
        raise FileNotFoundError(f"MURA root does not exist: {root}")
    records = []
    for source_split, prefix in (("train", "train"), ("validation", "valid")):
        label_path = root / f"{prefix}_labeled_studies.csv"
        image_path = root / f"{prefix}_image_paths.csv"
        if not label_path.exists() or not image_path.exists():
            raise FileNotFoundError(f"Expected MURA CSV files at {label_path} and {image_path}")
        labels = pd.read_csv(
            label_path, header=None, names=["study_path", "label"], dtype={"study_path": str}
        )
        images = pd.read_csv(image_path, header=None, names=["image_path"], dtype=str)
        labels["study_path"] = labels["study_path"].str.rstrip("/")
        if labels["study_path"].duplicated().any() or not labels["label"].isin([0, 1]).all():
            raise ValueError(f"Duplicate studies or invalid labels in {label_path}")
        images["study_path"] = images["image_path"].map(lambda value: str(PurePosixPath(value).parent))
        grouped = {
            key: sorted(group["image_path"].tolist(), key=_image_order)
            for key, group in images.groupby("study_path")
        }
        if set(labels["study_path"]) != set(grouped):
            missing_images = len(set(labels["study_path"]) - set(grouped))
            missing_labels = len(set(grouped) - set(labels["study_path"]))
            raise ValueError(
                f"MURA manifest mismatch: {missing_images} studies lack images; {missing_labels} image groups lack labels"
            )
        for row in labels.itertuples(index=False):
            anatomy, patient, study, patient_id = _study_parts(row.study_path)
            image_paths = grouped[row.study_path]
            records.append(
                {
                    "study_id": f"{anatomy}/{patient}/{study}",
                    "source_split": source_split,
                    "study_path": row.study_path,
                    "patient_id": patient_id,
                    "anatomy": anatomy,
                    "anatomy_label": ANATOMY_TO_ID[anatomy],
                    "label": int(row.label),
                    "image_paths": image_paths,
                    "n_views": len(image_paths),
                }
            )
    result = pd.DataFrame(records)
    if result["study_id"].duplicated().any():
        raise ValueError("Resolved MURA study IDs are not unique")
    return result


def assign_frozen_splits(studies: pd.DataFrame, test_fraction: float = 0.10, seed: int = 43) -> pd.Series:
    """Carve test from training patients only; official validation remains untouched."""
    if not 0.05 <= test_fraction <= 0.30:
        raise ValueError("test_fraction must be between 0.05 and 0.30")
    split = studies["source_split"].copy()
    train = studies.loc[studies["source_split"].eq("train")]
    patient_table = train.groupby("patient_id").agg(
        anatomy=("anatomy", lambda values: "/".join(sorted(set(values)))),
        labels=("label", lambda values: "".join(map(str, sorted(set(values))))),
    )
    strata = (patient_table["anatomy"] + "_" + patient_table["labels"]).to_numpy()
    counts = Counter(strata)
    strata = np.array([value if counts[value] >= 2 else "rare" for value in strata])
    if sum(strata == "rare") < 2:
        strata = np.array(["rare" if value == "rare" else value for value in strata])
    patients = patient_table.index.to_numpy()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_indices, test_indices = next(splitter.split(patients, strata))
    del train_indices
    test_patients = set(patients[test_indices])
    split.loc[train.index[train["patient_id"].isin(test_patients)]] = "test"
    # Explicit assertion before any tensor is written.
    leakage = split.groupby(studies["patient_id"]).nunique()
    if leakage.gt(1).any():
        raise RuntimeError("Patient-safe split construction failed")
    return split


def prepare_mura(
    mura_root: str | Path = r"G:\Downloads\archive\MURA-v1.1",
    output_path: str | Path = r"data\studies.npz",
    image_size: int = 320,
    max_views: int = 4,
    test_fraction: float = 0.10,
    seed: int = 43,
    force: bool = False,
) -> Path:
    """Prepare MURA once. Images live in a float16 .npy memmap beside studies.npz."""
    root = Path(mura_root)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image_store = output.parent / f"{output.stem}_images" / "images.npy"
    if output.exists() and image_store.exists() and not force:
        from malleus.training import NPZStudyDataset

        for split in ("train", "validation", "test"):
            NPZStudyDataset(output, split)
        print(f"Prepared MURA already valid: {output}")
        return output
    studies = read_mura_studies(root)
    studies["split"] = assign_frozen_splits(studies, test_fraction, seed)
    n = len(studies)
    shape = (n, max_views, 3, image_size, image_size)
    image_store.parent.mkdir(parents=True, exist_ok=True)
    temporary_store = image_store.with_suffix(".npy.partial")
    if temporary_store.exists():
        temporary_store.unlink()
    tensor = np.lib.format.open_memmap(temporary_store, mode="w+", dtype=np.float16, shape=shape)
    view_mask = np.zeros((n, max_views), dtype=bool)
    kept_views = np.zeros(n, dtype=np.int16)
    with Progress(
        TextColumn("[bold]Preparing MURA"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("{task.completed}/{task.total} studies"),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("prepare", total=n)
        for index, row in enumerate(studies.itertuples(index=False)):
            selected_paths = row.image_paths[:max_views]
            kept_views[index] = len(selected_paths)
            view_mask[index, : len(selected_paths)] = True
            for view_index, relative in enumerate(selected_paths):
                source = _resolve_image(root, relative)
                with Image.open(source) as opened:
                    image = ImageOps.exif_transpose(opened).convert("L")
                    image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
                    array = np.asarray(image, dtype=np.float32) / 255.0
                tensor[index, view_index] = np.repeat(array[None, ...], 3, axis=0).astype(np.float16)
            if index % 25 == 0:
                tensor.flush()
            progress.advance(task)
    tensor.flush()
    del tensor
    os.replace(temporary_store, image_store)
    manifest = studies.drop(columns="image_paths").copy()
    manifest["kept_views"] = kept_views
    manifest["truncated"] = manifest["n_views"] > max_views
    manifest["max_views"] = max_views
    manifest["image_size"] = image_size
    manifest.to_csv(output.parent / "studies_manifest.csv", index=False)
    # Relative path keeps the prepared bundle portable within the project.
    relative_store = os.path.relpath(image_store, output.parent)
    temporary_output = output.with_suffix(".npz.partial")
    with temporary_output.open("wb") as handle:
        np.savez(
            handle,
            images=np.array(relative_store),
            view_mask=view_mask,
            labels=studies["label"].to_numpy(np.int8),
            splits=studies["split"].to_numpy(str),
            study_ids=studies["study_id"].to_numpy(str),
            patient_ids=studies["patient_id"].to_numpy(str),
            anatomy_labels=studies["anatomy_label"].to_numpy(np.int64),
            anatomies=studies["anatomy"].to_numpy(str),
        )
    os.replace(temporary_output, output)
    provenance = {
        "dataset": "MURA-v1.1",
        "mura_root": str(root),
        "studies": n,
        "split_counts": studies["split"].value_counts().to_dict(),
        "image_shape": shape,
        "image_dtype": "float16",
        "max_views": max_views,
        "truncated_studies": int(manifest["truncated"].sum()),
        "test_policy": f"patient-level stratified carve from train, seed={seed}, fraction={test_fraction}",
        "validation_policy": "official MURA validation preserved",
        "sex_metadata": "unavailable in standard MURA manifests",
    }
    (output.parent / "dataset_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    from malleus.training import NPZStudyDataset

    counts = {}
    for split in ("train", "validation", "test"):
        counts[split] = len(NPZStudyDataset(output, split))
    print(f"Prepared {n} MURA studies at {output}: {counts}")
    print(f"Memory-mapped images: {image_store} ({image_store.stat().st_size / 1024**3:.2f} GiB)")
    return output
