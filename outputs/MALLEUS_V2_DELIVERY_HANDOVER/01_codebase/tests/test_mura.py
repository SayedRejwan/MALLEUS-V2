from pathlib import Path

import numpy as np
from PIL import Image

from malleus.mura import prepare_mura, read_mura_studies
from malleus.training import NPZStudyDataset


def _make_mura(root: Path) -> None:
    labels = {"train": [], "valid": []}
    images = {"train": [], "valid": []}
    for source, count, offset in (("train", 10, 1), ("valid", 4, 100)):
        for index in range(count):
            anatomy = "WRIST" if index % 2 == 0 else "ELBOW"
            patient = f"patient{offset + index:05d}"
            label = index % 2
            study = f"study1_{'positive' if label else 'negative'}"
            relative_study = f"MURA-v1.1/{source}/XR_{anatomy}/{patient}/{study}"
            labels[source].append(f"{relative_study}/,{label}")
            for view in range(2 if index % 3 == 0 else 1):
                relative_image = f"{relative_study}/image{view + 1}.png"
                images[source].append(relative_image)
                destination = root.parent / relative_image
                destination.parent.mkdir(parents=True, exist_ok=True)
                array = np.full((40, 36), 50 + index * 10 + view, dtype=np.uint8)
                Image.fromarray(array).save(destination)
    for source, prefix in (("train", "train"), ("valid", "valid")):
        root.joinpath(f"{prefix}_labeled_studies.csv").write_text("\n".join(labels[source]) + "\n")
        root.joinpath(f"{prefix}_image_paths.csv").write_text("\n".join(images[source]) + "\n")


def test_mura_preparation_memmap_and_frozen_patient_splits(tmp_path):
    root = tmp_path / "MURA-v1.1"
    root.mkdir()
    _make_mura(root)
    studies = read_mura_studies(root)
    assert len(studies) == 14
    output = prepare_mura(
        root, tmp_path / "data" / "studies.npz", image_size=32, max_views=2, test_fraction=0.2
    )
    assert output.exists()
    image_file = tmp_path / "data" / "studies_images" / "images.npy"
    memmap = np.load(image_file, mmap_mode="r")
    assert memmap.dtype == np.float16
    assert memmap.shape == (14, 2, 3, 32, 32)
    train = NPZStudyDataset(output, "train")
    validation = NPZStudyDataset(output, "validation")
    test = NPZStudyDataset(output, "test")
    assert len(validation) == 4
    assert len(train) + len(test) == 10
    assert train[0]["images"].dtype == __import__("torch").float32
    assert train.image_path == image_file
    # Existing valid bundles skip regeneration.
    assert prepare_mura(root, output, image_size=32, max_views=2, test_fraction=0.2) == output
