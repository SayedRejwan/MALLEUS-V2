# Data Contracts & Deterministic Memmap Regeneration

## Included Frozen Data Contracts
- `studies.npz`: Frozen study-level split, patient ID, binary label, 7-class anatomy label, and view mask arrays across all **14,656 MURA v1.1 studies** (`train=12,119`, `validation=1,199`, `test=1,338`). Zero patient overlap across splits (`14,052` unique patient IDs; runtime leakage check enforced on load).
- `studies_manifest.csv`: Full tabular manifest detailing per-study view counts (`40,005` total views; `39,655` kept at `max_views=4`; `274` studies truncated = `1.87%`).
- `dataset_provenance.json`: Exact provenance and stratified split carve parameters (`seed=43`, `test_fraction=0.10` carved strictly from training patients; official 1,199-study MURA validation set preserved intact).

## Why `studies_images/images.npy` (33.54 GiB) Is Not Duplicated Here
The memory-mapped float16 image tensor (`f:\02_AI_ML_Projects\MALLEUS-V2\data\studies_images\images.npy`, shape `14656 × 4 × 3 × 320 × 320`, `36,018,585,728` bytes) is excluded from portable handover duplication to conserve ~33.54 GiB of storage.

To regenerate `studies_images/images.npy` bit-identically on any machine with raw `MURA-v1.1`:
```powershell
python -m malleus.cli prepare-mura --mura-root "G:\Downloads\archive\MURA-v1.1" --data "data\studies.npz" --force
```
