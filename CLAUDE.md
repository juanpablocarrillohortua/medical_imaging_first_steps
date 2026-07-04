# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A learning project for medical imaging + deep learning: binary classification of pulmonary nodules
(tumor vs. healthy) from CT scans, using the LUNA16 dataset, plus exploratory DICOM/PET-CT notebooks
(ACRIN-NSCLC-FDG-PET). There is no test suite, build system, or app entrypoint yet (`app/app.py` is
a placeholder, currently empty). Work happens primarily in Jupyter notebooks plus a couple of shared
`.py` modules. Code comments/notebook prose are in Spanish; keep new comments consistent with that
unless told otherwise.

## Setup

```
pip install -r requirements.txt
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Torch/torchvision are installed separately (CUDA build) because they aren't pinned in
`requirements.txt`. Check the Nvidia/PyTorch docs for the CUDA version that matches the local GPU
before picking the `--index-url`.

There is no lint/test/CI setup — validate changes by running the relevant notebook cells or script directly.

## Data pipeline architecture

The project revolves around a **multi-stage cached extraction pipeline** for LUNA16 CT volumes,
implemented twice: as a standalone script (`data_set_loader.py`, top-level functions in Spanish) and
interactively in `test_with_multiple_patients_data_load.ipynb` (same logic, developed live). When
changing extraction logic, check whether both need to be updated.

Pipeline stages (see `data_set_loader.py:main`):
1. **Discover & unzip subsets** — `data/subsetN.zip` → `data/subsetN/subsetN/*.mhd|*.raw` (LUNA16's
   nested folder convention). Stops at the first `N` with neither a zip nor a folder.
2. **Load CSVs** — `data/annotations.csv` (real nodules) and `data/candidates.csv` (candidates,
   `class==0` filtered out as "sanos"/healthy candidates).
3. **Build a `{seriesuid: path}` index** across all discovered subsets.
4. **Extract patches** — for each annotation/candidate row, read the `.mhd` volume with SimpleITK,
   convert the physical coordinate to a pixel index, take the axial slice, and crop a
   `224x224` (`TAMANO_PATCH`) patch centered on it, clipped to `[-1000, 400]` HU
   (`HU_MIN`/`HU_MAX`). Extraction is parallelized with a `ThreadPoolExecutor` (`N_WORKERS=8`).
5. **Two-level disk caching** to avoid recomputation:
   - Per-subset **stubs**: `stub_tumores_subsetN.npz` / `stub_sanos_subsetN.npz`, each holding `X`,
     `y`, and an md5 `firma` (signature) of the subset's file listing + row count + patch size. If
     the signature doesn't match, the stub is regenerated.
   - Global **compendios**: `compendio_tumores.npz` / `compendio_sanos.npz` (compendio_sanos is
     gitignored/not committed at present) built by memory-mapping all per-subset stubs together —
     used so the full array is never held twice in RAM.
   - The tumor compendio is small enough to load fully into RAM; healthy patches instead are sampled
     directly from stubs proportionally (`samplear_sanos_directo`) without materializing the whole
     compendio, since there are far more of them.
6. **Balance classes** (`balancear`): undersample healthy to `RATIO * n_tumor` (currently `RATIO=8`
   in the script; historically 2:1 — check the constant before assuming a ratio), and augment tumors
   via horizontal flip (`np.flip(..., axis=2)`).
7. **Stratified 80/20 train/test split** (`sklearn.train_test_split`, `SEED=42`).
8. **Save** to `dataset_split.npz` with keys `X_train, X_test, y_train, y_test`.

All of the `stub_*.npz`, `compendio_*.npz`, `dataset_split.npz` files are large local caches (some
multi-GB) sitting in the working tree but **not** tracked by git (`*.npz` is gitignored). Treat them
as regenerable build artifacts, not source: don't hand-edit them, and regenerate via the pipeline
(`python data_set_loader.py` or the equivalent notebook cells) if the extraction logic or dataset
changes. Don't casually delete them — regeneration can take a long time (it re-extracts patches from
every `.mhd` volume). Note `model_v3_weights.pt` is a trained-weights checkpoint that *is* tracked in
git despite not being source code.

## Training architecture

`train_only_fully_concted_layer.ipynb` loads `dataset_split.npz`, converts patches to
`float32` tensors, replicates the single channel to 3 channels (`repeat(1, 3, 1, 1)`) to match
ImageNet-pretrained input expectations, and wraps them in `TensorDataset`/`DataLoader`.

Model: `torchvision.models.densenet121` pretrained on ImageNet, with the backbone frozen and only
the classifier head (plus, in some variants, the last one or two denselayers of `denseblock4`)
unfrozen for fine-tuning. The classifier head is swapped for a small custom MLP
(`BatchNorm1d(1024) → Dropout → Linear(1024,256) → ReLU → Dropout → Linear(256,2)`). The notebook
keeps several tried variants (V1/V2/V3) as commented-out cells rather than deleting them — V3 is
marked "the best one" and its weights are saved to `model_v3_weights.pt`. When editing, follow that
convention: comment out superseded experiments in place instead of removing them, so the comparison
history stays visible in the notebook.

Shared training/eval helpers live in `utils/` and are imported via `from utils import train_loop,
graficar_historial, graficar_historial_advanced` (re-exported in `utils/__init__.py`):
- `utils/torch_trains.py::train_loop` — the standard train/val loop: per-epoch train + eval passes,
  computes val F1/precision/recall (`sklearn.metrics`, `average='binary'`), supports an optional
  `ReduceLROnPlateau` scheduler, and does early stopping on `val_loss` (`patience` param) restoring
  `best_model_weights` (deep-copied state dict) when it stops. Returns a `history` dict with
  `train_loss/train_acc/val_loss/val_acc/val_f1/val_precision/val_recall` lists.
- `utils/performance_graphics.py::graficar_historial` / `graficar_historial_advanced` — plot that
  history (loss/accuracy, or a fuller 2x3 grid including F1/precision/recall) via matplotlib.

Class imbalance (tumor is the minority class) is handled at two points: dataset-level via the
`RATIO` undersampling in `data_set_loader.py`/loader notebook, and optionally at loss-level via
`nn.CrossEntropyLoss(weight=class_weights)` in some training variants.

Since predicted probability threshold matters for recall/precision trade-off on a medical
(imbalanced) task, evaluation sweeps decision thresholds rather than assuming 0.5 — see
`evaluar_con_umbral` near the end of `train_only_fully_concted_layer.ipynb`, which reports
recall/precision/F1/accuracy at umbral values `[0.2, 0.3, 0.4, 0.5, 0.6, 0.7]` for the loaded
`model_v3_weights.pt`.

## Other notebooks

- `single_image_processing.ipynb` — exploratory, single-patient DICOM walkthrough on the ACRIN
  PET-CT dataset (`acrin_nsclc_fdg_pet/`): reading DICOM with pydicom, stacking slices into a 3D
  volume ordered by `ImagePositionPatient[2]`, converting to Hounsfield Units via
  `RescaleSlope`/`RescaleIntercept`, interactive slice viewing with `ipywidgets`, clinical windowing,
  and HU histogram comparison between tumor and healthy lung tissue.
- `test_with_multiple_patients_data_load.ipynb` — the interactive/scratch version of the
  LUNA16 extraction pipeline that `data_set_loader.py` formalizes into a script; useful for
  understanding *why* the script pipeline is shaped the way it is, since it shows the
  step-by-step exploration (unzipping, CSV loading, per-patient `.mhd` reads, patch extraction)
  before it was consolidated.

## Gitignore / data layout notes

`.gitignore` excludes `acrin_nsclc_fdg_pet`, `venv/`, `__pycache__/`, `metadata/`, `data/`, `*.npz`,
`*.pkl` — i.e. all raw/derived datasets are meant to stay local-only. `model_v3_weights.pt` is the
one large binary that's actually committed to git; everything else multi-GB in the tree
(`stub_*.npz`, `compendio_*.npz`, `dataset_split.npz`, `data/`, `acrin_nsclc_fdg_pet/`) is untracked
local state.
