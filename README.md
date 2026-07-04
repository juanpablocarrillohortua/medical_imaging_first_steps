# Pulmonary Nodule Classification on LUNA16 CT — DenseNet121 Transfer Learning

![Python](https://img.shields.io/badge/Python-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-%234C78A8.svg?style=for-the-badge&logo=seaborn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-%238CAAE6.svg?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E.svg?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626.svg?style=for-the-badge&logo=jupyter&logoColor=white)
![PyDICOM](https://img.shields.io/badge/PyDICOM-blue.svg?style=for-the-badge&logo=python&logoColor=white)
![SimpleITK](https://img.shields.io/badge/SimpleITK-%232D82B7.svg?style=for-the-badge&logo=insighttoolkit&logoColor=white)


Binary classification of pulmonary nodules (**tumor** vs. **healthy tissue**) from chest CT scans of
the [LUNA16](https://luna16.grand-challenge.org/) dataset. For every annotated nodule and healthy
candidate, a `224×224` axial patch is cropped around its physical coordinate, clipped to the
`[-1000, 400]` Hounsfield-Unit lung window, and fed to a **DenseNet121** backbone pretrained on
ImageNet — its convolutional body frozen, with a small custom classifier head (and the last
`denseblock4` layers) fine-tuned. Class imbalance (tumors are rare) is handled by undersampling the
healthy class, horizontal-flip augmentation of tumors, and an optional weighted loss. Because the
decision threshold trades recall against precision on this imbalanced medical task, the model is
evaluated across a sweep of thresholds rather than a fixed `0.5`. The repo also includes exploratory
DICOM / PET-CT notebooks for hands-on medical-imaging analysis.

> ℹ️ This is a **learning project** — a first hands-on tour of medical imaging + deep learning. There
> is no packaged app or test suite yet; work happens in Jupyter notebooks plus a couple of shared
> `.py` modules.

**Pipeline at a glance:**
`data/` → `utils/data_set_loader.py` → `datasets/final/dataset_split.npz` → training notebook → `models/model_v3_weights.pt`

---

## Model Metrics

Evaluation of the best model (**V3**, saved to `models/model_v3_weights.pt`) on the held-out test
split, from the final `evaluar_con_umbral` cell of
[`notebooks/train_only_fully_concted_layer.ipynb`](notebooks/train_only_fully_concted_layer.ipynb).
Since the positive (tumor) class is the minority and clinically the costly one to miss, the decision
threshold is swept rather than fixed — a **lower** threshold favours **recall** (catch more tumors),
a **higher** one favours **precision**.

| Threshold | Recall | Precision | F1 | Accuracy |
|:---------:|:------:|:---------:|:----:|:--------:|
| 0.2 | 0.949 | 0.380 | 0.543 | 0.680 |
| 0.3 | 0.920 | 0.420 | 0.576 | 0.730 |
| 0.4 | 0.893 | 0.455 | 0.602 | 0.764 |
| 0.5 | 0.851 | 0.495 | 0.626 | 0.796 |
| 0.6 | 0.818 | 0.536 | 0.648 | 0.822 |
| 0.7 | 0.786 | 0.593 | 0.676 | 0.849 |

The backbone is `torchvision.models.densenet121` (ImageNet weights); the classifier head is a small
MLP (`BatchNorm1d(1024) → Dropout → Linear(1024,256) → ReLU → Linear(256,2)`), trained with a
class-weighted `CrossEntropyLoss` and early stopping on validation loss.

---

## Installation (getting started)

### 1. Environment

```bash
# clone, then from the project root:
python -m venv .venv
# Windows:        .venv\Scripts\activate
# Linux / macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

### 2. PyTorch (installed separately — CUDA build)

Torch/torchvision are **not** pinned in `requirements.txt` because the right wheel depends on your
GPU / CUDA version. Pick the matching `--index-url` from the
[PyTorch install guide](https://pytorch.org/get-started/locally/):

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

### 3. Get the data

All datasets are **local-only** (gitignored). Download the LUNA16 data from the links in
[References](#references) and place it under `data/`:

- **CT volumes** — `subset0.zip … subset9.zip` from the two Zenodo records (LUNA16 Part 1/2 and
  Part 2/2). Keep them zipped; the loader unzips each into `data/subsetN/subsetN/*.mhd|*.raw`.
- **Labels** — `annotations.csv` (real nodules) and `candidates.csv` (candidates; `class==0` are the
  healthy samples) into `data/`.

Expected layout:

```
data/
├── annotations.csv
├── candidates.csv
├── subset0.zip
├── subset1.zip
│   ...
└── subset9.zip
```

> **Optional — exploratory notebook only:** to run `single_image_processing.ipynb`, download the
> **ACRIN-NSCLC-FDG-PET** DICOM collection from The Cancer Imaging Archive into
> `acrin_nsclc_fdg_pet/` (e.g. `acrin_nsclc_fdg_pet/ACRIN-NSCLC-FDG-PET-115/...`). This is **not**
> needed for the LUNA16 training pipeline.

### 4. Build the dataset

This is the key step — turn the raw CT volumes into a ready-to-train, balanced, split tensor file by
running the preprocessing pipeline:

```bash
python utils/data_set_loader.py            # full run over all subsets
python utils/data_set_loader.py --one_dir  # quick smoke test on a single subset
```

What it does, end to end:

1. **Auto-unzips** any `subsetN.zip` that isn't already extracted.
2. **Extracts patches** — reads each `.mhd` volume **once** with SimpleITK (parallel, 8 workers),
   converts each nodule/candidate's physical coordinate to a pixel index, and crops the `224×224`
   axial patch clipped to `[-1000, 400]` HU.
3. **Caches** per-subset stubs in `datasets/img_cache/` (`stub_tumores_subsetN.npz`,
   `stub_sanos_subsetN.npz`) + a tumor `compendio` — signed with an MD5 of their inputs, so
   **re-runs are fast** and only reprocess what changed.
4. **Balances** the classes (undersample healthy to `RATIO × n_tumor`, augment tumors by horizontal
   flip) and makes a **stratified 80/20 train/test split**.
5. **Saves** → `datasets/final/dataset_split.npz` with keys `X_train, X_test, y_train, y_test`.

> **Note on the ratio:** `RATIO = 8` undersamples healthy to 8× the tumor count, but tumors are then
> flip-augmented (×2), so the *effective* train ratio is **~4:1** (this is what the loader prints as
> `Ratio: 4.00:1`).

Load the result anywhere with:

```python
import numpy as np
split = np.load("datasets/final/dataset_split.npz")
X_train, y_train = split["X_train"], split["y_train"]
X_test,  y_test  = split["X_test"],  split["y_test"]
```

### 5. Train / evaluate

Open [`notebooks/train_only_fully_concted_layer.ipynb`](notebooks/train_only_fully_concted_layer.ipynb),
which loads `../datasets/final/dataset_split.npz`, fine-tunes DenseNet121, and reproduces the metrics
table above. Pretrained weights for the best variant ship in `models/model_v3_weights.pt`.

---

## Project structure

```
medical_imaging_first_steps/
├── data/                     # raw LUNA16 CT + CSVs        (gitignored, you download this)
├── datasets/                 # generated by the loader     (gitignored)
│   ├── img_cache/            #   per-subset stubs + tumor compendium (regenerable caches)
│   └── final/                #   dataset_split.npz  ← training input
├── notebooks/
│   ├── single_image_processing.ipynb              # exploratory DICOM / PET-CT walkthrough (ACRIN)
│   ├── test_with_multiple_patients_data_load.ipynb# interactive LUNA16 extraction (scratch version)
│   └── train_only_fully_concted_layer.ipynb       # DenseNet121 transfer learning + evaluation
├── utils/
│   ├── data_set_loader.py    # the LUNA16 preprocessing pipeline (run this to build the dataset)
│   ├── torch_trains.py       # train_loop: train/val loop, metrics, early stopping
│   ├── performance_graphics.py# graficar_historial / graficar_historial_advanced (history plots)
│   └── __init__.py           # re-exports train_loop, graficar_historial*
├── models/
│   └── model_v3_weights.pt   # trained weights for the best model (V3)
├── acrin_nsclc_fdg_pet/      # optional PET-CT DICOMs for the exploratory notebook (gitignored)
├── app/app.py                # placeholder (empty for now)
├── requirements.txt
├── CLAUDE.md                 # notes for AI assistants working in this repo
└── README.md
```

> `data/`, `datasets/`, `acrin_nsclc_fdg_pet/`, `metadata/`, and all `*.npz` files are **gitignored** —
> they're large and regenerable, so they stay local. `models/model_v3_weights.pt` is the one large
> binary that *is* committed.

---

## A closer glance into the notebooks

### `single_image_processing.ipynb`
An exploratory, single-patient walkthrough of **DICOM / PET-CT** data (the ACRIN-NSCLC-FDG-PET
collection). It reads DICOM slices with `pydicom`, stacks them into a 3D volume ordered by
`ImagePositionPatient[2]`, converts raw values to **Hounsfield Units** via `RescaleSlope` /
`RescaleIntercept`, and lets you scrub through axial slices interactively with `ipywidgets`. It then
demonstrates **clinical windowing** (lung vs. mediastinum), a classic **threshold + connected-components**
tumor segmentation, a **tumor volume estimate in cm³** from the voxel spacing, and an **HU histogram**
comparing tumoral vs. healthy lung tissue. This is the "learn the domain" notebook.

### `test_with_multiple_patients_data_load.ipynb`
The interactive / scratch version of the LUNA16 extraction pipeline that `utils/data_set_loader.py`
later formalizes into a script. It walks step by step through unzipping a subset, loading the
annotation/candidate CSVs, reading `.mhd` volumes with SimpleITK, cropping `224×224` patches around
each nodule, balancing the classes, and doing the train/test split. Useful for understanding **why**
the production loader is shaped the way it is — including the memory-conscious, one-read-per-volume
extraction.

### `train_only_fully_concted_layer.ipynb`
The **training + evaluation** notebook. It loads `datasets/final/dataset_split.npz`, replicates the
single CT channel to 3 channels to match ImageNet input, and fine-tunes `densenet121` with a custom
MLP head. Several tried variants (**V1 / V2 / V3**) are kept as commented cells rather than deleted so
the comparison history stays visible — **V3 is the best** and its weights are saved to
`models/model_v3_weights.pt`. Training uses `utils.train_loop` (train/val loop with F1 / precision /
recall, `ReduceLROnPlateau`, early stopping), history is plotted via `utils.graficar_historial*`, and
the notebook ends with the threshold-sweep evaluation shown in [Model Metrics](#model-metrics).

---

## References

* van Ginneken, B., & Jacobs, C. (2019). *LUNA16 Part 1/2* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3723295

* van Ginneken, B., & Jacobs, C. (2019). *LUNA16 Part 2/2* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.4121926

* Cancer Moonshot Biobank. (2022). *Cancer Moonshot Biobank – Lung Cancer Collection (CMB-LCA)* (Version 12) [dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/3cx3-s132
