"""
preparar_dataset.py
===================
Complete preprocessing pipeline for LUNA16 pulmonary nodule classification.

Steps:
  1. Unzip all available subsetN.zip files (for when subsetN+1 is not found)
  2. Load the annotations and candidates CSVs
  3. Build a unified path dictionary across all subsets
  4. Extract patches of real tumors    (parallel, 8 workers)
  5. Extract patches of healthy lungs   (parallel, 8 workers)
  6. Balance classes: undersample healthy + augment tumors (ratio 2:1)
  7. Stratified 80/20 train/test split
  8. Save dataset_split.npz to disk

Artifacts live under datasets/ at the project root:
  datasets/img_cache/  → per-subset stubs (stub_tumores_subsetN.npz, stub_sanos_subsetN.npz)
                         and the global compendium (compendio_tumores.npz)
  datasets/final/      → dataset_split.npz

Usage:
  python utils/data_set_loader.py            # full run over all subsets
  python utils/data_set_loader.py --one_dir  # quick smoke test on a single subset

Output:
  datasets/final/dataset_split.npz  →  keys: X_train, X_test, y_train, y_test
"""

import os
import sys
import gc
import argparse
import hashlib
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIGURATION
# Paths are anchored to the project root (parent of utils/) so the script
# works regardless of the current working directory.
# ─────────────────────────────────────────────
ROOT            = Path(__file__).resolve().parent.parent
DATA_DIR        = ROOT / "data"
DATASETS_DIR    = ROOT / "datasets"
IMG_CACHE_DIR   = DATASETS_DIR / "img_cache"   # per-subset stubs + compendium
FINAL_DIR       = DATASETS_DIR / "final"       # dataset_split.npz

CSV_ANOTACIONES = DATA_DIR / "annotations.csv"
CSV_CANDIDATOS  = DATA_DIR / "candidates.csv"

TAMANO_PATCH        = 224
HU_MIN, HU_MAX      = -1000, 400
SEED                = 42
N_WORKERS           = 8     # empirical sweet spot for parallel I/O
RATIO               = 8


# ─────────────────────────────────────────────
# PATH HELPERS
# ─────────────────────────────────────────────
def ruta_stub(tipo, nombre):
    """Path of a per-subset stub, e.g. datasets/img_cache/stub_tumores_subset0.npz"""
    return IMG_CACHE_DIR / f"stub_{tipo}_{nombre}.npz"


def ruta_compendio(clase, suffix=""):
    """Path of the global compendium for a class (only tumors are built in main)."""
    tipo = "tumores" if clase == 1 else "sanos"
    return IMG_CACHE_DIR / f"compendio_{tipo}{suffix}.npz"


def ruta_split(suffix=""):
    """Path of the final split, e.g. datasets/final/dataset_split.npz"""
    return FINAL_DIR / f"dataset_split{suffix}.npz"


# ─────────────────────────────────────────────
# STEP 1: DISCOVER AND UNZIP SUBSETS
# Iterates subset0, subset1, ... until it finds
# neither subsetN+1.zip nor the folder
# ─────────────────────────────────────────────
def descubrir_subsets(one_dir=False):
    """
    Returns a list of paths to unzipped folders, e.g.:
      ["data/subset0/subset0/", "data/subset1/subset1/"]
    Stops the search at the first index with neither a zip nor a folder.
    If one_dir is True, stops after the first discovered subset (quick test).
    """
    subsets = []
    i = 0
    while True:
        nombre      = f"subset{i}"
        ruta_zip    = DATA_DIR / f"{nombre}.zip"
        ruta_dest   = DATA_DIR / nombre
        ruta_subset = ruta_dest / nombre                # LUNA16 internal structure

        carpeta_existe = ruta_subset.exists()
        zip_existe     = ruta_zip.exists()

        if not carpeta_existe and not zip_existe:
            # Neither folder nor zip → end of the available subsets
            break

        if not carpeta_existe and zip_existe:
            print(f"📦 Unzipping {nombre}.zip...")
            with zipfile.ZipFile(ruta_zip, "r") as zf:
                zf.extractall(ruta_dest)
            print(f"   ✅ {nombre} unzipped.")

        subsets.append((nombre, ruta_subset))
        i += 1

        if one_dir:
            # Quick-test mode: a single subset is enough
            break

    if not subsets:
        raise FileNotFoundError(
            f"No subset found in '{DATA_DIR}'. "
            "Make sure you have at least subset0.zip or data/subset0/subset0/"
        )

    print(f"\n📂 Available subsets: {[s[0] for s in subsets]}")
    return subsets


# ─────────────────────────────────────────────
# STEP 2: LOAD CSVs
# ─────────────────────────────────────────────
def cargar_csvs():
    df_anotaciones = pd.read_csv(CSV_ANOTACIONES)
    df_candidatos  = pd.read_csv(CSV_CANDIDATOS)
    df_sanos       = df_candidatos[df_candidatos["class"] == 0]

    print(f"🔬 Tumors in annotations.csv : {len(df_anotaciones)}")
    print(f"🫁 Healthy candidates        : {len(df_sanos)}")
    return df_anotaciones, df_sanos


# ─────────────────────────────────────────────
# STEP 3: BUILD THE PATH DICTIONARY
# A single dict {seriesuid: ruta_mhd} with all
# files from all subsets
# ─────────────────────────────────────────────
def construir_indice(subsets):
    diccionario_rutas = {}
    for nombre, ruta_subset in subsets:
        archivos = sorted([f for f in os.listdir(ruta_subset) if f.endswith(".mhd")])
        for f in archivos:
            uid = os.path.splitext(f)[0]
            diccionario_rutas[uid] = os.path.join(ruta_subset, f)
        print(f"   {nombre}: {len(archivos)} .mhd files")

    print(f"   Total UIDs indexed: {len(diccionario_rutas)}")
    return diccionario_rutas


# ─────────────────────────────────────────────
# CORE: EXTRACT A SINGLE PATCH FROM AN OPEN VOLUME
# ─────────────────────────────────────────────
def _recortar_patch(itk_img, volumen_hu, coordX, coordY, coordZ):
    """
    Crop a TAMANO_PATCH×TAMANO_PATCH patch centered on the physical coordinates,
    reusing an already-loaded volume. Returns None if the crop hits an edge.
    """
    coord_pixel      = itk_img.TransformPhysicalPointToIndex([coordX, coordY, coordZ])
    px_x, px_y, px_z = coord_pixel[0], coord_pixel[1], coord_pixel[2]

    corte_axial = volumen_hu[px_z]
    patch = corte_axial[
        px_y - TAMANO_PATCH // 2 : px_y + TAMANO_PATCH // 2,
        px_x - TAMANO_PATCH // 2 : px_x + TAMANO_PATCH // 2,
    ]
    if patch.shape != (TAMANO_PATCH, TAMANO_PATCH):
        return None
    return np.clip(patch, HU_MIN, HU_MAX)


# ─────────────────────────────────────────────
# GENERIC WORKERS (used by both tumors and healthy)
# One task per VOLUME: each .mhd is read exactly once, then all of its rows
# are cropped — instead of re-reading the whole volume once per row.
# ─────────────────────────────────────────────
def _worker_volumen(ruta_mhd, grupo):
    """
    Read one volume once and crop every patch requested for it.
    Returns (list of (orig_idx, patch), n_discarded). orig_idx is the original
    CSV row index, kept so the final array order is deterministic.
    """
    itk_img    = sitk.ReadImage(ruta_mhd)
    volumen_hu = sitk.GetArrayFromImage(itk_img)

    parches = []
    descartados = 0
    for orig_idx, fila in grupo.iterrows():
        patch = _recortar_patch(
            itk_img, volumen_hu, fila["coordX"], fila["coordY"], fila["coordZ"]
        )
        if patch is None:
            descartados += 1
        else:
            parches.append((orig_idx, patch))

    # Release the full CT volume before returning the small patches
    del volumen_hu, itk_img
    return parches, descartados


def _extraer_paralelo(df_subset, diccionario_rutas, clase, desc):
    """
    Extract patches in parallel, one task per volume, and return (X_arr, y_arr).

    The volume is read only once per seriesuid. Patches are reassembled in a
    deterministic order (sorted by original CSV row index) and copied into a
    pre-allocated int16 array chunk by chunk, so peak memory stays at roughly
    one final array (no list-of-patches + np.array double copy).
    """
    grupos = [
        (diccionario_rutas[suid], grupo)
        for suid, grupo in df_subset.groupby("seriesuid", sort=False)
        if suid in diccionario_rutas
    ]

    resultados = []          # list of (orig_idx, patch)
    total_descartados = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        futuros = {
            executor.submit(_worker_volumen, ruta_mhd, grupo): ruta_mhd
            for ruta_mhd, grupo in grupos
        }
        for futuro in tqdm(as_completed(futuros), total=len(futuros), desc=desc):
            parches, descartados = futuro.result()
            resultados.extend(parches)
            total_descartados += descartados

    # Deterministic order regardless of thread completion order
    resultados.sort(key=lambda r: r[0])

    n = len(resultados)
    X_arr = np.empty((n, TAMANO_PATCH, TAMANO_PATCH), dtype=np.int16)
    # Copy each patch into the pre-allocated array and drop its reference right
    # away, so RAM transfers from the list into X_arr instead of holding both in
    # full at once.
    for i in range(n):
        X_arr[i] = resultados[i][1]
        resultados[i] = None
    y_arr = np.full(n, clase, dtype=np.int8)

    del resultados
    return X_arr, y_arr, total_descartados


# ─────────────────────────────────────────────
# STEPS 4 & 5: PER-SUBSET EXTRACTION WITH STUBS
# Each subset has its own stub. At the end
# everything is consolidated into a global compendium.
# ─────────────────────────────────────────────
def _firma_subset(nombre_subset, df, diccionario_rutas_subset):
    claves = sorted(diccionario_rutas_subset.keys())
    return hashlib.md5(
        f"{nombre_subset}_{claves}_{len(df)}_{TAMANO_PATCH}".encode()
    ).hexdigest()


def _cargar_o_extraer_subset(nombre, ruta_subset, df, diccionario_rutas, clase):
    """
    Load the subset's stub if valid; otherwise extract and save it.
    clase=1 → tumors, clase=0 → healthy
    """
    tipo       = "tumores" if clase == 1 else "sanos"
    stub_path  = ruta_stub(tipo, nombre)

    # Filter the path dictionary to only this subset's UIDs
    archivos   = sorted([f for f in os.listdir(ruta_subset) if f.endswith(".mhd")])
    uids_subset = {os.path.splitext(f)[0] for f in archivos}
    dict_subset = {uid: diccionario_rutas[uid] for uid in uids_subset if uid in diccionario_rutas}

    # Only the rows whose seriesuid belongs to this subset
    df_subset  = df[df["seriesuid"].isin(uids_subset)]

    if df_subset.empty:
        print(f"   ⚠️  {nombre}: no rows of class {clase} in this subset, skipping.")
        return np.empty((0, TAMANO_PATCH, TAMANO_PATCH), dtype=np.int16), \
               np.empty((0,), dtype=np.int8)

    firma = _firma_subset(nombre, df_subset, dict_subset)

    if stub_path.exists():
        stub = np.load(stub_path, allow_pickle=False)
        if str(stub["firma"][0]) == firma:
            print(f"   ✅ Stub {stub_path.name} loaded — {stub['X'].shape[0]} patches.")
            return stub["X"], stub["y"]
        print(f"   ⚠️  Stub {stub_path.name} outdated, reprocessing...")
        stub.close()
        stub_path.unlink()

    X_arr, y_arr, descartados = _extraer_paralelo(
        df_subset, dict_subset, clase, desc=f"{nombre} clase {clase}"
    )

    np.savez_compressed(stub_path, X=X_arr, y=y_arr, firma=np.array([firma]))
    print(f"   💾 {stub_path.name} saved — {len(X_arr)} patches, {descartados} discarded.")
    return X_arr, y_arr


def _firma_compendio(subsets, df):
    nombres = [s[0] for s in subsets]
    return hashlib.md5(
        f"compendio_{nombres}_{len(df)}_{TAMANO_PATCH}".encode()
    ).hexdigest()


def construir_compendio(subsets, df, diccionario_rutas, clase, suffix=""):
    tipo           = "tumores" if clase == 1 else "sanos"
    compendio_path = ruta_compendio(clase, suffix)
    firma_global   = _firma_compendio(subsets, df)

    if compendio_path.exists():
        try:
            comp = np.load(compendio_path, allow_pickle=False)
            try:
                firma_valida = str(comp["firma"][0]) == firma_global
            except KeyError:
                firma_valida = False
            n_patches = comp["X"].shape[0] if firma_valida else 0
            comp.close()
        except Exception:
            firma_valida = False
            n_patches    = 0

        if firma_valida:
            print(f"✅ Compendium {compendio_path.name} up to date — {n_patches} total patches.")
            # Return as a memmap to avoid loading everything into RAM
            comp = np.load(compendio_path, allow_pickle=False)
            return comp["X"], comp["y"]

        print(f"⚠️  Compendium {compendio_path.name} outdated, rebuilding...")
        compendio_path.unlink()

    print(f"\n{'🔬' if clase==1 else '🫁'} Building {tipo} compendium ({len(subsets)} subsets, {N_WORKERS} workers)...")

    # ── Step 1: count the total number of patches without loading anything ──
    n_total = 0
    stubs_validos = []
    for nombre, ruta_subset in subsets:
        X_sub, y_sub = _cargar_o_extraer_subset(nombre, ruta_subset, df, diccionario_rutas, clase)
        n_total += len(X_sub)
        stubs_validos.append((nombre, X_sub, y_sub))

    print(f"   Total patches to write: {n_total}")

    # ── Step 2: write chunk by chunk using memmap ──
    # Use a temporary file for X and y, then pack into npz
    mmap_x_path = str(compendio_path) + ".x.tmp"
    mmap_y_path = str(compendio_path) + ".y.tmp"

    X_mmap = np.memmap(mmap_x_path, dtype=np.int16, mode="w+", shape=(n_total, TAMANO_PATCH, TAMANO_PATCH))
    y_mmap = np.memmap(mmap_y_path, dtype=np.int8,  mode="w+", shape=(n_total,))

    offset = 0
    for nombre, X_sub, y_sub in stubs_validos:
        n = len(X_sub)
        X_mmap[offset:offset + n] = X_sub
        y_mmap[offset:offset + n] = y_sub
        offset += n
        print(f"   ✍️  {nombre}: {n} patches written (running total: {offset})")
        del X_sub, y_sub
    del stubs_validos
    gc.collect()

    # Flush to disk
    X_mmap.flush()
    y_mmap.flush()

    # ── Step 3: pack into npz and clean up temporaries ──
    print(f"   📦 Packing compendium into {compendio_path.name}...")
    np.savez_compressed(
        compendio_path,
        X=np.array(X_mmap),
        y=np.array(y_mmap),
        firma=np.array([firma_global])
    )
    del X_mmap, y_mmap
    os.remove(mmap_x_path)
    os.remove(mmap_y_path)

    comp = np.load(compendio_path, allow_pickle=False)
    print(f"💾 Compendium {compendio_path.name} saved — {comp['X'].shape[0]} total patches.")
    return comp["X"], comp["y"]


# ─────────────────────────────────────────────
# STEP 6: BALANCE CLASSES
# ─────────────────────────────────────────────
def balancear(X_healthy, y_healthy, X_tumor, y_tumor):
    print("\n⚖️  Balancing classes...")
    rng = np.random.default_rng(SEED)

    n_tumor          = len(X_tumor)
    n_healthy_target = n_tumor * RATIO      # ratio RATIO:1

    # Undersample healthy
    idx              = rng.choice(len(X_healthy), size=n_healthy_target, replace=False)
    X_healthy_sample = X_healthy[idx]
    y_healthy_sample = np.zeros(n_healthy_target, dtype=y_tumor.dtype)

    # Augment tumors: horizontal flip only (axis=2 → W axis)
    X_tumor_aug = np.flip(X_tumor, axis=2)
    X_tumor_all = np.concatenate([X_tumor, X_tumor_aug], axis=0)
    y_tumor_all = np.ones(len(X_tumor_all), dtype=y_tumor.dtype)

    # Combine and shuffle
    X_bal = np.concatenate([X_healthy_sample, X_tumor_all], axis=0)
    y_bal = np.concatenate([y_healthy_sample, y_tumor_all], axis=0)

    perm  = rng.permutation(len(X_bal))
    X_bal = X_bal[perm]
    y_bal = y_bal[perm]

    print(f"   Healthy (y=0) : {(y_bal == 0).sum()}")
    print(f"   Tumor   (y=1) : {(y_bal == 1).sum()}")
    print(f"   Ratio        : {(y_bal==0).sum() / (y_bal==1).sum():.2f}:1")

    return X_bal, y_bal


def samplear_sanos_directo(subsets, n_target):
    rng = np.random.default_rng(SEED)

    # Count patches per subset
    conteos = []
    for nombre, _ in subsets:
        stub_path = ruta_stub("sanos", nombre)
        stub = np.load(stub_path, allow_pickle=False)
        conteos.append((nombre, stub["X"].shape[0]))
        stub.close()

    total_sanos = sum(c for _, c in conteos)
    print(f"   Total healthy available : {total_sanos}")
    print(f"   Samples needed          : {n_target}")

    # Sample proportionally
    X_result, y_result = [], []
    for nombre, n_subset in conteos:
        n_tomar   = min(round(n_target * (n_subset / total_sanos)), n_subset)
        stub_path = ruta_stub("sanos", nombre)
        stub      = np.load(stub_path, allow_pickle=False)
        idx       = rng.choice(n_subset, size=n_tomar, replace=False)
        X_result.append(np.array(stub["X"][idx]))
        y_result.append(np.array(stub["y"][idx]))
        stub.close()
        print(f"   {nombre}: {n_tomar} of {n_subset} patches taken")

    X_all = np.concatenate(X_result, axis=0)
    y_all = np.concatenate(y_result, axis=0)
    perm  = rng.permutation(len(X_all))
    return X_all[perm], y_all[perm]

# ─────────────────────────────────────────────
# STEP 7: TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
def split(X_bal, y_bal):
    print("\n✂️  Splitting train/test (80/20 stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_bal, y_bal,
        test_size=0.2,
        stratify=y_bal,
        random_state=SEED,
    )
    print(f"   Train → X: {X_train.shape}  y: {y_train.shape}")
    print(f"   Test  → X: {X_test.shape}   y: {y_test.shape}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# STEP 8: SAVE SPLIT
# ─────────────────────────────────────────────
def guardar_split(X_train, X_test, y_train, y_test, suffix=""):
    salida = ruta_split(suffix)
    print(f"\n💾 Saving {salida}...")
    np.savez_compressed(
        salida,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
    size_mb = os.path.getsize(salida) / 1e6
    print(f"✅ Saved — {size_mb:.1f} MB")
    return salida


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="LUNA16 preprocessing pipeline")
    parser.add_argument(
        "--one_dir",
        action="store_true",
        help="Process only the first subset for a quick smoke test "
             "(writes *_onedir outputs so real caches are not overwritten).",
    )
    args = parser.parse_args()
    suffix = "_onedir" if args.one_dir else ""

    # Keep the emoji progress output working on non-UTF-8 consoles (e.g. Windows cp1252)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("=" * 55)
    print("  LUNA16 PREPROCESSING PIPELINE")
    print("=" * 55)

    # 0. Make sure the output folders exist
    IMG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Discover and unzip
    subsets = descubrir_subsets(one_dir=args.one_dir)

    # 2. Load CSVs
    df_anotaciones, df_sanos = cargar_csvs()

    # 3. Unified path index
    print("\n🗂️  Building path index...")
    diccionario_rutas = construir_indice(subsets)

    # 4. Extract tumors — compendium (there are few, they fit in RAM)
    X_tumor, y_tumor = construir_compendio(
        subsets, df_anotaciones, diccionario_rutas, clase=1, suffix=suffix
    )
    del df_anotaciones
    gc.collect()

    # 5. Ensure the per-subset healthy stubs exist
    #    (without loading everything into RAM, only generate the missing ones)
    print("\n🫁 Checking per-subset healthy stubs...")
    for nombre, ruta_subset in subsets:
        stub_path = ruta_stub("sanos", nombre)
        if not stub_path.exists():
            print(f"   ⚠️  {stub_path.name} does not exist, generating...")
            _cargar_o_extraer_subset(nombre, ruta_subset, df_sanos, diccionario_rutas, clase=0)
        else:
            print(f"   ✅ {stub_path.name} exists.")
    del df_sanos, diccionario_rutas
    gc.collect()

    # 6. Sample healthy directly from stubs (without loading everything)
    n_healthy_target = len(X_tumor) * RATIO
    print(f"\n🎯 Sampling {n_healthy_target} healthy from stubs...")
    X_healthy, y_healthy = samplear_sanos_directo(subsets, n_healthy_target)

    # 7. Balance
    X_bal, y_bal = balancear(X_healthy, y_healthy, X_tumor, y_tumor)
    del X_healthy, y_healthy, X_tumor, y_tumor
    gc.collect()

    # 8. Split
    X_train, X_test, y_train, y_test = split(X_bal, y_bal)
    del X_bal, y_bal
    gc.collect()

    # 9. Save
    salida = guardar_split(X_train, X_test, y_train, y_test, suffix=suffix)
    del X_train, X_test, y_train, y_test
    gc.collect()

    print("\n🎉 Pipeline complete. Load the split with:")
    print(f"   split   = np.load(r'{salida}')")
    print("   X_train = split['X_train']")
    print("   X_test  = split['X_test']")
    print("   y_train = split['y_train']")
    print("   y_test  = split['y_test']")


if __name__ == "__main__":
    main()
