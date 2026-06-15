"""
preparar_dataset.py
===================
Pipeline completo de preprocesamiento para clasificación de nódulos pulmonares LUNA16.

Pasos:
  1. Descomprimir todos los subsetN.zip disponibles (para cuando no se encuentre subsetN+1)
  2. Cargar CSVs de anotaciones y candidatos
  3. Construir diccionario de rutas unificado de todos los subsets
  4. Extraer patches de tumores reales  (paralelo, 8 workers)
  5. Extraer patches de pulmones sanos  (paralelo, 8 workers)
  6. Balancear clases: undersampling sanos + augmentation tumores (ratio 2:1)
  7. Split train/test estratificado 80/20
  8. Guardar dataset_split.npz en disco

Stubs por subset:
  stub_tumores_subset0.npz, stub_tumores_subset1.npz, ...
  stub_sanos_subset0.npz,   stub_sanos_subset1.npz,   ...

Los stubs se acumulan en un compendio global:
  compendio_tumores.npz
  compendio_sanos.npz

Uso:
  python preparar_dataset.py

Salida:
  dataset_split.npz  →  keys: X_train, X_test, y_train, y_test
"""

import os
import hashlib
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────
RUTA_DATA           = "data/"
CSV_ANOTACIONES     = "data/annotations.csv"
CSV_CANDIDATOS      = "data/candidates.csv"
COMPENDIO_SANOS     = "compendio_sanos.npz"
COMPENDIO_TUMORES   = "compendio_tumores.npz"
SALIDA_SPLIT        = "dataset_split.npz"

TAMANO_PATCH        = 224
HU_MIN, HU_MAX      = -1000, 400
SEED                = 42
N_WORKERS           = 8     # punto dulce empírico para I/O paralelo
RATIO               = 8


# ─────────────────────────────────────────────
# PASO 1: DESCUBRIR Y DESCOMPRIMIR SUBSETS
# Itera subset0, subset1, ... hasta que no
# encuentre subsetN+1.zip ni la carpeta
# ─────────────────────────────────────────────
def descubrir_subsets():
    """
    Devuelve lista de rutas de carpetas descomprimidas, ej:
      ["data/subset0/subset0/", "data/subset1/subset1/"]
    Detiene la búsqueda al primer índice sin zip ni carpeta.
    """
    subsets = []
    i = 0
    while True:
        nombre      = f"subset{i}"
        ruta_zip    = os.path.join(RUTA_DATA, f"{nombre}.zip")
        ruta_dest   = os.path.join(RUTA_DATA, nombre)
        ruta_subset = os.path.join(ruta_dest, nombre)   # estructura interna LUNA16

        carpeta_existe = os.path.exists(ruta_subset)
        zip_existe     = os.path.exists(ruta_zip)

        if not carpeta_existe and not zip_existe:
            # No hay ni carpeta ni zip → fin de los subsets disponibles
            break

        if not carpeta_existe and zip_existe:
            print(f"📦 Descomprimiendo {nombre}.zip...")
            with zipfile.ZipFile(ruta_zip, "r") as zf:
                zf.extractall(ruta_dest)
            print(f"   ✅ {nombre} descomprimido.")

        subsets.append((nombre, ruta_subset))
        i += 1

    if not subsets:
        raise FileNotFoundError(
            f"No se encontró ningún subset en '{RUTA_DATA}'. "
            "Asegúrate de tener al menos subset0.zip o data/subset0/subset0/"
        )

    print(f"\n📂 Subsets disponibles: {[s[0] for s in subsets]}")
    return subsets


# ─────────────────────────────────────────────
# PASO 2: CARGAR CSVs
# ─────────────────────────────────────────────
def cargar_csvs():
    df_anotaciones = pd.read_csv(CSV_ANOTACIONES)
    df_candidatos  = pd.read_csv(CSV_CANDIDATOS)
    df_sanos       = df_candidatos[df_candidatos["class"] == 0]

    print(f"🔬 Tumores en annotations.csv : {len(df_anotaciones)}")
    print(f"🫁 Candidatos sanos           : {len(df_sanos)}")
    return df_anotaciones, df_sanos


# ─────────────────────────────────────────────
# PASO 3: CONSTRUIR DICCIONARIO DE RUTAS
# Un único dict {seriesuid: ruta_mhd} con todos
# los archivos de todos los subsets
# ─────────────────────────────────────────────
def construir_indice(subsets):
    diccionario_rutas = {}
    for nombre, ruta_subset in subsets:
        archivos = sorted([f for f in os.listdir(ruta_subset) if f.endswith(".mhd")])
        for f in archivos:
            uid = os.path.splitext(f)[0]
            diccionario_rutas[uid] = os.path.join(ruta_subset, f)
        print(f"   {nombre}: {len(archivos)} archivos .mhd")

    print(f"   Total UIDs indexados: {len(diccionario_rutas)}")
    return diccionario_rutas


# ─────────────────────────────────────────────
# NÚCLEO: EXTRAER UN PATCH
# ─────────────────────────────────────────────
def extraer_patch(ruta_mhd, coordX, coordY, coordZ):
    """Extrae un patch TAMANO_PATCH×TAMANO_PATCH centrado en las coords físicas."""
    itk_img    = sitk.ReadImage(ruta_mhd)
    volumen_hu = sitk.GetArrayFromImage(itk_img)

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
# WORKERS GENÉRICOS (usados por tumores y sanos)
# ─────────────────────────────────────────────
def _worker(fila, diccionario_rutas, clase):
    suid = fila["seriesuid"]
    if suid not in diccionario_rutas:
        return None
    patch = extraer_patch(
        diccionario_rutas[suid],
        fila["coordX"], fila["coordY"], fila["coordZ"]
    )
    if patch is None:
        return None
    return (patch, clase)


def _extraer_paralelo(filas, diccionario_rutas, clase, desc):
    """Extrae patches en paralelo y devuelve (X_arr, y_arr)."""
    resultados = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        futuros = {
            executor.submit(_worker, fila, diccionario_rutas, clase): fila
            for fila in filas
        }
        for futuro in tqdm(as_completed(futuros), total=len(filas), desc=desc):
            res = futuro.result()
            if res is not None:
                resultados.append(res)

    X_arr = np.array([r[0] for r in resultados], dtype=np.int16)
    y_arr = np.array([r[1] for r in resultados], dtype=np.int8)
    return X_arr, y_arr


# ─────────────────────────────────────────────
# PASO 4 & 5: EXTRACCIÓN POR SUBSET CON STUBS
# Cada subset tiene su propio stub. Al final
# se consolida todo en un compendio global.
# ─────────────────────────────────────────────
def _firma_subset(nombre_subset, df, diccionario_rutas_subset):
    claves = sorted(diccionario_rutas_subset.keys())
    return hashlib.md5(
        f"{nombre_subset}_{claves}_{len(df)}_{TAMANO_PATCH}".encode()
    ).hexdigest()


def _cargar_o_extraer_subset(nombre, ruta_subset, df, diccionario_rutas, clase):
    """
    Carga el stub del subset si es válido; si no, lo extrae y guarda.
    clase=1 → tumores, clase=0 → sanos
    """
    tipo       = "tumores" if clase == 1 else "sanos"
    stub_path  = f"stub_{tipo}_{nombre}.npz"

    # Filtrar el diccionario de rutas solo a los UIDs de este subset
    archivos   = sorted([f for f in os.listdir(ruta_subset) if f.endswith(".mhd")])
    uids_subset = {os.path.splitext(f)[0] for f in archivos}
    dict_subset = {uid: diccionario_rutas[uid] for uid in uids_subset if uid in diccionario_rutas}

    # Solo las filas cuyo seriesuid pertenece a este subset
    df_subset  = df[df["seriesuid"].isin(uids_subset)]

    if df_subset.empty:
        print(f"   ⚠️  {nombre}: sin filas de clase {clase} en este subset, se omite.")
        return np.empty((0, TAMANO_PATCH, TAMANO_PATCH), dtype=np.int16), \
               np.empty((0,), dtype=np.int8)

    firma = _firma_subset(nombre, df_subset, dict_subset)

    if os.path.exists(stub_path):
        stub = np.load(stub_path, allow_pickle=False)
        if str(stub["firma"][0]) == firma:
            print(f"   ✅ Stub {stub_path} cargado — {stub['X'].shape[0]} patches.")
            return stub["X"], stub["y"]
        print(f"   ⚠️  Stub {stub_path} desactualizado, reprocesando...")
        stub.close()
        os.remove(stub_path)

    filas = [fila for _, fila in df_subset.iterrows()]
    X_arr, y_arr = _extraer_paralelo(filas, dict_subset, clase, desc=f"{nombre} clase {clase}")

    np.savez_compressed(stub_path, X=X_arr, y=y_arr, firma=np.array([firma]))
    descartados = len(filas) - len(X_arr)
    print(f"   💾 {stub_path} guardado — {len(X_arr)} patches, {descartados} descartados.")
    return X_arr, y_arr


def _firma_compendio(subsets, df):
    nombres = [s[0] for s in subsets]
    return hashlib.md5(
        f"compendio_{nombres}_{len(df)}_{TAMANO_PATCH}".encode()
    ).hexdigest()


def construir_compendio(subsets, df, diccionario_rutas, clase):
    tipo           = "tumores" if clase == 1 else "sanos"
    compendio_path = COMPENDIO_TUMORES if clase == 1 else COMPENDIO_SANOS
    firma_global   = _firma_compendio(subsets, df)

    if os.path.exists(compendio_path):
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
            print(f"✅ Compendio {compendio_path} vigente — {n_patches} patches totales.")
            # Retornar como memmap para no cargar todo en RAM
            comp = np.load(compendio_path, allow_pickle=False)
            return comp["X"], comp["y"]

        print(f"⚠️  Compendio {compendio_path} desactualizado, reconstruyendo...")
        os.remove(compendio_path)

    print(f"\n{'🔬' if clase==1 else '🫁'} Construyendo compendio {tipo} ({len(subsets)} subsets, {N_WORKERS} workers)...")

    # ── Paso 1: contar el total de patches sin cargar nada ──
    n_total = 0
    stubs_validos = []
    for nombre, ruta_subset in subsets:
        X_sub, y_sub = _cargar_o_extraer_subset(nombre, ruta_subset, df, diccionario_rutas, clase)
        n_total += len(X_sub)
        stubs_validos.append((nombre, X_sub, y_sub))

    print(f"   Total patches a escribir: {n_total}")

    # ── Paso 2: escribir chunk a chunk con memmap ──
    # Usar archivo temporal para X e y, luego empaquetar en npz
    mmap_x_path = compendio_path + ".x.tmp"
    mmap_y_path = compendio_path + ".y.tmp"

    X_mmap = np.memmap(mmap_x_path, dtype=np.int16, mode="w+", shape=(n_total, TAMANO_PATCH, TAMANO_PATCH))
    y_mmap = np.memmap(mmap_y_path, dtype=np.int8,  mode="w+", shape=(n_total,))

    offset = 0
    for nombre, X_sub, y_sub in stubs_validos:
        n = len(X_sub)
        X_mmap[offset:offset + n] = X_sub
        y_mmap[offset:offset + n] = y_sub
        offset += n
        print(f"   ✍️  {nombre}: {n} patches escritos (total acumulado: {offset})")
        del X_sub, y_sub

    # Flush a disco
    X_mmap.flush()
    y_mmap.flush()

    # ── Paso 3: empaquetar en npz y limpiar temporales ──
    print(f"   📦 Empaquetando compendio en {compendio_path}...")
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
    print(f"💾 Compendio {compendio_path} guardado — {comp['X'].shape[0]} patches totales.")
    return comp["X"], comp["y"]


# ─────────────────────────────────────────────
# PASO 6: BALANCEAR CLASES
# ─────────────────────────────────────────────
def balancear(X_healthy, y_healthy, X_tumor, y_tumor):
    print("\n⚖️  Balanceando clases...")
    rng = np.random.default_rng(SEED)

    n_tumor          = len(X_tumor)
    n_healthy_target = n_tumor * RATIO      # ratio 2:1

    # Undersampling sanos
    idx              = rng.choice(len(X_healthy), size=n_healthy_target, replace=False)
    X_healthy_sample = X_healthy[idx]
    y_healthy_sample = np.zeros(n_healthy_target, dtype=y_tumor.dtype)

    # Augmentation tumores: solo volteo horizontal (axis=2 → eje W)
    X_tumor_aug = np.flip(X_tumor, axis=2)
    X_tumor_all = np.concatenate([X_tumor, X_tumor_aug], axis=0)
    y_tumor_all = np.ones(len(X_tumor_all), dtype=y_tumor.dtype)

    # Combinar y mezclar
    X_bal = np.concatenate([X_healthy_sample, X_tumor_all], axis=0)
    y_bal = np.concatenate([y_healthy_sample, y_tumor_all], axis=0)

    perm  = rng.permutation(len(X_bal))
    X_bal = X_bal[perm]
    y_bal = y_bal[perm]

    print(f"   Sanos  (y=0) : {(y_bal == 0).sum()}")
    print(f"   Tumor  (y=1) : {(y_bal == 1).sum()}")
    print(f"   Ratio        : {(y_bal==0).sum() / (y_bal==1).sum():.2f}:1")

    return X_bal, y_bal


def samplear_sanos_directo(subsets, n_target):
    rng = np.random.default_rng(SEED)

    # Contar patches por subset
    conteos = []
    for nombre, _ in subsets:
        stub_path = f"stub_sanos_{nombre}.npz"
        stub = np.load(stub_path, allow_pickle=False)
        conteos.append((nombre, stub["X"].shape[0]))
        stub.close()

    total_sanos = sum(c for _, c in conteos)
    print(f"   Total sanos disponibles : {total_sanos}")
    print(f"   Muestras necesarias     : {n_target}")

    # Samplear proporcionalmente
    X_result, y_result = [], []
    for nombre, n_subset in conteos:
        n_tomar   = min(round(n_target * (n_subset / total_sanos)), n_subset)
        stub_path = f"stub_sanos_{nombre}.npz"
        stub      = np.load(stub_path, allow_pickle=False)
        idx       = rng.choice(n_subset, size=n_tomar, replace=False)
        X_result.append(np.array(stub["X"][idx]))
        y_result.append(np.array(stub["y"][idx]))
        stub.close()
        print(f"   {nombre}: {n_tomar} de {n_subset} patches tomados")

    X_all = np.concatenate(X_result, axis=0)
    y_all = np.concatenate(y_result, axis=0)
    perm  = rng.permutation(len(X_all))
    return X_all[perm], y_all[perm]

# ─────────────────────────────────────────────
# PASO 7: SPLIT TRAIN / TEST
# ─────────────────────────────────────────────
def split(X_bal, y_bal):
    print("\n✂️  Separando train/test (80/20 estratificado)...")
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
# PASO 8: GUARDAR SPLIT
# ─────────────────────────────────────────────
def guardar_split(X_train, X_test, y_train, y_test):
    print(f"\n💾 Guardando {SALIDA_SPLIT}...")
    np.savez_compressed(
        SALIDA_SPLIT,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
    size_mb = os.path.getsize(SALIDA_SPLIT) / 1e6
    print(f"✅ Guardado — {size_mb:.1f} MB")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  PIPELINE PREPROCESAMIENTO LUNA16")
    print("=" * 55)

    # 1. Descubrir y descomprimir
    subsets = descubrir_subsets()

    # 2. Cargar CSVs
    df_anotaciones, df_sanos = cargar_csvs()

    # 3. Índice unificado de rutas
    print("\n🗂️  Construyendo índice de rutas...")
    diccionario_rutas = construir_indice(subsets)

    # 4. Extraer tumores — compendio (son pocos, caben en RAM)
    X_tumor, y_tumor = construir_compendio(
        subsets, df_anotaciones, diccionario_rutas, clase=1
    )
    del df_anotaciones

    # 5. Garantizar que existan los stubs de sanos por subset
    #    (sin cargar todo en RAM, solo genera los que faltan)
    print("\n🫁 Verificando stubs de sanos por subset...")
    for nombre, ruta_subset in subsets:
        stub_path = f"stub_sanos_{nombre}.npz"
        if not os.path.exists(stub_path):
            print(f"   ⚠️  {stub_path} no existe, generando...")
            _cargar_o_extraer_subset(nombre, ruta_subset, df_sanos, diccionario_rutas, clase=0)
        else:
            print(f"   ✅ {stub_path} existe.")
    del df_sanos, diccionario_rutas

    # 6. Samplear sanos directo desde stubs (sin cargar todo)
    n_healthy_target = len(X_tumor) * RATIO
    print(f"\n🎯 Sampleando {n_healthy_target} sanos desde stubs...")
    X_healthy, y_healthy = samplear_sanos_directo(subsets, n_healthy_target)

    # 7. Balancear
    X_bal, y_bal = balancear(X_healthy, y_healthy, X_tumor, y_tumor)
    del X_healthy, y_healthy, X_tumor, y_tumor

    # 8. Split
    X_train, X_test, y_train, y_test = split(X_bal, y_bal)
    del X_bal, y_bal

    # 9. Guardar
    guardar_split(X_train, X_test, y_train, y_test)
    del X_train, X_test, y_train, y_test

    print("\n🎉 Pipeline completado. Carga el split con:")
    print("   split   = np.load('dataset_split.npz')")
    print("   X_train = split['X_train']")
    print("   X_test  = split['X_test']")
    print("   y_train = split['y_train']")
    print("   y_test  = split['y_test']")


if __name__ == "__main__":
    main()
