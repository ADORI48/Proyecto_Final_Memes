"""Utilidades de preparación, mapeo de etiquetas, auditoría y partición sin fuga."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from .config import CLASS_TO_IDX, RANDOM_SEED

# Conjuntos normalizados en minúsculas para mapear Memotion 7k a 3 clases excluyentes
# Se excluye `slight` de `Ofensivo` porque en Memotion 7k suele incluir memes irónicos/ambiguos.
_OFFENSIVE_VALUES = {"very_offensive", "hateful_offensive"}
_SARCASM_VALUES = {"general", "twisted_meaning", "very_twisted"}
_POSITIVE_VALUES = {"positive", "very_positive"}


def _normalize_str(value: object) -> str:
    """Convierte un valor de celda a texto limpio en minúsculas."""
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def map_memotion_label(row: pd.Series) -> Optional[str]:
    """Mapea una fila de Memotion 7k a una de las 3 clases excluyentes del proyecto.

    Regla determinista de prioridad (sin ruido de `slight` en Ofensivo):
    1. Si `offensive` ∈ {very_offensive, hateful_offensive} -> "Ofensivo"
    2. Si `sarcasm` ∈ {general, twisted_meaning, very_twisted} -> "Sarcastico"
    3. Si `offensive == "not_offensive"` y `overall_sentiment` ∈ {positive, very_positive} -> "Positivo"
    4. En otro caso (ambiguos/neutrales/negativos no ofensivos ni sarcásticos) -> None (se excluye).
    """
    offensive = _normalize_str(row.get("offensive"))
    sarcasm = _normalize_str(row.get("sarcasm"))
    sentiment = _normalize_str(row.get("overall_sentiment"))

    if offensive in _OFFENSIVE_VALUES:
        return "Ofensivo"
    if sarcasm in _SARCASM_VALUES:
        return "Sarcastico"
    if offensive == "not_offensive" and sentiment in _POSITIVE_VALUES:
        return "Positivo"
    return None


def _compute_md5(file_path: Path, chunk_size: int = 8192) -> str:
    """Calcula el hash MD5 de un archivo para detectar duplicados exactos."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def audit_images(
    df: pd.DataFrame,
    image_dir: str | Path,
    image_col: str = "image_name",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Audita integridad física y unicidad por hash MD5 de las imágenes del dataset.

    Verifica:
    - Existencia real del archivo en disco.
    - Decodificación completa en RGB mediante Pillow (detecta corruptas).
    - Eliminación de duplicados exactos por MD5.

    Returns:
        (clean_df, audit_report): DataFrame limpio con columnas `image_path` y `md5`,
        y diccionario con el conteo de descartes por causa.
    """
    image_dir = Path(image_dir)
    report = {
        "total_input": len(df),
        "missing_file": 0,
        "corrupt_image": 0,
        "duplicate_md5": 0,
        "valid_kept": 0,
    }

    seen_hashes = set()
    kept_indices = []
    resolved_paths = []
    md5_values = []

    for idx, row in df.iterrows():
        img_name = str(row[image_col]).strip()
        img_path = Path(img_name) if Path(img_name).is_absolute() else image_dir / img_name

        if not img_path.is_file():
            report["missing_file"] += 1
            continue

        try:
            with Image.open(img_path) as img:
                img.convert("RGB").load()
        except (UnidentifiedImageError, OSError, ValueError):
            report["corrupt_image"] += 1
            continue

        file_hash = _compute_md5(img_path)
        if file_hash in seen_hashes:
            report["duplicate_md5"] += 1
            continue

        seen_hashes.add(file_hash)
        kept_indices.append(idx)
        resolved_paths.append(str(img_path))
        md5_values.append(file_hash)

    clean_df = df.loc[kept_indices].copy().reset_index(drop=True)
    clean_df["image_path"] = resolved_paths
    clean_df["md5"] = md5_values
    report["valid_kept"] = len(clean_df)
    return clean_df, report


def create_stratified_splits(
    df: pd.DataFrame,
    label_col: str = "target",
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Divide el DataFrame de forma estratificada en train / val / test (70/15/15 por defecto).

    Incluye aserciones explícitas para verificar que no exista solapamiento de
    rutas ni hashes MD5 entre particiones (cero fuga de datos).
    """
    if abs((test_size + val_size) - 0.30) > 0.25 or (test_size + val_size) >= 1.0:
        raise ValueError("test_size + val_size debe ser menor que 1.0 y dejar datos para train.")

    result = df.copy().reset_index(drop=True)
    if label_col not in result.columns:
        raise KeyError(f"La columna objetivo '{label_col}' no existe en el DataFrame.")

    idx_all = result.index.to_numpy()
    y_all = result[label_col].to_numpy()

    idx_train_val, idx_test = train_test_split(
        idx_all,
        test_size=test_size,
        stratify=y_all,
        random_state=seed,
    )

    val_ratio_relative = val_size / (1.0 - test_size)
    idx_train, idx_val = train_test_split(
        idx_train_val,
        test_size=val_ratio_relative,
        stratify=result.loc[idx_train_val, label_col].to_numpy(),
        random_state=seed,
    )

    result["split"] = ""
    result.loc[idx_train, "split"] = "train"
    result.loc[idx_val, "split"] = "val"
    result.loc[idx_test, "split"] = "test"
    result["target_idx"] = result[label_col].map(CLASS_TO_IDX)

    if result["target_idx"].isna().any():
        unknown = result.loc[result["target_idx"].isna(), label_col].unique().tolist()
        raise ValueError(f"Se encontraron etiquetas desconocidas fuera de {list(CLASS_TO_IDX)}: {unknown}")

    result["target_idx"] = result["target_idx"].astype(int)

    # Aserciones anti-fuga entre particiones
    train_df = result[result["split"] == "train"]
    val_df = result[result["split"] == "val"]
    test_df = result[result["split"] == "test"]

    if "image_path" in result.columns:
        assert set(train_df["image_path"]).isdisjoint(val_df["image_path"]), "Fuga de rutas train-val"
        assert set(train_df["image_path"]).isdisjoint(test_df["image_path"]), "Fuga de rutas train-test"
        assert set(val_df["image_path"]).isdisjoint(test_df["image_path"]), "Fuga de rutas val-test"

    if "md5" in result.columns:
        assert set(train_df["md5"]).isdisjoint(val_df["md5"]), "Fuga MD5 train-val"
        assert set(train_df["md5"]).isdisjoint(test_df["md5"]), "Fuga MD5 train-test"
        assert set(val_df["md5"]).isdisjoint(test_df["md5"]), "Fuga MD5 val-test"

    return result
