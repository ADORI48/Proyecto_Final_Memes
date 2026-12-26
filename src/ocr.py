"""Módulo de OCR robusto para extraer texto incrustado en memes con EasyOCR."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from .config import DEFAULT_OCR_LANGUAGES

ImageInput = Union[str, Path, Image.Image]


class MemeOCR:
    """Wrapper perezoso (lazy) alrededor de EasyOCR tolerante a cadenas vacías y fallos.

    Attributes:
        languages: Códigos de idioma para EasyOCR (por defecto `['en', 'es']`).
        use_gpu: Indica si se debe habilitar aceleración GPU en PyTorch.
    """

    def __init__(
        self,
        languages: Optional[Sequence[str]] = None,
        use_gpu: bool = True,
    ) -> None:
        self.languages = list(languages or DEFAULT_OCR_LANGUAGES)
        self.use_gpu = use_gpu
        self._reader = None

    def _get_reader(self):
        """Inicializa el lector EasyOCR solo la primera vez que se necesita."""
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(self.languages, gpu=self.use_gpu, verbose=False)
        return self._reader

    @staticmethod
    def _to_rgb_array(image_input: ImageInput) -> np.ndarray:
        """Convierte una ruta o objeto PIL en un arreglo NumPy RGB respetando EXIF."""
        if isinstance(image_input, Image.Image):
            img = ImageOps.exif_transpose(image_input).convert("RGB")
        else:
            with Image.open(image_input) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
        return np.array(img)

    def extract_text(self, image_input: ImageInput) -> Dict[str, object]:
        """Extrae el texto incrustado en una imagen de meme sin detener la ejecución.

        Returns:
            Diccionario con claves:
            - `text` (str): Texto detectado concatenado y limpio (o `""` si no hay texto).
            - `has_text` (bool): `True` si se detectó al menos un fragmento no vacío.
            - `error` (Optional[str]): Mensaje de error en caso de excepción controlada.
        """
        try:
            reader = self._get_reader()
            img_array = self._to_rgb_array(image_input)
            segments = reader.readtext(img_array, detail=0, paragraph=True)
            cleaned = " ".join(str(seg).strip() for seg in segments if str(seg).strip())
            cleaned = " ".join(cleaned.split())
            return {
                "text": cleaned,
                "has_text": bool(cleaned),
                "error": None,
            }
        except Exception as exc:
            return {
                "text": "",
                "has_text": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def extract_batch(
        self,
        image_paths: Sequence[Union[str, Path]],
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """Ejecuta OCR sobre un lote de imágenes y reporta estadísticas de textos vacíos."""
        records: List[Dict[str, object]] = []
        iterator = tqdm(image_paths, desc="Extrayendo texto (OCR)", disable=not show_progress)
        for path in iterator:
            res = self.extract_text(path)
            records.append(
                {
                    "image_path": str(path),
                    "ocr_text": res["text"],
                    "ocr_has_text": res["has_text"],
                    "ocr_error": res["error"],
                }
            )
        return pd.DataFrame(records)
