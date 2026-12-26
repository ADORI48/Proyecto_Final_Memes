"""Extractor visual basado en ResNet50 preentrenada sin capa de clasificación."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from .config import IMAGE_SIZE, VISION_DIM

ImageInput = Union[str, Path, Image.Image]


class VisionFeatureExtractor:
    """Extrae embeddings visuales de 2048 dimensiones usando ResNet50 congelada.

    Carga `ResNet50(include_top=False, weights="imagenet", pooling="avg")` con
    todos sus pesos congelados (`trainable = False`) para actuar únicamente como
    extractor fijo de características.
    """

    def __init__(self, image_size: tuple[int, int] = IMAGE_SIZE) -> None:
        self.image_size = image_size
        self.output_dim = VISION_DIM
        self._model = None
        self._preprocess_fn = None

    def _load_model(self) -> None:
        """Inicializa ResNet50 bajo demanda para evitar cargas lentas al importar."""
        if self._model is None:
            import tensorflow as tf
            from tensorflow.keras.applications import ResNet50
            from tensorflow.keras.applications.resnet50 import preprocess_input

            base = ResNet50(
                include_top=False,
                weights="imagenet",
                pooling="avg",
                input_shape=(self.image_size[0], self.image_size[1], 3),
            )
            base.trainable = False
            # Confirmación explícita de congelamiento de pesos
            for layer in base.layers:
                layer.trainable = False

            self._model = base
            self._preprocess_fn = preprocess_input

    def _load_and_resize(self, image_input: ImageInput) -> np.ndarray:
        """Carga una imagen RGB corregida por EXIF y la redimensiona a `IMAGE_SIZE`."""
        if isinstance(image_input, Image.Image):
            img = ImageOps.exif_transpose(image_input).convert("RGB")
        else:
            with Image.open(image_input) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
        img = img.resize(self.image_size, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32)

    def extract_single(self, image_input: ImageInput) -> np.ndarray:
        """Extrae un vector visual de forma `(2048,)` para una sola imagen."""
        self._load_model()
        arr = self._load_and_resize(image_input)
        batch = np.expand_dims(arr, axis=0)
        batch = self._preprocess_fn(batch)
        features = self._model.predict(batch, verbose=0)
        return features[0].astype(np.float32)

    def extract_batch(
        self,
        image_paths: Sequence[Union[str, Path]],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Extrae embeddings visuales `(N, 2048)` en lotes para máxima eficiencia."""
        self._load_model()
        n_samples = len(image_paths)
        all_features = np.zeros((n_samples, self.output_dim), dtype=np.float32)

        starts = range(0, n_samples, batch_size)
        iterator = tqdm(starts, desc="Extrayendo embeddings (ResNet50)", disable=not show_progress)
        for start in iterator:
            end = min(start + batch_size, n_samples)
            imgs = []
            for path in image_paths[start:end]:
                try:
                    imgs.append(self._load_and_resize(path))
                except Exception:
                    # Respaldo controlado en caso de archivo corrupto inesperado
                    imgs.append(np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.float32))
            batch = np.stack(imgs, axis=0)
            batch = self._preprocess_fn(batch)
            preds = self._model.predict(batch, verbose=0)
            all_features[start:end] = preds.astype(np.float32)

        return all_features
