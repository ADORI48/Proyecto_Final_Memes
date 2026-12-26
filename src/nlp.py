"""Extractor de embeddings textuales usando DistilBERT congelado."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from tqdm import tqdm

from .config import DEFAULT_TEXT_MODEL, TEXT_DIM


class TextFeatureExtractor:
    """Extrae vectores semánticos de 768 dimensiones con DistilBERT congelado.

    Nota sobre textos vacíos (fallos o ausencia de texto en OCR):
    En lugar de pasar cadenas vacías que pueden inyectar ruido semántico de tokens
    especiales (`[CLS]`, `[SEP]`), los textos vacíos o con solo espacios se mapean
    explícitamente a un vector de ceros `(768,)`.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        max_length: int = 128,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.output_dim = TEXT_DIM
        self._requested_device = device
        self._device = None
        self._tokenizer = None
        self._model = None

    def _load_model(self) -> None:
        """Carga el tokenizador y el modelo Transformer en modo evaluación congelado."""
        if self._model is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            if self._requested_device:
                self._device = torch.device(self._requested_device)
            else:
                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.to(self._device)
            self._model.eval()
            for param in self._model.parameters():
                param.requires_grad = False

    def _mean_pool(self, last_hidden_state, attention_mask):
        """Aplica mean pooling ponderado sobre los tokens no-padding."""
        import torch

        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def extract_single(self, text: Optional[str]) -> np.ndarray:
        """Extrae un embedding `(768,)` para un texto (vector cero si está vacío)."""
        cleaned = "" if text is None else str(text).strip()
        if not cleaned:
            return np.zeros((self.output_dim,), dtype=np.float32)
        return self.extract_batch([cleaned], batch_size=1, show_progress=False)[0]

    def extract_batch(
        self,
        texts: Sequence[Optional[str]],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Extrae embeddings `(N, 768)` en lotes preservando ceros para textos vacíos."""
        self._load_model()
        import torch

        n_samples = len(texts)
        embeddings = np.zeros((n_samples, self.output_dim), dtype=np.float32)

        non_empty_indices: List[int] = []
        non_empty_texts: List[str] = []
        for idx, text in enumerate(texts):
            cleaned = "" if text is None else str(text).strip()
            if cleaned:
                non_empty_indices.append(idx)
                non_empty_texts.append(cleaned)

        starts = range(0, len(non_empty_texts), batch_size)
        iterator = tqdm(starts, desc=f"Extrayendo embeddings ({self.model_name})", disable=not show_progress)
        with torch.no_grad():
            for start in iterator:
                end = min(start + batch_size, len(non_empty_texts))
                batch_texts = non_empty_texts[start:end]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                pooled = self._mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
                pooled_np = pooled.cpu().numpy().astype(np.float32)

                for offset, emb in enumerate(pooled_np):
                    embeddings[non_empty_indices[start + offset]] = emb

        return embeddings
