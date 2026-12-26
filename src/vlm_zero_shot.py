"""Clasificación zero-shot con Gemma 4 VLM a través de la API de Google AI Studio."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from .config import CLASSES, DEFAULT_VLM_MODEL

ImageInput = Union[str, Path, Image.Image]

ZERO_SHOT_PROMPT = (
    "Eres un clasificador estricto de memes. Analiza tanto el texto visible en la imagen "
    "como el contexto visual. Debes elegir EXACTAMENTE UNA clase de esta lista:\n"
    "- Ofensivo: contiene insultos, odio, acoso, desprecio o contenido hiriente.\n"
    "- Sarcastico: usa ironía, doble sentido, burla sutil o contraste entre texto e imagen.\n"
    "- Positivo: transmite humor sano, apoyo, optimismo o emoción positiva sin agresión ni sarcasmo.\n\n"
    "Responde ÚNICAMENTE con un objeto JSON válido con este formato exacto, sin texto adicional "
    "ni bloques de código markdown:\n"
    '{"clase": "Ofensivo|Sarcastico|Positivo", "confianza": 0.00}'
)

_CANONICAL_MAP = {
    "ofensivo": "Ofensivo",
    "offensive": "Ofensivo",
    "sarcastico": "Sarcastico",
    "sarcástico": "Sarcastico",
    "sarcastic": "Sarcastico",
    "positivo": "Positivo",
    "positive": "Positivo",
}


def parse_vlm_response(raw_text: str) -> Dict[str, object]:
    """Parsea la respuesta de Gemma 4 priorizando JSON y usando regex como respaldo.

    Returns:
        Diccionario con `label` (str|None), `confidence` (float|None) y `valid_format` (bool).
    """
    cleaned = (raw_text or "").strip()
    # Remover cercas markdown ```json ... ``` si el modelo las incluye
    cleaned_no_fence = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    # 1. Intento principal: JSON estricto
    try:
        data = json.loads(cleaned_no_fence)
        if isinstance(data, dict):
            raw_label = str(data.get("clase", "")).strip().lower()
            label = _CANONICAL_MAP.get(raw_label)
            conf = data.get("confianza")
            confidence = float(conf) if conf is not None else None
            if confidence is not None:
                confidence = max(0.0, min(1.0, confidence))
            if label in CLASSES:
                return {"label": label, "confidence": confidence, "valid_format": True}
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # 2. Respaldo regex sobre texto libre (registra valid_format=False para auditar cumplimiento)
    match = re.search(
        r"\b(ofensivo|sarc[aá]stico|positivo|offensive|sarcastic|positive)\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if match:
        canonical = _CANONICAL_MAP.get(match.group(1).lower())
        return {"label": canonical, "confidence": None, "valid_format": False}

    return {"label": None, "confidence": None, "valid_format": False}


class GemmaZeroShotClassifier:
    """Ejecuta inferencia multimodal zero-shot con Gemma 4 vía `google-genai`."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_VLM_MODEL,
        prompt: str = ZERO_SHOT_PROMPT,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Falta GEMINI_API_KEY. Pásala al constructor o configúrala en tus variables de entorno."
            )
        self.model_name = model_name
        self.prompt = prompt
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @staticmethod
    def _load_pil(image_input: ImageInput) -> Image.Image:
        if isinstance(image_input, Image.Image):
            return ImageOps.exif_transpose(image_input).convert("RGB")
        with Image.open(image_input) as img:
            return ImageOps.exif_transpose(img).convert("RGB")

    def predict_one(
        self,
        image_input: ImageInput,
        max_retries: int = 4,
        base_backoff_s: float = 2.0,
    ) -> Dict[str, object]:
        """Clasifica un solo meme en modo zero-shot con reintentos ante límites 429."""
        client = self._get_client()
        pil_img = self._load_pil(image_input)

        last_error = ""
        for attempt in range(max_retries):
            start_t = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[pil_img, self.prompt],
                )
                latency_s = time.perf_counter() - start_t
                raw_text = (getattr(response, "text", "") or "").strip()
                parsed = parse_vlm_response(raw_text)
                return {
                    "label": parsed["label"],
                    "confidence": parsed["confidence"],
                    "raw_response": raw_text,
                    "valid_format": parsed["valid_format"],
                    "latency_s": latency_s,
                    "error": None,
                }
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                err_lower = last_error.lower()
                if ("404" in err_lower) or ("not_found" in err_lower):
                    break
                is_rate_limit = ("429" in err_lower) or ("quota" in err_lower) or ("resource_exhausted" in err_lower)
                if is_rate_limit and attempt < max_retries - 1:
                    time.sleep(base_backoff_s * (2 ** attempt))
                    continue
                if attempt < max_retries - 1:
                    time.sleep(base_backoff_s)
                    continue

        return {
            "label": None,
            "confidence": None,
            "raw_response": "",
            "valid_format": False,
            "latency_s": 0.0,
            "error": last_error,
        }

    def evaluate_dataset(
        self,
        image_paths: Sequence[Union[str, Path]],
        delay_s: float = 1.0,
        checkpoint_path: Optional[Union[str, Path]] = None,
        checkpoint_every: int = 20,
        show_progress: bool = True,
    ) -> pd.DataFrame:
        """Evalúa una lista de imágenes en modo zero-shot con checkpointing reanudable."""
        done_records: List[Dict[str, object]] = []
        done_paths = set()

        ckpt_file = Path(checkpoint_path) if checkpoint_path else None
        if ckpt_file and ckpt_file.is_file():
            existing = pd.read_csv(ckpt_file)
            done_records = existing.to_dict(orient="records")
            done_paths = set(existing["image_path"].astype(str).tolist())

        pending = [str(p) for p in image_paths if str(p) not in done_paths]
        iterator = tqdm(pending, desc=f"Inferencia Zero-Shot ({self.model_name})", disable=not show_progress)

        for idx, path in enumerate(iterator, start=1):
            pred = self.predict_one(path)
            done_records.append(
                {
                    "image_path": path,
                    "vlm_label": pred["label"],
                    "vlm_confidence": pred["confidence"],
                    "vlm_valid_format": pred["valid_format"],
                    "vlm_latency_s": pred["latency_s"],
                    "vlm_raw_response": pred["raw_response"],
                    "vlm_error": pred["error"],
                }
            )
            if ckpt_file and (idx % checkpoint_every == 0 or idx == len(pending)):
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(done_records).to_csv(ckpt_file, index=False)

            if delay_s > 0 and idx < len(pending):
                time.sleep(delay_s)

        result_df = pd.DataFrame(done_records)
        # Reordenar exactamente según `image_paths`
        order_map = {str(p): i for i, p in enumerate(image_paths)}
        result_df["_order"] = result_df["image_path"].map(order_map)
        result_df = result_df.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
        return result_df
