"""Interfaz web cliente en Streamlit: Duelo de Arquitecturas para Memes."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

# Asegurar que `src/` esté en el path cuando Streamlit ejecuta `app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    AVAILABLE_VLM_MODELS,
    CLASSES,
    COMPARISON_CSV_PATH,
    DEFAULT_VLM_MODEL,
    FIGURES_DIR,
    METRICS_SUMMARY_PATH,
    MLP_MODEL_PATH,
    PREPROCESSOR_PATH,
)
from src.vlm_zero_shot import GemmaZeroShotClassifier  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="Analizador Multimodal de Memes",
    page_icon="🎭",
    layout="wide",
)


def _get_secret_api_key() -> str:
    """Lee GEMINI_API_KEY desde st.secrets o variables de entorno."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"])
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


def _get_default_vlm_model() -> str:
    try:
        if "VLM_MODEL" in st.secrets:
            return str(st.secrets["VLM_MODEL"])
    except Exception:
        pass
    return os.getenv("VLM_MODEL", DEFAULT_VLM_MODEL)


@st.cache_resource(show_spinner="Cargando modelo MLP multimodal y extractores...")
def load_mlp_pipeline():
    """Carga los artefactos entrenados y los extractores congelados para inferencia en vivo."""
    import tensorflow as tf
    from src.fusion_mlp import MultimodalPreprocessor
    from src.nlp import TextFeatureExtractor
    from src.ocr import MemeOCR
    from src.vision import VisionFeatureExtractor

    mlp_model = tf.keras.models.load_model(MLP_MODEL_PATH)
    preprocessor = MultimodalPreprocessor.load(PREPROCESSOR_PATH)
    ocr_engine = MemeOCR(use_gpu=False)
    vision_extractor = VisionFeatureExtractor()
    text_extractor = TextFeatureExtractor(device="cpu")
    return mlp_model, preprocessor, ocr_engine, vision_extractor, text_extractor


def predict_mlp_live(pil_image: Image.Image):
    """Ejecuta OCR + ResNet50 + DistilBERT + MLP sobre un meme subido por el usuario."""
    mlp_model, preprocessor, ocr_engine, vision_extractor, text_extractor = load_mlp_pipeline()

    start_total = time.perf_counter()

    t0 = time.perf_counter()
    ocr_res = ocr_engine.extract_text(pil_image)
    t_ocr = time.perf_counter() - t0

    t0 = time.perf_counter()
    v_emb = vision_extractor.extract_single(pil_image)
    t_vision = time.perf_counter() - t0

    t0 = time.perf_counter()
    t_emb = text_extractor.extract_single(ocr_res["text"])
    t_nlp = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_fused = preprocessor.transform(v_emb.reshape(1, -1), t_emb.reshape(1, -1))
    probs = mlp_model.predict(x_fused, verbose=0)[0]
    t_mlp = time.perf_counter() - t0

    total_latency = time.perf_counter() - start_total
    pred_idx = int(np.argmax(probs))

    return {
        "label": CLASSES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASSES, probs)},
        "ocr_text": ocr_res["text"],
        "ocr_has_text": ocr_res["has_text"],
        "ocr_error": ocr_res["error"],
        "latency_s": total_latency,
        "breakdown_s": {
            "OCR": t_ocr,
            "ResNet50": t_vision,
            "DistilBERT": t_nlp,
            "MLP": t_mlp,
        },
    }


def render_sidebar():
    st.sidebar.title("Configuración")
    st.sidebar.markdown("### Modelo VLM (Zero-Shot)")

    default_key = _get_secret_api_key()
    api_key_input = st.sidebar.text_input(
        "GEMINI_API_KEY (opcional si ya está en secrets/.env)",
        value="",
        type="password",
        help="Obtén una clave gratuita en Google AI Studio: https://aistudio.google.com/apikey",
    )
    active_api_key = api_key_input.strip() or default_key

    default_model = _get_default_vlm_model()
    default_idx = AVAILABLE_VLM_MODELS.index(default_model) if default_model in AVAILABLE_VLM_MODELS else 0
    selected_model = st.sidebar.selectbox(
        "Variante de VLM (Gemini / Gemma 4)",
        options=AVAILABLE_VLM_MODELS,
        index=default_idx,
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Estado de Artefactos")
    mlp_ready = MLP_MODEL_PATH.is_file() and PREPROCESSOR_PATH.is_file()
    metrics_ready = METRICS_SUMMARY_PATH.is_file()

    st.sidebar.write(f"MLP entrenado (`.keras`): {'✅ Listo' if mlp_ready else '⏳ Pendiente (exportar de Colab)'}")
    st.sidebar.write(f"Preprocesador (`.joblib`): {'✅ Listo' if PREPROCESSOR_PATH.is_file() else '⏳ Pendiente'}")
    st.sidebar.write(f"Métricas del duelo (`.json`): {'✅ Listo' if metrics_ready else '⏳ Pendiente'}")
    st.sidebar.write(f"API Key VLM (Google AI Studio): {'✅ Configurada' if active_api_key else '⚠️ No configurada'}")

    return active_api_key, selected_model, mlp_ready, metrics_ready


def render_live_duel_tab(api_key: str, vlm_model: str, mlp_ready: bool):
    st.header("Duelo en Vivo: MLP Multimodal vs. Gemini 3.5 Flash-Lite (VLM Zero-Shot)")
    st.write(
        "Sube un meme para comparar en tiempo real las dos arquitecturas: la red neuronal "
        "modular clásica (`EasyOCR + ResNet50 + DistilBERT + MLP`) frente al modelo fundacional "
        "multimodal `Gemini 3.5 Flash-Lite` (o `Gemma 4`) operando sin entrenamiento previo."
    )

    uploaded = st.file_uploader(
        "Sube la imagen de un meme (JPG, JPEG, PNG o WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if not uploaded:
        st.info("Selecciona una imagen de meme para habilitar el duelo.")
        return

    pil_img = Image.open(uploaded).convert("RGB")
    col_img, col_ctrl = st.columns([1, 1.3])
    with col_img:
        st.image(pil_img, caption="Meme cargado", use_container_width=True)
    with col_ctrl:
        st.markdown("#### Opciones de Ejecución")
        run_mlp = st.checkbox("Ejecutar MLP Multimodal (local)", value=mlp_ready, disabled=not mlp_ready)
        run_vlm = st.checkbox(f"Ejecutar {vlm_model} (API Zero-Shot)", value=bool(api_key), disabled=not api_key)

        if not mlp_ready:
            st.warning(
                "Aún no se encuentran `artifacts/mlp_model.keras` y `artifacts/preprocessor.joblib`. "
                "Ejecuta el notebook de Colab, copia la carpeta `artifacts/` al repositorio y recarga la app."
            )
        if not api_key:
            st.warning(
                "Configura `GEMINI_API_KEY` en `.env`, en `.streamlit/secrets.toml` o en la barra lateral "
                "para activar la predicción del VLM."
            )

        run_btn = st.button("Ejecutar Duelo", type="primary", disabled=not (run_mlp or run_vlm))

    if not run_btn:
        return

    col_mlp, col_vlm = st.columns(2)

    with col_mlp:
        st.subheader("1. Arquitectura Modular (MLP)")
        if run_mlp:
            try:
                with st.spinner("Extrayendo OCR, rasgos visuales (ResNet50) y semánticos (DistilBERT)..."):
                    res_mlp = predict_mlp_live(pil_img)

                st.metric(
                    label="Predicción MLP",
                    value=res_mlp["label"],
                    delta=f"Confianza: {res_mlp['confidence']*100:.1f}%",
                )
                st.write(f"**Latencia total:** `{res_mlp['latency_s']:.2f} s`")
                with st.expander("Desglose de tiempos"):
                    st.json({k: round(v, 3) for k, v in res_mlp["breakdown_s"].items()})

                prob_df = pd.DataFrame(
                    {
                        "Clase": list(res_mlp["probabilities"].keys()),
                        "Probabilidad": list(res_mlp["probabilities"].values()),
                    }
                ).set_index("Clase")
                st.bar_chart(prob_df)

                st.markdown("**Texto extraído por EasyOCR:**")
                if res_mlp["ocr_has_text"]:
                    st.code(res_mlp["ocr_text"], language=None)
                else:
                    st.caption("No se detectó texto en el meme (se usó vector cero 768-d sin interrumpir el flujo).")
            except Exception as exc:
                st.error(f"No se pudo ejecutar la inferencia local del MLP: `{type(exc).__name__}: {exc}`")
        else:
            st.info("MLP omitido (sin artefactos entrenados o desactivado).")

    with col_vlm:
        st.subheader(f"2. VLM Zero-Shot ({vlm_model})")
        if run_vlm:
            with st.spinner(f"Consultando {vlm_model} vía Google AI Studio..."):
                vlm = GemmaZeroShotClassifier(api_key=api_key, model_name=vlm_model)
                res_vlm = vlm.predict_one(pil_img)

            if res_vlm["error"]:
                st.error(f"Error al consultar la API: `{res_vlm['error']}`")
            else:
                conf_txt = f"{res_vlm['confidence']*100:.1f}%" if res_vlm["confidence"] is not None else "N/A"
                st.metric(
                    label="Predicción VLM",
                    value=res_vlm["label"] or "Inválida",
                    delta=f"Confianza reportada: {conf_txt}",
                )
                st.write(f"**Latencia API:** `{res_vlm['latency_s']:.2f} s`")
                st.write(f"**Cumplimiento formato JSON:** {'✅ Sí' if res_vlm['valid_format'] else '⚠️ Respaldo regex'}")
                with st.expander("Respuesta cruda del modelo"):
                    st.code(res_vlm["raw_response"], language="json")
        else:
            st.info("VLM omitido (sin API Key o desactivado).")


def render_results_tab(metrics_ready: bool):
    st.header("Resultados del Duelo (Conjunto de Prueba)")
    if not metrics_ready:
        st.info(
            "Todavía no se han exportado los resultados experimentales (`artifacts/metrics_summary.json`). "
            "Cuando termines de ejecutar `notebooks/01_pipeline_completo_colab.ipynb` en Colab, "
            "coloca los archivos exportados en `artifacts/` y esta pestaña mostrará automáticamente "
            "las métricas y gráficas comparativas."
        )
        return

    with METRICS_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    mlp_m = summary.get("mlp", {})
    vlm_m = summary.get("vlm", {})
    meta = summary.get("metadata", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("F1-Macro (MLP)", f"{mlp_m.get('f1_macro', 0):.4f}")
    c2.metric("F1-Macro (VLM)", f"{vlm_m.get('f1_macro', 0):.4f}")
    mlp_auc = mlp_m.get("roc_auc_ovr_macro")
    vlm_auc = vlm_m.get("roc_auc_ovr_macro")
    c3.metric("ROC-AUC OvR (MLP)", f"{mlp_auc:.4f}" if mlp_auc is not None else "N/A")
    c4.metric("ROC-AUC OvR (VLM)", f"{vlm_auc:.4f}" if vlm_auc is not None else "N/A")

    if COMPARISON_CSV_PATH.is_file():
        st.subheader("Tabla Comparativa Global")
        st.dataframe(pd.read_csv(COMPARISON_CSV_PATH), use_container_width=True, hide_index=True)

    if meta:
        with st.expander("Metadatos del experimento y auditoría"):
            st.json(meta)

    st.subheader("Gráficas de Evaluación")
    figure_specs = [
        ("confusion_matrices.png", "Matrices de Confusión Comparativas (MLP vs. VLM Zero-Shot)"),
        ("training_curves.png", "Curvas de Entrenamiento y Validación (MLP)"),
        ("class_distribution.png", "Distribución de Clases por Partición"),
        ("ablation_comparison.png", "Estudio de Ablación: Visión vs. Texto vs. Multimodal"),
    ]
    for filename, caption in figure_specs:
        fig_path = FIGURES_DIR / filename
        if fig_path.is_file():
            st.image(str(fig_path), caption=caption, use_container_width=True)


def render_methodology_tab():
    st.header("Arquitectura y Metodología")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Arquitectura Modular Clásica (CV + NLP + MLP)")
        st.markdown(
            """
            - **Visión (CV):** `ResNet50(include_top=False, pooling="avg")` con pesos congelados → **2048 dims**.
            - **OCR:** `EasyOCR` (`en`, `es`) con manejo seguro de imágenes sin texto detectado.
            - **Texto (NLP):** `distilbert-base-uncased` congelado (*mean pooling*) → **768 dims** (vector cero si OCR vacío).
            - **Fusión sin fuga:** `StandardScaler` independiente por modalidad ajustado **solo en `train`** + normalización L2 → concatenación **2816-d**.
            - **Clasificador:** MLP compacto regularizado `2816 → 128 → 32 → 3 (Softmax)` con `BatchNorm`, `Dropout(0.5/0.4)`, `L2(1e-2)`, `class_weight="balanced"` y `EarlyStopping`.
            """
        )

    with col2:
        st.subheader("Modelo Fundacional Multimodal (Gemini 3.5 Flash-Lite Zero-Shot)")
        st.markdown(
            """
            - **Enfoque:** Inferencia *zero-shot* directa sobre la imagen original del meme sin reentrenamiento ni *few-shot*.
            - **Prompt restrictivo:** Obliga a elegir exactamente una clase (`Ofensivo`, `Sarcastico`, `Positivo`) en JSON estructurado.
            - **Auditoría:** Parser JSON con respaldo regex y medición explícita de la tasa de cumplimiento de formato.
            - **Evaluación justa:** Ambos modelos se evalúan sobre el mismo conjunto de prueba estratificado (`splits.csv`) con `F1-Macro`, `Balanced Accuracy`, `ROC-AUC (OvR)` y matrices de confusión.
            """
        )

    st.subheader("Compromiso Práctico: MLP Fusionado vs. VLM Zero-Shot")
    tradeoff_df = pd.DataFrame(
        [
            {"Dimensión": "Entrenamiento requerido", "MLP Modular": "Sí (solo capa MLP)", "Gemini 3.5 Flash-Lite Zero-Shot": "No (prompting directo)"},
            {"Dimensión": "Costo y privacidad en producción", "MLP Modular": "Bajo; ejecución local/offline", "Gemini 3.5 Flash-Lite Zero-Shot": "Mayor; depende de API o GPU grande"},
            {"Dimensión": "Comprensión de sarcasmo / contexto", "MLP Modular": "Limitada por OCR + fusión tardía", "Gemini 3.5 Flash-Lite Zero-Shot": "Alta; razona texto + imagen conjuntamente"},
            {"Dimensión": "Salida estructurada determinista", "MLP Modular": "Garantizada (Softmax 3 clases)", "Gemini 3.5 Flash-Lite Zero-Shot": "Probabilística (requiere parser)"},
        ]
    )
    st.dataframe(tradeoff_df, use_container_width=True, hide_index=True)


def main():
    st.title("🎭 Analizador Multimodal de Sentimientos y Odio en Memes")
    st.caption("Inteligencia Artificial (7.º semestre, UCAB) · Clasificación: Ofensivo · Sarcástico · Positivo")

    api_key, vlm_model, mlp_ready, metrics_ready = render_sidebar()

    tab1, tab2, tab3 = st.tabs(
        [
            "⚔️ Duelo en Vivo",
            "📊 Resultados del Duelo (Test Set)",
            "🧠 Arquitectura y Metodología",
        ]
    )

    with tab1:
        render_live_duel_tab(api_key, vlm_model, mlp_ready)
    with tab2:
        render_results_tab(metrics_ready)
    with tab3:
        render_methodology_tab()


if __name__ == "__main__":
    main()
