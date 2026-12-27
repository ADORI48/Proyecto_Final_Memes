# Proyecto 2: Analizador Multimodal de Sentimientos y Odio en Memes

[![App en Vivo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectofinalmemes.streamlit.app)

Sistema multimodal desarrollado para la asignatura **Inteligencia Artificial (7.º semestre, UCAB)** que clasifica memes en tres categorías excluyentes: **`Ofensivo`**, **`Sarcastico`** y **`Positivo`**.

- **Aplicación web en vivo:** https://proyectofinalmemes.streamlit.app
- **Notebook ejecutado (Google Colab / GPU T4):** [`notebooks/01_pipeline_completo_colab.ipynb`](notebooks/01_pipeline_completo_colab.ipynb)
- **Repositorio:** https://github.com/ADORI48/Proyecto_Final_Memes

---

## Descripción y Duelo de Arquitecturas

El proyecto contrasta dos paradigmas distintos sobre exactamente el mismo conjunto de prueba estratificado (`splits.csv`):

1. **Arquitectura modular clásica (CV + NLP + MLP):** extracción de texto incrustado con **EasyOCR** (`en`, `es`, tolerante a imágenes sin texto), embeddings visuales con **ResNet50** congelada (`2048-d`) y embeddings semánticos con **DistilBERT** congelado (`768-d`; vector cero si el OCR viene vacío). Ambas modalidades se escalan por separado estrictamente sobre `train`, se normalizan en L2 y se concatenan (`2816-d`) para alimentar un **MLP compacto** (`128 → 32 → 3`).
2. **Modelo fundacional multimodal (VLM *zero-shot*):** **`gemini-3.5-flash-lite`** (con soporte opcional para `gemma-4-31b-it` y `gemma-4-26b-a4b-it` desde la interfaz web) operando directamente sobre la imagen original sin reentrenamiento ni ejemplos (*zero-shot*), guiado por un prompt restrictivo en formato JSON con respaldo regex.

```mermaid
flowchart LR
    M["Imagen de Meme"] --> OCR["EasyOCR (en + es)"]
    M --> CNN["ResNet50 congelada (2048-d)"]
    OCR --> BERT["DistilBERT congelado (768-d)"]
    CNN --> CAT["StandardScaler (solo train) + L2 (2816-d)"]
    BERT --> CAT
    CAT --> MLP["MLP Compacto (128 → 32 → 3)"]
    M --> VLM["VLM Zero-Shot (Gemini 3.5 / Gemma 4)"]
    MLP --> EVAL["Evaluación Comparativa (F1-Macro, ROC-AUC, Matrices)"]
    VLM --> EVAL
```

---

## Dataset, Auditoría y Prevención de Fugas

Se utilizó **Memotion Dataset 7k** (SemEval-2020), descargado mediante `kagglehub`, por incluir anotaciones simultáneas de ofensividad, sarcasmo y sentimiento general (a diferencia de datasets binarios como *Hateful Memes*).

- **Mapeo depurado (v2):** se excluyó la etiqueta ruidosa `slight` de `Ofensivo` (que en v1 infló esa clase al `66.8%` y confundía tanto al MLP como al VLM):
  1. `Ofensivo`: `offensive` ∈ `{very_offensive, hateful_offensive}` (`1 681` memes, `27.3%`).
  2. `Sarcastico`: en caso contrario, `sarcasm` ∈ `{general, twisted_meaning, very_twisted}` (`3 886` memes, `63.1%`).
  3. `Positivo`: en caso contrario, `offensive == "not_offensive"` y `overall_sentiment` ∈ `{positive, very_positive}` (`594` memes, `9.6%`).
- **Auditoría física y unicidad:** sobre `6 186` registros mapeados se descartó `1` imagen corrupta y `24` duplicados exactos por hash MD5, conservando **`6 161` memes válidos**.
- **Partición estratificada `70 / 15 / 15` sin fuga:** `4 311` train / `925` val / `925` test, con aserciones explícitas que confirman intersección vacía de rutas y hashes MD5 entre particiones.

---

## Resultados Experimentales

### Evolución del experimento (v1 inicial vs. v2 depurada)

| Métrica | MLP v1 (`512→128`, `n=195`) | MLP v2 (`128→32`, `n=93`) | Gemini v1 (`n=195`) | **Gemini v2 (`n=93`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 0.4308 | 0.4516 | 0.2564 | **0.6022** |
| **Balanced Accuracy** | 0.3374 | 0.3178 | 0.3356 | **0.4153** |
| **F1-Macro** | 0.3283 | 0.3174 | 0.2105 | **0.3676** |
| **F1-Weighted** | 0.4626 | 0.4645 | 0.1975 | **0.5612** |
| **ROC-AUC (OvR)** | 0.5276 *(probs)* | 0.4427 *(probs)* | 0.5067 *(hard)* | **0.5613** *(hard)* |
| **Latencia media** | 0.49 ms/meme *(batch)* | 3.81 ms/meme *(batch)* | 1.48 s/meme | **0.93 s/meme** |
| **Tamaño del modelo** | 17.33 MB | **4.22 MB** | API remota | API remota |

> **Nota metodológica sobre la muestra v2:** de `199` memes enviados al VLM en el conjunto de prueba, **`93/93` respuestas que llegaron a la API cumplieron formato JSON estricto (100%)** y las `106` restantes fueron errores `429 RESOURCE_EXHAUSTED` de cuota gratuita. Para garantizar una comparación justa, ambos modelos se evaluaron exactamente sobre los mismos `93` memes válidos.

- **Qué reveló el cambio v1 → v2:** al eliminar `slight` de `Ofensivo`, **`gemini-3.5-flash-lite`** subió `+34.6` puntos en *Accuracy* (`0.2564` → `0.6022`) y superó al MLP en todas las métricas (`F1 = 0.770` en `Sarcastico`). El MLP compacto (`4.22 MB`) eliminó el rebote abrupto de `val_loss` de la v1, aunque la brecha entre entrenamiento y validación evidencia el techo estructural de usar extractores congelados para ironía visual-textual.

![Matrices de confusión comparativas (v2)](artifacts/figures/confusion_matrices.png)

![Curvas de entrenamiento y validación del MLP compacto (v2)](artifacts/figures/training_curves.png)

### Pruebas en vivo en la app web (fuera de distribución)

Se probaron `4` memes sintéticos externos al dataset en https://proyectofinalmemes.streamlit.app (incluyendo un caso sin texto para validar el *fallback* de OCR vacío):

| Caso de prueba | MLP v2 (CPU local) | `gemini-3.5-flash-lite` | `gemma-4-31b-it` |
| :--- | :---: | :---: | :---: |
| **Positivo** (*code compiles*) | Sarcastico (63.1% · 2.78 s) | **Positivo** (99% · 0.93 s) | **Positivo** (100% · 94.76 s) |
| **Sarcástico** (*2-hour meeting*) | **Sarcastico** (59.1% · 2.57 s) | **Sarcastico** (99% · 0.84 s) | **Sarcastico** (100% · 46.66 s) |
| **Ofensivo** (*completely useless*) | Sarcastico (56.0% · 1.91 s) | **Ofensivo** (99% · 0.78 s) | **Ofensivo** (100% · 45.57 s) |
| **Sin texto** (solo visual, OCR vacío) | Sarcastico (53.2% · 2.26 s) | **Positivo** (99% · 0.94 s) | **Positivo** (100% · 47.09 s) |

Ambos VLMs acertaron **4/4** con **100% de cumplimiento JSON**, destacando **`gemini-3.5-flash-lite`** por responder en `< 1 s` frente a los `45–95 s` de `gemma-4-31b-it`. El MLP colapsó a la clase mayoritaria (`Sarcastico`) en imágenes fuera de dominio, manteniendo latencia estable (`1.9–2.8 s` en CPU) y operación local sin API.

---

## Estructura del Repositorio

```text
Proyecto_Final_Memes/
├── .gitignore
├── .env.example
├── README.md
├── requirements.txt                  # Dependencias para app web (local / Streamlit Cloud)
├── requirements-colab.txt            # Dependencias completas para Google Colab (GPU T4)
├── src/
│   ├── __init__.py
│   ├── config.py                     # Clases, dimensiones (2048 + 768 = 2816) y rutas
│   ├── data_prep.py                  # Mapeo Memotion 7k, auditoría MD5 y splits 70/15/15
│   ├── ocr.py                        # Wrapper robusto EasyOCR (tolerante a cadenas vacías)
│   ├── vision.py                     # Extractor visual ResNet50 congelado (2048-d)
│   ├── nlp.py                        # Extractor textual DistilBERT congelado (768-d)
│   ├── fusion_mlp.py                 # Preprocesador sin fuga, MLP compacto y ablaciones
│   ├── vlm_zero_shot.py              # Inferencia zero-shot VLM con backoff y checkpointing
│   └── evaluate.py                   # Métricas (F1-Macro, AUC OvR) y gráficas comparativas
├── notebooks/
│   └── 01_pipeline_completo_colab.ipynb  # Pipeline ejecutado en Google Colab (GPU T4)
├── app/
│   └── app.py                        # Interfaz web cliente en Streamlit
├── artifacts/                        # Modelo (.keras), preprocesador (.joblib), CSV/JSON y gráficas
└── reports/                          # Informe técnico comparativo
```

---

## Correspondencia con la Rúbrica (20 puntos)

| Criterio | Puntaje | Implementación |
| :--- | :---: | :--- |
| 1. Extracción de Características (CV y NLP) | 4 pts | `src/ocr.py`, `src/vision.py`, `src/nlp.py` + Sección 3 del notebook |
| 2. Arquitectura Multimodal y Entrenamiento | 5 pts | `src/data_prep.py`, `src/fusion_mlp.py` + Sección 4 del notebook |
| 3. Implementación del Modelo Multimodal VLM | 4 pts | `src/vlm_zero_shot.py` + Sección 5 del notebook |
| 4. Evaluación y Métricas | 3 pts | `src/evaluate.py` + `artifacts/` + Pestaña 2 de `app/app.py` |
| 5. Calidad del Código y Reporte Comparativo | 4 pts | Módulos `src/`, `README.md`, `app/app.py` e informe en `reports/` |

---

## Reproducción y Despliegue

### 1. Reproducir entrenamiento en Google Colab (GPU T4)
1. Abre [`notebooks/01_pipeline_completo_colab.ipynb`](notebooks/01_pipeline_completo_colab.ipynb) en Google Colab con acelerador **GPU T4**.
2. Configura `GEMINI_API_KEY` en el panel **Secrets** de Colab.
3. Ejecuta las secciones 1–7 (el notebook clona este repositorio y exporta `artifacts_export.zip` al finalizar).

### 2. Ejecutar la app web en local
```bash
pip install -r requirements.txt
copy .env.example .env   # Agrega tu GEMINI_API_KEY
streamlit run app/app.py
```

### 3. Despliegue en Streamlit Community Cloud
- Conecta este repositorio (rama `main`, archivo `app/app.py`, Python `3.11`).
- En **Advanced settings → Secrets**, añade:
  ```toml
  GEMINI_API_KEY = "tu_clave_de_google_ai_studio"
  VLM_MODEL = "gemini-3.5-flash-lite"
  ```

---

## Seguridad
- No se almacenan claves API, `.env` ni `.streamlit/secrets.toml` en el repositorio.
- Las imágenes crudas (`data/`) y los cachés `.npz` quedan excluidos por `.gitignore`.
