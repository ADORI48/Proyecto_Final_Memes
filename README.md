# Proyecto 2: Analizador Multimodal de Sentimientos y Odio en Memes

Sistema de Inteligencia Artificial multimodal desarrollado para la materia **Inteligencia Artificial (7.º semestre, UCAB)** que clasifica memes en tres categorías excluyentes: **`Ofensivo`**, **`Sarcastico`** y **`Positivo`**.

El proyecto implementa **«El Duelo de Arquitecturas»**, comparando de forma rigurosa y sin fuga de datos:
1. **Arquitectura Modular Clásica (CV + NLP + MLP):** OCR (`EasyOCR`) + extractor visual congelado (`ResNet50`, 2048-d) + extractor semántico congelado (`DistilBERT`, 768-d) → fusión por concatenación (`2816-d`) → red neuronal multicapa (`MLP`) con regularización (`BatchNorm`, `Dropout`, `L2`, `EarlyStopping`).
2. **Modelo Fundacional Multimodal (VLM Zero-Shot):** **`Gemini 3.5 Flash-Lite`** (`gemini-3.5-flash-lite` vía API de Google AI Studio; con soporte opcional para `Gemma 4`) operando sin entrenamiento previo mediante *prompting* restrictivo y salida estructurada JSON.

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    M["Imagen de Meme"] --> OCR["EasyOCR (en + es)"]
    M --> CNN["ResNet50 congelada (2048-d)"]
    OCR --> BERT["DistilBERT congelado (768-d)"]
    CNN --> CAT["Escalado sin fuga + Concatenación (2816-d)"]
    BERT --> CAT
    CAT --> MLP["MLP Compacto de Fusión (128 → 32 → 3)"]
    M --> VLM["Gemini 3.5 Flash-Lite VLM (Zero-Shot API)"]
    MLP --> EVAL["Evaluación Comparativa (F1-Macro, ROC-AUC, Matrices)"]
    VLM --> EVAL
```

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
│   ├── data_prep.py                  # Mapeo Memotion 7k, auditoría MD5/corruptas y splits 70/15/15
│   ├── ocr.py                        # Wrapper robusto EasyOCR (tolerante a cadenas vacías)
│   ├── vision.py                     # Extractor visual ResNet50 congelado (2048-d)
│   ├── nlp.py                        # Extractor textual DistilBERT congelado (768-d)
│   ├── fusion_mlp.py                 # Preprocesador sin fuga, MLP y ablaciones unimodales
│   ├── vlm_zero_shot.py              # Inferencia zero-shot VLM (Gemini 3.5 Flash-Lite / Gemma 4) con backoff y checkpointing
│   └── evaluate.py                   # Métricas (F1-Macro, AUC OvR) y gráficas comparativas
├── notebooks/
│   └── 01_pipeline_completo_colab.ipynb  # Flujo completo reproducible en Google Colab
├── app/
│   └── app.py                        # Interfaz web cliente en Streamlit (Duelo en Vivo + Resultados)
├── artifacts/                        # Modelos exportados (.keras, .joblib), métricas y gráficas
└── reports/                          # Informe técnico comparativo final
```

---

## Mapa con la Rúbrica de Evaluación (20 puntos)

| Criterio | Puntaje | Dónde se cumple |
| :--- | :---: | :--- |
| 1. Extracción de Características (CV y NLP) | 4 pts | `src/ocr.py`, `src/vision.py`, `src/nlp.py` + Sección 3 del notebook |
| 2. Arquitectura Multimodal y Entrenamiento | 5 pts | `src/data_prep.py`, `src/fusion_mlp.py` + Sección 4 del notebook |
| 3. Implementación del Modelo Multimodal VLM | 4 pts | `src/vlm_zero_shot.py` + Sección 5 del notebook |
| 4. Evaluación y Métricas | 3 pts | `src/evaluate.py` + Sección 6 del notebook + Pestaña 2 de `app/app.py` |
| 5. Calidad del Código y Reporte Comparativo | 4 pts | Arquitectura modular `src/`, `README.md`, `app/app.py` e informe en `reports/` |

---

## Cómo Ejecutar el Proyecto

### 1. Entrenamiento y Duelo en Google Colab (Recomendado — GPU T4)
1. Sube este repositorio a GitHub.
2. Abre [`notebooks/01_pipeline_completo_colab.ipynb`](notebooks/01_pipeline_completo_colab.ipynb) en Google Colab con entorno **GPU (T4)**.
3. Configura `GEMINI_API_KEY` en los *Secrets* de Colab (icono de llave) o mediante `getpass`.
4. Ejecuta el notebook completo para descargar **Memotion 7k**, extraer embeddings cacheados (`.npz`), entrenar el MLP sin fuga de datos, correr el duelo zero-shot con **Gemini 3.5 Flash-Lite** y exportar la carpeta `artifacts/`.
5. Copia la carpeta `artifacts/` descargada de Colab dentro de este repositorio y haz `git push`.

### 2. Ejecutar la App Web Cliente (Local)
```bash
# Instalar dependencias
pip install -r requirements.txt

# Configurar tu clave (copia .env.example a .env y edítalo)
copy .env.example .env

# Iniciar Streamlit
streamlit run app/app.py
```

### 3. Desplegar URL Pública en Streamlit Community Cloud
1. Entra a https://share.streamlit.io e inicia sesión con GitHub.
2. Selecciona este repositorio, rama `main`, y archivo principal `app/app.py`.
3. En **Advanced settings → Secrets**, agrega:
   ```toml
   GEMINI_API_KEY = "tu_clave_de_google_ai_studio"
   VLM_MODEL = "gemini-3.5-flash-lite"
   ```
4. Haz clic en **Deploy** y obtendrás la URL pública para entregar.

---

## Seguridad y Buenas Prácticas
- Nunca subas `.env`, `.streamlit/secrets.toml` ni tus claves de API a GitHub.
- El conjunto de imágenes (`data/`) y los cachés `.npz` están excluidos en `.gitignore`.
- La partición `70/15/15` estratificada se realiza antes de cualquier escalado o entrenamiento para garantizar **cero fuga de datos**.
