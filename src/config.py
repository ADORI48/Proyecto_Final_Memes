"""Configuración centralizada del proyecto multimodal de análisis de memes."""

from pathlib import Path

# Rutas principales relativas a la raíz del repositorio
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Clases objetivo (excluyentes) exigidas por la guía del proyecto
CLASSES = ["Ofensivo", "Sarcastico", "Positivo"]
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: label for idx, label in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# Reproducibilidad
RANDOM_SEED = 42

# Dimensiones de entrada y embeddings multimodales
IMAGE_SIZE = (224, 224)
VISION_DIM = 2048  # ResNet50(include_top=False, pooling="avg")
TEXT_DIM = 768     # DistilBERT hidden size
FUSION_DIM = VISION_DIM + TEXT_DIM  # 2816 dimensiones concatenadas

# Modelos preentrenados por defecto
DEFAULT_TEXT_MODEL = "distilbert-base-uncased"
DEFAULT_OCR_LANGUAGES = ["en", "es"]
DEFAULT_VLM_MODEL = "gemini-3.5-flash-lite"
AVAILABLE_VLM_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
]

# Nombres estándar de artefactos exportados desde Colab
MLP_MODEL_PATH = ARTIFACTS_DIR / "mlp_model.keras"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
METRICS_SUMMARY_PATH = ARTIFACTS_DIR / "metrics_summary.json"
COMPARISON_CSV_PATH = ARTIFACTS_DIR / "comparison_table.csv"
SPLITS_CSV_PATH = ARTIFACTS_DIR / "splits.csv"
VLM_PREDICTIONS_CSV_PATH = ARTIFACTS_DIR / "vlm_test_predictions.csv"


def ensure_dirs() -> None:
    """Crea las carpetas de artefactos y reportes si aún no existen."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
