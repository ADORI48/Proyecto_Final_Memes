"""Cálculo de métricas robustas y generación de gráficas comparativas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from .config import CLASSES, COMPARISON_CSV_PATH, METRICS_SUMMARY_PATH


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_proba: Optional[np.ndarray] = None,
    labels: Sequence[str] = CLASSES,
) -> Dict[str, object]:
    """Calcula métricas robustas para clasificación multiclase desbalanceada.

    Incluye Accuracy, Balanced Accuracy, F1-Macro, F1-Weighted, reporte por clase
    y ROC-AUC One-vs-Rest (OvR). Si no se pasan probabilidades continuas (`y_proba`),
    calcula ROC-AUC binarizado sobre predicciones duras y deja constancia en `auc_mode`.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    n_classes = len(labels)
    class_indices = list(range(n_classes))

    metrics: Dict[str, object] = {
        "n_samples": int(len(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "f1_macro": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)),
        "per_class": classification_report(
            y_true_arr,
            y_pred_arr,
            labels=class_indices,
            target_names=list(labels),
            output_dict=True,
            zero_division=0,
        ),
    }

    try:
        y_true_bin = label_binarize(y_true_arr, classes=class_indices)
        if y_proba is not None:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true_bin, y_proba, multi_class="ovr", average="macro")
            )
            metrics["auc_mode"] = "probabilities"
        else:
            y_pred_bin = label_binarize(y_pred_arr, classes=class_indices)
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true_bin, y_pred_bin, multi_class="ovr", average="macro")
            )
            metrics["auc_mode"] = "hard_predictions"
    except ValueError:
        metrics["roc_auc_ovr_macro"] = None
        metrics["auc_mode"] = "unavailable"

    return metrics


def plot_training_curves(
    history_dict: Dict[str, List[float]],
    save_path: str | Path,
) -> Path:
    """Grafica curvas de pérdida y exactitud (entrenamiento vs. validación)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history_dict["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history_dict["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Curva de Pérdida (Sparse Categorical Cross-Entropy)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_dict["accuracy"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[1].set_title("Curva de Exactitud (Accuracy)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_comparative_confusion_matrices(
    y_true: Sequence[int],
    y_pred_mlp: Sequence[int],
    y_pred_vlm: Sequence[int],
    save_path: str | Path,
    labels: Sequence[str] = CLASSES,
    mlp_title: str = "MLP Multimodal (2816-d)",
    vlm_title: str = "Gemini 3.5 Flash-Lite VLM (Zero-Shot)",
) -> Path:
    """Genera matrices de confusión lado a lado (conteo + porcentaje por fila)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    class_indices = list(range(len(labels)))
    cm_mlp = confusion_matrix(y_true, y_pred_mlp, labels=class_indices)
    cm_vlm = confusion_matrix(y_true, y_pred_vlm, labels=class_indices)

    def _annot_matrix(cm: np.ndarray) -> np.ndarray:
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        pct = cm / row_sums * 100.0
        return np.array([[f"{cm[i, j]}\n({pct[i, j]:.1f}%)" for j in range(cm.shape[1])] for i in range(cm.shape[0])])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, cm, title, cmap in [
        (axes[0], cm_mlp, mlp_title, "Blues"),
        (axes[1], cm_vlm, vlm_title, "Oranges"),
    ]:
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sums
        sns.heatmap(
            cm_norm,
            annot=_annot_matrix(cm),
            fmt="",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Clase Real")

    fig.suptitle("Comparativa de Matrices de Confusión (Normalizadas por Fila)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_class_distribution(
    df: pd.DataFrame,
    save_path: str | Path,
    label_col: str = "target",
    split_col: Optional[str] = "split",
) -> Path:
    """Grafica la distribución de clases total o desglosada por partición."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    if split_col and split_col in df.columns:
        order = [c for c in CLASSES if c in df[label_col].unique()]
        sns.countplot(data=df, x=label_col, hue=split_col, order=order, ax=ax)
        ax.set_title("Distribución de Clases por Partición (Train / Val / Test)")
    else:
        sns.countplot(data=df, x=label_col, order=CLASSES, ax=ax)
        ax.set_title("Distribución Global de Clases")

    ax.set_xlabel("Clase")
    ax.set_ylabel("Cantidad de Memes")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_comparison_table(
    mlp_metrics: Dict[str, object],
    vlm_metrics: Dict[str, object],
    extra_metadata: Optional[Dict[str, object]] = None,
    json_path: str | Path = METRICS_SUMMARY_PATH,
    csv_path: str | Path = COMPARISON_CSV_PATH,
) -> pd.DataFrame:
    """Guarda el resumen comparativo en JSON y CSV dentro de `artifacts/`."""
    rows = [
        {
            "Modelo": "MLP Multimodal (ResNet50 + DistilBERT)",
            "Accuracy": mlp_metrics.get("accuracy"),
            "Balanced Accuracy": mlp_metrics.get("balanced_accuracy"),
            "F1-Macro": mlp_metrics.get("f1_macro"),
            "F1-Weighted": mlp_metrics.get("f1_weighted"),
            "ROC-AUC (OvR)": mlp_metrics.get("roc_auc_ovr_macro"),
            "Modo AUC": mlp_metrics.get("auc_mode"),
            "Muestras Test": mlp_metrics.get("n_samples"),
        },
        {
            "Modelo": "Gemini 3.5 Flash-Lite VLM (Zero-Shot)",
            "Accuracy": vlm_metrics.get("accuracy"),
            "Balanced Accuracy": vlm_metrics.get("balanced_accuracy"),
            "F1-Macro": vlm_metrics.get("f1_macro"),
            "F1-Weighted": vlm_metrics.get("f1_weighted"),
            "ROC-AUC (OvR)": vlm_metrics.get("roc_auc_ovr_macro"),
            "Modo AUC": vlm_metrics.get("auc_mode"),
            "Muestras Test": vlm_metrics.get("n_samples"),
        },
    ]
    comp_df = pd.DataFrame(rows)

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(csv_path, index=False)

    payload = {
        "mlp": mlp_metrics,
        "vlm": vlm_metrics,
        "metadata": extra_metadata or {},
    }
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return comp_df
