"""Fusión multimodal, preprocesamiento sin fuga y entrenamiento del MLP en Keras."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.utils.class_weight import compute_class_weight

from .config import FUSION_DIM, NUM_CLASSES, RANDOM_SEED, TEXT_DIM, VISION_DIM


class MultimodalPreprocessor:
    """Escala y fusiona modalidades visual y textual sin fuga de datos.

    Ajusta dos `StandardScaler` independientes (uno por modalidad) únicamente
    sobre el conjunto de entrenamiento. Opcionalmente aplica normalización L2
    por fila en cada modalidad antes de concatenar para evitar que el vector
    visual (2048-d) domine por magnitud al vector textual (768-d).
    """

    def __init__(self, l2_normalize: bool = True) -> None:
        self.l2_normalize = l2_normalize
        self.vision_scaler = StandardScaler()
        self.text_scaler = StandardScaler()
        self._is_fitted = False

    def fit(self, x_vision_train: np.ndarray, x_text_train: np.ndarray) -> "MultimodalPreprocessor":
        """Ajusta los escaladores exclusivamente con los datos de entrenamiento."""
        self.vision_scaler.fit(x_vision_train)
        self.text_scaler.fit(x_text_train)
        self._is_fitted = True
        return self

    def transform_modalities(
        self,
        x_vision: np.ndarray,
        x_text: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforma ambas modalidades por separado y devuelve `(xv, xt)`."""
        if not self._is_fitted:
            raise RuntimeError("Debes llamar a `fit()` con train antes de usar `transform()`.")

        xv = self.vision_scaler.transform(x_vision).astype(np.float32)
        xt = self.text_scaler.transform(x_text).astype(np.float32)

        if self.l2_normalize:
            xv = normalize(xv, norm="l2", axis=1).astype(np.float32)
            # Evitar NaN en filas nulas (memes sin texto OCR)
            text_norms = np.linalg.norm(xt, axis=1, keepdims=True)
            xt = np.where(text_norms > 1e-12, xt / np.maximum(text_norms, 1e-12), 0.0).astype(np.float32)

        return xv, xt

    def transform(self, x_vision: np.ndarray, x_text: np.ndarray) -> np.ndarray:
        """Transforma y concatena ambas modalidades en un tensor `(N, 2816)`."""
        xv, xt = self.transform_modalities(x_vision, x_text)
        return np.concatenate([xv, xt], axis=1).astype(np.float32)

    def fit_transform(self, x_vision_train: np.ndarray, x_text_train: np.ndarray) -> np.ndarray:
        """Ajusta sobre entrenamiento y devuelve el tensor concatenado `(N, 2816)`."""
        return self.fit(x_vision_train, x_text_train).transform(x_vision_train, x_text_train)

    def save(self, path: str | Path) -> None:
        """Serializa el preprocesador completo en disco con `joblib`."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "MultimodalPreprocessor":
        """Carga un preprocesador previamente entrenado."""
        return joblib.load(path)


def build_fusion_mlp(
    input_dim: int = FUSION_DIM,
    num_classes: int = NUM_CLASSES,
    hidden_units: Tuple[int, int] = (128, 32),
    dropout_rates: Tuple[float, float] = (0.5, 0.4),
    l2_reg: float = 1e-2,
    learning_rate: float = 3e-4,
):
    """Construye el MLP de clasificación con BatchNormalization, Dropout y L2."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    reg = regularizers.l2(l2_reg) if l2_reg > 0 else None

    model = models.Sequential(
        [
            layers.Input(shape=(input_dim,), name="multimodal_input"),
            layers.Dense(hidden_units[0], kernel_regularizer=reg, name="dense_1"),
            layers.BatchNormalization(name="bn_1"),
            layers.ReLU(name="relu_1"),
            layers.Dropout(dropout_rates[0], name="dropout_1"),
            layers.Dense(hidden_units[1], kernel_regularizer=reg, name="dense_2"),
            layers.BatchNormalization(name="bn_2"),
            layers.ReLU(name="relu_2"),
            layers.Dropout(dropout_rates[1], name="dropout_2"),
            layers.Dense(num_classes, activation="softmax", name="output"),
        ],
        name="fusion_mlp",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _compute_balanced_weights(y_train: np.ndarray) -> Dict[int, float]:
    """Calcula pesos inversamente proporcionales a la frecuencia de cada clase."""
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def train_fusion_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 60,
    batch_size: int = 64,
    hidden_units: Tuple[int, int] = (128, 32),
    learning_rate: float = 3e-4,
    l2_reg: float = 1e-2,
    dropout_rates: Tuple[float, float] = (0.5, 0.4),
    patience: int = 10,
    use_class_weight: bool = True,
    seed: int = RANDOM_SEED,
    verbose: int = 1,
):
    """Entrena el MLP de fusión con EarlyStopping, ReduceLROnPlateau y pesos balanceados."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)

    model = build_fusion_mlp(
        input_dim=x_train.shape[1],
        num_classes=NUM_CLASSES,
        hidden_units=hidden_units,
        dropout_rates=dropout_rates,
        l2_reg=l2_reg,
        learning_rate=learning_rate,
    )

    class_weights = _compute_balanced_weights(y_train) if use_class_weight else None

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=verbose,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(3, patience // 2),
            min_lr=1e-6,
            verbose=verbose,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=verbose,
    )
    return model, history


def run_unimodal_ablations(
    x_vision_train: np.ndarray,
    x_text_train: np.ndarray,
    y_train: np.ndarray,
    x_vision_val: np.ndarray,
    x_text_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 45,
    batch_size: int = 64,
    seed: int = RANDOM_SEED,
) -> Dict[str, Dict[str, float]]:
    """Compara en validación: Solo Visión (2048-d), Solo Texto (768-d) y Multimodal (2816-d)."""
    prep = MultimodalPreprocessor(l2_normalize=True)
    prep.fit(x_vision_train, x_text_train)

    xv_tr, xt_tr = prep.transform_modalities(x_vision_train, x_text_train)
    xv_va, xt_va = prep.transform_modalities(x_vision_val, x_text_val)
    xm_tr = np.concatenate([xv_tr, xt_tr], axis=1)
    xm_va = np.concatenate([xv_va, xt_va], axis=1)

    experiments = {
        f"Solo Visión ({VISION_DIM}-d)": (xv_tr, xv_va),
        f"Solo Texto ({TEXT_DIM}-d)": (xt_tr, xt_va),
        f"Multimodal ({FUSION_DIM}-d)": (xm_tr, xm_va),
    }

    results: Dict[str, Dict[str, float]] = {}
    for name, (x_tr, x_va) in experiments.items():
        model, hist = train_fusion_mlp(
            x_tr,
            y_train,
            x_va,
            y_val,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            verbose=0,
        )
        preds = np.argmax(model.predict(x_va, verbose=0), axis=1)
        results[name] = {
            "val_accuracy": float(accuracy_score(y_val, preds)),
            "val_f1_macro": float(f1_score(y_val, preds, average="macro", zero_division=0)),
            "best_val_loss": float(np.min(hist.history["val_loss"])),
        }

    return results
