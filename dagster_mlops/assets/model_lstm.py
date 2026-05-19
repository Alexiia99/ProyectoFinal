"""
Asset: model_lstm
=================
Entrena el modelo LSTM sobre los landmarks extraídos y lo registra en MLflow.
"""

from pathlib import Path
import subprocess
import tempfile

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from dagster import asset, Config, get_dagster_logger

from ..mlflow import MLflowResource
from ..project_config import load as load_cfg

_cfg = load_cfg()
_tr_cfg = _cfg["training"]
_ds_cfg = _cfg["dataset"]
_model_name: str = _cfg["project"]["model_name"]

ALL_LABELS: list[str] = _ds_cfg["labels"] + (
    ["none"] if _ds_cfg.get("none_class", True) else []
)
FRAMES_PER_CLIP: int = _tr_cfg["frames_per_clip"]
N_FEATURES: int = 63  # 21 landmarks × 3 coordenadas


class LSTMTrainingConfig(Config):
    export_dir: str = _tr_cfg["export_dir"]
    epochs: int = _tr_cfg["epochs"]
    batch_size: int = _tr_cfg["batch_size"]
    val_split: float = _tr_cfg["val_split"]
    lstm_units: int = _tr_cfg["lstm_units"]
    dropout: float = _tr_cfg["dropout"]


def _load_data(landmarks_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Carga todos los .npy y devuelve X (N, frames, 63) e y (N,)."""
    X_parts, y_parts = [], []
    for idx, label in enumerate(ALL_LABELS):
        npy_path = Path(landmarks_dir) / f"{label}.npy"
        if not npy_path.exists():
            continue
        arr = np.load(npy_path)
        X_parts.append(arr)
        y_parts.append(np.full(len(arr), idx, dtype=np.int32))

    return np.concatenate(X_parts), np.concatenate(y_parts)


def _build_model(n_classes: int, lstm_units: int, dropout: float) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FRAMES_PER_CLIP, N_FEATURES)),
        tf.keras.layers.LSTM(lstm_units, return_sequences=False),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _plot_confusion_matrix(y_true, y_pred, labels, output_path: Path) -> str:
    """Genera y guarda la matriz de confusión."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusión")
    path = str(output_path / "confusion_matrix.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_training_curves(history, output_path: Path) -> str:
    """Genera y guarda las curvas de entrenamiento."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Época")
    ax1.legend()

    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss")
    ax2.set_xlabel("Época")
    ax2.legend()

    path = str(output_path / "training_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


@asset(group_name="lstm")
def trained_model_lstm(landmark_dataset: str, config: LSTMTrainingConfig) -> dict:
    """Entrena el modelo LSTM y exporta a ONNX."""
    log = get_dagster_logger()

    export_path = Path(config.export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    X, y = _load_data(landmark_dataset)
    log.info(f"Datos cargados: X={X.shape} | clases={ALL_LABELS}")

    # Shuffle reproducible
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(len(X) * (1 - config.val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = _build_model(len(ALL_LABELS), config.lstm_units, config.dropout)
    log.info(f"Modelo creado: {model.summary()}")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        verbose=0,
    )

    val_acc = float(history.history["val_accuracy"][-1])
    val_loss = float(history.history["val_loss"][-1])
    log.info(f"Entrenamiento completado — val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

    # Métricas de evaluación
    y_pred = np.argmax(model.predict(X_val), axis=1)
    report = classification_report(y_val, y_pred, target_names=ALL_LABELS)
    log.info(f"\nClassification Report:\n{report}")

    # Gráficas
    cm_path = _plot_confusion_matrix(y_val, y_pred, ALL_LABELS, export_path)
    curves_path = _plot_training_curves(history, export_path)

    # Exportar a ONNX
    onnx_path = export_path / "model.onnx"
    with tempfile.TemporaryDirectory() as saved_dir:
        tf.saved_model.save(model, saved_dir)
        subprocess.run(
            ["python3", "-m", "tf2onnx.convert",
             "--saved-model", saved_dir,
             "--output", str(onnx_path),
             "--opset", "13"],
            check=True,
            capture_output=True,
            text=True,
        )

    # Guardar labels
    labels_path = export_path / "labels.txt"
    labels_path.write_text("\n".join(ALL_LABELS))

    log.info(f"Modelo exportado a ONNX: {onnx_path}")

    return {
        "onnx_path": str(onnx_path),
        "labels_path": str(labels_path),
        "cm_path": cm_path,
        "curves_path": curves_path,
        "loss": val_loss,
        "accuracy": val_acc,
        "history": history.history,
    }


@asset(group_name="lstm")
def registered_model_lstm(
    trained_model_lstm: dict, mlflow_resource: MLflowResource
) -> str:
    """Registra el modelo en MLflow y lo promueve a production."""
    log = get_dagster_logger()

    ml = mlflow_resource.get_client()
    registry = mlflow_resource.get_registry_client()

    with ml.start_run() as run:
        # Log hiperparámetros
        ml.log_params({
            "lstm_units": _tr_cfg["lstm_units"],
            "dropout": _tr_cfg["dropout"],
            "epochs": _tr_cfg["epochs"],
            "batch_size": _tr_cfg["batch_size"],
            "val_split": _tr_cfg["val_split"],
            "frames_per_clip": FRAMES_PER_CLIP,
        })

        # Log métricas
        ml.log_metrics({
            "val_loss": trained_model_lstm["loss"],
            "val_accuracy": trained_model_lstm["accuracy"],
        })

        # Log métricas por época
        for epoch, (loss, acc, val_loss, val_acc) in enumerate(zip(
            trained_model_lstm["history"]["loss"],
            trained_model_lstm["history"]["accuracy"],
            trained_model_lstm["history"]["val_loss"],
            trained_model_lstm["history"]["val_accuracy"],
        )):
            ml.log_metrics({
                "train_loss": loss,
                "train_accuracy": acc,
                "val_loss_epoch": val_loss,
                "val_accuracy_epoch": val_acc,
            }, step=epoch)

        # Log artefactos
        ml.log_artifact(trained_model_lstm["onnx_path"], artifact_path="model")
        ml.log_artifact(trained_model_lstm["labels_path"], artifact_path="model")
        ml.log_artifact(trained_model_lstm["cm_path"], artifact_path="plots")
        ml.log_artifact(trained_model_lstm["curves_path"], artifact_path="plots")

        artifact_uri = run.info.artifact_uri
        run_id = run.info.run_id

    # Registrar en Model Registry
    try:
        registry.create_registered_model(_model_name)
    except Exception:
        pass  # ya existe

    mv = registry.create_model_version(
        name=_model_name,
        source=f"{artifact_uri}/model",
        run_id=run_id,
    )

    registry.set_registered_model_alias(_model_name, "production", mv.version)
    log.info(f"Modelo v{mv.version} registrado y promovido a production")

    return mv.version
