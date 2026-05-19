"""
Asset: model_mlp
================
Entrena un modelo MLP sobre los landmarks extraídos.
Se usa para comparar con el LSTM y justificar la elección de arquitectura.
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
N_FEATURES: int = 63


class MLPTrainingConfig(Config):
    export_dir: str = "models/lse_model_mlp"
    epochs: int = _tr_cfg["epochs"]
    batch_size: int = _tr_cfg["batch_size"]
    val_split: float = _tr_cfg["val_split"]
    hidden_units: int = 256
    dropout: float = _tr_cfg["dropout"]


def _load_data_flat(landmarks_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Carga los landmarks y los aplana para el MLP.
    El MLP no entiende secuencias temporales — recibe un vector plano
    con la media de todos los frames: (N, 63) en lugar de (N, 30, 63)
    """
    X_parts, y_parts = [], []
    for idx, label in enumerate(ALL_LABELS):
        npy_path = Path(landmarks_dir) / f"{label}.npy"
        if not npy_path.exists():
            continue
        arr = np.load(npy_path)  # (N, frames, 63)
        # Media temporal — colapsa la dimensión temporal
        arr_flat = arr.mean(axis=1)  # (N, 63)
        X_parts.append(arr_flat)
        y_parts.append(np.full(len(arr_flat), idx, dtype=np.int32))

    return np.concatenate(X_parts), np.concatenate(y_parts)


def _build_mlp(n_classes: int, hidden_units: int, dropout: float) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(N_FEATURES,)),
        tf.keras.layers.Dense(hidden_units, activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(hidden_units // 2, activation="relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


@asset(group_name="mlp")
def trained_model_mlp(landmark_dataset: str, config: MLPTrainingConfig) -> dict:
    """Entrena el modelo MLP y exporta a ONNX."""
    log = get_dagster_logger()

    export_path = Path(config.export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    X, y = _load_data_flat(landmark_dataset)
    log.info(f"Datos cargados (flat): X={X.shape} | clases={ALL_LABELS}")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(len(X) * (1 - config.val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = _build_mlp(len(ALL_LABELS), config.hidden_units, config.dropout)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config.epochs,
        batch_size=config.batch_size,
        verbose=0,
    )

    val_acc = float(history.history["val_accuracy"][-1])
    val_loss = float(history.history["val_loss"][-1])
    log.info(f"MLP completado — val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

    y_pred = np.argmax(model.predict(X_val), axis=1)
    report = classification_report(y_val, y_pred, target_names=ALL_LABELS)
    log.info(f"\nClassification Report MLP:\n{report}")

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

    labels_path = export_path / "labels.txt"
    labels_path.write_text("\n".join(ALL_LABELS))

    return {
        "onnx_path": str(onnx_path),
        "labels_path": str(labels_path),
        "loss": val_loss,
        "accuracy": val_acc,
        "history": history.history,
        "architecture": "MLP",
    }


@asset(group_name="mlp")
def registered_model_mlp(
    trained_model_mlp: dict, mlflow_resource: MLflowResource
) -> str:
    """Registra el modelo MLP en MLflow para comparar con el LSTM."""
    log = get_dagster_logger()

    ml = mlflow_resource.get_client()
    registry = mlflow_resource.get_registry_client()

    with ml.start_run(run_name="MLP") as run:
        ml.log_params({
            "architecture": "MLP",
            "hidden_units": 256,
            "dropout": _tr_cfg["dropout"],
            "epochs": _tr_cfg["epochs"],
            "batch_size": _tr_cfg["batch_size"],
            "input": "mean_landmarks_63",
        })
        ml.log_metrics({
            "val_loss": trained_model_mlp["loss"],
            "val_accuracy": trained_model_mlp["accuracy"],
        })
        ml.log_artifact(trained_model_mlp["onnx_path"], artifact_path="model")
        ml.log_artifact(trained_model_mlp["labels_path"], artifact_path="model")

        artifact_uri = run.info.artifact_uri
        run_id = run.info.run_id

    model_name_mlp = f"{_model_name}_mlp"
    try:
        registry.create_registered_model(model_name_mlp)
    except Exception:
        pass

    mv = registry.create_model_version(
        name=model_name_mlp,
        source=f"{artifact_uri}/model",
        run_id=run_id,
    )

    log.info(f"MLP v{mv.version} registrado en MLflow")
    return mv.version
