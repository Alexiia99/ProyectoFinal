"""
Assets: model_gru, model_bilstm
================================
Modelos alternativos para comparar con LSTM y MLP.
"""

from pathlib import Path
import subprocess
import tempfile

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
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


class AltModelConfig(Config):
    export_dir: str = "models/lse_model_alt"
    epochs: int = _tr_cfg["epochs"]
    batch_size: int = _tr_cfg["batch_size"]
    val_split: float = _tr_cfg["val_split"]
    units: int = _tr_cfg["lstm_units"]
    dropout: float = _tr_cfg["dropout"]


def _load_data(landmarks_dir: str) -> tuple[np.ndarray, np.ndarray]:
    X_parts, y_parts = [], []
    for idx, label in enumerate(ALL_LABELS):
        npy_path = Path(landmarks_dir) / f"{label}.npy"
        if not npy_path.exists():
            continue
        arr = np.load(npy_path)
        X_parts.append(arr)
        y_parts.append(np.full(len(arr), idx, dtype=np.int32))
    return np.concatenate(X_parts), np.concatenate(y_parts)


def _export_onnx(model, export_path: Path) -> Path:
    onnx_path = export_path / "model.onnx"
    with tempfile.TemporaryDirectory() as saved_dir:
        tf.saved_model.save(model, saved_dir)
        subprocess.run(
            ["python3", "-m", "tf2onnx.convert",
             "--saved-model", saved_dir,
             "--output", str(onnx_path),
             "--opset", "13"],
            check=True, capture_output=True, text=True,
        )
    return onnx_path


def _train_and_evaluate(model, X_train, y_train, X_val, y_val,
                         epochs, batch_size, log):
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )
    val_acc = float(history.history["val_accuracy"][-1])
    val_loss = float(history.history["val_loss"][-1])
    y_pred = np.argmax(model.predict(X_val), axis=1)
    report = classification_report(y_val, y_pred, target_names=ALL_LABELS)
    log.info(f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")
    log.info(f"\n{report}")
    return history, val_acc, val_loss


# ── GRU ───────────────────────────────────────────────────────────────────────

@asset(group_name="gru")
def trained_model_gru(landmark_dataset: str, config: AltModelConfig) -> dict:
    """Entrena un modelo GRU — alternativa más ligera al LSTM."""
    log = get_dagster_logger()

    export_path = Path(config.export_dir) / "gru"
    export_path.mkdir(parents=True, exist_ok=True)

    X, y = _load_data(landmark_dataset)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    split = int(len(X) * (1 - config.val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FRAMES_PER_CLIP, N_FEATURES)),
        tf.keras.layers.GRU(config.units, return_sequences=False),
        tf.keras.layers.Dropout(config.dropout),
        tf.keras.layers.Dense(len(ALL_LABELS), activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history, val_acc, val_loss = _train_and_evaluate(
        model, X_train, y_train, X_val, y_val,
        config.epochs, config.batch_size, log
    )

    onnx_path = _export_onnx(model, export_path)
    labels_path = export_path / "labels.txt"
    labels_path.write_text("\n".join(ALL_LABELS))

    return {
        "onnx_path": str(onnx_path),
        "labels_path": str(labels_path),
        "loss": val_loss,
        "accuracy": val_acc,
        "history": history.history,
        "architecture": "GRU",
    }


@asset(group_name="gru")
def registered_model_gru(
    trained_model_gru: dict, mlflow_resource: MLflowResource
) -> str:
    log = get_dagster_logger()
    ml = mlflow_resource.get_client()
    registry = mlflow_resource.get_registry_client()

    with ml.start_run(run_name="GRU") as run:
        ml.log_params({
            "architecture": "GRU",
            "units": _tr_cfg["lstm_units"],
            "dropout": _tr_cfg["dropout"],
            "epochs": _tr_cfg["epochs"],
            "frames_per_clip": FRAMES_PER_CLIP,
        })
        ml.log_metrics({
            "val_loss": trained_model_gru["loss"],
            "val_accuracy": trained_model_gru["accuracy"],
        })
        ml.log_artifact(trained_model_gru["onnx_path"], artifact_path="model")
        ml.log_artifact(trained_model_gru["labels_path"], artifact_path="model")
        artifact_uri = run.info.artifact_uri
        run_id = run.info.run_id

    model_name_gru = f"{_model_name}_gru"
    try:
        registry.create_registered_model(model_name_gru)
    except Exception:
        pass

    mv = registry.create_model_version(
        name=model_name_gru,
        source=f"{artifact_uri}/model",
        run_id=run_id,
    )
    log.info(f"GRU v{mv.version} registrado en MLflow")
    return mv.version


# ── BiLSTM ────────────────────────────────────────────────────────────────────

@asset(group_name="bilstm")
def trained_model_bilstm(landmark_dataset: str, config: AltModelConfig) -> dict:
    """Entrena un modelo LSTM bidireccional."""
    log = get_dagster_logger()

    export_path = Path(config.export_dir) / "bilstm"
    export_path.mkdir(parents=True, exist_ok=True)

    X, y = _load_data(landmark_dataset)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    split = int(len(X) * (1 - config.val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FRAMES_PER_CLIP, N_FEATURES)),
        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(config.units, return_sequences=False)
        ),
        tf.keras.layers.Dropout(config.dropout),
        tf.keras.layers.Dense(len(ALL_LABELS), activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history, val_acc, val_loss = _train_and_evaluate(
        model, X_train, y_train, X_val, y_val,
        config.epochs, config.batch_size, log
    )

    onnx_path = _export_onnx(model, export_path)
    labels_path = export_path / "labels.txt"
    labels_path.write_text("\n".join(ALL_LABELS))

    return {
        "onnx_path": str(onnx_path),
        "labels_path": str(labels_path),
        "loss": val_loss,
        "accuracy": val_acc,
        "history": history.history,
        "architecture": "BiLSTM",
    }


@asset(group_name="bilstm")
def registered_model_bilstm(
    trained_model_bilstm: dict, mlflow_resource: MLflowResource
) -> str:
    log = get_dagster_logger()
    ml = mlflow_resource.get_client()
    registry = mlflow_resource.get_registry_client()

    with ml.start_run(run_name="BiLSTM") as run:
        ml.log_params({
            "architecture": "BiLSTM",
            "units": _tr_cfg["lstm_units"],
            "dropout": _tr_cfg["dropout"],
            "epochs": _tr_cfg["epochs"],
            "frames_per_clip": FRAMES_PER_CLIP,
        })
        ml.log_metrics({
            "val_loss": trained_model_bilstm["loss"],
            "val_accuracy": trained_model_bilstm["accuracy"],
        })
        ml.log_artifact(trained_model_bilstm["onnx_path"], artifact_path="model")
        ml.log_artifact(trained_model_bilstm["labels_path"], artifact_path="model")
        artifact_uri = run.info.artifact_uri
        run_id = run.info.run_id

    model_name_bilstm = f"{_model_name}_bilstm"
    try:
        registry.create_registered_model(model_name_bilstm)
    except Exception:
        pass

    mv = registry.create_model_version(
        name=model_name_bilstm,
        source=f"{artifact_uri}/model",
        run_id=run_id,
    )
    log.info(f"BiLSTM v{mv.version} registrado en MLflow")
    return mv.version
