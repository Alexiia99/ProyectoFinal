"""
App Streamlit — Reconocimiento LSE en tiempo real
==================================================
Usa streamlit-webrtc para capturar la webcam desde el navegador,
sin necesidad de acceso directo a /dev/video0.
"""

import os
import tempfile
import threading
from collections import deque
from pathlib import Path

import av
import mediapipe as mp
import mlflow
import numpy as np
import onnxruntime as ort
import streamlit as st
import yaml
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

# ── Configuración ─────────────────────────────────────────────────────────────
_cfg_path = Path(__file__).parent.parent / "project.yaml"
_cfg = yaml.safe_load(_cfg_path.read_text())

MODEL_NAME: str = _cfg["project"]["model_name"]
FRAMES: int = _cfg["training"]["frames_per_clip"]
ALL_LABELS: list[str] = _cfg["dataset"]["labels"] + (
    ["none"] if _cfg["dataset"].get("none_class", True) else []
)
SMOOTHING: int = _cfg["app"]["smoothing_window"]
LOG_THRESHOLD: float = _cfg["app"]["log_score_threshold"]

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# ── Carga del modelo ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Descargando modelo desde MLflow...")
def load_model() -> tuple[ort.InferenceSession, list[str], str]:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ.get("MLFLOW_TRACKING_USERNAME", "")
    os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_TRACKING_PASSWORD", "")

    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, "production")

    tmpdir = tempfile.mkdtemp()
    onnx_path = client.download_artifacts(mv.run_id, "model/model.onnx", tmpdir)
    labels_path = client.download_artifacts(mv.run_id, "model/labels.txt", tmpdir)

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    labels = Path(labels_path).read_text().strip().splitlines()

    return session, labels, mv.version


# ── Procesador de vídeo ───────────────────────────────────────────────────────
class GestureProcessor(VideoProcessorBase):
    def __init__(self):
        session, labels, version = load_model()
        self._session = session
        self._labels = labels
        self._version = version
        self._buffer = deque(maxlen=FRAMES)
        self._smooth_buf = deque(maxlen=SMOOTHING)
        self._result = ""
        self._score = 0.0
        self._lock = threading.Lock()

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path="/app/hand_landmarker.task"
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    @property
    def prediction(self) -> tuple[str, float, str]:
        with self._lock:
            return self._result, self._score, self._version

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="rgb24")
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
        detection = self._landmarker.detect(mp_image)

        if detection.hand_landmarks:
            lm = detection.hand_landmarks[0]
            wrist = lm[0]
            coords = np.array(
                [[p.x - wrist.x, p.y - wrist.y, p.z - wrist.z] for p in lm],
                dtype=np.float32
            )
            vec = coords.flatten()
            self._buffer.append(vec)

            if len(self._buffer) == FRAMES:
                X = np.stack(list(self._buffer))[np.newaxis].astype(np.float32)
                input_name = self._session.get_inputs()[0].name
                probs = self._session.run(None, {input_name: X})[0][0]

                best_idx = int(np.argmax(probs))
                self._smooth_buf.append(best_idx)

                votes = np.bincount(
                    list(self._smooth_buf),
                    minlength=len(self._labels)
                )
                winner_idx = int(np.argmax(votes))
                winner_label = self._labels[winner_idx]
                winner_score = float(probs[winner_idx])

                with self._lock:
                    self._result = winner_label
                    self._score = winner_score
        else:
            self._buffer.clear()
            with self._lock:
                self._result = ""
                self._score = 0.0

        return frame


# ── Interfaz ──────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Reconocimiento LSE",
        page_icon="🤟",
        layout="centered"
    )

    st.title("🤟 Reconocimiento de Lengua de Signos Española")

    try:
        _, _, version = load_model()
        st.success(f"Modelo cargado — versión {version}")
    except Exception as e:
        st.error(f"Error cargando modelo: {e}")
        st.stop()

    col1, col2 = st.columns([2, 1])

    with col1:
        ctx = webrtc_streamer(
            key="lse",
            video_processor_factory=GestureProcessor,
            rtc_configuration=RTC_CONFIG,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    with col2:
        st.subheader("Predicción")
        result_placeholder = st.empty()
        confidence_placeholder = st.empty()

    if ctx.video_processor:
        import time
        while ctx.state.playing:
            label, score, version = ctx.video_processor.prediction
            if label and score >= LOG_THRESHOLD:
                result_placeholder.metric(
                    label="Signo detectado",
                    value=label.upper(),
                )
                confidence_placeholder.progress(
                    score,
                    text=f"Confianza: {score*100:.1f}%"
                )
            elif label:
                result_placeholder.metric(
                    label="Signo detectado",
                    value=label.upper(),
                )
            else:
                result_placeholder.info("Sin mano detectada")
            time.sleep(0.1)


if __name__ == "__main__":
    main()
