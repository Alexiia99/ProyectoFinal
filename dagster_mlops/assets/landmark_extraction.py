"""
Asset: landmark_extraction
==========================
Lee cada vídeo, extrae landmarks de mano con MediaPipe frame a frame,
y guarda las secuencias como arrays numpy listos para entrenar el modelo.
"""

from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from dagster import asset, Config, get_dagster_logger

from ..project_config import load as load_cfg

_cfg = load_cfg()
_ds_cfg = _cfg["dataset"]
_tr_cfg = _cfg["training"]

ALL_LABELS: list[str] = _ds_cfg["labels"] + (
    ["none"] if _ds_cfg.get("none_class", True) else []
)
FRAMES_PER_CLIP: int = _tr_cfg["frames_per_clip"]

# MediaPipe setup
_BaseOptions = mp.tasks.BaseOptions
_HandLandmarker = mp.tasks.vision.HandLandmarker
_HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
_VisionRunningMode = mp.tasks.vision.RunningMode


def _load_landmarker(model_path: str) -> _HandLandmarker:
    options = _HandLandmarkerOptions(
        base_options=_BaseOptions(model_asset_path=model_path),
        running_mode=_VisionRunningMode.IMAGE,
        num_hands=1,
    )
    return _HandLandmarker.create_from_options(options)


def _extract_landmarks_from_frame(
    landmarker: _HandLandmarker, frame: np.ndarray
) -> np.ndarray | None:
    """
    Extrae los 21 landmarks de la mano de un frame.
    Devuelve vector de 63 valores (21 puntos × 3 coords) o None si no detecta mano.
    """
    # OpenCV lee en BGR, MediaPipe necesita RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return None

    lm = result.hand_landmarks[0]

    # Normalizamos respecto a la muñeca (landmark 0)
    # Esto hace las features invariantes a la posición de la mano en el frame
    wrist = lm[0]
    coords = np.array(
        [[p.x - wrist.x, p.y - wrist.y, p.z - wrist.z] for p in lm],
        dtype=np.float32
    )
    return coords.flatten()  # (63,)


def _process_video(
    landmarker: _HandLandmarker, video_path: Path, frames_per_clip: int
) -> np.ndarray | None:
    """
    Procesa un vídeo completo y devuelve una secuencia de landmarks.
    Shape resultado: (frames_per_clip, 63)

    Si el vídeo tiene más frames que frames_per_clip, samplea uniformemente.
    Si tiene menos, repite el último frame válido.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frames_landmarks = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        lm = _extract_landmarks_from_frame(landmarker, frame)
        if lm is not None:
            frames_landmarks.append(lm)

    cap.release()

    if not frames_landmarks:
        return None  # no se detectó ninguna mano en todo el vídeo

    # Ajustamos a exactamente frames_per_clip frames
    n = len(frames_landmarks)
    if n >= frames_per_clip:
        # Sampleo uniforme
        indices = np.linspace(0, n - 1, frames_per_clip, dtype=int)
        sequence = np.stack([frames_landmarks[i] for i in indices])
    else:
        # Repetimos el último frame hasta completar
        sequence = np.array(frames_landmarks)
        pad = frames_per_clip - n
        padding = np.tile(frames_landmarks[-1], (pad, 1))
        sequence = np.vstack([sequence, padding])

    return sequence.astype(np.float32)  # (frames_per_clip, 63)


class LandmarkConfig(Config):
    output_dir: str = "data/landmarks"
    landmarker_model: str = "hand_landmarker.task"


@asset(group_name="landmarks")
def landmark_dataset(raw_dataset: str, config: LandmarkConfig) -> str:
    """
    Procesa todos los vídeos y guarda landmarks como arrays numpy por clase.
    Output: data/landmarks/<clase>.npy con shape (N, frames_per_clip, 63)
    """
    log = get_dagster_logger()

    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    landmarker = _load_landmarker(config.landmarker_model)
    label_counts = {}

    for label in _ds_cfg["labels"]:
        label_dir = Path(raw_dataset) / label
        if not label_dir.exists():
            log.warning(f"Carpeta no encontrada: {label_dir}")
            continue

        sequences = []
        skipped = 0

        # Busca vídeos en todas las subcarpetas de signatarios
        max_samples = _ds_cfg.get("max_samples_per_class", None)
        videos = sorted(label_dir.rglob("*.mp4"))
        if max_samples:
            videos = videos[:max_samples]
        log.info(f"Procesando '{label}': {len(videos)} vídeos...")

        for video_path in videos:
            seq = _process_video(landmarker, video_path, FRAMES_PER_CLIP)
            if seq is None:
                skipped += 1
                continue
            sequences.append(seq)

        if not sequences:
            log.warning(f"Sin landmarks para '{label}' — todos los vídeos omitidos")
            continue

        arr = np.stack(sequences)  # (N, frames_per_clip, 63)
        np.save(output_path / f"{label}.npy", arr)

        label_counts[label] = len(sequences)
        log.info(f"  {label}: {len(sequences)} secuencias ({skipped} vídeos omitidos)")

    landmarker.close()
    log.info(f"Landmarks extraídos: {label_counts}")
    return str(output_path)

