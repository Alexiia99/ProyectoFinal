"""
Asset: dataset
==============
Lee los vídeos grabados de data/ y los organiza para el siguiente paso.
No descarga nada — los datos ya están en local grabados con capture_dataset.py.
"""

from pathlib import Path
from dagster import asset, Config, get_dagster_logger
from ..project_config import load as load_cfg

_cfg = load_cfg()
_ds_cfg = _cfg["dataset"]

ALL_LABELS: list[str] = _ds_cfg["labels"] + (
    ["none"] if _ds_cfg.get("none_class", True) else []
)


class DatasetConfig(Config):
    video_dir: str = _ds_cfg["video_dir"]


@asset(group_name="dataset")
def raw_dataset(config: DatasetConfig) -> str:
    """
    Verifica que el dataset de vídeos LSE existe y está completo.
    Devuelve la ruta al directorio de vídeos.
    """
    log = get_dagster_logger()
    video_path = Path(config.video_dir)

    if not video_path.exists():
        raise FileNotFoundError(
            f"No se encuentra el directorio de vídeos: {video_path}. "
            f"Graba el dataset primero con capture_dataset.py"
        )

    # Comprobamos cuántos vídeos hay por clase
    stats = {}
    for label in _ds_cfg["labels"]:
        label_dir = video_path / label
        if not label_dir.exists():
            log.warning(f"Clase '{label}' no encontrada en {label_dir}")
            stats[label] = 0
            continue

        # Los vídeos están en subcarpetas por signatario: data/hola/Arturo/
        videos = list(label_dir.rglob("*.mp4"))
        stats[label] = len(videos)
        log.info(f"  {label}: {len(videos)} vídeos")

    total = sum(stats.values())
    clases_vacias = [k for k, v in stats.items() if v == 0]

    if clases_vacias:
        raise ValueError(f"Clases sin vídeos: {clases_vacias}")

    log.info(f"Dataset verificado: {total} vídeos en {len(stats)} clases")
    log.info(f"Estadísticas por clase: {stats}")

    return str(video_path)
