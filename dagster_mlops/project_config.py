from pathlib import Path
import yaml

_CONFIG_PATH = Path(__file__).parent.parent / "project.yaml"


def load() -> dict:
    """Carga y devuelve el project.yaml completo como diccionario."""
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def labels() -> list[str]:
    """Devuelve todas las etiquetas incluyendo 'none' si está activada."""
    cfg = load()
    base = cfg["dataset"]["labels"]
    if cfg["dataset"].get("none_class", True):
        return base + ["none"]
    return base


def model_name() -> str:
    """Devuelve el nombre del modelo registrado en MLflow."""
    return load()["project"]["model_name"]
