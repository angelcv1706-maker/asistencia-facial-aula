"""Utilidades comunes: configuración, semillas y rutas."""
from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parents[1]


def cargar_config(ruta: str | Path | None = None) -> dict:
    ruta = Path(ruta) if ruta else RAIZ / "configs" / "config.yaml"
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta(rel: str | Path) -> Path:
    """Convierte una ruta relativa del config en absoluta respecto a la raíz del repo."""
    p = Path(rel)
    return p if p.is_absolute() else RAIZ / p


def fijar_semilla(semilla: int = 42, determinista: bool = True) -> None:
    """Fija todas las fuentes de aleatoriedad (Python, NumPy, PyTorch)."""
    random.seed(semilla)
    np.random.seed(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)
    try:
        import torch

        torch.manual_seed(semilla)
        torch.cuda.manual_seed_all(semilla)
        if determinista:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def hash_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "sin-git"


def guardar_json(obj, ruta_salida: str | Path) -> None:
    ruta_salida = Path(ruta_salida)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def leer_json(ruta_entrada: str | Path):
    with open(ruta_entrada, encoding="utf-8") as f:
        return json.load(f)


def configurar_mlflow(cfg: dict):
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = "sqlite:///" + ruta(uri.replace("sqlite:///", "")).as_posix()  # barras "/" también en Windows
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["mlflow"]["experimento"])
    return mlflow
