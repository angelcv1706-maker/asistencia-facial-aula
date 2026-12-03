"""Reconocedor reutilizable: lo usan el servicio FastAPI, el job de Spark y el benchmark.

Plan A: ReconocedorGaleria (embeddings + galería + umbral). El clasificador queda como comparación.

Carga una sola vez el modelo (state_dict + metadata.json) y aplica exactamente el mismo
preprocesamiento y representación que en el entrenamiento.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from src.datos.preprocesamiento import preprocesar
from src.datos.representaciones import a_tensor, representar
from src.datos.rostro import DetectorRostros, recortar
from src.modelos.redes import construir_modelo
from src.utils import leer_json


def resolver_modelo(uri: str, destino: str | Path | None = None) -> Path:
    """Acepta una carpeta local o un URI de MLflow Model Registry
    (models:/<nombre>@<alias> o models:/<nombre>/<version>) y devuelve la carpeta local con
    los artefactos (galeria.npz o modelo.pth, más metadata.json)."""
    if not uri.startswith("models:/"):
        return Path(uri)
    import shutil
    import tempfile

    import mlflow
    from mlflow import MlflowClient

    cliente = MlflowClient()
    nombre_ver = uri[len("models:/"):]
    if "@" in nombre_ver:
        nombre, alias = nombre_ver.split("@", 1)
        mv = cliente.get_model_version_by_alias(nombre, alias)
    else:
        nombre, version = nombre_ver.split("/", 1)
        mv = cliente.get_model_version(nombre, version)
    # Carpeta propia y limpia por versión: nunca mezclar archivos de versiones anteriores
    base = Path(destino) if destino else Path(tempfile.gettempdir()) / "asistencia_modelos"
    carpeta = base / f"{nombre}_v{mv.version}"
    shutil.rmtree(carpeta, ignore_errors=True)
    carpeta.mkdir(parents=True)
    local = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="modelo_final",
                                                dst_path=str(carpeta))
    p = Path(local)
    meta = leer_json(p / "metadata.json")
    meta["version_registro"] = f"{nombre}/v{mv.version}"
    from src.utils import guardar_json

    guardar_json(meta, p / "metadata.json")
    return p


class ReconocedorClasificador:
    """Clasificador cerrado ResNet18 (experimento de comparación; no es el sistema del plan A)."""

    def __init__(self, dir_modelo: str | Path, detector: DetectorRostros | None = None,
                 margen: float = 0.2, hilos: int | None = None):
        self.dir = Path(dir_modelo)
        self.meta = leer_json(self.dir / "metadata.json")
        self.clases: list[str] = self.meta["clases"]
        self.desc = self.meta["clase_desconocido"]
        self.idx_desc = self.clases.index(self.desc) if self.desc in self.clases else None
        self.umbral = float(self.meta.get("umbral", 0.0))
        self.rep = self.meta["representacion"]
        self.img_cfg = self.meta["imagen"]
        self.margen = margen
        if hilos:
            torch.set_num_threads(hilos)
        self.modelo = construir_modelo(self.meta["arquitectura"], len(self.clases), preentrenado=False)
        self.modelo.load_state_dict(torch.load(self.dir / "modelo.pth", map_location="cpu"))
        self.modelo.eval()
        self.detector = detector
        self.version = self.meta.get("version_registro", self.meta.get("run_id", "local"))

    def _tensor(self, rostro: np.ndarray) -> torch.Tensor:
        c = self.img_cfg
        img = preprocesar(rostro, c["tamano"], c["mediana_ksize"], c["clahe_clip"], c["clahe_tile"])
        return a_tensor(representar(img, self.rep))

    @torch.no_grad()
    def predecir_rostros(self, rostros: list[np.ndarray]) -> list[dict]:
        if not rostros:
            return []
        x = torch.stack([self._tensor(r) for r in rostros])
        probs = torch.softmax(self.modelo(x), 1).numpy()
        salida = []
        for p in probs:
            i = int(p.argmax())
            conf = float(p[i])
            aceptado = conf >= self.umbral and i != self.idx_desc
            salida.append({"clase": self.clases[i] if aceptado else self.desc,
                           "clase_top1": self.clases[i], "confianza": round(conf, 4),
                           "aceptado": bool(aceptado)})
        return salida

    def procesar_frame(self, bgr: np.ndarray, max_rostros: int = 40) -> list[dict]:
        if self.detector is None:
            raise RuntimeError("Reconocedor creado sin detector")
        cajas = self.detector.detectar(bgr)[:max_rostros]
        rostros = [recortar(bgr, c, self.margen) for c in cajas]
        preds = self.predecir_rostros(rostros)
        for p, c in zip(preds, cajas):
            p["caja"] = [int(v) for v in c]
        return preds


class ReconocedorGaleria:
    """Sistema del plan A: vector del rostro (p. ej. FaceNet) → similitud coseno con la galería de
    estudiantes → aceptado si la similitud máxima ≥ τ; si no, DESCONOCIDO.
    La interfaz es la misma que la del clasificador (servicio, Spark y benchmark no cambian):
    'confianza' es la similitud coseno con el estudiante más parecido."""

    def __init__(self, dir_modelo: str | Path, detector: DetectorRostros | None = None,
                 margen: float = 0.15, hilos: int | None = None):
        from src.modelos.galeria_base import Galeria
        from src.modelos.extractores import Vectorizador

        self.dir = Path(dir_modelo)
        self.meta = leer_json(self.dir / "metadata.json")
        self.desc = self.meta["clase_desconocido"]
        self.umbral = float(self.meta["umbral"])
        self.rep = self.meta["representacion"]
        self.margen = self.meta.get("deteccion", {}).get("margen", margen)
        if hilos:
            torch.set_num_threads(hilos)
        self.galeria = Galeria.cargar(self.dir / "galeria.npz")
        self.clases = self.galeria.clases + [self.desc]
        self.vec = Vectorizador(self.rep, self.meta["imagen"]).cargar(self.dir)
        self.vec.crudos([np.zeros((160, 160, 3), np.uint8)])  # carga la red una sola vez
        self.detector = detector
        self.version = self.meta.get("version_registro", self.meta.get("run_id", "local"))

    def predecir_rostros(self, rostros: list[np.ndarray]) -> list[dict]:
        if not rostros:
            return []
        S = self.galeria.puntuar(self.vec.vectorizar(rostros))
        salida = []
        for s in S:
            i = int(s.argmax())
            sim = float(s[i])
            aceptado = sim >= self.umbral
            top1 = self.galeria.clases[i]
            salida.append({"clase": top1 if aceptado else self.desc, "clase_top1": top1,
                           "confianza": round(sim, 4), "aceptado": bool(aceptado)})
        return salida

    def procesar_frame(self, bgr: np.ndarray, max_rostros: int = 40) -> list[dict]:
        if self.detector is None:
            raise RuntimeError("Reconocedor creado sin detector")
        cajas = self.detector.detectar(bgr)[:max_rostros]
        preds = self.predecir_rostros([recortar(bgr, c, self.margen) for c in cajas])
        for p, c in zip(preds, cajas):
            p["caja"] = [int(v) for v in c]
        return preds


def Reconocedor(dir_modelo, detector=None, margen: float = 0.15, hilos: int | None = None):
    """Fábrica: elige el tipo de reconocedor según metadata.json del artefacto."""
    meta = leer_json(Path(dir_modelo) / "metadata.json")
    cls = ReconocedorGaleria if meta.get("tipo") == "galeria" else ReconocedorClasificador
    return cls(dir_modelo, detector, margen, hilos)


def decodificar_imagen(datos: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo decodificar la imagen")
    return img


def crear_reconocedor_desde_entorno(cfg: dict, hilos: int | None = None):
    from src.datos.rostro import crear_detector
    from src.utils import ruta

    base = ruta(cfg["rutas"]["modelos"])
    defecto = base / "produccion" if (base / "produccion" / "metadata.json").exists() else base / "sistema"
    uri = os.environ.get("MODELO_URI") or str(defecto)
    return Reconocedor(resolver_modelo(uri), crear_detector(cfg), cfg["deteccion"]["margen"], hilos)
