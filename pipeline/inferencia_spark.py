"""Función de inferencia compartida por el job de streaming y el benchmark batch.

El modelo se carga UNA vez por proceso Python ejecutor (variable global perezosa); Spark
reutiliza los workers (spark.python.worker.reuse=true por defecto), así que la carga se
amortiza entre todos los micro-lotes. Vive en un MÓDULO importable (no en el script del job):
una variable global del script se serializaría con la función en cada tarea y el modelo
(MTCNN + FaceNet, ~100 MB) se cargaría una y otra vez.
"""
from __future__ import annotations

import base64
import os
import time
from typing import Iterator

import pandas as pd

ESQUEMA_DETECCION = ("aula string, sesion_clase string, frame_id long, ts_captura long, "
                     "ts_inferencia long, n_rostros int, idx_rostro int, clase string, "
                     "clase_top1 string, confianza double, aceptado boolean, caja array<int>, "
                     "version_modelo string")
ESQUEMA_ROSTRO = "path string, clase string, confianza double, aceptado boolean"

_RECONOCEDOR = None


def obtener_reconocedor():
    global _RECONOCEDOR
    if _RECONOCEDOR is None:
        import torch

        # 1 hilo de PyTorch por worker: con N workers en N núcleos, dejar que cada uno use todos
        # los núcleos provoca sobresuscripción y destruye el speedup.
        torch.set_num_threads(int(os.environ.get("TORCH_HILOS_WORKER", "1")))
        from src.inferencia import crear_reconocedor_desde_entorno
        from src.utils import cargar_config

        _RECONOCEDOR = crear_reconocedor_desde_entorno(cargar_config())
    return _RECONOCEDOR


def inferir_frames(lotes: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """mapInPandas: frames (JSON de Kafka ya parseado) → una fila por rostro detectado."""
    from src.inferencia import decodificar_imagen

    rec = obtener_reconocedor()
    for lote in lotes:
        filas = []
        for r in lote.itertuples(index=False):
            dets = rec.procesar_frame(decodificar_imagen(base64.b64decode(r.imagen_b64)))
            ts = int(time.time() * 1000)
            for j, d in enumerate(dets):
                filas.append({"aula": r.aula, "sesion_clase": r.sesion_clase, "frame_id": r.frame_id,
                              "ts_captura": r.ts_captura, "ts_inferencia": ts, "n_rostros": len(dets),
                              "idx_rostro": j, "clase": d["clase"], "clase_top1": d["clase_top1"],
                              "confianza": d["confianza"], "aceptado": d["aceptado"], "caja": d["caja"],
                              "version_modelo": rec.version})
        yield pd.DataFrame(filas, columns=[c.split()[0] for c in ESQUEMA_DETECCION.split(", ")])


def inferir_rostros_binarios(lotes: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """mapInPandas para el benchmark batch: filas de binaryFile (path, content) → predicción.
    Se predice en mini-lotes vectorizados de hasta 64 rostros."""
    from src.inferencia import decodificar_imagen

    rec = obtener_reconocedor()
    for lote in lotes:
        rostros = [decodificar_imagen(bytes(b)) for b in lote["content"]]
        preds = []
        for i in range(0, len(rostros), 64):
            preds += rec.predecir_rostros(rostros[i:i + 64])
        yield pd.DataFrame({"path": lote["path"].to_numpy(), "clase": [p["clase"] for p in preds],
                            "confianza": [p["confianza"] for p in preds],
                            "aceptado": [p["aceptado"] for p in preds]})
