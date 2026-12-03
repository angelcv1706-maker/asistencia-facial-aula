"""Servicio de inferencia y asistencia (FastAPI).

Endpoints
  GET  /health                  estado del servicio y versión del modelo
  POST /predict                 {"imagen_b64": "...", "modo": "frame"|"rostro"} → rostros reconocidos
  POST /asistencia/iniciar      {"sesion_clase": "ISIA111-2026-12-03"}
  POST /asistencia/frame        {"imagen_b64": "..."}  (lo usa la UI con la webcam del navegador)
  GET  /asistencia/estado       lista PRESENTE / VERIFICANDO / AUSENTE
  POST /asistencia/cerrar       cierra la sesión y exporta CSV
  GET  /asistencia/exportar     descarga el CSV
  GET  /                        interfaz web en tiempo real

Modelo: MODELO_URI = models:/asistencia-facial@produccion (MLflow Registry) o carpeta local.
Modo streaming: si KAFKA_BOOTSTRAP está definido, un hilo consume "detecciones-aula"
(producidas por Spark) y alimenta la misma sesión de asistencia.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from servicio.app.asistencia import SesionAsistencia, cargar_roster
from src.inferencia import crear_reconocedor_desde_entorno, decodificar_imagen
from src.utils import cargar_config, ruta

ESTADO: dict = {"reconocedor": None, "sesion": None, "inicio": time.time(), "error": None,
                "kafka": "desactivado"}
CFG = cargar_config()
ESTATICOS = Path(__file__).parent / "static"


class EntradaImagen(BaseModel):
    imagen_b64: str = Field(..., description="Imagen JPEG/PNG codificada en base64")
    modo: str = Field("frame", pattern="^(frame|rostro)$",
                      description="frame: detecta todos los rostros; rostro: la imagen ya es un recorte")


class EntradaSesion(BaseModel):
    sesion_clase: str = Field(..., min_length=3, max_length=80)


def _decodificar(b64: str):
    try:
        if "," in b64[:100]:          # admite data URLs del navegador
            b64 = b64.split(",", 1)[1]
        return decodificar_imagen(base64.b64decode(b64, validate=False))
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"Imagen inválida: {e}")


def _rec():
    if ESTADO["reconocedor"] is None:
        raise HTTPException(503, f"Modelo no cargado: {ESTADO['error']}")
    return ESTADO["reconocedor"]


def _consumidor_kafka(bootstrap: str):
    from kafka import KafkaConsumer

    try:
        cons = KafkaConsumer(CFG["kafka"]["topico_detecciones"], bootstrap_servers=bootstrap,
                             group_id="servicio-asistencia", auto_offset_reset="latest",
                             value_deserializer=lambda b: json.loads(b.decode()))
        ESTADO["kafka"] = "conectado"
        for msg in cons:
            d, s = msg.value, ESTADO["sesion"]
            if s and d.get("sesion_clase") == s.sesion_clase:
                s.registrar(d["clase"], d["confianza"], d["aceptado"],
                            clave=(d["frame_id"], d["idx_rostro"]), ts=d["ts_captura"] / 1000)
    except Exception as e:  # el servicio sigue funcionando en modo directo
        ESTADO["kafka"] = f"error: {e}"


@asynccontextmanager
async def ciclo_vida(app: FastAPI):
    try:
        ESTADO["reconocedor"] = crear_reconocedor_desde_entorno(CFG, hilos=int(os.environ.get("TORCH_HILOS", "2")))
    except Exception as e:
        ESTADO["error"] = repr(e)
    if os.environ.get("KAFKA_BOOTSTRAP"):
        threading.Thread(target=_consumidor_kafka, args=(os.environ["KAFKA_BOOTSTRAP"],), daemon=True).start()
    yield


app = FastAPI(title="Asistencia facial en aula", version="1.0", lifespan=ciclo_vida)


@app.get("/health")
def health():
    rec = ESTADO["reconocedor"]
    return {"estado": "ok" if rec else "degradado", "modelo_cargado": rec is not None,
            "version_modelo": rec.version if rec else None,
            "representacion": rec.rep if rec else None,
            "n_clases": len(rec.clases) if rec else 0, "umbral": rec.umbral if rec else None,
            "kafka": ESTADO["kafka"], "uptime_s": round(time.time() - ESTADO["inicio"], 1),
            "error": ESTADO["error"]}


@app.post("/predict")
def predict(entrada: EntradaImagen):
    rec = _rec()
    img = _decodificar(entrada.imagen_b64)
    t0 = time.perf_counter()
    if entrada.modo == "rostro":
        rostros = rec.predecir_rostros([img])
    else:
        rostros = rec.procesar_frame(img)
    return {"rostros": rostros, "n_rostros": len(rostros), "version_modelo": rec.version,
            "latencia_ms": round((time.perf_counter() - t0) * 1000, 2)}


@app.post("/asistencia/iniciar")
def iniciar(entrada: EntradaSesion):
    rec = _rec()
    roster = cargar_roster(ruta(CFG["rutas"]["roster"]), rec.clases, rec.desc)
    ESTADO["sesion"] = SesionAsistencia(entrada.sesion_clase, roster, CFG["asistencia"]["min_detecciones"])
    return ESTADO["sesion"].estado()


def _sesion() -> SesionAsistencia:
    s = ESTADO["sesion"]
    if s is None:
        raise HTTPException(409, "No hay sesión de asistencia activa. Use /asistencia/iniciar")
    return s


@app.post("/asistencia/frame")
def frame(entrada: EntradaImagen):
    s = _sesion()
    if s.cerrada:
        raise HTTPException(409, "La sesión está cerrada")
    res = predict(EntradaImagen(imagen_b64=entrada.imagen_b64, modo="frame"))
    s.frames += 1
    for j, r in enumerate(res["rostros"]):
        s.registrar(r["clase"], r["confianza"], r["aceptado"], clave=("ui", s.frames, j))
    return {**res, "presentes": s.estado()["presentes"]}


@app.get("/asistencia/estado")
def estado():
    return _sesion().estado()


@app.post("/asistencia/cerrar")
def cerrar():
    s = _sesion()
    s.cerrada = True
    archivo = s.exportar_csv(ruta(CFG["rutas"]["salidas"]))
    return {**s.estado(), "csv": archivo.name}


@app.get("/asistencia/exportar")
def exportar():
    s = _sesion()
    archivo = s.exportar_csv(ruta(CFG["rutas"]["salidas"]))
    return FileResponse(archivo, media_type="text/csv", filename=archivo.name)


@app.get("/")
def interfaz():
    return FileResponse(ESTATICOS / "index.html")


app.mount("/static", StaticFiles(directory=ESTATICOS), name="static")
