"""Construye la clase DESCONOCIDO con rostros de personas ajenas al aula.

Fuente: Labeled Faces in the Wild (LFW; Huang et al., 2007), de uso académico. Dos formas:

  # A) descarga automática con scikit-learn (~200 MB la primera vez, sin cuenta)
  python -m captura.importar_desconocidos --sklearn --max-identidades 600
  # B) carpeta ya descargada con estructura <origen>/<Nombre_Persona>/*.jpg
  python -m captura.importar_desconocidos --origen ~/Descargas/lfw --max-identidades 600

Cada identidad externa es un grupo: todas sus fotos van al mismo conjunto (train/val/test).
- train: ajusta el escalado/PCA de los descriptores clásicos (no supervisado) y el análisis espectral.
- val:   calibra el umbral τ (FAR objetivo).
- test:  mide el FAR real con personas nunca vistas.
Los nombres NO se guardan: se reemplazan por U0001, U0002...
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from captura.capturar_sesion import anexar_metadata
from src.datos.rostro import crear_detector, nitidez, recortar
from src.utils import cargar_config, ruta


def lfw_desde_sklearn(destino: Path | None = None) -> Path:
    """Descarga LFW con scikit-learn y devuelve la carpeta de JPG por persona que deja en disco
    (~/scikit_learn_data/lfw_home/lfw_funneled). NO carga las 13 233 fotos en memoria (serían ~9 GB):
    se pide una versión diminuta (resize=0.05) solo para disparar la descarga."""
    from sklearn.datasets import fetch_lfw_people, get_data_home

    carpeta = Path(get_data_home()) / "lfw_home" / "lfw_funneled"
    if not (carpeta.exists() and any(carpeta.iterdir())):
        print("Descargando LFW con scikit-learn (~200 MB, solo la primera vez)...")
        fetch_lfw_people(min_faces_per_person=0, resize=0.05, color=False, funneled=True,
                         download_if_missing=True)
    print(f"LFW en {carpeta}")
    return carpeta


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--origen", help="Carpeta <origen>/<persona>/*.jpg")
    g.add_argument("--sklearn", action="store_true", help="Descargar LFW con scikit-learn")
    ap.add_argument("--max-identidades", type=int, default=600)
    ap.add_argument("--max-por-identidad", type=int, default=4)
    args = ap.parse_args()

    cfg = cargar_config()
    origen = lfw_desde_sklearn() if args.sklearn else Path(args.origen)
    rng = random.Random(cfg["semilla"])
    desc = cfg["clase_desconocido"]
    detector = crear_detector(cfg)
    raiz = ruta(cfg["rutas"]["raw"])
    personas = sorted(p for p in origen.iterdir() if p.is_dir())
    rng.shuffle(personas)

    filas, n_id = [], 0
    for persona in personas:
        if n_id >= args.max_identidades:
            break
        imgs = sorted(persona.glob("*.jpg")) + sorted(persona.glob("*.png"))
        rng.shuffle(imgs)
        uid = f"U{n_id + 1:04d}"
        carpeta = raiz / desc / uid
        guardadas = []
        for img_path in imgs[: args.max_por_identidad]:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            cajas = detector.detectar(img, permitir_perfil=True)
            if not cajas:
                continue
            # LFW centra a la persona etiquetada: si hay varias caras, la más cercana al centro
            h, w = img.shape[:2]
            caja = min(cajas, key=lambda c: (c[0] + c[2] / 2 - w / 2) ** 2 + (c[1] + c[3] / 2 - h / 2) ** 2)
            rec = recortar(img, caja, cfg["deteccion"]["margen"], cfg["captura"]["tamano_recorte"])
            carpeta.mkdir(parents=True, exist_ok=True)
            destino = carpeta / f"f{len(guardadas):03d}.jpg"
            cv2.imwrite(str(destino), rec, [cv2.IMWRITE_JPEG_QUALITY, 95])
            guardadas.append(dict(ruta=destino.relative_to(raiz).as_posix(), clase=desc,
                                  id_sesion=f"{desc}_{uid}", sesion=0, iluminacion="na",
                                  lentes="na", distancia="na", pose="na", nitidez=round(nitidez(rec), 1),
                                  timestamp=datetime.now().isoformat(timespec="seconds"),
                                  origen="lfw"))
        if guardadas:
            filas += guardadas
            n_id += 1
    anexar_metadata(ruta(cfg["rutas"]["metadata"]), filas)
    print(f"{len(filas)} rostros de {n_id} identidades agregados a la clase {desc}")


if __name__ == "__main__":
    main()
