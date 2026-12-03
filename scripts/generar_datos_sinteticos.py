"""SOLO PARA PRUEBAS DE HUMO: genera "rostros" sintéticos para verificar que todo el código
corre de extremo a extremo antes de tener los datos reales. Los resultados con estos datos
NO tienen ningún valor y NUNCA deben aparecer en el informe.

  python scripts/generar_datos_sinteticos.py --estudiantes 6 --sesiones 10 --frames 8
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from captura.capturar_sesion import anexar_metadata  # noqa: E402
from src.utils import cargar_config, ruta  # noqa: E402


def cara_base(rng, n=160):
    img = np.full((n, n), 90, np.float32)
    cv2.ellipse(img, (n // 2, n // 2), (int(n * 0.32), int(n * 0.42)), 0, 0, 360, rng.uniform(140, 200), -1)
    ojos_y = int(n * rng.uniform(0.38, 0.46))
    sep = int(n * rng.uniform(0.12, 0.2))
    for dx in (-sep, sep):
        cv2.circle(img, (n // 2 + dx, ojos_y), int(n * rng.uniform(0.03, 0.06)), 40, -1)
    cv2.line(img, (n // 2, ojos_y + 10), (n // 2 + int(rng.uniform(-8, 8)), int(n * 0.6)), 80, 3)
    cv2.ellipse(img, (n // 2, int(n * rng.uniform(0.68, 0.75))), (int(n * rng.uniform(0.08, 0.15)), 6),
                0, 0, 180, 50, 3)
    tex = cv2.GaussianBlur(rng.normal(0, 25, (n, n)).astype(np.float32), (0, 0), rng.uniform(2, 5))
    return img + tex, ojos_y, sep


def variante(base, ojos_y, sep, rng, baja, lentes, n=160):
    img = base.copy()
    if lentes:
        for dx in (-sep, sep):
            cv2.circle(img, (n // 2 + dx, ojos_y), int(n * 0.08), 20, 2)
    M = cv2.getRotationMatrix2D((n / 2, n / 2), rng.uniform(-6, 6), rng.uniform(0.95, 1.05))
    M[:, 2] += rng.uniform(-4, 4, 2)
    img = cv2.warpAffine(img, M, (n, n), borderMode=cv2.BORDER_REFLECT)
    img = img * (0.45 if baja else 1.0) + rng.normal(0, 6 if baja else 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estudiantes", type=int, default=6)
    ap.add_argument("--sesiones", type=int, default=10)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--desconocidos", type=int, default=40)
    args = ap.parse_args()
    cfg = cargar_config()
    raiz = ruta(cfg["rutas"]["raw"])
    shutil.rmtree(raiz, ignore_errors=True)
    rng = np.random.default_rng(0)
    filas = []

    def guardar(img, clase, id_sesion, sesion, ilum, lentes, k):
        p = raiz / clase / id_sesion / f"f{k:03d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
        filas.append(dict(ruta=p.relative_to(raiz).as_posix(), clase=clase, id_sesion=id_sesion,
                          sesion=sesion, iluminacion=ilum, lentes=lentes,
                          distancia="cerca" if sesion % 2 else "lejos", pose="frontal", nitidez=100.0,
                          timestamp="2026-01-01T00:00:00", origen="sintetico"))

    for e in range(1, args.estudiantes + 1):
        base, oy, sep = cara_base(rng)
        for s in range(1, args.sesiones + 1):
            baja, lentes = s % 2 == 0, s % 4 in (2, 3)
            for k in range(args.frames):
                guardar(variante(base, oy, sep, rng, baja, lentes), f"E{e:02d}", f"E{e:02d}_S{s:02d}", s,
                        "baja" if baja else "alta", "si" if lentes else "no", k)
    for u in range(1, args.desconocidos + 1):
        base, oy, sep = cara_base(rng)
        for k in range(3):
            guardar(variante(base, oy, sep, rng, False, False), cfg["clase_desconocido"],
                    f"DESCONOCIDO_U{u:04d}", 0, "na", "na", k)
    for f in filas:
        if f["clase"] == cfg["clase_desconocido"]:
            f["distancia"] = f["pose"] = "na"
    anexar_metadata(ruta(cfg["rutas"]["metadata"]), filas)
    print(f"{len(filas)} imágenes sintéticas en {raiz}")


if __name__ == "__main__":
    main()
