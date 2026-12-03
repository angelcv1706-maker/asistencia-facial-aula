"""Captura de una sesión de un estudiante (webcam en vivo o video grabado con el celular).

Guarda SOLO el recorte del rostro (no el frame completo) en
data/raw/<ID>/<ID>_S<nn>/f<kkk>.jpg y agrega filas a data/raw/metadata.csv.
El nombre real del estudiante nunca se escribe aquí: solo su ID anónimo (E01, E02, ...).
La correspondencia ID↔nombre vive en data/privado/roster.csv, fuera de git.

Ejemplos:
  # webcam, sesión 3 del estudiante E07 con luz baja y lentes, a ~3 m
  python -m captura.capturar_sesion --id E07 --sesion 3 --iluminacion baja --lentes si --distancia lejos
  # desde un video de 10 s grabado con el celular
  python -m captura.capturar_sesion --id E07 --sesion 4 --iluminacion alta --lentes no \
         --distancia cerca --video videos/E07_s4.mp4
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.datos.rostro import crear_detector, nitidez, recortar
from src.utils import cargar_config, ruta

COLUMNAS = ["ruta", "clase", "id_sesion", "sesion", "iluminacion", "lentes", "distancia", "pose",
            "nitidez", "timestamp", "origen"]


def anexar_metadata(ruta_csv: Path, filas: list[dict]) -> None:
    nuevo = not ruta_csv.exists()
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        if nuevo:
            w.writeheader()
        w.writerows(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="ID anónimo del estudiante, p. ej. E07")
    ap.add_argument("--sesion", type=int, required=True)
    ap.add_argument("--iluminacion", choices=["alta", "baja"], required=True)
    ap.add_argument("--lentes", choices=["si", "no"], required=True)
    ap.add_argument("--distancia", choices=["cerca", "lejos"], default="cerca")
    ap.add_argument("--video", default=None, help="Ruta a un video en vez de la webcam")
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--sin-ventana", action="store_true", help="No mostrar vista previa")
    args = ap.parse_args()

    cfg = cargar_config()
    cap_cfg = cfg["captura"]
    n_obj = args.frames or cap_cfg["frames_por_sesion"]
    detector = crear_detector(cfg)
    id_sesion = f"{args.id}_S{args.sesion:02d}"
    raiz = ruta(cfg["rutas"]["raw"])
    carpeta = raiz / args.id / id_sesion
    if carpeta.exists() and any(carpeta.iterdir()):
        raise SystemExit(f"La sesión {id_sesion} ya existe. Use otro --sesion.")
    carpeta.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video if args.video else args.camara)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara/video")
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    salto = max(1, int(round(cap_cfg["intervalo_s"] * fps_video))) if args.video else 1

    filas, k, n_frame, t_ult = [], 0, 0, 0.0
    iniciado = bool(args.video) or args.sin_ventana
    print("Presione ESPACIO para iniciar la captura, q para salir." if not iniciado else "Capturando...")
    while k < n_obj:
        ok, frame = cap.read()
        if not ok:
            break
        n_frame += 1
        cajas = detector.detectar(frame)
        vista = frame.copy()
        for (x, y, w, h) in cajas[:1]:
            cv2.rectangle(vista, (x, y), (x + w, y + h), (0, 200, 0), 2)
        listo = iniciado and (n_frame % salto == 0 if args.video else time.time() - t_ult >= cap_cfg["intervalo_s"])
        if listo and cajas:
            rec = recortar(frame, cajas[0], cfg["deteccion"]["margen"], cap_cfg["tamano_recorte"])
            nit = nitidez(rec)
            if nit >= cap_cfg["umbral_nitidez"]:
                nombre = carpeta / f"f{k:03d}.jpg"
                cv2.imwrite(str(nombre), rec, [cv2.IMWRITE_JPEG_QUALITY, 95])
                filas.append(dict(ruta=nombre.relative_to(raiz).as_posix(), clase=args.id,
                                  id_sesion=id_sesion, sesion=args.sesion,
                                  iluminacion=args.iluminacion, lentes=args.lentes,
                                  distancia=args.distancia, pose="frontal", nitidez=round(nit, 1),
                                  timestamp=datetime.now().isoformat(timespec="seconds"),
                                  origen="video" if args.video else "webcam"))
                k += 1
                t_ult = time.time()
        if not args.sin_ventana:
            cv2.putText(vista, f"{id_sesion}  {k}/{n_obj}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 200, 255), 2)
            cv2.imshow("captura", vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            if tecla == ord(" "):
                iniciado = True
    cap.release()
    if not args.sin_ventana:
        cv2.destroyAllWindows()
    anexar_metadata(ruta(cfg["rutas"]["metadata"]), filas)
    print(f"{len(filas)} recortes guardados en {carpeta}")
    if len(filas) < n_obj:
        print("AVISO: menos recortes de los esperados (rostro no detectado o imágenes movidas).")


if __name__ == "__main__":
    main()
