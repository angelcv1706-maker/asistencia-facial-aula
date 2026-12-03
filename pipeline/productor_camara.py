"""Productor Kafka: publica frames de la cámara del aula (o de un video) en el tópico frames-aula.

  python -m pipeline.productor_camara --sesion-clase ISIA111-2026-12-03 --fps 2
  python -m pipeline.productor_camara --video clase_grabada.mp4 --fps 2   # simula tiempo real

Mensaje JSON: {aula, sesion_clase, frame_id, ts_captura (epoch ms), imagen_b64 (JPEG)}.
2 fps basta para asistencia: los estudiantes están sentados, no se necesita video fluido, y
reduce 15x la carga frente a 30 fps.
"""
from __future__ import annotations

import argparse
import base64
import json
import time

import cv2
from kafka import KafkaProducer

from src.utils import cargar_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sesion-clase", required=True)
    ap.add_argument("--aula", default="A-101")
    ap.add_argument("--video", default=None)
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--ancho", type=int, default=960)
    args = ap.parse_args()
    cfg = cargar_config()
    k = cfg["kafka"]
    prod = KafkaProducer(bootstrap_servers=k["bootstrap"], linger_ms=20, acks="all",
                         max_request_size=2_000_000,
                         value_serializer=lambda v: json.dumps(v).encode(),
                         key_serializer=lambda s: s.encode())
    cap = cv2.VideoCapture(args.video if args.video else args.camara)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara/video")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    salto = max(1, int(round(fps_src / args.fps))) if args.video else 1
    n, i, periodo = 0, 0, 1.0 / args.fps
    try:
        while True:
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if args.video and i % salto:
                continue
            h, w = frame.shape[:2]
            if w > args.ancho:
                frame = cv2.resize(frame, (args.ancho, int(h * args.ancho / w)), interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            msg = {"aula": args.aula, "sesion_clase": args.sesion_clase, "frame_id": n,
                   "ts_captura": int(time.time() * 1000), "imagen_b64": base64.b64encode(jpg).decode()}
            prod.send(k["topico_frames"], key=args.sesion_clase, value=msg)
            n += 1
            if n % 20 == 0:
                print(f"{n} frames publicados")
            if args.max_frames and n >= args.max_frames:
                break
            time.sleep(max(0.0, periodo - (time.time() - t0)))  # ritmo de tiempo real
    finally:
        prod.flush()
        cap.release()
        print(f"Total: {n} frames en {k['topico_frames']}")


if __name__ == "__main__":
    main()
