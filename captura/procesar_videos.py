"""Procesa en lote los videos de celular descritos en un CSV de plan de captura.

  python -m captura.procesar_videos --plan videos/plan_captura.csv

plan_captura.csv (una fila por clip de ~8-10 s):
  video,id,sesion,iluminacion,lentes,distancia
  videos/E01_01.mp4,E01,1,alta,no,cerca
  videos/E01_02.mp4,E01,2,baja,no,lejos
  ...
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys

from src.utils import RAIZ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()
    with open(args.plan, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    fallos = []
    for i, r in enumerate(filas, 1):
        print(f"[{i}/{len(filas)}] {r['video']}")
        cmd = [sys.executable, "-m", "captura.capturar_sesion", "--id", r["id"], "--sesion", r["sesion"],
               "--iluminacion", r["iluminacion"], "--lentes", r["lentes"], "--distancia", r["distancia"],
               "--video", r["video"], "--sin-ventana"]
        if subprocess.run(cmd, cwd=RAIZ).returncode != 0:
            fallos.append(r["video"])
    print(f"\nListo. {len(filas) - len(fallos)} clips procesados, {len(fallos)} con error: {fallos}")


if __name__ == "__main__":
    main()
