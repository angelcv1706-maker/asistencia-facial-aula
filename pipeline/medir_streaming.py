"""Mide latencia de extremo a extremo (captura → inferencia) y throughput del streaming,
leyendo el sink Parquet de auditoría.

  python -m pipeline.medir_streaming --sesion-clase ISIA111-2026-12-03
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.utils import ruta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="salidas/detecciones_parquet")
    ap.add_argument("--sesion-clase", default=None)
    args = ap.parse_args()
    df = pd.read_parquet(ruta(args.entrada))
    if args.sesion_clase:
        df = df[df.sesion_clase == args.sesion_clase]
    frames = df.drop_duplicates(["sesion_clase", "frame_id"])
    dur = (df.ts_inferencia.max() - df.ts_captura.min()) / 1000
    print(f"Frames con rostro: {len(frames)} | rostros: {len(df)} | duración {dur:.1f} s")
    print(f"Throughput: {len(frames) / max(dur, 1e-9):.2f} frames/s")
    print("Latencia captura→inferencia (ms):")
    print(frames.latencia_ms.describe(percentiles=[0.5, 0.95]).round(1).to_string())
    print("\nDetecciones aceptadas por clase:\n", df[df.aceptado].clase.value_counts().to_string())


if __name__ == "__main__":
    main()
