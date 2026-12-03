"""Mide la latencia del servicio YA CONTENERIZADO (no del notebook): mediana y p95.

  python -m servicio.medir_latencia --url http://localhost:8000 --imagen ejemplo_aula.jpg --n 200

Se envía siempre la misma imagen para aislar la latencia del servicio. Se reportan por
separado el tiempo de ida y vuelta HTTP (lo que percibe el cliente) y el tiempo de inferencia
interno que devuelve la API.
"""
from __future__ import annotations

import argparse
import base64
import json
import time

import httpx
import numpy as np

from src.utils import cargar_config, ruta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--imagen", required=True)
    ap.add_argument("--modo", default="frame", choices=["frame", "rostro"])
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    b64 = base64.b64encode(open(args.imagen, "rb").read()).decode()
    cuerpo = {"imagen_b64": b64, "modo": args.modo}
    with httpx.Client(timeout=30) as c:
        print("health:", c.get(f"{args.url}/health").json())
        for _ in range(10):  # calentamiento
            c.post(f"{args.url}/predict", json=cuerpo)
        rt, inf = [], []
        for _ in range(args.n):
            t0 = time.perf_counter()
            r = c.post(f"{args.url}/predict", json=cuerpo)
            rt.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
            inf.append(r.json()["latencia_ms"])
        ejemplo = r.json()
    res = {"n": args.n, "modo": args.modo,
           "http_mediana_ms": float(np.median(rt)), "http_p95_ms": float(np.percentile(rt, 95)),
           "inferencia_mediana_ms": float(np.median(inf)), "inferencia_p95_ms": float(np.percentile(inf, 95)),
           "rostros_en_imagen": ejemplo["n_rostros"], "version_modelo": ejemplo["version_modelo"]}
    print(json.dumps(res, indent=2))
    out = ruta(cargar_config()["rutas"]["figuras"]) / "latencia_contenedor.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Guardado en {out}. Use http_p95_ms en: python -m src.registrar_modelo promover --latencia-p95 ...")


if __name__ == "__main__":
    main()
