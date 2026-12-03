"""Sección 7.4: curva de speedup (paralelismo) y de escalamiento de volumen.

Usa la MISMA función de inferencia del pipeline, en modo batch sobre recortes de rostro
guardados (binaryFile → mapInPandas → Parquet). Compara contra un bucle secuencial de Python.

  python -m pipeline.benchmark_escalabilidad --volumen 10000 --particiones 1 2 4 8 \
         --volumenes 500 1000 5000 10000 --repeticiones 3

Notas de diseño de la medición (decláralas en el informe):
- Cada worker de PyTorch usa 1 hilo (TORCH_HILOS_WORKER=1), y la línea base secuencial también
  usa 1 hilo, para que "1 partición" signifique "1 núcleo". Se reporta además la línea base
  secuencial con todos los hilos como referencia honesta.
- Se materializan copias de los recortes (enlaces duros) hasta alcanzar el volumen, porque el
  dataset real tiene ~3-6k rostros.
- La primera ejecución de cada configuración es de calentamiento y no se cuenta.
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import RAIZ, cargar_config, ruta


def materializar(n: int, origen: list[Path], destino: Path) -> Path:
    d = destino / f"n={n}"
    if d.exists() and len(list(d.glob("*.jpg"))) == n:
        return d
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for i in range(n):
        src = origen[i % len(origen)]
        try:
            os.link(src, d / f"r{i:06d}.jpg")
        except OSError:
            shutil.copy(src, d / f"r{i:06d}.jpg")
    return d


def secuencial(directorio: Path, hilos: int) -> float:
    import torch

    from src.inferencia import crear_reconocedor_desde_entorno, decodificar_imagen

    torch.set_num_threads(hilos)
    rec = crear_reconocedor_desde_entorno(cargar_config())
    archivos = sorted(directorio.glob("*.jpg"))
    t0 = time.perf_counter()
    for i in range(0, len(archivos), 64):
        rostros = [decodificar_imagen(p.read_bytes()) for p in archivos[i:i + 64]]
        rec.predecir_rostros(rostros)
    return time.perf_counter() - t0


def spark_batch(directorio: Path, particiones: int, salida: Path) -> float:
    from pyspark.sql import SparkSession

    from pipeline.inferencia_spark import ESQUEMA_ROSTRO, inferir_rostros_binarios

    spark = (SparkSession.builder.master(f"local[{particiones}]").appName(f"bench-p{particiones}")
             .config("spark.sql.execution.arrow.maxRecordsPerBatch", 64)
             .config("spark.executorEnv.PYTHONPATH", str(RAIZ))
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t0 = time.perf_counter()
    df = (spark.read.format("binaryFile").option("pathGlobFilter", "*.jpg").load(str(directorio))
          .select("path", "content").repartition(particiones))
    (df.mapInPandas(inferir_rostros_binarios, schema=ESQUEMA_ROSTRO)
     .write.mode("overwrite").partitionBy("aceptado").parquet(str(salida)))
    t = time.perf_counter() - t0
    spark.stop()
    return t


def medir(fn, reps):
    fn()  # calentamiento
    return float(np.median([fn() for _ in range(reps)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumen", type=int, default=10000)
    ap.add_argument("--particiones", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--volumenes", type=int, nargs="+", default=[500, 1000, 5000, 10000])
    ap.add_argument("--repeticiones", type=int, default=3)
    args = ap.parse_args()
    os.environ["TORCH_HILOS_WORKER"] = "1"
    os.environ["PYTHONPATH"] = str(RAIZ)
    cfg = cargar_config()
    origen = sorted(ruta(cfg["rutas"]["raw"]).rglob("*.jpg"))
    base = ruta("data/bench")
    out = ruta(cfg["rutas"]["figuras"])
    salida = ruta("salidas/bench_parquet")
    filas = []

    d = materializar(args.volumen, origen, base)
    t_seq1 = medir(lambda: secuencial(d, 1), args.repeticiones)
    t_seqN = medir(lambda: secuencial(d, os.cpu_count()), args.repeticiones)
    filas += [{"experimento": "speedup", "config": "secuencial 1 hilo", "particiones": 0, "n": args.volumen, "t_s": t_seq1},
              {"experimento": "speedup", "config": f"secuencial {os.cpu_count()} hilos", "particiones": 0, "n": args.volumen, "t_s": t_seqN}]
    print(filas[-2:])
    for p in args.particiones:
        t = medir(lambda: spark_batch(d, p, salida), args.repeticiones)
        filas.append({"experimento": "speedup", "config": f"spark local[{p}]", "particiones": p, "n": args.volumen, "t_s": t})
        print(filas[-1])
    p_max = max(args.particiones)
    for n in args.volumenes:
        dn = materializar(n, origen, base)
        filas.append({"experimento": "volumen", "config": f"spark local[{p_max}]", "particiones": p_max, "n": n,
                      "t_s": medir(lambda: spark_batch(dn, p_max, salida), args.repeticiones)})
        filas.append({"experimento": "volumen", "config": "secuencial 1 hilo", "particiones": 0, "n": n,
                      "t_s": medir(lambda: secuencial(dn, 1), args.repeticiones)})
        print(filas[-2:])

    res = pd.DataFrame(filas)
    res["ms_por_muestra"] = 1000 * res.t_s / res.n
    sp = res[res.experimento == "speedup"].copy()
    sp["speedup_vs_seq1"] = t_seq1 / sp.t_s
    t_p1 = sp.loc[sp.particiones == 1, "t_s"]
    sp["speedup_vs_spark1"] = (float(t_p1.iloc[0]) / sp.t_s) if len(t_p1) else np.nan
    sp["ideal"] = sp.particiones.where(sp.particiones > 0)
    res.to_csv(out / "escalabilidad_crudo.csv", index=False)
    sp.to_csv(out / "escalabilidad_speedup.csv", index=False)
    print(sp.round(3).to_string(index=False))

    vol = res[res.experimento == "volumen"].pivot(index="n", columns="config", values="t_s")
    vol.to_csv(out / "escalabilidad_volumen.csv")
    col_spark, col_seq = f"spark local[{p_max}]", "secuencial 1 hilo"
    cruce = vol[vol[col_spark] < vol[col_seq]]
    print("\nTiempo (s) por volumen:\n", vol.round(2))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    s = sp[sp.particiones > 0]
    a1.plot(s.particiones, s.speedup_vs_seq1, "o-", label="observado (vs secuencial 1 hilo)")
    a1.plot(s.particiones, s.particiones, "--", color="gray", label="ideal lineal")
    a1.set_xlabel("particiones / núcleos")
    a1.set_ylabel("speedup")
    a1.set_title(f"Speedup — {args.volumen} rostros")
    a1.legend()
    r = res[res.experimento == "volumen"]
    for cfg_n, g in r.groupby("config"):
        a2.plot(g.n, g.ms_por_muestra, "o-", label=cfg_n)
    a2.set_xscale("log")
    a2.set_xlabel("volumen (rostros)")
    a2.set_ylabel("ms por muestra")
    a2.set_title("Escalamiento de volumen")
    a2.legend()
    fig.tight_layout()
    fig.savefig(out / "escalabilidad.png", dpi=150)
    plt.close(fig)
    if len(cruce):
        print(f"\nSpark gana al secuencial a partir de ~{cruce.index.min()} rostros (punto de cruce).")
    else:
        print("\nEn los volúmenes medidos Spark no supera al secuencial: repórtelo y analice la sobrecarga.")


if __name__ == "__main__":
    main()
