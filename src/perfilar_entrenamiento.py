"""Sección 5.5, opción 2: ¿el entrenamiento está limitado por cómputo o por E/S de datos?

Ejecuta N lotes de entrenamiento para varios valores de num_workers y separa el tiempo de
espera del DataLoader (lectura JPEG + aumento + CLAHE + representación) del tiempo de
cómputo (forward + backward + step).

  python -m src.perfilar_entrenamiento --representacion lbp --lotes 30 --workers 0 2 4
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch
import torch.nn as nn

from src.datos.dataset import DatasetRostros, cargar_particion
from src.entrenar import crear_loader
from src.modelos.redes import construir_modelo, modo_entrenamiento
from src.utils import cargar_config, fijar_semilla, ruta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--representacion", default="imagen")
    ap.add_argument("--lotes", type=int, default=30)
    ap.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4])
    ap.add_argument("--sin-preentrenado", action="store_true")
    args = ap.parse_args()
    cfg = cargar_config()
    fijar_semilla(cfg["semilla"])
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, clases = cargar_particion(cfg)
    ds = DatasetRostros(df[df.split == "train"], clases, args.representacion, cfg, entrenamiento=True)
    modelo = construir_modelo(cfg["entrenamiento"]["arquitectura"], len(clases),
                              not args.sin_preentrenado).to(disp)
    opt = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=1e-3)
    crit = nn.CrossEntropyLoss()
    filas = []
    for w in args.workers:
        dl = crear_loader(ds, cfg["entrenamiento"]["batch"], w, True, cfg["semilla"])
        modo_entrenamiento(modelo)
        t_d = t_c = 0.0
        it = iter(dl)
        next(it)  # calentamiento (arranque de workers)
        for _ in range(args.lotes):
            t0 = time.perf_counter()
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(dl)
                x, y = next(it)
            t1 = time.perf_counter()
            x, y = x.to(disp), y.to(disp)
            opt.zero_grad()
            crit(modelo(x), y).backward()
            opt.step()
            if disp.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            t_d += t1 - t0
            t_c += t2 - t1
        filas.append({"num_workers": w, "dispositivo": str(disp), "ms_lote_datos": 1000 * t_d / args.lotes,
                      "ms_lote_computo": 1000 * t_c / args.lotes,
                      "frac_datos": t_d / (t_d + t_c),
                      "muestras_por_s": args.lotes * cfg["entrenamiento"]["batch"] / (t_d + t_c)})
        print(filas[-1])
        del dl, it
    res = pd.DataFrame(filas).round(3)
    out = ruta(cfg["rutas"]["figuras"]) / f"perfil_entrenamiento_{args.representacion}.csv"
    res.to_csv(out, index=False)
    print(res.to_string(index=False))
    print("\nSi frac_datos > 0.5 con 0 workers, el cuello es E/S/CPU de preprocesamiento: "
          "paralelizar la carga (más workers, cachear tensores) rinde más que más GPU.")


if __name__ == "__main__":
    main()
