"""Partición train/val/test a nivel de SESIÓN (una foto o un clip) para evitar fuga de datos.

Plan A (galería): para cada estudiante, ~1 de cada 5 fotos queda SELLADA para prueba y el resto
forma su registro ("train"); la validación de estudiantes es leave-one-out sobre esas fotos de
registro (src/galeria.py). DESCONOCIDO se parte por identidad: val calibra τ y test mide el FAR.

Los frames de una misma sesión son casi idénticos (capturados con 0.3 s de diferencia). Si se
reparten entre entrenamiento y prueba, el modelo "reconoce" la foto, no a la persona, y la
exactitud de prueba queda inflada. Por eso:

- Estudiantes: las sesiones de cada estudiante se reparten ~70/15/15 (estratificado por clase,
  porque cada estudiante aporta sesiones a los tres conjuntos). Dentro de cada estudiante se
  intenta que val y test cubran condiciones distintas (iluminación, lentes) por round-robin
  sobre los estratos.
- DESCONOCIDO: cada identidad externa es un "grupo" y va completa a un solo conjunto, para que
  la prueba mida rechazo de personas *nunca vistas*.

Uso:  python -m src.datos.particion
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd

from src.utils import cargar_config, ruta


def _n_eval(n: int, frac: float) -> int:
    return max(1, int(np.floor(n * frac + 0.5))) if n >= 3 else 0


def particionar(meta: pd.DataFrame, frac_val: float, frac_test: float, estratos: list[str],
                clase_desc: str, semilla: int, val_estudiantes: bool = True) -> pd.DataFrame:
    rng = random.Random(semilla)
    asignacion: dict[str, str] = {}
    sesiones = (meta.groupby("id_sesion")
                .agg(clase=("clase", "first"), **{e: (e, "first") for e in estratos})
                .reset_index())

    for clase, grupo in sesiones.groupby("clase", sort=True):
        ids = sorted(grupo["id_sesion"].tolist())
        rng.shuffle(ids)
        n = len(ids)
        n_test, n_val = _n_eval(n, frac_test), _n_eval(n, frac_val)
        if clase != clase_desc and not val_estudiantes:
            n_val = 0  # la validación de estudiantes se hace por leave-one-out sobre 'train'
        if clase == clase_desc:
            orden = ids
        else:
            # round-robin entre estratos (p. ej. alta/sin lentes, baja/con lentes, ...)
            por_estrato = defaultdict(list)
            for sid in ids:
                fila = grupo[grupo.id_sesion == sid].iloc[0]
                por_estrato[tuple(fila[e] for e in estratos)].append(sid)
            claves = sorted(por_estrato)
            rng.shuffle(claves)
            orden = []
            while any(por_estrato.values()):
                for k in claves:
                    if por_estrato[k]:
                        orden.append(por_estrato[k].pop(0))
        for sid in orden[:n_test]:
            asignacion[sid] = "test"
        for sid in orden[n_test:n_test + n_val]:
            asignacion[sid] = "val"
        for sid in orden[n_test + n_val:]:
            asignacion[sid] = "train"

    out = meta.copy()
    out["split"] = out["id_sesion"].map(asignacion)
    return out


def verificar_sin_fuga(df: pd.DataFrame) -> None:
    por_sesion = df.groupby("id_sesion")["split"].nunique()
    assert (por_sesion == 1).all(), "Fuga: una sesión aparece en más de un conjunto"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = cargar_config(args.config)
    meta = pd.read_csv(ruta(cfg["rutas"]["metadata"]))
    p = cfg["particion"]
    estratos = [e for e in p["estratos"] if e in meta.columns]
    df = particionar(meta, p["val"], p["test"], estratos, cfg["clase_desconocido"], cfg["semilla"],
                     p.get("val_estudiantes", True))
    verificar_sin_fuga(df)
    salida = ruta(cfg["rutas"]["particion"])
    salida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida, index=False)

    resumen = df.pivot_table(index="clase", columns="split", values="ruta", aggfunc="count", fill_value=0)
    ses = df.groupby(["clase", "split"])["id_sesion"].nunique().unstack(fill_value=0)
    print("Imágenes por clase y conjunto:\n", resumen)
    print("\nSesiones por clase y conjunto:\n", ses)
    tot = df["split"].value_counts(normalize=True).round(3)
    print("\nProporción global de imágenes:\n", tot)
    print(f"\nPartición guardada en {salida} (semilla={cfg['semilla']})")


if __name__ == "__main__":
    main()
