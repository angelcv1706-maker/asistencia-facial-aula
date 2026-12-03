"""Ruta B, punto 2: ¿qué frecuencias espaciales son discriminantes para la identidad?

Dos análisis complementarios:

(a) Sobre ENTRENAMIENTO (sin modelo): energía del espectro FFT 2D en anillos radiales
    (bandas de frecuencia). Para cada banda se calcula la razón de Fisher
    (varianza entre clases / varianza dentro de clase) de la energía de banda. Bandas con
    razón alta separan mejor a las personas.

(b) Sobre VALIDACIÓN (con el modelo entrenado sobre `imagen`): se filtran las imágenes con un
    pasabajos o pasaaltos ideal en el dominio de Fourier a distintos cortes y se mide cuánto
    cae el F1. Si quitar las altas frecuencias apenas afecta, el modelo se apoya en la forma
    global (bajas frecuencias); si quitar las bajas lo destruye, idem.
    Se usa validación y no prueba para no gastar el conjunto sellado en análisis.

  python -m src.analisis_frecuencias --modelo models/resnet18-imagen-s42
"""
from __future__ import annotations

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.datos.dataset import cargar_particion
from src.datos.preprocesamiento import preprocesar_cfg
from src.datos.representaciones import a_tensor, espectro_fft, representar
from src.metricas import metricas
from src.modelos.redes import construir_modelo
from src.utils import cargar_config, leer_json, ruta

N_BANDAS = 16


def radio_normalizado(n: int) -> np.ndarray:
    yy, xx = np.mgrid[:n, :n] - n // 2
    return np.sqrt(xx ** 2 + yy ** 2) / (n / 2)  # 1.0 = frecuencia de Nyquist en el eje


def energia_bandas(img: np.ndarray, r: np.ndarray) -> np.ndarray:
    E = espectro_fft(img) ** 2
    bordes = np.linspace(0, 1, N_BANDAS + 1)
    return np.array([E[(r >= a) & (r < b)].mean() for a, b in zip(bordes[:-1], bordes[1:])])


def filtrar(img: np.ndarray, corte: float, tipo: str, r: np.ndarray) -> np.ndarray:
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    mascara = (r <= corte) if tipo == "pasabajos" else (r > corte)
    if tipo == "pasaaltos":
        mascara[r == 0] = True  # conservar el nivel DC (brillo medio)
    out = np.real(np.fft.ifft2(np.fft.ifftshift(F * mascara)))
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=None, help="Modelo entrenado con representacion=imagen")
    ap.add_argument("--max-por-clase", type=int, default=60)
    args = ap.parse_args()
    cfg = cargar_config()
    df, clases = cargar_particion(cfg)
    raiz = ruta(cfg["rutas"]["raw"])
    out = ruta(cfg["rutas"]["figuras"])
    out.mkdir(exist_ok=True)
    n = cfg["imagen"]["tamano"]
    r = radio_normalizado(n)
    desc = cfg["clase_desconocido"]

    # (a) razón de Fisher por banda en entrenamiento (solo estudiantes: identidad)
    tr = df[(df.split == "train") & (df.clase != desc)]
    tr = tr.sample(frac=1.0, random_state=cfg["semilla"]).groupby("clase").head(args.max_por_clase)
    feats = np.stack([np.log(energia_bandas(preprocesar_cfg(cv2.imread(str(raiz / p), 0), cfg), r) + 1e-8)
                      for p in tr["ruta"]])
    etiquetas = tr["clase"].to_numpy()
    media_global = feats.mean(0)
    entre = np.zeros(N_BANDAS)
    dentro = np.zeros(N_BANDAS)
    for c in np.unique(etiquetas):
        fc = feats[etiquetas == c]
        entre += len(fc) * (fc.mean(0) - media_global) ** 2
        dentro += ((fc - fc.mean(0)) ** 2).sum(0)
    fisher = entre / np.maximum(dentro, 1e-12)
    centros = (np.arange(N_BANDAS) + 0.5) / N_BANDAS
    ciclos = centros * n / 2  # ciclos por imagen

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for c in sorted(np.unique(etiquetas))[:8]:
        a1.plot(ciclos, feats[etiquetas == c].mean(0), label=c, lw=1)
    a1.set_xlabel("frecuencia radial (ciclos/imagen)")
    a1.set_ylabel("log energía media")
    a1.set_title("Espectro radial por estudiante (train)")
    a1.legend(fontsize=6, ncol=2)
    a2.bar(ciclos, fisher, width=ciclos[1] - ciclos[0])
    a2.set_xlabel("frecuencia radial (ciclos/imagen)")
    a2.set_ylabel("razón de Fisher")
    a2.set_title("Poder discriminante por banda")
    fig.tight_layout()
    fig.savefig(out / "frecuencias_fisher.png", dpi=150)
    plt.close(fig)
    pd.DataFrame({"ciclos_por_imagen": ciclos, "fisher": fisher}).to_csv(out / "frecuencias_fisher.csv", index=False)
    print("Bandas más discriminantes (ciclos/imagen):", np.round(ciclos[np.argsort(-fisher)[:4]], 1))

    # (b) sensibilidad del modelo a filtrado en frecuencia (validación)
    if args.modelo:
        dir_m = ruta(args.modelo)
        meta = leer_json(dir_m / "metadata.json")
        assert meta["representacion"] == "imagen", "Use el modelo entrenado sobre la imagen"
        modelo = construir_modelo(meta["arquitectura"], len(clases), preentrenado=False)
        modelo.load_state_dict(torch.load(dir_m / "modelo.pth", map_location="cpu"))
        modelo.eval()
        va = df[df.split == "val"].reset_index(drop=True)
        imgs = [preprocesar_cfg(cv2.imread(str(raiz / p), 0), cfg) for p in va["ruta"]]
        y = va["clase"].map({c: i for i, c in enumerate(clases)}).to_numpy()
        filas = []
        for tipo, cortes in [("pasabajos", [0.05, 0.1, 0.2, 0.35, 0.5, 1.5]),
                             ("pasaaltos", [0.0, 0.02, 0.05, 0.1, 0.2, 0.35])]:
            for corte in cortes:
                with torch.no_grad():
                    x = torch.stack([a_tensor(representar(filtrar(im, corte, tipo, r), "imagen")) for im in imgs])
                    pred = torch.cat([modelo(x[i:i + 64]).argmax(1) for i in range(0, len(x), 64)]).numpy()
                filas.append({"filtro": tipo, "corte_rel_nyquist": corte,
                              "corte_ciclos": corte * n / 2, "f1_macro": metricas(y, pred)["f1_macro"]})
                print(filas[-1])
        res = pd.DataFrame(filas)
        res.to_csv(out / "frecuencias_filtrado_val.csv", index=False)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for tipo, g in res.groupby("filtro"):
            ax.plot(g["corte_ciclos"], g["f1_macro"], "o-", label=tipo)
        ax.set_xlabel("frecuencia de corte (ciclos/imagen)")
        ax.set_ylabel("F1 macro (validación)")
        ax.set_title("Sensibilidad del modelo al filtrado espectral")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "frecuencias_filtrado_val.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
