"""EDA y figuras de las secciones 4.1, 4.3, 4.5 y 4.6.

  python -m src.eda --anonimizar      # pixela los rostros en las figuras de muestras

Salidas en figuras/: composicion_dataset.csv, composicion.png, muestras_por_clase.png,
histogramas_iluminacion.png, nitidez.png, anomalias.csv, preprocesamiento_antes_despues.png,
representaciones.png, espectro_promedio.png.
"""
from __future__ import annotations

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import hog

from src.datos.preprocesamiento import preprocesar_cfg
from src.datos.representaciones import espectro_fft, mapa_lbp, rep_wavelet
from src.utils import cargar_config, ruta


def dhash(img: np.ndarray, n: int = 8) -> int:
    peq = cv2.resize(img, (n + 1, n), interpolation=cv2.INTER_AREA)
    bits = (peq[:, 1:] > peq[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def pixelar(img, n=12):
    return cv2.resize(cv2.resize(img, (n, n)), img.shape[::-1], interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anonimizar", action="store_true")
    args = ap.parse_args()
    cfg = cargar_config()
    raiz, out = ruta(cfg["rutas"]["raw"]), ruta(cfg["rutas"]["figuras"])
    out.mkdir(exist_ok=True)
    p_part = ruta(cfg["rutas"]["particion"])
    df = pd.read_csv(p_part if p_part.exists() else ruta(cfg["rutas"]["metadata"]))
    desc = cfg["clase_desconocido"]

    # --- 4.1 composición ---
    comp = df.groupby("clase").agg(imagenes=("ruta", "count"), sesiones=("id_sesion", "nunique"))
    comp["proporcion_%"] = (100 * comp.imagenes / comp.imagenes.sum()).round(2)
    if "split" in df:
        comp = comp.join(df.pivot_table(index="clase", columns="split", values="ruta",
                                        aggfunc="count", fill_value=0))
    comp.to_csv(out / "composicion_dataset.csv")
    cond = df[df.clase != desc].groupby(["iluminacion", "lentes", "distancia"]).size().rename("imagenes")
    cond.to_csv(out / "composicion_condiciones.csv")
    print(comp.to_string(), "\n\n", cond.to_string())
    fig, ax = plt.subplots(figsize=(max(6, len(comp) * 0.35), 3.5))
    comp["imagenes"].plot.bar(ax=ax, color=["#888" if c == desc else "#3b6ea5" for c in comp.index])
    ax.set_ylabel("imágenes")
    ax.set_title("Imágenes por clase")
    fig.tight_layout()
    fig.savefig(out / "composicion.png", dpi=150)
    plt.close(fig)

    # --- lectura y anomalías ---
    imgs, fallidas = {}, []
    for r in df["ruta"]:
        im = cv2.imread(str(raiz / r), cv2.IMREAD_GRAYSCALE)
        if im is None:
            fallidas.append(r)
        else:
            imgs[r] = im
    df = df[df.ruta.isin(imgs)].copy()
    df["intensidad_media"] = [float(imgs[r].mean()) for r in df.ruta]
    df["contraste"] = [float(imgs[r].std()) for r in df.ruta]
    df["dhash"] = [dhash(imgs[r]) for r in df.ruta]
    dup = df[df.duplicated("dhash", keep=False)].sort_values("dhash")
    dup_entre = dup.groupby("dhash")["id_sesion"].nunique()
    sospechosos = dup[dup.dhash.isin(dup_entre[dup_entre > 1].index)]
    anom = pd.concat([
        pd.DataFrame({"ruta": fallidas, "anomalia": "no_legible"}),
        df[df.nitidez < cfg["captura"]["umbral_nitidez"] * 1.25][["ruta"]].assign(anomalia="baja_nitidez"),
        df[(df.intensidad_media < 40) | (df.intensidad_media > 215)][["ruta"]].assign(anomalia="sub/sobreexpuesta"),
        sospechosos[["ruta"]].assign(anomalia="duplicado_entre_sesiones"),
    ])
    anom.to_csv(out / "anomalias.csv", index=False)
    print(f"\nAnomalías: {anom.anomalia.value_counts().to_dict()}")

    # --- 4.3 muestras representativas ---
    clases = sorted(df.clase.unique())
    fig, axs = plt.subplots(2, len(clases), figsize=(1.4 * len(clases), 3.2), squeeze=False)
    for j, c in enumerate(clases):
        sub = df[df.clase == c]
        for i, ilum in enumerate(["alta", "baja"]):
            s = sub[sub.iluminacion == ilum] if (sub.iluminacion == ilum).any() else sub
            im = imgs[s.iloc[0].ruta]
            axs[i, j].imshow(pixelar(im) if args.anonimizar and c != desc else im, cmap="gray")
            axs[i, j].axis("off")
            if i == 0:
                axs[i, j].set_title(c, fontsize=7)
    fig.suptitle("Muestras por clase (fila 1: luz alta, fila 2: luz baja)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "muestras_por_clase.png", dpi=150)
    plt.close(fig)

    # --- histogramas por iluminación y nitidez ---
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    for ilum, g in df[df.clase != desc].groupby("iluminacion"):
        h = np.mean([cv2.calcHist([imgs[r]], [0], None, [64], [0, 256]).ravel() / imgs[r].size
                     for r in g.ruta[:400]], axis=0)
        a1.plot(np.linspace(0, 255, 64), h, label=f"luz {ilum} (media {g.intensidad_media.mean():.0f})")
    a1.set_title("Histograma de intensidad medio (crudo)")
    a1.set_xlabel("nivel de gris")
    a1.legend()
    df[df.clase != desc].boxplot(column="nitidez", by="distancia", ax=a2)
    a2.set_title("Nitidez (varianza del Laplaciano)")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(out / "histogramas_iluminacion.png", dpi=150)
    plt.close(fig)

    # --- 4.5 antes / después del preprocesamiento ---
    # Con --anonimizar se usa un rostro de la clase DESCONOCIDO (dataset público) para que
    # ninguna representación (wavelet, LBP, HOG) revele a un estudiante; si no hay, se pixela todo.
    if args.anonimizar and (df.clase == desc).any():
        ejemplo, pixelar_todo = df[df.clase == desc].iloc[0], False
    else:
        ejemplo = df[(df.clase != desc) & (df.iluminacion == "baja")]
        ejemplo = ejemplo.iloc[0] if len(ejemplo) else df.iloc[0]
        pixelar_todo = args.anonimizar
    crudo = cv2.resize(imgs[ejemplo.ruta], (cfg["imagen"]["tamano"],) * 2, interpolation=cv2.INTER_AREA)
    mediana = cv2.medianBlur(crudo, cfg["imagen"]["mediana_ksize"])
    final = preprocesar_cfg(imgs[ejemplo.ruta], cfg)
    vis = (lambda im: pixelar(np.asarray(im, dtype=np.float32)) if pixelar_todo else im)
    fig, axs = plt.subplots(2, 3, figsize=(9, 5.5))
    for j, (t, im) in enumerate([("crudo", crudo), ("mediana 3x3", mediana), ("mediana + CLAHE", final)]):
        axs[0, j].imshow(vis(im), cmap="gray", vmin=0, vmax=255)
        axs[0, j].set_title(t)
        axs[0, j].axis("off")
        axs[1, j].hist(im.ravel(), bins=64, range=(0, 255), color="#3b6ea5")
        axs[1, j].set_title(f"media {im.mean():.0f} · desv {im.std():.0f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "preprocesamiento_antes_despues.png", dpi=150)
    plt.close(fig)

    # --- 4.6 representaciones y descriptores ---
    _, hog_img = hog(final, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    wav = rep_wavelet(final)
    paneles = [("preprocesada", vis(final)), ("log |FFT| (Hann)", espectro_fft(final)),
               ("LBP uniforme P=8 R=1", vis(mapa_lbp(final))), ("HOG 9 orient. 8x8", vis(hog_img)),
               ("db4: aproximación", vis(wav[..., 0])), ("db4: detalles H+V", vis(wav[..., 1]))]
    fig, axs = plt.subplots(1, 6, figsize=(15, 2.9))
    for ax, (t, im) in zip(axs, paneles):
        ax.imshow(im, cmap="gray" if "FFT" not in t else "magma")
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "representaciones.png", dpi=150)
    plt.close(fig)

    est = df[df.clase != desc]
    espectros = {ilum: np.mean([espectro_fft(preprocesar_cfg(imgs[r], cfg)) for r in g.ruta[:300]], axis=0)
                 for ilum, g in est.groupby("iluminacion")}
    fig, axs = plt.subplots(1, len(espectros) + 1, figsize=(4 * (len(espectros) + 1), 3.5))
    for ax, (ilum, E) in zip(axs, espectros.items()):
        ax.imshow(E, cmap="magma")
        ax.set_title(f"log|FFT| promedio — luz {ilum}", fontsize=9)
        ax.axis("off")
    if len(espectros) == 2:
        dif = espectros["alta"] - espectros["baja"]
        im = axs[-1].imshow(dif, cmap="coolwarm", vmin=-np.abs(dif).max(), vmax=np.abs(dif).max())
        axs[-1].set_title("diferencia alta − baja", fontsize=9)
        fig.colorbar(im, ax=axs[-1], fraction=0.046)
    axs[-1].axis("off")
    fig.tight_layout()
    fig.savefig(out / "espectro_promedio.png", dpi=150)
    plt.close(fig)
    print(f"\nFiguras en {out}")


if __name__ == "__main__":
    main()
