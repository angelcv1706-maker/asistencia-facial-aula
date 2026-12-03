"""Dataset de PyTorch y aumento de datos (solo entrenamiento).

Orden: recorte guardado → [aumento, solo train] → preprocesamiento (mediana + CLAHE + resize)
→ representación (imagen / fft / lbp / wavelet) → tensor normalizado.

El aumento se aplica ANTES del preprocesamiento porque simula variaciones de captura
(pose, iluminación, enfoque), mientras que el preprocesamiento es el mismo paso determinista
que se ejecuta en producción.

Transformaciones válidas para rostros:
- Volteo horizontal: la identidad facial es aproximadamente simétrica (válido).
- Rotación ±10° y escala 0.9–1.1: inclinación de cabeza y distancia a la cámara.
- Brillo/contraste: cambios de luz del aula a lo largo del día.
- Desenfoque gaussiano ocasional: estudiantes lejos de la cámara o en movimiento.
NO se usa volteo vertical (un rostro invertido no ocurre en el aula).
"""
from __future__ import annotations

import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.datos.preprocesamiento import preprocesar_cfg
from src.datos.representaciones import a_tensor, representar
from src.utils import ruta


def aumentar(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    ang = random.uniform(-10, 10)
    esc = random.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, esc)
    M[:, 2] += [random.uniform(-0.05, 0.05) * w, random.uniform(-0.05, 0.05) * h]
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    alfa, beta = random.uniform(0.7, 1.3), random.uniform(-30, 30)
    img = cv2.convertScaleAbs(img, alpha=alfa, beta=beta)
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (5, 5), random.uniform(0.5, 1.5))
    return img


class DatasetRostros(Dataset):
    def __init__(self, df: pd.DataFrame, clases: list[str], representacion: str, cfg: dict,
                 entrenamiento: bool = False):
        self.df = df.reset_index(drop=True)
        self.idx = {c: i for i, c in enumerate(clases)}
        self.rep = representacion
        self.cfg = cfg
        self.train = entrenamiento
        self.raiz = ruta(cfg["rutas"]["raw"])

    def __len__(self):
        return len(self.df)

    def cargar(self, i: int) -> np.ndarray:
        img = cv2.imread(str(self.raiz / self.df.loc[i, "ruta"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.df.loc[i, "ruta"])
        return img

    def __getitem__(self, i: int):
        img = self.cargar(i)
        if self.train:
            img = aumentar(img)
        img = preprocesar_cfg(img, self.cfg)
        x = a_tensor(representar(img, self.rep))
        y = self.idx[self.df.loc[i, "clase"]]
        return x, torch.tensor(y, dtype=torch.long)


def cargar_particion(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(ruta(cfg["rutas"]["particion"]))
    desc = cfg["clase_desconocido"]
    estudiantes = sorted(c for c in df["clase"].unique() if c != desc)
    clases = estudiantes + ([desc] if desc in set(df["clase"]) else [])
    return df, clases
