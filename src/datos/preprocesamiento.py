"""Preprocesamiento determinista del recorte facial (idéntico en entrenamiento y despliegue).

1. Escala de grises: el color depende fuertemente de la temperatura de color de los
   fluorescentes / luz solar del aula y no aporta identidad de forma robusta.
2. Filtro de mediana 3x3: elimina el ruido impulsivo del sensor de la webcam en baja luz sin
   difuminar bordes (ojos, cejas, boca), a diferencia del filtro gaussiano.
3. CLAHE: el aula tiene iluminación lateral (ventanas) que deja media cara en sombra; la
   ecualización adaptativa por bloques corrige contraste local sin sobresaturar zonas claras.
4. Redimensionamiento a la entrada de la red (INTER_AREA evita aliasing al reducir).
"""
from __future__ import annotations

import cv2
import numpy as np


def a_gris(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def preprocesar(img: np.ndarray, tamano: int = 112, ksize: int = 3, clip: float = 2.0,
                tile: int = 8) -> np.ndarray:
    gris = a_gris(img)
    if ksize and ksize > 1:
        gris = cv2.medianBlur(gris, ksize)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    gris = clahe.apply(gris)
    return cv2.resize(gris, (tamano, tamano), interpolation=cv2.INTER_AREA)


def preprocesar_cfg(img: np.ndarray, cfg: dict) -> np.ndarray:
    c = cfg["imagen"]
    return preprocesar(img, c["tamano"], c["mediana_ksize"], c["clahe_clip"], c["clahe_tile"])
