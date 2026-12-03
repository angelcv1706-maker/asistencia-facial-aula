"""Representaciones de entrada para la Ruta B (monomodal con análisis espectral profundo).

Todas reciben la imagen preprocesada (uint8, HxW) y devuelven float32 en [0, 1] con forma
HxWxC (C = 1 o 3). Luego `a_tensor` las lleva al formato que espera la red preentrenada.

- imagen : la propia imagen preprocesada (dominio espacial).
- fft    : log-magnitud del espectro 2D centrado. Se aplica ventana de Hann antes de la FFT
           para atenuar la discontinuidad de los bordes (que si no aparece como una cruz
           brillante en el espectro y no tiene relación con el rostro). La magnitud descarta
           la fase, es decir, la información de *posición* de las estructuras.
- lbp    : mapa Local Binary Pattern uniforme (P=8, R=1): textura local invariante a cambios
           monótonos de iluminación.
- wavelet: DWT 2D Daubechies db4, nivel 1 → 3 canales: aproximación (bajas frecuencias),
           magnitud de detalles horizontal+vertical y detalle diagonal (altas frecuencias).
"""
from __future__ import annotations

import cv2
import numpy as np
import pywt
from skimage.feature import hog, local_binary_pattern

REPRESENTACIONES = ("imagen", "fft", "lbp", "wavelet")
MEDIA_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _minmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-8 else (x - lo) / (hi - lo)


def espectro_fft(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32) / 255.0
    h, w = f.shape
    ventana = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2((f - f.mean()) * ventana))
    return np.log1p(np.abs(F))


def rep_fft(img: np.ndarray) -> np.ndarray:
    return _minmax(espectro_fft(img))[..., None]


def mapa_lbp(img: np.ndarray, P: int = 8, R: int = 1) -> np.ndarray:
    return local_binary_pattern(img, P, R, method="uniform")


def rep_lbp(img: np.ndarray, P: int = 8, R: int = 1) -> np.ndarray:
    return (mapa_lbp(img, P, R) / (P + 1)).astype(np.float32)[..., None]


def rep_wavelet(img: np.ndarray, wavelet: str = "db4") -> np.ndarray:
    h, w = img.shape
    cA, (cH, cV, cD) = pywt.dwt2(img.astype(np.float32) / 255.0, wavelet)
    canales = [cA, np.sqrt(cH ** 2 + cV ** 2), np.abs(cD)]
    canales = [_minmax(cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)) for c in canales]
    return np.stack(canales, axis=-1)


def representar(img: np.ndarray, nombre: str) -> np.ndarray:
    if nombre == "imagen":
        return (img.astype(np.float32) / 255.0)[..., None]
    if nombre == "fft":
        return rep_fft(img)
    if nombre == "lbp":
        return rep_lbp(img)
    if nombre == "wavelet":
        return rep_wavelet(img)
    raise ValueError(f"Representación desconocida: {nombre}. Opciones: {REPRESENTACIONES}")


def a_tensor(rep: np.ndarray):
    """[0,1] HxWxC → tensor 3xHxW estandarizado con estadísticas de ImageNet.

    La red está preentrenada en ImageNet, así que todas las representaciones se escalan a
    [0, 1] (un único escalado, nunca dos) y luego se estandarizan con la media/desviación con
    la que se entrenó la red, para que la distribución de activaciones de las primeras capas
    sea la esperada. Representaciones de 1 canal se replican a 3.
    """
    import torch

    if rep.shape[-1] == 1:
        rep = np.repeat(rep, 3, axis=-1)
    rep = (rep - MEDIA_IMAGENET) / STD_IMAGENET
    return torch.from_numpy(np.ascontiguousarray(rep.transpose(2, 0, 1))).float()


# ---------- Descriptores clásicos para el baseline ----------

def vector_hog(img: np.ndarray, orientaciones=9, celda=8, bloque=2) -> np.ndarray:
    return hog(img, orientations=orientaciones, pixels_per_cell=(celda, celda),
               cells_per_block=(bloque, bloque), block_norm="L2-Hys", feature_vector=True)


def vector_lbp(img: np.ndarray, P=8, R=1, rejilla=4) -> np.ndarray:
    """Histogramas LBP uniformes concatenados por celdas (Ahonen et al., 2006): conserva la
    distribución espacial de texturas (ojos, nariz, boca) que un histograma global perdería."""
    m = mapa_lbp(img, P, R)
    n_bins = P + 2
    h, w = m.shape
    hs, ws = h // rejilla, w // rejilla
    hists = []
    for i in range(rejilla):
        for j in range(rejilla):
            bloque = m[i * hs:(i + 1) * hs, j * ws:(j + 1) * ws]
            hist, _ = np.histogram(bloque, bins=n_bins, range=(0, n_bins))
            hists.append(hist / max(1, bloque.size))
    return np.concatenate(hists).astype(np.float32)


def descriptores_clasicos(img: np.ndarray, cfg_base: dict) -> np.ndarray:
    h, l = cfg_base["hog"], cfg_base["lbp"]
    return np.concatenate([vector_hog(img, h["orientaciones"], h["celda"], h["bloque"]),
                           vector_lbp(img, l["P"], l["R"], l["rejilla"])])
