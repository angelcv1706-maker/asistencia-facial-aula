"""Representaciones de un rostro como vector (Ruta B).

Una representación se nombra con un identificador:

Descriptores clásicos (sobre gris 112x112 con mediana + CLAHE), luego StandardScaler → PCA (95 %
de varianza) → normalización L2. El escalado y la PCA se ajustan SOLO con el conjunto de
entrenamiento (fotos de registro + identidades externas de entrenamiento):
  pixeles          intensidades a 32x32 (1 024)
  fft_baja         log-magnitud de la FFT 2D (ventana de Hann), bloque central 16x16 = bajas frecuencias (256)
  wavelet_rejilla  energía de las 4 subbandas db4 (nivel 1) en una rejilla 4x4 (64)
  lbp              histogramas LBP uniformes en rejilla 4x4 (160)
  hog              HOG 9 orientaciones, celdas 8x8 (6 084)
  hog_lbp          HOG + LBP concatenados: BASELINE (6 244)

Redes profundas PREENTRENADAS, sin reentrenar, con distintas entradas: "<red>:<entrada>"
  red:     facenet   InceptionResnetV1 entrenada para identidad facial en VGGFace2 (512-d)
           resnet18  ResNet18 de ImageNet, salida del global average pooling (512-d)
  entrada: imagen        recorte a color 160x160
           imagen_clahe  gris + mediana + CLAHE, replicado a 3 canales
           fft           mapa log|FFT| (Hann) del gris preprocesado
           lbp           mapa LBP uniforme del gris preprocesado
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import joblib
import numpy as np
import pywt

from src.datos.preprocesamiento import a_gris, preprocesar
from src.datos.representaciones import (espectro_fft, rep_fft, rep_lbp, vector_hog, vector_lbp)

CLASICAS = ("pixeles", "fft_baja", "wavelet_rejilla", "lbp", "hog", "hog_lbp")
REDES = ("facenet", "resnet18")
ENTRADAS = ("imagen", "imagen_clahe", "fft", "lbp")
TAM_RED = 160

_MODELOS: dict = {}  # una instancia por proceso (servicio, workers de Spark)


def es_clasica(rep: str) -> bool:
    return ":" not in rep


def _red(nombre: str):
    if nombre not in _MODELOS:
        import torch

        if nombre == "facenet":
            from facenet_pytorch import InceptionResnetV1

            m = InceptionResnetV1(pretrained="vggface2").eval()
        elif nombre == "resnet18":
            from torchvision import models

            m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            m.fc = torch.nn.Identity()
            m.eval()
        else:
            raise ValueError(nombre)
        _MODELOS[nombre] = m
    return _MODELOS[nombre]


# ---------------- descriptores clásicos ----------------

def _wavelet_rejilla(img: np.ndarray, rejilla: int = 4) -> np.ndarray:
    cA, (cH, cV, cD) = pywt.dwt2(img.astype(np.float32) / 255.0, "db4")
    out = []
    for banda in (cA, cH, cV, cD):
        b = np.abs(banda)
        h, w = b.shape
        for i in range(rejilla):
            for j in range(rejilla):
                out.append(b[i * h // rejilla:(i + 1) * h // rejilla, j * w // rejilla:(j + 1) * w // rejilla].mean())
    return np.array(out, dtype=np.float32)


def vector_clasico(gris112: np.ndarray, rep: str) -> np.ndarray:
    if rep == "pixeles":
        return cv2.resize(gris112, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    if rep == "fft_baja":
        E = espectro_fft(gris112)
        c = E.shape[0] // 2
        return E[c - 8:c + 8, c - 8:c + 8].astype(np.float32).ravel()
    if rep == "wavelet_rejilla":
        return _wavelet_rejilla(gris112)
    if rep == "lbp":
        return vector_lbp(gris112)
    if rep == "hog":
        return vector_hog(gris112).astype(np.float32)
    if rep == "hog_lbp":
        return np.concatenate([vector_hog(gris112).astype(np.float32), vector_lbp(gris112)])
    raise ValueError(rep)


# ---------------- entradas de las redes ----------------

def entrada_red(bgr: np.ndarray, entrada: str, img_cfg: dict) -> np.ndarray:
    """Devuelve HxWx3 float32 en [0, 1] a 160x160."""
    if entrada == "imagen":
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        return cv2.resize(rgb, (TAM_RED, TAM_RED), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    g = preprocesar(a_gris(bgr), TAM_RED, img_cfg["mediana_ksize"], img_cfg["clahe_clip"], img_cfg["clahe_tile"])
    if entrada == "imagen_clahe":
        m = g.astype(np.float32) / 255.0
    elif entrada == "fft":
        m = rep_fft(g)[..., 0]
    elif entrada == "lbp":
        m = rep_lbp(g)[..., 0]
    else:
        raise ValueError(entrada)
    return np.repeat(m[..., None], 3, axis=-1)


def _normalizar_para(red: str, x: np.ndarray) -> np.ndarray:
    if red == "facenet":   # normalización con la que se entrenaron los pesos de facenet-pytorch
        return (x * 255.0 - 127.5) / 128.0
    media = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    return (x - media) / std


class Vectorizador:
    """Convierte recortes de rostro (BGR, cualquier tamaño) en vectores L2-normalizados."""

    def __init__(self, rep: str, img_cfg: dict):
        self.rep = rep
        self.img_cfg = img_cfg
        self.escala = None
        self.pca = None
        if not es_clasica(rep):
            self.red, self.entrada = rep.split(":")
            assert self.red in REDES and self.entrada in ENTRADAS, rep

    # --- vectores sin normalizar ---
    def crudos(self, rostros: list[np.ndarray], lote: int = 64) -> np.ndarray:
        if not rostros:
            return np.zeros((0, 1), np.float32)
        if es_clasica(self.rep):
            c = self.img_cfg
            return np.stack([vector_clasico(preprocesar(r, c["tamano"], c["mediana_ksize"], c["clahe_clip"],
                                                        c["clahe_tile"]), self.rep) for r in rostros])
        import torch

        modelo = _red(self.red)
        salidas = []
        with torch.inference_mode():
            for i in range(0, len(rostros), lote):
                x = np.stack([_normalizar_para(self.red, entrada_red(r, self.entrada, self.img_cfg))
                              for r in rostros[i:i + lote]])
                salidas.append(modelo(torch.from_numpy(x.transpose(0, 3, 1, 2)).float()).numpy())
        return np.concatenate(salidas).astype(np.float32)

    # --- ajuste (solo descriptores clásicos) ---
    def ajustar(self, X: np.ndarray, semilla: int = 42) -> "Vectorizador":
        if es_clasica(self.rep):
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler

            self.escala = StandardScaler().fit(X)
            self.pca = PCA(n_components=0.95, svd_solver="full", random_state=semilla).fit(self.escala.transform(X))
        return self

    def transformar(self, X: np.ndarray) -> np.ndarray:
        if self.escala is not None:
            X = self.pca.transform(self.escala.transform(X))
        X = X.astype(np.float32)
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

    def vectorizar(self, rostros: list[np.ndarray]) -> np.ndarray:
        return self.transformar(self.crudos(rostros))

    @property
    def dimension(self) -> int | None:
        return int(self.pca.n_components_) if self.pca is not None else None

    def guardar(self, carpeta: Path) -> None:
        if self.escala is not None:
            joblib.dump({"escala": self.escala, "pca": self.pca}, Path(carpeta) / "proyeccion.joblib")

    def cargar(self, carpeta: Path) -> "Vectorizador":
        p = Path(carpeta) / "proyeccion.joblib"
        if p.exists():
            d = joblib.load(p)
            self.escala, self.pca = d["escala"], d["pca"]
        return self


def vectores_crudos_dataset(rutas: list[str], rep: str, raiz: Path, img_cfg: dict,
                            cache: Path | None = None) -> np.ndarray:
    """Vectores crudos de una lista de recortes guardados, con caché en disco (las redes tardan)."""
    clave = hashlib.md5(("|".join(rutas) + rep + str(sorted(img_cfg.items()))).encode()).hexdigest()[:16]
    archivo = None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        archivo = cache / f"{rep.replace(':', '-')}_{clave}.npy"
        if archivo.exists():
            return np.load(archivo)
    rostros = [cv2.imread(str(raiz / r)) for r in rutas]
    faltan = [r for r, im in zip(rutas, rostros) if im is None]
    if faltan:
        raise FileNotFoundError(f"No se pudieron leer {len(faltan)} imágenes, p. ej. {faltan[0]}")
    torch_hilos = os.environ.get("TORCH_HILOS")
    if torch_hilos:
        import torch

        torch.set_num_threads(int(torch_hilos))
    X = Vectorizador(rep, img_cfg).crudos(rostros)
    if archivo is not None:
        np.save(archivo, X)
    return X
