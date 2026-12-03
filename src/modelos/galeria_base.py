"""Galería de estudiantes y regla de decisión (módulo liviano: solo NumPy).
Lo usan la evaluación (src/galeria.py), el servicio y los workers de Spark."""
from __future__ import annotations

import numpy as np


class Galeria:
    def __init__(self, X: np.ndarray, etiquetas, agregacion: str = "centroide"):
        self.X = X.astype(np.float32)
        self.etq = np.asarray(etiquetas).astype(str)
        self.clases = sorted(set(self.etq.tolist()))
        self.agregacion = agregacion
        self.C = self._centroides(self.X, self.etq)

    def _centroides(self, X, etq):
        C = np.stack([X[etq == c].mean(0) for c in self.clases])
        return C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)

    def puntuar(self, Q: np.ndarray) -> np.ndarray:
        if self.agregacion == "centroide":
            return Q @ self.C.T
        S = Q @ self.X.T
        return np.stack([S[:, self.etq == c].max(1) for c in self.clases], axis=1)

    def puntuar_dejando_fuera(self, i: int) -> np.ndarray:
        """Similitudes de la foto de registro i contra la galería SIN esa foto (leave-one-out)."""
        q = self.X[i]
        if self.agregacion == "centroide":
            C = self.C.copy()
            c = self.clases.index(self.etq[i])
            resto = self.X[(self.etq == self.etq[i]) & (np.arange(len(self.X)) != i)]
            m = resto.mean(0)
            C[c] = m / max(np.linalg.norm(m), 1e-8)
            return q @ C.T
        s = self.X @ q
        s[i] = -np.inf
        return np.array([s[self.etq == c].max() for c in self.clases])

    def guardar(self, archivo):
        np.savez_compressed(archivo, X=self.X, etiquetas=self.etq.astype(str),
                            agregacion=np.array(self.agregacion))

    @classmethod
    def cargar(cls, archivo):
        d = np.load(archivo, allow_pickle=False)
        return cls(d["X"], d["etiquetas"], str(d["agregacion"]))


def decidir(S: np.ndarray, clases: list[str], tau: float, desc: str):
    idx = S.argmax(1)
    sim = S.max(1)
    top1 = np.asarray(clases)[idx]
    aceptado = sim >= tau
    return np.where(aceptado, top1, desc), top1, sim, aceptado


def calibrar_tau(sims_desconocidos: np.ndarray, far: float) -> float:
    """Menor τ que acepta como máximo floor(far·n) desconocidos de validación."""
    s = np.sort(np.asarray(sims_desconocidos))[::-1]
    k = int(np.floor(far * len(s)))
    if k >= len(s):
        return -1.0
    return float(np.nextafter(np.float32(s[k]), np.float32(np.inf)))
