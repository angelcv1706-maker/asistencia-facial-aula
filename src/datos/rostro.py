"""Detección y recorte de rostros.

- mtcnn (por defecto): red en cascada de Zhang et al. (2016), implementación de facenet-pytorch con
  los pesos incluidos en el paquete. Es el detector con el que se preparan los rostros para FaceNet,
  encuentra varios rostros por frame (el aula completa) y tolera giros de cabeza.
- haar: Viola-Jones de OpenCV. Más rápido, pero solo rostros frontales.
- En ambos casos, si se permite y no se encontró rostro, se prueba el Haar de PERFIL (también sobre
  la imagen volteada): las fotos de registro incluyen perfiles izquierdo y derecho.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class DetectorRostros:
    def __init__(self, metodo: str = "mtcnn", min_tamano: int = 40, prob_min: float = 0.90):
        self.metodo = metodo
        self.min_tamano = min_tamano
        self.prob_min = prob_min
        base = Path(cv2.data.haarcascades)
        self._frontal = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
        self._perfil = cv2.CascadeClassifier(str(base / "haarcascade_profileface.xml"))
        if self._frontal.empty() or self._perfil.empty():
            raise RuntimeError("No se encontraron los Haar de OpenCV (use opencv 4.x, no 5.x)")
        self._mtcnn = None
        if metodo == "mtcnn":
            from facenet_pytorch import MTCNN

            self._mtcnn = MTCNN(keep_all=True, min_face_size=min_tamano, device="cpu",
                                select_largest=False, post_process=False)
        self.ultima_pose = None

    def _haar(self, clasif, gris):
        return [tuple(int(v) for v in c) for c in clasif.detectMultiScale(
            gris, scaleFactor=1.1, minNeighbors=5, minSize=(self.min_tamano, self.min_tamano))]

    @staticmethod
    def pose_desde_puntos(pts) -> str:
        """Pose aproximada (giro horizontal) con los 5 puntos de MTCNN: dónde cae la nariz entre
        los dos ojos. r≈0.5 frontal; r cerca de 0 o 1 la cabeza está girada hacia un lado."""
        (xi, _), (xd, _), (xn, _) = pts[0], pts[1], pts[2]
        sep = xd - xi
        if sep <= 1e-6:
            return "perfil"
        r = (xn - xi) / sep
        if 0.30 <= r <= 0.70:
            return "frontal"
        if 0.0 <= r <= 1.0:
            return "tres_cuartos"
        return "perfil"

    def _detectar_mtcnn(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cajas, probs, puntos = self._mtcnn.detect(rgb, landmarks=True)
        if cajas is None:
            return []
        out = []
        for (x1, y1, x2, y2), p, pts in zip(cajas, probs, puntos):
            if p is not None and p >= self.prob_min:
                out.append(((int(x1), int(y1), int(x2 - x1), int(y2 - y1)), self.pose_desde_puntos(pts)))
        return out

    def detectar(self, bgr: np.ndarray, permitir_perfil: bool = False,
                 lado_max: int = 1024) -> list[tuple[int, int, int, int]]:
        """Cajas (x, y, w, h) en coordenadas de la imagen original, de mayor a menor área.
        Las fotos grandes del celular (12 MP) se reducen antes de detectar."""
        h0, w0 = bgr.shape[:2]
        esc = min(1.0, lado_max / max(h0, w0))
        img = cv2.resize(bgr, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA) if esc < 1 else bgr
        self.ultima_pose = "frontal"
        if self.metodo == "mtcnn":
            con_pose = sorted(self._detectar_mtcnn(img), key=lambda cp: cp[0][2] * cp[0][3], reverse=True)
            cajas = [c for c, _ in con_pose]
            if con_pose:
                self.ultima_pose = con_pose[0][1]  # pose del rostro más grande
        else:
            cajas = self._haar(self._frontal, cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
        if not cajas and permitir_perfil:
            gris = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            cajas = self._haar(self._perfil, gris)
            if not cajas:
                W = gris.shape[1]
                cajas = [(W - x - w, y, w, h) for (x, y, w, h) in self._haar(self._perfil, cv2.flip(gris, 1))]
            self.ultima_pose = "perfil"
        cajas = [tuple(int(round(v / esc)) for v in c) for c in cajas]
        cajas = [c for c in cajas if c[2] >= self.min_tamano and c[3] >= self.min_tamano]
        if not cajas:
            self.ultima_pose = None
        return sorted(cajas, key=lambda c: c[2] * c[3], reverse=True)


def recortar(img: np.ndarray, caja, margen: float = 0.2, tamano: int | None = None) -> np.ndarray:
    """Recorte cuadrado centrado en la caja, con margen; si toca un borde se rellena por reflejo
    para no deformar el rostro al redimensionar."""
    x, y, w, h = caja
    lado = int(max(w, h) * (1 + 2 * margen))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = cx - lado // 2, cy - lado // 2
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x0 + lado - W, y0 + lado - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0 = x0 + pad, y0 + pad
    rec = img[y0:y0 + lado, x0:x0 + lado]
    if tamano:
        rec = cv2.resize(rec, (tamano, tamano), interpolation=cv2.INTER_AREA)
    return rec


def nitidez(img: np.ndarray) -> float:
    """Varianza del Laplaciano: valores bajos = imagen movida o desenfocada."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())


def crear_detector(cfg: dict) -> DetectorRostros:
    d = cfg["deteccion"]
    return DetectorRostros(d["metodo"], d["min_tamano"], d.get("prob_min", 0.90))
