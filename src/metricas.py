"""Métricas, umbral de rechazo (conjunto abierto) y figuras compartidas."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)


def aplicar_umbral(probs: np.ndarray, umbral: float, idx_desc: int | None) -> np.ndarray:
    """argmax, pero si la confianza < umbral la predicción pasa a DESCONOCIDO.
    Esto cubre a personas ajenas que no se parecen a ningún rostro de la clase DESCONOCIDO."""
    pred = probs.argmax(1)
    if idx_desc is not None:
        pred = np.where(probs.max(1) < umbral, idx_desc, pred)
    return pred


def metricas(y: np.ndarray, pred: np.ndarray, idx_desc: int | None = None) -> dict:
    out = {
        "acc": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
    }
    if idx_desc is not None:
        desc, conocidos = y == idx_desc, y != idx_desc
        # Falsa aceptación: un ajeno marcado como estudiante → asistencia falsa (error más grave)
        out["tasa_falsa_aceptacion"] = float((pred[desc] != idx_desc).mean()) if desc.any() else float("nan")
        # Falso rechazo: un estudiante presente marcado como desconocido → falta injusta
        out["tasa_falso_rechazo"] = float((pred[conocidos] == idx_desc).mean()) if conocidos.any() else float("nan")
    return {k: float(v) for k, v in out.items()}


def calibrar_umbral(y: np.ndarray, probs: np.ndarray, idx_desc: int | None) -> float:
    """Elige en VALIDACIÓN el umbral que maximiza el F1 macro de la decisión final."""
    if idx_desc is None:
        return 0.0
    mejores = [(f1_score(y, aplicar_umbral(probs, u, idx_desc), average="macro", zero_division=0), -u, u)
               for u in np.round(np.arange(0.0, 0.96, 0.05), 2)]
    return float(max(mejores)[2])


def figura_confusion(y, pred, clases, ruta_png, titulo="Matriz de confusión (normalizada por fila)"):
    cm = confusion_matrix(y, pred, labels=range(len(clases)), normalize="true")
    n = len(clases)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.45), max(5, n * 0.4)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), clases, rotation=90, fontsize=7)
    ax.set_yticks(range(n), clases, fontsize=7)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    if n <= 25:
        for i in range(n):
            for j in range(n):
                if cm[i, j] >= 0.01:
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)
    return cm


def figura_curvas(historial: list[dict], ruta_png):
    ep = [h["epoca"] for h in historial]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.plot(ep, [h["train_loss"] for h in historial], label="entrenamiento")
    a1.plot(ep, [h["val_loss"] for h in historial], label="validación")
    a1.set_title("Pérdida (entropía cruzada)")
    a1.set_xlabel("época")
    a1.legend()
    a2.plot(ep, [h["train_f1_macro"] for h in historial], label="entrenamiento")
    a2.plot(ep, [h["val_f1_macro"] for h in historial], label="validación")
    a2.set_title("F1 macro")
    a2.set_xlabel("época")
    a2.legend()
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)
