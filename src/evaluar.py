"""Evaluación FINAL sobre el conjunto de prueba sellado (una sola vez por modelo).

  python -m src.evaluar --modelo models/resnet18-imagen-s42 --confirmar-prueba

Genera en <modelo>/eval_test/: métricas globales, matriz de confusión, desempeño desagregado
por iluminación / lentes / distancia, mosaico de errores y latencia por muestra. Registra las
métricas test_* en la MISMA corrida de MLflow que entrenó el modelo.
"""
from __future__ import annotations

import argparse
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datos.dataset import DatasetRostros, cargar_particion
from src.metricas import aplicar_umbral, figura_confusion, metricas
from src.modelos.redes import construir_modelo
from src.utils import cargar_config, configurar_mlflow, guardar_json, leer_json, ruta


def desagregado(df: pd.DataFrame, y, pred, idx_desc, ejes=("iluminacion", "lentes", "distancia", "pose")):
    filas = []
    for eje in [e for e in ejes if e in df.columns]:
        for valor, sub in df.groupby(eje):
            if valor == "na":   # identidades externas sin condición registrada
                continue
            ix = sub.index.to_numpy()
            m = metricas(y[ix], pred[ix], idx_desc)
            filas.append({"eje": eje, "condicion": valor, "N": len(ix), "acc": round(m["acc"], 4),
                          "f1_macro": round(m["f1_macro"], 4),
                          "falso_rechazo": round(m["tasa_falso_rechazo"], 4)})
    return pd.DataFrame(filas)


def mosaico_errores(df, y, pred, clases, conf, raiz, ruta_png, n=8, anonimizar=False):
    err = np.where(y != pred)[0]
    if len(err) == 0:
        return 0
    err = err[np.argsort(-conf[err])][:n]  # errores más confiados primero: los más peligrosos
    fig, axs = plt.subplots(1, len(err), figsize=(2.1 * len(err), 2.6), squeeze=False)
    for ax, i in zip(axs[0], err):
        img = cv2.imread(str(raiz / df.loc[i, "ruta"]), cv2.IMREAD_GRAYSCALE)
        if anonimizar:
            img = cv2.resize(cv2.resize(img, (12, 12)), img.shape[::-1], interpolation=cv2.INTER_NEAREST)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"real {clases[y[i]]}\npred {clases[pred[i]]} ({conf[i]:.2f})\n"
                     f"luz {df.loc[i, 'iluminacion']} · lentes {df.loc[i, 'lentes']}", fontsize=6)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=150)
    plt.close(fig)
    return len(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, help="Carpeta con modelo.pth y metadata.json")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--confirmar-prueba", action="store_true",
                    help="Obligatorio para split=test: recuerda que la prueba se usa una sola vez")
    ap.add_argument("--anonimizar", action="store_true", help="Pixelar rostros en las figuras")
    args = ap.parse_args()
    if args.split == "test" and not args.confirmar_prueba:
        raise SystemExit("La prueba está sellada. Use --confirmar-prueba solo para la evaluación final.")

    cfg = cargar_config()
    dir_m = ruta(args.modelo)
    meta = leer_json(dir_m / "metadata.json")
    df, clases = cargar_particion(cfg)
    assert clases == meta["clases"], "Las clases del modelo no coinciden con la partición actual"
    idx_desc = clases.index(meta["clase_desconocido"]) if meta["clase_desconocido"] in clases else None
    sub = df[df.split == args.split].reset_index(drop=True)
    ds = DatasetRostros(sub, clases, meta["representacion"], cfg, entrenamiento=False)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=cfg["entrenamiento"]["num_workers"])

    modelo = construir_modelo(meta["arquitectura"], len(clases), preentrenado=False)
    modelo.load_state_dict(torch.load(dir_m / "modelo.pth", map_location="cpu"))
    modelo.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in dl:
            probs.append(torch.softmax(modelo(x), 1).numpy())
            ys.append(y.numpy())
    probs, y = np.concatenate(probs), np.concatenate(ys)
    pred = aplicar_umbral(probs, meta["umbral"], idx_desc)
    m = metricas(y, pred, idx_desc)
    m_sin_umbral = metricas(y, probs.argmax(1), idx_desc)

    # Latencia por muestra en CPU, lote de 1 (incluye preprocesamiento + representación)
    lat = []
    with torch.no_grad():
        for i in range(min(100, len(ds))):
            t0 = time.perf_counter()
            x, _ = ds[i]
            modelo(x.unsqueeze(0))
            lat.append((time.perf_counter() - t0) * 1000)

    out = dir_m / f"eval_{args.split}"
    out.mkdir(exist_ok=True)
    figura_confusion(y, pred, clases, out / "confusion.png",
                     f"{meta['arquitectura']} · {meta['representacion']} — {args.split}")
    tabla = desagregado(sub, y, pred, idx_desc)
    tabla.to_csv(out / "desagregado.csv", index=False)
    n_err = mosaico_errores(sub, y, pred, clases, probs.max(1), ruta(cfg["rutas"]["raw"]),
                            out / "errores.png", anonimizar=args.anonimizar)
    resumen = {"split": args.split, "N": int(len(y)), "umbral": meta["umbral"], "metricas": m,
               "metricas_sin_umbral": m_sin_umbral, "latencia_ms_mediana": float(np.median(lat)),
               "latencia_ms_p95": float(np.percentile(lat, 95)), "n_errores_mostrados": n_err}
    guardar_json(resumen, out / "resumen.json")
    print(pd.Series(m).round(4).to_string())
    print("\nDesagregado:\n", tabla.to_string(index=False))
    print(f"\nLatencia (modelo en proceso, CPU): mediana {resumen['latencia_ms_mediana']:.1f} ms, "
          f"p95 {resumen['latencia_ms_p95']:.1f} ms")

    mlflow = configurar_mlflow(cfg)
    with mlflow.start_run(run_id=meta["run_id"]):
        p = args.split
        mlflow.log_metrics({**{f"{p}_{k}": v for k, v in m.items()},
                            f"{p}_latencia_ms_mediana": resumen["latencia_ms_mediana"]})
        mlflow.log_artifacts(str(out), artifact_path=f"eval_{p}")
        if p == "test":
            mlflow.set_tag("test_evaluado", "si")


if __name__ == "__main__":
    main()
