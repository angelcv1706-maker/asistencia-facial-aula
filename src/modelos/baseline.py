"""Baseline clásico: HOG + LBP por celdas + (StandardScaler → PCA → SVM RBF).

  python -m src.modelos.baseline              # entrena con búsqueda en grilla y registra en MLflow
  python -m src.modelos.baseline --evaluar-prueba   # además evalúa en test (una sola vez, al final)

La búsqueda de C y gamma usa validación cruzada AGRUPADA por sesión (StratifiedGroupKFold):
una validación cruzada normal mezclaría frames consecutivos de una misma sesión entre pliegues
y sobreestimaría el desempeño, igual que la fuga entre train y test.
"""
from __future__ import annotations

import argparse
import time

import cv2
import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.datos.dataset import cargar_particion
from src.datos.preprocesamiento import preprocesar_cfg
from src.datos.representaciones import descriptores_clasicos
from src.metricas import aplicar_umbral, calibrar_umbral, figura_confusion, metricas
from src.utils import cargar_config, configurar_mlflow, guardar_json, hash_commit, ruta


def extraer(df, cfg):
    raiz = ruta(cfg["rutas"]["raw"])
    X = []
    for r in df["ruta"]:
        img = preprocesar_cfg(cv2.imread(str(raiz / r), cv2.IMREAD_GRAYSCALE), cfg)
        X.append(descriptores_clasicos(img, cfg["baseline"]))
    return np.stack(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluar-prueba", action="store_true")
    args = ap.parse_args()
    cfg = cargar_config()
    df, clases = cargar_particion(cfg)
    desc = cfg["clase_desconocido"]
    idx_desc = clases.index(desc) if desc in clases else None
    mapa = {c: i for i, c in enumerate(clases)}
    tr, va = df[df.split == "train"], df[df.split == "val"]
    ytr, yva = tr["clase"].map(mapa).to_numpy(), va["clase"].map(mapa).to_numpy()

    t0 = time.perf_counter()
    Xtr, Xva = extraer(tr, cfg), extraer(va, cfg)
    t_extr = (time.perf_counter() - t0) / (len(tr) + len(va))
    print(f"Descriptores: {Xtr.shape[1]} dimensiones ({t_extr * 1000:.1f} ms/imagen)")

    grupos = tr["id_sesion"].to_numpy()
    min_grupos = tr.groupby("clase")["id_sesion"].nunique().min()
    cv = StratifiedGroupKFold(n_splits=int(max(2, min(5, min_grupos))), shuffle=True,
                              random_state=cfg["semilla"])
    pipe = Pipeline([("escala", StandardScaler()), ("pca", PCA(n_components=0.95, random_state=cfg["semilla"])),
                     ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced",
                                 random_state=cfg["semilla"]))])
    g = cfg["baseline"]["grilla"]
    grid = GridSearchCV(pipe, {"svm__C": g["C"], "svm__gamma": g["gamma"]}, cv=cv,
                        scoring="f1_macro", n_jobs=-1, verbose=1)
    grid.fit(Xtr, ytr, groups=grupos)
    modelo = grid.best_estimator_
    print("Mejores hiperparámetros:", grid.best_params_, "CV F1:", round(grid.best_score_, 4))

    pva = modelo.predict_proba(Xva)
    umbral = calibrar_umbral(yva, pva, idx_desc)
    m_va = metricas(yva, aplicar_umbral(pva, umbral, idx_desc), idx_desc)
    print("Validación:", m_va)

    dir_out = ruta(cfg["rutas"]["modelos"]) / "baseline_hog_lbp_svm"
    dir_out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": modelo, "clases": clases, "umbral": umbral}, dir_out / "baseline.joblib")

    mlflow = configurar_mlflow(cfg)
    with mlflow.start_run(run_name="baseline-hog-lbp-svm") as run:
        mlflow.set_tags({"tipo": "baseline", "representacion": "hog+lbp", "arquitectura": "svm-rbf",
                         "commit": hash_commit()})
        mlflow.log_params({**{k.replace("svm__", ""): v for k, v in grid.best_params_.items()},
                           "dim_descriptor": Xtr.shape[1], "pca_componentes": modelo["pca"].n_components_,
                           "cv": f"StratifiedGroupKFold({cv.n_splits})", "semilla": cfg["semilla"]})
        mlflow.log_metrics({"cv_f1_macro": grid.best_score_, "umbral": umbral,
                            **{f"val_final_{k}": v for k, v in m_va.items()},
                            "t_descriptor_ms": t_extr * 1000})
        if args.evaluar_prueba:
            te = df[df.split == "test"]
            yte = te["clase"].map(mapa).to_numpy()
            t0 = time.perf_counter()
            Xte = extraer(te, cfg)
            pte = modelo.predict_proba(Xte)
            lat = (time.perf_counter() - t0) / len(te) * 1000
            pred = aplicar_umbral(pte, umbral, idx_desc)
            m_te = metricas(yte, pred, idx_desc)
            figura_confusion(yte, pred, clases, dir_out / "confusion_test.png",
                             "Baseline HOG+LBP+SVM — prueba")
            mlflow.log_metrics({**{f"test_{k}": v for k, v in m_te.items()}, "latencia_ms_muestra": lat})
            mlflow.set_tag("test_evaluado", "si")
            guardar_json({"test": m_te, "latencia_ms": lat}, dir_out / "metricas_test.json")
            print("PRUEBA:", m_te, f"latencia {lat:.1f} ms/muestra")
        mlflow.log_artifacts(str(dir_out), artifact_path="baseline")
        print("run_id", run.info.run_id)


if __name__ == "__main__":
    main()
