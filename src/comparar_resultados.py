"""Construye las tablas de las secciones 5.3 (Ruta B) y 6.2 a partir de MLflow.

  python -m src.comparar_resultados

Agrupa las corridas por (tipo, arquitectura, representación) y reporta media ± desviación
estándar sobre semillas. La selección del modelo final se hace por val_f1_macro (nunca test).
"""
from __future__ import annotations

import pandas as pd

from src.utils import cargar_config, configurar_mlflow, ruta


def tabla_runs(mlflow, experimento: str) -> pd.DataFrame:
    df = mlflow.search_runs(experiment_names=[experimento])
    if df.empty:
        raise SystemExit("No hay corridas en MLflow")
    return df


def fmt(media, std):
    return f"{media:.3f}" if pd.isna(std) or std == 0 else f"{media:.3f} ± {std:.3f}"


def main():
    cfg = cargar_config()
    mlflow = configurar_mlflow(cfg)
    df = tabla_runs(mlflow, cfg["mlflow"]["experimento"])
    cols = {"tags.tipo": "tipo", "tags.arquitectura": "arquitectura", "tags.representacion": "representacion"}
    df = df.rename(columns=cols)
    metr = ["metrics.val_final_f1_macro", "metrics.test_acc", "metrics.test_f1_macro",
            "metrics.test_precision_macro", "metrics.test_recall_macro",
            "metrics.test_tasa_falsa_aceptacion", "metrics.test_latencia_ms_mediana",
            "metrics.latencia_ms_muestra"]
    for c in metr:
        if c not in df:
            df[c] = float("nan")
    g = df.groupby(["tipo", "arquitectura", "representacion"])
    agg = g[metr].agg(["mean", "std"])
    agg["n_semillas"] = g.size()
    filas = []
    for idx, r in agg.iterrows():
        lat = r[("metrics.test_latencia_ms_mediana", "mean")]
        if pd.isna(lat):
            lat = r[("metrics.latencia_ms_muestra", "mean")]
        filas.append({"Modelo": f"{idx[1]} · {idx[2]}" if idx[0] != "baseline" else "HOG+LBP+SVM (baseline)",
                      "Semillas": int(r["n_semillas"].iloc[0] if hasattr(r["n_semillas"], "iloc") else r["n_semillas"]),
                      "F1 val": fmt(r[("metrics.val_final_f1_macro", "mean")], r[("metrics.val_final_f1_macro", "std")]),
                      "Exactitud test": fmt(r[("metrics.test_acc", "mean")], r[("metrics.test_acc", "std")]),
                      "Precisión macro": fmt(r[("metrics.test_precision_macro", "mean")], None),
                      "Recall macro": fmt(r[("metrics.test_recall_macro", "mean")], None),
                      "F1 macro test": fmt(r[("metrics.test_f1_macro", "mean")], r[("metrics.test_f1_macro", "std")]),
                      "Falsa aceptación": fmt(r[("metrics.test_tasa_falsa_aceptacion", "mean")], None),
                      "Latencia ms": f"{lat:.1f}" if not pd.isna(lat) else "—",
                      "_val": r[("metrics.val_final_f1_macro", "mean")]})
    tabla = pd.DataFrame(filas).sort_values("_val", ascending=False)
    mejor = tabla[~tabla.Modelo.str.contains("baseline")].head(1)
    tabla = tabla.drop(columns="_val")
    out = ruta(cfg["rutas"]["figuras"])
    out.mkdir(exist_ok=True)
    tabla.to_csv(out / "tabla_comparativa.csv", index=False)
    (out / "tabla_comparativa.md").write_text(tabla.to_markdown(index=False), encoding="utf-8")
    print(tabla.to_string(index=False))
    if not mejor.empty:
        print(f"\nSeleccionado por F1 de VALIDACIÓN: {mejor.iloc[0]['Modelo']}")


if __name__ == "__main__":
    main()
