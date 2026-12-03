"""Reescribe las rutas absolutas de artefactos en mlflow.db tras mover el proyecto
(p. ej. entrenar en Colab en /content/asistencia-facial-aula y copiar mlflow.db + mlruns/ a la PC).

  python scripts/reubicar_mlflow.py --desde /content/asistencia-facial-aula
"""
import argparse
import sqlite3
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--desde", required=True, help="Raíz antigua del proyecto")
ap.add_argument("--hacia", default=str(RAIZ), help="Raíz nueva (por defecto, este repositorio)")
args = ap.parse_args()
desde, hacia = args.desde.rstrip("/"), Path(args.hacia).as_posix().rstrip("/")
con = sqlite3.connect(RAIZ / "mlflow.db")
cambios = 0
for tabla, col in [("experiments", "artifact_location"), ("runs", "artifact_uri"),
                   ("model_versions", "source"), ("model_versions", "storage_location"),
                   ("logged_models", "artifact_location")]:
    try:
        cur = con.execute(f"UPDATE {tabla} SET {col} = REPLACE({col}, ?, ?) WHERE {col} LIKE ?",
                          (desde, hacia, f"%{desde}%"))
        cambios += cur.rowcount
    except sqlite3.OperationalError:
        pass  # columna/tabla inexistente en esta versión de MLflow
con.commit()
print(f"{cambios} rutas actualizadas: {desde} → {hacia}")
