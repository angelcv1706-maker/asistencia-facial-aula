"""Registro y promoción del modelo en MLflow Model Registry.

  # 1) registrar la mejor corrida (por F1 de validación) con alias "candidato"
  python -m src.registrar_modelo registrar
  # 2) tras medir la latencia en el contenedor, promover si cumple el criterio
  python -m src.registrar_modelo promover --version 1 --latencia-p95 85.3 --exportar-local

Criterio de promoción (configs/config.yaml → mlflow.criterio_promocion):
  DIR de prueba ≥ test_dir_min  Y  FAR de prueba ≤ test_far_max  Y  latencia p95 en el contenedor
  ≤ latencia_p95_ms_max. Lo que se versiona es el sistema completo: representación + galería + τ.

Nota: desde MLflow 2.9 los "stages" (Staging/Production) están obsoletos y se reemplazan por
alias. Aquí "candidato" cumple el rol de Staging y "produccion" el de Production. El servicio
resuelve models:/asistencia-facial@produccion, así que una promoción no exige reconstruir la
imagen Docker.
"""
from __future__ import annotations

import argparse
import shutil

from src.utils import cargar_config, configurar_mlflow, ruta


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="accion", required=True)
    r = sub.add_parser("registrar")
    r.add_argument("--run-id", default=None, help="Por defecto, la mejor corrida profunda por val F1")
    p = sub.add_parser("promover")
    p.add_argument("--version", required=True)
    p.add_argument("--latencia-p95", type=float, required=True, help="ms, medida en el contenedor")
    p.add_argument("--exportar-local", action="store_true",
                   help="Copiar también el modelo a models/produccion (para Docker sin MLflow)")
    args = ap.parse_args()

    cfg = cargar_config()
    mlflow = configurar_mlflow(cfg)
    cliente = mlflow.MlflowClient()
    nombre = cfg["mlflow"]["modelo_registrado"]

    if args.accion == "registrar":
        if args.run_id:
            run_id = args.run_id
        else:
            # La corrida 'sistema' la crea src.galeria evaluar: contiene la galería, τ y la
            # representación elegida en validación (models/seleccion.json), más sus métricas de prueba.
            runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experimento"]],
                                      filter_string="tags.tipo = 'sistema'",
                                      order_by=["start_time DESC"], max_results=1)
            if runs.empty:
                raise SystemExit("No hay corrida 'sistema': ejecute python -m src.galeria evaluar --confirmar-prueba")
            run_id = runs.iloc[0]["run_id"]
        run = cliente.get_run(run_id)
        try:
            cliente.get_registered_model(nombre)
        except mlflow.exceptions.MlflowException:
            cliente.create_registered_model(nombre, description="Reconocimiento facial de asistencia en aula")
        # La versión apunta a los artefactos modelo_final/ (modelo.pth + metadata.json) de la corrida
        mv = cliente.create_model_version(nombre, source=f"{run.info.artifact_uri}/modelo_final",
                                          run_id=run_id, tags={"seleccion": "max DIR de validación (seleccion.json)"})
        cliente.set_registered_model_alias(nombre, "candidato", mv.version)
        cliente.update_model_version(nombre, mv.version, description=(
            f"{run.data.tags.get('representacion')} + galería · τ {run.data.metrics.get('umbral', float('nan')):.4f} · "
            f"test DIR {run.data.metrics.get('test_dir', float('nan')):.3f} · "
            f"test FAR {run.data.metrics.get('test_far', float('nan')):.3f}"))
        print(f"Registrado {nombre} v{mv.version} (run {run_id}) con alias 'candidato'")

    else:
        mv = cliente.get_model_version(nombre, args.version)
        run = cliente.get_run(mv.run_id)
        dir_ = run.data.metrics.get("test_dir")
        far = run.data.metrics.get("test_far")
        crit = cfg["mlflow"]["criterio_promocion"]
        if dir_ is None:
            raise SystemExit("La versión no tiene test_dir: ejecute python -m src.galeria evaluar --confirmar-prueba")
        ok = (dir_ >= crit["test_dir_min"] and far <= crit["test_far_max"]
              and args.latencia_p95 <= crit["latencia_p95_ms_max"])
        cliente.set_model_version_tag(nombre, args.version, "latencia_p95_ms_contenedor", str(args.latencia_p95))
        if not ok:
            raise SystemExit(f"NO cumple el criterio: test DIR {dir_:.3f} (mín {crit['test_dir_min']}), "
                             f"test FAR {far:.3f} (máx {crit['test_far_max']}), "
                             f"p95 {args.latencia_p95} ms (máx {crit['latencia_p95_ms_max']})")
        cliente.set_registered_model_alias(nombre, "produccion", args.version)
        print(f"{nombre} v{args.version} promovido a 'produccion' (test DIR {dir_:.3f}, FAR {far:.3f}, "
              f"p95 {args.latencia_p95} ms)")
        if args.exportar_local:
            from src.inferencia import resolver_modelo

            destino = ruta(cfg["rutas"]["modelos"]) / "produccion"
            shutil.rmtree(destino, ignore_errors=True)
            shutil.copytree(resolver_modelo(f"models:/{nombre}@produccion"), destino)
            print(f"Copiado a {destino}")


if __name__ == "__main__":
    main()
