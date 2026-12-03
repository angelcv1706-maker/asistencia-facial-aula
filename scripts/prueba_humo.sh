#!/usr/bin/env bash
# Verifica en ~3 min (CPU) que todo el plan A corre de extremo a extremo con datos SINTÉTICOS
# (7 "personas" x 5 "fotos" + 80 identidades externas). Los números NO significan nada.
# BORRA data/raw, data/splits, data/cache, models/, mlflow.db, mlruns/ y figuras/.
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
read -r -p "Esto BORRA data/raw, models/, mlflow.db, mlruns/ y figuras/. ¿Continuar? [s/N] " r
[[ "$r" == "s" ]] || exit 1
rm -rf data/raw data/splits data/cache models/* mlflow.db mlruns salidas figuras/*
python scripts/generar_datos_sinteticos.py --estudiantes 7 --sesiones 5 --frames 1 --desconocidos 80
python -m src.datos.particion
python -m src.eda --anonimizar
python -m src.galeria comparar --representaciones pixeles fft_baja lbp hog_lbp facenet:imagen facenet:fft facenet:lbp
python -m src.galeria frecuencias
python -m src.galeria evaluar --confirmar-prueba --anonimizar
python -m src.registrar_modelo registrar
python -m pipeline.benchmark_escalabilidad --volumen 200 --particiones 1 2 --volumenes 100 200 --repeticiones 1
echo "PRUEBA DE HUMO OK — ahora borre todo con: rm -rf data/raw data/splits data/cache models/* mlflow.db mlruns figuras/*"
