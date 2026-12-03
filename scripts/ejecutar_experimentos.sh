#!/usr/bin/env bash
# Plan A completo, en el orden correcto (requiere los datos de data/README.md ya importados).
#   bash scripts/ejecutar_experimentos.sh
# Corre en CPU (no hay entrenamiento de redes): unos 10-20 min la primera vez; luego usa la caché.
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
INTEGRANTE=${INTEGRANTE:-equipo}

echo "== 1. Partición: 1 foto sellada por estudiante; DESCONOCIDO por identidad (semilla 42) =="
python -m src.datos.particion

echo "== 2. EDA y figuras de preprocesamiento =="
python -m src.eda --anonimizar

echo "== 3. Ruta B en VALIDACIÓN: todas las representaciones con la misma regla de galería =="
python -m src.galeria comparar --integrante "$INTEGRANTE"

echo "== 4. Análisis espectral: bandas discriminantes y ablación (validación) =="
python -m src.galeria frecuencias

echo "== 5. PRUEBA SELLADA: baseline vs sistema elegido, una sola vez =="
python -m src.galeria evaluar --confirmar-prueba --anonimizar --integrante "$INTEGRANTE"

echo "== 6. Registro en MLflow Model Registry (alias 'candidato') =="
python -m src.registrar_modelo registrar
echo
echo "Siguiente (día 3): levantar el contenedor, medir latencia y promover:"
echo "  python -m servicio.medir_latencia --imagen foto_aula.jpg --n 200"
echo "  python -m src.registrar_modelo promover --version 1 --latencia-p95 <http_p95_ms> --exportar-local"
