# Asistencia facial en aula: Percepción Computacional (ISIA-111)

Sistema que, con la cámara del aula, reconoce a los estudiantes matriculados (registrados con unas pocas
fotos), rechaza a las personas ajenas y entrega al docente la lista de **presentes y ausentes** en tiempo real.

**Plan A: identificación abierta 1:N con galería.** Cada rostro se convierte en un vector (FaceNet
preentrenada en VGGFace2) y se compara con la galería de estudiantes. Si la similitud supera un umbral τ, el
rostro se acepta como ese estudiante; si no, queda como DESCONOCIDO. Registrar a un alumno nuevo es calcular su
vector: no hay que reentrenar nada.

**Ruta B** (monomodal con análisis espectral): con la misma regla de galería se comparan descriptores clásicos
(píxeles, FFT, wavelet, LBP, HOG, HOG+LBP = baseline) y redes preentrenadas (FaceNet y ResNet18) alimentadas
con la imagen, el espectro FFT o el mapa LBP. Pipeline **Kafka + Spark Structured Streaming**, experimentos en
**MLflow**, servicio **FastAPI** en **Docker**. Framework único: **PyTorch**.

## Estructura

```
├── configs/config.yaml            # TODA la configuración (semilla 42, detector, FAR objetivo, criterios)
├── captura/                       # importar_fotos (estudiantes), importar_desconocidos (LFW), video/webcam
├── data/README.md                 # cómo obtener los datos (NO se suben) y protocolo de fotos
├── docs/consentimiento_informado.md
├── notebooks/01_eda · 02_preprocesamiento_senales · 03_baseline_clasico
├── src/
│   ├── datos/                     # detección MTCNN, preprocesamiento, representaciones, partición
│   ├── modelos/extractores.py     # rostro → vector (clásicas, FaceNet, ResNet18)
│   ├── modelos/galeria_base.py    # galería + regla de decisión (liviano: servicio y Spark)
│   ├── galeria.py                 # protocolo: comparar (Ruta B) · evaluar (prueba sellada) · frecuencias
│   ├── registrar_modelo.py · inferencia.py · eda.py
│   └── entrenar.py · evaluar.py   # clasificador ResNet18 cerrado: solo experimento de comparación
├── pipeline/                      # productor Kafka, streaming_job (Spark), benchmark de escalabilidad
├── servicio/                      # FastAPI (/predict, /health, /asistencia/*), interfaz web, Dockerfile
├── scripts/                       # ejecutar_experimentos.sh, prueba_humo.sh
├── docker-compose.yml             # kafka + mlflow + spark-streaming + api
└── figuras/                       # salidas para el informe
```

## Instalación (Python 3.12, sin GPU)

```bash
git clone <repo> && cd asistencia-facial-aula
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps -r requirements-nodeps.txt          # facenet-pytorch (declara versiones viejas; funciona igual)
```
Spark necesita **Java 17 o superior**. En Windows, si Spark local da problemas (`winutils`), use `docker compose`.

Para comprobar que todo funciona con datos sintéticos, corra `bash scripts/prueba_humo.sh` (unos 3 minutos);
luego borre lo que generó.

## Reproducir los resultados

```bash
# 1. Datos (detalles en data/README.md)
python -m captura.importar_fotos --origen fotos                 # una carpeta por estudiante
python -m captura.importar_desconocidos --sklearn               # LFW: 600 identidades ajenas
# 2. Partición, EDA, Ruta B, frecuencias, prueba sellada y registro
bash scripts/ejecutar_experimentos.sh
# 3. Servicio en Docker, latencia y promoción
python -c "from src.inferencia import resolver_modelo; from src.utils import *; configurar_mlflow(cargar_config()); \
import shutil; shutil.copytree(resolver_modelo('models:/asistencia-facial@candidato'), 'models/produccion', dirs_exist_ok=True)"
docker build -f servicio/Dockerfile -t asistencia-facial:1.0 .
docker run -d -p 8000:8000 -v "$(pwd)/models/produccion:/app/models/produccion:ro" \
           -v "$(pwd)/data/privado:/app/data/privado:ro" --name api asistencia-facial:1.0
python -m servicio.medir_latencia --imagen foto_aula.jpg --n 200
python -m src.registrar_modelo promover --version 1 --latencia-p95 <http_p95_ms> --exportar-local
# 4. Sistema completo en streaming (abrir http://localhost:8000)
docker compose up -d --build
python -m pipeline.productor_camara --sesion-clase ISIA111-2026-12-03
# 5. Escalabilidad
python -m pipeline.benchmark_escalabilidad --volumen 10000 --particiones 1 2 4
```

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://localhost:5000

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d "{\"imagen_b64\": \"$(base64 -w0 foto_aula.jpg)\", \"modo\": \"frame\"}"
```

## Protocolo de evaluación (resumen)

- **Prueba sellada:** 1 de cada 5 fotos por estudiante (round-robin por pose) + 15 % de las identidades LFW.
  Solo la lee `src.galeria evaluar --confirmar-prueba`, una vez; un segundo intento se bloquea.
- **Validación:** τ se calibra con identidades LFW de validación para FAR = 1 %. El DIR de los estudiantes se
  mide con leave-one-out sobre sus fotos de registro.
- **Selección (preregistrada en `models/seleccion.json`):** mayor DIR de validación; si varias representaciones
  quedan a menos de 0.036 (≈ 1 consulta de 28), gana la más simple.
- **Métricas:** DIR (estudiantes aceptados y bien identificados), FAR (ajenos aceptados), falso rechazo
  separado en rechazo y confusión, e IC95 por bootstrap remuestreando **personas**.

## Reproducibilidad

- Semilla 42 en partición, bootstrap y PCA. No se entrena ninguna red, así que no hay no-determinismo de GPU.
- Los vectores se guardan en caché (`data/cache/`), y las corridas repetidas dan resultados idénticos.
- Versiones exactas en `requirements.txt` y `requirements-nodeps.txt`.
