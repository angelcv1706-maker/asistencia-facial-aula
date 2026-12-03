# Pipeline a escala: Kafka + Spark Structured Streaming

```
[Webcam del aula] --productor_camara.py (2 fps, JPEG base64)--> Kafka "frames-aula"
      --> Spark Structured Streaming (micro-lotes de 2 s, maxOffsetsPerTrigger=40)
            from_json → repartition(N) → mapInPandas(inferir_frames)
            [MTCNN + FaceNet + galería; modelo cargado 1 vez por worker]
      → foreachBatch + persist (la inferencia corre UNA vez por micro-lote)
      ├─> Kafka "detecciones-aula" ──> servicio FastAPI (hilo consumidor) ──> lista de asistencia + UI
      └─> Parquet particionado por sesion_clase (auditoría: qué versión de modelo marcó a quién y cuándo)
```

## Ejecutar

```bash
docker compose up -d kafka                        # broker (KRaft, sin Zookeeper)
python -m pipeline.streaming_job --master "local[4]" --particiones 4   # descarga el conector Kafka la 1.ª vez
KAFKA_BOOTSTRAP=localhost:9092 uvicorn servicio.app.main:app --port 8000
python -m pipeline.productor_camara --sesion-clase ISIA111-2026-12-03 --fps 2
# o simular el flujo con un video grabado de la clase:
python -m pipeline.productor_camara --sesion-clase DEMO --video clase.mp4 --fps 2
python -m pipeline.medir_streaming --sesion-clase ISIA111-2026-12-03   # latencia e2e y throughput
```

En la UI (http://localhost:8000), inicie una sesión con el **mismo** nombre de `--sesion-clase`;
el servicio irá recibiendo las detecciones que publica Spark.

Sin Kafka (prueba local): `--fuente directorio --entrada data/stream_in --sin-kafka-salida` lee
archivos JSON que van apareciendo en una carpeta.

## Decisiones de diseño

- **Streaming y no batch:** la asistencia tiene valor durante los primeros minutos de clase (el docente
  ve en vivo quién falta); un proceso nocturno no sirve para esa decisión.
- **Contrapresión:** si Spark no alcanza al productor, el lag se acumula en Kafka, que es durable
  (retención de 24 h), no en la memoria de Spark. `maxOffsetsPerTrigger` acota el tamaño de cada
  micro-lote. El lag se observa en Spark UI → Structured Streaming (input rate vs. process rate).
- **Un cálculo, dos destinos:** con dos `writeStream` separados el modelo correría dos veces por
  micro-lote. `foreachBatch` + `persist()` calcula una vez y escribe en Kafka y en Parquet.
- **Garantías:** con el checkpoint, un micro-lote interrumpido se reprocesa con el mismo `batch_id`. El
  Parquet se escribe en `lote_<batch_id>/` con sobrescritura (idempotente: cada frame queda una vez). El
  sink Kafka es at-least-once; el consumidor de la API deduplica por `(frame_id, idx_rostro)`.
- **Hilos:** `TORCH_HILOS_WORKER=1` evita la sobresuscripción de núcleos (N workers × N hilos).

## Escalabilidad (sección 7.4)

```bash
python -m pipeline.benchmark_escalabilidad --volumen 10000 --particiones 1 2 4 8 \
       --volumenes 500 1000 5000 10000 --repeticiones 3
```
Genera `figuras/escalabilidad.png` y los CSV de speedup y volumen. En una máquina con menos de 8
núcleos, limite `--particiones` al número de núcleos físicos y explíquelo.
