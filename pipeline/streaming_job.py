"""Job de Spark Structured Streaming: frames del aula → detección + reconocimiento facial.

  python -m pipeline.streaming_job --master "local[4]"
  # sin Kafka (pruebas): lee archivos JSON que van apareciendo en una carpeta
  python -m pipeline.streaming_job --fuente directorio --entrada data/stream_in --sin-kafka-salida

Flujo:
  Kafka "frames-aula" → readStream (maxOffsetsPerTrigger) → from_json → repartition(N)
  → mapInPandas(inferir_frames)  [modelo cargado 1 vez por worker]
  → sink 1: Kafka "detecciones-aula"  (lo consume el servicio para la lista de asistencia)
  → sink 2: Parquet particionado por sesion_clase (auditoría: ¿qué modelo marcó a quién y cuándo?)

Garantías: con checkpointLocation, la fuente Kafka es reproducible por offsets y el sink
Parquet (file sink) es exactly-once. El sink Kafka es at-least-once: tras una caída un
micro-lote puede reenviarse; el consumidor de asistencia es idempotente porque deduplica por
(sesion_clase, frame_id, idx_rostro).
"""
from __future__ import annotations

import argparse
import os

import pyspark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StringType, StructField, StructType

from pipeline.inferencia_spark import ESQUEMA_DETECCION, inferir_frames
from src.utils import RAIZ, cargar_config, ruta

ESQUEMA_FRAME = StructType([StructField("aula", StringType()), StructField("sesion_clase", StringType()),
                            StructField("frame_id", LongType()), StructField("ts_captura", LongType()),
                            StructField("imagen_b64", StringType())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--particiones", type=int, default=4)
    ap.add_argument("--trigger", default="2 seconds")
    ap.add_argument("--max-offsets", type=int, default=40, help="frames máx. por micro-lote")
    ap.add_argument("--fuente", choices=["kafka", "directorio"], default="kafka")
    ap.add_argument("--entrada", default="data/stream_in")
    ap.add_argument("--sin-kafka-salida", action="store_true")
    ap.add_argument("--salida", default="salidas/detecciones_parquet")
    ap.add_argument("--checkpoint", default="salidas/checkpoints")
    ap.add_argument("--duracion", type=int, default=0, help="segundos (0 = indefinido)")
    args = ap.parse_args()
    cfg = cargar_config()
    k = cfg["kafka"]
    os.environ.setdefault("PYTHONPATH", str(RAIZ))

    b = (SparkSession.builder.appName("asistencia-streaming").master(args.master)
         .config("spark.sql.shuffle.partitions", args.particiones)
         .config("spark.sql.execution.arrow.maxRecordsPerBatch", 16)
         .config("spark.executorEnv.PYTHONPATH", str(RAIZ)))
    if args.fuente == "kafka" or not args.sin_kafka_salida:
        b = b.config("spark.jars.packages",
                     f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}")
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    if args.fuente == "kafka":
        crudo = (spark.readStream.format("kafka")
                 .option("kafka.bootstrap.servers", os.environ.get("KAFKA_BOOTSTRAP", k["bootstrap"]))
                 .option("subscribe", k["topico_frames"])
                 .option("startingOffsets", "latest")
                 # Control de contrapresión: si el consumidor no alcanza al productor, el lag se
                 # acumula en Kafka (no en memoria de Spark) y cada micro-lote toma como máximo
                 # este número de frames.
                 .option("maxOffsetsPerTrigger", args.max_offsets)
                 .option("failOnDataLoss", "false")
                 .load())
        frames = crudo.select(F.from_json(F.col("value").cast("string"), ESQUEMA_FRAME).alias("d")).select("d.*")
    else:
        frames = (spark.readStream.schema(ESQUEMA_FRAME).option("maxFilesPerTrigger", 5)
                  .json(str(ruta(args.entrada))))

    detecciones = frames.repartition(args.particiones).mapInPandas(inferir_frames, schema=ESQUEMA_DETECCION)
    detecciones = detecciones.withColumn("latencia_ms", F.col("ts_inferencia") - F.col("ts_captura"))

    chk = ruta(args.checkpoint)
    salida = ruta(args.salida)
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP", k["bootstrap"])

    def procesar_lote(lote, batch_id):
        """Un cálculo, dos destinos. Dos writeStream separados ejecutarían el modelo DOS veces
        por micro-lote; con persist() la inferencia corre una sola vez y se reutiliza.
        Parquet: una carpeta por batch_id con overwrite → si el lote se reprocesa tras una caída
        (mismo batch_id), se sobrescribe en vez de duplicarse (idempotente).
        Kafka: at-least-once; el consumidor de la API deduplica por (frame_id, idx_rostro)."""
        lote = lote.persist()
        if lote.count() == 0:
            lote.unpersist()
            return
        lote.write.mode("overwrite").parquet(str(salida / f"lote_{batch_id:06d}"))
        if not args.sin_kafka_salida:
            (lote.select(F.col("sesion_clase").alias("key"),
                         F.to_json(F.struct(*lote.columns)).alias("value"))
             .write.format("kafka").option("kafka.bootstrap.servers", bootstrap)
             .option("topic", k["topico_detecciones"]).save())
        lote.unpersist()

    consultas = [detecciones.writeStream.foreachBatch(procesar_lote)
                 .option("checkpointLocation", str(chk / "foreach"))
                 .trigger(processingTime=args.trigger).start()]

    print("Streaming iniciado. Spark UI en http://localhost:4040")
    if args.duracion:
        spark.streams.awaitAnyTermination(args.duracion)
        for q in consultas:
            if q.lastProgress:
                print(f"[{q.name or q.id}] filas/s procesadas: {q.lastProgress.get('processedRowsPerSecond')}")
            q.stop()
    else:
        spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
