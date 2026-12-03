# Imagen del job de Spark Structured Streaming (Python 3.12 + Java 17 + PySpark + PyTorch CPU).
#   docker build -f pipeline/Dockerfile -t asistencia-spark:1.0 .
FROM python:3.12.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TORCH_HOME=/app/.torch \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 PYTHONPATH=/app MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless libglib2.0-0 procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
RUN pip install pyspark==4.3.0 pyarrow==26.0.1 pandas==2.3.3 numpy==2.5.3 scikit-image==0.26.0 \
    PyWavelets==1.10.0 opencv-python-headless==4.14.0.94 PyYAML==6.0.3 mlflow-skinny==3.18.0 \
    scikit-learn==1.9.1 joblib==1.6.0 scipy==1.18.1 tqdm==4.70.1 requests==2.34.2 matplotlib==3.11.2 \
 && pip install --no-deps facenet-pytorch==2.6.0
RUN python -c "from facenet_pytorch import InceptionResnetV1, MTCNN; InceptionResnetV1(pretrained='vggface2'); MTCNN()" \
 && python -c "from torchvision import models; models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)"
COPY configs/ ./configs/
COPY src/ ./src/
COPY pipeline/ ./pipeline/
CMD ["python", "-m", "pipeline.streaming_job", "--master", "local[*]"]
