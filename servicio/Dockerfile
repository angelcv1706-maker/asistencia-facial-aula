# Construir desde la RAÍZ del repositorio (el servicio reutiliza src/):
#   docker build -f servicio/Dockerfile -t asistencia-facial:1.0 .
#   docker run -p 8000:8000 -v "$(pwd)/models/produccion:/app/models/produccion:ro" asistencia-facial:1.0
FROM python:3.12.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TORCH_HOME=/app/.torch \
    TORCH_HILOS=2 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch CPU (~200 MB) en lugar de la build CUDA (varios GB): la inferencia corre en CPU.
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

COPY servicio/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && pip install --no-deps facenet-pytorch==2.6.0

# Pesos precargados en la imagen: el contenedor arranca sin depender de internet
RUN python -c "from facenet_pytorch import InceptionResnetV1, MTCNN; InceptionResnetV1(pretrained='vggface2'); MTCNN()" \
 && python -c "from torchvision import models; models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)"

COPY configs/ ./configs/
COPY src/ ./src/
COPY servicio/ ./servicio/

# La galería + τ (el "modelo" del sistema) NO se hornean en la imagen: se montan en
# /app/models/produccion o se resuelven desde MLflow con MODELO_URI=models:/asistencia-facial@produccion.
# Así, registrar a un estudiante nuevo o promover una versión no exige reconstruir la imagen.
RUN useradd -m app && mkdir -p models salidas data/privado data/cache && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "servicio.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
