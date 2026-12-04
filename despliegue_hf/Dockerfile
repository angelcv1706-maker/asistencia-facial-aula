# Imagen para Hugging Face Spaces (sdk: docker). La arma scripts/preparar_space.ps1,
# que copia aqui configs/, src/, servicio/, models/produccion/ y (opcional) data/privado/roster.csv.
# Diferencias con servicio/Dockerfile: puerto 7860 (el que exige Spaces) y la galeria
# va dentro de la imagen, porque en Spaces no se pueden montar volumenes.
FROM python:3.12.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/app/.torch TORCH_HILOS=2 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

COPY servicio/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && pip install --no-deps facenet-pytorch==2.6.0

RUN python -c "from facenet_pytorch import InceptionResnetV1, MTCNN; InceptionResnetV1(pretrained='vggface2'); MTCNN()"

COPY configs/ ./configs/
COPY src/ ./src/
COPY servicio/ ./servicio/
COPY models/ ./models/
COPY data/ ./data/

# Spaces ejecuta el contenedor con el usuario 1000
RUN useradd -m -u 1000 app && mkdir -p salidas data/cache && chown -R app /app
USER app

EXPOSE 7860
CMD ["uvicorn", "servicio.app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
