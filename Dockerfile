# Inmobiliaria Certus: API + sitio web. Lo usa Render (Docker).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias primero: la capa se reutiliza mientras requirements.txt no cambie.
COPY api/requirements.txt api/requirements.txt
RUN pip install -r api/requirements.txt

# Codigo, datos, modelos ya entrenados (modelos/salida/) y sitio web.
COPY . .

# Render entrega el puerto en $PORT.
WORKDIR /app/api
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
