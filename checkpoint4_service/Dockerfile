ARG PYTHON_VERSION=3.10
FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
WORKDIR /service
COPY requirements.txt requirements-inference.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-inference.txt \
    && groupadd --system api && useradd --system --gid api --no-create-home api
COPY app ./app
COPY alembic.ini .
COPY migrations ./migrations

FROM base AS tests
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY tests ./tests
USER api
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM base AS service
USER api
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
