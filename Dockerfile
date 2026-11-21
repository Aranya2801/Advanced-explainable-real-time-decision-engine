# syntax=docker/dockerfile:1.7
# Multi-stage image shared by api / worker / producer / dashboard / bootstrap services.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM base AS deps
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --upgrade pip && pip install ".[dashboard,kafka,redis,postgres,mlops]"

FROM base AS runtime
COPY --from=deps /usr/local /usr/local
RUN useradd --create-home --uid 10001 app
COPY --chown=app:app . /app
RUN pip install --no-deps -e . && mkdir -p data models research/results artifacts logs \
    && chown -R app:app /app
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/v1/health || exit 1
ENTRYPOINT ["/bin/sh", "/app/docker/entrypoint.sh"]
CMD ["api"]
