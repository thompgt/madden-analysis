# syntax=docker/dockerfile:1.7
# One image, three roles: API (default), Streamlit app, or the batch pipeline (`madden all`).
# Data lives on a mounted volume at /data; the image itself is stateless.

FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# dependencies first: cached unless the lockfile changes
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim-bookworm AS runtime
# libgomp: OpenMP runtime LightGBM links against
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 madden \
    && mkdir /data && chown madden /data
COPY --from=build --chown=madden /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MADDEN_DATA_DIR=/data \
    MADDEN_MLFLOW_TRACKING_URI=sqlite:////data/mlflow.db \
    MADDEN_MLFLOW_ARTIFACT_URI=file:///data/mlartifacts
USER madden
WORKDIR /home/madden
VOLUME ["/data"]
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "madden.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
