FROM ghcr.io/astral-sh/uv:0.12.5 AS uv
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    DS_BUILD_OPS=0 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    XDG_CACHE_HOME=/cache \
    PATH="/opt/venv/bin:${PATH}"

RUN sed -i 's|http://|https://|g' /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-dev build-essential git ca-certificates \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /app
COPY . .
RUN uv sync --locked --python /usr/bin/python3 --extra server --extra train --no-editable \
    && uv cache clean \
    && mkdir -p /cache /app/weights /app/assets /app/data /app/outputs

ENV TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor

EXPOSE 8000
CMD ["python", "scripts/serve_policy.py", "--host", "0.0.0.0", "--port", "8000"]
