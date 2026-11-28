# CPU image: int8 model + FastAPI. Build:  docker build -t slimsql .
# Run:  docker run -p 8000:8000 slimsql
# With a fine-tuned adapter: mount it and set SLIMSQL_ADAPTER=/adapter
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface

RUN useradd --create-home app
WORKDIR /app

# dependencies first (cached layer), CPU-only torch from the PyTorch index
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project && chown -R app /app

COPY --chown=app slimsql ./slimsql
USER app

# bake the base model into the image: no download at start-up
ARG MODEL=Qwen/Qwen2.5-Coder-0.5B-Instruct
ENV SLIMSQL_MODEL=${MODEL} SLIMSQL_QUANT=int8-pc-mixed
RUN .venv/bin/python -c "from huggingface_hub import snapshot_download as d; d('${MODEL}')"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD \
  .venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')"
# one worker process: the model is loaded once and requests are batched inside it
CMD [".venv/bin/fastapi", "run", "slimsql/api.py", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
