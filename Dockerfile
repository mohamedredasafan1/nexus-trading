FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libffi-dev && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir -e ".[llm,memory,observability,websocket]"

COPY nexus/ nexus/
COPY .env.example .env

EXPOSE 8000

# API server
FROM base AS api
CMD ["python", "-m", "nexus.main", "api", "--host", "0.0.0.0", "--port", "8000"]

# Trading worker
FROM base AS worker
CMD ["python", "-m", "nexus.main", "trade"]
