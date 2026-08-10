FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/fixtures/synthetic_repo ./data/fixtures/synthetic_repo

RUN pip install --no-cache-dir -e ".[serve]"

ENV SCIA_HOST=0.0.0.0
ENV SCIA_PORT=8080

EXPOSE 8080
CMD ["python", "-m", "uvicorn", "scia.serve.app:app", "--host", "0.0.0.0", "--port", "8080"]
