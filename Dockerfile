FROM python:3.12-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src/ src/

RUN pip install --no-cache-dir .

FROM base AS runtime

COPY examples/ examples/

EXPOSE 8000

ENTRYPOINT ["verdict"]
CMD ["--help"]
