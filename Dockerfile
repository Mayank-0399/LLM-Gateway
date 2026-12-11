FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY gateway ./gateway
ARG OPTIONAL_EXTRAS=""
RUN if [ -n "$OPTIONAL_EXTRAS" ]; then pip install --no-cache-dir ".[${OPTIONAL_EXTRAS}]"; else pip install --no-cache-dir .; fi
COPY config.yaml ./config.yaml
EXPOSE 8000
CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
