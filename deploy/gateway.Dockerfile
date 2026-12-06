FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.30" "httpx>=0.27" "opentelemetry-api<1.46"
COPY deploy/__init__.py deploy/gateway.py ./deploy/
EXPOSE 9000
CMD ["uvicorn", "deploy.gateway:app", "--host", "0.0.0.0", "--port", "9000"]
