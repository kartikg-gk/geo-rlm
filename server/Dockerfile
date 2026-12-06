FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY geo_rlm ./geo_rlm
COPY server ./server
RUN pip install --no-cache-dir .
# cache/ (panos + tasks) is mounted or downloaded at start; see README
ENV GEO_RLM_CACHE=/data/cache OPENBLAS_NUM_THREADS=1
EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
