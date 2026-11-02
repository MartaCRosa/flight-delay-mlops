# Serving image: the /classify API, which loads the model from MLflow when it starts. Settings come from docker-compose.yml.
FROM python:3.13-slim

WORKDIR /app

# dependencies first, so they stay cached while only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

EXPOSE 8000
CMD ["uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
