# Serving image: the /classify API, which loads the model from MLflow when it starts. Settings come from docker-compose.yml.
# Built from the repository root: docker build -f src/api/Dockerfile .
FROM python:3.13-slim

WORKDIR /app

# dependencies first, so they stay cached while only the code changes
COPY src/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# only the shared functions and this image's code
COPY src/common_functions.py src/
COPY src/api/ src/api/

EXPOSE 8000
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
