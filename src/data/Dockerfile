# Data image: Python with the data libraries and DVC. Its CMD runs the DVC pipeline (dvc.yaml) and exits.
# The code is not copied: the whole repository is mounted at /app (docker-compose.yml, pipeline.yml), because DVC
# needs dvc.yaml, dvc.lock and the .git folder next to the scripts.
# Built from the repository root: docker build -f src/data/Dockerfile .
FROM python:3.13-slim

WORKDIR /app

COPY src/data/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

CMD ["dvc", "repro"]
