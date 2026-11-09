# Training image: trains the model, registers it in MLflow and exits. Data and settings come from docker-compose.yml.
# Built from the repository root: docker build -f src/train/Dockerfile .
FROM python:3.13-slim

WORKDIR /app

# dependencies first, so they stay cached while only the code changes
COPY src/train/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# only the shared functions and this image's code
COPY src/common_functions.py src/
COPY src/train/ src/train/

CMD ["python", "-m", "src.train.train"]
