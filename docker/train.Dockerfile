# Training image: trains the model, registers it in MLflow and exits. Data and settings come from docker-compose.yml.
FROM python:3.13-slim

WORKDIR /app

# dependencies first, so they stay cached while only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

CMD ["python", "-m", "src.train.train"]
