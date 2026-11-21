# Data image: downloads the BTS months, builds the parquets in datasets/processed and exits. The datasets folder is mounted by docker-compose.yml.
# Built from the repository root: docker build -f src/data/Dockerfile .
FROM python:3.13-slim

WORKDIR /app

# dependencies first, so they stay cached while only the code changes
COPY src/data/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# only the shared functions and this image's code
COPY src/common_functions.py src/
COPY src/data/ src/data/

CMD ["sh", "-c", "python -m src.data.download && python -m src.data.preprocess && python -m src.data.feature_selection"]
