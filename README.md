# flight-delay-mlops
Test

Classifies US flight arrival delays (`on_time`, `moderate_delay`, `severe_delay`) and serves them through a `/classify` API.
VM1 `joaopicado-mlflow.internal.dei.uc.pt` (MLflow, data, training) · VM2 `martarosa-deploy.internal.dei.uc.pt` (API) · DEI VPN required.

Each folder in `src/` is one Docker image, with its own `Dockerfile` and `requirements.txt` (built from the repository root).
The root `requirements.txt` is for local development: all three images plus the notebooks and dev tools.

| Folder | Image | What it does |
|---|---|---|
| `src/data/` | `data` | Runs the DVC pipeline (`dvc.yaml`): downloads the BTS months and builds the parquets in `datasets/processed` |
| `src/train/` | `train` | Trains the model and registers it in MLflow |
| `src/api/` | `api` | The `/classify` API, which loads the model from MLflow |
| `src/common_functions.py` | all three | Feature derivations shared by training and the API |

| Command | What it does |
|---|---|
| `ssh admin@joaopicado-mlflow.internal.dei.uc.pt` | Log in to VM1 |
| `rsync -av --exclude /.venv --exclude /datasets --exclude /notebooks --exclude /mlruns --exclude /.claude --exclude __pycache__ ./ admin@joaopicado-mlflow.internal.dei.uc.pt:~/flight-delay-mlops/` | Copy the code to VM1 (run on your machine, from the repo root) |
| `docker compose run --rm --build data` | `dvc repro`: rebuild only the data whose code, inputs or years (in `dvc.yaml`) changed |
| `dvc dag` / `dvc status` | The data pipeline's stages / which of them are out of date |
| `docker compose up -d mlflow` | Start MLflow (UI: http://joaopicado-mlflow.internal.dei.uc.pt:5001) |
| `docker compose run --rm --build train` | Train the model and register it in MLflow (hyperparameters in `src/train/params.json`, performance plots in the run's `plots/`) |
| `docker compose run --rm --build train python -m src.train.tune` | Grid search for better hyperparameters (grid of 54 combinations in `GRID` in `src/train/tune.py`, `--dry-run` lists them) (experiment `flight-delay-tuning`); copy the best ones to `src/train/params.json` |
| `docker compose up -d --build api` | Start the API (http://localhost:8080) |
| `docker ps` | List running containers |
| `docker logs -f <container>` | Follow a container's log |
| `docker compose logs -f mlflow` | Follow the MLflow log |
| `docker stats` | CPU and memory per container |
| `ls -lh datasets/raw datasets/processed` | Data files produced so far |
| `free -h; df -h /` | VM memory and disk |
