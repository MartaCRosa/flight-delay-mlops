"""Train the flight delay classifier and register it in MLflow.

Steps: read the parquet, split it in time, fit target encoding + LightGBM,
evaluate on the test months and, if it beats the "always on_time" baseline,
log and register the model in MLflow.

Usage (from the repository root):
    python -m src.train.train
    python -m src.train.train --data path/to/file.parquet --sample 200000

Environment variables (same names as the course tutorial):
    MLFLOW_TRACKING_URI     MLflow server; unset = local store in src/mlflow/ (mlflow.db + mlruns/)
    MLFLOW_EXPERIMENT_NAME  default: flight-delay
    MLFLOW_MODEL_NAME       default: flight-delay-classifier
    COMMIT_SHA              optional; added as an alias of the registered version
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from src.train.prepare_dataset import DATE_COL, DEFAULT_DATA_PATH, TARGET, load_dataset, split_temporal

# Fixed LightGBM parameters (from fit_lgb in notebook 03). Change only this block.
N_ESTIMATORS = 600          # max number of trees (early stopping usually stops before)
LEARNING_RATE = 0.1
NUM_LEAVES = 127
MIN_CHILD_SAMPLES = 100
SUBSAMPLE = 0.8             # fraction of rows used by each tree
COLSAMPLE_BYTREE = 0.8      # fraction of columns used by each tree
CLASS_WEIGHT = "balanced"
EARLY_STOPPING_ROUNDS = 30
RANDOM_STATE = 42

CLASSES = ["on_time", "moderate_delay", "severe_delay"]
BASELINE_CLASS = "on_time"

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "flight-delay")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "flight-delay-classifier")
COMMIT_SHA = os.getenv("COMMIT_SHA")

# Local MLflow store, used when MLFLOW_TRACKING_URI is not set
LOCAL_MLFLOW_DIR = Path(__file__).resolve().parents[1] / "mlflow"   # src/mlflow/

log = logging.getLogger("train")


# Used to point MLflow to the server, or to the local store in src/mlflow/ (database + model files)
def setup_mlflow() -> None:
    if not os.getenv("MLFLOW_TRACKING_URI"):
        LOCAL_MLFLOW_DIR.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{LOCAL_MLFLOW_DIR / 'mlflow.db'}")
        if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
            mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(LOCAL_MLFLOW_DIR / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


# Used to evaluate the model on the test months, plus the baseline of always predicting on_time
def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Test metrics, plus the F1 macro of always predicting on_time as a reference."""
    per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None)
    baseline = np.full(len(y_true), BASELINE_CLASS)
    return {
        "f1_macro": f1_score(y_true, y_pred, labels=CLASSES, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        **{f"f1_{c}": float(v) for c, v in zip(CLASSES, per_class)},
        "baseline_f1_macro": f1_score(y_true, baseline, labels=CLASSES, average="macro"),
    }


# Used to train the model, evaluate it and log it in MLflow
def train(data_path: Path, sample: int | None = None) -> int:
    # 1-2. Read the parquet and split it in time
    splits = split_temporal(load_dataset(data_path))
    if sample and len(splits["train"]) > sample:
        splits["train"] = splits["train"].sample(n=sample, random_state=RANDOM_STATE)

    # 3. Features are every column except the target and the date
    X = {k: d.drop(columns=[TARGET, DATE_COL]) for k, d in splits.items()}
    y = {k: d[TARGET].astype(str) for k, d in splits.items()}
    categorical = [c for c in X["train"].columns if not pd.api.types.is_numeric_dtype(X["train"][c])]
    numeric = [c for c in X["train"].columns if c not in categorical]
    # nominal columns as text, the same way /classify will receive them;
    # numeric columns as float, so /classify can send missing values (int columns can't hold NaN)
    X = {k: x.astype({**{c: "float64" for c in numeric}, **{c: str for c in categorical}}) for k, x in X.items()}
    log.info("rows: %s | numeric: %s | categorical: %s", {k: len(v) for k, v in y.items()}, numeric, categorical)

    # 4. Encoding + LightGBM. Early stopping needs the encoded validation set, so both are fitted separately and then joined in one Pipeline.
    encoder = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", TargetEncoder(target_type="multiclass",
                                      cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
         categorical),
    ])
    model = lgb.LGBMClassifier(
        objective="multiclass", n_estimators=N_ESTIMATORS, learning_rate=LEARNING_RATE,
        num_leaves=NUM_LEAVES, min_child_samples=MIN_CHILD_SAMPLES,
        subsample=SUBSAMPLE, subsample_freq=1, colsample_bytree=COLSAMPLE_BYTREE,
        class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    model.fit(
        encoder.fit_transform(X["train"], y["train"]), y["train"],
        # eval_set is deprecated, but in LightGBM 4.7 eval_X/eval_y don't accept text labels
        eval_set=[(encoder.transform(X["val"]), y["val"])],
        eval_class_weight=["balanced"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    pipeline = Pipeline([("encoder", encoder), ("model", model)])

    # 5. Evaluate on the test months
    metrics = evaluate(y["test"], pipeline.predict(X["test"]))
    log.info("test metrics: %s", {k: round(v, 4) for k, v in metrics.items()})

    # 6. Log the run in MLflow; register the model only if it beats the baseline
    setup_mlflow()
    with mlflow.start_run():
        mlflow.log_params({
            **model.get_params(),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "best_iteration": model.best_iteration_,
            "data": str(data_path),
            **{f"rows_{k}": len(v) for k, v in y.items()},
        })
        mlflow.log_dict({"numeric": numeric, "categorical": categorical}, "features.json")
        mlflow.log_metrics(metrics)

        if metrics["f1_macro"] <= metrics["baseline_f1_macro"]:
            log.error("F1 macro %.4f does not beat the baseline %.4f: model not registered",
                      metrics["f1_macro"], metrics["baseline_f1_macro"])
            return 1

        example = X["train"].head(100)
        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=infer_signature(example, pipeline.predict(example)),
            input_example=example.head(5),
            registered_model_name=MODEL_NAME,
            # MLflow saves sklearn models with skops, which only accepts the types listed here
            skops_trusted_types=[
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier",
                "sklearn.model_selection._split.StratifiedKFold",
            ],
        )
        if COMMIT_SHA:
            MlflowClient().set_registered_model_alias(MODEL_NAME, COMMIT_SHA, info.registered_model_version)
        log.info("registered %s version %s", MODEL_NAME, info.registered_model_version)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--sample", type=int, help="train on N random training rows (quick tests)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return train(args.data, args.sample)


if __name__ == "__main__":
    sys.exit(main())
