"""Train the flight delay classifier and register it in MLflow.

Steps: read the train and test parquets, keep the last VAL_FRAC of train for validation,
fit target encoding + XGBoost, evaluate on the test months, log the parameters and the
validation / test metrics in MLflow and, if it beats the "always on_time" baseline,
register the model.

Usage (from the repository root):
    python -m src.train.train

Environment variables:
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

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.train.prepare_dataset import DEFAULT_TEST_PATH, DEFAULT_TRAIN_PATH, LABELS, TARGET, load_splits

# Fraction of the training rows (the most recent ones) used for validation / early stopping.
VAL_FRAC = 0.15

# Fixed XGBoost parameters.
N_ESTIMATORS = 600          # max number of trees (early stopping usually stops before)
LEARNING_RATE = 0.1
MAX_DEPTH = 8
SUBSAMPLE = 0.8             # fraction of rows used by each tree
COLSAMPLE_BYTREE = 0.8      # fraction of columns used by each tree
CLASS_WEIGHT = "balanced"   # XGBoost has no class_weight: applied as per-row sample weights
EARLY_STOPPING_ROUNDS = 30
RANDOM_STATE = 42

CLASSES = list(LABELS)      # 0, 1, 2
BASELINE_CLASS = 0          # on_time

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

# Used to evaluate the model on one split (validation or test), plus the baseline of always predicting on_time
def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Metrics of one split, plus the F1 macro of always predicting on_time as a reference."""
    per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None)
    baseline = np.full(len(y_true), BASELINE_CLASS)
    return {
        "f1_macro": f1_score(y_true, y_pred, labels=CLASSES, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        **{f"f1_{LABELS[c]}": float(v) for c, v in zip(CLASSES, per_class)},
        "baseline_f1_macro": f1_score(y_true, baseline, labels=CLASSES, average="macro"),
    }

# Used to train the model, evaluate it and log it in MLflow
def train(train_path: Path, test_path: Path, sample: int | None = None) -> int:
    # 1-2. Read the train and test parquets; the last VAL_FRAC of train is the validation set
    splits = load_splits(VAL_FRAC, train_path, test_path)
    if sample and len(splits["train"]) > sample:
        splits["train"] = splits["train"].sample(n=sample, random_state=RANDOM_STATE)

    # 3. Features are every column except the target
    X = {k: d.drop(columns=[TARGET]) for k, d in splits.items()}
    y = {k: d[TARGET] for k, d in splits.items()}
    categorical = [c for c in X["train"].columns if not pd.api.types.is_numeric_dtype(X["train"][c])]
    numeric = [c for c in X["train"].columns if c not in categorical]
    # nominal columns as text, the same way /classify will receive them;
    # numeric columns as float, so /classify can send missing values (int columns can't hold NaN)
    X = {k: x.astype({**{c: "float64" for c in numeric}, **{c: str for c in categorical}}) for k, x in X.items()}
    log.info("rows: %s | numeric: %s | categorical: %s", {k: len(v) for k, v in y.items()}, numeric, categorical)

    # 4. Encoding + XGBoost. Early stopping needs the encoded validation set, so both are fitted separately and then joined in one Pipeline.
    encoder = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", TargetEncoder(target_type="multiclass",
                                      cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
         categorical),
    ])
    model = xgb.XGBClassifier(
        n_estimators=N_ESTIMATORS, learning_rate=LEARNING_RATE, max_depth=MAX_DEPTH,
        subsample=SUBSAMPLE, colsample_bytree=COLSAMPLE_BYTREE,
        tree_method="hist", eval_metric="mlogloss", early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    model.fit(
        encoder.fit_transform(X["train"], y["train"]), y["train"],
        sample_weight=compute_sample_weight(CLASS_WEIGHT, y["train"]),
        eval_set=[(encoder.transform(X["val"]), y["val"])],
        sample_weight_eval_set=[compute_sample_weight(CLASS_WEIGHT, y["val"])],
        verbose=False,
    )
    pipeline = Pipeline([("encoder", encoder), ("model", model)])

    # 5. Evaluate on the test months
    test_metrics = evaluate(y["test"], pipeline.predict(X["test"]))
    log.info("test metrics: %s", {k: round(v, 4) for k, v in test_metrics.items()})

    # 6. Compute the validation metrics and log the parameters and all the metrics in MLflow
    val_metrics = evaluate(y["val"], pipeline.predict(X["val"]))
    log.info("validation metrics: %s", {k: round(v, 4) for k, v in val_metrics.items()})
    setup_mlflow()
    with mlflow.start_run():
        mlflow.log_params({
            **model.get_params(),
            "class_weight": CLASS_WEIGHT,
            "val_frac": VAL_FRAC,
            "best_iteration": model.best_iteration,
            "train_data": str(train_path),
            "test_data": str(test_path),
            **{f"rows_{k}": len(v) for k, v in y.items()},
        })
        mlflow.log_dict({"numeric": numeric, "categorical": categorical}, "features.json")
        mlflow.log_metrics({**{f"val_{k}": v for k, v in val_metrics.items()},
                            **{f"test_{k}": v for k, v in test_metrics.items()}})

        # 7. Register the model only if it beats the baseline on the test months
        if test_metrics["f1_macro"] <= test_metrics["baseline_f1_macro"]:
            log.error("F1 macro %.4f does not beat the baseline %.4f: model not registered",
                      test_metrics["f1_macro"], test_metrics["baseline_f1_macro"])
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
                "sklearn.model_selection._split.StratifiedKFold",
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        if COMMIT_SHA:
            MlflowClient().set_registered_model_alias(MODEL_NAME, COMMIT_SHA, info.registered_model_version)
        log.info("registered %s version %s", MODEL_NAME, info.registered_model_version)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    p.add_argument("--test", type=Path, default=DEFAULT_TEST_PATH)
    p.add_argument("--sample", type=int, help="train on N random training rows (quick tests)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return train(args.train, args.test, args.sample)


if __name__ == "__main__":
    sys.exit(main())
