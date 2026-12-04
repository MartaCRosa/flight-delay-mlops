"""
python -m src.train.train
"""

import logging
import os
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.common_functions import LABELS, build_features

load_dotenv(Path(__file__).resolve().parents[2] / ".env")   # settings in the .env at the repository root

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

TARGET = "DelaySeverity"    # stays 0/1/2; the class names are in LABELS (src/common_functions.py)
CLASSES = list(LABELS)      # 0, 1, 2
BASELINE_CLASS = 0          # on_time

# Reference for the monitoring of the deployed model, saved with each run as reference.json (see reference()).
N_BINS = 10                 # quantile bins of each numeric feature
GROUPS = {"carrier": "DOT_ID_Reporting_Airline", "origin": "Origin"}   # subgroups whose performance is monitored
MIN_GROUP_ROWS = 100        # a smaller group of the test months gets no reference F1 (too noisy)

EXPERIMENT_NAME = "flight-delay"
MODEL_NAME = "flight-delay-classifier"

log = logging.getLogger("train")


# Used to point MLflow to the store in .env: the local one in mlruns/ or an MLflow server
def setup_mlflow() -> None:
    artifacts = os.getenv("MLFLOW_ARTIFACT_LOCATION")   # empty = the MLflow server decides
    if artifacts:   # local store: create its folder (database + model files)
        Path(artifacts).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        location = Path(artifacts).resolve().as_uri() if artifacts else None
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=location)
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

# Used to read the train and test parquets, build their features and split train / validation / test
def load_splits(train_path: Path, test_path: Path) -> dict[str, pd.DataFrame]:
    """Return {"train", "val", "test"}, all with the built features + the target; the last VAL_FRAC of train is "val"."""
    train_df = pd.read_parquet(train_path)   # the features + DelaySeverity, rows in time order
    test_df = pd.read_parquet(test_path)     # the most recent months, with the raw columns

    # every column of the train parquet except the target is a feature; the test gets the same ones
    features = [c for c in train_df.columns if c != TARGET]
    train_df = build_features(train_df, features).assign(**{TARGET: train_df[TARGET]})
    test_df = build_features(test_df, features).assign(**{TARGET: test_df[TARGET]})

    cut = int(len(train_df) * (1 - VAL_FRAC))
    return {"train": train_df.iloc[:cut], "val": train_df.iloc[cut:], "test": test_df}

# Used to link a run and its model version to the code and the data they came from.
# git checkout <data_version> && dvc pull (on VM1) brings back exactly the data of that version.
def lineage_tags() -> dict[str, str]:
    """{"git_commit", "data_version"} from the environment, only the ones that are set."""
    tags = {"git_commit": os.getenv("GIT_COMMIT"), "data_version": os.getenv("DATA_VERSION")}
    return {k: v for k, v in tags.items() if v}

# Used to describe the data the model learned from and how it did on the test months: the monitoring compares the
# live requests and the live performance with this
def reference(X_train: pd.DataFrame, categorical: list[str], y_test: pd.Series, pred_test: np.ndarray,
              groups_test: pd.DataFrame, test_metrics: dict[str, float]) -> dict:
    """reference.json: the distribution of each feature in train and the performance on the test months.

    numeric feature:     share of nulls + share of the other values in each bin [-inf, *edges, inf) (np.histogram)
    categorical feature: share of each value (a value not listed was never seen in training)
    """
    features = {}
    for c in X_train.columns:
        col = X_train[c]
        if c in categorical:
            features[c] = {"shares": col.value_counts(normalize=True).to_dict()}
        else:
            edges = np.unique(col.quantile(np.linspace(0, 1, N_BINS + 1)[1:-1]))   # deciles; repeated ones merged
            counts, _ = np.histogram(col.dropna(), bins=[-np.inf, *edges, np.inf])
            features[c] = {"null_share": float(col.isna().mean()), "edges": edges.tolist(), "shares": (counts / counts.sum()).tolist()}

    # macro-F1 of each carrier and origin airport with at least MIN_GROUP_ROWS flights in the test months
    test = pd.DataFrame({"true": y_test.to_numpy(), "pred": pred_test})
    f1_by_group = {
        name: {g: f1_score(d["true"], d["pred"], labels=CLASSES, average="macro")
               for g, d in test.groupby(groups_test[col].to_numpy()) if len(d) >= MIN_GROUP_ROWS}
        for name, col in GROUPS.items()
    }
    predicted = pd.Series(pred_test).map(LABELS).value_counts(normalize=True)
    return {
        "features": features,
        "groups": GROUPS,
        "test": {
            "metrics": test_metrics,
            "f1_macro_by_group": f1_by_group,
            "predicted_shares": {label: float(predicted.get(label, 0.0)) for label in LABELS.values()},
        },
    }


# Used to train the model, evaluate it and log it in MLflow
def train(train_path: Path, test_path: Path) -> int:
    # 1-2. Read the train and test parquets; the last VAL_FRAC of train is the validation set
    splits = load_splits(train_path, test_path)

    # 3. Features are every column except the target, already built by load_splits:
    # nominal columns come as text, the rest as float
    X = {k: d.drop(columns=[TARGET]) for k, d in splits.items()}
    y = {k: d[TARGET] for k, d in splits.items()}
    categorical = [c for c in X["train"].columns if not pd.api.types.is_numeric_dtype(X["train"][c])]
    numeric = [c for c in X["train"].columns if c not in categorical]
    log.info("rows: %s | numeric: %s | categorical: %s", {k: len(v) for k, v in y.items()}, numeric, categorical)

    # 4. Encoding + XGBoost. Early stopping needs the encoded validation set, so both are fitted separately and then joined in one Pipeline.
    encoder = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", TargetEncoder(target_type="multiclass", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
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

    # 5. Evaluate on the validation and test months
    pred = {k: pipeline.predict(X[k]) for k in ("val", "test")}
    metrics = {k: evaluate(y[k], pred[k]) for k in ("val", "test")}
    for k, m in metrics.items():
        log.info("%s metrics: %s", k, {name: round(v, 4) for name, v in m.items()})

    # 6. Log the parameters, the metrics and the reference for the monitoring in MLflow
    group_cols = list(GROUPS.values())
    groups_test = build_features(pd.read_parquet(test_path, columns=group_cols), group_cols)   # as text, like the API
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
        mlflow.log_metrics({f"{k}_{name}": v for k, m in metrics.items() for name, v in m.items()})
        mlflow.log_dict(reference(X["train"], categorical, y["test"], pred["test"], groups_test, metrics["test"]), "reference.json")

        # Which code and which data version this run used (set by the CI/CD train job; absent in local runs)
        lineage = lineage_tags()
        mlflow.set_tags(lineage)
        if os.getenv("DVC_LOCK"):
            mlflow.log_artifact(os.environ["DVC_LOCK"])   # the hash of every data file of this data version

        # 7. Register the model only if it beats the baseline on the test months
        test_metrics = metrics["test"]
        if test_metrics["f1_macro"] <= test_metrics["baseline_f1_macro"]:
            log.error("F1 macro %.4f does not beat the baseline %.4f: model not registered", test_metrics["f1_macro"], test_metrics["baseline_f1_macro"])
            return 1

        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X["train"].head(5),   # MLflow infers the signature from it
            registered_model_name=MODEL_NAME,
            # MLflow saves sklearn models with skops, which only accepts the types listed here
            skops_trusted_types=[
                "collections.OrderedDict",
                "sklearn.model_selection._split.StratifiedKFold",
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )
        log.info("registered %s version %s", MODEL_NAME, info.registered_model_version)

        # 8. The new version becomes the "staging" candidate; the deploy job promotes it to "production" after its smoke test.
        # The lineage also goes on the model version, so the Models page shows which code and data each version came from.
        client = mlflow.MlflowClient()
        for key, value in lineage.items():
            client.set_model_version_tag(MODEL_NAME, info.registered_model_version, key, value)
        client.set_registered_model_alias(MODEL_NAME, "staging", info.registered_model_version)
    return 0


# Used to run the training with the two datasets in .env (TRAIN_DATA, TEST_DATA)
def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return train(Path(os.environ["TRAIN_DATA"]), Path(os.environ["TEST_DATA"]))


if __name__ == "__main__":
    sys.exit(main())
