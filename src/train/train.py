"""
python -m src.train.train
python -m src.train.train --params my_params.json   # other hyperparameters (default: src/train/params.json)
"""

import argparse
import json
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
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.common_functions import LABELS, build_features
from src.train import plots

load_dotenv(Path(__file__).resolve().parents[2] / ".env")   # settings in the .env at the repository root

# Fraction of the training rows (the most recent ones) used for validation / early stopping.
VAL_FRAC = 0.15

# XGBoost hyperparameters: in params.json (versioned with the code, logged with every run), so a change of
# hyperparameters is a commit like any other. src/train/tune.py searches for better ones.
#   n_estimators           max number of trees (early stopping usually stops before)
#   learning_rate          weight of each new tree: lower = more trees needed, usually generalises better
#   max_depth              depth of each tree: higher = more feature interactions, more overfitting
#   min_child_weight       min sum of (sample) weights in a leaf: higher = fewer, more general leaves
#   subsample              fraction of rows used by each tree
#   colsample_bytree       fraction of columns used by each tree
#   reg_lambda             L2 penalty on the leaf values
#   gamma                  min loss reduction to split a leaf: higher = fewer splits
#   early_stopping_rounds  stop when the validation mlogloss has not improved for this many trees
PARAMS_FILE = Path(__file__).with_name("params.json")
CLASS_WEIGHT = "balanced"   # XGBoost has no class_weight: applied as per-row sample weights
RANDOM_STATE = 42
CURVE_ROWS = 200_000        # training rows on which the learning curve is measured (all of them would slow every tree)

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
def setup_mlflow(experiment: str = EXPERIMENT_NAME) -> None:
    artifacts = os.getenv("MLFLOW_ARTIFACT_LOCATION")   # empty = the MLflow server decides
    if artifacts:   # local store: create its folder (database + model files)
        Path(artifacts).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    if mlflow.get_experiment_by_name(experiment) is None:
        location = Path(artifacts).resolve().as_uri() if artifacts else None
        mlflow.create_experiment(experiment, artifact_location=location)
    mlflow.set_experiment(experiment)


# Used to read the hyperparameters (params.json, or another file with the same keys)
def load_params(path: Path = PARAMS_FILE) -> dict:
    return json.loads(Path(path).read_text())

# Used to evaluate the model on one split (validation or test), plus the baseline of always predicting on_time
def evaluate(y_true: pd.Series, y_pred: np.ndarray, proba: np.ndarray | None = None) -> dict[str, float]:
    """Metrics of one split, plus the F1 macro of always predicting on_time as a reference.

    With the class probabilities, also the log loss (how good the probabilities are, not only the chosen class).
    """
    per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None)
    baseline = np.full(len(y_true), BASELINE_CLASS)
    metrics = {
        "f1_macro": f1_score(y_true, y_pred, labels=CLASSES, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        **{f"f1_{LABELS[c]}": float(v) for c, v in zip(CLASSES, per_class)},
        "baseline_f1_macro": f1_score(y_true, baseline, labels=CLASSES, average="macro"),
    }
    if proba is not None:
        metrics["log_loss"] = log_loss(y_true, proba, labels=CLASSES)
    return metrics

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


# Used to fit the encoding + XGBoost with the given hyperparameters (by train() and by tune.py)
def fit(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, params: dict) -> Pipeline:
    """Return the fitted Pipeline (encoder + model). Early stopping on the validation set.

    The model also measures the mlogloss on a sample of the training rows at every tree, for the learning curve
    (model.evals_result(): validation_0 = train sample, validation_1 = validation; the last one decides early stopping).
    """
    categorical = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    numeric = [c for c in X_train.columns if c not in categorical]

    # Early stopping needs the encoded validation set, so the encoder and the model are fitted separately and then joined.
    encoder = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", TargetEncoder(target_type="multiclass", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)),
            categorical),
    ])
    model = xgb.XGBClassifier(**params, tree_method="hist", eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1)
    Xt = encoder.fit_transform(X_train, y_train)
    w = compute_sample_weight(CLASS_WEIGHT, y_train)
    curve = np.random.default_rng(RANDOM_STATE).choice(len(Xt), min(CURVE_ROWS, len(Xt)), replace=False)
    model.fit(
        Xt, y_train, sample_weight=w,
        eval_set=[(Xt[curve], y_train.iloc[curve]), (encoder.transform(X_val), y_val)],
        sample_weight_eval_set=[w[curve], compute_sample_weight(CLASS_WEIGHT, y_val)],
        verbose=False,
    )
    return Pipeline([("encoder", encoder), ("model", model)])


# Used to log the performance plots of the run (artifacts in plots/ of the run, Artifacts tab of the MLflow UI)
def log_plots(pipeline: Pipeline, y_test: pd.Series, pred_test: np.ndarray, proba_test: np.ndarray, ym_test: pd.Series) -> None:
    model = pipeline.named_steps["model"]
    figures = {
        "learning_curve": plots.learning_curve(model.evals_result(), model.best_iteration),
        "confusion_matrix_test": plots.confusion_matrix(y_test, pred_test, LABELS),
        "precision_recall_test": plots.precision_recall(y_test, proba_test, LABELS),
        "probability_histograms_test": plots.probability_histograms(y_test, proba_test, LABELS),
        "f1_by_month_test": plots.f1_by_month(y_test, pred_test, ym_test, CLASSES),
        "feature_importance": plots.feature_importance(model, pipeline.named_steps["encoder"].get_feature_names_out()),
    }
    for name, fig in figures.items():
        mlflow.log_figure(fig, f"plots/{name}.png")
    report = classification_report(y_test, pred_test, labels=CLASSES, target_names=list(LABELS.values()), digits=4)
    mlflow.log_text(report, "plots/classification_report_test.txt")


# Used to train the model, evaluate it and log it in MLflow
def train(train_path: Path, test_path: Path, params_path: Path = PARAMS_FILE) -> int:
    # 1-2. Read the train and test parquets; the last VAL_FRAC of train is the validation set
    splits = load_splits(train_path, test_path)
    params = load_params(params_path)

    # 3. Features are every column except the target, already built by load_splits:
    # nominal columns come as text, the rest as float
    X = {k: d.drop(columns=[TARGET]) for k, d in splits.items()}
    y = {k: d[TARGET] for k, d in splits.items()}
    categorical = [c for c in X["train"].columns if not pd.api.types.is_numeric_dtype(X["train"][c])]
    numeric = [c for c in X["train"].columns if c not in categorical]
    log.info("rows: %s | numeric: %s | categorical: %s", {k: len(v) for k, v in y.items()}, numeric, categorical)
    log.info("hyperparameters (%s): %s", params_path, params)

    # 4. Encoding + XGBoost
    pipeline = fit(X["train"], y["train"], X["val"], y["val"], params)
    model = pipeline.named_steps["model"]

    # 5. Evaluate on the validation and test months
    proba = {k: pipeline.predict_proba(X[k]) for k in ("val", "test")}
    pred = {k: pipeline.predict(X[k]) for k in ("val", "test")}
    metrics = {k: evaluate(y[k], pred[k], proba[k]) for k in ("val", "test")}
    for k, m in metrics.items():
        log.info("%s metrics: %s", k, {name: round(v, 4) for name, v in m.items()})

    # 6. Log the parameters, the metrics, the plots and the reference for the monitoring in MLflow
    group_cols = list(GROUPS.values())
    test_extra = pd.read_parquet(test_path, columns=[*group_cols, "ym"])
    groups_test = build_features(test_extra, group_cols)   # as text, like the API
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
        mlflow.log_dict(params, "params.json")
        mlflow.log_dict({"numeric": numeric, "categorical": categorical}, "features.json")
        mlflow.log_metrics({f"{k}_{name}": v for k, m in metrics.items() for name, v in m.items()})
        log_plots(pipeline, y["test"], pred["test"], proba["test"], test_extra["ym"])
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
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--params", type=Path, default=PARAMS_FILE, help="hyperparameters (JSON, the keys of params.json)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return train(Path(os.environ["TRAIN_DATA"]), Path(os.environ["TEST_DATA"]), args.params)


if __name__ == "__main__":
    sys.exit(main())
