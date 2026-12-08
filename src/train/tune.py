"""Grid search of the XGBoost hyperparameters on the train / validation split (the test months are never used to choose).

    python -m src.train.tune
    python -m src.train.tune --dry-run                                   # only list the combinations
    docker compose run --rm --build train python -m src.train.tune       # on VM1, with the MLflow server

Each hyperparameter in GRID goes from a start to a stop value in fixed steps (e.g. max_depth 6, 8, 10), and every
combination is tried once: 3 x 3 x 3 x 2 = 54 trials with the grid below (at most MAX_COMBINATIONS are allowed).
Hyperparameters not in GRID keep their value from params.json.

Each trial is a nested run of the parent run "grid" in the MLflow experiment "flight-delay-tuning" (not the one the
CI/CD trains in), with its hyperparameters and validation metrics: select the trials in the MLflow UI and "Compare"
(parallel coordinates, scatter plots). No model is registered.

To speed up the search each trial trains on the most recent --rows rows of the train split (the validation set is
the same as in train.py). The best hyperparameters (validation macro-F1) are printed and, with --out, written as JSON:
review them, copy them to src/train/params.json and commit, and the CI/CD trains the full model with them.
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.train import train as tr


def steps(start: float, stop: float, step: float) -> list:
    """start, start + step, ... up to stop (included). Integers stay integers."""
    values = np.arange(start, stop + step / 2, step)
    if all(isinstance(v, int) for v in (start, stop, step)):
        return [int(v) for v in values]
    return [round(float(v), 4) for v in values]


# Where the search looks: (start, stop, step). Change a step or a range to move the grid; keep the product <= 100.
GRID = {
    "learning_rate": steps(0.05, 0.15, 0.05),     # 0.05, 0.10, 0.15
    "max_depth": steps(6, 10, 2),                 # 6, 8, 10
    "min_child_weight": steps(1, 21, 10),         # 1, 11, 21
    "colsample_bytree": steps(0.6, 0.8, 0.2),     # 0.6, 0.8
}
MAX_COMBINATIONS = 100
TUNING_EXPERIMENT = "flight-delay-tuning"

log = logging.getLogger("tune")


def tune(train_path: Path, test_path: Path, rows: int) -> dict:
    combinations = list(ParameterGrid(GRID))
    splits = tr.load_splits(train_path, test_path)
    X = {k: d.drop(columns=[tr.TARGET]) for k, d in splits.items() if k != "test"}
    y = {k: d[tr.TARGET] for k, d in splits.items() if k != "test"}
    X["train"], y["train"] = X["train"].iloc[-rows:], y["train"].iloc[-rows:]   # rows are in time order: the most recent
    base = tr.load_params()
    log.info("%d combinations | train rows %d | validation rows %d | base params %s",
             len(combinations), len(y["train"]), len(y["val"]), base)

    tr.setup_mlflow(TUNING_EXPERIMENT)
    results = []
    with mlflow.start_run(run_name="grid"):
        mlflow.log_params({"combinations": len(combinations), "rows": len(y["train"]), "train_data": str(train_path)})
        mlflow.log_dict(GRID, "grid.json")
        for i, combination in enumerate(combinations):
            params = {**base, **combination}
            start = time.perf_counter()
            pipeline = tr.fit(X["train"], y["train"], X["val"], y["val"], params)
            metrics = tr.evaluate(y["val"], pipeline.predict(X["val"]), pipeline.predict_proba(X["val"]))
            best_iteration = pipeline.named_steps["model"].best_iteration
            with mlflow.start_run(run_name=f"trial-{i:02d}", nested=True):
                mlflow.log_params({**params, "best_iteration": best_iteration})
                mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()} | {"seconds": time.perf_counter() - start})
            results.append({**params, "best_iteration": best_iteration, **{f"val_{k}": v for k, v in metrics.items()}})
            log.info("trial %d/%d: val macro-F1 %.4f | log loss %.4f | best iteration %d | %s", i + 1, len(combinations),
                     metrics["f1_macro"], metrics["log_loss"], best_iteration, combination)

        table = pd.DataFrame(results).sort_values("val_f1_macro", ascending=False)
        mlflow.log_text(table.to_csv(index=False), "trials.csv")
        best = {k: type(v)(table.iloc[0][k]) for k, v in base.items()}   # same types as params.json (int or float)
        mlflow.log_dict(best, "best_params.json")
        mlflow.log_metric("best_val_f1_macro", table.iloc[0]["val_f1_macro"])
    log.info("top 5 trials:\n%s", table.head(5).to_string(index=False))
    if table.iloc[0]["best_iteration"] >= base["n_estimators"] - 1:
        log.warning("the best trial used all %d trees: raise n_estimators in params.json", base["n_estimators"])
    return best


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=2_000_000, help="most recent rows of the train split used by each trial")
    p.add_argument("--out", type=Path, help="write the best hyperparameters here (same keys as params.json)")
    p.add_argument("--dry-run", action="store_true", help="only print the grid and the number of combinations")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    n = len(ParameterGrid(GRID))
    if n > MAX_COMBINATIONS:
        log.error("the grid has %d combinations (max %d): use fewer values or bigger steps in GRID", n, MAX_COMBINATIONS)
        return 1
    if args.dry_run:
        print(json.dumps(GRID, indent=2))
        print(f"{n} combinations")
        return 0
    best = tune(Path(os.environ["TRAIN_DATA"]), Path(os.environ["TEST_DATA"]), args.rows)
    print(json.dumps(best, indent=2))
    if args.out:
        args.out.write_text(json.dumps(best, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
