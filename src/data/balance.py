"""Resample the training set to balance the DelaySeverity classes -> datasets/processed/train_balanced.parquet.

Same steps as notebooks/03_data_sampling.ipynb (without the strategy comparison and plots).
Strategies (rows per class; more than available = sampled with replacement):
    baseline        original distribution
    undersample     every class reduced to the size of Severe (minority)
    partial_under   only On time reduced to the size of Moderate
    hybrid          On time reduced and Severe oversampled to the size of Moderate
The chosen one in the notebook is "undersample". Rows are kept in time order. The test set is not used.

Usage (from the repository root):
    python -m src.data.balance
    python -m src.data.balance --strategy hybrid
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN_PATH = REPO_ROOT / "datasets" / "processed" / "train_clean.parquet"
DEFAULT_OUT_PATH = REPO_ROOT / "datasets" / "processed" / "train_balanced.parquet"

RANDOM_STATE = 42
TARGET = "DelaySeverity"
CLASS_NAMES = {0: "On time", 1: "Moderate", 2: "Severe"}
CAT_COLS = ["Origin", "Dest", "DOT_ID_Reporting_Airline", "OriginWac", "DestWac", "OriginCityMarketID", "DestCityMarketID"]

STRATEGIES = ["baseline", "undersample", "partial_under", "hybrid"]
DEFAULT_STRATEGY = "undersample"

log = logging.getLogger("balance")


# Used to get the target number of rows per class of each strategy
def make_strategies(counts: dict[int, int]) -> dict[str, dict[int, int]]:
    n_mod, n_sev = counts[1], counts[2]
    return {
        "baseline":      dict(counts),
        "undersample":   {0: n_sev, 1: n_sev, 2: n_sev},
        "partial_under": {0: n_mod, 1: n_mod, 2: n_sev},
        "hybrid":        {0: n_mod, 1: n_mod, 2: n_mod},
    }


# Used to sample the row indices of each class (with replacement only when asking for more than there are)
def resample_idx(pools: dict[int, np.ndarray], target_counts: dict[int, int], rng: np.random.Generator) -> np.ndarray:
    parts = [rng.choice(pools[c], size=n, replace=n > len(pools[c])) for c, n in target_counts.items()]
    return np.sort(np.concatenate(parts))   # sorted to keep the time order


def balance(df: pd.DataFrame, strategy: str, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    y = df[TARGET].to_numpy()
    pools = {c: np.flatnonzero(y == c) for c in CLASS_NAMES}
    target_counts = make_strategies({c: len(p) for c, p in pools.items()})[strategy]
    idx = resample_idx(pools, target_counts, np.random.default_rng(random_state))
    return df.iloc[idx].reset_index(drop=True)


def run(in_path: Path, out_path: Path, strategy: str) -> Path:
    df = pd.read_parquet(in_path)
    for c in CAT_COLS:
        if c in df.columns:
            df[c] = df[c].astype("category")
    log.info("Loaded %s | %s rows", in_path, f"{len(df):,}")
    log.info("Original distribution: %s", df[TARGET].map(CLASS_NAMES).value_counts().to_dict())

    train_balanced = balance(df, strategy)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_balanced.to_parquet(out_path, index=False)
    log.info("Strategy %s | saved %s | %s rows", strategy, out_path, f"{len(train_balanced):,}")
    log.info("Balanced distribution: %s", train_balanced[TARGET].map(CLASS_NAMES).value_counts().to_dict())
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_IN_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    p.add_argument("--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.input, args.out, args.strategy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
