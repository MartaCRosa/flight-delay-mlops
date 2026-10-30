# Training dataset

`src/train/train.py` reads two parquet files from `data/processed/` (not in git), both produced by the notebooks:

- **`train_clean.parquet`** (`--train`): the features plus `DelaySeverity`, rows in time order (Jan 2022 – Sep 2023). The last `VAL_FRAC` of the rows (set in `train.py`; 15% = from Jul 2023) are the validation set, used for early stopping. Every column except `DelaySeverity` is a feature: numeric columns as int/float, nominal ones (IDs, airports) as text.
- **`test.parquet`** (`--test`): the most recent months (Oct – Dec 2023) with the raw columns. `CRSDepMinutes` and `CRSArrMinutes` are derived from `CRSDepTime` / `CRSArrTime`, and only the columns of the training file are kept.
- **`DelaySeverity`:** the target, as 0 (< 15 min), 1 (15–59 min), 2 (≥ 60 min). It stays numeric (XGBoost needs numeric classes), so the model predicts 0/1/2; the names `on_time`, `moderate_delay`, `severe_delay` are in `LABELS` (`prepare_dataset.py`).
