"""Download BTS On-Time Performance data (one CSV per month) to datasets/raw/.

Website: www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr=b0-gvzr

Usage (the years of the pipeline are in dvc.yaml, which runs this script with "dvc repro"):
    python -m src.data.download --years 2022 2023             # all months of 2022 and 2023
    python -m src.data.download --years 2022 --months 1 2
    python -m src.data.download --years 2022 2023 --force     # Download everything again

Features:
- Idempotent: skips months that have already been downloaded.
- Atomic writes: saves to .part and renames only when complete (no partial files).
- Low memory usage: reads CSV files from ZIP archives in chunks and keeps only the requested columns.
- Retries with exponential backoff on network failures.
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE_URL = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "datasets" / "raw"

DEFAULT_COLUMNS = [
    # Year time features
    "Year", "Month", "DayofMonth", "DayOfWeek", "Quarter", "FlightDate",
    # Airline and flight features
    "DOT_ID_Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    # Route features
    "Origin", "OriginCityMarketID", "OriginWac",
    "Dest", "DestCityMarketID", "DestWac",
    # Planned times and distances features
    "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
    # For model B if we have time to train it
    "DepDelay", "TaxiOut",
    # Target feature 
    "ArrDelay",
    # Filters that won't appear as features
    "Cancelled", "Diverted",
]

CHUNK_SIZE = 200_000
log = logging.getLogger("download")


def month_path(raw_dir: Path, year: int, month: int) -> Path:
    return raw_dir / f"{year}_{month:02d}.csv"


def _fetch_zip(url: str, dest: Path, retries: int = 3, timeout: int = 300) -> None:
    """Descarrega o ZIP para disco (streaming), com retries."""
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    f.writelines(r.iter_content(chunk_size=1 << 20))   # 1 MB blocks, written as they arrive
            return
        except requests.RequestException as exc:
            log.warning("Tentativa %d/%d falhou: %s", attempt, retries, exc)
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)


def _zip_to_csv(zip_path: Path, target: Path, columns: list[str]) -> int:
    """Extrai o CSV do ZIP, filtra colunas e escreve em `target` (atomico)."""
    part = target.with_suffix(".csv.part")
    rows = 0
    with zipfile.ZipFile(zip_path) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(csv_name) as f:
            reader = pd.read_csv(f, usecols=columns, chunksize=CHUNK_SIZE, low_memory=False)
            for i, chunk in enumerate(reader):
                chunk[columns].to_csv(part, mode="w" if i == 0 else "a", header=(i == 0), index=False)
                rows += len(chunk)
    part.replace(target)
    return rows


def download_month(year: int, month: int, raw_dir: Path = DEFAULT_RAW_DIR, columns: list[str] | None = None, force: bool = False) -> Path:
    columns = columns or DEFAULT_COLUMNS
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = month_path(raw_dir, year, month)

    if target.exists() and not force:
        log.info("%d-%02d ja existe, a saltar", year, month)
        return target

    url = BASE_URL.format(year=year, month=month)
    log.info("A descarregar %d-%02d ...", year, month)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "data.zip"
        _fetch_zip(url, zip_path)
        rows = _zip_to_csv(zip_path, target, columns)
    log.info("%d-%02d guardado: %s linhas -> %s", year, month, f"{rows:,}", target.name)
    return target


def download_all(years: list[int], months: list[int] | None = None,
                raw_dir: Path = DEFAULT_RAW_DIR, columns: list[str] | None = None,
                force: bool = False) -> list[Path]:
    months = months or list(range(1, 13))
    return [download_month(y, m, raw_dir, columns, force) for y in years for m in months]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--force", action="store_true", help="re-descarrega mesmo que exista")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        download_all(args.years, args.months, args.raw_dir, force=args.force)
    except (requests.RequestException, ValueError, zipfile.BadZipFile, StopIteration) as exc:
        log.error("Falhou: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
