"""
Fetch German day-ahead electricity prices from SMARD.de (Bundesnetzagentur).

SMARD API structure:
- Index endpoint: /app/chart_data/4169/DE/index_hour.json
  Returns: {"timestamps": [ts1, ts2, ...]} (weekly chunk start times in ms)
- Data endpoint: /app/chart_data/4169/DE/4169_DE_hour_{timestamp}.json
  Returns: {"series": [[ts_ms, price_eur_mwh], ...]} (168 hourly entries per week)

Filter 4169 = Day-ahead prices for DE/LU bidding zone (EPEX Spot).

Usage:
    python -m watt_worth.fetch_smard --start 2023-01-01 --end 2024-12-31
"""

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SMARD_BASE_URL = "https://www.smard.de/app/chart_data"
FILTER_DAY_AHEAD = 4169  # Day-ahead spot price DE/LU
REGION = "DE"


def _default_data_dir() -> Path:
    """Resolve data directory: repo structure if available, else CWD."""
    # Check if we're in the repo (pyproject.toml exists at the expected root)
    repo_root = Path(__file__).parent.parent.parent
    if (repo_root / "pyproject.toml").exists():
        return repo_root / "data" / "german_market"
    # Otherwise use current working directory (e.g., Colab, scripts)
    return Path.cwd() / "data" / "german_market"


DATA_DIR = _default_data_dir()


def get_available_timestamps() -> list[int]:
    """Fetch the index of available weekly chunk timestamps."""
    url = f"{SMARD_BASE_URL}/{FILTER_DAY_AHEAD}/{REGION}/index_hour.json"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()["timestamps"]


def fetch_chunk(timestamp_ms: int) -> list[tuple[int, float | None]]:
    """Fetch one weekly chunk of hourly price data.

    Args:
        timestamp_ms: start timestamp in milliseconds (from index)

    Returns:
        List of (timestamp_ms, price_eur_per_mwh) tuples.
        Price may be None for missing data.
    """
    url = (
        f"{SMARD_BASE_URL}/{FILTER_DAY_AHEAD}/{REGION}/"
        f"{FILTER_DAY_AHEAD}_{REGION}_hour_{timestamp_ms}.json"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()["series"]


def fetch_prices(
    start_date: str = "2023-01-01",
    end_date: str = "2024-12-31",
    sleep_between_requests: float = 0.2,
) -> pd.DataFrame:
    """Fetch hourly day-ahead prices for a date range.

    Args:
        start_date: ISO format start date (inclusive)
        end_date: ISO format end date (inclusive)
        sleep_between_requests: seconds to wait between API calls (be nice)

    Returns:
        DataFrame with columns: timestamp (UTC), price_eur_per_mwh
    """
    start_ts = int(
        datetime.fromisoformat(start_date)
        .replace(tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )
    end_ts = int(
        datetime.fromisoformat(end_date)
        .replace(hour=23, tzinfo=timezone.utc)
        .timestamp()
        * 1000
    )

    # Get index and filter to date range
    all_timestamps = get_available_timestamps()
    relevant = [ts for ts in all_timestamps if ts >= start_ts - 7 * 86400 * 1000 and ts <= end_ts]

    print(f"Fetching {len(relevant)} weekly chunks for {start_date} to {end_date}...")

    all_rows = []
    for i, ts in enumerate(relevant):
        chunk = fetch_chunk(ts)
        for row_ts, price in chunk:
            if start_ts <= row_ts <= end_ts and price is not None:
                all_rows.append((row_ts, price))
        if sleep_between_requests > 0 and i < len(relevant) - 1:
            time.sleep(sleep_between_requests)
        if (i + 1) % 10 == 0:
            print(f"  ... fetched {i+1}/{len(relevant)} chunks")

    df = pd.DataFrame(all_rows, columns=["timestamp_ms", "price_eur_per_mwh"])
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    df = df.drop(columns=["timestamp_ms"])
    df = df.set_index("timestamp").sort_index()

    # Remove duplicates (chunk overlaps)
    df = df[~df.index.duplicated(keep="first")]

    print(f"Fetched {len(df)} hourly prices.")
    print(f"  Date range: {df.index[0]} to {df.index[-1]}")
    print(f"  Mean: {df['price_eur_per_mwh'].mean():.2f} EUR/MWh")
    print(f"  Std:  {df['price_eur_per_mwh'].std():.2f} EUR/MWh")
    print(f"  Min:  {df['price_eur_per_mwh'].min():.2f} EUR/MWh")
    print(f"  Max:  {df['price_eur_per_mwh'].max():.2f} EUR/MWh")

    return df


def save_prices(df: pd.DataFrame, filename: str = "day_ahead_prices.csv", data_dir: Path | None = None) -> Path:
    """Save price data to CSV (parquet if pyarrow available, else CSV fallback)."""
    out_dir = data_dir or DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    filepath = out_dir / filename
    try:
        if filepath.suffix == ".parquet":
            df.to_parquet(filepath)
        else:
            df.to_csv(filepath)
    except ImportError:
        # Fallback to CSV if parquet engine not available
        filepath = filepath.with_suffix(".csv")
        df.to_csv(filepath)
    print(f"Saved to {filepath}")
    return filepath


def load_prices(filename: str = "day_ahead_prices.csv", data_dir: Path | None = None) -> pd.DataFrame:
    """Load previously saved price data."""
    search_dir = data_dir or DATA_DIR
    search_dir.mkdir(parents=True, exist_ok=True)
    filepath = search_dir / filename
    # Try multiple extensions
    for ext in [filepath.suffix, ".csv", ".parquet"]:
        candidate = filepath.with_suffix(ext)
        if candidate.exists():
            if candidate.suffix == ".parquet":
                return pd.read_parquet(candidate)
            else:
                df = pd.read_csv(candidate, index_col=0, parse_dates=True)
                return df
    raise FileNotFoundError(
        f"No price data found at {filepath}. "
        f"Run: python -m watt_worth.fetch_smard"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch German day-ahead prices from SMARD.de")
    parser.add_argument("--start", default="2023-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2024-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--output", default="day_ahead_prices.csv", help="Output filename")
    args = parser.parse_args()

    df = fetch_prices(args.start, args.end)
    save_prices(df, args.output)
