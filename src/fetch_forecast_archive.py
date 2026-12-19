"""
Download weather FORECASTS for BITS Pilani as they were issued 1, 2 and 3 days before
each hour, from the Open-Meteo Previous Runs API. These are the honest model inputs:
at prediction time you only know a forecast, never the actual weather.

Most models are archived from January 2024 (Open-Meteo docs).

Run from the project folder:  python src\fetch_forecast_archive.py
Output: data/raw/forecast_archive_pilani_<year>.csv  (IST, hourly)
Columns: <variable>_previous_day1 = forecast made ~24 h before that hour, and so on.
"""
import time
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 28.3639, 75.5870
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
YEARS = [2024, 2025]
LEADS = [1, 2, 3]                      # forecasts issued 1, 2 and 3 days ahead
BASE_VARIABLES = ["shortwave_radiation", "direct_radiation", "diffuse_radiation",
                  "cloud_cover", "temperature_2m", "relative_humidity_2m",
                  "precipitation", "wind_speed_10m"]

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def fetch_year(year: int) -> pd.DataFrame:
    hourly = [f"{v}_previous_day{d}" for v in BASE_VARIABLES for d in LEADS]
    query = {"latitude": LAT, "longitude": LON, "hourly": ",".join(hourly),
             "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
             "timezone": "Asia/Kolkata"}
    reply = requests.get(URL, params=query, timeout=300)
    if not reply.ok:
        raise SystemExit(f"{year}: HTTP {reply.status_code}: {reply.text[:400]}")
    df = pd.DataFrame(reply.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        out = RAW / f"forecast_archive_pilani_{year}.csv"
        if out.exists():
            print(f"{year}: already downloaded, skipping")
            continue
        print(f"{year}: downloading...")
        df = fetch_year(year)
        df.to_csv(out)
        filled = df.notna().mean().mean() * 100
        print(f"{year}: {len(df)} hours, {df.shape[1]} columns, {filled:.0f}% of values present")
        time.sleep(3)


if __name__ == "__main__":
    main()
