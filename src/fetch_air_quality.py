"""
Download dust and haze data for BITS Pilani from the Open-Meteo Air Quality API
(CAMS Global atmospheric composition forecasts, about 45 km grid).

aerosol_optical_depth: how much sunlight the whole air column blocks (no unit; ~0.3 clean,
                       above ~1 very hazy or dusty)
dust:                  dust particles near the ground, micrograms per cubic metre

History is available from August 2022. Running with --live saves the latest forecast
(up to 5 days ahead) instead, for use as a live model input.

Run:  python src\fetch_air_quality.py          (history, Aug 2022 - Dec 2025)
      python src\fetch_air_quality.py --live   (latest dust forecast)
Output: data/raw/airquality_pilani_<year>.csv  or  data/live/dust_forecast_<time>.csv
"""
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

LAT, LON = 28.3639, 75.5870
URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
VARIABLES = ["aerosol_optical_depth", "dust", "pm10", "pm2_5"]
PERIODS = {2022: ("2022-08-01", "2022-12-31"), 2023: ("2023-01-01", "2023-12-31"),
           2024: ("2024-01-01", "2024-12-31"), 2025: ("2025-01-01", "2025-12-31")}

ROOT = Path(__file__).resolve().parents[1]
RAW, LIVE = ROOT / "data" / "raw", ROOT / "data" / "live"


def request(extra: dict) -> pd.DataFrame:
    query = {"latitude": LAT, "longitude": LON, "hourly": ",".join(VARIABLES),
             "timezone": "Asia/Kolkata", "domains": "cams_global", **extra}
    reply = requests.get(URL, params=query, timeout=300)
    if not reply.ok:
        raise SystemExit(f"HTTP {reply.status_code}: {reply.text[:400]}")
    df = pd.DataFrame(reply.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def main() -> None:
    if "--live" in sys.argv:
        LIVE.mkdir(parents=True, exist_ok=True)
        df = request({"forecast_days": 5})
        stamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d_%H%M")
        df.to_csv(LIVE / f"dust_forecast_{stamp}.csv")
        print(df.resample("D")[["aerosol_optical_depth", "dust"]].max().round(2).to_string())
        return
    RAW.mkdir(parents=True, exist_ok=True)
    for year, (start, end) in PERIODS.items():
        out = RAW / f"airquality_pilani_{year}.csv"
        if out.exists():
            print(f"{year}: already downloaded, skipping")
            continue
        df = request({"start_date": start, "end_date": end})
        df.to_csv(out)
        print(f"{year}: {len(df)} hours, {int(df.isna().sum().sum())} missing values, "
              f"max dust {df['dust'].max():.0f} ug/m3")
        time.sleep(3)


if __name__ == "__main__":
    main()
