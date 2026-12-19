"""
Fetch the LATEST weather forecast for BITS Pilani (next 3 days, hourly) plus current
conditions, from the Open-Meteo Forecast API, and save it with the time it was fetched.

Run it once now, then every hour (for example with Windows Task Scheduler): over the
semester you build your own archive of live forecasts, exactly as an operator would
have seen them.

Note: outside Central Europe and North America, Open-Meteo's 15-minute values are
interpolated from hourly data, so only hourly values are saved here.

Run:  python src\fetch_live_forecast.py
Output: data/live/forecast_<fetch time IST>.csv and data/live/current_conditions.csv
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

LAT, LON = 28.3639, 75.5870
URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = ["shortwave_radiation", "direct_radiation", "diffuse_radiation", "cloud_cover",
          "cloud_cover_low", "temperature_2m", "relative_humidity_2m", "precipitation",
          "wind_speed_10m"]
CURRENT = ["temperature_2m", "relative_humidity_2m", "cloud_cover", "precipitation",
           "wind_speed_10m", "surface_pressure"]

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "data" / "live"


def main() -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    query = {"latitude": LAT, "longitude": LON, "hourly": ",".join(HOURLY),
             "current": ",".join(CURRENT), "forecast_days": 3, "past_days": 1,
             "timezone": "Asia/Kolkata"}
    reply = requests.get(URL, params=query, timeout=120)
    reply.raise_for_status()
    data = reply.json()
    fetched = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M")

    fc = pd.DataFrame(data["hourly"])
    fc["time"] = pd.to_datetime(fc["time"])
    fc.insert(0, "fetched_ist", fetched)
    name = LIVE / f"forecast_{fetched.replace(' ', '_').replace(':', '')}.csv"
    fc.to_csv(name, index=False)

    now = pd.DataFrame([{**data["current"], "fetched_ist": fetched}])
    log = LIVE / "current_conditions.csv"
    now.to_csv(log, mode="a", header=not log.exists(), index=False)

    print(f"Fetched {fetched} IST")
    print(f"Current: {data['current']}")
    print(f"Saved {name.name} ({len(fc)} hours) and appended current_conditions.csv")
    noon = fc[fc["time"].dt.hour == 12][["time", "shortwave_radiation", "cloud_cover"]]
    print("Noon forecasts:\n" + noon.to_string(index=False))


if __name__ == "__main__":
    main()
