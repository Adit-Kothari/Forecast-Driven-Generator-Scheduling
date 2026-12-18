r"""
Download hourly weather for BITS Pilani from the Open-Meteo Historical Weather API
(ERA5-based reanalysis), for the same years as the NASA POWER sunlight data.

Run from the project folder:  python src\fetch_weather.py
Output: data/raw/openmeteo_weather_pilani_<year>.csv  (one file per year, Indian time)
"""
import time
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 28.3639, 75.5870
URL = "https://archive-api.open-meteo.com/v1/archive"
YEARS = list(range(2017, 2026))   # from 2017 the 'best match' uses the 9 km ECMWF IFS analysis

VARIABLES = [
    "temperature_2m",         # air temperature, deg C
    "relative_humidity_2m",   # %
    "dew_point_2m",           # deg C
    "precipitation",          # mm in the past hour
    "cloud_cover",            # % of sky covered, all levels
    "cloud_cover_low",        # % low clouds (fog, haze-level)
    "cloud_cover_mid",        # %
    "cloud_cover_high",       # %
    "surface_pressure",       # hPa
    "wind_speed_10m",         # km/h
    "wind_direction_10m",     # degrees
    "shortwave_radiation",    # GHI, W/m2, average over the past hour
    "direct_radiation",       # W/m2
    "diffuse_radiation",      # W/m2
]

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def fetch_year(year: int) -> tuple[pd.DataFrame, dict]:
    query = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": ",".join(VARIABLES),
        "timezone": "Asia/Kolkata",   # timestamps in Indian Standard Time
    }
    reply = requests.get(URL, params=query, timeout=180)
    reply.raise_for_status()
    data = reply.json()
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    return df, data.get("hourly_units", {})


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    units = {}
    for year in YEARS:
        out = RAW / f"openmeteo_weather_pilani_{year}.csv"
        if out.exists():
            print(f"{year}: already downloaded, skipping")
            continue
        print(f"{year}: downloading...")
        df, units = fetch_year(year)
        df.to_csv(out)
        print(f"{year}: {len(df)} hours, {int(df.isna().sum().sum())} missing values -> {out.name}")
        time.sleep(2)   # be polite to the free API
    if units:
        pd.Series(units, name="unit").to_csv(RAW / "openmeteo_weather_units.csv", index_label="variable")
        print("Units saved to openmeteo_weather_units.csv")


if __name__ == "__main__":
    main()
