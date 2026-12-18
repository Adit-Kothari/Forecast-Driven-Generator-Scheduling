r"""
Download hourly solar irradiance and temperature for BITS Pilani from NASA POWER.

Run from the project folder:  python src\fetch_nasa_power.py
Output: data/raw/nasa_power_pilani_<year>.csv  (one file per year)
"""
from pathlib import Path

import pandas as pd
import requests

# BITS Pilani campus (Wikipedia)
LAT, LON = 28.3639, 75.5870

# ALLSKY_SFC_SW_DWN = sunlight on a flat surface, real sky (GHI), W/m^2
# CLRSKY_SFC_SW_DWN = the same if the sky were perfectly clear, W/m^2
# T2M               = air temperature at 2 m, deg C
PARAMS = "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,T2M"
URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
YEARS = list(range(2001, 2026))   # NASA POWER hourly data starts in 2001

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def fetch_year(year: int) -> pd.DataFrame:
    query = {
        "parameters": PARAMS,
        "community": "RE",          # renewable-energy community: units suited to solar work
        "latitude": LAT,
        "longitude": LON,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
        "time-standard": "LST",     # local solar time, close to Indian time
    }
    reply = requests.get(URL, params=query, timeout=180)
    reply.raise_for_status()                      # stop with an error if the request failed
    values = reply.json()["properties"]["parameter"]

    df = pd.DataFrame(values)                     # one column per parameter
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    df.index.name = "time"
    df = df.replace(-999, float("nan"))           # NASA marks missing values as -999
    return df


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        out = RAW / f"nasa_power_pilani_{year}.csv"
        if out.exists():
            print(f"{year}: already downloaded, skipping")
            continue
        print(f"{year}: downloading...")
        df = fetch_year(year)
        df.to_csv(out)
        missing = int(df.isna().sum().sum())
        print(f"{year}: {len(df)} hours saved to {out.name}, {missing} missing values")


if __name__ == "__main__":
    main()
