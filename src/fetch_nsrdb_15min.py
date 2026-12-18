r"""
Download 15-minute solar and weather data for BITS Pilani from NREL's National Solar
Radiation Database (NSRDB), METEOSAT IODC region (India), PSM v3, 4 km grid.

Before running, get a free API key at https://developer.nlr.gov/signup/ and set it
in the same PowerShell window (never paste the key into code, chat or GitHub):

    $env:NSRDB_API_KEY = "your-key"
    $env:NSRDB_EMAIL   = "the email you registered with"

Run from the project folder:  python src\fetch_nsrdb_15min.py
Output: data/raw/nsrdb_iodc_pilani_<year>_15min.csv  (times converted to IST)
"""
import os
import time
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 28.3639, 75.5870
YEARS = [2017, 2018, 2019]      # years listed for this dataset; add more if the docs list them
HOSTS = ["https://developer.nlr.gov", "https://developer.nrel.gov"]   # NREL's site moved to nlr.gov
PATH = "/api/nsrdb/v2/solar/msg-iodc-download.csv"

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def fetch_year(year: int, key: str, email: str) -> pd.DataFrame:
    query = {
        "api_key": key,
        "email": email,
        "wkt": f"POINT({LON} {LAT})",   # longitude first, then latitude
        "names": str(year),
        "interval": "15",               # minutes
        "utc": "true",                  # get UTC, convert to IST below
        "leap_day": "true",
    }
    last_error = None
    for host in HOSTS:
        try:
            reply = requests.get(host + PATH, params=query, timeout=300)
            reply.raise_for_status()
            break
        except requests.RequestException as err:
            last_error = err
    else:
        raise last_error

    lines = reply.text.splitlines()
    # NSRDB CSVs: two lines of site information, then the column names, then the data
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(lines[2:])))
    time_utc = pd.to_datetime(df[["Year", "Month", "Day", "Hour", "Minute"]])
    df.index = (time_utc.dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata").dt.tz_localize(None))
    df.index.name = "time_ist"
    df = df.drop(columns=["Year", "Month", "Day", "Hour", "Minute"])
    (RAW / "nsrdb_iodc_site_info.txt").write_text("\n".join(lines[:2]))
    return df


def main() -> None:
    key = os.environ.get("NSRDB_API_KEY")
    email = os.environ.get("NSRDB_EMAIL")
    if not key or not email:
        raise SystemExit("Set NSRDB_API_KEY and NSRDB_EMAIL first (see the top of this file).")
    RAW.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        out = RAW / f"nsrdb_iodc_pilani_{year}_15min.csv"
        if out.exists():
            print(f"{year}: already downloaded, skipping")
            continue
        print(f"{year}: downloading (can take a minute)...")
        df = fetch_year(year, key, email)
        df.to_csv(out)
        print(f"{year}: {len(df)} rows, columns: {', '.join(df.columns)}")
        time.sleep(3)   # stay well within the API's rate limit


if __name__ == "__main__":
    main()
