r"""
Download 15-minute solar radiation for BITS Pilani, 2020-2025, from the CAMS Radiation
Service (Copernicus Atmosphere Monitoring Service), through pvlib.

This fills the years after NREL's India dataset (2017-2019) ends.
CAMS gives radiation only (GHI, direct, diffuse, and clear-sky values), not weather.

Before running:
1. Create a free account at https://www.soda-pro.com (use your email).
2. In the same PowerShell window:   $env:SODA_EMAIL = "your registered email"

First test one week, to check that Pilani is inside CAMS coverage:
    python src\fetch_cams_15min.py --test
Then download everything:
    python src\fetch_cams_15min.py

Output: data/raw/cams_pilani_<year>_15min.csv  (times converted to IST)
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
from pvlib import iotools

LAT, LON, ALTITUDE = 28.3639, 75.5870, 294   # altitude in m, from the NSRDB site info
YEARS = list(range(2020, 2026))

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def fetch(start: str, end: str, email: str) -> pd.DataFrame:
    result = iotools.get_cams(
        latitude=LAT, longitude=LON, start=start, end=end, email=email,
        identifier="cams_radiation",   # all-sky radiation (with clouds); "mcclear" = clear sky only
        altitude=ALTITUDE,
        time_step="15min",
        time_ref="UT",
        integrated=False,              # average power in W/m2, not energy in Wh/m2
        timeout=300,
    )
    data = result[0] if isinstance(result, tuple) else result
    data = data.drop(columns=["Observation period"], errors="ignore")   # same times, in UTC text
    data.index = data.index.tz_convert("Asia/Kolkata").tz_localize(None)
    data.index.name = "time_ist"
    return data


def main() -> None:
    email = os.environ.get("SODA_EMAIL")
    if not email:
        raise SystemExit("Set SODA_EMAIL first (see the top of this file).")
    RAW.mkdir(parents=True, exist_ok=True)

    if "--test" in sys.argv:
        df = fetch("2020-01-01", "2020-01-07", email)
        print(df.head(40).to_string())
        print(f"\n{len(df)} rows. Columns: {', '.join(df.columns)}")
        print("If GHI is above zero in daytime and zero at night, Pilani is covered: run without --test.")
        return

    for year in YEARS:
        out = RAW / f"cams_pilani_{year}_15min.csv"
        if out.exists():
            print(f"{year}: already downloaded, skipping")
            continue
        print(f"{year}: downloading...")
        df = fetch(f"{year}-01-01", f"{year}-12-31", email)
        df.to_csv(out)
        print(f"{year}: {len(df)} rows, {int(df.isna().sum().sum())} missing values -> {out.name}")
        time.sleep(5)


if __name__ == "__main__":
    main()
