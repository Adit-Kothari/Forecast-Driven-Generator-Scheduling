r"""
Check which years NREL's NSRDB can give for BITS Pilani after 2019.

Tries a tiny request (one year, one column) for each candidate dataset and year,
and prints whether NREL accepts it. Nothing is saved.

Needs the same settings as fetch_nsrdb_15min.py:
    $env:NSRDB_API_KEY = "your-key"
    $env:NSRDB_EMAIL   = "your registered email"
Run:  python src\probe_nsrdb_years.py
"""
import os
import time

import requests

LAT, LON = 28.3639, 75.5870
HOSTS = ["https://developer.nlr.gov", "https://developer.nrel.gov"]

# (dataset name, API path, interval in minutes, years to try)
CANDIDATES = [
    ("Meteosat IODC (India)", "/api/nsrdb/v2/solar/msg-iodc-download.csv", 15, range(2020, 2026)),
    ("Himawari 2016-2020", "/api/nsrdb/v2/solar/himawari-download.csv", 10, [2020]),
]


def try_one(path: str, interval: int, year: int, key: str, email: str) -> str:
    query = {"api_key": key, "email": email, "wkt": f"POINT({LON} {LAT})",
             "names": str(year), "interval": str(interval), "utc": "true",
             "attributes": "ghi"}
    for host in HOSTS:
        try:
            reply = requests.get(host + path, params=query, timeout=120)
        except requests.RequestException as err:
            last = f"connection failed: {err}"
            continue
        if reply.ok and reply.text.startswith("Source"):
            rows = len(reply.text.splitlines()) - 3
            return f"AVAILABLE ({rows} rows)"
        return f"not available - HTTP {reply.status_code}: {reply.text[:300]}"
    return last


def main() -> None:
    key, email = os.environ.get("NSRDB_API_KEY"), os.environ.get("NSRDB_EMAIL")
    if not key or not email:
        raise SystemExit("Set NSRDB_API_KEY and NSRDB_EMAIL first.")
    for name, path, interval, years in CANDIDATES:
        for year in years:
            print(f"{name}, {year}: {try_one(path, interval, year, key, email)}")
            time.sleep(2)


if __name__ == "__main__":
    main()
