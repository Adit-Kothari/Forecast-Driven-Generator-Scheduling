r"""
Calibrate the LIVE satellite sunlight to the level the model was trained on.

The model was trained on NSRDB/CAMS satellite sunlight scaled month by month to NASA POWER
(see build_master_dataset.py). The live dashboard uses a different satellite feed (Open-Meteo
Satellite Radiation API), which has its own small bias. This script downloads that feed for
2025, compares it with NASA POWER for the same hours, and saves one factor per month:

    factor(month) = NASA sunlight total / live-satellite sunlight total

Run once (needs internet, no key):  python src/calibrate_live_satellite.py
Output: models/live_satellite_factors.csv  (used by live_forecast.py; commit it)
"""
import time

import numpy as np
import pandas as pd
import requests

import forecast_lib as fl
from build_master_dataset import nasa_hourly

URL = "https://satellite-api.open-meteo.com/v1/archive"
YEAR = 2025


def fetch_month(cfg: dict, start: pd.Timestamp) -> pd.Series:
    end = start + pd.offsets.MonthEnd(0)
    s = cfg["site"]
    params = {"latitude": s["latitude"], "longitude": s["longitude"], "timezone": "Asia/Kolkata",
              "hourly": "shortwave_radiation", "models": "satellite_radiation_seamless",
              "start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d")}
    for attempt in range(3):
        try:
            r = requests.get(URL, params=params, timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(10)
    h = r.json()["hourly"]
    ghi = pd.Series(h["shortwave_radiation"], index=pd.to_datetime(h["time"]), dtype=float)
    ghi.index = ghi.index - pd.Timedelta(hours=1)       # backward average -> label by hour start
    return ghi


def main():
    cfg = fl.load_config()
    parts = []
    for m in range(1, 13):
        start = pd.Timestamp(YEAR, m, 1)
        print(f"Downloading live-satellite sunlight for {start:%b %Y}...")
        parts.append(fetch_month(cfg, start))
        time.sleep(1)
    sat = pd.concat(parts)
    sat = sat[~sat.index.duplicated()]

    nasa = nasa_hourly()["ghi_nasa"]
    both = pd.concat([sat.rename("sat"), nasa.rename("nasa")], axis=1, join="inner").dropna()
    both = both[(both["sat"] > 0) | (both["nasa"] > 0)]            # daylight only
    if both.empty:
        raise SystemExit("No overlapping hours with NASA POWER. Is data/raw/nasa_power_pilani_2025.csv present?")

    monthly = both.groupby(both.index.month).sum()
    out = pd.DataFrame({"month": monthly.index,
                        "factor": (monthly["nasa"] / monthly["sat"]).round(4).to_numpy(),
                        "hours": both.groupby(both.index.month).size().to_numpy(),
                        "year": YEAR})
    # A month far from the others points to bad data in that month (a gap or a source switch),
    # not a real bias: keep the raw value for reference but use the median of all months.
    med = out["factor"].median()
    out["raw_factor"] = out["factor"]
    odd = (out["factor"] - med).abs() > 0.15 * med
    if odd.any():
        print(f"Months {out.loc[odd, 'month'].tolist()} are far from the median factor {med:.3f}: "
              "replaced with the median (raw value kept in raw_factor).")
    out.loc[odd, "factor"] = round(med, 4)
    out.to_csv(fl.MODELS / "live_satellite_factors.csv", index=False)

    r = np.corrcoef(both["sat"], both["nasa"])[0, 1]
    print(out.to_string(index=False))
    print(f"Hourly correlation with NASA: {r:.3f}   overall factor: {both['nasa'].sum() / both['sat'].sum():.3f}")
    print("Saved models/live_satellite_factors.csv")


if __name__ == "__main__":
    main()
