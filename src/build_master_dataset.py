"""
Build one clean hourly table (and one 15-minute table) of solar and weather data for
BITS Pilani, with every source on the same clock: Indian Standard Time, and each row
labelled by the START of its period (row 12:00 = 12:00 to 13:00 IST).

Inputs (data/raw):
  nasa_power_pilani_<year>.csv        hourly, UTC+5 labels      sunlight, temperature
  openmeteo_weather_pilani_<year>.csv hourly, IST, period-ending weather
  nsrdb_iodc_pilani_<year>_15min.csv  15 min, IST start labels  2017-2019
  cams_pilani_<year>_15min.csv        15 min, IST start labels  2020-2025

Outputs (data/processed):
  pilani_15min.csv   satellite sunlight every 15 min, 2017-2025, corrected to NASA
  pilani_hourly.csv  everything per hour: the table the forecast model trains on

Run:  python src\build_master_dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def load(pattern: str, index_col: str) -> pd.DataFrame:
    files = sorted(RAW.glob(pattern))
    if not files:
        return pd.DataFrame()
    df = pd.concat(pd.read_csv(f, index_col=index_col, parse_dates=True) for f in files)
    return df[~df.index.duplicated()].sort_index()


# ---------------------------------------------------------------- NASA POWER (hourly)
def nasa_hourly() -> pd.DataFrame:
    df = load("nasa_power_pilani_*.csv", "time")
    df = df.rename(columns={"ALLSKY_SFC_SW_DWN": "ghi_nasa",
                            "CLRSKY_SFC_SW_DWN": "ghi_clear_nasa", "T2M": "temp_nasa"})
    # NASA labels are hour starts in UTC+5, i.e. 30 min before IST hour starts.
    # Each IST hour overlaps two NASA hours by half: split every NASA hour into two
    # 30-minute halves, then average the halves that fall in each IST hour.
    df.index = df.index + pd.Timedelta("30min")
    halves = df.resample("30min").ffill(limit=1)
    return halves.resample("h").mean()


# ---------------------------------------------------------- Open-Meteo weather (hourly)
def weather_hourly() -> pd.DataFrame:
    df = load("openmeteo_weather_pilani_*.csv", "time")
    if df.empty:
        return df
    # Sunlight and rain are totals or averages over the PRECEDING hour: shift them so
    # the row is labelled by the start of that hour. Temperature, humidity, cloud cover,
    # wind and pressure are values at the time shown, so they stay where they are.
    period_cols = ["precipitation", "shortwave_radiation", "direct_radiation", "diffuse_radiation"]
    period_cols = [c for c in period_cols if c in df.columns]
    df[period_cols] = df[period_cols].shift(-1, freq="h").reindex(df.index)
    df = df.rename(columns={"shortwave_radiation": "ghi_openmeteo",
                            "direct_radiation": "direct_openmeteo",
                            "diffuse_radiation": "diffuse_openmeteo"})
    return df


# ---------------------------------------------- 15-minute satellite sunlight, 2017-2025
def satellite_15min() -> pd.DataFrame:
    parts = []
    ns = load("nsrdb_iodc_pilani_*_15min.csv", "time_ist")
    if not ns.empty:
        parts.append(pd.DataFrame({
            "ghi": ns["GHI"], "ghi_clear": ns["Clearsky GHI"],
            "dni": ns["DNI"], "dhi": ns["DHI"],
            "cloud_type": ns["Cloud Type"], "aerosol_depth": ns["Aerosol Optical Depth"],
            "filled": (ns["Fill Flag"] != 0).astype(int), "source": "nsrdb"}))
    cams = load("cams_pilani_*_15min.csv", "time_ist")
    if not cams.empty:
        parts.append(pd.DataFrame({
            "ghi": cams["ghi"], "ghi_clear": cams["ghi_clear"],
            "dni": cams["dni"], "dhi": cams["dhi"],
            "cloud_type": np.nan, "aerosol_depth": np.nan,
            "filled": (cams["Reliability"] < 1).astype(int), "source": "cams"}))
    df = pd.concat(parts).sort_index()
    return df[~df.index.duplicated(keep="first")]


def correction_factors(sat: pd.DataFrame, nasa: pd.DataFrame) -> pd.DataFrame:
    """Monthly factors that scale each satellite source to NASA's level.

    NASA covers 2001-2025 with one method, so it is the common reference: both NSRDB and
    CAMS are scaled to it, which removes the jump when the source changes in 2020.
    """
    hourly = sat.groupby("source")["ghi"].resample("h").mean().reset_index(level=0)
    rows = []
    for source, s in hourly.groupby("source"):
        both = pd.concat([s["ghi"], nasa["ghi_nasa"]], axis=1, join="inner").dropna()
        if both.empty:
            print(f"  {source}: no NASA overlap yet, left uncorrected "
                  "(run fetch_nasa_power.py for 2001-2025)")
            continue
        monthly = both.groupby(both.index.month).sum()
        factor = monthly["ghi_nasa"] / monthly["ghi"]
        for month, f in factor.items():
            rows.append({"source": source, "month": month, "factor": f,
                         "years": f"{both.index.year.min()}-{both.index.year.max()}"})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading...")
    nasa, weather, sat = nasa_hourly(), weather_hourly(), satellite_15min()

    print("Correcting satellite sunlight to NASA level:")
    factors = correction_factors(sat, nasa)
    sat["correction"] = 1.0
    for _, r in factors.iterrows():
        mask = (sat["source"] == r["source"]) & (sat.index.month == r["month"])
        sat.loc[mask, "correction"] = r["factor"]
    for col in ["ghi", "ghi_clear", "dni", "dhi"]:
        sat[f"{col}_corr"] = sat[col] * sat["correction"]
    if not factors.empty:
        print(factors.pivot(index="month", columns="source", values="factor").round(3).to_string())
        factors.to_csv(OUT / "satellite_correction_factors.csv", index=False)
    sat.to_csv(OUT / "pilani_15min.csv", index_label="time_ist")

    # Hourly summary of the 15-minute data, including how much sunlight swung in the hour
    g = sat.resample("h")
    sat_h = pd.DataFrame({
        "ghi_sat": g["ghi_corr"].mean(),
        "ghi_clear_sat": g["ghi_clear_corr"].mean(),
        "dni_sat": g["dni_corr"].mean(),
        "dhi_sat": g["dhi_corr"].mean(),
        "ghi_sat_min15": g["ghi_corr"].min(),
        "ghi_sat_max15": g["ghi_corr"].max(),
        "ghi_sat_std15": g["ghi_corr"].std(),
        "cloud_type": g["cloud_type"].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan),
        "aerosol_depth": g["aerosol_depth"].mean(),
        "filled_share": g["filled"].mean(),
        "sat_source": g["source"].first(),
    })

    table = nasa.join(sat_h, how="outer").join(weather, how="outer")
    # Clear-sky index: actual / clear-sky sunlight (1 = clear, near 0 = heavy cloud).
    # Only meaningful in daylight, so night and very low sun are left empty.
    table["csi_sat"] = (table["ghi_sat"] / table["ghi_clear_sat"]).where(table["ghi_clear_sat"] > 50).clip(0, 1.5)
    table["csi_nasa"] = (table["ghi_nasa"] / table["ghi_clear_nasa"]).where(table["ghi_clear_nasa"] > 50).clip(0, 1.5)
    table.index.name = "time_ist"
    table.to_csv(OUT / "pilani_hourly.csv")

    print(f"\npilani_15min.csv : {len(sat):,} rows, {sat.index.min()} to {sat.index.max()}")
    print(f"pilani_hourly.csv: {len(table):,} rows, {table.index.min()} to {table.index.max()}")
    print("Years available per column group:")
    for name, col in [("NASA sunlight", "ghi_nasa"), ("Satellite 15-min", "ghi_sat"),
                      ("Open-Meteo weather", "cloud_cover")]:
        if col in table:
            yrs = table[col].dropna().index.year
            print(f"  {name:20s} {yrs.min()}-{yrs.max()}  ({table[col].notna().sum():,} hours)")


if __name__ == "__main__":
    main()
