r"""
Live solar energy forecast for BITS Pilani, for the dashboard.

Every run:
 1. downloads the last 3 days of satellite sunlight (Open-Meteo Satellite Radiation API,
    10- or 15-minute values) and weather (Open-Meteo Forecast API),
 2. builds the same hourly table the model was trained on,
 3. forecasts energy for the next 4 hours after "now". Satellite data arrives up to a few
    hours late, so the forecast is made from the latest complete hour of satellite data with
    the model for the matching longer horizon (e.g. data up to 18:00 at 20:10 -> the hours
    21:00-01:00 are 4-7 hours past the data, so the 4..7 h models are used),
 4. writes <out>/latest.json for the dashboard and adds the forecasts to <out>/history.csv,
    filling in the actual energy once the satellite has seen those hours.

    python src/live_forecast.py                                 # live, writes data/live/dashboard/
    python src/live_forecast.py --out site/data                 # what the GitHub workflow runs
    python src/live_forecast.py --replay "2025-07-10 12:00"     # test with stored data, no internet

No API key is needed. "Actual" energy means the satellite estimate, not the plant meter.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import forecast_lib as fl

SAT_URL = "https://satellite-api.open-meteo.com/v1/archive"
WX_URL = "https://api.open-meteo.com/v1/forecast"
FACTORS_FILE = fl.MODELS / "live_satellite_factors.csv"
HOUR_FACTORS_FILE = fl.MODELS / "live_hour_factors.csv"      # calibrate_live_by_hour.py
RANGE_ADJUST_FILE = fl.MODELS / "live_range_adjust.json"     # calibrate_live_range.py
MAX_WAIT_HOURS = 3       # satellite later than this = outage: fill recent hours from the weather model
DEFAULT_OUT = fl.ROOT / "data" / "live" / "dashboard"
TZ = "Asia/Kolkata"
PAST_DAYS = 3            # enough for the 24-hour lag feature and the 36-hour chart
KEEP_HISTORY_DAYS = 120
FMT = "%Y-%m-%dT%H:%M"


# ------------------------------------------------------------------ downloads
def get_json(url: str, params: dict) -> dict:
    """GET with 3 tries, because a free API can fail for a moment."""
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 400:            # wrong request: retrying will not help
                raise ValueError(f"{url} refused the request: {r.text[:300]}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def _sat_series(js: dict) -> pd.Series:
    block = js.get("minutely_15") or js.get("hourly")
    sat = pd.Series(block["shortwave_radiation"], index=pd.to_datetime(block["time"]), dtype=float)
    return sat[~sat.index.duplicated()].sort_index()


def fetch_satellite(cfg: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Satellite sunlight for whole days start..end: one row per hour, labelled by the hour's
    START in IST, calibrated, with the within-hour min / max / spread like the training table.

    Pilani is covered by two satellites, EUMETSAT IODC (a value every 15 min) and Himawari-9
    (every 10 min), and Open-Meteo picks between them automatically, so the time step can
    change within a download. Therefore:
      - the hourly mean is Open-Meteo's own hourly value (average over the PRECEDING hour,
        correct whatever the step), moved back one hour to label it by the hour's start;
      - the native 10/15-minute values are used only for the spread within each hour. Each is
        an average over the step before its time stamp, so it belongs to the hour that
        contains (time stamp - 1 minute), whatever the step length.
    """
    s = cfg["site"]
    base = {"latitude": s["latitude"], "longitude": s["longitude"], "timezone": TZ,
            "hourly": "shortwave_radiation", "models": "satellite_radiation_seamless",
            "start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d")}
    hourly = _sat_series(get_json(SAT_URL, base))
    native = _sat_series(get_json(SAT_URL, {**base, "temporal_resolution": "native"}))
    return satellite_hourly(hourly, native, live_factors())


def fetch_weather(cfg: dict) -> pd.DataFrame:
    """Hourly weather (the model's 'now' inputs) plus the weather model's own sunlight."""
    s = cfg["site"]
    js = get_json(WX_URL, {"latitude": s["latitude"], "longitude": s["longitude"], "timezone": TZ,
                           "hourly": ",".join(fl.NOW_COLUMNS + ["shortwave_radiation"]),
                           "past_days": PAST_DAYS, "forecast_days": 2})
    wx = pd.DataFrame(js["hourly"])
    wx.index = pd.to_datetime(wx.pop("time"))
    # Same rule as build_master_dataset.py: rain and sunlight are totals/averages over the
    # PRECEDING hour, so move them back one hour; the rest are values at the time shown.
    for col in ["precipitation", "shortwave_radiation"]:
        wx[col] = wx[col].shift(-1, freq="h").reindex(wx.index)
    return wx.rename(columns={"shortwave_radiation": "ghi_model"}).astype(float)


_FACTORS = None


def live_factors() -> dict:
    """Monthly factors that scale the live satellite to the NASA level used in training
    (made once by calibrate_live_satellite.py). Without them the factor is 1."""
    global _FACTORS
    if _FACTORS is not None:
        return _FACTORS
    if not FACTORS_FILE.exists():
        _FACTORS = {}
        return _FACTORS
    f = pd.read_csv(FACTORS_FILE)
    # Guard: a month far from the others is a data problem in that month, not a real bias.
    # Use the median of all months for it instead.
    med = f["factor"].median()
    odd = (f["factor"] - med).abs() > 0.15 * med
    for _, r in f[odd].iterrows():
        print(f"Calibration factor for month {int(r['month'])} ({r['factor']:.3f}) is far from the "
              f"median {med:.3f}; using the median.")
    f.loc[odd, "factor"] = med
    _FACTORS = dict(zip(f["month"], f["factor"]))
    return _FACTORS


_HOUR_FACTORS = None
USE_HOUR_FACTORS = True       # test_accuracy.py --raw switches this off


def hour_factors() -> dict:
    """Correction by (month, hour of day) on top of the monthly factors, so the live feed has
    the same shape through the day as the CAMS data the model was trained on
    (made by calibrate_live_by_hour.py). Without the file the factor is 1."""
    global _HOUR_FACTORS
    if not USE_HOUR_FACTORS:
        return {}
    if _HOUR_FACTORS is None:
        if HOUR_FACTORS_FILE.exists():
            f = pd.read_csv(HOUR_FACTORS_FILE)
            _HOUR_FACTORS = {(int(m), int(h)): float(v) for m, h, v in zip(f["month"], f["hour"], f["factor"])}
        else:
            _HOUR_FACTORS = {}
    return _HOUR_FACTORS


def apply_live_range_adjust(info: dict) -> bool:
    """Widen (or narrow) the 10-90% range for live data by the amounts calibrate_live_range.py
    found, so the range holds the actual value about 80% of the time on the live feed too.
    Horizons beyond the calibrated ones use the longest calibrated horizon's amount."""
    if not RANGE_ADJUST_FILE.exists():
        return False
    extra = {int(k): float(v) for k, v in json.loads(RANGE_ADJUST_FILE.read_text()).items()}
    longest = max(extra)
    for key, model in info["models"].items():
        h = int(key.lstrip("h"))
        model["range_calibration_delta"] = max(0.0, model["range_calibration_delta"] + extra.get(h, extra[longest]))
    return True


def fill_sky_gaps(df: pd.DataFrame, now: pd.Timestamp, fill_all: bool = False) -> pd.DataFrame:
    """Fill missing satellite hours with the weather model's sunlight (column ghi_model) and
    mark them in sky_from_model. The satellite feed for Pilani (IODC) has long gaps, e.g. 35-40%
    of daylight hours in May-July 2026.

    Normal case: only gaps BEFORE the latest satellite hour are filled; the latest hours are
    just delayed (up to about 2 h), and the forecast waits for them by using a longer horizon.
    Outage (no satellite hour for more than MAX_WAIT_HOURS) or fill_all: every finished hour
    without satellite data is filled. Within-hour spread stays empty for filled hours.
    """
    df = df.copy()
    df["sky_from_model"] = False
    if "ghi_model" not in df:
        return df
    finished = df.index + pd.Timedelta(hours=1) <= now
    measured = df["ghi_sat"].notna() & finished
    if fill_all or not measured.any():
        allowed = finished
    else:
        last = df.index[measured].max()
        outage = now - (last + pd.Timedelta(hours=1)) > pd.Timedelta(hours=MAX_WAIT_HOURS)
        allowed = finished if outage else (df.index < last)
    gap = df["ghi_sat"].isna() & df["ghi_model"].notna() & allowed
    df.loc[gap, "ghi_sat"] = df.loc[gap, "ghi_model"]
    df.loc[gap, "sky_from_model"] = True
    return df


def satellite_hourly(hourly: pd.Series, native: pd.Series, factors: dict) -> pd.DataFrame:
    """Hourly table from Open-Meteo's hourly values (end-labelled) and native 10/15-min values.
    See fetch_satellite() for why the two are combined this way. Values are scaled by the
    monthly factor and the (month, hour) factor."""
    by_hour = hour_factors()

    def scale(values: pd.Series, period_start: pd.DatetimeIndex) -> pd.Series:
        f = [factors.get(m, 1.0) * by_hour.get((m, h), 1.0) for m, h in zip(period_start.month, period_start.hour)]
        return values * np.asarray(f, dtype=float)

    hourly = hourly.copy()
    hourly.index = hourly.index - pd.Timedelta(hours=1)          # end label -> start label
    hourly = scale(hourly, hourly.index)

    native = native.dropna()
    hour_of = (native.index - pd.Timedelta("1min")).floor("h")   # the hour each value belongs to
    native = scale(native, hour_of)
    g = native.groupby(hour_of)
    spread = pd.DataFrame({"ghi_sat_min15": g.min(), "ghi_sat_max15": g.max(),
                           "ghi_sat_std15": g.std(), "n_steps": g.size(), "native_mean": g.mean()})
    spread.loc[spread["n_steps"] < 3, ["ghi_sat_min15", "ghi_sat_max15", "ghi_sat_std15", "native_mean"]] = np.nan

    out = pd.DataFrame({"ghi_sat": hourly}).join(spread, how="outer")
    # If the hourly value is missing but the native values cover the hour, use their mean
    out["ghi_sat"] = out["ghi_sat"].fillna(out["native_mean"])
    return out.drop(columns=["n_steps", "native_mean"])


# -------------------------------------------------------------- hourly tables
def live_table(cfg: dict, now: pd.Timestamp):
    wx = fetch_weather(cfg)
    meta = {"mode": "live", "calibrated": FACTORS_FILE.exists()}
    try:
        hourly = fetch_satellite(cfg, now - pd.Timedelta(days=PAST_DAYS), now)
        meta.update(sky_source="satellite (Open-Meteo Satellite Radiation API)", satellite_step_min=None,
                    hour_calibrated=HOUR_FACTORS_FILE.exists())
    except Exception as e:                                 # keep the dashboard alive
        print(f"Satellite data unavailable ({e}); using the weather model's sunlight instead.")
        hourly = pd.DataFrame({"ghi_sat": wx["ghi_model"]})
        meta.update(sky_source="weather model (satellite unavailable)", satellite_step_min=None,
                    calibrated=False)
    df = wx.join(hourly, how="left")
    return df, meta


def replay_table(now: pd.Timestamp):
    """Stored data, cut so that nothing after `now` is visible: a test without internet."""
    df = fl.load_hourly()
    df = df.loc[now - pd.Timedelta(days=PAST_DAYS): now - pd.Timedelta(hours=1)]
    return df, {"mode": "replay", "calibrated": True, "satellite_step_min": 15,
                "sky_source": "stored satellite data (replay test)"}


# ------------------------------------------------------------------- helpers
def clean(x):
    """JSON-safe value: NaN -> None, numpy numbers -> Python numbers."""
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(x) else round(float(x), 2)
    if isinstance(x, np.integer):
        return int(x)
    return x


def status(start: pd.Timestamp, now: pd.Timestamp) -> str:
    if start + pd.Timedelta(hours=1) <= now:
        return "past"
    return "now" if start <= now else "upcoming"


def update_history(path: Path, new_rows: list, actual_kwh: pd.Series, now: pd.Timestamp) -> pd.DataFrame:
    # horizon_h: hours from the data hour (which model); ahead_h: hours from the run time
    cols = ["issued_ist", "target_ist", "horizon_h", "ahead_h", "low_kwh", "forecast_kwh", "high_kwh", "actual_kwh"]
    parts = [pd.read_csv(path)] if path.exists() else []
    if new_rows:
        parts.append(pd.DataFrame(new_rows, columns=cols))
    if not parts:
        return pd.DataFrame(columns=cols)
    hist = pd.concat(parts, ignore_index=True).reindex(columns=cols)   # older files lack ahead_h
    hist["actual_kwh"] = hist["actual_kwh"].astype(float)
    hist = hist.drop_duplicates(["issued_ist", "horizon_h"], keep="last")
    # Fill in actual energy for target hours the satellite has now seen
    known = actual_kwh.dropna()
    known.index = known.index.strftime(FMT)
    missing = hist["actual_kwh"].isna() & hist["target_ist"].isin(known.index)
    if missing.any():
        hist.loc[missing, "actual_kwh"] = hist.loc[missing, "target_ist"].map(known).astype(float).round(1)
    cutoff = (now - pd.Timedelta(days=KEEP_HISTORY_DAYS)).strftime(FMT)
    hist = hist[hist["target_ist"] >= cutoff].sort_values(["target_ist", "horizon_h"])
    hist.to_csv(path, index=False)
    return hist


def track_record(hist: pd.DataFrame, now: pd.Timestamp, hours_ahead: int, ref: dict) -> dict:
    """How the live forecasts have done over the last 7 days, once actuals are known,
    by hours ahead of the run time. The 2025 test error to compare with is the average
    over the model horizons those forecasts actually used."""
    since = (now - pd.Timedelta(days=7)).strftime(FMT)
    done = hist[(hist["target_ist"] >= since) & hist["actual_kwh"].notna()].copy()
    by_h = []
    for a in range(1, hours_ahead + 1):
        d = done[done["ahead_h"] == a]
        if d.empty:
            by_h.append({"ahead_h": a, "n": 0, "ref_mae_kwh": None})
            continue
        inside = (d["actual_kwh"] >= d["low_kwh"]) & (d["actual_kwh"] <= d["high_kwh"])
        refs = [ref.get(str(int(h)), {}).get("mae_kwh") for h in d["horizon_h"]]
        refs = [r for r in refs if r is not None]
        by_h.append({"ahead_h": a, "n": int(len(d)),
                     "mae_kwh": round(float((d["forecast_kwh"] - d["actual_kwh"]).abs().mean()), 1),
                     "coverage_pct": round(100 * float(inside.mean()), 1),
                     "ref_mae_kwh": round(float(np.mean(refs)), 1) if refs else None})
    since48 = (now - pd.Timedelta(hours=48)).strftime(FMT)
    h1 = hist[(hist["ahead_h"] == 1) & (hist["target_ist"] >= since48)]
    recent = [{k: clean(v) for k, v in r.items()} for r in
              h1[["target_ist", "low_kwh", "forecast_kwh", "high_kwh", "actual_kwh"]].to_dict("records")]
    return {"by_horizon": by_h, "recent_h1": recent}


def test_reference(cfg: dict) -> dict:
    """Energy error and range coverage on the 2025 test year, to compare live results with."""
    f = fl.REPORTS / "forecast_metrics.csv"
    if not f.exists():
        return {}
    m = pd.read_csv(f)
    m = m[m["period"] == "test"]
    ref = {}
    for h, d in m.groupby("horizon_h"):
        mae = d.loc[d["model"] == "lightgbm", "energy_mae_kwh"].dropna()
        cov = d["coverage_10_90_pct"].dropna()
        ref[str(int(h))] = {"mae_kwh": round(float(mae.iloc[0]), 1) if len(mae) else None,
                            "coverage_pct": round(float(cov.iloc[0]), 1) if len(cov) else None}
    return ref


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Live solar energy forecast for the dashboard")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="folder for latest.json and history.csv")
    ap.add_argument("--replay", help='test with stored data as if it were this IST time, e.g. "2025-07-10 12:00"')
    args = ap.parse_args()

    cfg = fl.load_config()
    info, boosters = fl.load_models(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    min_clear = cfg["forecast"]["min_clear_sky_wm2"]

    if args.replay:
        now = pd.Timestamp(args.replay)
        df, meta = replay_table(now)
    else:
        now = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min")
        df, meta = live_table(cfg, now)

    # One row per hour from 3 days ago to 24 hours ahead. Future rows carry no measurements;
    # they are only there so pvlib can give clear-sky sunlight for the target hours.
    idx = pd.date_range(now.floor("D") - pd.Timedelta(days=PAST_DAYS), now.floor("h") + pd.Timedelta(hours=24), freq="h")
    df = df.reindex(idx)
    truth = df["ghi_sat"].where(df.index + pd.Timedelta(hours=1) <= now)   # measured sunlight only
    if meta["mode"] == "live" and meta["sky_source"].startswith("satellite"):
        df = fill_sky_gaps(df, now)
        filled = int(df.loc[df.index >= now - pd.Timedelta(hours=36), "sky_from_model"].sum())
        if filled:
            print(f"{filled} hour(s) in the last 36 h had no satellite data: filled from the weather model.")
    else:
        df["sky_from_model"] = False
    df = fl.add_clear_sky(df, cfg)
    if meta["mode"] == "live":
        meta["range_adjusted"] = apply_live_range_adjust(info)

    seen = df.index[df["ghi_sat"].notna() & (df.index + pd.Timedelta(hours=1) <= now)]
    if seen.empty:
        raise SystemExit("No complete hour of sunlight data in the last 3 days: cannot forecast.")
    issued = seen[-1]
    data_until = issued + pd.Timedelta(hours=1)
    # Hide anything after the issue hour, so the forecast cannot see it
    df.loc[df.index > issued, ["ghi_sat", "csi", "ghi_sat_min15", "ghi_sat_max15", "ghi_sat_std15"]] = np.nan

    # The next `hours_ahead` hours that have not started yet, and the model horizon
    # (hours after the data hour) that reaches each of them.
    hours_ahead = cfg["forecast"].get("live_hours_ahead", 4)
    max_h = max(fl.model_horizons(cfg))
    first = now.ceil("h")
    lead = int((first - issued) / pd.Timedelta(hours=1))
    horizons = [lead + k for k in range(hours_ahead) if lead + k <= max_h]
    if len(horizons) < hours_ahead:
        print(f"Satellite data is {lead} h behind: models reach only {max_h} h past the data, "
              f"so {hours_ahead - len(horizons)} of the next {hours_ahead} hours cannot be forecast.")

    results = fl.forecast_at(df, issued, cfg, info, boosters, horizons)
    forecasts, new_hist = [], []
    for r in results:
        start = r["target_ist"]
        ahead = int((start - first) / pd.Timedelta(hours=1)) + 1
        item = {"ahead_h": ahead, "horizon_h": r["horizon_h"], "start_ist": start.strftime(FMT),
                "end_ist": (start + pd.Timedelta(hours=1)).strftime(FMT),
                "status": status(start, now), "night": r["night"]}
        if not r["night"]:
            item.update({k: r[k] for k in ("low_kwh", "forecast_kwh", "high_kwh", "clear_sky_kwh", "forecast_csi")})
            new_hist.append([issued.strftime(FMT), start.strftime(FMT), r["horizon_h"], ahead,
                             r["low_kwh"], r["forecast_kwh"], r["high_kwh"], np.nan])
        forecasts.append(item)

    # Actual (satellite) and clear-sky energy for every hour, for the chart and the history
    actual_kwh = pd.Series(fl.energy_kwh(truth.fillna(0), cfg), index=df.index).where(truth.notna())
    clear_kwh = pd.Series(fl.energy_kwh(df["clear_ghi"], cfg), index=df.index)
    last_target = results[-1]["target_ist"] if results else issued
    window = df.loc[issued - pd.Timedelta(hours=35): last_target].index
    series = [{"t": t.strftime(FMT), "actual_kwh": clean(actual_kwh[t]), "clear_kwh": clean(clear_kwh[t]),
               "sky_from_model": bool(df.loc[t, "sky_from_model"])} for t in window]

    hist = update_history(out / "history.csv", new_hist, actual_kwh, now)

    reference = test_reference(cfg)
    w = df.loc[issued]
    today = df.loc[now.strftime("%Y-%m-%d")]
    daylight_ahead = df.index[(df["clear_ghi"] > min_clear) & (df.index >= now.floor("h"))]
    latest = {
        "site": cfg["site"]["name"],
        "plant": {"capacity_kw": cfg["plant"]["capacity_kw"],
                  "performance_ratio": cfg["plant"]["performance_ratio"]},
        "generated_ist": now.strftime(FMT),
        "issued_for_hour_ist": issued.strftime(FMT),
        "data_until_ist": data_until.strftime(FMT),
        "data_delay_min": int((now - data_until) / pd.Timedelta("1min")),
        "stale": bool(now - data_until > pd.Timedelta(hours=3)),
        **meta,
        "latest_hour_from_model": bool(w["sky_from_model"]),
        "now": {"csi": clean(w["csi"]), "cloud_cover": clean(w["cloud_cover"]),
                "cloud_cover_low": clean(w["cloud_cover_low"]),
                "temperature_2m": clean(w["temperature_2m"]),
                "relative_humidity_2m": clean(w["relative_humidity_2m"]),
                "wind_speed_10m": clean(w["wind_speed_10m"]),
                "surface_pressure": clean(w["surface_pressure"]),
                "rain_last_3h": clean(df.loc[issued - pd.Timedelta(hours=2): issued, "precipitation"].sum(min_count=1))},
        "forecasts": forecasts,
        "next_daylight_ist": daylight_ahead[0].strftime(FMT) if len(daylight_ahead) else None,
        "today": {"date": now.strftime("%Y-%m-%d"),
                  "actual_so_far_kwh": clean(actual_kwh[today.index].sum(min_count=1)),
                  "clear_sky_total_kwh": clean(clear_kwh[today.index].sum())},
        "series": series,
        "track": track_record(hist, now, hours_ahead, reference),
        "test_reference": reference,
    }
    (out / "latest.json").write_text(json.dumps(latest, indent=1))

    print(f"{meta['mode']} run at {now:%Y-%m-%d %H:%M} IST; data up to {data_until:%H:%M} "
          f"({latest['data_delay_min']} min old); source: {meta['sky_source']}")
    for f in forecasts:
        txt = "night" if f["night"] else f"{f['low_kwh']:.0f} / {f['forecast_kwh']:.0f} / {f['high_kwh']:.0f} kWh"
        print(f"  {f['start_ist'][11:]}-{f['end_ist'][11:]}  +{f['ahead_h']} h from now "
              f"({f['horizon_h']} h model)  [{f['status']}]  {txt}")
    print(f"Wrote {out / 'latest.json'} and history.csv ({len(hist)} rows)")


if __name__ == "__main__":
    main()
