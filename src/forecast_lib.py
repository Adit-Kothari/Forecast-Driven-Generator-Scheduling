"""
Shared building blocks for the solar energy forecast: settings, feature table,
baselines, error measures and energy conversion. Used by train_forecast.py and
predict_forecast.py. All paths are relative to the project folder, so the code
runs the same on Windows, macOS and Linux.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pvlib.location import Location

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config.json"
HOURLY_FILE = ROOT / "data" / "processed" / "pilani_hourly.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# Weather and sky values known at the moment of forecasting (hour t).
NOW_COLUMNS = ["cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
               "relative_humidity_2m", "temperature_2m", "precipitation",
               "surface_pressure", "wind_speed_10m"]


def load_config() -> dict:
    return json.loads(CONFIG_FILE.read_text())


def load_hourly() -> pd.DataFrame:
    """The master hourly table (built by build_master_dataset.py), 2017 onwards."""
    if not HOURLY_FILE.exists():
        raise SystemExit("data/processed/pilani_hourly.csv is missing. "
                         "Run: python src/build_master_dataset.py")
    df = pd.read_csv(HOURLY_FILE, index_col="time_ist", parse_dates=True, low_memory=False)
    df = df.loc["2017-01-01":]
    return df.asfreq("h")          # one row per hour, no gaps, so shift(n) = n hours


def add_clear_sky(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Clear-sky sunlight from astronomy alone (pvlib, Ineichen model with long-term
    average haze for the site), at the middle of each hour.

    Why not use the satellite files' own clear-sky values? They include the actual dust
    and haze of that hour, which is not known in advance. Using them for a future hour
    would leak information. This version is known for any future hour, and because it
    assumes average haze, dust storms show up as a lower clear-sky index.
    """
    s = cfg["site"]
    site = Location(s["latitude"], s["longitude"], tz=s["timezone"], altitude=s["altitude_m"])
    mid_hour = (df.index + pd.Timedelta("30min")).tz_localize(s["timezone"])
    cs = site.get_clearsky(mid_hour, model="ineichen")
    df = df.copy()
    df["clear_ghi"] = cs["ghi"].to_numpy()
    df["csi"] = (df["ghi_sat"] / df["clear_ghi"]).where(df["clear_ghi"] > cfg["forecast"]["min_clear_sky_wm2"]).clip(0, 1.5)
    return df


def make_features(df: pd.DataFrame, horizon: int, min_clear: float) -> pd.DataFrame:
    """One row per forecast: issued at hour t, for the target hour t + horizon.

    Every input uses only values up to hour t, except sun-position values for the
    target hour (clear-sky sunlight, hour, day of year), which are known in advance
    from astronomy.
    """
    h = horizon
    clear = df["clear_ghi"]                              # from add_clear_sky()
    csi = df["csi"]                                      # empty at night / low sun
    f = pd.DataFrame(index=df.index)

    # Recent sky state (clear-sky index now and in the previous hours)
    f["csi_now"] = csi
    f["csi_lag1"] = csi.shift(1)
    f["csi_lag2"] = csi.shift(2)
    f["csi_same_hour_yesterday"] = csi.shift(24 - h)    # target hour, one day earlier
    f["csi_mean_3h"] = csi.rolling(3, min_periods=1).mean()
    # How much sunlight swung within the current hour (15-minute data), scaled by clear sky
    f["variability_now"] = (df["ghi_sat_std15"] / clear).where(clear > min_clear)
    f["range_now"] = ((df["ghi_sat_max15"] - df["ghi_sat_min15"]) / clear).where(clear > min_clear)

    # Weather now (in live use these come from current observations)
    for col in NOW_COLUMNS:
        f[f"{col}_now"] = df[col]
    f["pressure_change_3h"] = df["surface_pressure"] - df["surface_pressure"].shift(3)
    f["rain_last_3h"] = df["precipitation"].rolling(3, min_periods=1).sum()

    # Sun position for the target hour (known in advance)
    target_time = df.index + pd.Timedelta(hours=h)
    f["clear_target"] = clear.shift(-h)
    f["clear_now"] = clear
    hour = target_time.hour + 0.5
    doy = target_time.dayofyear
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)

    # What we want to predict, and what is needed to turn it back into sunlight
    f["target_csi"] = csi.shift(-h)
    f["target_ghi"] = df["ghi_sat"].shift(-h)
    f["target_time"] = target_time
    f["horizon"] = h
    # Keep only forecasts whose target hour is in daylight
    return f[f["clear_target"] > min_clear]


def feature_columns(f: pd.DataFrame) -> list:
    skip = {"target_csi", "target_ghi", "target_time", "horizon"}
    return [c for c in f.columns if c not in skip]


def split(f: pd.DataFrame, cfg: dict) -> dict:
    s, y = cfg["split"], f["target_time"].dt.year
    return {"train": f[(y >= s["train_first_year"]) & (y <= s["train_last_year"])],
            "valid": f[y == s["valid_year"]],
            "test": f[y == s["test_year"]]}


# ------------------------------------------------------------------ baselines
def smart_persistence(f: pd.DataFrame, climatology: pd.Series) -> pd.Series:
    """Assume the clear-sky index stays as it is now. If it is unknown (sun just
    risen), use the same hour yesterday, then the average for that month and hour."""
    k = f["csi_now"].fillna(f["csi_same_hour_yesterday"])
    k = k.fillna(climatology_lookup(f, climatology))
    return k.clip(0, 1.2)


def fit_climatology(train: pd.DataFrame) -> pd.Series:
    key = [train["target_time"].dt.month, train["target_time"].dt.hour]
    return train.groupby(key)["target_csi"].mean()


def climatology_lookup(f: pd.DataFrame, clim: pd.Series) -> pd.Series:
    idx = pd.MultiIndex.from_arrays([f["target_time"].dt.month, f["target_time"].dt.hour])
    values = clim.reindex(idx).to_numpy()
    return pd.Series(values, index=f.index).fillna(clim.mean())


# ------------------------------------------------------------- error measures
def point_scores(true_ghi, pred_ghi, ref_ghi=None) -> dict:
    err = np.asarray(pred_ghi) - np.asarray(true_ghi)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    out = {"mae_wm2": float(np.mean(np.abs(err))), "rmse_wm2": rmse,
           "nrmse_pct": 100 * rmse / float(np.mean(true_ghi)),
           "bias_wm2": float(np.mean(err))}
    if ref_ghi is not None:
        ref_rmse = float(np.sqrt(np.mean((np.asarray(ref_ghi) - np.asarray(true_ghi)) ** 2)))
        out["skill_vs_smart_persistence"] = 1 - rmse / ref_rmse
    return out


def pinball(true, pred, q: float) -> float:
    d = np.asarray(true) - np.asarray(pred)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


# ---------------------------------------------------------- energy conversion
def energy_kwh(ghi_wm2, cfg: dict):
    """Energy from the plant in one hour, from average sunlight in that hour.

    Simple first version: uses sunlight on a flat surface and a fixed performance
    ratio. Tilt and temperature effects (pvlib) come in a later step.
    """
    p = cfg["plant"]
    return p["capacity_kw"] * np.asarray(ghi_wm2) / 1000.0 * p["performance_ratio"] * 1.0


# ------------------------------------------------------------ making a forecast
def model_horizons(cfg: dict) -> list:
    """Every horizon a model is trained for: 1 .. max_horizon_hours. Reports and accuracy
    tests use only horizons_hours (1-4); the live forecast also needs the longer ones,
    because live satellite data arrives up to a few hours late."""
    f = cfg["forecast"]
    return list(range(1, f.get("max_horizon_hours", max(f["horizons_hours"])) + 1))


def load_models(cfg: dict) -> tuple:
    """Load model_info.json and all LightGBM models once (point + 3 quantiles per horizon)."""
    import lightgbm as lgb
    info = json.loads((MODELS / "model_info.json").read_text())
    boosters = {}
    for h in model_horizons(cfg):
        boosters[h] = {"point": lgb.Booster(model_file=str(MODELS / f"lgbm_point_h{h}.txt"))}
        for q in cfg["forecast"]["quantiles"]:
            boosters[h][q] = lgb.Booster(model_file=str(MODELS / f"lgbm_q{int(round(q * 100)):02d}_h{h}.txt"))
    return info, boosters


def forecast_at(df: pd.DataFrame, issued: pd.Timestamp, cfg: dict, info: dict, boosters: dict,
                horizons: list = None) -> list:
    """Forecasts for every horizon (default: horizons_hours), issued at hour `issued`.

    df needs ghi_sat, ghi_sat_min15/max15/std15 and the NOW_COLUMNS, one row per hour,
    and must already have gone through add_clear_sky(). Returns one dict per horizon
    with energy (kWh) low / forecast / high, or night=True when the sun is too low.
    """
    q_low, q_mid, q_high = cfg["forecast"]["quantiles"]
    min_clear = cfg["forecast"]["min_clear_sky_wm2"]
    out = []
    for h in horizons or cfg["forecast"]["horizons_hours"]:
        target = issued + pd.Timedelta(hours=h)
        f = make_features(df, h, min_clear)
        if issued not in f.index:
            out.append({"horizon_h": h, "target_ist": target, "night": True})
            continue
        x = f.loc[[issued], info["models"][f"h{h}"]["features"]]
        clear = float(f.loc[issued, "clear_target"])
        low, high = sorted(float(boosters[h][q].predict(x)[0]) for q in (q_low, q_high))
        delta = info["models"][f"h{h}"]["range_calibration_delta"]
        low, high = low - delta, high + delta
        mid = float(np.clip(boosters[h]["point"].predict(x)[0], low, high))
        ghi = np.clip(np.array([low, mid, high]), 0, 1.2) * clear
        kwh = energy_kwh(ghi, cfg)
        actual = f.loc[issued, "target_ghi"]
        out.append({"horizon_h": h, "target_ist": target, "night": False,
                    "low_kwh": round(float(kwh[0]), 1), "forecast_kwh": round(float(kwh[1]), 1),
                    "high_kwh": round(float(kwh[2]), 1),
                    "clear_sky_kwh": round(float(energy_kwh(clear, cfg)), 1),
                    "forecast_csi": round(mid, 3),
                    "actual_kwh": round(float(energy_kwh(actual, cfg)), 1) if pd.notna(actual) else None})
    return out


def hindcast(df: pd.DataFrame, cfg: dict, info: dict, boosters: dict, truth: pd.Series = None) -> pd.DataFrame:
    """Forecasts for every hour of df, for every horizon, whose target hour has a known
    actual value: what the model WOULD have said at each issue hour, using only data up to
    that hour (make_features never looks ahead), next to what then happened.

    df: hourly table after add_clear_sky(). Returns one row per (issue hour, horizon) with
    low / forecast / high energy, the smart-persistence forecast, clear-sky and actual energy (kWh).
    truth: the sunlight to score against (default: df's ghi_sat). Pass it when df's inputs have
    been gap-filled from another source, so forecasts are only scored on measured hours.
    """
    q_low, _, q_high = cfg["forecast"]["quantiles"]
    min_clear = cfg["forecast"]["min_clear_sky_wm2"]
    parts = []
    for h in cfg["forecast"]["horizons_hours"]:
        f = make_features(df, h, min_clear)
        if truth is not None:
            f["target_ghi"] = truth.shift(-h).reindex(f.index)
        f = f[f["target_ghi"].notna()]
        if f.empty:
            continue
        x = f[info["models"][f"h{h}"]["features"]]
        a, b = boosters[h][q_low].predict(x), boosters[h][q_high].predict(x)
        delta = info["models"][f"h{h}"]["range_calibration_delta"]
        low, high = np.minimum(a, b) - delta, np.maximum(a, b) + delta
        mid = np.clip(boosters[h]["point"].predict(x), low, high)
        clim = pd.read_csv(MODELS / f"climatology_h{h}.csv").set_index(["month", "hour"])["csi"]
        persistence = smart_persistence(f, clim).to_numpy()
        clear = f["clear_target"].to_numpy()

        def kwh(k):
            return energy_kwh(np.clip(k, 0, 1.2) * clear, cfg)

        parts.append(pd.DataFrame({
            "issued_ist": f.index, "target_ist": f["target_time"].to_numpy(), "horizon_h": h,
            "low_kwh": kwh(low), "forecast_kwh": kwh(mid), "high_kwh": kwh(high),
            "persistence_kwh": kwh(persistence), "clear_sky_kwh": energy_kwh(clear, cfg),
            "actual_kwh": energy_kwh(f["target_ghi"].to_numpy(), cfg)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
