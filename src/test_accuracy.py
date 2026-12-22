r"""
Test the solar energy forecast against real data for a day, a range of days, a whole year
or today so far, and report how accurate it was.

    python src/test_accuracy.py                                   # today so far (live data)
    python src/test_accuracy.py --date 2026-12-20                 # one whole day
    python src/test_accuracy.py --date 2026-12-15 --to 2026-12-20 # several days
    python src/test_accuracy.py --year 2026                       # 1 Jan 2026 to today
    python src/test_accuracy.py --year 2026 --source cams         # same data type as training
    python src/test_accuracy.py --year 2026 --raw                 # live, no live corrections
    python src/test_accuracy.py --date 2025-07-10 --source stored # stored 2017-2025 data, offline

How it works: for every daylight hour of the chosen days, it makes the forecasts the model
WOULD have made 1, 2, 3 and 4 hours earlier, using only the data available at that time,
and compares them with what the satellite then measured. Long periods are downloaded and
tested one month at a time.

Data:
  live    Open-Meteo Satellite Radiation API (sunlight, calibrated to the training level by
          models/live_satellite_factors.csv) + Open-Meteo weather (recent months from the
          Forecast API, older ones from the Historical Forecast API). Internet, no key.
  cams    CAMS Radiation Service 15-minute sunlight (the source of the 2020-2025 training and
          test data, scaled to NASA with the same monthly factors) + ERA5 weather from the
          Open-Meteo archive (as in training). Complete days, about 2 days behind today.
          Needs a free SoDa account: $env:SODA_EMAIL = "your email". Best for testing past days:
          the live satellite feed (IODC) has long gaps in May-July 2026.
  stored  data/processed/pilani_hourly.csv (2017-2025). 2017-2023 were used for training, so
          only 2024 and 2025 days are a fair test there.

Accuracy measures (per hour of daylight, energy of the 1 MW plant):
  MAE        average size of the error, kWh per hour
  error %    total |error| / total actual energy; "accuracy %" = 100 - error %
  bias       average error with its sign: + means the forecast was too high
  skill      1 - RMSE(model) / RMSE(smart persistence); above 0 = better than
             "the sky stays as it is now"
  in range   how often the actual value fell inside the 10-90% range (target about 80%)
  daily      sum of the hourly forecasts for a day vs the actual daily energy

Output (reports/accuracy/, uploaded to GitHub with the code):
  accuracy_<dates>.csv           every single forecast with its actual value
  accuracy_<dates>_daily.csv     one row per day (energy, sky type, daily error per horizon)
  accuracy_<dates>_monthly.csv   one row per month and horizon (all accuracy measures)
  accuracy_<dates>.png           chart (hourly for up to a week, monthly for longer periods)
"Actual" is the satellite estimate of the plant's energy, not the plant meter.
"""
import argparse
import os

import numpy as np
import pandas as pd

import forecast_lib as fl
import live_forecast as lf

FORECAST_API = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"         # ERA5, as in training
HISTORICAL_FORECAST_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
LEAD_DAYS = 2          # days of data before each test period, for the 24-hour lag inputs
CHUNK_DAYS = 31        # long periods are downloaded and tested this many days at a time
_STORED = None


# ------------------------------------------------------------------ live data
def fetch_weather(cfg: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly weather; the Forecast API keeps only recent months, so older dates come from
    the Historical Forecast API (same variables, stored model runs)."""
    s = cfg["site"]
    params = {"latitude": s["latitude"], "longitude": s["longitude"], "timezone": lf.TZ,
              "hourly": ",".join(fl.NOW_COLUMNS + ["shortwave_radiation"]),
              "start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d")}
    try:
        js = lf.get_json(FORECAST_API, params)
    except ValueError:
        js = lf.get_json(HISTORICAL_FORECAST_API, params)
    wx = pd.DataFrame(js["hourly"])
    wx.index = pd.to_datetime(wx.pop("time"))
    # Rain and sunlight are totals / averages over the PRECEDING hour: label them by the hour's
    # start, as in training. The weather model's sunlight fills satellite gaps (inputs only).
    for col in ["precipitation", "shortwave_radiation"]:
        wx[col] = wx[col].shift(-1, freq="h").reindex(wx.index)
    return wx.rename(columns={"shortwave_radiation": "ghi_model"}).astype(float)


def live_table(cfg: dict, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    start = first - pd.Timedelta(days=LEAD_DAYS)
    return fetch_weather(cfg, start, last).join(lf.fetch_satellite(cfg, start, last), how="left")


# ------------------------------------------------- CAMS + ERA5 (training-type data)
def cams_table(cfg: dict, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Same kind of data as the training table: CAMS 15-minute sunlight scaled to NASA with the
    monthly factors from build_master_dataset.py, hourly mean/min/max/spread, and ERA5 weather."""
    from fetch_cams_15min import fetch as fetch_cams
    email = os.environ.get("SODA_EMAIL")
    if not email:
        raise SystemExit('Set your SoDa email first:  $env:SODA_EMAIL = "your registered email"')
    start = first - pd.Timedelta(days=LEAD_DAYS)
    cams = fetch_cams(f"{start:%Y-%m-%d}", f"{last:%Y-%m-%d}", email)
    f = pd.read_csv(fl.ROOT / "data" / "processed" / "satellite_correction_factors.csv")
    factor = dict(zip(f.loc[f["source"] == "cams", "month"], f.loc[f["source"] == "cams", "factor"]))
    ghi = cams["ghi"] * cams.index.month.map(lambda m: factor.get(m, 1.0)).to_numpy()
    g = ghi.resample("h")
    sat = pd.DataFrame({"ghi_sat": g.mean(), "ghi_sat_min15": g.min(),
                        "ghi_sat_max15": g.max(), "ghi_sat_std15": g.std()})
    sat[g.count() < 4] = np.nan                              # CAMS is regular: 4 values an hour

    s = cfg["site"]
    params = {"latitude": s["latitude"], "longitude": s["longitude"], "timezone": lf.TZ,
              "hourly": ",".join(fl.NOW_COLUMNS),
              "start_date": f"{start:%Y-%m-%d}", "end_date": f"{last:%Y-%m-%d}"}
    js = lf.get_json(ARCHIVE_API, params)
    wx = pd.DataFrame(js["hourly"])
    wx.index = pd.to_datetime(wx.pop("time"))
    wx = wx.astype(float)
    wx["precipitation"] = wx["precipitation"].shift(-1, freq="h").reindex(wx.index)
    if wx["cloud_cover"].isna().any():                       # last few days: ERA5 not ready yet
        wx = wx.fillna(fetch_weather(cfg, start, last))
    return wx.join(sat, how="outer")


def stored_table(first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    global _STORED
    if _STORED is None:
        _STORED = fl.load_hourly()
    return _STORED.loc[first - pd.Timedelta(days=LEAD_DAYS): last + pd.Timedelta(hours=23)]


def test_period(first, last, source, cfg, info, boosters, now) -> pd.DataFrame:
    """All checked forecasts whose target hour falls between first and last (whole days)."""
    if source == "stored":
        df = stored_table(first, last)
    elif source == "cams":
        df = cams_table(cfg, first, last)
    else:
        df = live_table(cfg, first, last)
    idx = pd.date_range(first - pd.Timedelta(days=LEAD_DAYS), last + pd.Timedelta(hours=23), freq="h")
    df = df.reindex(idx)
    df.loc[df.index + pd.Timedelta(hours=1) > now, "ghi_sat"] = np.nan          # not finished yet
    truth = df["ghi_sat"].copy()                   # forecasts are scored on measured hours only
    if source == "live":
        df = lf.fill_sky_gaps(df, now, fill_all=True)                           # inputs only
    df = fl.add_clear_sky(df, cfg)
    days = (df.index >= first) & (df.index < last + pd.Timedelta(days=1)) & (df.index + pd.Timedelta(hours=1) <= now)
    daylight = days & (df["clear_ghi"] > cfg["forecast"]["min_clear_sky_wm2"])
    coverage = (int((daylight & truth.notna()).sum()), int(daylight.sum()))
    res = fl.hindcast(df, cfg, info, boosters, truth=truth)
    if not res.empty:
        res = res[(res["target_ist"] >= first) & (res["target_ist"] < last + pd.Timedelta(days=1))]
    return res, coverage


# -------------------------------------------------------------------- reports
def scores(d: pd.DataFrame) -> dict:
    err = d["forecast_kwh"] - d["actual_kwh"]
    perr = d["persistence_kwh"] - d["actual_kwh"]
    rmse, prmse = np.sqrt((err ** 2).mean()), np.sqrt((perr ** 2).mean())
    total = d["actual_kwh"].sum()
    err_pct = 100 * err.abs().sum() / total if total > 0 else np.nan
    inside = (d["actual_kwh"] >= d["low_kwh"]) & (d["actual_kwh"] <= d["high_kwh"])
    return {"hours": len(d), "MAE kWh": err.abs().mean(), "RMSE kWh": rmse,
            "error %": err_pct, "accuracy %": 100 - err_pct, "bias kWh": err.mean(),
            "skill vs persistence": 1 - rmse / prmse if prmse > 0 else np.nan,
            "in range %": 100 * inside.mean()}


def per_horizon(res: pd.DataFrame, ref: dict) -> pd.DataFrame:
    rows = [{"ahead": f"{h} h", **scores(d), "2025 test MAE kWh": ref.get(str(h), {}).get("mae_kwh")}
            for h, d in res.groupby("horizon_h")]
    return pd.DataFrame(rows).round(2)


def per_month(res: pd.DataFrame) -> pd.DataFrame:
    month = res["target_ist"].dt.to_period("M").astype(str)
    rows = [{"month": m, "ahead_h": h, **scores(d)} for (m, h), d in res.groupby([month, "horizon_h"])]
    return pd.DataFrame(rows).round(2)


def sky_label(ratio: float) -> str:
    if pd.isna(ratio):
        return "unknown"
    return "clear" if ratio >= 0.85 else "hazy / partly cloudy" if ratio >= 0.6 else "cloudy / dusty"


def per_day(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day, d in res.groupby(res["target_ist"].dt.date):
        h1 = d[d["horizon_h"] == 1]
        actual, clear = h1["actual_kwh"].sum(), h1["clear_sky_kwh"].sum()
        row = {"date": str(day), "hours": len(h1), "actual kWh": actual,
               "sky": sky_label(actual / clear if clear > 0 else np.nan)}
        for h in sorted(d["horizon_h"].unique()):
            fc = d.loc[d["horizon_h"] == h, "forecast_kwh"].sum()
            row[f"forecast {h}h kWh"] = fc
            row[f"diff {h}h %"] = 100 * (fc - actual) / actual if actual > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).round(1)


def per_sky(res: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    sky = res["target_ist"].dt.date.astype(str).map(dict(zip(daily["date"], daily["sky"])))
    rows = []
    for (s, h), d in res.groupby([sky, "horizon_h"]):
        rows.append({"sky": s, "days": d["target_ist"].dt.date.nunique(), "ahead_h": h, **scores(d)})
    out = pd.DataFrame(rows).round(2)
    order = {"clear": 0, "hazy / partly cloudy": 1, "cloudy / dusty": 2, "unknown": 3}
    return out.sort_values(["sky", "ahead_h"], key=lambda c: c.map(order) if c.name == "sky" else c)


def hour_by_hour(res: pd.DataFrame) -> pd.DataFrame:
    wide = res.pivot_table(index="target_ist", columns="horizon_h", values="forecast_kwh")
    wide.columns = [f"+{h}h" for h in wide.columns]
    h1 = res[res["horizon_h"] == 1].set_index("target_ist")
    out = pd.DataFrame({"hour": wide.index.strftime("%d %b %H:%M")}, index=wide.index)
    out["actual"] = res.groupby("target_ist")["actual_kwh"].first()
    out = out.join(wide)
    out["+1h range"] = (h1["low_kwh"].round(0).astype("Int64").astype(str) + "-"
                        + h1["high_kwh"].round(0).astype("Int64").astype(str))
    out["persistence +1h"] = h1["persistence_kwh"]
    return out.round(0)


def plot_hours(res: pd.DataFrame, title: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = pd.date_range(res["target_ist"].min(), res["target_ist"].max(), freq="h")
    x = hours + pd.Timedelta("30min")

    def series(h, col):
        return res[res["horizon_h"] == h].set_index("target_ist")[col].reindex(hours)

    fig, ax = plt.subplots(figsize=(max(8, 0.35 * len(hours) + 4), 4.2))
    ax.fill_between(x, series(1, "low_kwh"), series(1, "high_kwh"), color="#e48a0b", alpha=0.18, lw=0,
                    label="1 h range (10-90%)")
    ax.plot(x, series(1, "clear_sky_kwh"), color="#8c97a3", lw=1, ls=":", label="Clear-sky maximum")
    ax.plot(x, series(1, "forecast_kwh"), color="#e48a0b", lw=2, marker="o", ms=3, label="Forecast 1 h ahead")
    if (res["horizon_h"] == 4).any():
        ax.plot(x, series(4, "forecast_kwh"), color="#7b61a8", lw=1.3, ls="--", label="Forecast 4 h ahead")
    ax.plot(x, series(1, "actual_kwh"), color="black", lw=1.8, label="Actual")
    ax.set_ylabel("Energy per hour (kWh)")
    ax.set_title(title, fontsize=11)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False, ncol=5, fontsize=8.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_months(monthly: pd.DataFrame, title: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {1: "#e48a0b", 2: "#c0662d", 3: "#7b61a8", 4: "#3d5a80"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    for h, d in monthly.groupby("ahead_h"):
        a1.plot(d["month"], d["accuracy %"], marker="o", color=colors.get(h), label=f"{h} h ahead")
        a2.plot(d["month"], d["skill vs persistence"], marker="o", color=colors.get(h), label=f"{h} h ahead")
    a1.set_title("Hourly energy accuracy (100 - error %)", fontsize=11)
    a1.set_ylabel("%")
    a2.axhline(0, color="black", lw=0.8)
    a2.set_title("Skill vs persistence (above 0 = better)", fontsize=11)
    for a in (a1, a2):
        a.grid(alpha=0.25)
        a.tick_params(axis="x", rotation=45)
        a.legend(frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Test forecast accuracy against real data")
    ap.add_argument("--date", help="first day to test, YYYY-MM-DD (default: today)")
    ap.add_argument("--to", help="last day to test, YYYY-MM-DD (default: same as --date)")
    ap.add_argument("--year", type=int, help="test a whole year (up to today), e.g. 2026")
    ap.add_argument("--source", choices=["live", "cams", "stored"], default="live",
                    help="live = Open-Meteo live satellite (default); cams = CAMS + ERA5, the "
                         "training data type; stored = data/processed (2017-2025)")
    ap.add_argument("--raw", action="store_true",
                    help="live: no hour-of-day calibration and no range adjustment "
                         "(input for calibrate_live_by_hour.py); saved as *_liveraw")
    ap.add_argument("--raw-range", action="store_true",
                    help="live: hour calibration on, range adjustment off "
                         "(input for calibrate_live_range.py); saved as *_norange")
    args = ap.parse_args()

    now = pd.Timestamp.now(tz=lf.TZ).tz_localize(None)
    if args.year:
        first = pd.Timestamp(args.year, 1, 1)
        last = min(pd.Timestamp(args.year, 12, 31), now.normalize())
    else:
        first = pd.Timestamp(args.date) if args.date else now.normalize()
        last = pd.Timestamp(args.to) if args.to else first
    last = min(last, now.normalize())
    if args.source == "cams" and last > now.normalize() - pd.Timedelta(days=2):
        last = now.normalize() - pd.Timedelta(days=2)
        print(f"CAMS data is about 2 days behind: testing up to {last:%d %b %Y}.")
    if last < first:
        raise SystemExit("Check the dates: --to must be on or after --date, and not in the future.")

    cfg = fl.load_config()
    info, boosters = fl.load_models(cfg)
    if args.raw:
        lf.USE_HOUR_FACTORS = False
    if args.source == "live" and not (args.raw or args.raw_range) and lf.apply_live_range_adjust(info):
        print("Live range adjustment applied (models/live_range_adjust.json).")
    if args.source == "stored" and last.year <= 2023:
        print("Note: 2017-2023 trained the model, so these days are not a fair test.")

    parts, failed, covered = [], [], [0, 0]
    start = first
    while start <= last:
        end = min(start + pd.Timedelta(days=CHUNK_DAYS - 1), last)
        try:
            part, (have, daylight) = test_period(start, end, args.source, cfg, info, boosters, now)
            parts.append(part)
            covered[0] += have
            covered[1] += daylight
            tested = len(part[part["horizon_h"] == 1]) if len(part) else 0
            if first != last:
                print(f"  {start:%d %b} - {end:%d %b %Y}: {tested} hours tested; "
                      f"sunlight data for {have} of {daylight} daylight hours")
        except Exception as e:                       # keep going: one bad month should not stop a year
            failed.append(f"{start:%d %b} - {end:%d %b %Y}: {e}")
            print(f"  {start:%d %b} - {end:%d %b %Y}: FAILED ({e})")
        start = end + pd.Timedelta(days=1)

    res = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    if res.empty:
        raise SystemExit("No daylight hours with measured sunlight on these dates.")
    days = res["target_ist"].dt.date.nunique()

    period = f"{first:%d %b %Y}" + (f" to {last:%d %b %Y}" if last > first else "")
    partial = " (so far)" if last == now.normalize() else ""
    source = {"live": "live (Open-Meteo IODC satellite + weather)",
              "cams": "CAMS satellite + ERA5 weather (training data type)",
              "stored": "stored satellite data"}[args.source]
    calibrated = (f"monthly {lf.FACTORS_FILE.exists()}, by hour {lf.HOUR_FACTORS_FILE.exists() and not args.raw}"
                  if args.source == "live" else True)
    print(f"\nAccuracy test: {period}{partial} · {days} days with data")
    if covered[1]:
        share = 100 * covered[0] / covered[1]
        print(f"Sunlight data found for {covered[0]} of {covered[1]} daylight hours ({share:.0f}%)"
              + ("  <-- many hours missing: check the data source" if share < 90 else ""))
    print(f"Data: {source} · calibrated: {calibrated} · "
          f"plant {cfg['plant']['capacity_kw']} kW, performance ratio {cfg['plant']['performance_ratio']}")

    overall = per_horizon(res, lf.test_reference(cfg))
    daily = per_day(res)
    monthly = per_month(res)
    print("\n1. Accuracy by how far ahead the forecast was made")
    print(overall.to_string(index=False))

    if days > 7:
        print("\n2. Accuracy % by month (rows) and hours ahead (columns)")
        print(monthly.pivot(index="month", columns="ahead_h", values="accuracy %").round(1).to_string())
        print("\n3. Skill vs persistence by month")
        print(monthly.pivot(index="month", columns="ahead_h", values="skill vs persistence").round(2).to_string())
        print("\n4. By type of day (sky label from the day's actual / clear-sky energy)")
        sky = per_sky(res, daily)
        print(sky[sky["ahead_h"].isin([1, 4])][["sky", "days", "ahead_h", "MAE kWh", "accuracy %",
                                                "skill vs persistence", "in range %"]].to_string(index=False))
        e1 = daily["diff 1h %"].abs()
        print(f"\n5. Daily energy (sum of 1 h forecasts): within 5% on {100 * (e1 <= 5).mean():.0f}% of days, "
              f"within 10% on {100 * (e1 <= 10).mean():.0f}%; median daily error {e1.median():.1f}%")
    else:
        print("\n2. Daily energy: sum of hourly forecasts vs actual")
        print(daily.to_string(index=False))
        if days <= 3:
            print("\n3. Hour by hour (kWh)")
            print(hour_by_hour(res).to_string(index=False))

    tag = first.strftime("%Y-%m-%d") + (f"_to_{last:%Y-%m-%d}" if last > first else "")
    if args.source != "live":
        tag += f"_{args.source}"                       # keep live and CAMS results apart
    elif args.raw:
        tag += "_liveraw"
    elif args.raw_range:
        tag += "_norange"
    out = fl.REPORTS / "accuracy"
    out.mkdir(parents=True, exist_ok=True)
    res.round({c: 1 for c in res.select_dtypes("number").columns}).to_csv(out / f"accuracy_{tag}.csv", index=False)
    daily.to_csv(out / f"accuracy_{tag}_daily.csv", index=False)
    monthly.to_csv(out / f"accuracy_{tag}_monthly.csv", index=False)
    title = f"Solar energy forecast vs actual, {period}{partial} · 1 MW plant, BITS Pilani"
    if days <= 7:
        plot_hours(res, title, out / f"accuracy_{tag}.png")
    else:
        plot_months(monthly, title, out / f"accuracy_{tag}.png")
    print(f"\nSaved in reports/accuracy/: accuracy_{tag}.csv (every forecast), accuracy_{tag}_daily.csv, "
          f"accuracy_{tag}_monthly.csv and accuracy_{tag}.png")
    if failed:
        print("Some periods could not be tested (no data or a download error):")
        for f in failed:
            print("  " + f)
    if len(res[res["horizon_h"] == 1]) < 30:
        print("Few hours tested: treat these numbers as a check, not a final score.")


if __name__ == "__main__":
    main()
