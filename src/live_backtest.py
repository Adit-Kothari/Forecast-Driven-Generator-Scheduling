r"""
Test the forecast model on LIVE data right now, without waiting.

Downloads the last few days of satellite sunlight and weather (the same feeds the dashboard
uses). Then, for every daylight hour, it acts as if the forecast had been issued at that hour,
using only data up to that hour, and compares the result with what the satellite saw
afterwards. One run gives about 25-30 checked forecasts per horizon.

    python src/live_backtest.py                              # live data (needs internet)
    python src/live_backtest.py --replay "2025-07-10 18:00"   # same test on stored data

Output: a table in the terminal, reports/live_backtest.csv and reports/live_backtest.png.
"Actual" = the live satellite estimate (calibrated to the training level), not the plant meter.
"""
import argparse

import numpy as np
import pandas as pd

import forecast_lib as fl
import live_forecast as lf


def forecasts_for_window(df: pd.DataFrame, cfg: dict, info: dict, boosters: dict) -> pd.DataFrame:
    """Every forecast whose target hour has a known actual value, for every horizon."""
    q_low, _, q_high = cfg["forecast"]["quantiles"]
    min_clear = cfg["forecast"]["min_clear_sky_wm2"]
    parts = []
    for h in cfg["forecast"]["horizons_hours"]:
        f = fl.make_features(df, h, min_clear)        # inputs use only hours up to the issue hour
        f = f[f["target_ghi"].notna()]
        if f.empty:
            continue
        x = f[info["models"][f"h{h}"]["features"]]
        a, b = boosters[h][q_low].predict(x), boosters[h][q_high].predict(x)
        delta = info["models"][f"h{h}"]["range_calibration_delta"]
        low, high = np.minimum(a, b) - delta, np.maximum(a, b) + delta
        mid = np.clip(boosters[h]["point"].predict(x), low, high)
        clim = pd.read_csv(fl.MODELS / f"climatology_h{h}.csv").set_index(["month", "hour"])["csi"]
        persistence = fl.smart_persistence(f, clim).to_numpy()
        clear = f["clear_target"].to_numpy()

        def kwh(k):
            return fl.energy_kwh(np.clip(k, 0, 1.2) * clear, cfg)

        parts.append(pd.DataFrame({
            "issued_ist": f.index, "target_ist": f["target_time"].to_numpy(), "horizon_h": h,
            "low_kwh": kwh(low), "forecast_kwh": kwh(mid), "high_kwh": kwh(high),
            "persistence_kwh": kwh(persistence),
            "actual_kwh": fl.energy_kwh(f["target_ghi"].to_numpy(), cfg)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def summary(res: pd.DataFrame, ref: dict) -> pd.DataFrame:
    rows = []
    for h, d in res.groupby("horizon_h"):
        err = d["forecast_kwh"] - d["actual_kwh"]
        perr = d["persistence_kwh"] - d["actual_kwh"]
        rmse, prmse = np.sqrt((err ** 2).mean()), np.sqrt((perr ** 2).mean())
        inside = (d["actual_kwh"] >= d["low_kwh"]) & (d["actual_kwh"] <= d["high_kwh"])
        r = ref.get(str(h), {})
        rows.append({"ahead_h": h, "checked": len(d),
                     "mae_kwh": err.abs().mean(), "test_2025_mae_kwh": r.get("mae_kwh"),
                     "bias_kwh": err.mean(),
                     "persistence_mae_kwh": perr.abs().mean(),
                     "skill_vs_persistence": 1 - rmse / prmse if prmse > 0 else np.nan,
                     "in_range_pct": 100 * inside.mean()})
    return pd.DataFrame(rows).round(2)


def plot(res: pd.DataFrame, title: str, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h1 = res[res["horizon_h"] == 1].set_index("target_ist").sort_index()
    h3 = res[res["horizon_h"] == 3].set_index("target_ist").sort_index()
    full = pd.date_range(h1.index.min(), h1.index.max(), freq="h")
    h1 = h1.reindex(full)                                   # gaps at night break the lines
    x = h1.index + pd.Timedelta("30min")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(x, h1["low_kwh"], h1["high_kwh"], color="#e48a0b", alpha=0.2, lw=0, label="1-h range (10-90%)")
    ax.plot(x, h1["forecast_kwh"], color="#e48a0b", lw=2, label="1 h ahead")
    if not h3.empty:
        h3 = h3.reindex(full)
        ax.plot(x, h3["forecast_kwh"], color="#7b61a8", lw=1.3, ls="--", label="3 h ahead")
    ax.plot(x, h1["actual_kwh"], color="black", lw=1.6, label="Actual (live satellite)")
    ax.set_ylabel("Energy per hour (kWh)")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description="Test the model on the last days of live data")
    ap.add_argument("--replay", help='use stored data up to this IST time instead, e.g. "2025-07-10 18:00"')
    args = ap.parse_args()

    cfg = fl.load_config()
    info, boosters = fl.load_models(cfg)
    if args.replay:
        now = pd.Timestamp(args.replay)
        df, meta = lf.replay_table(now)
    else:
        now = pd.Timestamp.now(tz=lf.TZ).tz_localize(None).floor("min")
        df, meta = lf.live_table(cfg, now)

    idx = pd.date_range(now.floor("D") - pd.Timedelta(days=lf.PAST_DAYS), now.floor("h"), freq="h")
    df = fl.add_clear_sky(df.reindex(idx), cfg)
    df.loc[df.index + pd.Timedelta(hours=1) > now, ["ghi_sat", "csi"]] = np.nan   # unfinished hour

    res = forecasts_for_window(df, cfg, info, boosters)
    if res.empty:
        raise SystemExit("No daylight hours with known sunlight in the window yet.")

    print(f"{meta['mode']} test at {now:%Y-%m-%d %H:%M} IST · sky data: {meta['sky_source']}"
          f" · calibrated: {meta.get('calibrated')}")
    print(f"Forecasts checked for target hours {res['target_ist'].min():%d %b %H:%M} "
          f"to {res['target_ist'].max():%d %b %H:%M}\n")
    table = summary(res, lf.test_reference(cfg))
    print(table.to_string(index=False))

    today = res[(res["horizon_h"] == 1) & (res["target_ist"] >= now.floor("D"))]
    if not today.empty:
        show = today[["target_ist", "low_kwh", "forecast_kwh", "high_kwh", "actual_kwh"]].copy()
        show["target_ist"] = show["target_ist"].dt.strftime("%H:%M")
        print("\nToday, 1 hour ahead (kWh):")
        print(show.round(0).to_string(index=False))

    fl.REPORTS.mkdir(exist_ok=True)
    res.round(1).to_csv(fl.REPORTS / "live_backtest.csv", index=False)
    plot(res, f"Live test, {res['target_ist'].min():%d %b} to {res['target_ist'].max():%d %b %Y} "
              f"(1 MW plant, BITS Pilani)", fl.REPORTS / "live_backtest.png")
    print("\nSaved reports/live_backtest.csv and reports/live_backtest.png")
    print("Small sample: a few days only. Read it as a check that the live pipeline works and is in "
          "the right range, not as a final score.")


if __name__ == "__main__":
    main()
