r"""
Calibrate the live satellite feed by month AND hour of day, using CAMS as the reference.

Why: the live Open-Meteo feed (EUMETSAT IODC for Pilani) matches CAMS on average, but not
through the day. Live reads up to 2x higher at 06:00-08:00 and 6-18% lower at midday,
consistent with a time offset of about 15-30 minutes plus viewing-angle differences at low
sun. The model was trained on CAMS-type data, so live values must be brought to that shape.

How: run the accuracy test for the same days with both sources first, e.g.
    python src/test_accuracy.py --year 2026 --raw            # live, uncorrected
    python src/test_accuracy.py --year 2026 --source cams    # CAMS + ERA5
then:
    python src/calibrate_live_by_hour.py
It compares the actual energy of both runs hour by hour and saves, for every month and hour,
    factor = total CAMS energy / total live energy      (on top of the monthly factors)
shrunk towards 1 when there are few hours, and limited to 0.4-1.6.
A fair check is printed: factors fitted on odd months are tested on even months and the
other way round.

Output: models/live_hour_factors.csv (used automatically by live_forecast.py).
Use only uncorrected live results (--raw), or factors would stack on top of each other.
If live_satellite_factors.csv is remade, rerun the --raw live test and this script.
"""
import argparse
import glob

import numpy as np
import pandas as pd

import forecast_lib as fl

OUT = fl.MODELS / "live_hour_factors.csv"
SHRINK = 10         # a month-hour with n hours gets weight n / (n + SHRINK) on its own ratio
MIN_KWH = 20        # ignore hours with almost no sun on either side (ratios are noise there)


def candidates(pattern: str) -> list:
    files = sorted(glob.glob(str(fl.REPORTS / "accuracy" / pattern)))
    if not files:
        raise SystemExit(f"No file matching reports/accuracy/{pattern}: run the accuracy tests first.")
    return files


def by_hour(table: pd.DataFrame) -> pd.Series:
    """Factor by hour of day, averaged over months weighted by their number of hours."""
    t = table.assign(w=table["factor"] * table["hours"]).groupby("hour")[["w", "hours"]].sum()
    return (t["w"] / t["hours"]).rename("factor")


def actual(path: str) -> pd.Series:
    d = pd.read_csv(path, parse_dates=["target_ist"])
    d = d[d["horizon_h"] == 1].drop_duplicates("target_ist")
    return d.set_index("target_ist")["actual_kwh"]


def fit(m: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby([m.index.month, m.index.hour]).agg(live=("live", "sum"), cams=("cams", "sum"),
                                                      hours=("live", "size"))
    raw = g["cams"] / g["live"]
    w = g["hours"] / (g["hours"] + SHRINK)
    g["factor"] = (w * raw + (1 - w) * 1.0).clip(0.4, 1.6)
    return g.rename_axis(["month", "hour"]).reset_index()[["month", "hour", "factor", "hours"]]


def apply(m: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    f = table.set_index(["month", "hour"])["factor"]
    idx = pd.MultiIndex.from_arrays([m.index.month, m.index.hour])
    return m["live"] * f.reindex(idx).fillna(1.0).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", help="uncorrected live accuracy CSV (default: the *_liveraw.csv sharing most hours)")
    ap.add_argument("--cams", help="CAMS accuracy CSV (default: newest *_cams.csv)")
    args = ap.parse_args()
    # Default: the CAMS run and the live run that share the most hours
    best = None
    for cf in ([args.cams] if args.cams else candidates("accuracy_*_cams.csv")):
        c = actual(cf)
        for lf_ in ([args.live] if args.live else
                    candidates("accuracy_*_liveraw.csv")):
            both = pd.concat([actual(lf_).rename("live"), c.rename("cams")], axis=1, join="inner").dropna()
            if best is None or len(both) > len(best[2]):
                best = (lf_, cf, both)
    live_file, cams_file, m = best
    m = m[(m["live"] > MIN_KWH) & (m["cams"] > MIN_KWH)]
    print(f"Live: {live_file}\nCAMS: {cams_file}\n{len(m)} hours in both.\n")

    # Fair check: fit on one half of the months, test on the other
    print("Check on months not used for fitting (average |live - CAMS|, kWh per hour):")
    for name, fit_m, test_m in [("odd -> even", [1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]),
                                ("even -> odd", [2, 4, 6, 8, 10, 12], [1, 3, 5, 7, 9, 11])]:
        a, b = m[m.index.month.isin(fit_m)], m[m.index.month.isin(test_m)]
        if a.empty or b.empty:
            print(f"  {name}: not enough months for this check")
            continue
        # months differ, so the check uses factors by hour only (all fitting months pooled)
        t = by_hour(fit(a))
        corrected = b["live"] * t.reindex(b.index.hour).fillna(1.0).to_numpy()
        print(f"  {name}: before {(b['live'] - b['cams']).abs().mean():.1f}, "
              f"after {(corrected - b['cams']).abs().mean():.1f}")

    table = fit(m)
    table.round(4).to_csv(OUT, index=False)
    after = apply(m, table)
    print(f"\nAll months (in-sample): before {(m['live'] - m['cams']).abs().mean():.1f}, "
          f"after {(after - m['cams']).abs().mean():.1f} kWh per hour")
    print("\nFactor by hour (average over months):")
    print(by_hour(table).round(2).to_string())
    print(f"\nSaved {OUT.relative_to(fl.ROOT)}")


if __name__ == "__main__":
    main()
