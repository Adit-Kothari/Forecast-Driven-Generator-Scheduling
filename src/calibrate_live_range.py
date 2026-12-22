r"""
Recalibrate the 10-90% range for LIVE data, so it holds the actual value about 80% of the
time on the live feed too (on training-type data it already does).

Steps (live data, needs internet):
    python src/test_accuracy.py --year 2026 --raw-range     # hour calibration on, range NOT adjusted
    python src/calibrate_live_range.py
    python src/test_accuracy.py --year 2026                 # check: "in range %" near 80

Method: the same conformal calibration as in training, applied once more on live results.
For every live forecast, in clear-sky-index units (energy / clear-sky energy):
    score = how far the actual value fell outside the range (negative if inside)
The extra widening for a horizon is the score that 80% of forecasts stay below (with the
usual (n + 1) correction). It is added to the trained widening when the forecast runs on live
data; a negative value narrows the range, but never below the trained models' own range.

Output: models/live_range_adjust.json  {"1": extra, "2": ..., ...}, used by live_forecast.py
and by test_accuracy.py for live data.
"""
import argparse
import glob
import json
import math

import numpy as np
import pandas as pd

import forecast_lib as fl

OUT = fl.MODELS / "live_range_adjust.json"
TARGET = 0.80
MIN_CLEAR_KWH = 40      # skip low-sun hours, where the clear-sky index is unstable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="live accuracy CSV made with --raw-range (default: newest *_norange.csv)")
    args = ap.parse_args()
    files = [args.file] if args.file else sorted(glob.glob(str(fl.REPORTS / "accuracy" / "accuracy_*_norange.csv")))
    if not files or files[-1] is None:
        raise SystemExit("No *_norange.csv found. Run: python src/test_accuracy.py --year 2026 --raw-range")
    d = pd.read_csv(files[-1])
    d = d[d["clear_sky_kwh"] > MIN_CLEAR_KWH]
    print(f"Using {files[-1]} ({len(d)} forecasts)\n")

    y = d["actual_kwh"] / d["clear_sky_kwh"]
    lo = d["low_kwh"] / d["clear_sky_kwh"]
    hi = d["high_kwh"] / d["clear_sky_kwh"]
    d = d.assign(score=np.maximum(lo - y, y - hi))

    extra, rows = {}, []
    for h, g in d.groupby("horizon_h"):
        n = len(g)
        level = min(1.0, math.ceil((n + 1) * TARGET) / n)
        e = float(np.quantile(g["score"], level))
        extra[str(int(h))] = round(e, 4)
        before = float((g["score"] <= 0).mean())
        after = float((g["score"] <= e).mean())
        rows.append({"ahead_h": int(h), "forecasts": n, "in range before %": round(100 * before, 1),
                     "extra (clear-sky index)": round(e, 3), "in range after %": round(100 * after, 1)})
    print(pd.DataFrame(rows).to_string(index=False))
    OUT.write_text(json.dumps(extra, indent=1))
    print(f"\nSaved {OUT.relative_to(fl.ROOT)}. Check it with: python src/test_accuracy.py --year 2026")


if __name__ == "__main__":
    main()
