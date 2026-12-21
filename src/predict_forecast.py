"""
Make a solar energy forecast (1 to 4 hours ahead) with the trained models.

    python src/predict_forecast.py                          # from the latest hour in the data
    python src/predict_forecast.py --issued "2025-07-10 10:00"

"Issued" is the hour whose data has just been completed: a forecast issued at 10:00 uses
data up to 11:00 and predicts the hours starting 11:00, 12:00, 13:00 and 14:00 (IST).
Needs: models/ (from train_forecast.py) and data/processed/pilani_hourly.csv.
"""
import argparse

import pandas as pd

import forecast_lib as fl


def main():
    ap = argparse.ArgumentParser(description="Solar energy forecast for BITS Pilani")
    ap.add_argument("--issued", help='issue hour in IST, e.g. "2025-07-10 10:00" (default: latest)')
    args = ap.parse_args()

    cfg = fl.load_config()
    info, boosters = fl.load_models(cfg)
    df = fl.add_clear_sky(fl.load_hourly(), cfg)
    issued = pd.Timestamp(args.issued) if args.issued else df["csi"].last_valid_index()

    rows = []
    for r in fl.forecast_at(df, issued, cfg, info, boosters):
        if r["night"]:
            rows.append({"target_ist": r["target_ist"], "horizon_h": r["horizon_h"], "note": "night: no solar energy"})
        else:
            rows.append({k: r[k] for k in ("target_ist", "horizon_h", "low_kwh", "forecast_kwh", "high_kwh", "actual_kwh")})

    out = pd.DataFrame(rows)
    print(f"Forecast issued for hour {issued:%Y-%m-%d %H:%M} IST (data up to {issued + pd.Timedelta(hours=1):%H:%M})")
    print(f"Plant: {cfg['plant']['capacity_kw']} kW, performance ratio {cfg['plant']['performance_ratio']}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
