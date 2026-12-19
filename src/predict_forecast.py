"""
Make a solar energy forecast (1 to 4 hours ahead) with the trained models.

    python src/predict_forecast.py                          # from the latest hour in the data
    python src/predict_forecast.py --issued "2025-07-10 10:00"

"Issued" is the hour whose data has just been completed: a forecast issued at 10:00 uses
data up to 11:00 and predicts the hours starting 11:00, 12:00, 13:00 and 14:00 (IST).
Needs: models/ (from train_forecast.py) and data/processed/pilani_hourly.csv.
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import forecast_lib as fl


def main():
    ap = argparse.ArgumentParser(description="Solar energy forecast for BITS Pilani")
    ap.add_argument("--issued", help='issue hour in IST, e.g. "2025-07-10 10:00" (default: latest)')
    args = ap.parse_args()

    cfg = fl.load_config()
    info = json.loads((fl.MODELS / "model_info.json").read_text())
    df = fl.add_clear_sky(fl.load_hourly(), cfg)
    issued = pd.Timestamp(args.issued) if args.issued else df["csi"].last_valid_index()
    q_low, q_mid, q_high = cfg["forecast"]["quantiles"]

    rows = []
    for h in cfg["forecast"]["horizons_hours"]:
        f = fl.make_features(df, h, cfg["forecast"]["min_clear_sky_wm2"])
        if issued not in f.index:
            rows.append({"target_ist": issued + pd.Timedelta(hours=h), "horizon_h": h, "note": "night: no solar energy"})
            continue
        x = f.loc[[issued], info["models"][f"h{h}"]["features"]]
        clear = float(f.loc[issued, "clear_target"])
        point = lgb.Booster(model_file=str(fl.MODELS / f"lgbm_point_h{h}.txt"))
        qs = np.sort([lgb.Booster(model_file=str(fl.MODELS / f"lgbm_q{int(q * 100):02d}_h{h}.txt")).predict(x)[0]
                      for q in (q_low, q_mid, q_high)])
        delta = info["models"][f"h{h}"]["range_calibration_delta"]
        qs[0] -= delta
        qs[2] += delta
        ghi = np.clip(np.array([qs[0], point.predict(x)[0], qs[2]]), 0, 1.2) * clear
        kwh = fl.energy_kwh(ghi, cfg)
        actual = f.loc[issued, "target_ghi"]
        rows.append({"target_ist": f.loc[issued, "target_time"],
                     "horizon_h": h, "low_kwh": round(kwh[0], 1), "forecast_kwh": round(kwh[1], 1),
                     "high_kwh": round(kwh[2], 1),
                     "actual_kwh": round(float(fl.energy_kwh(actual, cfg)), 1) if pd.notna(actual) else None})

    out = pd.DataFrame(rows)
    print(f"Forecast issued for hour {issued:%Y-%m-%d %H:%M} IST (data up to {issued + pd.Timedelta(hours=1):%H:%M})")
    print(f"Plant: {cfg['plant']['capacity_kw']} kW, performance ratio {cfg['plant']['performance_ratio']}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
