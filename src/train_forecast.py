"""
Train and test the solar energy forecast for BITS Pilani (1 to 8 hours ahead: 1-4 for
reports, 5-8 so the live forecast can still reach 4 hours past "now" when satellite data is late).

For each horizon it builds the feature table, then compares:
  climatology        average clear-sky index for that month and hour (training years)
  smart persistence  "the sky stays as it is now"  <- the baseline to beat
  ridge              linear regression with an L2 penalty
  lightgbm           gradient-boosted trees, plus low / middle / high (quantile) models
Training: 2017-2023, tuning (early stopping): 2024, final test: 2025 (see config.json).

Run from the project folder (any operating system):
    python src/train_forecast.py
Outputs:
    models/           trained models in portable text/JSON form + model_info.json
    reports/forecast_metrics.csv           all error measures
    reports/forecast_test_predictions.csv  every 2025 forecast with its range
    reports/forecast_skill_by_horizon.png, reports/forecast_example_week.png
"""
import json
import platform
from datetime import datetime

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")                     # draw to files; no screen needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import forecast_lib as fl


def fit_ridge(train, cols, alpha):
    imp = SimpleImputer(strategy="median").fit(train[cols])
    X = imp.transform(train[cols])
    sc = StandardScaler().fit(X)
    model = Ridge(alpha=alpha).fit(sc.transform(X), train["target_csi"])
    params = {"columns": cols, "fill_values": imp.statistics_.tolist(),
              "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
              "coef": model.coef_.tolist(), "intercept": float(model.intercept_)}
    return params


def predict_ridge(params, f):
    X = f[params["columns"]].to_numpy(dtype=float)
    fill = np.array(params["fill_values"])
    X = np.where(np.isnan(X), fill, X)
    Z = (X - np.array(params["mean"])) / np.array(params["scale"])
    return Z @ np.array(params["coef"]) + params["intercept"]


def fit_lgbm(train, valid, cols, cfg, objective, alpha=None):
    p = dict(cfg["lightgbm"])
    rounds, stop = p.pop("num_boost_round"), p.pop("early_stopping_rounds")
    p.update({"objective": objective, "verbosity": -1})
    if alpha is not None:
        p["alpha"] = alpha
    dtrain = lgb.Dataset(train[cols], train["target_csi"])
    dvalid = lgb.Dataset(valid[cols], valid["target_csi"], reference=dtrain)
    return lgb.train(p, dtrain, rounds, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(stop, verbose=False)])


def main():
    cfg = fl.load_config()
    fl.MODELS.mkdir(exist_ok=True)
    fl.REPORTS.mkdir(exist_ok=True)
    df = fl.add_clear_sky(fl.load_hourly(), cfg)
    q_low, q_mid, q_high = cfg["forecast"]["quantiles"]
    min_clear = cfg["forecast"]["min_clear_sky_wm2"]

    rows, test_preds, info = [], [], {"models": {}}
    for h in fl.model_horizons(cfg):
        f = fl.make_features(df, h, min_clear).dropna(subset=["target_csi", "target_ghi"])
        cols = fl.feature_columns(f)
        parts = fl.split(f, cfg)
        train, valid, test = parts["train"], parts["valid"], parts["test"]
        print(f"\nHorizon {h} h: {len(train):,} train, {len(valid):,} valid, {len(test):,} test forecasts")

        clim = fl.fit_climatology(train)
        ridge = fit_ridge(train, cols, cfg["ridge"]["alpha"])
        point = fit_lgbm(train, valid, cols, cfg, "regression")
        quant = {q: fit_lgbm(train, valid, cols, cfg, "quantile", q) for q in (q_low, q_mid, q_high)}

        # Calibrate the range on 2024 (conformalised quantile regression): find how much
        # the low/high values must move so that the range holds the truth as often as
        # intended (80% for a 10-90 range). The test year 2025 is not used for this.
        def raw_range(part):
            return np.sort(np.column_stack([quant[q].predict(part[cols], num_iteration=quant[q].best_iteration)
                                            for q in (q_low, q_mid, q_high)]), axis=1)
        vq, vy = raw_range(valid), valid["target_csi"].to_numpy()
        scores = np.maximum(vq[:, 0] - vy, vy - vq[:, 2])
        level = q_high - q_low
        n = len(scores)
        delta = float(np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n)))
        print(f"  range calibration: low/high moved by {delta:+.3f} in clear-sky index")

        # Save models in portable formats (text and JSON, not pickle)
        point.save_model(str(fl.MODELS / f"lgbm_point_h{h}.txt"))
        for q, m in quant.items():
            m.save_model(str(fl.MODELS / f"lgbm_q{int(q * 100):02d}_h{h}.txt"))
        (fl.MODELS / f"ridge_h{h}.json").write_text(json.dumps(ridge))
        clim.rename_axis(["month", "hour"]).rename("csi").to_csv(fl.MODELS / f"climatology_h{h}.csv")
        info["models"][f"h{h}"] = {"features": cols, "lgbm_point_rounds": point.best_iteration,
                                   "range_calibration_delta": delta,
                                   "lgbm_quantile_rounds": {str(q): m.best_iteration for q, m in quant.items()}}

        for name, part in (("valid", valid), ("test", test)):
            clear = part["clear_target"]
            preds = {
                "climatology": fl.climatology_lookup(part, clim),
                "smart_persistence": fl.smart_persistence(part, clim),
                "ridge": pd.Series(predict_ridge(ridge, part), index=part.index),
                "lightgbm": pd.Series(point.predict(part[cols], num_iteration=point.best_iteration), index=part.index),
            }
            ghi = {k: v.clip(0, 1.2) * clear for k, v in preds.items()}
            for model, g in ghi.items():
                r = {"horizon_h": h, "period": name, "model": model,
                     **fl.point_scores(part["target_ghi"], g, ghi["smart_persistence"])}
                r["energy_mae_kwh"] = float(np.mean(np.abs(fl.energy_kwh(g, cfg) - fl.energy_kwh(part["target_ghi"], cfg))))
                rows.append(r)

            # Range forecast: sort the three quantiles so low <= middle <= high
            qs = raw_range(part)
            qs[:, 0] -= delta
            qs[:, 2] += delta
            qg = np.clip(qs, 0, 1.2) * clear.to_numpy()[:, None]
            truth = part["target_ghi"].to_numpy()
            rows.append({"horizon_h": h, "period": name, "model": "lightgbm_range",
                         "coverage_10_90_pct": 100 * float(np.mean((truth >= qg[:, 0]) & (truth <= qg[:, 2]))),
                         "mean_width_wm2": float(np.mean(qg[:, 2] - qg[:, 0])),
                         "pinball_q10": fl.pinball(truth, qg[:, 0], q_low),
                         "pinball_q50": fl.pinball(truth, qg[:, 1], q_mid),
                         "pinball_q90": fl.pinball(truth, qg[:, 2], q_high)})
            if name == "test":
                out = pd.DataFrame({"issued_ist": part.index, "target_ist": part["target_time"], "horizon_h": h,
                                    "actual_ghi": truth, "smart_persistence_ghi": ghi["smart_persistence"],
                                    "lightgbm_ghi": ghi["lightgbm"],
                                    "low_ghi": qg[:, 0], "mid_ghi": qg[:, 1], "high_ghi": qg[:, 2]})
                for c in ["actual", "lightgbm", "low", "mid", "high"]:
                    out[f"{c}_kwh"] = fl.energy_kwh(out[f"{c}_ghi"], cfg)
                test_preds.append(out)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(fl.REPORTS / "forecast_metrics.csv", index=False)
    preds = pd.concat(test_preds)
    preds.to_csv(fl.REPORTS / "forecast_test_predictions.csv", index=False)

    info.update({"trained_at": datetime.now().isoformat(timespec="seconds"),
                 "python": platform.python_version(), "lightgbm": lgb.__version__,
                 "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
                 "config": cfg})
    (fl.MODELS / "model_info.json").write_text(json.dumps(info, indent=2))

    # ------------------------------------------------------------- summary
    t = metrics[(metrics.period == "test") & metrics.model.isin(["smart_persistence", "ridge", "lightgbm"])]
    print("\nTEST YEAR (2025), daylight hours:")
    print(t.pivot(index="horizon_h", columns="model", values="rmse_wm2").round(1).add_suffix(" RMSE W/m2").to_string())
    print(t.pivot(index="horizon_h", columns="model", values="skill_vs_smart_persistence").round(3)
          [["ridge", "lightgbm"]].add_suffix(" skill").to_string())
    print(t.pivot(index="horizon_h", columns="model", values="energy_mae_kwh").round(1).add_suffix(" MAE kWh/h").to_string())
    rng = metrics[(metrics.period == "test") & (metrics.model == "lightgbm_range")]
    print(rng[["horizon_h", "coverage_10_90_pct", "mean_width_wm2"]].round(1).to_string(index=False))

    # ------------------------------------------------------------- plots
    sk = t[t.model.isin(["ridge", "lightgbm"])].pivot(index="horizon_h", columns="model", values="skill_vs_smart_persistence")
    ax = sk[["lightgbm", "ridge"]].plot(kind="bar", figsize=(7, 4), color=["#e8a317", "#9aa9b5"], rot=0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("Skill vs smart persistence")
    ax.set_title("Test year 2025: improvement over 'sky stays the same'")
    plt.tight_layout(); plt.savefig(fl.REPORTS / "forecast_skill_by_horizon.png", dpi=150); plt.close()

    week = preds[(preds.horizon_h == 1) & (preds.target_ist >= "2025-07-07") & (preds.target_ist < "2025-07-14")]
    # one row per hour, empty at night, so the lines break overnight instead of joining days
    week = week.set_index("target_ist").reindex(pd.date_range("2025-07-07", "2025-07-13 23:00", freq="h"))
    week.index.name = "target_ist"
    week = week.reset_index()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(week.target_ist, week.low_kwh, week.high_kwh, color="#e8a317", alpha=0.25, label="10-90% range")
    ax.plot(week.target_ist, week.mid_kwh, color="#e8a317", label="Forecast (middle)")
    ax.plot(week.target_ist, week.actual_kwh, color="black", linewidth=1, label="Actual (satellite-based)")
    ax.set_ylabel("Energy per hour (kWh)")
    ax.set_title("1-hour-ahead energy forecast, monsoon week 7-13 July 2025 (1 MW plant)")
    ax.legend(loc="upper left")
    plt.tight_layout(); plt.savefig(fl.REPORTS / "forecast_example_week.png", dpi=150); plt.close()
    print("\nSaved models/, reports/forecast_metrics.csv, reports/forecast_test_predictions.csv and two plots.")


if __name__ == "__main__":
    main()
