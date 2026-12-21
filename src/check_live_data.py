r"""
Check which hours of live satellite data Open-Meteo returns for Pilani on a given day.

    python src/check_live_data.py --date 2026-06-10

For every daylight hour it prints: the hourly satellite value, how many 10/15-minute values
exist and their time steps, and whether weather data exists. It also tries the satellite
sources one by one (if Open-Meteo accepts their names), to see whether one of them has the
hours that the automatic choice ("seamless") is missing. Send the output for one day in
May, June or July 2026 to find out where the gaps come from.
"""
import argparse

import pandas as pd
import requests

import forecast_lib as fl

SAT_URL = "https://satellite-api.open-meteo.com/v1/archive"
WX_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
# Possible names for single satellite sources; the script reports which ones the API accepts.
CANDIDATES = ["satellite_radiation_seamless", "jma_himawari", "jma_himawari_9", "himawari",
              "eumetsat_iodc", "eumetsat_lsa_saf_iodc", "eumetsat_sarah3", "eumetsat_lsa_saf_msg"]


def get(url: str, params: dict):
    r = requests.get(url, params=params, timeout=90)
    if r.status_code != 200:
        return None, r.text[:160]
    return r.json(), None


def series(js: dict) -> pd.Series:
    block = js.get("minutely_15") or js.get("hourly")
    s = pd.Series(block["shortwave_radiation"], index=pd.to_datetime(block["time"]), dtype=float)
    return s[~s.index.duplicated()].sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    day = pd.Timestamp(ap.parse_args().date)
    cfg = fl.load_config()
    s = cfg["site"]
    base = {"latitude": s["latitude"], "longitude": s["longitude"], "timezone": "Asia/Kolkata",
            "hourly": "shortwave_radiation", "start_date": f"{day:%Y-%m-%d}", "end_date": f"{day:%Y-%m-%d}"}

    hours = pd.date_range(day, day + pd.Timedelta(hours=23), freq="h")
    clear = fl.add_clear_sky(pd.DataFrame({"ghi_sat": float("nan")}, index=hours), cfg)["clear_ghi"]
    daylight = hours[clear > cfg["forecast"]["min_clear_sky_wm2"]]

    table = pd.DataFrame(index=daylight)
    table["clear_sky"] = clear[daylight].round(0)
    sources_ok = {}
    for name in CANDIDATES:
        js, err = get(SAT_URL, {**base, "models": name})
        if js is None:
            sources_ok[name] = f"not accepted ({err[:60]}...)"
            continue
        h = series(js)
        h.index = h.index - pd.Timedelta(hours=1)          # end label -> hour start
        table[name] = h.reindex(daylight).round(0)
        sources_ok[name] = f"{int(h.reindex(daylight).notna().sum())} of {len(daylight)} daylight hours"

    js, err = get(SAT_URL, {**base, "models": "satellite_radiation_seamless", "temporal_resolution": "native"})
    if js is not None:
        n = series(js).dropna()
        hour_of = (n.index - pd.Timedelta("1min")).floor("h")
        steps = n.index.to_series().diff().dt.total_seconds().div(60)
        table["native_values"] = n.groupby(hour_of).size().reindex(daylight).fillna(0).astype(int)
        table["native_steps_min"] = steps.groupby(hour_of).agg(
            lambda x: ",".join(sorted({str(int(v)) for v in x.dropna()}))).reindex(daylight)
    else:
        print("native request failed:", err)

    wx, err = get(WX_URL, {k: v for k, v in base.items() if k != "hourly"} | {"hourly": "cloud_cover"})
    if wx is not None:
        w = pd.Series(wx["hourly"]["cloud_cover"], index=pd.to_datetime(wx["hourly"]["time"]))
        table["weather_cloud_%"] = w.reindex(daylight)
    else:
        print("weather request failed:", err)

    print(f"\nSatellite and weather data for Pilani, {day:%d %b %Y} (hour = start of the hour, IST)\n")
    print(table.rename_axis("hour").reset_index().assign(hour=lambda t: t["hour"].dt.strftime("%H:%M")).to_string(index=False))
    print("\nSources:")
    for k, v in sources_ok.items():
        print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()
