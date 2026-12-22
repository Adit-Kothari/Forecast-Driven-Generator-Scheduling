# Forecast-Driven Generator Scheduling

SOP project (Sem II, 2026-27), proposed guide: Prof. H. D. Mathur.

Long-term goal: use machine learning forecasts of campus load and solar output to decide
how many of the 13 diesel generators to run during grid outages, saving diesel safely.

Current stage: **forecasting the energy the 1 MW rooftop solar plant will produce**,
1-4 hours ahead, from satellite and weather data (see "Solar energy forecast model" below).
To run it, jump to "Full setup guide".

## Folders
- data/raw        downloaded data, never edited by hand
- data/processed  cleaned hourly tables made by scripts
- models          trained forecast models
- src             Python scripts
- notebooks       exploration
- reports         plots and write-ups

## Data sources

Data was downloaded on 17-18 Dec 2026 for BITS Pilani, Pilani campus
(28.3639 N, 75.5870 E; coordinates from Wikipedia).

### 1. NASA POWER: hourly sunlight and temperature
- Files: data/raw/nasa_power_pilani_2001.csv ... nasa_power_pilani_2025.csv
- Provider: NASA Langley Research Center, POWER Project (Prediction Of Worldwide Energy Resources)
- Service: POWER Hourly API, https://power.larc.nasa.gov/api/temporal/hourly/point
- API documentation: https://power.larc.nasa.gov/docs/services/api/temporal/hourly/
- Request: community=RE, time-standard=LST, format=JSON, 1 Jan 2001 to 31 Dec 2025
- Columns:
  - ALLSKY_SFC_SW_DWN  all-sky sunlight on a flat surface (GHI), W/m2
  - CLRSKY_SFC_SW_DWN  clear-sky sunlight on a flat surface, W/m2
  - T2M                air temperature at 2 m, deg C
- Time: local solar time from longitude = UTC+5:00 (30 min behind IST)
- Underlying data: satellite-based estimates (CERES SYN1deg for sunlight), not a ground sensor
- How to cite: follow https://power.larc.nasa.gov/docs/referencing/
  Data reference: "The data was obtained from the POWER Project's Hourly 2.x.x version on 2026/12/17."
  (Replace 2.x.x with the version shown in the API response header, and add the
  full POWER reference text given on the referencing page.)

### 2. Open-Meteo: hourly weather (reanalysis)
- Files: data/raw/openmeteo_weather_pilani_2017.csv ... openmeteo_weather_pilani_2025.csv,
  units in data/raw/openmeteo_weather_units.csv
- Provider: Open-Meteo.com, Historical Weather API
- Service: https://archive-api.open-meteo.com/v1/archive
- API documentation: https://open-meteo.com/en/docs/historical-weather-api
- Request: timezone=Asia/Kolkata, 1 Jan 2017 to 31 Dec 2025, default "best match" model
- Columns: temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, cloud_cover,
  cloud_cover_low, cloud_cover_mid, cloud_cover_high, surface_pressure, wind_speed_10m,
  wind_direction_10m, shortwave_radiation, direct_radiation, diffuse_radiation
- Time: Indian Standard Time (UTC+5:30)
- Underlying data: weather reanalysis (ECMWF IFS analysis, ERA5 and ERA5-Land from the
  Copernicus Climate Change Service), on a 9-25 km grid
- Licence: CC BY 4.0, attribution required (https://open-meteo.com/en/licence)
- How to cite:
  Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo.
  https://doi.org/10.5281/zenodo.7970649
  Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the
  Royal Meteorological Society, 146(730), 1999-2049. https://doi.org/10.1002/qj.3803

### 3. NREL NSRDB: 15-minute sunlight and weather, 2017-2019
- Files: data/raw/nsrdb_iodc_pilani_2017_15min.csv ... nsrdb_iodc_pilani_2019_15min.csv,
  site information in data/raw/nsrdb_iodc_site_info.txt
- Provider: National Renewable Energy Laboratory (NREL), National Solar Radiation Database
- Dataset: METEOSAT IODC Region, Physical Solar Model v3, 4 km grid, 15-minute steps
- Service: https://developer.nlr.gov/api/nsrdb/v2/solar/msg-iodc-download (free API key)
- Coverage: 2017-2019 only. Checked with src/probe_nsrdb_years.py on 18 Dec 2026:
  2020-2025 are not offered, and the Himawari dataset has no data for Pilani.
- Columns (21): GHI, DNI, DHI and clear-sky versions, temperature, dew point, relative
  humidity, pressure, wind speed and direction, cloud type, aerosol optical depth,
  precipitable water, ozone, surface albedo, solar zenith angle, fill flag, and others
- Time: requested in UTC, converted to IST; each row starts its 15-minute period
- About 8% of rows were gap-filled by NREL (Fill Flag not 0)
- How to cite: Habte, A. et al. (2021). Estimating Surface Solar Irradiance Using
  Meteosat-8 Satellite for India and Surrounding Regions (2017-2019). NREL/TP-5D00-77883.

### 4. CAMS Radiation Service: 15-minute sunlight, 2020-2025
- Files: data/raw/cams_pilani_2020_15min.csv ... cams_pilani_2025_15min.csv
- Provider: Copernicus Atmosphere Monitoring Service (CAMS), via the SoDa service
  (https://www.soda-pro.com, free account), downloaded with pvlib.iotools.get_cams
- Columns: ghi, bhi, dhi, dni (all-sky), their clear-sky versions, top-of-atmosphere
  ghi_extra, and Reliability (share of valid satellite data in the period)
- Units: average W/m2 over each 15 minutes
- Time: requested in UTC, converted to IST; each row starts its 15-minute period
- Pilani is near the edge of CAMS coverage. Compared with NASA POWER (2022-2025), daily
  totals correlate at 0.95 but CAMS reads about 5% lower.

## Processed data (made by src/build_master_dataset.py, not stored on GitHub)
- data/processed/pilani_15min.csv: NSRDB (2017-2019) + CAMS (2020-2025) sunlight,
  every 15 min, scaled to NASA POWER level month by month
- data/processed/satellite_correction_factors.csv: the monthly scaling factors (kept on GitHub)
- data/processed/pilani_hourly.csv: one row per IST hour, 2001-2025: NASA sunlight and
  temperature, corrected satellite sunlight with its within-hour min/max/spread, Open-Meteo
  weather, and the clear-sky index (actual / clear-sky sunlight)
- All rows are labelled by the start of their period in IST (row 12:00 = 12:00-13:00).

### Downloaded but not yet used by the model
- data/raw/airquality_pilani_2022-2025.csv: dust and aerosol optical depth (CAMS global,
  from Aug 2022), made by src/fetch_air_quality.py. Planned for the dust-storm features.

### Not yet downloaded
- Archived weather forecasts (issued 1-3 days ahead, 2024-2025): run src/fetch_forecast_archive.py
- Campus load: I-BLEND, IIIT-Delhi (https://www.nature.com/articles/sdata201915)
- Campus plant data: panel tilt, panel data sheet and metered generation (from the estate office)

---

# Solar energy forecast model (version 1)

## What it predicts
For every hour of daylight, the energy (kWh) the 1 MW campus plant will produce
**1, 2, 3 and 4 hours ahead**, with a **low-high range** that should contain the real value
about 80% of the time.

**Live forecast (src/live_forecast.py)** always covers the **next 4 hours after the run time**.
Live satellite data arrives 30 minutes to 3 hours late, so the forecast is made from the latest
satellite hour with the model whose horizon reaches each target hour. Example: at 20:10 with
data up to 18:00, the hours 21:00-01:00 are 4-7 hours past the data, so the 4-7 h models are
used. For this, models are trained for 1-8 hours ahead (`max_horizon_hours` and
`live_hours_ahead` in config.json); if the data is more than 4 hours late, the hours the models
cannot reach are left out.

## How it works
1. **Clear-sky sunlight.** pvlib computes the sunlight a cloudless sky would give at Pilani
   for every hour (Ineichen model with average haze). This depends only on the sun's
   position, so it is known in advance.
2. **Clear-sky index (CSI)** = actual sunlight / clear-sky sunlight. 1 means a clear sky,
   0.3 means heavy cloud or dust. The model predicts the CSI, because it removes the daily
   and seasonal sun cycle and leaves only the weather.
3. **Inputs (features)**, all known at the time the forecast is made: the CSI now, 1 and 2 hours
   ago, the same hour yesterday and the 3-hour average; how much the sunlight jumped around
   inside the last hour (from 15-minute data); current weather (cloud cover, humidity,
   temperature, wind, pressure and its 3-hour change, recent rain); and the hour and day of
   year of the target time.
4. **Models.** One set per horizon:
   - LightGBM (gradient-boosted decision trees) for the main forecast
   - LightGBM quantile models for the 10% and 90% values (the range)
   - Ridge regression (a linear model) as a simple comparison
5. **Calibrating the range.** The raw range held the true value only ~69% of the time, so it
   is widened by an amount learned on 2024 data (conformalised quantile regression).
6. **Energy.** forecast CSI x clear-sky sunlight = forecast sunlight (W/m2), then
   energy (kWh) = 1000 kW x sunlight / 1000 x performance ratio (0.78) x 1 hour.

## Data split
| Part | Years | Used for |
|---|---|---|
| Train | 2017-2023 | learning the model |
| Validation | 2024 | choosing when to stop training, calibrating the range |
| Test | 2025 | final score, never seen during training |

## Results on 2025 (daylight hours)
| Hours ahead | LightGBM RMSE (W/m2) | Ridge RMSE | Smart persistence RMSE | LightGBM skill | Energy MAE (kWh/h) | Range coverage |
|---|---|---|---|---|---|---|
| 1 | 60.6 | 75.2 | 81.9 | 26% | 31 | 79.4% |
| 2 | 81.8 | 95.7 | 121.2 | 33% | 44 | 78.5% |
| 3 | 91.8 | 103.7 | 147.7 | 38% | 50 | 79.1% |
| 4 | 97.7 | 107.5 | 163.4 | 40% | 54 | 78.9% |
| 5 | 100.6 | 109.7 | 167.4 | 40% | 56 | 79.0% |
| 6 | 103.0 | 111.1 | 164.0 | 37% | 58 | 78.0% |
| 7 | 104.2 | 112.4 | 154.6 | 33% | 59 | 78.4% |
| 8 | 105.5 | 113.1 | 146.2 | 28% | 60 | 77.7% |

Hours 5-8 are trained only for the live forecast (see below); reports and accuracy tests use 1-4.

- **Smart persistence** = "the clear-sky index stays as it is now", the standard baseline.
- **Skill** = 1 - (model RMSE / persistence RMSE). 0 means no better than the baseline.
- **Coverage** = how often the real value fell inside the 10-90% range (target 80%).
- Full numbers: reports/forecast_metrics.csv. Plots:

![Skill by horizon](reports/forecast_skill_by_horizon.png)
![Example week](reports/forecast_example_week.png)

## Choices worth knowing
- **No leakage.** An earlier version took clear-sky sunlight from the satellite files, which
  already contains that hour's real dust. It was replaced by pvlib's clear-sky model. RMSE at
  1 hour went from 57.6 to 60.6 W/m2, so part of the earlier score was not honest. A side
  effect: dust now lowers the CSI, so dust storms are visible to the model.
- **Portable model files.** LightGBM models are saved as text (.txt) and ridge models as
  JSON, not pickle, so they load on any operating system and Python version.
- **One settings file.** Site, plant size, performance ratio, years and model options are in
  config.json. Change them there, not in the code.

## Limits of version 1
- "Actual" values are satellite estimates, not the plant's meter readings.
- Energy uses sunlight on a flat surface and an assumed performance ratio of 0.78: no panel
  tilt or temperature effect yet.
- No weather or dust forecasts as inputs yet, and no day-ahead forecast.
- Live use is tested with src/live_backtest.py; a live dashboard is planned.

## Next (version 2)
- Add archived weather forecasts (Open-Meteo Previous Runs) and a day-ahead horizon
- Add dust and aerosol features (May-June dust storms)
- Detect rain, dust-storm and fog events
- Tilted-panel and temperature-corrected energy with pvlib
- Live forecasts from fetch_live_forecast.py and fetch_air_quality.py --live

---

# Testing on live data

The model can be checked against the latest real data, not only the stored years.

## One-time calibration
The live satellite feed (Open-Meteo Satellite Radiation API) is a different product from the
NSRDB/CAMS data used for training. This scales it to the same NASA level, month by month:
```
python src/calibrate_live_satellite.py
```
It saves models/live_satellite_factors.csv. A month whose factor is more than 15% from the
median of all months is treated as bad data and gets the median instead (2025 January came
out at 0.51 against 0.87-0.95 for the rest).

## Test the accuracy for a day or a range of days
```
python src/test_accuracy.py                                    # today so far (live data)
python src/test_accuracy.py --date 2026-12-20                  # one whole day
python src/test_accuracy.py --date 2026-12-15 --to 2026-12-20  # several days
python src/test_accuracy.py --year 2026                        # 1 Jan 2026 to today
python src/test_accuracy.py --year 2026 --source cams          # CAMS + ERA5, as in training
python src/test_accuracy.py --date 2025-07-10 --source stored  # stored data, no internet
```
For every daylight hour of those days it makes the forecasts the model would have made 1-4
hours earlier, using only data available then, and compares them with what the satellite
measured. It prints:
1. accuracy by hours ahead: average error (kWh), error % and accuracy % (100 - error %),
   bias, skill against persistence, how often the actual value was inside the range, and the
   2025 test error for comparison
2. daily energy: the day's summed forecasts vs the actual energy, with a sky label
   (clear, hazy / partly cloudy, cloudy / dusty)
3. hour by hour: the actual value and the forecasts made 1, 2, 3 and 4 hours earlier

For more than a week it shows accuracy by month and by type of day (clear, hazy, cloudy)
instead of hour by hour, and downloads the data one month at a time.
Saved in reports/accuracy/ (uploaded to GitHub): accuracy_<dates>.csv (every forecast with its actual value),
accuracy_<dates>_daily.csv, accuracy_<dates>_monthly.csv and accuracy_<dates>.png.
Live data needs internet and no key; older dates use Open-Meteo's archive of past forecasts.
Check: `--year 2025 --source stored` reproduces the 2025 test results (1 h error 31.1 kWh).
With --source stored, only 2024 and 2025 are a fair test (2017-2023 trained the model).

Which data to test with:
- `--source cams` (best for past days): CAMS sunlight + ERA5 weather, the same data types the
  model was trained on, with no gaps; about 2 days behind today. Needs `$env:SODA_EMAIL`.
- `--source live` (default): the live Open-Meteo satellite feed the dashboard would use. For
  Pilani this is EUMETSAT IODC only, and it has long gaps in May-July 2026 (35-40% of
  daylight hours missing; check with `python src/check_live_data.py --date 2026-06-10`).
(`src/live_backtest.py` is the older version of this: last 3 days only.)

## Live corrections (fitted from 2026 data)
The live feed (EUMETSAT IODC via Open-Meteo) differs from the CAMS data the model was trained
on, so three corrections are applied to live data only:
1. **Shape through the day** - `models/live_hour_factors.csv`, one factor per month and hour.
   Live reads up to 2x too high at 06:00-08:00 and 6-18% too low at midday, consistent with a
   15-30 minute time offset. Fitted on 2026 live vs CAMS; on months not used for fitting it
   cuts the live-vs-CAMS difference from 73 to 56 kWh per hour.
   Refit: `python src/test_accuracy.py --year 2026 --raw`, then `python src/calibrate_live_by_hour.py`
2. **Gaps** - missing satellite hours are filled with the weather model's sunlight for the
   model's inputs only (never as "actual"), and marked. In normal running only gaps before the
   latest satellite hour are filled; after more than 3 h without satellite data, all recent hours.
3. **Range** - `models/live_range_adjust.json` widens the 10-90% range so it holds about 80% on
   live data. Fit: `python src/test_accuracy.py --year 2026 --raw-range`, then
   `python src/calibrate_live_range.py`, then check with `python src/test_accuracy.py --year 2026`.

Each fit must use results without that correction (`--raw`, `--raw-range`), or corrections
would stack. Result files are named `*_liveraw`, `*_norange`, plain (all corrections), `*_cams`
and `*_stored`.

## Things to know
- A few days is a small sample: test cloudy, foggy and dusty days too before quoting an accuracy.
- "Actual" is the satellite estimate, not the plant meter.
- Weather inputs come from a forecast model live, but from ERA5 reanalysis in training.
- Data from Open-Meteo is free under CC BY 4.0.
- A live dashboard (GitHub Pages) is planned for later.

---

# Full setup guide (Windows, macOS and Linux)

## Windows PowerShell: the environment in one place
First time only (creates the environment and installs the libraries):
```powershell
cd D:\sop-generator
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Every time you open a new PowerShell window:
```powershell
cd D:\sop-generator
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```
`(.venv)` at the start of the prompt means it is active; `deactivate` leaves it. Use your own
project folder in place of `D:\sop-generator`. The `Set-ExecutionPolicy` line lasts only for
that window, so it is repeated each time. Command Prompt instead: `.venv\Scripts\activate.bat`.

The commands differ only in how you start Python and activate the virtual environment.
Everything after step 4 is the same on all three systems.

## Step 1: Install Python and Git
Use **Python 3.10 to 3.13** (tested on 3.10). Very new versions sometimes do not yet have
ready-made LightGBM packages; if `pip install` fails for that reason, install Python 3.12.

**Windows**
1. Python: download from https://www.python.org/downloads/ and, in the installer, tick
   **"Add python.exe to PATH"**.
2. Git: https://git-scm.com/download/win (default options are fine).
3. Check in PowerShell: `python --version` and `git --version`

**macOS**
1. Install Homebrew if you do not have it: https://brew.sh
2. In Terminal: `brew install python@3.12 git libomp`
   (LightGBM needs `libomp` on macOS; without it, importing lightgbm fails.)
3. Check: `python3 --version` and `git --version`

**Linux (Ubuntu / Debian)**
1. In a terminal: `sudo apt update && sudo apt install python3 python3-venv python3-pip git`
2. Check: `python3 --version` and `git --version`

## Step 2: Get the code
Same on all systems:

```
git clone https://github.com/Adit-Kothari/forecast-driven-generator-scheduling.git
cd forecast-driven-generator-scheduling
```

## Step 3: Create a virtual environment
A virtual environment (.venv) keeps this project's libraries separate from the rest of
the computer. Create it once:

| System | Command |
|---|---|
| Windows | `python -m venv .venv` |
| macOS / Linux | `python3 -m venv .venv` |

## Step 4: Activate it (every time you open a new terminal)

| System / terminal | Command |
|---|---|
| Windows PowerShell | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

You will see `(.venv)` at the start of the prompt. After this, **`python` means the
project's Python on every system** (also on macOS and Linux). To leave: `deactivate`.

## Step 5: Install the libraries
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Check: `python -c "import pandas, lightgbm, pvlib; print('ok')"`

## Step 6: Build the processed data
The raw data is already in data/raw, so no download or API key is needed:
```
python src/build_master_dataset.py
```
This creates data/processed/pilani_hourly.csv and pilani_15min.csv.

## Step 7: Make a forecast
The trained models are already in models/:
```
python src/predict_forecast.py --issued "2025-07-10 10:00"
```
`--issued` is the hour (IST) at which the forecast is made; leave it out to use the latest
hour in the data. The output lists the low, middle and high energy for the next 4 hours,
and the actual value when it is known. At night it prints "night: no solar energy".

## Step 8 (optional): Retrain and re-test
```
python src/train_forecast.py
```
Takes about 3 minutes. It rewrites models/, reports/forecast_metrics.csv and the two plots.

Forward slashes in paths (`src/predict_forecast.py`) work on Windows too.

---

# Downloading the data again (optional)
Only needed to refresh or extend the raw data. Run with the virtual environment active.

| Script | What it downloads | Key needed |
|---|---|---|
| `python src/fetch_nasa_power.py` | NASA POWER hourly sunlight and temperature, 2001-2025 | none |
| `python src/fetch_weather.py` | Open-Meteo hourly weather, 2017-2025 | none |
| `python src/fetch_nsrdb_15min.py` | NREL NSRDB 15-min sunlight, 2017-2019 | NSRDB_API_KEY, NSRDB_EMAIL |
| `python src/fetch_cams_15min.py` | CAMS 15-min sunlight, 2020-2025 (`--test` downloads one month) | SODA_EMAIL |
| `python src/fetch_air_quality.py` | dust and aerosol, Aug 2022-2025 (`--live` = next 5 days) | none |
| `python src/fetch_forecast_archive.py` | archived weather forecasts, 2024-2025 | none |
| `python src/fetch_live_forecast.py` | today's weather forecast, saved to data/live | none |
| `python src/probe_nsrdb_years.py` | checks which NSRDB years exist | NSRDB_API_KEY, NSRDB_EMAIL |

Then rebuild: `python src/build_master_dataset.py`

## Setting keys safely
Keys are read from environment variables. Set them in the terminal for that session only:

| Terminal | Command |
|---|---|
| Windows PowerShell | `$env:NSRDB_API_KEY = "your-key"` |
| Windows Command Prompt | `set NSRDB_API_KEY=your-key` |
| macOS / Linux | `export NSRDB_API_KEY="your-key"` |

Get the keys from https://developer.nrel.gov/signup/ (NSRDB) and https://www.soda-pro.com
(free account, used as SODA_EMAIL). **Never put keys in code, files, commits or chat.**

---

# Project structure
```
config.json               all settings (site, plant, years, model options)
requirements.txt          Python libraries
data/raw/                 downloaded data, never edited by hand
data/processed/           tables built by build_master_dataset.py
data/live/                live forecasts (not on GitHub)
models/                   trained models (.txt, .json) and model_info.json
reports/                  metrics and plots
src/forecast_lib.py       shared code: features, clear-sky, baselines, scores, energy
src/train_forecast.py     trains and tests the models
src/predict_forecast.py   makes a forecast from the saved models
src/build_master_dataset.py  merges and aligns all data sources
src/live_forecast.py      downloads live data and makes the current forecast
src/calibrate_live_satellite.py  scales the live satellite feed to the training level
src/test_accuracy.py      accuracy test for any day or range of days (live or stored data)
src/live_backtest.py      older quick test: last 3 days of live data
src/calibrate_live_by_hour.py  month x hour correction of the live feed (from live vs CAMS)
src/calibrate_live_range.py    widens the range for live data to hold about 80%
src/check_live_data.py    shows, hour by hour, which satellite data exists for a day
src/fetch_*.py            download scripts
```

# Troubleshooting
| Problem | Fix |
|---|---|
| Windows: "running scripts is disabled on this system" | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then activate again |
| `python` not found (Windows) | Reinstall Python with "Add python.exe to PATH" ticked, or use `py` instead of `python` |
| `python` not found (macOS / Linux) | Use `python3` before activating; after activating, `python` works |
| Linux: "ensurepip is not available" | `sudo apt install python3-venv`, then create the venv again |
| macOS: "Library not loaded: libomp.dylib" | `brew install libomp` |
| `pip install` cannot find lightgbm | Your Python is too new; install Python 3.12 and recreate .venv |
| `FileNotFoundError: data/processed/pilani_hourly.csv` | Run `python src/build_master_dataset.py` first |
| `ModuleNotFoundError` | The virtual environment is not active; run the activate command (step 4) |
| Project folder moved or renamed | Delete .venv and repeat steps 3-5 (a venv cannot be moved) |
