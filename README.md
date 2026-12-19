# Forecast-Driven Generator Scheduling

SOP project (Sem II, 2026-27), proposed guide: Prof. H. D. Mathur.

Goal: use machine learning forecasts of campus load and solar output to decide how many
of the 13 diesel generators to run during grid outages, saving diesel safely.

## Folders
- data/raw        downloaded data, never edited by hand
- data/processed  cleaned hourly tables made by scripts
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
- data/processed/satellite_correction_factors.csv: the monthly scaling factors
- data/processed/pilani_hourly.csv: one row per IST hour, 2001-2025: NASA sunlight and
  temperature, corrected satellite sunlight with its within-hour min/max/spread, Open-Meteo
  weather, and the clear-sky index (actual / clear-sky sunlight)
- All rows are labelled by the start of their period in IST (row 12:00 = 12:00-13:00).

### Not yet downloaded
- Campus load: I-BLEND, IIIT-Delhi (https://www.nature.com/articles/sdata201915)
- Archived weather forecasts: Open-Meteo Historical Forecast API
  (https://open-meteo.com/en/docs/historical-forecast-api)
- Generator fuel data: 500 kVA data sheet; placeholder model from the HOMER Pro manual

## Set up on any computer (Windows, macOS or Linux)
1. Install Python 3.10 or newer and Git.
2. Get the code and create a virtual environment:

        git clone https://github.com/Adit-Kothari/forecast-driven-generator-scheduling.git
        cd forecast-driven-generator-scheduling
        python -m venv .venv

3. Activate it:
   - Windows PowerShell: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then `.venv\Scripts\Activate.ps1`
   - macOS / Linux: `source .venv/bin/activate`
4. Install the libraries: `pip install -r requirements.txt`
5. Rebuild the processed data (raw data is already in the repository):
   `python src/build_master_dataset.py`
6. Use the forecast model (trained models are included in models/):

        python src/predict_forecast.py --issued "2025-07-10 10:00"
        python src/train_forecast.py        # optional: retrain and re-test (about 3 minutes)

Forward slashes in paths work on Windows too, so these commands are the same everywhere.
Settings (site, plant size, performance ratio, years, model options) are in config.json.

## Forecast model (version 1)
- Predicts the clear-sky index 1-4 hours ahead with LightGBM, then converts it to sunlight
  and to energy (kWh per hour) for the 1 MW plant.
- Clear-sky sunlight comes from pvlib (Ineichen model with average haze), so no future
  information leaks into the inputs.
- Gives a 10-90% range from quantile models, calibrated on 2024 (conformalised quantile
  regression).
- Trained on 2017-2023, tuned on 2024, tested on 2025. Results: reports/forecast_metrics.csv.
- Not yet included: weather and dust forecasts as inputs, day-ahead horizon, tilted-panel
  and temperature effects, live inputs. Energy uses an assumed performance ratio of 0.78.

## How to run
    cd D:\sop-generator
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .venv\Scripts\Activate.ps1
    python src\fetch_nasa_power.py         # 2001-2025, hourly
    python src\fetch_weather.py            # 2017-2025, hourly
    $env:NSRDB_API_KEY = "your-key"; $env:NSRDB_EMAIL = "your-email"
    python src\fetch_nsrdb_15min.py        # 2017-2019, 15 min
    $env:SODA_EMAIL = "your-email"
    python src\fetch_cams_15min.py         # 2020-2025, 15 min
    python src\build_master_dataset.py     # builds data/processed
    python src\plot_solar_days.py

Never put API keys in code, files or commits: set them only in the PowerShell window.
