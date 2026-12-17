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

All data was downloaded on 17 Dec 2026 for BITS Pilani, Pilani campus
(28.3639 N, 75.5870 E; coordinates from Wikipedia).

### 1. NASA POWER: hourly sunlight and temperature
- Files: data/raw/nasa_power_pilani_2022.csv ... nasa_power_pilani_2025.csv
- Provider: NASA Langley Research Center, POWER Project (Prediction Of Worldwide Energy Resources)
- Service: POWER Hourly API, https://power.larc.nasa.gov/api/temporal/hourly/point
- API documentation: https://power.larc.nasa.gov/docs/services/api/temporal/hourly/
- Request: community=RE, time-standard=LST, format=JSON, 1 Jan 2022 to 31 Dec 2025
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
- Files: data/raw/openmeteo_weather_pilani_2022.csv ... openmeteo_weather_pilani_2025.csv,
  units in data/raw/openmeteo_weather_units.csv
- Provider: Open-Meteo.com, Historical Weather API
- Service: https://archive-api.open-meteo.com/v1/archive
- API documentation: https://open-meteo.com/en/docs/historical-weather-api
- Request: timezone=Asia/Kolkata, 1 Jan 2022 to 31 Dec 2025, default "best match" model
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

### Not yet downloaded
- Campus load: I-BLEND, IIIT-Delhi (https://www.nature.com/articles/sdata201915)
- Archived weather forecasts: Open-Meteo Historical Forecast API
  (https://open-meteo.com/en/docs/historical-forecast-api)
- Generator fuel data: 500 kVA data sheet; placeholder model from the HOMER Pro manual

## How to run
    cd "D:\SOP 3-2"
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .venv\Scripts\Activate.ps1
    python src\fetch_nasa_power.py
    python src\plot_solar_days.py
    python src\fetch_weather.py
