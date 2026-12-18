r"""
Plot sunlight at BITS Pilani on three typical days: summer, monsoon and winter.

Run after fetch_nasa_power.py:  python src\plot_solar_days.py
Output: reports/solar_three_days.png and a short summary in the terminal.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "nasa_power_pilani_2024.csv"
OUT = ROOT / "reports" / "solar_three_days.png"

DAYS = {"Summer (15 May 2024)": "2024-05-15",
        "Monsoon (15 Jul 2024)": "2024-07-15",
        "Winter (15 Dec 2024)": "2024-12-15"}

df = pd.read_csv(DATA, index_col="time", parse_dates=True)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, (label, day) in zip(axes, DAYS.items()):
    d = df.loc[day]
    ax.plot(d.index.hour, d["CLRSKY_SFC_SW_DWN"], "--", color="grey", label="Clear sky")
    ax.plot(d.index.hour, d["ALLSKY_SFC_SW_DWN"], color="orange", linewidth=2, label="Actual")
    ax.set_title(label)
    ax.set_xlabel("Hour of day")
    ax.set_xticks(range(0, 24, 3))
    ax.grid(alpha=0.3)

    peak_time = d["ALLSKY_SFC_SW_DWN"].idxmax()
    print(f"{label}: peak {d['ALLSKY_SFC_SW_DWN'].max():.0f} W/m2 at {peak_time:%H:%M}, "
          f"daily energy {d['ALLSKY_SFC_SW_DWN'].sum() / 1000:.2f} kWh/m2")

axes[0].set_ylabel("Sunlight on a flat surface (W/m\u00b2)")
axes[0].legend()
fig.suptitle("BITS Pilani sunlight, NASA POWER hourly data")
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=150)
print(f"Saved {OUT}")
plt.show()
