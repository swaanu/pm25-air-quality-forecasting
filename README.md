# PM2.5 Air Quality Forecasting & Spatial Mapping

Forecasting next-day noon PM2.5 concentrations across **468 monitoring stations in Bihar** and cleaning raw telemetry from **76 low-cost sensors in Kanpur**, with high-resolution spatial pollution maps across the state.

*Built for CS771 (Introduction to Machine Learning) at IIT Kanpur.*

---

## What This Project Does

Winter air pollution in the Indo-Gangetic Plain swings wildly—from clean monsoon days around 20 µg/m³ to severe November haze above 400 µg/m³. Given hourly sensor history up to noon today, the goal is to predict PM2.5 at noon tomorrow across every station, and interpolate those predictions into continuous statewide heatmaps.

The project runs in two connected parts:

### 1. Raw Sensor Sanitization & Calibration (Kanpur — `notebook_part0_kanpur.ipynb`)
Real-world low-cost air monitors don't produce clean CSVs. Working with 15-minute UTC telemetry from **76 Kanpur sensors** (July–August 2026), this pipeline:
- Reshapes wide multi-sensor telemetry into an **82,131-row hourly table** (`data/kanpur_hourly_clean.csv`) while averaging sub-hourly readings (`AC0BFBE34CC7`, 15-min cadence).
- Reindexes onto the full 1,488-hour calendar grid to expose a **117-hour complete network blackout** (`Aug 5–10`).
- Flags hardware faults rather than silently dropping or interpolating them: **136** error-code spikes ($\ge 999$ or $< 0$), **813** unphysical zeros, **929** stuck-sensor readings ($\ge 24\text{h}$ constant), and **2** persistently broken sensors (`>50%` bad readings).
- Evaluates cross-family OLS calibration across **21 co-located sensor pairs** within 3 km and plots the urban boundary-layer diurnal cycle in IST.

### 2. Next-Day Forecasting & Spatial Mapping (Bihar — `notebook_main.ipynb`)
Using hourly readings across **468 Bihar stations** (Jan–Aug 2024 train, Sep–Nov 2024 validation):
- Engineers **40 spatio-temporal features** across four signal groups:
  - **24h local history** at each station
  - **Neighbourhood context** (mean of 5 and 15 nearest stations, 24h neighbourhood averages, local anomaly, and Inverse-Distance-Weighted neighbor estimate)
  - **State-wide network summary** (mean, median, 24h trend, 90th percentile across all 468 stations)
  - **Calendar seasonality** (yearly Fourier harmonics + day of week)
- Runs leave-one-group-out ablation and compares **Ridge regression** ($\alpha = 10{,}000$), **Persistence**, and **HistGradientBoosting**.
- Shows why gradient-boosted trees fail under distribution shift: trees cannot extrapolate past their training ceiling (`262.4 µg/m³` max prediction vs. `~500 µg/m³` November winter peaks), while linear Ridge extrapolates smoothly.
- Evaluates forecast horizon degradation across **1h, 3h, 6h, 12h, and 24h** lead times.
- Interpolates station forecasts onto **3,396 Bihar grid points** (0.05° spacing) using Inverse Distance Weighting (IDW), cutting spatial map RMSE from `25.1` to `14.2 µg/m³` (`r = 0.596` pattern correlation).
- Packages the full-year retrained model (`submission/model.pkl` + `submission/forecast.py`) for ~0.03 s inference per issue time.

---

## Results Summary (91 Validation Days: Sep–Nov 2024)

| Month | Persistence (RMSE / MAE) | Simple Ridge, 29 feat (RMSE / MAE) | Final Ridge, 40 feat (RMSE / MAE) |
|-------|--------------------------|------------------------------------|-----------------------------------|
| **September** | 23.3 / 8.9 | 20.3 / 10.3 | **19.6 / 8.3** |
| **October** | 20.2 / 12.0 | 19.4 / 13.5 | **18.0 / 11.9** |
| **November** | 47.8 / 31.7 | 43.1 / 30.8 | **42.3 / 29.9** |
| **Overall** | 32.7 / 17.5 | 29.6 / 18.2 | **28.8 / 16.7** |

- **Overall improvement:** Beats persistence by **~4.0 µg/m³ RMSE** across the 3-month validation window (and **5.5 µg/m³** during severe November haze).
- **Inference speed:** `submission/forecast.py` runs in **~0.03–0.04 s median** across all 468 stations (verified with `starter/check_submission.py`: `RESULT: OK`).

---

## Repository Structure

```
├── notebook_part0_kanpur.ipynb   # Raw Kanpur sensor cleaning, flagging & calibration
├── notebook_main.ipynb           # Feature engineering, ablation, lead-time & IDW mapping
├── submission/
│   ├── forecast.py               # Standalone next-day forecast(history, issue_time) module
│   ├── model.pkl                 # Trained Ridge (alpha=10000) + precomputed spatial indices
│   └── bihar_stations.csv        # Station coordinates (468 sensors)
├── starter/
│   ├── check_submission.py       # Automated format, timing & sanity check runner
│   └── forecast_template.py
├── data/
│   ├── bihar_pm25_hourly_jan_nov_2024.csv
│   ├── bihar_stations.csv
│   ├── bihar_grid_005deg.csv
│   ├── bihar_boundary.csv
│   ├── kanpur_pm25_raw_jul_aug_2026.csv
│   └── kanpur_hourly_clean.csv   # Sanitized 82,131-row output from Part 0
├── plots/                        # Ablation, diurnal, lead-time, and IDW map comparisons
├── report/
│   ├── report.pdf                # Full technical report
│   └── report.tex                # LaTeX source
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Verify the packaged forecasting model (runs 30 November issue times)
python starter/check_submission.py submission
```

Or open `notebook_part0_kanpur.ipynb` and `notebook_main.ipynb` in Jupyter to walk through all experiments and plots.
