"""Final Part 5 submission forecast module."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# Load model and precomputed metadata once at import time
ARTIFACT = joblib.load(HERE / "model.pkl")
MODEL = ARTIFACT["model"]
SENSOR_IDS = ARTIFACT["sensor_ids"]
NEAREST_5_IDX = ARTIFACT["nearest_5_idx"]
NEAREST_10_IDX = ARTIFACT["nearest_10_idx"]
NEAREST_15_IDX = ARTIFACT["nearest_15_idx"]
IDW_10_WEIGHTS = ARTIFACT["idw_10_weights"]
N_STATIONS = len(SENSOR_IDS)


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """history: wide hourly table (DatetimeIndex 'timestamp', one string column per sensor_id),
    every hour from 1 Jan 2024 00:00 up to and including issue_time.
    issue_time: 12:00 on some day (IST).
    Returns predicted PM2.5 for issue_time + 24 h, indexed by sensor_id (all 468 stations).
    """
    # Defensive: ensure column order matches training
    window_df = history[SENSOR_IDS].loc[issue_time - pd.Timedelta(hours=23): issue_time]
    window_24h = window_df.to_numpy(dtype=float)  # shape (24, 468)
    readings_at_t = window_24h[-1, :]              # shape (468,)

    # Feature Group 1: 24 hourly lags (t down to t-23)
    g1 = window_24h[::-1, :].T                     # shape (468, 24)

    # Feature Group 3: Multi-Scale Spatial
    m5_t = readings_at_t[NEAREST_5_IDX].mean(axis=1)
    m15_t = readings_at_t[NEAREST_15_IDX].mean(axis=1)
    m24_all = window_24h.mean(axis=0)
    m5_24h = m24_all[NEAREST_5_IDX].mean(axis=1)
    m15_24h = m24_all[NEAREST_15_IDX].mean(axis=1)
    anom = readings_at_t - m15_t
    idw10 = np.sum(readings_at_t[NEAREST_10_IDX] * IDW_10_WEIGHTS, axis=1)
    g3 = np.column_stack([m5_t, m15_t, m5_24h, m15_24h, anom, idw10])

    # Feature Group 4: Network Macro
    net_mean_t = readings_at_t.mean()
    net_med_t = np.median(readings_at_t)
    net_24_mean = m24_all.mean()
    net_24_delta = net_mean_t - window_24h[0, :].mean()
    net_p90 = np.percentile(readings_at_t, 90)
    g4 = np.tile(np.array([net_mean_t, net_med_t, net_24_mean, net_24_delta, net_p90]), (N_STATIONS, 1))

    # Feature Group 6: Calendar & Seasonality (d = integer days since 1 Jan 2024)
    d = (issue_time.normalize() - pd.Timestamp("2024-01-01")).days
    sin1 = np.sin(2 * np.pi * d / 365.0)
    cos1 = np.cos(2 * np.pi * d / 365.0)
    sin2 = np.sin(4 * np.pi * d / 365.0)
    cos2 = np.cos(4 * np.pi * d / 365.0)
    dow = issue_time.dayofweek / 7.0
    g6 = np.tile(np.array([sin1, cos1, sin2, cos2, dow]), (N_STATIONS, 1))

    # Combine 40 features
    X = np.hstack([g1, g3, g4, g6])

    # Predict with pre-fitted model
    preds = MODEL.predict(X)
    preds = np.clip(preds, 0.0, None)

    return pd.Series(preds, index=SENSOR_IDS, name="pm25_forecast")
