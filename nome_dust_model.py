"""Nome dust model: features, physics-guided two-stage model and physics switch.

Used by both train.py (training and paper evaluation) and nome_dust_integrated.py
(live forecasts), so the app and the paper always use the same model.

103 features in six groups (paper Section 3.2.2). Weather comes from Open-Meteo;
PM10 history comes from the ADEC monitor. Every PM10 feature uses only hours up to
t-1, so the feature row for hour t never sees PM10 at t.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Physics post-processing (paper Eq. 2 plus the snow-cover flag). Off by default:
# on the 2025 validation period it suppressed 154 observed dust-event hours and
# removed only 46 false alarms (paper Table 11). Set to True to reproduce that rule.
APPLY_PHYSICS_OVERRIDE = False

# Physics guidance for the event classifier (paper Section 3.3.2): LightGBM monotone
# constraints. +1 = event probability may not decrease as the feature increases
# (wind forcing, dryness); -1 = may not increase (moisture, rain, snow).
# Features not listed are unconstrained.
MONOTONE = {
    **{c: 1 for c in ["wind", "wind_lag_1h", "wind_lag_3h", "wind_lag_6h", "wind_max_6h",
                      "wind_x_low_rh", "wind2_x_low_rh", "wind_x_dry_24h", "wind_x_above_freezing",
                      "drying_potential", "rh_below_50", "rh_below_30"]},
    **{c: -1 for c in ["rh", "rh_lag_1h", "rh_lag_3h", "rh_lag_6h", "rh_lag_12h", "rh_lag_24h",
                       "rh_mean_3h", "rh_mean_6h", "rh_mean_12h", "rh_mean_24h",
                       "precip", "precip_6h", "precip_24h", "rained_last_3h", "rained_last_6h",
                       "rained_last_12h", "is_snow_covered", "snowfall_24h", "snowfall_72h",
                       "subzero_precip_72h"]},
}


def monotone_vector(cols):
    return [MONOTONE.get(c, 0) for c in cols]

# ADEC/AQS hourly data are stored in local standard time with no daylight saving.
# Cross-correlating monitor AT with Open-Meteo temperature puts the offset at UTC-9 (AKST).
MONITOR_UTC_OFFSET_H = -9

PM10_EVENT = 50.0


def load_pm(path):
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"], format="mixed")
    d = d.set_index("date").sort_index()
    for c in ["AT", "RH", "PM10", "PM25"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[["AT", "RH", "PM10", "PM25"]]


OPEN_METEO_HOURLY = ("temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,snowfall,"
                     "wind_speed_10m,wind_direction_10m,surface_pressure")


def weather_from_openmeteo(hourly):
    """Open-Meteo 'hourly' block requested with timezone=GMT -> DataFrame indexed in AKST."""
    w = pd.DataFrame(hourly)
    w["time"] = pd.to_datetime(w["time"]) + pd.Timedelta(hours=MONITOR_UTC_OFFSET_H)
    w = w.set_index("time").sort_index()
    return w.rename(columns={
        "temperature_2m": "temp", "relative_humidity_2m": "rh", "dew_point_2m": "dewpoint",
        "precipitation": "precip", "snowfall": "snowfall", "wind_speed_10m": "wind",
        "wind_direction_10m": "wind_dir", "surface_pressure": "pressure"})


def load_weather(path):
    return weather_from_openmeteo(json.load(open(path))["hourly"])


GROUPS = {}


def rolling_std(x, window):
    """Trailing sample standard deviation (ddof=1), NaN when fewer than 2 values.

    Same definition as pandas' rolling(window, min_periods=1).std(), but computed
    with a two-pass NumPy formula so the result does not depend on the pandas
    version (pandas' online algorithm differs in the last digits between releases).
    """
    v = np.asarray(x, dtype=float)
    pad = np.concatenate([np.full(window - 1, np.nan), v])
    w = np.lib.stride_tricks.sliding_window_view(pad, window)
    n = np.sum(~np.isnan(w), axis=1)
    out = np.full(len(v), np.nan)
    ok = n >= 2
    if ok.any():
        ww = w[ok]
        mean = np.nansum(ww, axis=1) / n[ok]
        dev = np.where(np.isnan(ww), 0.0, ww - mean[:, None])
        out[ok] = np.sqrt(np.sum(dev * dev, axis=1) / (n[ok] - 1))
    return pd.Series(out, index=getattr(x, "index", None))


def _add(F, group, name, values):
    F[name] = values
    GROUPS.setdefault(group, []).append(name)


def build_features(pm, wx):
    """Return (features DataFrame on a regular hourly grid, observed PM10 Series)."""
    GROUPS.clear()
    idx = pd.date_range(wx.index.min(), wx.index.max(), freq="h")
    w = wx.reindex(idx)
    p = pm["PM10"].reindex(idx)
    F = {}  # column name -> values; assembled into one DataFrame at the end

    # --- Temporal (10)
    h, m = idx.hour, idx.month
    for n, v in [("hour", h), ("month", m), ("day_of_week", idx.dayofweek),
                 ("hour_sin", np.sin(2 * np.pi * h / 24)), ("hour_cos", np.cos(2 * np.pi * h / 24)),
                 ("month_sin", np.sin(2 * np.pi * m / 12)), ("month_cos", np.cos(2 * np.pi * m / 12)),
                 ("is_dust_season", m.isin(range(5, 11)).astype(int)),
                 ("is_winter", (~m.isin(range(5, 11))).astype(int)),
                 ("is_daytime", ((h >= 8) & (h <= 20)).astype(int))]:
        _add(F, "temporal", n, v)

    # --- Temperature and surface state (18)
    T = w["temp"]
    _add(F, "temperature", "temp", T)
    for L in [1, 6, 24]:
        _add(F, "temperature", f"temp_lag_{L}h", T.shift(L))
    _add(F, "temperature", "is_hard_freeze", (T < -5).astype(int))
    _add(F, "temperature", "is_marginal_thaw", ((T >= 0) & (T <= 5)).astype(int))
    _add(F, "temperature", "is_warm", (T > 10).astype(int))
    for win in [3, 6, 12]:
        r = T.rolling(win, min_periods=1)
        _add(F, "temperature", f"temp_mean_{win}h", r.mean())
        _add(F, "temperature", f"temp_max_{win}h", r.max())
        _add(F, "temperature", f"temp_std_{win}h", rolling_std(T, win))
    _add(F, "temperature", "temp_trend_6h", T - T.shift(6))
    _add(F, "temperature", "temp_anomaly", T - T.rolling(24 * 7, min_periods=24).mean())

    # --- Humidity and moisture (14)
    RH = w["rh"]
    _add(F, "humidity", "rh", RH)
    for L in [1, 3, 6, 12, 24]:
        _add(F, "humidity", f"rh_lag_{L}h", RH.shift(L))
    _add(F, "humidity", "rh_below_50", (RH < 50).astype(int))
    _add(F, "humidity", "rh_below_30", (RH < 30).astype(int))
    _add(F, "humidity", "rh_change_6h", RH - RH.shift(6))
    _add(F, "humidity", "rh_change_24h", RH - RH.shift(24))
    for win in [3, 6, 12, 24]:
        _add(F, "humidity", f"rh_mean_{win}h", RH.rolling(win, min_periods=1).mean())

    # --- Wind and precipitation (15)
    W, D, P = w["wind"], w["wind_dir"], w["precip"]
    _add(F, "wind_precip", "wind", W)
    for L in [1, 3, 6]:
        _add(F, "wind_precip", f"wind_lag_{L}h", W.shift(L))
    _add(F, "wind_precip", "wind_dir_sin", np.sin(np.deg2rad(D)))
    _add(F, "wind_precip", "wind_dir_cos", np.cos(np.deg2rad(D)))
    _add(F, "wind_precip", "wind_u", -W * np.sin(np.deg2rad(D)))
    _add(F, "wind_precip", "wind_v", -W * np.cos(np.deg2rad(D)))
    _add(F, "wind_precip", "wind_max_6h", W.rolling(6, min_periods=1).max())
    _add(F, "wind_precip", "precip", P)
    _add(F, "wind_precip", "precip_6h", P.rolling(6, min_periods=1).sum())
    _add(F, "wind_precip", "precip_24h", P.rolling(24, min_periods=1).sum())
    for L in [3, 6, 12]:
        _add(F, "wind_precip", f"rained_last_{L}h", (P.rolling(L, min_periods=1).sum() > 0.1).astype(int))

    # --- PM10 persistence (28); all strictly before t
    p1 = p.shift(1)
    for L in [1, 3, 6, 12, 24, 48, 72]:
        _add(F, "pm10", f"pm10_lag_{L}h", p.shift(L))
    for win in [3, 6, 12, 24]:
        r = p1.rolling(win, min_periods=1)
        _add(F, "pm10", f"pm10_mean_{win}h", r.mean())
        _add(F, "pm10", f"pm10_max_{win}h", r.max())
        _add(F, "pm10", f"pm10_std_{win}h", rolling_std(p1, win))
    _add(F, "pm10", "pm10_mean_7d", p1.rolling(168, min_periods=24).mean())
    _add(F, "pm10", "pm10_max_7d", p1.rolling(168, min_periods=24).max())
    ev = (p1 >= PM10_EVENT).astype(float).where(p1.notna())
    run = ev.fillna(0)
    streak = run.groupby((run != run.shift()).cumsum()).cumsum() * run
    _add(F, "pm10", "event_streak", streak)
    last_ev = pd.Series(np.where(run == 1, np.arange(len(run)), np.nan), index=idx).ffill()
    _add(F, "pm10", "hours_since_event", np.arange(len(run)) - last_ev)
    _add(F, "pm10", "events_last_24h", ev.rolling(24, min_periods=1).sum())
    for L in [1, 3, 6, 24]:
        _add(F, "pm10", f"log_pm10_lag_{L}h", np.log1p(p.shift(L)))

    # --- Arctic-specific proxies (18)
    subzero_precip = P.where(T < 0, 0.0)
    sz72 = subzero_precip.rolling(72, min_periods=1).sum()
    warm72 = (T > 2).astype(int).rolling(72, min_periods=1).sum()
    snow_flag = ((sz72 > 1.0) & (warm72 < 24)).astype(int)
    _add(F, "arctic", "is_snow_covered", snow_flag)
    _add(F, "arctic", "snowfall_24h", w["snowfall"].rolling(24, min_periods=1).sum())
    _add(F, "arctic", "snowfall_72h", w["snowfall"].rolling(72, min_periods=1).sum())
    _add(F, "arctic", "subzero_precip_72h", sz72)
    _add(F, "arctic", "hours_above_2c_72h", warm72)
    Pr = w["pressure"]
    _add(F, "arctic", "pressure", Pr)
    _add(F, "arctic", "pressure_change_3h", Pr - Pr.shift(3))
    _add(F, "arctic", "pressure_change_6h", Pr - Pr.shift(6))
    _add(F, "arctic", "pressure_drop_flag", ((Pr - Pr.shift(3)) < -1.5).astype(int))
    low_rh = (RH < 50).astype(int)
    _add(F, "arctic", "wind_x_low_rh", W * low_rh)
    _add(F, "arctic", "wind2_x_low_rh", W ** 2 * low_rh)
    _add(F, "arctic", "wind_x_dust_season", W * F["is_dust_season"])
    _add(F, "arctic", "wind_x_dry_24h", W * (F["precip_24h"] < 0.1).astype(int))
    _add(F, "arctic", "wind_x_above_freezing", W * (T > 0).astype(int))
    sign = np.sign(T).replace(0, 1)
    _add(F, "arctic", "freeze_thaw_crossings_72h", (sign != sign.shift()).astype(int).rolling(72, min_periods=1).sum())
    _add(F, "arctic", "degree_hours_above_0_24h", T.clip(lower=0).rolling(24, min_periods=1).sum())
    snow_hr = pd.Series(np.where(w["snowfall"] > 0, np.arange(len(idx)), np.nan), index=idx).ffill()
    _add(F, "arctic", "hours_since_snowfall", (np.arange(len(idx)) - snow_hr).clip(upper=24 * 30))
    _add(F, "arctic", "drying_potential", T * (100 - RH) / 100)

    F = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in F.items()}, index=idx)
    # Round away last-digit floating-point differences between NumPy/pandas builds
    # (e.g. log1p, sin/cos), so every machine builds identical features.
    F = F.round(9)
    n = sum(len(v) for v in GROUPS.values())
    assert n == 103 and F.shape[1] == 103, (n, F.shape)
    return F, p


def physics_factor(T, snow):
    """g(T) from paper Eq. (2) times the snow-cover flag (1 = keep, 0 = suppress)."""
    T = np.asarray(T, float)
    g = np.where(T < -5, 0.0, np.where(T < 2, (T + 5) / 7.0, 1.0))
    return g * (1 - np.asarray(snow, int))


class DustModel:
    """Calibrated event classifier plus p10/p50/p90 quantile regressors."""

    def __init__(self, classifier, isotonic, quantile_models, threshold, feature_names, metrics=None):
        self.classifier = classifier
        self.isotonic = isotonic
        self.quantile_models = quantile_models
        self.threshold = threshold
        self.feature_names = list(feature_names)
        self.metrics = metrics or {}

    def predict(self, X):
        X = X[self.feature_names]
        prob = self.isotonic.predict(self.classifier.predict_proba(X)[:, 1])
        q = {k: np.clip(np.expm1(m.predict(X)), 0, None) for k, m in self.quantile_models.items()}
        q["p10"] = np.minimum(q["p10"], q["p50"])
        q["p90"] = np.maximum(q["p90"], q["p50"])
        return prob, q

    def save(self, path):
        joblib.dump(self.__dict__, path)

    @classmethod
    def load(cls, path):
        d = joblib.load(path)
        return cls(d["classifier"], d["isotonic"], d["quantile_models"], d["threshold"], d["feature_names"], d["metrics"])


def forecast_features(wx, pm10_history, issue_time, hours):
    """Feature rows for issue_time+1 ... issue_time+hours.

    Weather features come from the forecast at each target hour. PM10 features are
    frozen at issue time (the lead-time protocol of paper Section 5.1.4), because
    future PM10 is unknown.
    """
    issue_time = pd.Timestamp(issue_time).floor("h")
    pm = pd.DataFrame({"PM10": pm10_history.astype(float)})
    F, _ = build_features(pm, wx)
    targets = pd.date_range(issue_time + pd.Timedelta(hours=1), periods=hours, freq="h")
    targets = targets[targets <= F.index.max()]
    X = F.loc[targets].copy()
    anchor = issue_time + pd.Timedelta(hours=1)
    pm_cols = GROUPS["pm10"]
    X[pm_cols] = F.loc[anchor, pm_cols].values
    return X
