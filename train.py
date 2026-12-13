"""Train the Nome dust model and reproduce every result and figure in the paper
('A Probabilistic, Physics-based Framework for Arctic Road Dust Forecasting',
Vielma, Zhao, Zhuang).

Usage:   python train.py
Outputs: models/dust_model.joblib and models/metadata.json (used by the app),
         results/results.json, results/validation_predictions.csv, results/figures/*.png
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_score, recall_score, f1_score, roc_curve,
                             precision_recall_curve)
import nome_dust_model as feat
from nome_dust_model import DustModel

warnings.filterwarnings("ignore")
SEED = 42
# deterministic=True, force_row_wise=True and a fixed thread count make LightGBM
# give identical models on any machine with the same LightGBM version.
EVENT = 50.0
SPLITS = {"train": ("2024-05-28", "2025-06-30 23:00"),
          "cal": ("2025-07-01", "2025-08-09 23:00"),
          "val": ("2025-08-10", "2025-11-30 23:00")}
CLF_PARAMS = dict(n_estimators=1000, learning_rate=0.01, max_depth=5, num_leaves=31,
                  min_child_samples=30, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                  reg_alpha=0.5, reg_lambda=1.0, class_weight="balanced", random_state=SEED, verbose=-1,
                  deterministic=True, force_row_wise=True, n_jobs=4)
QR_PARAMS = dict(n_estimators=3000, learning_rate=0.01, max_depth=3, num_leaves=8,
                 min_child_samples=60, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                 reg_alpha=1.5, reg_lambda=3.0, random_state=SEED, verbose=-1,
                 deterministic=True, force_row_wise=True, n_jobs=4)
QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
EVENT_WEIGHT = 3.0


# ----------------------------------------------------------------------------- models
def fit_classifier(Xtr, ytr, Xcal, ycal, cols=None, guided=True):
    """Calibrated event classifier. guided=True applies the physics monotone constraints."""
    cols = cols or list(Xtr.columns)
    params = dict(CLF_PARAMS)
    if guided:
        params["monotone_constraints"] = feat.monotone_vector(cols)
    m = lgb.LGBMClassifier(**params).fit(Xtr[cols], ytr)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    iso.fit(m.predict_proba(Xcal[cols])[:, 1], ycal)
    return m, iso, cols


def predict_clf(model, X):
    m, iso, cols = model
    raw = m.predict_proba(X[cols])[:, 1]
    return raw, iso.predict(raw)


def best_f1_threshold(y, p):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def fit_quantiles(Xtr, ytr, Xcal, ycal, log_target=True, event_weight=EVENT_WEIGHT):
    f = np.log1p if log_target else (lambda v: v)
    wtr = np.where(ytr >= EVENT, event_weight, 1.0)
    wcal = np.where(ycal >= EVENT, event_weight, 1.0)
    models = {}
    for k, a in QUANTILES.items():
        m = lgb.LGBMRegressor(objective="quantile", alpha=a, **QR_PARAMS)
        m.fit(Xtr, f(ytr), sample_weight=wtr, eval_set=[(Xcal, f(ycal))], eval_sample_weight=[wcal],
              eval_metric="quantile", callbacks=[lgb.early_stopping(30, verbose=False)])
        models[k] = m
    return models, log_target


def predict_quantiles(qm, X):
    models, log_target = qm
    inv = np.expm1 if log_target else (lambda v: v)
    q = {k: np.clip(inv(m.predict(X)), 0, None) for k, m in models.items()}
    q["p10"] = np.minimum(q["p10"], q["p50"])   # resolve quantile crossing
    q["p90"] = np.maximum(q["p90"], q["p50"])
    return q


def physics_factor(T, snow):
    """g(T) from Eq. (2) times the snow-cover flag."""
    T = np.asarray(T, float)
    g = np.where(T < -5, 0.0, np.where(T < 2, (T + 5) / 7.0, 1.0))
    return g * (1 - np.asarray(snow, int))


def surface_water_budget(wx):
    """Hourly surface water (mm, capped at 5) and snowpack water equivalent (mm) from weather.
    Rain and melt add water; evaporation scales with vapour-pressure deficit and wind above 0 C.
    Used only for the ice-bound override sensitivity test (paper Section 4.2.5)."""
    t = wx["temp"].fillna(0).values; rh = wx["rh"].fillna(80).values; w = wx["wind"].fillna(0).values
    pr = wx["precip"].fillna(0).values; sf = wx["snowfall"].fillna(0).values
    vpd = np.clip(0.6108 * np.exp(17.27 * t / (t + 237.3)) * (1 - rh / 100), 0, None)
    W = np.zeros(len(t)); S = np.zeros(len(t)); wv = sv = 0.0
    for i in range(len(t)):
        swe = sf[i] * 0.7
        rain = max(pr[i] - swe, 0.0) if t[i] > 0 else 0.0
        if t[i] <= 0:
            sv += max(pr[i], swe)
        melt = min(sv, 0.15 * max(t[i], 0.0)); sv -= melt
        et = 0.25 * vpd[i] * (1 + 0.3 * w[i]) if t[i] > 0 else 0.01
        wv = min(max(wv + rain + melt - et, 0.0), 5.0)
        W[i], S[i] = wv, sv
    return pd.Series(W, index=wx.index), pd.Series(S, index=wx.index)


def perturb(X, kind):
    """Physically signed perturbations used to test classifier consistency."""
    X = X.copy()
    lowrh = lambda: (X["rh"] < 50).astype(float)
    if kind == "wind+2":
        for c in ["wind", "wind_lag_1h", "wind_lag_3h", "wind_lag_6h", "wind_max_6h"]:
            X[c] = X[c] + 2
    elif kind == "rain":
        X["precip"] += 1; X["precip_6h"] += 2; X["precip_24h"] += 3
        for c in ["rained_last_3h", "rained_last_6h", "rained_last_12h"]:
            X[c] = 1.0
        for c in ["rh", "rh_lag_1h", "rh_mean_3h", "rh_mean_6h"]:
            X[c] = np.minimum(X[c] + 15, 100)
    elif kind == "rh+15":
        for c in ["rh", "rh_lag_1h", "rh_mean_3h", "rh_mean_6h"]:
            X[c] = np.minimum(X[c] + 15, 100)
    X["rh_below_50"] = lowrh(); X["rh_below_30"] = (X["rh"] < 30).astype(float)
    X["wind_x_low_rh"] = X["wind"] * X["rh_below_50"]; X["wind2_x_low_rh"] = X["wind"] ** 2 * X["rh_below_50"]
    X["wind_x_above_freezing"] = X["wind"] * (X["temp"] > 0)
    X["drying_potential"] = X["temp"] * (100 - X["rh"]) / 100
    return X


def consistency(model, X):
    """Share of hours where a physically signed perturbation moves P(event) the wrong way."""
    m, iso, cols = model
    p0 = m.predict_proba(X[cols])[:, 1]
    out = {}
    for kind, sign in [("wind+2", +1), ("rain", -1), ("rh+15", -1)]:
        p1 = m.predict_proba(perturb(X, kind)[cols])[:, 1]
        out[kind] = float(np.mean((p1 - p0) * sign < -1e-3))
    return out


# ----------------------------------------------------------------------------- metrics
def clf_metrics(y, prob, thr):
    pred = prob >= thr
    return dict(auc=roc_auc_score(y, prob), ap=average_precision_score(y, prob),
                f1=f1_score(y, pred), precision=precision_score(y, pred), recall=recall_score(y, pred),
                brier=brier_score_loss(y, prob))


def reg_metrics(obs, q):
    e = obs - q["p50"]
    out = dict(mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))))
    if "p10" in q:
        out["coverage"] = float(np.mean((obs >= q["p10"]) & (obs <= q["p90"])))
    return out


def block_bootstrap_idx(n, block, B, rng):
    """Moving-block bootstrap indices (Kunsch 1989)."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    return idx


# ----------------------------------------------------------------------------- main
def main(a):
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    pm = feat.load_pm(a.pm)
    wx = feat.load_weather(a.weather)
    F, p = feat.build_features(pm, wx)
    F = F.copy()
    obs = p.dropna()
    sets = {}
    for k, (s0, s1) in SPLITS.items():
        ix = obs.loc[s0:s1].index
        sets[k] = (F.loc[ix], obs.loc[ix].values, (obs.loc[ix].values >= EVENT).astype(int), ix)
    Xtr, ytr_c, ztr, _ = sets["train"]; Xcal, ycal_c, zcal, _ = sets["cal"]; Xv, yv, zv, iv = sets["val"]
    R = {"missing": dict(hours_in_record=int(len(p)), pm10_missing=int(p.isna().sum()),
                         pm10_missing_share=float(p.isna().mean()),
                         weather_missing_any=int(wx.reindex(p.index).isna().any(axis=1).sum()),
                         feature_rows_with_nan=int(F.loc[p.dropna().index].isna().any(axis=1).sum())),
         "data": {k: dict(hours=int(len(v[3])), events=int(v[2].sum()), event_rate=float(v[2].mean()))
                  for k, v in sets.items()},
         "n_features": int(F.shape[1]), "groups": {k: len(v) for k, v in feat.GROUPS.items()}}

    # ---- proposed two-stage model (physics-guided classifier)
    clf = fit_classifier(Xtr, ztr, Xcal, zcal)
    clf_u = fit_classifier(Xtr, ztr, Xcal, zcal, guided=False)          # unconstrained ablation
    _, pcal_u = predict_clf(clf_u, Xcal)
    thr_u = best_f1_threshold(zcal, pcal_u)
    _, pv_u = predict_clf(clf_u, Xv)
    _, pcal = predict_clf(clf, Xcal)
    thr = best_f1_threshold(zcal, pcal)
    raw_v, pv = predict_clf(clf, Xv)
    raw_tr, ptr = predict_clf(clf, Xtr)
    qm = fit_quantiles(Xtr, ytr_c, Xcal, ycal_c)
    qv = predict_quantiles(qm, Xv)
    qtr = predict_quantiles(qm, Xtr)
    Tv = F.loc[iv, "temp"].values; snow_v = F.loc[iv, "is_snow_covered"].values
    gv = physics_factor(Tv, snow_v)
    qv_phys = {k: v * gv for k, v in qv.items()}
    R["threshold"] = thr
    R["n_trees"] = {"classifier": CLF_PARAMS["n_estimators"],
                    **{k: int(m.best_iteration_) for k, m in qm[0].items()}}
    R["classifier"] = {"train": clf_metrics(ztr, ptr, thr), "val": clf_metrics(zv, pv, thr),
                       "val_unconstrained": clf_metrics(zv, pv_u, thr_u)}
    R["threshold_unconstrained"] = thr_u
    R["consistency"] = {"guided": consistency(clf, Xv), "unconstrained": consistency(clf_u, Xv),
                        "n_hours": int(len(Xv))}
    R["calibration"] = {"brier_uncalibrated": float(brier_score_loss(zv, raw_v)),
                        "brier_calibrated": float(brier_score_loss(zv, pv)),
                        "n_distinct_calibrated_probs": int(len(np.unique(pv)))}
    mdir = Path(a.models); mdir.mkdir(parents=True, exist_ok=True)
    DustModel(clf[0], clf[1], qm[0], thr, clf[2],
              {"val_auc": float(roc_auc_score(zv, pv)), "val_mae": float(np.mean(np.abs(yv - qv["p50"])))}
              ).save(mdir / "dust_model.joblib")
    R["regressor"] = {"train": reg_metrics(ytr_c, qtr), "val": reg_metrics(yv, qv),
                      "val_physics": reg_metrics(yv, qv_phys)}
    R["coverage_by_regime"] = {
        "event": dict(n=int(zv.sum()), cov=float(np.mean(((yv >= qv["p10"]) & (yv <= qv["p90"]))[zv == 1]))),
        "nonevent": dict(n=int((1 - zv).sum()), cov=float(np.mean(((yv >= qv["p10"]) & (yv <= qv["p90"]))[zv == 0])))}

    # ---- baselines
    pers = F.loc[iv, "pm10_lag_1h"].values
    ok = ~np.isnan(pers)
    R["persistence_missing_lag"] = int((~ok).sum())
    pers_f = np.where(ok, pers, np.nanmedian(ytr_c))           # fall back to train median if t-1 missing
    pers_prob = (pers_f >= EVENT).astype(float)
    ss = fit_quantiles(Xtr, ytr_c, Xcal, ycal_c, log_target=False, event_weight=1.0)
    ss_v, ss_cal = predict_quantiles(ss, Xv), predict_quantiles(ss, Xcal)
    sig = lambda x: 1 / (1 + np.exp(-(x - EVENT) / 30))
    ss_thr = best_f1_threshold(zcal, sig(ss_cal["p50"]))
    table = {
        "Persistence": {**clf_metrics(zv, pers_prob, 0.5), **reg_metrics(yv, {"p50": pers_f})},
        "Single-stage LGBM": {**clf_metrics(zv, sig(ss_v["p50"]), ss_thr), **reg_metrics(yv, ss_v)},
        "Two-stage (unconstrained)": {**clf_metrics(zv, pv_u, thr_u), **reg_metrics(yv, qv)},
        "Proposed (physics-guided two-stage)": {**clf_metrics(zv, pv, thr), **reg_metrics(yv, qv)},
        "Proposed + freeze override": {**clf_metrics(zv, pv, thr), **reg_metrics(yv, qv_phys)},
    }
    table["Persistence"].pop("coverage", None)
    R["table4"] = table
    R["single_stage_threshold"] = ss_thr

    # ---- moving-block bootstrap (48 h blocks), CIs and paired tests
    rng = np.random.default_rng(SEED)
    B, BLOCK = 1000, 48
    IDX = block_bootstrap_idx(len(yv), BLOCK, B, rng)
    stats = {k: [] for k in ["auc", "f1", "precision", "recall", "brier", "mae", "rmse", "coverage"]}
    d_brier, d_auc = [], []
    d_g = {"auc": [], "f1": [], "brier": []}
    ssp = sig(ss_v["p50"])
    for ix in IDX:
        z, y, pp = zv[ix], yv[ix], pv[ix]
        if z.min() == z.max():
            continue
        pr = pp >= thr
        stats["auc"].append(roc_auc_score(z, pp)); stats["f1"].append(f1_score(z, pr))
        stats["precision"].append(precision_score(z, pr, zero_division=0)); stats["recall"].append(recall_score(z, pr))
        stats["brier"].append(np.mean((pp - z) ** 2))
        e = y - qv["p50"][ix]
        stats["mae"].append(np.mean(np.abs(e))); stats["rmse"].append(np.sqrt(np.mean(e ** 2)))
        stats["coverage"].append(np.mean((y >= qv["p10"][ix]) & (y <= qv["p90"][ix])))
        pu = pv_u[ix]
        d_g["auc"].append(roc_auc_score(z, pp) - roc_auc_score(z, pu))
        d_g["f1"].append(f1_score(z, pr) - f1_score(z, pu >= thr_u))
        d_g["brier"].append(np.mean((pu - z) ** 2) - np.mean((pp - z) ** 2))
        d_brier.append(np.mean((ssp[ix] - z) ** 2) - np.mean((pp - z) ** 2))
        d_auc.append(roc_auc_score(z, pp) - roc_auc_score(z, pers_prob[ix]))
    R["bootstrap"] = {"B": len(stats["auc"]), "block_hours": BLOCK,
                      "ci95": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()},
                      "brier_gain_vs_single_stage": dict(mean=float(np.mean(d_brier)),
                                                         ci95=[float(np.percentile(d_brier, 2.5)), float(np.percentile(d_brier, 97.5))],
                                                         share_le_0=float(np.mean(np.array(d_brier) <= 0))),
                      "auc_gain_vs_persistence": dict(mean=float(np.mean(d_auc)),
                                                      ci95=[float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
                                                      share_le_0=float(np.mean(np.array(d_auc) <= 0))),
                      "guided_minus_unconstrained": {k: dict(mean=float(np.mean(v)),
                                                             ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                                                             share_le_0=float(np.mean(np.array(v) <= 0)))
                                                     for k, v in d_g.items()}}

    # ---- physics suppression by temperature regime (Open-Meteo T, as used by the override)
    regime = np.where(snow_v == 1, "snow_flag", np.where(Tv < -5, "hard_freeze", np.where(Tv < 2, "transition", "thawed")))
    raw_alarm, phys_alarm = qv["p50"] >= EVENT, qv_phys["p50"] >= EVENT
    rows = {}
    for r in ["hard_freeze", "transition", "snow_flag", "thawed"]:
        mk = regime == r
        rows[r] = dict(hours=int(mk.sum()), events=int(zv[mk].sum()),
                       pm10_median=float(np.median(yv[mk])) if mk.any() else None,
                       pm10_max=float(np.max(yv[mk])) if mk.any() else None,
                       share_below_20=float(np.mean(yv[mk] < 20)) if mk.any() else None,
                       false_alarms_removed=int((mk & raw_alarm & ~phys_alarm & (zv == 0)).sum()),
                       events_suppressed=int((mk & raw_alarm & ~phys_alarm & (zv == 1)).sum()),
                       mae_raw=float(np.mean(np.abs(yv[mk] - qv["p50"][mk]))) if mk.any() else None,
                       mae_physics=float(np.mean(np.abs(yv[mk] - qv_phys["p50"][mk]))) if mk.any() else None)
    R["physics_by_regime"] = rows
    R["physics_totals"] = dict(false_alarms_removed=sum(v["false_alarms_removed"] for v in rows.values()),
                               events_suppressed=sum(v["events_suppressed"] for v in rows.values()))
    Wser, Sser = surface_water_budget(wx.reindex(F.index))
    ice = ((Tv < 0) & ((Wser.reindex(iv).values > 0.5) | (Sser.reindex(iv).values > 1.0)))
    def override_stats(mask):
        q50 = np.where(mask, 0.0, qv["p50"])
        return dict(hours=int(mask.sum()), events_in_mask=int(zv[mask].sum()),
                    events_suppressed=int((mask & raw_alarm & (zv == 1)).sum()),
                    false_alarms_removed=int((mask & raw_alarm & (zv == 0)).sum()),
                    mae=float(np.mean(np.abs(yv - q50))))
    R["override_variants"] = {"air_T_below_m5": override_stats(Tv < -5), "ice_bound": override_stats(ice)}
    at = pm["AT"].reindex(iv).values
    cold_ev = (at < -5) & (zv == 1)
    pm25 = pm["PM25"].reindex(iv).values if "PM25" in pm else np.full(len(iv), np.nan)
    ratio = pm25[cold_ev] / yv[cold_ev]
    R["cold_events_monitor"] = dict(hours=int(cold_ev.sum()), max=float(yv[cold_ev].max()),
                                    pm25_pm10_median=float(np.nanmedian(ratio)),
                                    warm_pm25_pm10_median=float(np.nanmedian(pm25[(at >= 2) & (zv == 1)] / yv[(at >= 2) & (zv == 1)])))
    R["temperature_share_val"] = dict(below_0=float(np.mean(Tv < 0)), below_m5=float(np.mean(Tv < -5)),
                                      below_2=float(np.mean(Tv < 2)), snow_flag=float(np.mean(snow_v == 1)),
                                      monitor_AT_minus_openmeteo_mean=float(np.nanmean(pm["AT"].reindex(iv).values - Tv)))

    # ---- monthly MAE (proposed, physics) and event rates
    mon = pd.Series(iv.month, index=iv)
    R["monthly"] = {int(m_): dict(hours=int((mon == m_).sum()), event_rate=float(zv[mon.values == m_].mean()),
                                  mae_no_physics=float(np.mean(np.abs(yv - qv["p50"])[mon.values == m_])),
                                  mae_physics=float(np.mean(np.abs(yv - qv_phys["p50"])[mon.values == m_])))
                    for m_ in sorted(mon.unique())}

    # ---- feature importance (gain share, %)
    gain = clf[0].booster_.feature_importance("gain"); gain = 100 * gain / gain.sum()
    imp = pd.Series(gain, index=clf[2]).sort_values(ascending=False)
    R["importance_top15"] = {k: float(v) for k, v in imp.head(15).items()}
    R["importance_by_group"] = {g: float(imp[c].sum()) for g, c in feat.GROUPS.items()}

    # ---- feature-group ablation (classifier AUC, p50 MAE without physics)
    abl = {}
    for g, cols in feat.GROUPS.items():
        keep = [c for c in F.columns if c not in cols]
        mdl = fit_classifier(Xtr, ztr, Xcal, zcal, keep)
        qa = predict_quantiles(fit_quantiles(Xtr[keep], ytr_c, Xcal[keep], ycal_c), Xv[keep])
        abl[f"without_{g}"] = dict(auc=float(roc_auc_score(zv, predict_clf(mdl, Xv)[1])), mae=reg_metrics(yv, qa)["mae"])
    only = feat.GROUPS["pm10"]
    mdl = fit_classifier(Xtr, ztr, Xcal, zcal, only)
    qa = predict_quantiles(fit_quantiles(Xtr[only], ytr_c, Xcal[only], ycal_c), Xv[only])
    abl["pm10_only"] = dict(auc=float(roc_auc_score(zv, predict_clf(mdl, Xv)[1])), mae=reg_metrics(yv, qa)["mae"])
    R["ablation"] = abl

    # ---- lead-time evaluation of the proposed model (no freeze override): issue at t (feature
    # row t+1 holds PM10 lags as of t). For lead h, weather/temporal features at t+h (reanalysis
    # used as a perfect weather forecast), PM10 features frozen at their values in row t+1.
    pm_cols = feat.GROUPS["pm10"]
    grid = F.index
    pos = pd.Series(np.arange(len(grid)), index=grid)
    val_pos = pos.loc[iv].values
    H = 72
    errs = {h: [] for h in range(1, H + 1)}
    lead_clf = {}
    pobs = p.values
    issue = val_pos - 1                       # issue time t; target t+h -> row t+h
    issue = issue[issue + H < len(grid)]
    Fv = F.values; colpos = [F.columns.get_loc(c) for c in pm_cols]
    for h in range(1, H + 1):
        rows_t = issue + h
        Xh = Fv[rows_t].copy()
        Xh[:, colpos] = Fv[issue + 1][:, colpos]
        y_h = pobs[rows_t]
        keep = ~np.isnan(y_h)
        Xh_df = pd.DataFrame(Xh[keep], columns=F.columns)
        qh = predict_quantiles(qm, Xh_df)
        yk = y_h[keep]
        errs[h] = np.abs(yk - qh["p50"])
        if h in (1, 6, 12, 24, 48, 72):
            zk = (yk >= EVENT).astype(int)
            _, ph_ = predict_clf(clf, Xh_df)
            lead_clf[h] = dict(n=int(keep.sum()), event_rate=float(zk.mean()), **clf_metrics(zk, ph_, thr),
                               coverage=float(np.mean((yk >= qh["p10"]) & (yk <= qh["p90"]))),
                               mae=float(np.mean(errs[h])))
    R["lead_time"] = {"n_issue_times": int(len(issue)),
                      "mae": {h: float(np.mean(e)) for h, e in errs.items()},
                      "median_ae": {h: float(np.median(e)) for h, e in errs.items()},
                      "selected": lead_clf}

    # ---- save predictions and results
    pred = pd.DataFrame({"pm10_obs": yv, "event": zv, "prob_raw": raw_v, "prob": pv,
                         "p10": qv["p10"], "p50": qv["p50"], "p90": qv["p90"],
                         "p10_phys": qv_phys["p10"], "p50_phys": qv_phys["p50"], "p90_phys": qv_phys["p90"],
                         "temp_openmeteo": Tv, "snow_flag": snow_v, "monitor_AT": pm["AT"].reindex(iv).values,
                         "persistence": pers_f, "single_stage_p50": ss_v["p50"]}, index=iv)
    pred.index.name = "time_akst"
    pred.to_csv(out / "validation_predictions.csv")
    json.dump(R, open(out / "results.json", "w"), indent=2, default=float)
    imp.to_csv(out / "importance.csv")
    import figures
    figures.make_all(out, F, obs, pred, R, thr)
    json.dump({"trained_at": pd.Timestamp.now(tz="UTC").isoformat(), "data_file": Path(a.pm).name,
               "weather_file": Path(a.weather).name, "splits": SPLITS, "n_features": R["n_features"],
               "threshold": thr, "physics_override_default": feat.APPLY_PHYSICS_OVERRIDE,
               "validation": {"classifier": R["classifier"]["val"], "regressor": R["regressor"]["val"]}},
              open(mdir / "metadata.json", "w"), indent=2, default=float)
    print(json.dumps({k: R[k] for k in ["threshold", "table4"]}, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pm", default="Nome-Hourly-Data.csv")
    ap.add_argument("--weather", default="weather_openmeteo_archive.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", default="models")
    main(ap.parse_args())
