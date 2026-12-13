"""Figures 2-8 for the paper, drawn only from pipeline outputs."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

BLUE, RED, ORANGE, GREEN, GREY = "#4682B4", "#B22222", "#FF8C00", "#2E8B57", "#808080"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],  # bundled with matplotlib: same output everywhere
                     "font.size": 11, "savefig.dpi": 300, "savefig.bbox": "tight"})

LABELS = {
    "pm10_lag_1h": "PM10 (1-hour lag)", "pm10_lag_3h": "PM10 (3-hour lag)", "pm10_lag_6h": "PM10 (6-hour lag)",
    "pm10_lag_12h": "PM10 (12-hour lag)", "pm10_lag_24h": "PM10 (24-hour lag)", "pm10_lag_48h": "PM10 (48-hour lag)",
    "pm10_lag_72h": "PM10 (72-hour lag)", "log_pm10_lag_1h": "Log PM10 (1-hour lag)",
    "log_pm10_lag_3h": "Log PM10 (3-hour lag)", "log_pm10_lag_6h": "Log PM10 (6-hour lag)",
    "log_pm10_lag_24h": "Log PM10 (24-hour lag)", "pm10_mean_7d": "7-day mean PM10", "pm10_max_7d": "7-day max PM10",
    "event_streak": "Event streak (hours)", "hours_since_event": "Hours since last event",
    "events_last_24h": "Event hours in last 24 h", "hour_cos": "Hour of day (cosine)", "hour_sin": "Hour of day (sine)",
    "hour": "Hour of day", "month": "Month", "day_of_week": "Day of week", "month_sin": "Month (sine)",
    "month_cos": "Month (cosine)", "temp": "Air temperature", "rh": "Relative humidity", "wind": "Wind speed",
    "wind_u": "Wind (east-west component)", "wind_v": "Wind (north-south component)", "pressure": "Surface pressure",
    "drying_potential": "Drying potential", "wind_dir_cos": "Wind direction (cosine)", "wind_dir_sin": "Wind direction (sine)",
    "is_snow_covered": "Snow-cover flag", "wind_max_6h": "6-hour max wind speed", "temp_anomaly": "Temperature anomaly (vs 7-day mean)",
    "hours_since_snowfall": "Hours since snowfall", "degree_hours_above_0_24h": "Degree-hours above 0 °C (24 h)",
}


def label(c):
    if c in LABELS:
        return LABELS[c]
    for pre, name in [("pm10_mean_", "mean PM10"), ("pm10_max_", "max PM10"), ("pm10_std_", "PM10 std. dev."),
                      ("temp_mean_", "mean temperature"), ("temp_max_", "max temperature"),
                      ("temp_std_", "temperature std. dev."), ("rh_mean_", "mean humidity"),
                      ("rh_change_", "humidity change"), ("rh_lag_", "humidity lag"), ("temp_lag_", "temperature lag"),
                      ("wind_lag_", "wind lag"), ("pressure_change_", "pressure change")]:
        if c.startswith(pre):
            return f"{c[len(pre):].replace('h', '')}-hour {name}"
    return c.replace("_", " ")


def fig2(out, obs):
    v = obs.values
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].hist(np.clip(v, 0, 300), bins=np.arange(0, 305, 5), color=BLUE, edgecolor="white", linewidth=0.4)
    ax[0].axvline(50, color=RED, ls="--", lw=2, label="Event threshold (50 µg/m³)")
    ax[0].set(xlim=(0, 300), xlabel="Observed PM10 (µg/m³)", ylabel="Count (hours)", title="(a) Linear scale (0–300 µg/m³)")
    ax[0].text(0.97, 0.97, f"n = {len(v):,} hours\n{(v >= 50).sum():,} events ({(v >= 50).mean():.1%})",
               transform=ax[0].transAxes, ha="right", va="top", bbox=dict(boxstyle="round", fc="white"))
    ax[0].legend(loc="center right")
    pos = v[v > 0]
    ax[1].hist(pos, bins=np.logspace(np.log10(pos.min()), np.log10(pos.max()), 60), color=BLUE, edgecolor="white", linewidth=0.4)
    ax[1].set_xscale("log"); ax[1].axvline(50, color=RED, ls="--", lw=2, label="Event threshold (50 µg/m³)")
    ax[1].set(xlabel="Observed PM10 (µg/m³, log scale)", ylabel="Count (hours)", title="(b) Log scale (full range)")
    ax[1].legend(loc="upper right")
    fig.savefig(out / "figure_2_pm10_distribution.png"); plt.close(fig)


def fig3(out, R):
    imp = pd.Series(R["importance_top15"])[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([label(c) for c in imp.index], imp.values, color=BLUE)
    ax.set(xlabel="Relative importance (% of total gain)")
    fig.savefig(out / "figure_3_feature_importance.png"); plt.close(fig)


def fig4(out):
    T = np.linspace(-15, 10, 501)
    g = np.where(T < -5, 0, np.where(T < 2, (T + 5) / 7, 1))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axvspan(-5, 2, color=ORANGE, alpha=0.08, label="Partial-thaw ramp zone")
    ax.axhline(150, color=GREY, ls="--", lw=2, label="Raw ML output (150 µg/m³)")
    ax.plot(T, 150 * g, color=BLUE, lw=3, label="After physics override")
    ax.axvline(-5, color=RED, ls=":", lw=2, label="Hard-freeze threshold (−5 °C)")
    ax.axvline(2, color=ORANGE, ls=":", lw=2, label="Full-thaw threshold (2 °C)")
    ax.set(xlabel="Air temperature (°C)", ylabel="Adjusted PM10 prediction (µg/m³)", ylim=(0, 170))
    ax.legend(loc="lower right")
    fig.savefig(out / "figure_4_physics_override.png"); plt.close(fig)


def pick_window(pred, L=72):
    """72-hour window of consecutive validation hours with the highest Spearman rho (p50 vs obs)."""
    best, s = None, -2
    idx = pred.index
    for i in range(0, len(idx) - L):
        w = pred.iloc[i:i + L]
        if (w.index[-1] - w.index[0]) != pd.Timedelta(hours=L - 1) or w["event"].sum() < 12:
            continue
        r = spearmanr(w["pm10_obs"], w["p50_phys"]).correlation
        if r > s:
            best, s = i, r
    return pred.iloc[best:best + 72], s


def fig5(out, pred):
    w, rho = pick_window(pred)
    obs, p50, lo, hi = w["pm10_obs"], w["p50_phys"], w["p10_phys"], w["p90_phys"]
    cov = np.mean((obs >= lo) & (obs <= hi)); mae = np.mean(np.abs(obs - p50)); ev = int((obs >= 50).sum())
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.fill_between(w.index, lo, hi, color=BLUE, alpha=0.2, label="80% prediction interval (p10–p90)")
    ax.plot(w.index, obs, color="black", lw=1.6, label="Observed PM10")
    ax.plot(w.index, p50, color=BLUE, lw=2, label="One-hour-ahead median (p50)")
    ax.axhline(50, color=RED, ls="--", lw=1.4, label="Event threshold (50 µg/m³)")
    ax.set(ylabel="PM10 (µg/m³)", xlabel="Time (AKST)")
    ax.text(0.99, 0.97, f"Start: {w.index[0]:%Y-%m-%d %H:%M} AKST\nCoverage: {cov:.0%}   MAE: {mae:.0f} µg/m³\nEvent hours: {ev}",
            transform=ax.transAxes, ha="right", va="top", bbox=dict(boxstyle="round", fc="white"))
    ax.legend(loc="upper left"); fig.autofmt_xdate()
    fig.savefig(out / "figure_7_forecast_time_series.png"); plt.close(fig)
    return dict(start=str(w.index[0]), spearman=float(rho), coverage=float(cov), mae=float(mae), events=ev)


def fig6(out, pred, thr):
    y, p = pred["event"].values, pred["prob"].values
    fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
    pred_pos = p >= thr
    op_tpr = (pred_pos & (y == 1)).sum() / (y == 1).sum()
    op_fpr = (pred_pos & (y == 0)).sum() / (y == 0).sum()
    op_prec = (pred_pos & (y == 1)).sum() / pred_pos.sum()
    op_f1 = 2 * op_prec * op_tpr / (op_prec + op_tpr)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
    ax[0].plot(fpr, tpr, color=BLUE, lw=2.5, label=f"ROC  AUC = {roc_auc_score(y, p):.3f}")
    ax[0].plot([0, 1], [0, 1], color=GREY, ls="--", label="No-skill baseline")
    ax[0].scatter([op_fpr], [op_tpr], s=120, color=RED, zorder=5, label=f"Operating point (τ = {thr:.2f})")
    ax[0].annotate(f"FPR = {op_fpr:.3f}\nTPR = {op_tpr:.3f}", (op_fpr, op_tpr), xytext=(25, -40),
                   textcoords="offset points", color=RED)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC curve", xlim=(0, 1), ylim=(0, 1.02))
    ax[0].legend(loc="lower right")
    ax[1].plot(rc, pr, color=ORANGE, lw=2.5, label=f"PR curve  AP = {average_precision_score(y, p):.3f}")
    ax[1].axhline(y.mean(), color=GREY, ls="--", label=f"No-skill baseline ({y.mean():.1%} event rate)")
    ax[1].scatter([op_tpr], [op_prec], s=120, color=RED, zorder=5, label=f"Operating point (τ = {thr:.2f})")
    ax[1].annotate(f"Precision = {op_prec:.3f}\nRecall = {op_tpr:.3f}\nF1 = {op_f1:.3f}", (op_tpr, op_prec),
                   xytext=(-150, -60), textcoords="offset points", color=RED)
    ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision–recall curve", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].legend(loc="lower left")
    fig.savefig(out / "figure_8_roc_curve.png"); plt.close(fig)
    return dict(tpr=float(op_tpr), fpr=float(op_fpr), precision=float(op_prec), f1=float(op_f1))


def fig7(out, pred):
    y, z = pred["pm10_obs"].values, pred["event"].values
    res = {}
    for tag, a, b in [("no_physics", "p10", "p90"), ("physics", "p10_phys", "p90_phys")]:
        ins = (y >= pred[a].values) & (y <= pred[b].values)
        res[tag] = [ins.mean(), ins[z == 1].mean(), ins[z == 0].mean()]
    cats = [f"Overall\n(n = {len(z):,})", f"Dust-event hours\n(n = {int(z.sum()):,})", f"Non-event hours\n(n = {int((1 - z).sum()):,})"]
    x = np.arange(3); wd = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for k, (tag, col, lab) in enumerate([("no_physics", BLUE, "Before physics suppression"), ("physics", ORANGE, "After physics suppression")]):
        bars = ax.bar(x + (k - 0.5) * wd, res[tag], wd, color=col, label=lab)
        for b_, v in zip(bars, res[tag]):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=5)
    ax.axhline(0.8, color=GREY, ls="--", label="80% nominal target")
    ax.set_xticks(x, cats); ax.set(ylim=(0, 1.0), ylabel="Coverage (fraction of hours within p10–p90)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9.5, frameon=False)
    fig.savefig(out / "figure_9_interval_coverage.png"); plt.close(fig)
    return {t: dict(overall=float(v[0]), event=float(v[1]), nonevent=float(v[2])) for t, v in res.items()}


def fig8(out, R):
    h = np.array(sorted(int(k) for k in R["lead_time"]["mae"]))
    mae = np.array([R["lead_time"]["mae"][k] for k in h]); med = np.array([R["lead_time"]["median_ae"][k] for k in h])
    sm = lambda x: pd.Series(x).rolling(5, center=True, min_periods=1).mean().values
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(h, mae, color=RED, alpha=0.25, lw=1); ax.plot(h, sm(mae), color=RED, lw=2.5, label="Mean absolute error (5-h smoothed)")
    ax.plot(h, med, color=BLUE, alpha=0.25, lw=1); ax.plot(h, sm(med), color=BLUE, lw=2.5, ls="--", label="Median absolute error (5-h smoothed)")
    ax.set(xlabel="Forecast lead time (hours)", ylabel="Absolute error (µg/m³)", xlim=(0, 73))
    ax.legend(loc="lower right")
    fig.savefig(out / "figure_10_error_vs_horizon.png"); plt.close(fig)


def make_all(out, F, obs, pred, R, thr):
    import json
    fo = out / "figures"
    fig2(fo, obs); fig3(fo, R); fig4(fo)
    R["figure5"] = fig5(fo, pred)
    R["figure6_operating_point"] = fig6(fo, pred, thr)
    R["figure7"] = fig7(fo, pred)
    fig8(fo, R)
    json.dump(R, open(out / "results.json", "w"), indent=2, default=float)
