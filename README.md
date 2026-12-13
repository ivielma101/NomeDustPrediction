# Nome Dust Risk Prediction System

Hourly PM10 road-dust forecasts for Nome, Alaska, up to 72 hours ahead, with a road-level map.

The model is a two-stage gradient-boosting framework:
- a calibrated LightGBM classifier gives the probability that PM10 reaches 50 µg/m³;
- three LightGBM quantile regressors give the p10, p50 and p90 of PM10 (an 80% prediction interval).

The same code trains the model, produces every result in the paper (`manuscript/`), and serves the live app.

## Project layout

| Path | Purpose |
|---|---|
| `nome_dust_model.py` | The 103 features, the model class and the physics switch. Shared by training and the app. |
| `train.py` | Trains the model, writes `models/`, and reproduces every table and figure in the paper into `results/`. |
| `figures.py` | Paper figures 2-8. |
| `app.py` | FastAPI server (API plus the map page). |
| `nome_dust_integrated.py` | Builds live forecasts from Open-Meteo weather and the trained model. |
| `nome_dust_forecast_production.py` | Road network classification used for road-level forecasts. |
| `index.html`, `map_script.js`, `nome.geojson` | Map front end and Nome road network. |
| `Nome-Hourly-Data.csv` | ADEC hourly PM10 record (13,016 hours, May 2024 - Nov 2025). |
| `Nome-Daily-Data.csv` | ADEC daily summary. |
| `weather_openmeteo_archive.json` | Open-Meteo hourly reanalysis for Nome used in training (UTC). |
| `models/` | Trained model (`dust_model.joblib`) and its metadata. |
| `results/` | Paper results (`results.json`), per-hour validation predictions and figures. |
| `manuscript/` | Paper source (`.tex`, `.bib`), PDF and figures. |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py        # about 2 minutes; writes models/ and results/
python app.py          # API at http://localhost:8000
./run.sh               # API plus the map at http://localhost:8080/index.html
```

`train.py` is deterministic: rerunning it, on any machine, reproduces `results/results.json` exactly (features are rounded to 9 decimals and LightGBM runs in deterministic mode with 4 threads).

## Data and splits

- PM10: ADEC Third Avenue monitor, hourly, Alaska Standard Time (UTC-9, no daylight saving).
- Weather: Open-Meteo (temperature, humidity, dew point, precipitation, snowfall, wind, pressure), shifted from UTC to AKST.
- Training: 2024-05-28 to 2025-06-30 (9,521 h). Calibration: 2025-07-01 to 2025-08-09 (959 h). Validation: 2025-08-10 to 2025-11-30 (2,536 h).

## Validation results (2,536 hours)

| | Value |
|---|---|
| AUC-ROC / average precision | 0.961 / 0.922 |
| F1 / precision / recall at threshold 0.39 | 0.865 / 0.856 / 0.875 |
| Brier score | 0.072 |
| p50 MAE / RMSE | 28.8 / 120.2 µg/m³ |
| p10-p90 coverage | 78.3% |

Full results, baselines and the block-bootstrap intervals are in `results/results.json`.

These are one-hour-ahead results. When a single forecast is issued and PM10 history is held fixed (`lead_time` in results.json, paper Table 10), AUC stays at 0.70-0.77 from 12 to 72 hours, but the probabilities are no better calibrated than a constant event-rate forecast and the 80% interval covers only 33-40% of hours. Multi-day probabilities need lead-specific models before they can be used as calibrated probabilities.

## Physics guidance

The event classifier is trained with LightGBM monotone constraints (`MONOTONE` in `nome_dust_model.py`): event probability cannot fall as wind or dryness increases, and cannot rise with humidity, rain or snow.
Without them the classifier moved the wrong way in 18.6% of validation hours when wind was raised by 2 m/s and in 14.2% when humidity was raised by 15 points; with them, 0% and 0.3%.
AUC and Brier score are unchanged and F1 is higher (0.844 to 0.865). LightGBM does not support monotone constraints for the quantile regressors.

## Freeze-thaw override (off by default)

The frozen-ground rule zeroes forecasts below -5 °C, scales them linearly from -5 to 2 °C, and zeroes them when the snow-cover flag is set.
On the validation period it suppressed 154 observed dust-event hours and removed only 46 false alarms (MAE 28.8 to 38.9 µg/m³, coverage 78.3% to 52.5%).
It is therefore disabled. To turn it on, set `APPLY_PHYSICS_OVERRIDE = True` in `nome_dust_model.py`.
The map's "Simulation Mode" box still bypasses it when it is on.

## Live forecasts

For each request the app fetches the past 8 days and the next days of Open-Meteo weather and builds the 103 features.
It holds the PM10 history fixed at the current hour, the same protocol as the paper's lead-time evaluation.
Without recorded PM10 history the app assumes the current value (default 20 µg/m³, the record's median) for the past week.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status and whether the model is loaded |
| `GET /weather/{location}` | Current weather |
| `GET /nowcast/latest` | Current conditions and road-level estimates |
| `GET /forecast/24h`, `GET /forecast/{hours}` | Hourly forecast with p10/p50/p90 |
| `GET /forecast/daily`, `GET /forecast/daily/{days}` | Daily summaries |
| `GET /aqi/{location}` | AQI from the forecast |
| `POST /predict/manual` | Forecast with manual road-condition settings |
| `POST /predict` | Legacy prediction endpoint |

## Limitations

- One monitor: forecasts describe conditions at the Third Avenue site, and the road map is illustrative.
- Live skill depends on Open-Meteo forecast accuracy; the paper's lead-time curve uses reanalysis.
- Extreme hours above 200 µg/m³ are underpredicted.

## Authors

Irwing Vielma, Yiqi Zhao, Jun Zhuang. Department of Industrial and Systems Engineering, University at Buffalo.
