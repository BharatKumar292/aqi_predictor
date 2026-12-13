<div align="center">

<img src="assets/banner.svg" alt="Pearls AQI Predictor" width="100%"/>

<br/>

[![Live Dashboard](https://img.shields.io/badge/%F0%9F%9A%80%20Live%20Dashboard-Open%20App-10B981?style=for-the-badge)](https://pearlsaqipredictorbk.streamlit.app)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Models-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Hopsworks](https://img.shields.io/badge/Hopsworks-Feature%20Store%20%2B%20Registry-1EB182?style=flat-square)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-7C3AED?style=flat-square)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-Automated-2088FF?style=flat-square&logo=githubactions&logoColor=white)

**An end-to-end machine learning system that collects air pollution data every hour,
stores it in a cloud feature store, retrains models every day and serves live predictions
and 3-day forecasts on a public dashboard.**

[**Live demo**](https://pearlsaqipredictorbk.streamlit.app) &nbsp;·&nbsp;
[How it works](#-how-it-works) &nbsp;·&nbsp;
[Two models](#-why-two-separate-models) &nbsp;·&nbsp;
[Results](#-results) &nbsp;·&nbsp;
[Run it yourself](#-run-it-yourself)

</div>

<br/>

---

## ✨ Highlights

|  |  |
|---|---|
| 🌫️ **Live AQI** | Current air quality for **Sukkur, Karachi and Lahore**, calculated with the US EPA breakpoint formula |
| 🔮 **3-day forecast** | Separate models for **24h, 48h and 72h** ahead |
| 🧠 **Explainable** | **SHAP** charts show *why* the model predicted a number, not just what it predicted |
| ☁️ **Cloud MLOps** | Features in the **Hopsworks Feature Store**, models in the **Hopsworks Model Registry** |
| 🤖 **Fully automated** | **GitHub Actions** collects data hourly and retrains daily, with no manual steps |
| 🛡️ **No data leakage** | The "current AQI" model is never allowed to see AQI as an input (explained below) |

<br/>

## 🧭 How it works

```mermaid
flowchart LR
    A[("🌐 OpenWeather API<br/>pollution + weather")] -->|every hour| B["⚙️ Feature pipeline<br/>GitHub Actions"]
    B -->|AQI + features| C[("🗄️ Hopsworks<br/>Feature Store")]
    C -->|every day| D["🏋️ Training pipeline<br/>GitHub Actions"]
    D -->|4 models| E[("📦 Hopsworks<br/>Model Registry")]
    C --> F["📊 Streamlit dashboard"]
    E --> F
    F --> G(["👤 Public users"])

    style A fill:#0f172a,stroke:#38bdf8,color:#e2e8f0
    style B fill:#0f172a,stroke:#2088ff,color:#e2e8f0
    style C fill:#052e2b,stroke:#10b981,color:#e2e8f0
    style D fill:#0f172a,stroke:#2088ff,color:#e2e8f0
    style E fill:#052e2b,stroke:#10b981,color:#e2e8f0
    style F fill:#2a0f12,stroke:#ff4b4b,color:#e2e8f0
    style G fill:#1e1b4b,stroke:#818cf8,color:#e2e8f0
```

| Step | What happens | File |
|---|---|---|
| **1. Collect** | Fetches live pollution and weather data for each city | `src/fetch.py`, `src/feature_pipeline.py` |
| **2. Backfill** | One-time load of about **2 years** of historical pollution data | `src/backfill.py` |
| **3. Engineer** | Computes AQI, time features, lag and rolling features | `src/feature_engineering.py` |
| **4. Store** | Pushes features to Hopsworks in small chunks | `src/hopsworks_client.py` |
| **5. Train** | Trains the current-AQI model and the 24h / 48h / 72h models | `src/train_current.py`, `src/train_forecast.py` |
| **6. Register** | Saves every model to the Hopsworks Model Registry | `src/train_*.py` |
| **7. Serve** | Dashboard loads the latest data and models | `app.py` |
| **8. Automate** | Runs steps 1 and 5 on a schedule | `.github/workflows/` |

<br/>

## 🎯 Why two separate models?

This is the most important design decision in the project.

<table>
<tr>
<th width="50%">🟢 Current AQI model</th>
<th width="50%">🔵 3-day forecast models</th>
</tr>
<tr>
<td valign="top">

**Question:** *What is the AQI right now, given today's readings?*

**Inputs:** PM2.5, PM10, CO, NO, NO₂, O₃, SO₂, NH₃, temperature, humidity, pressure, wind speed

**AQI is never an input.** AQI is calculated *from* these pollutants, so feeding it in would be circular: the model would just be copying the answer.

**Split:** random train/test split, because each row is an independent snapshot.

</td>
<td valign="top">

**Question:** *What will the AQI be in 24, 48 and 72 hours?*

**Inputs:** current pollutants, hour/day/month, **past AQI** (1h, 3h and 24h ago), 6-hour rolling average, rate of change, city

**Past AQI is allowed.** It comes from *before* the moment being predicted, so the model never sees the answer. This is normal time-series forecasting, not leakage.

**Split:** time-based, so the model never trains on the future.

</td>
</tr>
</table>

<br/>

## 📊 Results

Numbers from the latest training run shown on the dashboard. They refresh every day when the models retrain.

| Model | Algorithm | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| **Current AQI** | Ridge Regression | 17.2 | 13.2 | 0.936 |
| **Tomorrow (24h)** | Random Forest | 51.7 | 22.6 | 0.170 |
| **Day 2 (48h)** | Random Forest | 52.7 | 24.7 | 0.140 |
| **Day 3 (72h)** | Random Forest | 53.4 | 25.7 | 0.113 |

Each forecast model is also compared with a **naive baseline** ("the AQI will not change from right now"). In my evaluation runs the Random Forest got about **26-28% lower RMSE** than that baseline at all three horizons, measured on a held-out test set split by time, not randomly.

**How to read this honestly**

- The **current-AQI model is strong** because today's pollutant readings carry most of the information about today's AQI.
- The **forecast models are harder**, and their R² is modest. Air quality depends on future wind, rain and local events, and the free OpenWeather plan gives no future weather. They beat the naive baseline, but they are not perfect forecasters, and accuracy drops the further ahead they look.
- Adding future weather forecasts is the most promising next step (see the [Roadmap](#-roadmap)).

<br/>

## 🖥️ The dashboard

- **Air quality right now:** a card per city with colour-coded AQI, PM2.5/PM10 and how old the reading is
- **City detail:** AQI gauge, six pollutant tiles, weather tiles and health advice for the current level
- **3-day forecast:** Today, Tomorrow, Day 2 and Day 3 cards with the change vs today, plus a chart of the last 3 days and the forecast
- **Why this prediction?** (SHAP): a plain-English summary, feature importance, a beeswarm of how feature values change the forecast, and a waterfall for the selected city
- **Correlation heatmap:** which pollutants move with AQI
- **Trends and comparison:** daily pollutant trends and all three cities side by side
- **Freshness:** a "Live / Data may be delayed" badge and a **Refresh data** button

<!-- Add your own screenshot here after deploying:
<p align="center"><img src="assets/dashboard.png" alt="Dashboard screenshot" width="90%"/></p>
-->

### AQI scale used

| AQI | Level | |
|---|---|---|
| 0 - 50 | Good | 🟢 |
| 50 - 100 | Moderate | 🟡 |
| 100 - 150 | Unhealthy for Sensitive Groups | 🟠 |
| 150 - 200 | Unhealthy | 🔴 |
| 200 - 300 | Very Unhealthy | 🟣 |
| 300+ | Hazardous | 🟤 |

<br/>

## 🧱 Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.11 |
| Data source | OpenWeather Air Pollution and Weather APIs |
| Data and ML | pandas, NumPy, scikit-learn (Ridge, Random Forest) |
| Feature store and model registry | Hopsworks |
| Explainability | SHAP |
| Dashboard | Streamlit, Plotly |
| Automation | GitHub Actions (scheduled workflows and secrets) |
| Hosting | Streamlit Community Cloud |

<br/>

## 📁 Project structure

```text
aqi_predictor/
├── app.py                      # Streamlit dashboard
├── requirements.txt
├── .streamlit/
│   └── config.toml             # dark theme
├── .github/workflows/
│   ├── feature_pipeline.yml    # hourly: collect and store features
│   └── train_pipeline.yml      # daily: retrain and register models
├── src/
│   ├── config.py               # cities, keys, paths
│   ├── fetch.py                # OpenWeather API calls
│   ├── feature_engineering.py  # AQI formula, lag and rolling features
│   ├── feature_pipeline.py     # hourly collection script
│   ├── backfill.py             # one-time historical load
│   ├── hopsworks_client.py     # feature store + model registry
│   ├── train_current.py        # current AQI model
│   └── train_forecast.py       # 24h / 48h / 72h models
├── data/                       # local backup of the feature data
├── models/                     # local backup of the trained models
└── assets/                     # README images
```

<br/>

## 🚀 Run it yourself

**1. Clone and install**

```bash
git clone https://github.com/BharatKumar292/aqi_predictor.git
cd aqi_predictor
pip install -r requirements.txt
```

**2. Add your keys** in a `.env` file in the project root

```env
OPENWEATHER_API_KEY=your_openweather_key
HOPSWORKS_API_KEY=your_hopsworks_key
```

> When creating the Hopsworks API key, select **all scopes**. A key without the right scopes fails with a misleading error (see the challenges table below).

**3. Run the pipeline**

```bash
python -m src.feature_pipeline    # fetch current data
python -m src.backfill            # load ~2 years of history (run once)
python -m src.train_current       # train the current-AQI model
python -m src.train_forecast      # train the 24h / 48h / 72h models
streamlit run app.py              # open the dashboard
```

**4. Automate it** (optional)

1. Push the project to your own GitHub repository.
2. Go to *Settings → Secrets and variables → Actions* and add `OPENWEATHER_API_KEY` and `HOPSWORKS_API_KEY`.
3. Open the *Actions* tab and run each workflow once manually to confirm it works.

**5. Deploy** (optional)

On [Streamlit Community Cloud](https://streamlit.io/cloud), create an app from the repo, choose **Python 3.11** under *Advanced settings*, and add `HOPSWORKS_API_KEY` under *Secrets*.

<br/>

## 🛠️ Engineering decisions and challenges

Problems I hit while building this, and what fixed them.

| Problem | Cause | Fix |
|---|---|---|
| `WinError 3` when connecting to Hopsworks | Windows had no `C:\tmp` folder | Create the folder before login |
| Misleading `error_code` exception | The API key was missing scopes (HTTP 403) | Regenerate the key with all scopes |
| `delta library is not installed` | The default time-travel format needed an extra library | Set `time_travel_format="HUDI"` |
| Hopsworks insert failed | Free-tier jobs choke on one huge batch of ~50,000 rows | Insert in small chunks of roughly 700 rows |
| "Features are not compatible" | Backfilled rows had no weather columns | Always add the missing columns (as empty) before inserting |
| Model upload rejected | R² was `NaN`, which JSON cannot store | Replace `NaN` with `0.0` for the upload only |
| AQI showed "Unknown" | Gaps in the AQI ranges (`50` to `51`) | Made the ranges continuous |
| Dashboard crashed loading models | It always loaded version 1, which had an old format | Load the latest version and check its format |
| Browser tab froze | 50,000+ points in one chart | Resample to daily averages |
| Streamlit Cloud: `No module named 'imp'` | Python 3.13 removed `imp`, which an old dependency still uses | Pin the app to Python 3.11 |
| Dashboard data went stale | The GitHub secret held an old API key (HTTP 401) | Updated the secret with the current key |
| SHAP chart showed a broken image | `shap.summary_plot` draws on its own figure, not on an empty one | Rebuilt the SHAP charts in Plotly |

**Design choices worth knowing**

- **Time-based split for forecasts.** Randomly splitting time-series data would let the model peek at the future.
- **Hopsworks is the source of truth.** The dashboard reads features and models from Hopsworks. Every Hopsworks call fails safely, and a local backup file is only a safety net for short outages.
- **Own AQI calculation.** AQI is computed from PM2.5 and PM10 with the EPA formula instead of using OpenWeather's built-in 1-5 index, which is too coarse.
- **Pinned dependencies.** `hopsworks` and `confluent-kafka` are pinned so Streamlit Cloud does not spend minutes resolving versions.

<br/>

## ⚠️ Known limitations

- OpenWeather's free plan returns historical **weather** for only about a week, while historical **pollution** goes back years. Backfilled rows therefore have pollutant columns but no weather, so the current-AQI model trains on the smaller set of rows that have both.
- The forecast does not use real future weather (that needs a paid API), so it relies on recent AQI patterns, and accuracy drops with distance.
- Only three cities are tracked, and AQI is calculated from PM2.5 and PM10.

<br/>

## 🗺️ Roadmap

- [x] SHAP explanations for the forecast model
- [ ] Add future weather forecasts as forecast-model inputs
- [ ] Try gradient boosting (LightGBM / XGBoost) and compare with Random Forest
- [ ] Add more Pakistani cities
- [ ] Email or SMS alerts when AQI crosses a threshold
- [ ] Track model error over time to detect drift
- [ ] Add automated tests for the feature engineering and prediction code

<br/>

## 👤 Author

**Bharat Kumar**, BSCS student
Built as part of the **10Pearls Shine Internship Program** (Data Science track).

[![GitHub](https://img.shields.io/badge/GitHub-BharatKumar292-181717?style=flat-square&logo=github)](https://github.com/BharatKumar292)
[![Live App](https://img.shields.io/badge/Live%20App-Open-10B981?style=flat-square)](https://pearlsaqipredictorbk.streamlit.app)

<div align="center">
<sub>If this project helped you, a ⭐ on the repo is appreciated.</sub>
</div>