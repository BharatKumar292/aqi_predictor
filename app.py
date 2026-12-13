"""
Pearls AQI Predictor - Streamlit dashboard
==========================================
Shows live air quality, a 3-day forecast and model explainability (SHAP)
for Sukkur, Karachi and Lahore.

Where the data comes from:
    - Features  -> Hopsworks Feature Store (local CSV only as a backup)
    - Models    -> Hopsworks Model Registry (local .pkl only as a backup)

Run locally with:
    streamlit run app.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from src.config import FEATURES_FILE, MODELS_DIR, CITIES
from src.feature_engineering import CURRENT_PREDICTION_FEATURES

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
CITY_NAMES = [c[0] for c in CITIES]
HORIZONS_HOURS = [24, 48, 72]
HORIZON_LABELS = {24: "Tomorrow", 48: "Day 2", 72: "Day 3"}
LOCAL_TZ = "Asia/Karachi"

# (low, high, label, colour, advice)
AQI_LEVELS = [
    (0, 50, "Good", "#22C55E",
     "Air quality is satisfactory. Enjoy outdoor activities."),
    (50, 100, "Moderate", "#EAB308",
     "Acceptable for most people. Unusually sensitive people should limit long outdoor exertion."),
    (100, 150, "Unhealthy for Sensitive Groups", "#F97316",
     "Children, older adults and people with asthma or heart conditions should reduce prolonged outdoor activity."),
    (150, 200, "Unhealthy", "#EF4444",
     "Everyone may begin to feel effects. Limit time outdoors and consider a mask (N95) if you must go out."),
    (200, 300, "Very Unhealthy", "#A855F7",
     "Health alert. Avoid outdoor activity and keep windows closed."),
    (300, 500, "Hazardous", "#BE123C",
     "Emergency conditions. Stay indoors and avoid all outdoor exertion."),
]

POLLUTANTS = {
    # column: (display name, unit)
    "pm2_5": ("PM2.5", "µg/m³"),
    "pm10": ("PM10", "µg/m³"),
    "no2": ("NO₂", "µg/m³"),
    "o3": ("O₃", "µg/m³"),
    "so2": ("SO₂", "µg/m³"),
    "co": ("CO", "µg/m³"),
}

WEATHER = {
    "temperature": ("Temperature", "°C"),
    "humidity": ("Humidity", "%"),
    "wind_speed": ("Wind", "m/s"),
    "pressure": ("Pressure", "hPa"),
}

# Friendly names so the SHAP charts are readable by non-technical people
FEATURE_NAMES = {
    "aqi": "Current AQI",
    "hour": "Hour of day",
    "day": "Day of month",
    "month": "Month",
    "day_of_week": "Day of week",
    "co": "CO",
    "no": "NO",
    "no2": "NO₂",
    "o3": "O₃",
    "so2": "SO₂",
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "nh3": "NH₃",
    "aqi_lag_1": "AQI 1h ago",
    "aqi_lag_3": "AQI 3h ago",
    "aqi_lag_24": "AQI 24h ago",
    "aqi_rolling_mean_6": "6-hour average AQI",
    "aqi_change_rate": "AQI change rate",
}

# Chart colours (kept in one place so every chart matches)
TEXT = "#E5E7EB"
MUTED = "#9CA3AF"
GRID = "rgba(255,255,255,0.07)"
ACCENT = "#10B981"
CITY_COLORS = {"Sukkur": "#38BDF8", "Karachi": "#34D399", "Lahore": "#F59E0B"}


def feature_label(name):
    if name.startswith("city_"):
        return "City: " + name[5:]
    return FEATURE_NAMES.get(name, name)


def aqi_level(aqi):
    """Return (label, colour, advice) for an AQI value."""
    if aqi is None or pd.isna(aqi):
        return "No data", "#6B7280", ""
    for lo, hi, label, color, advice in AQI_LEVELS:
        if lo <= aqi <= hi:
            return label, color, advice
    # above 500 -> still hazardous
    return AQI_LEVELS[-1][2], AQI_LEVELS[-1][3], AQI_LEVELS[-1][4]


def one_line(markup):
    """
    Remove the indentation from HTML written in triple quotes. Markdown
    treats lines indented by 4+ spaces as code, which would break the cards.
    """
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def show_html(markup):
    st.markdown(one_line(markup), unsafe_allow_html=True)


def show_chart(fig, key=None):
    """st.plotly_chart with a fallback so it works on old and new Streamlit versions."""
    config = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=config, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config=config, key=key)


def style_figure(fig, height=320, margin=None):
    """Same dark, transparent look for every Plotly chart."""
    fig.update_layout(
        height=height,
        margin=margin or dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, sans-serif", size=13),
        hoverlabel=dict(bgcolor="#1F2937", font_color="#F9FAFB", bordercolor="#374151"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=MUTED)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


# ------------------------------------------------------------------
# Time helpers (data is stored in UTC, people read it in Pakistan time)
# ------------------------------------------------------------------
def to_local(ts):
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert(LOCAL_TZ)


def time_ago(ts):
    seconds = (pd.Timestamp.now(tz="UTC") - to_local(ts)).total_seconds()
    minutes = max(int(seconds // 60), 0)
    if minutes < 60:
        return f"{minutes} min ago"
    hours = minutes // 60
    if hours < 48:
        return f"{hours} h ago"
    return f"{hours // 24} days ago"


def hours_old(ts):
    return (pd.Timestamp.now(tz="UTC") - to_local(ts)).total_seconds() / 3600


# ------------------------------------------------------------------
# Data / model loading - Hopsworks first, local file as backup only
# ------------------------------------------------------------------
@st.cache_data(ttl=600, show_spinner="Loading latest data...")
def load_data():
    """Returns (dataframe, source_name). Cached for 10 minutes."""
    try:
        from src.hopsworks_client import get_feature_group
        fg = get_feature_group()
        if fg is not None:
            df = fg.read()
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            return df.sort_values(["city", "timestamp"]), "Hopsworks Feature Store"
    except Exception as e:
        print(f"[app] could not read Hopsworks feature group: {e}")

    if not os.path.exists(FEATURES_FILE):
        return pd.DataFrame(), "none"
    df = pd.read_csv(FEATURES_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["city", "timestamp"]), "Local backup file"


@st.cache_resource(ttl=6 * 3600, show_spinner="Loading models...")
def load_model(hopsworks_model_name, local_filename):
    """Latest version from the Hopsworks Model Registry, else the local pickle."""
    try:
        from src.hopsworks_client import get_model_registry
        mr = get_model_registry()
        if mr is not None:
            all_versions = mr.get_models(hopsworks_model_name)
            if all_versions:
                model_entry = max(all_versions, key=lambda m: m.version)
                model_dir = model_entry.download()
                with open(os.path.join(model_dir, "model.pkl"), "rb") as f:
                    loaded = pickle.load(f)
                if isinstance(loaded, dict) and "model" in loaded:
                    return loaded
                print(f"[hopsworks] model '{hopsworks_model_name}' has an old format, using local file")
    except Exception as e:
        print(f"[hopsworks] could not load model '{hopsworks_model_name}': {e}")

    path = os.path.join(MODELS_DIR, local_filename)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------
# Predictions
# ------------------------------------------------------------------
def predict_current_aqi(model_payload, latest_row):
    """Current-AQI model: raw pollutant/weather readings only (no AQI input)."""
    X = pd.DataFrame([latest_row[CURRENT_PREDICTION_FEATURES].to_dict()])
    return float(model_payload["model"].predict(X)[0])


def current_aqi_for_row(current_model, row):
    """Model prediction if all inputs exist, otherwise the AQI computed from PM values."""
    if current_model is not None and row[CURRENT_PREDICTION_FEATURES].notna().all():
        return predict_current_aqi(current_model, row)
    return float(row["aqi"])


def build_forecast_matrix(frame, feature_columns):
    """
    Build the input matrix a forecast model expects: the base features plus
    one-hot city columns. Used for both predictions and SHAP.
    """
    X = pd.DataFrame(index=frame.index)
    for col in feature_columns:
        if col.startswith("city_"):
            X[col] = (frame["city"] == col[len("city_"):]).astype(int)
        elif col in frame.columns:
            X[col] = pd.to_numeric(frame[col], errors="coerce")
        else:
            X[col] = 0
    return X[feature_columns].fillna(0)


def predict_forecast_aqi(model_payload, latest_row, city):
    one_row = pd.DataFrame([latest_row.to_dict()])
    one_row["city"] = city
    X = build_forecast_matrix(one_row, model_payload["feature_columns"])
    return float(model_payload["model"].predict(X)[0])


# ------------------------------------------------------------------
# SHAP
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Calculating SHAP values...")
def compute_shap(_model, X_all, model_key):
    """
    X_all = background sample rows + one extra last row (the reading we
    want to explain). Returns (shap_values, base_value). `model_key` only
    exists so the cache refreshes when the model is retrained.
    """
    if hasattr(_model, "feature_importances_"):
        explainer = shap.TreeExplainer(_model)
        values = explainer.shap_values(X_all, check_additivity=False)
        base = float(np.ravel(explainer.expected_value)[0])
    else:
        # linear / pipeline models: let SHAP pick a suitable explainer
        explainer = shap.Explainer(_model.predict, X_all.iloc[:-1])
        explanation = explainer(X_all)
        values = explanation.values
        base = float(np.ravel(explanation.base_values)[0])
    return np.asarray(values), base


def shap_importance_chart(shap_values, feature_columns, top_n=10):
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n][::-1]  # biggest at the top
    labels = [feature_label(feature_columns[i]) for i in order]
    values = mean_abs[order]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(
            color=values,
            colorscale=[[0, "#0F766E"], [1, "#34D399"]],
            line=dict(width=0),
        ),
        text=[f"{v:.1f}" for v in values], textposition="outside",
        textfont=dict(color=MUTED),
        hovertemplate="<b>%{y}</b><br>Average impact: %{x:.2f} AQI points<extra></extra>",
    ))
    style_figure(fig, height=380, margin=dict(l=10, r=40, t=10, b=30))
    fig.update_traces(cliponaxis=False)
    fig.update_xaxes(title_text="Average impact on forecast (AQI points)",
                     title_font=dict(color=MUTED, size=12),
                     range=[0, float(values.max()) * 1.2])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return fig


def shap_beeswarm_chart(shap_values, X_sample, feature_columns, top_n=10):
    """
    A Plotly version of the classic SHAP summary (beeswarm) plot.
    One dot = one historical reading. Colour = size of that feature's value.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n][::-1]
    rng = np.random.default_rng(0)

    fig = go.Figure()
    for position, idx in enumerate(order):
        col = feature_columns[idx]
        raw = X_sample[col].to_numpy(dtype=float)
        low, high = np.percentile(raw, 5), np.percentile(raw, 95)
        scaled = np.zeros_like(raw) if high == low else np.clip((raw - low) / (high - low), 0, 1)
        fig.add_trace(go.Scatter(
            x=shap_values[:, idx],
            y=position + rng.uniform(-0.28, 0.28, size=len(raw)),
            mode="markers",
            marker=dict(
                size=6, opacity=0.8, color=scaled,
                colorscale=[[0, "#3B82F6"], [0.5, "#A78BFA"], [1, "#F43F5E"]],
                cmin=0, cmax=1,
                showscale=position == len(order) - 1,
                colorbar=dict(
                    title=dict(text="Feature value", font=dict(color=MUTED, size=11)),
                    tickvals=[0, 1], ticktext=["Low", "High"],
                    tickfont=dict(color=MUTED), thickness=10, len=0.6,
                    outlinewidth=0,
                ),
            ),
            customdata=raw,
            hovertemplate=(f"<b>{feature_label(col)}</b><br>Value: %{{customdata:.1f}}"
                           "<br>Impact: %{x:+.1f} AQI points<extra></extra>"),
            showlegend=False,
        ))

    style_figure(fig, height=380, margin=dict(l=10, r=10, t=10, b=30))
    fig.update_yaxes(
        tickmode="array", tickvals=list(range(len(order))),
        ticktext=[feature_label(feature_columns[i]) for i in order],
        gridcolor="rgba(255,255,255,0.04)", range=[-0.7, len(order) - 0.3],
    )
    fig.update_xaxes(title_text="Pushes forecast down  ←  impact (AQI points)  →  pushes it up",
                     title_font=dict(color=MUTED, size=12), zeroline=True,
                     zerolinecolor="rgba(255,255,255,0.35)")
    return fig


def shap_waterfall_chart(base_value, local_values, feature_columns, prediction, top_n=7):
    """How the forecast for ONE reading is built from the average forecast."""
    order = np.argsort(np.abs(local_values))[::-1]
    top = order[:top_n]
    rest = local_values[order[top_n:]].sum()

    labels = ["Average forecast"] + [feature_label(feature_columns[i]) for i in top]
    values = [base_value] + [float(local_values[i]) for i in top]
    measures = ["absolute"] + ["relative"] * len(top)
    if len(order) > top_n:
        labels.append("All other factors")
        values.append(float(rest))
        measures.append("relative")
    labels.append("This forecast")
    values.append(prediction)
    measures.append("total")

    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=values, measure=measures,
        text=[f"{v:+.1f}" if m == "relative" else f"{v:.0f}" for v, m in zip(values, measures)],
        textposition="outside", textfont=dict(color=TEXT),
        increasing=dict(marker=dict(color="#F87171")),
        decreasing=dict(marker=dict(color="#34D399")),
        totals=dict(marker=dict(color="#38BDF8")),
        connector=dict(line=dict(color="rgba(255,255,255,0.25)", width=1)),
        hovertemplate="<b>%{y}</b><br>%{x:.1f}<extra></extra>",
    ))
    style_figure(fig, height=400, margin=dict(l=10, r=50, t=10, b=30))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    # zoom the axis so the small pushes are visible instead of starting at 0
    running = base_value + np.cumsum([0.0] + [v for v, m in zip(values, measures) if m == "relative"])
    low, high = float(min(running.min(), prediction)), float(max(running.max(), prediction))
    pad = max((high - low) * 0.25, 5)
    fig.update_xaxes(title_text="Forecast AQI", title_font=dict(color=MUTED, size=12),
                     range=[max(low - pad, 0), high + pad])
    fig.update_layout(showlegend=False)
    return fig


# ------------------------------------------------------------------
# Small HTML building blocks
# ------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px; }
#MainMenu, footer { visibility: hidden; }

/* Hero */
.hero { display:flex; align-items:center; gap:16px; margin-bottom:4px; }
.hero-icon { font-size:44px; line-height:1; }
.hero-title { font-size:34px; font-weight:800; letter-spacing:-0.02em; margin:0;
              background:linear-gradient(90deg,#34D399,#38BDF8); -webkit-background-clip:text;
              background-clip:text; color:transparent; }
.hero-sub { color:#9CA3AF; font-size:15px; margin:2px 0 0 0; }
.chip { display:inline-flex; align-items:center; gap:6px; padding:5px 12px; border-radius:999px;
        font-size:12.5px; font-weight:600; border:1px solid rgba(255,255,255,0.12);
        background:rgba(255,255,255,0.04); color:#D1D5DB; margin-right:8px; }
.dot { width:8px; height:8px; border-radius:50%; display:inline-block; }

/* Section headings */
.section-title { font-size:22px; font-weight:700; margin:34px 0 2px 0; letter-spacing:-0.01em; }
.section-sub { color:#9CA3AF; font-size:14px; margin:0 0 14px 0; }

/* Cards */
.card { background:linear-gradient(160deg,rgba(255,255,255,0.055),rgba(255,255,255,0.02));
        border:1px solid rgba(255,255,255,0.09); border-radius:16px; padding:18px 20px; height:100%; }
.city-name { font-size:13px; font-weight:600; text-transform:uppercase; letter-spacing:.08em; color:#9CA3AF; }
.big-number { font-size:50px; font-weight:800; line-height:1.05; letter-spacing:-0.03em; }
.badge { display:inline-block; padding:3px 11px; border-radius:999px; font-size:12px; font-weight:700; }
.scale { position:relative; height:7px; border-radius:99px; margin:16px 0 8px 0;
         background:linear-gradient(90deg,#22C55E 0%,#EAB308 17%,#F97316 33%,#EF4444 50%,#A855F7 67%,#BE123C 100%); }
.scale-marker { position:absolute; top:-4px; width:4px; height:15px; border-radius:3px;
                background:#fff; box-shadow:0 0 0 2px rgba(0,0,0,0.5); transform:translateX(-50%); }
.meta { color:#9CA3AF; font-size:12.5px; }
.meta b { color:#E5E7EB; font-weight:600; }

/* Pollutant tiles */
.tile { background:rgba(255,255,255,0.035); border:1px solid rgba(255,255,255,0.07);
        border-radius:12px; padding:12px 14px; }
.tile-label { color:#9CA3AF; font-size:12px; font-weight:600; letter-spacing:.04em; }
.tile-value { font-size:23px; font-weight:700; margin-top:2px; }
.tile-unit { color:#6B7280; font-size:12px; font-weight:500; margin-left:4px; }

/* Forecast cards */
.fc-label { color:#9CA3AF; font-size:13px; font-weight:600; }
.fc-delta { font-size:12.5px; font-weight:600; margin-top:6px; }

/* Advice box */
.advice { border-radius:14px; padding:14px 18px; font-size:14.5px; line-height:1.5;
          border:1px solid; margin-top:14px; }

/* Explainability */
.insight { border-radius:14px; padding:16px 20px; background:rgba(56,189,248,0.07);
           border:1px solid rgba(56,189,248,0.25); font-size:14.5px; line-height:1.6; }
.insight b { color:#F9FAFB; }
.up { color:#F87171; font-weight:700; } .down { color:#34D399; font-weight:700; }

/* Footer */
.footer { color:#6B7280; font-size:12.5px; text-align:center; margin-top:50px;
          padding-top:18px; border-top:1px solid rgba(255,255,255,0.07); }
</style>
"""


def city_card(city, aqi, ts, row):
    label, color, _ = aqi_level(aqi)
    pointer = min(max(aqi / 300, 0), 1) * 100
    pm25 = row["pm2_5"]
    pm10 = row["pm10"]
    show_html(f"""
        <div class="card" style="border-top:3px solid {color};">
            <div class="city-name">{city}</div>
            <div class="big-number" style="color:{color};">{aqi:.0f}</div>
            <span class="badge" style="background:{color}22;color:{color};border:1px solid {color}66;">{label}</span>
            <div class="scale"><div class="scale-marker" style="left:{pointer}%;"></div></div>
            <div class="meta">PM2.5 <b>{pm25:.1f}</b> &nbsp;·&nbsp; PM10 <b>{pm10:.1f}</b></div>
            <div class="meta" style="margin-top:4px;">Updated <b>{time_ago(ts)}</b></div>
        </div>
    """)


def stat_tile(label, value, unit):
    text = "—" if pd.isna(value) else f"{value:,.1f}"
    show_html(f"""
        <div class="tile">
            <div class="tile-label">{label}</div>
            <div class="tile-value">{text}<span class="tile-unit">{unit}</span></div>
        </div>
    """)


def forecast_card(title, aqi, delta=None, highlight=False):
    label, color, _ = aqi_level(aqi)
    delta_html = ""
    if delta is not None:
        arrow, tone = ("▲", "#F87171") if delta > 0 else ("▼", "#34D399")
        delta_html = f'<div class="fc-delta" style="color:{tone};">{arrow} {abs(delta):.0f} vs today</div>'
    border = f"2px solid {color}" if highlight else "1px solid rgba(255,255,255,0.09)"
    show_html(f"""
        <div class="card" style="text-align:center;border:{border};">
            <div class="fc-label">{title}</div>
            <div class="big-number" style="color:{color};font-size:44px;margin:6px 0;">{aqi:.0f}</div>
            <span class="badge" style="background:{color}22;color:{color};border:1px solid {color}66;">{label}</span>
            {delta_html}
        </div>
    """)


def section(title, subtitle=""):
    sub = f'<p class="section-sub">{subtitle}</p>' if subtitle else ""
    show_html(f'<div class="section-title">{title}</div>{sub}')


# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="Pearls AQI Predictor", page_icon="\U0001F32B️", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

df, data_source = load_data()
current_model = load_model("aqi_model_current", "model_current.pkl")
forecast_models = {h: load_model(f"aqi_model_{h}h", f"model_{h}h.pkl") for h in HORIZONS_HOURS}

if df.empty:
    st.error(
        "No data found yet. Run `python -m src.feature_pipeline` and "
        "`python -m src.backfill` first to generate the dataset."
    )
    st.stop()

# ---------------- Header ----------------
latest_per_city = df.sort_values("timestamp").groupby("city").tail(1)
newest_ts = latest_per_city["timestamp"].max()
stale = hours_old(newest_ts) > 3
status_color = "#F59E0B" if stale else "#22C55E"
status_text = "Data may be delayed" if stale else "Live"

head_left, head_right = st.columns([5, 1.4], vertical_alignment="center")
with head_left:
    show_html(f"""
        <div class="hero">
            <div class="hero-icon">\U0001F32B️</div>
            <div>
                <h1 class="hero-title">Pearls AQI Predictor</h1>
                <p class="hero-sub">Live air quality and 3-day forecasts for Sukkur, Karachi and Lahore</p>
            </div>
        </div>
        <div style="margin-top:12px;">
            <span class="chip"><span class="dot" style="background:{status_color};"></span>{status_text}</span>
            <span class="chip">Latest reading: {to_local(newest_ts).strftime('%d %b, %I:%M %p')} PKT</span>
            <span class="chip">Source: {data_source}</span>
        </div>
    """)
with head_right:
    if st.button("\U0001F504  Refresh data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

# ---------------- Overview: all cities ----------------
section("Air quality right now", "Latest reading for each tracked city, sorted from most to least polluted.")

overview = []
for _, row in latest_per_city.iterrows():
    overview.append((row["city"], current_aqi_for_row(current_model, row), row))
overview.sort(key=lambda item: item[1], reverse=True)

overview_cols = st.columns(len(overview))
for col, (city_name, aqi_value, city_row) in zip(overview_cols, overview):
    with col:
        city_card(city_name, aqi_value, city_row["timestamp"], city_row)

unhealthy = [c for c, v, _ in overview if v > 150]
if unhealthy:
    st.warning(
        f"⚠️ Unhealthy air quality right now in **{', '.join(unhealthy)}**. "
        "Consider limiting outdoor exposure in these cities."
    )

# ---------------- City detail ----------------
section("City detail", "Pick a city to see its pollutants, forecast and what drives the prediction.")
selected_city = st.selectbox("City", CITY_NAMES, label_visibility="collapsed")

city_df = df[df["city"] == selected_city].sort_values("timestamp")
latest_row = city_df.iloc[-1]
predicted_aqi = current_aqi_for_row(current_model, latest_row)
level_label, level_color, level_advice = aqi_level(predicted_aqi)

gauge_col, tiles_col = st.columns([1, 1.5], gap="large")

with gauge_col:
    gauge_max = 500 if predicted_aqi > 300 else 300
    steps = [{"range": [lo, min(hi, gauge_max)], "color": color + "55"}
             for lo, hi, _, color, _ in AQI_LEVELS if lo < gauge_max]
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(predicted_aqi),
        number=dict(font=dict(size=58, color=level_color, family="Inter")),
        gauge=dict(
            axis=dict(range=[0, gauge_max], tickcolor=MUTED, tickfont=dict(color=MUTED, size=11)),
            bar=dict(color=level_color, thickness=0.28),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=steps,
        ),
    ))
    style_figure(gauge, height=270, margin=dict(l=25, r=25, t=25, b=0))
    show_chart(gauge, key="gauge")
    show_html(f"""
        <div style="text-align:center;margin-top:-18px;">
            <span class="badge" style="font-size:14px;padding:5px 16px;background:{level_color}22;
                  color:{level_color};border:1px solid {level_color}66;">{level_label}</span>
            <div class="meta" style="margin-top:8px;">{selected_city} · {to_local(latest_row['timestamp']).strftime('%d %b, %I:%M %p')} PKT</div>
        </div>
    """)

with tiles_col:
    st.markdown("**Pollutants**")
    tile_cols = st.columns(3)
    for i, (col_name, (name, unit)) in enumerate(POLLUTANTS.items()):
        with tile_cols[i % 3]:
            stat_tile(name, latest_row.get(col_name, np.nan), unit)
            st.write("")
    st.markdown("**Weather**")
    weather_cols = st.columns(4)
    for i, (col_name, (name, unit)) in enumerate(WEATHER.items()):
        with weather_cols[i]:
            stat_tile(name, latest_row.get(col_name, np.nan), unit)

show_html(f"""
    <div class="advice" style="background:{level_color}14;border-color:{level_color}55;">
        <b style="color:{level_color};">Health advice — {level_label}.</b> {level_advice}
    </div>
""")

# ---------------- Forecast ----------------
section("3-day forecast", f"Predicted AQI for {selected_city} over the next three days.")

predictions = {}
for h in HORIZONS_HOURS:
    payload = forecast_models.get(h)
    if payload is not None:
        predictions[h] = predict_forecast_aqi(payload, latest_row, selected_city)

if not predictions:
    st.info("No trained forecast models found yet. Run `python -m src.train_forecast` to enable forecasts.")
else:
    forecast_cols = st.columns(len(predictions) + 1)
    with forecast_cols[0]:
        forecast_card("Today", predicted_aqi, highlight=True)
    for col, (h, value) in zip(forecast_cols[1:], predictions.items()):
        with col:
            forecast_card(HORIZON_LABELS[h], value, delta=value - predicted_aqi)

    worst_h = max(predictions, key=predictions.get)
    if predictions[worst_h] > 150:
        st.warning(
            f"⚠️ The forecast shows unhealthy air in {selected_city} "
            f"around **{HORIZON_LABELS[worst_h].lower()}** ({predictions[worst_h]:.0f} AQI)."
        )

    # history (last 3 days) + forecast points on one chart
    recent = city_df[city_df["timestamp"] >= city_df["timestamp"].max() - pd.Timedelta(hours=72)]
    last_ts = latest_row["timestamp"]
    future_x = [to_local(last_ts)] + [to_local(last_ts + pd.Timedelta(hours=h)) for h in predictions]
    future_y = [predicted_aqi] + list(predictions.values())

    y_top = max(200, float(np.nanmax(recent["aqi"])) * 1.15, max(future_y) * 1.15)
    fig = go.Figure()
    for lo, hi, _, color, _ in AQI_LEVELS:
        if lo < y_top:
            fig.add_hrect(y0=lo, y1=min(hi, y_top), fillcolor=color, opacity=0.07, line_width=0)
    fig.add_trace(go.Scatter(
        x=[to_local(t) for t in recent["timestamp"]], y=recent["aqi"], name="Recent AQI",
        mode="lines", line=dict(color="#38BDF8", width=2.5),
        hovertemplate="%{x|%d %b %H:%M}<br>AQI %{y:.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=future_x, y=future_y, name="Forecast", mode="lines+markers",
        line=dict(color="#F59E0B", width=2.5, dash="dot"),
        marker=dict(size=10, color=[aqi_level(v)[1] for v in future_y],
                    line=dict(color="#fff", width=1.5)),
        hovertemplate="%{x|%d %b %H:%M}<br>Forecast %{y:.0f}<extra></extra>",
    ))
    style_figure(fig, height=340, margin=dict(l=10, r=10, t=30, b=10))
    fig.update_yaxes(range=[0, y_top], title_text="AQI", title_font=dict(color=MUTED, size=12))
    show_chart(fig, key="forecast_chart")

    # model quality table
    with st.expander("Model details (accuracy of each model)"):
        rows = []
        if current_model is not None:
            m = current_model["metrics"]
            rows.append({"Model": "Current AQI", "Algorithm": current_model["model_name"],
                         "RMSE": round(m["rmse"], 1), "MAE": round(m["mae"], 1),
                         "R²": round(m["r2"], 3),
                         "Trained": current_model["trained_at"][:19].replace("T", " ")})
        for h in HORIZONS_HOURS:
            payload = forecast_models.get(h)
            if payload is None:
                continue
            m = payload["metrics"]
            rows.append({"Model": f"{HORIZON_LABELS[h]} ({h}h)", "Algorithm": payload["model_name"],
                         "RMSE": round(m["rmse"], 1), "MAE": round(m["mae"], 1),
                         "R²": round(m["r2"], 3),
                         "Trained": payload["trained_at"][:19].replace("T", " ")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "RMSE and MAE are in AQI points (lower is better). R² closer to 1 is better. "
            "Forecasts get harder the further ahead they look, so accuracy drops from 24h to 72h."
        )

# ---------------- Explainability (SHAP) ----------------
section(
    "Why this prediction?",
    "SHAP shows how much each input pushed the 24-hour forecast up or down, "
    "so the model is not a black box.",
)

model_24h = forecast_models.get(24)
if model_24h is None:
    st.info("Train the 24h forecast model to see explanations.")
elif not SHAP_AVAILABLE:
    st.info("Install the `shap` package (`pip install shap`) to see this section.")
else:
    try:
        feature_columns = model_24h["feature_columns"]
        base_cols = [c for c in feature_columns if not c.startswith("city_")]

        # Background sample: recent readings from every city (not just one)
        usable = df.dropna(subset=[c for c in base_cols if c in df.columns])
        sample_source = usable.groupby("city").tail(80)
        X_sample = build_forecast_matrix(sample_source, feature_columns)
        X_local = build_forecast_matrix(latest_row.to_frame().T.assign(city=selected_city), feature_columns)
        X_all = pd.concat([X_sample, X_local], ignore_index=True).astype(float)

        shap_values, base_value = compute_shap(model_24h["model"], X_all, model_24h["trained_at"])
        sample_values, local_values = shap_values[:-1], shap_values[-1]
        forecast_24h = base_value + float(local_values.sum())

        # --- plain-English summary for the selected city ---
        order = np.argsort(np.abs(local_values))[::-1]
        ups = [i for i in order if local_values[i] > 0][:2]
        downs = [i for i in order if local_values[i] < 0][:2]

        def describe(i):
            value = X_local.iloc[0, i]
            return f"<b>{feature_label(feature_columns[i])}</b> ({value:,.1f})"

        up_text = ", ".join(describe(i) for i in ups) or "nothing in particular"
        down_text = ", ".join(describe(i) for i in downs) or "nothing in particular"
        show_html(f"""
            <div class="insight">
                For <b>{selected_city}</b>, tomorrow's forecast is <b>{forecast_24h:.0f} AQI</b> compared with an
                average of <b>{base_value:.0f}</b>.
                Pushing it <span class="up">up</span>: {up_text}.
                Pulling it <span class="down">down</span>: {down_text}.
            </div>
        """)
        st.write("")

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Which factors matter most?**")
            st.caption("Average impact of each input across recent readings in all three cities.")
            show_chart(shap_importance_chart(sample_values, feature_columns), key="shap_importance")
        with right:
            st.markdown("**How do their values change the forecast?**")
            st.caption("Each dot is one past reading. Red = high value, blue = low value.")
            show_chart(shap_beeswarm_chart(sample_values, X_sample, feature_columns), key="shap_beeswarm")

        st.markdown(f"**Breaking down the forecast for {selected_city}**")
        st.caption("Start from the average forecast, then add each factor's push (red = raises AQI, green = lowers it).")
        show_chart(
            shap_waterfall_chart(base_value, local_values, feature_columns, forecast_24h),
            key="shap_waterfall",
        )

        with st.expander("How to read these charts"):
            st.markdown(
                "- **Left chart:** the longer the bar, the more that input changes the forecast on average.\n"
                "- **Right chart:** dots to the right raised the forecast, dots to the left lowered it. "
                "If red dots sit on the right, high values of that input make AQI worse.\n"
                "- **Bottom chart:** the exact steps that lead from the average forecast to today's number "
                f"for {selected_city}.\n"
                "- The 24h model may use past AQI values (lags) because they come from *before* the time "
                "being predicted. The current-AQI model does not use AQI at all."
            )
    except Exception as e:
        st.warning("The explainability charts could not be generated right now.")
        st.caption(f"Technical detail: {e}")

# ---------------- Correlation ----------------
section("Which pollutants move with AQI?",
        "Correlation across all collected readings. Values near +1 mean the two rise and fall together.")

corr_cols = ["aqi", "pm2_5", "pm10", "co", "no", "no2", "o3", "so2", "nh3"]
corr_matrix = df[corr_cols].apply(pd.to_numeric, errors="coerce").corr()
corr_labels = [feature_label(c) if c != "aqi" else "AQI" for c in corr_cols]

heat = go.Figure(go.Heatmap(
    z=corr_matrix.values, x=corr_labels, y=corr_labels,
    zmin=-1, zmax=1,
    colorscale=[[0, "#3B82F6"], [0.5, "#1F2937"], [1, "#F43F5E"]],
    text=np.round(corr_matrix.values, 2), texttemplate="%{text}",
    textfont=dict(size=12, color="#F9FAFB"),
    xgap=3, ygap=3,
    colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=MUTED)),
    hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
))
style_figure(heat, height=430, margin=dict(l=10, r=10, t=10, b=10))
heat.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
heat.update_xaxes(gridcolor="rgba(0,0,0,0)", side="bottom")
show_chart(heat, key="corr_heatmap")

aqi_corr = corr_matrix["aqi"].drop("aqi").sort_values(ascending=False)
st.caption(
    f"Strongest link with AQI: **{feature_label(aqi_corr.index[0])}** ({aqi_corr.iloc[0]:.2f}). "
    f"Based on {len(df):,} readings."
)

# ---------------- Trends ----------------
section("Pollutant trends", f"Daily average levels in {selected_city}.")
trend_options = {name: col for col, (name, _) in POLLUTANTS.items()}
trend_options["NH₃"] = "nh3"
trend_options["NO"] = "no"
chosen_name = st.selectbox("Pollutant", list(trend_options), label_visibility="collapsed")
chosen_col = trend_options[chosen_name]

# Resample to daily means: tens of thousands of hourly points make the browser freeze
daily = (city_df.set_index("timestamp")[[chosen_col]]
         .apply(pd.to_numeric, errors="coerce").resample("D").mean().dropna())
trend = go.Figure(go.Scatter(
    x=daily.index, y=daily[chosen_col], mode="lines", fill="tozeroy",
    line=dict(color=ACCENT, width=2.2), fillcolor="rgba(16,185,129,0.12)",
    hovertemplate="%{x|%d %b %Y}<br>%{y:.1f}<extra></extra>",
))
style_figure(trend, height=300)
show_chart(trend, key="trend_chart")

# ---------------- City comparison ----------------
section("City comparison", "Daily average AQI, all three cities side by side.")
comparison = df.copy()
comparison["date"] = comparison["timestamp"].dt.floor("D")
pivot = comparison.pivot_table(index="date", columns="city", values="aqi", aggfunc="mean")
compare = go.Figure()
for city_name in pivot.columns:
    compare.add_trace(go.Scatter(
        x=pivot.index, y=pivot[city_name], name=city_name, mode="lines",
        line=dict(color=CITY_COLORS.get(city_name, "#A78BFA"), width=2.2),
        hovertemplate=f"<b>{city_name}</b><br>%{{x|%d %b %Y}}<br>AQI %{{y:.0f}}<extra></extra>",
    ))
style_figure(compare, height=340, margin=dict(l=10, r=10, t=30, b=10))
compare.update_yaxes(title_text="AQI", title_font=dict(color=MUTED, size=12))
show_chart(compare, key="compare_chart")

show_html("""
    <div class="footer">
        Data: OpenWeather API &nbsp;·&nbsp; Feature store &amp; model registry: Hopsworks
        &nbsp;·&nbsp; Models: scikit-learn &nbsp;·&nbsp; Explainability: SHAP &nbsp;·&nbsp; Built with Streamlit
    </div>
""")