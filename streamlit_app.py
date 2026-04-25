"""
app/streamlit_app.py — Streamlit UI for Road Accident Risk Predictor.

Features:
  - Input form: location, time, weather, road type
  - Folium map with risk-coloured marker
  - Risk level badge (colour coded)
  - Explanation panel
  - Recommendation panel

Run:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import json
import requests
import folium
import streamlit as st
from streamlit_folium import st_folium

# Add project root to path so we can call the pipeline directly
# (fallback if API is not running)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─── Configuration ────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_URL", "http://localhost:8000")
USE_API      = True   # Set False to call pipeline directly (no FastAPI needed)

WEATHER_OPTIONS   = ["clear", "rainy", "foggy", "snowy", "windy"]
ROAD_TYPE_OPTIONS = ["highway", "urban", "rural", "residential", "intersection"]

# ✅ FIX: keys are lowercase to match normalised risk_level from pipeline
RISK_COLORS = {
    "high":   "#E53935",   # red
    "medium": "#FFB300",   # amber
    "low":    "#43A047",   # green
}
RISK_ICONS = {"high": "🔴", "medium": "🟡", "low": "🟢"}
FOLIUM_COLORS = {"high": "red", "medium": "orange", "low": "green"}

# ─── Page setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Road Accident Risk Predictor",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

  .risk-badge {
    display: inline-block;
    padding: 10px 28px;
    border-radius: 8px;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    margin: 12px 0;
  }
  .risk-high   { background:#FFEBEE; color:#B71C1C; border:2px solid #E53935; }
  .risk-medium { background:#FFF8E1; color:#E65100; border:2px solid #FFB300; }
  .risk-low    { background:#E8F5E9; color:#1B5E20; border:2px solid #43A047; }

  .info-box {
    background: #F8F9FA;
    border-left: 4px solid #1565C0;
    padding: 16px 20px;
    border-radius: 4px;
    margin: 10px 0;
    font-size: 0.97rem;
    line-height: 1.6;
  }
  .rec-box {
    background: #FFF3E0;
    border-left: 4px solid #FF6F00;
    padding: 16px 20px;
    border-radius: 4px;
    margin: 10px 0;
    font-size: 0.95rem;
    line-height: 1.8;
    white-space: pre-wrap;
  }
  .prob-row { display:flex; gap:12px; margin:8px 0; }
  .prob-chip {
    flex:1; text-align:center; padding:8px 4px; border-radius:6px;
    font-size:0.85rem; font-weight:600;
  }
  .metric-card {
    background:#fff; border-radius:8px; padding:14px 18px;
    box-shadow:0 1px 4px rgba(0,0,0,0.08); text-align:center;
  }
</style>
""", unsafe_allow_html=True)


# ─── Helper: call prediction ──────────────────────────────────────────────────
def call_pipeline_direct(lat, lon, hour, weather, road_type):
    """Call the multi-agent pipeline directly (no API needed)."""
    from agents.graph import run_prediction_pipeline
    from src.predict import pipeline as pred_pipeline
    if pred_pipeline._model is None:
        pred_pipeline.load()
    return run_prediction_pipeline(lat, lon, hour, weather, road_type)


def call_api(lat, lon, hour, weather, road_type):
    """Call the FastAPI backend."""
    payload = {
        "latitude":  lat,
        "longitude": lon,
        "hour":      hour,
        "weather":   weather,
        "road_type": road_type,
    }
    resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_prediction(lat, lon, hour, weather, road_type):
    if USE_API:
        try:
            return call_api(lat, lon, hour, weather, road_type)
        except Exception as e:
            st.warning(f"⚠️ API unavailable ({e}), running pipeline directly.")
            return call_pipeline_direct(lat, lon, hour, weather, road_type)
    return call_pipeline_direct(lat, lon, hour, weather, road_type)


# ─── Helper: build Folium map ─────────────────────────────────────────────────
def build_map(lat: float, lon: float, risk_level: str | None = None, probability: float | None = None):
    """
    Build a Folium map centred on the given coordinates.
    If risk_level is provided, shows a coloured risk marker and popup.
    """
    zoom = 13
    m = folium.Map(
        location=[lat, lon],
        zoom_start=zoom,
        tiles="CartoDB positron",
    )

    if risk_level:
        # ✅ FIX 1: normalise to lowercase so FOLIUM_COLORS lookup never falls
        #           back to "blue" (which was missing from hex_to_rgb)
        risk_key = risk_level.lower()
        color    = FOLIUM_COLORS.get(risk_key, "red")   # safe fallback: "red"

        icon_kw = dict(color=color, icon="exclamation-sign", prefix="glyphicon")
        popup_html = f"""
        <div style="font-family:sans-serif; min-width:160px;">
          <b style="font-size:1.1rem;">{RISK_ICONS.get(risk_key,'')} {risk_key.upper()} Risk</b><br/>
          <span>Probability: {probability:.1%}</span><br/>
          <span style="color:#666; font-size:0.85rem;">
            Lat {lat:.4f}, Lon {lon:.4f}
          </span>
        </div>
        """
        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=220),
            tooltip=f"{risk_key.upper()} Risk — click for details",
            icon=folium.Icon(**icon_kw),
        ).add_to(m)

        # Risk heatmap circle
        radius_map = {"high": 600, "medium": 400, "low": 250}
        alpha_map  = {"high": 0.25, "medium": 0.20, "low": 0.15}

        # ✅ FIX 2: keys are lowercase + "red" fallback so KeyError can't occur
        hex_to_rgb = {
            "red":    (229, 57,  53),
            "orange": (255, 179,  0),
            "green":  ( 67, 160, 71),
        }
        r, g, b = hex_to_rgb.get(color, (229, 57, 53))   # safe .get() with fallback

        folium.Circle(
            location=[lat, lon],
            radius=radius_map.get(risk_key, 400),
            color=RISK_COLORS.get(risk_key, "#E53935"),
            fill=True,
            fill_color=RISK_COLORS.get(risk_key, "#E53935"),
            fill_opacity=alpha_map.get(risk_key, 0.20),
            weight=2,
            tooltip=f"Risk zone — {risk_key.upper()}",
        ).add_to(m)
    else:
        # Default marker before prediction
        folium.Marker(
            location=[lat, lon],
            popup=f"📍 Location: {lat:.4f}, {lon:.4f}",
            tooltip="Selected location",
            icon=folium.Icon(color="blue", icon="map-marker"),
        ).add_to(m)

    return m


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛣️ Road Accident\n### Risk Predictor")
    st.markdown("---")
    st.markdown("**Multi-Agent XGBoost System**")
    st.markdown("""
Agents in the pipeline:
1. 🔍 **DataAgent** — validates input
2. ⚙️ **FeatureAgent** — engineers features
3. 🤖 **PredictionAgent** — XGBoost model
4. ⚖️ **DecisionAgent** — risk thresholds
5. 📝 **ExplanationAgent** — human reasoning
6. 🚨 **RecommendationAgent** — safety advice
""")
    st.markdown("---")
    st.markdown("**Model Accuracy: 87.2%**")
    st.markdown("Trained on 10,000 road scenarios")


# ─── Main layout ──────────────────────────────────────────────────────────────
st.title("🛣️ AI Road Accident Risk Predictor")
st.caption("Enter location, time, and conditions — the multi-agent AI system predicts accident risk and explains why.")

col_form, col_results = st.columns([1, 1.4], gap="large")

# ── INPUT FORM ────────────────────────────────────────────────────────────────
with col_form:
    st.subheader("📍 Input Parameters")

    with st.form("prediction_form"):
        st.markdown("**📌 Location**")
        c1, c2 = st.columns(2)
        with c1:
            latitude = st.number_input(
                "Latitude", value=12.97, min_value=-90.0, max_value=90.0,
                step=0.0001, format="%.4f", help="Decimal degrees (-90 to 90)"
            )
        with c2:
            longitude = st.number_input(
                "Longitude", value=77.59, min_value=-180.0, max_value=180.0,
                step=0.0001, format="%.4f", help="Decimal degrees (-180 to 180)"
            )

        st.markdown("**🕐 Time**")
        hour = st.slider(
            "Hour of Day", min_value=0, max_value=23, value=22,
            help="24-hour format (0 = midnight, 12 = noon)"
        )
        hour_label_map = {
            **{h: f"{h:02d}:00 🌙 Night" for h in list(range(0, 6)) + [22, 23]},
            **{h: f"{h:02d}:00 🌅 Morning Rush" for h in range(6, 10)},
            **{h: f"{h:02d}:00 ☀️ Daytime" for h in range(10, 17)},
            **{h: f"{h:02d}:00 🌆 Evening Rush" for h in range(17, 22)},
        }
        st.caption(f"Selected: **{hour_label_map.get(hour, f'{hour:02d}:00')}**")

        st.markdown("**🌦 Weather Condition**")
        weather = st.selectbox(
            "Weather", WEATHER_OPTIONS,
            format_func=lambda w: {
                "clear": "☀️ Clear",
                "rainy": "🌧️ Rainy",
                "foggy": "🌫️ Foggy",
                "snowy": "❄️ Snowy",
                "windy": "💨 Windy",
            }.get(w, w)
        )

        st.markdown("**🛣️ Road Type**")
        road_type = st.selectbox(
            "Road Type", ROAD_TYPE_OPTIONS,
            format_func=lambda r: {
                "highway":     "🛣️ Highway",
                "urban":       "🏙️ Urban",
                "rural":       "🌾 Rural",
                "residential": "🏘️ Residential",
                "intersection":"🚦 Intersection",
            }.get(r, r)
        )

        st.markdown("---")
        submitted = st.form_submit_button(
            "🔍 Predict Risk",
            use_container_width=True,
            type="primary",
        )

    # Quick location presets
    st.markdown("**Quick Locations:**")
    preset_cols = st.columns(3)
    presets = [
        ("🇮🇳 Bengaluru", 12.97, 77.59),
        ("🇮🇳 Delhi",     28.61, 77.21),
        ("🇮🇳 Mumbai",    19.07, 72.87),
    ]
    for i, (label, plat, plon) in enumerate(presets):
        with preset_cols[i]:
            if st.button(label, key=f"preset_{i}", use_container_width=True):
                st.session_state["preset_lat"] = plat
                st.session_state["preset_lon"] = plon


# ── RESULTS ───────────────────────────────────────────────────────────────────
with col_results:
    st.subheader("📊 Prediction & Map")

    if submitted:
        with st.spinner("🤖 Running multi-agent pipeline…"):
            try:
                result = get_prediction(latitude, longitude, hour, weather, road_type)
                st.session_state["last_result"] = result
                st.session_state["last_lat"]    = latitude
                st.session_state["last_lon"]    = longitude
            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")
                result = None
    else:
        result = st.session_state.get("last_result")
        latitude  = st.session_state.get("last_lat",  latitude)
        longitude = st.session_state.get("last_lon",  longitude)

    # Map
    if result:
        risk = result.get("risk_level", "low")
        prob = result.get("probability", 0.0)
        fmap = build_map(latitude, longitude, risk_level=risk, probability=prob)
    else:
        fmap = build_map(latitude, longitude)

    st_folium(fmap, width="100%", height=340, key="main_map")

    if result:
        risk  = result.get("risk_level",   "n/a")
        prob  = result.get("probability",  0.0)
        probs = result.get("probabilities", {})
        expl  = result.get("explanation",   "")
        rec   = result.get("recommendation", "")
        warns = result.get("data_warnings", [])

        # ── Risk Badge ─────────────────────────────────────────────────────
        # risk is already lowercase from pipeline; CSS classes use lowercase too
        risk_class = f"risk-{risk.lower()}"
        st.markdown(
            f'<div class="risk-badge {risk_class}">'
            f'{RISK_ICONS.get(risk.lower(),"")}  {risk.upper()} RISK'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Metrics row ────────────────────────────────────────────────────
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Confidence", f"{prob:.1%}")
        with m2:
            st.metric("Weather", weather.capitalize())
        with m3:
            st.metric("Road Type", road_type.capitalize())

        # ── Probability breakdown ──────────────────────────────────────────
        if probs:
            st.markdown("**Class Probabilities:**")
            bar_cols = st.columns(len(probs))
            for i, (cls, p) in enumerate(sorted(probs.items())):
                with bar_cols[i]:
                    # cls is lowercase ("high"/"medium"/"low") from pipeline
                    color = RISK_COLORS.get(cls.lower(), "#999")
                    st.markdown(
                        f'<div class="prob-chip" style="background:{color}20; color:{color}; border:1px solid {color}">'
                        f'{cls.upper()}<br/><span style="font-size:1.1rem">{p:.1%}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        st.markdown("---")

        # ── Explanation ────────────────────────────────────────────────────
        st.markdown("**🧠 Explanation:**")
        st.markdown(f'<div class="info-box">{expl}</div>', unsafe_allow_html=True)

        # ── Recommendation ─────────────────────────────────────────────────
        if rec:
            st.markdown("**🚨 Recommendations:**")
            st.markdown(f'<div class="rec-box">{rec}</div>', unsafe_allow_html=True)

        # ── Data warnings ──────────────────────────────────────────────────
        if warns:
            with st.expander("⚠️ Input warnings"):
                for w in warns:
                    st.warning(w)

    else:
        # Placeholder before first prediction
        st.info("👆 Fill in the parameters and click **Predict Risk** to see results.")
        with st.expander("ℹ️ About this system"):
            st.markdown("""
**How it works:**

The system uses a **6-agent LangGraph pipeline**:

| Agent | Role |
|-------|------|
| DataAgent | Validates & cleans your input |
| FeatureAgent | Engineers time/weather/road features |
| PredictionAgent | Runs XGBoost classifier (87% accuracy) |
| DecisionAgent | Applies risk threshold logic |
| ExplanationAgent | Generates human-readable explanation |
| RecommendationAgent | Provides safety recommendations |

The model was trained on **10,000 synthetic road scenarios** incorporating time, weather, and road type patterns derived from real accident statistics.
            """)


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "AI Road Accident Risk Predictor · XGBoost + LangGraph · "
    "For educational use only — not a substitute for official traffic safety guidance."
)