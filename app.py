import os
import streamlit as st
import pandas as pd
import joblib
import requests
from datetime import date

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'asteroid_model.pkl')

st.set_page_config(page_title="AstroSentinel", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono&display=swap');

* { font-family: 'Inter', sans-serif; }
.stApp { background: #060d1a; }
#MainMenu, footer, header { visibility: hidden; }
h1, h2, h3, p, label, div, span { color: #f0f0f0 !important; }

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #0d1f3c !important;
    border: 1px solid #1e3a5f !important;
    color: white !important;
}
[data-baseweb="popover"], [data-baseweb="menu"] { background-color: #0d1f3c !important; }
[role="option"] { background-color: #0d1f3c !important; color: white !important; }
[role="option"]:hover { background-color: #1e3a5f !important; }

input {
    background: #0d1f3c !important;
    border: 1px solid #1e3a5f !important;
    color: white !important;
    border-radius: 6px !important;
}
.stFormSubmitButton > button, .stButton > button {
    background: linear-gradient(90deg, #0055dd, #0099ff) !important;
    color: white !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 12px !important;
    width: 100% !important;
    letter-spacing: 1px !important;
}
.card {
    background: #0d1f3c;
    border: 1px solid #1e3a5f;
    border-left: 3px solid #0099ff;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 8px;
}
.box-safe {
    background: #071a0f;
    border: 1px solid #00cc66;
    border-left: 4px solid #00cc66;
    border-radius: 8px;
    padding: 24px;
    margin-top: 16px;
}
.box-danger {
    background: #1a0707;
    border: 1px solid #ff4444;
    border-left: 4px solid #ff4444;
    border-radius: 8px;
    padding: 24px;
    margin-top: 16px;
}
.stTabs [data-baseweb="tab"] {
    color: rgba(255,255,255,0.35) !important;
    letter-spacing: 1px;
    font-size: 12px;
}
.stTabs [aria-selected="true"] {
    color: #0099ff !important;
    border-bottom: 2px solid #0099ff !important;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    data = joblib.load(MODEL_PATH)
    return data['model'], data['accuracy'], data['features']

try:
    model, model_acc, feature_names = load_model()
except FileNotFoundError:
    st.error("Model not found. Run train_model.py first.")
    st.stop()



st.markdown("# 🛰️ AstroSentinel")
st.markdown(
    "<p style='color:#3a7abf; font-size:12px; letter-spacing:3px;'>"
    "NASA ASTEROID INTELLIGENCE PLATFORM</p>",
    unsafe_allow_html=True
)
st.divider()


c1, c2, c3, c4 = st.columns(4)
cards = [
    ("MODEL ACCURACY",  f"{model_acc}%",  "XGBoost · 5-fold CV verified"),
    ("ALGORITHM",       "XGBoost",         "Extreme Gradient Boosting"),
    ("FEATURES",        "9",               "Dropped 3 zero-importance cols"),
    ("DATA SOURCE",     "NASA JPL",        "NeoWs + Small Body DB"),
]
for col, (label, val, note) in zip([c1, c2, c3, c4], cards):
    col.markdown(f"""
    <div class="card">
        <p style="color:#3a7abf; font-size:10px; letter-spacing:2px; margin:0">{label}</p>
        <p style="font-size:22px; font-weight:700; font-family:'JetBrains Mono'; margin:4px 0">{val}</p>
        <p style="color:#3a6080; font-size:11px; margin:0">{note}</p>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🧮  Threat Analysis", "📡  Live NASA Feed"])


with tab1:

    preset = st.selectbox("Load a known asteroid:", [
        "Custom — Enter manually",
        "2012 TC4  (Small, Safe)",
        "99942 Apophis  (Large, Hazardous)",
        "101955 Bennu  (Potentially Hazardous)",
    ])

    
    if "Apophis" in preset:
        d = [0.37, 110000.0, 31000.0, 0.0003, 0.19, 0.92, 3.33, 0.74, 6.10]
        st.info("99942 Apophis — 370m wide. Closest flyby April 2029 at ~31,000 km from Earth.")
    elif "Bennu" in preset:
        d = [0.49, 101000.0, 450000.0, 0.0005, 0.20, 1.13, 6.03, 0.90, 5.36]
        st.info("101955 Bennu — 500m wide. OSIRIS-REx returned samples from it in 2023.")
    elif "TC4" in preset:
        d = [0.01, 25000.0, 50000000.0, 0.0025, 0.38, 0.97, 0.07, 0.92, 5.57]
        st.info("2012 TC4 — House-sized. Passed Earth safely at 44,000 km in 2017.")
    else:
        d = [0.10, 45000.0, 35000000.0, 0.05, 0.50, 1.50, 10.0, 0.80, 5.50]

    st.markdown("<br>", unsafe_allow_html=True)

    with st.form("predict_form"):
        st.markdown("**Physical Parameters**")
        col1, col2 = st.columns(2)
        with col1:
            dia_min = st.number_input("Min Diameter (km)",    0.0, 100.0,    float(d[0]))
            vel     = st.number_input("Velocity (km/h)",      0.0, 500000.0, float(d[1]))
            miss    = st.number_input("Miss Distance (km)",   0.0, 2e8,      float(d[2]))
        with col2:
            moi     = st.number_input("Min Orbit Intersection", 0.0, 1.0,   float(d[3]))
            ecc     = st.number_input("Eccentricity",           0.0, 1.0,   float(d[4]))
            sma     = st.number_input("Semi Major Axis (AU)",   0.0, 10.0,  float(d[5]))

        st.markdown("**Orbital Parameters**")
        col3, col4 = st.columns(2)
        with col3:
            inc  = st.number_input("Inclination (°)",        0.0, 180.0, float(d[6]))
        with col4:
            peri = st.number_input("Perihelion Distance",    0.0, 5.0,   float(d[7]))
            jti  = st.number_input("Jupiter Tisserand Inv.", 0.0, 20.0,  float(d[8]))

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("▶  RUN THREAT ANALYSIS")

    if submitted:
        # basic input validation
        if dia_min <= 0:
            st.error("Diameter must be greater than 0.")
        elif vel <= 0:
            st.error("Velocity must be greater than 0.")
        elif miss <= 0:
            st.error("Miss distance must be greater than 0.")
        else:
            row = pd.DataFrame([{
                'Est Dia in KM(min)':          dia_min,
                'Relative Velocity km per hr': vel,
                'Miss Dist.(kilometers)':      miss,
                'Minimum Orbit Intersection':  moi,
                'Eccentricity':                ecc,
                'Semi Major Axis':             sma,
                'Inclination':                 inc,
                'Perihelion Distance':         peri,
                'Jupiter Tisserand Invariant': jti,
            }])

            pred = model.predict(row)[0]
            conf = max(model.predict_proba(row)[0]) * 100

            if pred == 1:
                st.markdown(f"""
                <div class="box-danger">
                    <h3 style="color:#ff4444 !important; margin:0 0 8px 0;">⚠ POTENTIALLY HAZARDOUS</h3>
                    <p style="color:rgba(255,255,255,0.5); margin:0 0 16px 0;">
                        Meets NASA planetary defense monitoring criteria.
                    </p>
                    <p style="color:#ff4444; font-size:20px; font-family:'JetBrains Mono'; font-weight:700; margin:0;">
                        Confidence: {conf:.1f}%
                    </p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="box-safe">
                    <h3 style="color:#00cc66 !important; margin:0 0 8px 0;">✓ NON-HAZARDOUS</h3>
                    <p style="color:rgba(255,255,255,0.5); margin:0 0 16px 0;">
                        No significant Earth-impact risk in current monitoring window.
                    </p>
                    <p style="color:#00cc66; font-size:20px; font-family:'JetBrains Mono'; font-weight:700; margin:0;">
                        Confidence: {conf:.1f}%
                    </p>
                </div>""", unsafe_allow_html=True)

   
    with st.expander("ℹ️ About model accuracy"):
        st.markdown("""
        **Why is accuracy ~99%?**

        NASA officially classifies an asteroid as potentially hazardous (PHO) if:
        - Diameter > 0.14 km, AND
        - Minimum Orbit Intersection < 0.05 AU

        The model's top 2 features are exactly these two values, which means
        it is essentially re-learning the same rule NASA used to label the data.
        This is called **target leakage through definition**.

        This doesn't make the project invalid — the model genuinely works.
        But the 99% accuracy reflects the dataset's labelling pattern,
        not a hidden pattern discovered independently.

        A more challenging version: predict hazard using *only* physical
        parameters (velocity, diameter) without orbital intersection distance.
        """)


with tab2:

    h1, h2 = st.columns([5, 1])
    with h1:
        st.markdown(f"### 📡 NASA Near-Earth Object Feed · {date.today()}")
        st.markdown(
            "<p style='color:#3a7abf; font-size:12px;'>"
            "Live data from NASA JPL · Real orbital data fetched per asteroid</p>",
            unsafe_allow_html=True
        )
    with h2:
        st.image("https://upload.wikimedia.org/wikipedia/commons/e/e5/NASA_logo.svg", width=80)

    st.divider()

    api_key = st.text_input(
        "NASA API Key:",
        placeholder="Paste your key here — or type DEMO_KEY",
        help="Free key at api.nasa.gov"
    )

    if api_key and api_key.strip().upper() == "DEMO_KEY":
        st.warning(
            "⚠️ DEMO_KEY is limited to 30 requests/hour. "
            "Each asteroid needs 2 API calls (feed + orbital data), "
            "so fetching 15+ asteroids may hit the limit and return incomplete results. "
            "Get a free personal key at api.nasa.gov to avoid this."
        )

    if not api_key:
        st.info("Enter your NASA API key above to fetch live data.")

    elif st.button("📡  FETCH LIVE ASTEROID DATA"):
        today = str(date.today())
        feed_url = (
            f"https://api.nasa.gov/neo/rest/v1/feed"
            f"?start_date={today}&end_date={today}&api_key={api_key}"
        )

        with st.spinner("Connecting to NASA JPL..."):
            try:
                resp = requests.get(feed_url, timeout=10)

                if resp.status_code == 401:
                    st.error("Invalid API key. Double-check at api.nasa.gov")
                    st.stop()
                elif resp.status_code == 429:
                    st.error(
                        "Rate limit hit. "
                        "DEMO_KEY allows 30 requests/hour. "
                        "Wait an hour or use a personal key from api.nasa.gov"
                    )
                    st.stop()
                elif resp.status_code != 200:
                    st.error(f"NASA API returned status {resp.status_code}. Try again later.")
                    st.stop()

                objects = resp.json().get("near_earth_objects", {}).get(today, [])

                if not objects:
                    st.info("No close-approach objects detected today.")
                else:
                    st.success(f"✅ {len(objects)} objects detected today")

                    rows        = []
                    real_count  = 0   # how many used actual orbital data
                    fallback_count = 0  # how many fell back to averages

                    progress = st.progress(0, text="Fetching orbital data...")

                    for i, obj in enumerate(objects):
                        try:
                            neo_id    = obj['id']
                            name      = obj.get('name', 'Unknown')
                            min_d     = obj['estimated_diameter']['kilometers']['estimated_diameter_min']
                            v         = float(obj['close_approach_data'][0]['relative_velocity']['kilometers_per_hour'])
                            m         = float(obj['close_approach_data'][0]['miss_distance']['kilometers'])
                            nasa_flag = obj.get('is_potentially_hazardous_asteroid', False)

                            # fetch real orbital data for this asteroid
                            orb_url  = f"https://api.nasa.gov/neo/rest/v1/neo/{neo_id}?api_key={api_key}"
                            orb_resp = requests.get(orb_url, timeout=10)
                            orb      = {}
                            used_real = False

                            if orb_resp.status_code == 200:
                                orb       = orb_resp.json().get('orbital_data', {})
                                used_real = True
                                real_count += 1
                            else:
                                fallback_count += 1

                            # use real values where available, average as fallback
                            ecc  = float(orb.get('eccentricity',                0.50))
                            sma  = float(orb.get('semi_major_axis',             1.50))
                            inc  = float(orb.get('inclination',                 10.0))
                            moi  = float(orb.get('minimum_orbit_intersection',  0.05))
                            peri = float(orb.get('perihelion_distance',         0.80))
                            jti  = float(orb.get('jupiter_tisserand_invariant', 5.50))

                            row = pd.DataFrame([{
                                'Est Dia in KM(min)':          min_d,
                                'Relative Velocity km per hr': v,
                                'Miss Dist.(kilometers)':      m,
                                'Minimum Orbit Intersection':  moi,
                                'Eccentricity':                ecc,
                                'Semi Major Axis':             sma,
                                'Inclination':                 inc,
                                'Perihelion Distance':         peri,
                                'Jupiter Tisserand Invariant': jti,
                            }])

                            pred = model.predict(row)[0]
                            conf = max(model.predict_proba(row)[0]) * 100

                            rows.append({
                                "Name":            name,
                                "Diameter (km)":   f"{min_d:.3f}",
                                "Velocity (km/h)": f"{v:,.0f}",
                                "Miss Dist (km)":  f"{m:,.0f}",
                                "NASA Flag":       "⚠ PHO" if nasa_flag else "✓ Safe",
                                "AI Verdict":      "⚠ HAZARDOUS" if pred else "✓ SAFE",
                                "Confidence":      f"{conf:.1f}%",
                                "Orbital Data":    "✓ Real" if used_real else "~ Avg",
                            })

                        except Exception:
                            fallback_count += 1
                            continue

                        progress.progress(
                            (i + 1) / len(objects),
                            text=f"Processing {i+1}/{len(objects)}..."
                        )

                    progress.empty()

                    # real vs fallback summary
                    col_r, col_f = st.columns(2)
                    col_r.metric("✓ Real orbital data", real_count)
                    col_f.metric("~ Used average fallback", fallback_count)

                    if fallback_count > 0:
                        st.caption(
                            f"⚠️ {fallback_count} asteroid(s) used average orbital values "
                            "because the individual lookup failed (likely rate limit). "
                            "Their AI predictions may be less accurate."
                        )

                    if rows:
                        st.dataframe(
                            pd.DataFrame(rows),
                            use_container_width=True,
                            hide_index=True
                        )

            except requests.exceptions.Timeout:
                st.error("Connection timed out. NASA servers may be slow — try again.")
            except Exception as e:
                st.error(f"Something went wrong: {e}")