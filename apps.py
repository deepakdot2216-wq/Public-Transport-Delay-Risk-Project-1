from datetime import datetime
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bus Delay Intelligence Pro",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. LOAD TRAINED MODEL & METADATA
# ==========================================


@st.cache_resource
def load_artifacts():
    model = joblib.load("delay_risk_model.pkl")
    features = list(joblib.load("feature_columns.pkl"))
    return model, features


try:
    model, features = load_artifacts()
except Exception as exc:
    st.error(f"Failed to load model artifacts (`delay_risk_model.pkl` / `feature_columns.pkl`): {exc}")
    st.stop()

# ==========================================
# 3. CUSTOM GLASSMORPHIC CSS & TYPOGRAPHY
# ==========================================

st.html("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background-color: #060d18;
    background-image:
        radial-gradient(at 10% 8%, rgba(6, 182, 212, 0.15) 0px, transparent 42%),
        radial-gradient(at 90% 15%, rgba(37, 99, 235, 0.14) 0px, transparent 45%),
        radial-gradient(at 50% 92%, rgba(16, 185, 129, 0.08) 0px, transparent 50%);
    color: #e2e8f0;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(8, 17, 30, 0.94);
    backdrop-filter: blur(16px);
    border-right: 1px solid rgba(56, 189, 248, 0.18);
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {
    color: #67e8f9 !important;
}

/* Status Pill */
@keyframes pulse-ring {
    0% { transform: scale(0.85); opacity: 0.9; }
    70% { transform: scale(1.85); opacity: 0; }
    100% { transform: scale(1.85); opacity: 0; }
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: #6ee7b7;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
}

.status-dot {
    position: relative;
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
}

.status-dot::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 50%;
    background: #10b981;
    animation: pulse-ring 1.8s infinite ease-out;
}

/* Hero Header */
.hero-card {
    background: linear-gradient(135deg, rgba(14, 34, 58, 0.88), rgba(7, 74, 94, 0.72), rgba(15, 42, 74, 0.88));
    backdrop-filter: blur(14px);
    border: 1px solid rgba(103, 232, 249, 0.28);
    border-radius: 20px;
    padding: 26px 32px;
    margin-bottom: 20px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.35);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
}

.hero-title {
    font-size: 32px;
    font-weight: 800;
    margin: 0 0 6px 0;
    background: linear-gradient(90deg, #ffffff, #a5f3fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: #cbd5e1;
    font-size: 14.5px;
    margin: 0 0 12px 0;
}

.hero-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}

.hero-tag {
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #bae6fd;
    padding: 4px 11px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
}

/* KPI Strip */
.kpi-card {
    background: rgba(15, 29, 48, 0.75);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 15px;
    padding: 16px 18px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
}

.kpi-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 5px;
    font-weight: 700;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 22px;
    font-weight: 700;
    color: #67e8f9;
    margin-bottom: 3px;
}

.kpi-sub {
    font-size: 11.5px;
    color: #64748b;
}

/* Containers & Inputs */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(13, 26, 44, 0.74);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 18px;
    padding: 6px;
}

div[data-baseweb="select"] > div {
    background-color: #0f2036 !important;
    border-color: rgba(56, 189, 248, 0.3) !important;
    border-radius: 10px !important;
}

div[data-testid="stNumberInput"] input {
    background-color: #0f2036 !important;
    color: #f8fafc !important;
    border-radius: 10px !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #06b6d4, #2563eb);
    color: white;
    border: 1px solid rgba(103, 232, 249, 0.4);
    border-radius: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
    min-height: 44px;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #22d3ee, #3b82f6);
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(34, 211, 238, 0.35);
    color: white;
}

/* Dispatch Ticket */
.dispatch-card {
    background: linear-gradient(160deg, rgba(16, 33, 56, 0.92), rgba(10, 22, 38, 0.96));
    border: 1px solid rgba(103, 232, 249, 0.25);
    border-radius: 15px;
    padding: 18px;
}

.dispatch-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px dashed rgba(148, 163, 184, 0.25);
    padding-bottom: 10px;
    margin-bottom: 14px;
}

.dispatch-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
}

.dispatch-item {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 11px;
    padding: 10px 12px;
}

.dispatch-item-label {
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 3px;
}

.dispatch-item-val {
    font-size: 14.5px;
    font-weight: 700;
    color: #f1f5f9;
}

.badge-warn {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(251, 191, 36, 0.4);
    color: #fcd34d;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
}

.badge-danger {
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(251, 113, 133, 0.45);
    color: #fda4af;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
}

/* Risk Result Cards */
.risk-banner-high {
    background: linear-gradient(135deg, rgba(88, 22, 42, 0.92), rgba(127, 29, 46, 0.88));
    border: 1px solid #fb7185;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 10px 28px rgba(244, 63, 94, 0.22);
}

.risk-banner-mod {
    background: linear-gradient(135deg, rgba(92, 54, 14, 0.92), rgba(120, 72, 18, 0.88));
    border: 1px solid #fbbf24;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 10px 28px rgba(245, 158, 11, 0.2);
}

.risk-banner-low {
    background: linear-gradient(135deg, rgba(13, 66, 56, 0.92), rgba(17, 94, 80, 0.88));
    border: 1px solid #34d399;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 10px 28px rgba(16, 185, 129, 0.2);
}

.risk-banner-high h2, .risk-banner-mod h2, .risk-banner-low h2 {
    color: #ffffff;
    font-size: 23px;
    font-weight: 800;
    margin: 0 0 6px 0;
}

.risk-banner-high p, .risk-banner-mod p, .risk-banner-low p {
    color: #f1f5f9;
    font-size: 14px;
    margin: 0;
    line-height: 1.5;
}

/* Heatmap Table */
.heatmap-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 6px;
    font-size: 13px;
}

.heatmap-table th {
    color: #94a3b8;
    font-weight: 700;
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.05em;
    padding: 8px;
    text-align: center;
}

.heatmap-table td.row-label {
    color: #e2e8f0;
    font-weight: 700;
    text-align: left;
    padding: 10px 12px;
    background: rgba(15, 23, 42, 0.7);
    border-radius: 8px;
}

.heatmap-cell {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    text-align: center;
    padding: 10px 8px;
    border-radius: 8px;
    color: #f8fafc;
}

/* Sidebar Box */
.side-card {
    background: rgba(15, 29, 48, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 11px;
    padding: 10px 13px;
    margin-bottom: 9px;
}

.side-card small {
    color: #94a3b8;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    display: block;
}

.side-card strong {
    color: #e2e8f0;
    font-size: 13.5px;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    color: #94a3b8 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #67e8f9 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    padding: 20px;
    font-size: 12.5px;
    background: rgba(13, 26, 44, 0.75);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 16px;
    margin-top: 28px;
}

.footer h4 {
    color: #67e8f9;
    font-size: 17px;
    margin: 0 0 5px 0;
}
</style>
""")

# ==========================================
# 4. CORE ML & ANALYTICS ENGINE
# ==========================================

BOROUGHS = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
RUN_TYPES = ["AM Run", "PM Run"]
INCIDENT_TYPES = ["Breakdown", "Running Late"]
SCHOOL_TYPES = ["School-Age", "Pre-K"]


def get_estimator_info(ml_model):
    """Extract underlying estimator class name and feature importances/coefficients if available."""
    estimator = ml_model.steps[-1][1] if hasattr(ml_model, "steps") else ml_model
    algo_name = type(estimator).__name__
    importances = None

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)

    return algo_name, importances


def predict_batch_probabilities(df_raw: pd.DataFrame) -> np.ndarray:
    """Encode raw incident records, align to training schema, and return High-Risk probabilities."""
    encoded = pd.get_dummies(df_raw)
    aligned = encoded.reindex(columns=features, fill_value=0)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(aligned)
        classes = list(model.classes_)
        if 1 in classes:
            return probs[:, classes.index(1)].astype(float)
        return probs[:, -1].astype(float)

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(aligned), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))

    return np.asarray(model.predict(aligned), dtype=float)


def classify_risk_tier(prob: float, high_threshold: float):
    """Map continuous risk probability into operational tiers based on dispatcher threshold."""
    moderate_threshold = max(0.15, high_threshold * 0.65)
    if prob >= high_threshold:
        return "HIGH RISK", "#fb7185", "risk-banner-high"
    if prob >= moderate_threshold:
        return "ELEVATED", "#fbbf24", "risk-banner-mod"
    return "LOW RISK", "#34d399", "risk-banner-low"


def compute_local_sensitivity(run_val, boro_val, break_val, school_val, students_val):
    """Perturb each feature independently to measure local impact on delay probability."""
    base_df = pd.DataFrame([{
        "Run_Type": run_val,
        "Boro": boro_val,
        "Breakdown_or_Running_Late": break_val,
        "School_Age_or_PreK": school_val,
        "Number_Of_Students_On_The_Bus": students_val,
    }])
    base_prob = float(predict_batch_probabilities(base_df)[0])

    scenarios = []

    # 1. Flip Run Type
    alt_run = "PM Run" if run_val == "AM Run" else "AM Run"
    scenarios.append(("Schedule Window", f"Switch to {alt_run}", {
        **base_df.iloc[0].to_dict(), "Run_Type": alt_run
    }))

    # 2. Flip Incident Type
    alt_break = "Running Late" if break_val == "Breakdown" else "Breakdown"
    scenarios.append(("Incident Category", f"Switch to {alt_break}", {
        **base_df.iloc[0].to_dict(), "Breakdown_or_Running_Late": alt_break
    }))

    # 3. Flip School Category
    alt_school = "Pre-K" if school_val == "School-Age" else "School-Age"
    scenarios.append(("School Division", f"Switch to {alt_school}", {
        **base_df.iloc[0].to_dict(), "School_Age_or_PreK": alt_school
    }))

    # 4. Passenger Load (+25 students vs 0 students)
    high_load = min(1000, students_val + 25)
    scenarios.append(("Higher Occupancy", f"Increase to {high_load} students", {
        **base_df.iloc[0].to_dict(), "Number_Of_Students_On_The_Bus": high_load
    }))

    # 5. Best vs Worst Borough benchmark
    boro_df = pd.DataFrame([{**base_df.iloc[0].to_dict(), "Boro": b} for b in BOROUGHS])
    boro_probs = predict_batch_probabilities(boro_df)
    max_boro_idx = int(np.argmax(boro_probs))
    min_boro_idx = int(np.argmin(boro_probs))

    if BOROUGHS[max_boro_idx] != boro_val:
        scenarios.append(("Peak Risk Borough", f"Relocate to {BOROUGHS[max_boro_idx]}", {
            **base_df.iloc[0].to_dict(), "Boro": BOROUGHS[max_boro_idx]
        }))
    if BOROUGHS[min_boro_idx] != boro_val:
        scenarios.append(("Lowest Risk Borough", f"Relocate to {BOROUGHS[min_boro_idx]}", {
            **base_df.iloc[0].to_dict(), "Boro": BOROUGHS[min_boro_idx]
        }))

    test_df = pd.DataFrame([s[2] for s in scenarios])
    alt_probs = predict_batch_probabilities(test_df)

    results = []
    for (factor, action, _), alt_p in zip(scenarios, alt_probs):
        delta_pct = (float(alt_p) - base_prob) * 100.0
        results.append({
            "Factor": factor,
            "Counterfactual Scenario": action,
            "New Risk (%)": round(float(alt_p) * 100.0, 1),
            "Delta (%)": round(delta_pct, 1),
        })

    return base_prob, pd.DataFrame(results)


def render_svg_gauge(prob_pct: float, threshold_pct: float, stroke_color: str):
    """Render a crisp, dependency-free SVG radial semi-circle gauge."""
    clamped = max(0.0, min(100.0, prob_pct))
    # Arc length for radius 80 semi-circle = pi * 80 ≈ 251.33
    arc_len = 251.33
    dash_offset = arc_len * (1.0 - clamped / 100.0)

    # Threshold marker angle (-180 deg to 0 deg)
    angle_rad = np.pi * (1.0 - threshold_pct / 100.0)
    tx = 110 + 80 * np.cos(angle_rad)
    ty = 105 - 80 * np.sin(angle_rad)

    st.html(f"""
    <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; padding:8px 0;">
        <svg width="240" height="135" viewBox="0 0 220 125">
            <defs>
                <filter id="glow" x="-20%" y="-20%" width="140%" height="140%">
                    <feGaussianBlur stdDeviation="3" result="blur" />
                    <feComposite in="SourceGraphic" in2="blur" operator="over" />
                </filter>
            </defs>
            <!-- Background Track -->
            <path d="M 30 105 A 80 80 0 0 1 190 105"
                  fill="none" stroke="rgba(148, 163, 184, 0.2)" stroke-width="16" stroke-linecap="round" />
            <!-- Active Risk Arc -->
            <path d="M 30 105 A 80 80 0 0 1 190 105"
                  fill="none" stroke="{stroke_color}" stroke-width="16" stroke-linecap="round"
                  stroke-dasharray="{arc_len}" stroke-dashoffset="{dash_offset:.2f}"
                  filter="url(#glow)" />
            <!-- Alert Threshold Pin -->
            <circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.5" fill="#67e8f9" stroke="#060d18" stroke-width="2" />
            <!-- Center Readout -->
            <text x="110" y="86" text-anchor="middle" fill="#f8fafc"
                  font-family="JetBrains Mono, monospace" font-size="28" font-weight="700">
                {clamped:.1f}%
            </text>
            <text x="110" y="106" text-anchor="middle" fill="#94a3b8"
                  font-family="Plus Jakarta Sans, sans-serif" font-size="10.5" font-weight="700" letter-spacing="1">
                DELAY PROBABILITY
            </text>
        </svg>
        <div style="font-size:11.5px; color:#94a3b8; margin-top:-4px;">
            Cyan marker indicates active alert threshold (<strong style="color:#67e8f9;">{threshold_pct:.0f}%</strong>)
        </div>
    </div>
    """)


# ==========================================
# 5. SESSION STATE & PRESETS
# ==========================================

if "run_type_input" not in st.session_state:
    st.session_state.run_type_input = "AM Run"
if "boro_input" not in st.session_state:
    st.session_state.boro_input = "Bronx"
if "breakdown_input" not in st.session_state:
    st.session_state.breakdown_input = "Breakdown"
if "school_age_input" not in st.session_state:
    st.session_state.school_age_input = "School-Age"
if "students_input" not in st.session_state:
    st.session_state.students_input = 24
if "audit_log" not in st.session_state:
    st.session_state.audit_log = []


def apply_preset(r_type, b_name, inc_type, s_age, stud_cnt):
    st.session_state.run_type_input = r_type
    st.session_state.boro_input = b_name
    st.session_state.breakdown_input = inc_type
    st.session_state.school_age_input = s_age
    st.session_state.students_input = stud_cnt


# ==========================================
# 6. SIDEBAR CONTROLS
# ==========================================

algo_name, model_importances = get_estimator_info(model)

with st.sidebar:
    st.markdown("## 🚌 Bus Intelligence")
    st.caption("Predictive Fleet Operations Suite")

    st.html("""
    <div style="margin: 8px 0 14px 0;">
        <span class="status-pill"><span class="status-dot"></span> ENGINE ONLINE</span>
    </div>
    """)

    st.markdown("### 🎛️ Decision Calibration")
    alert_threshold = st.slider(
        "High-Risk Alert Threshold (%)",
        min_value=15,
        max_value=85,
        value=50,
        step=5,
        help="Adjusts the probability cutoff used to trigger High-Risk dispatch alerts.",
    ) / 100.0

    st.divider()
    st.markdown("### ⚙️ Model Telemetry")

    st.html(f"""
    <div class="side-card">
        <small>Active Estimator</small>
        <strong>{algo_name}</strong>
    </div>
    <div class="side-card">
        <small>Encoded Feature Space</small>
        <strong>{len(features)} Input Columns</strong>
    </div>
    <div class="side-card">
        <small>Training Dataset</small>
        <strong>NYC Bus Breakdown & Delays</strong>
    </div>
    """)

    st.divider()
    st.markdown("### 👨‍💻 Credits")
    st.html("""
    <div class="side-card">
        <small>Lead Developer</small>
        <strong>Deepak Prajapati</strong>
    </div>
    """)
    st.caption("Version 3.0 • Zero-Dependency Pro UI")

# ==========================================
# 7. DASHBOARD HEADER & KPI STRIP
# ==========================================

st.html("""
<div class="hero-card">
    <div>
        <h1 class="hero-title">🚌 Bus Delay Intelligence Pro</h1>
        <p class="hero-sub">
            Real-time delay risk scoring, local feature explainability, network hotspot simulation, and batch fleet triage.
        </p>
        <div class="hero-tags">
            <span class="hero-tag">📍 NYC 5 Boroughs</span>
            <span class="hero-tag">🧠 Counterfactual Explainability</span>
            <span class="hero-tag">🗺️ Hotspot Matrix</span>
            <span class="hero-tag">📂 Batch Fleet Scoring</span>
        </div>
    </div>
    <div>
        <span class="status-pill"><span class="status-dot"></span> REAL-TIME INFERENCE</span>
    </div>
</div>
""")

st.html(f"""
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 22px;">
    <div class="kpi-card">
        <div class="kpi-label">Estimator Engine</div>
        <div class="kpi-value">{algo_name}</div>
        <div class="kpi-sub">Loaded from delay_risk_model.pkl</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Alert Threshold</div>
        <div class="kpi-value">{alert_threshold * 100:.0f}%</div>
        <div class="kpi-sub">Calibrated via sidebar control</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Model Features</div>
        <div class="kpi-value">{len(features)}</div>
        <div class="kpi-sub">One-hot aligned schema</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Session Evaluations</div>
        <div class="kpi-value">{len(st.session_state.audit_log)}</div>
        <div class="kpi-sub">Logged in active dispatch session</div>
    </div>
</div>
""")

# ==========================================
# 8. MULTI-MODULE OPERATIONAL WORKSPACE
# ==========================================

tab_live, tab_matrix, tab_batch, tab_diag = st.tabs([
    "🎯 Live Telemetry & Explainability",
    "🗺️ Network Hotspot Matrix",
    "📂 Batch Fleet CSV Scorer",
    "🧾 Audit Log & Model Diagnostics",
])

# ------------------------------------------
# TAB 1: LIVE TELEMETRY & EXPLAINABILITY
# ------------------------------------------
with tab_live:
    # Quick Scenario Presets
    st.markdown("**⚡ Quick Dispatch Scenarios**")
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("🚨 Rush Hour Mechanical Breakdown", use_container_width=True):
            apply_preset("AM Run", "Bronx", "Breakdown", "School-Age", 42)
    with p2:
        if st.button("🕒 Afternoon Pre-K Running Late", use_container_width=True):
            apply_preset("PM Run", "Brooklyn", "Running Late", "Pre-K", 16)
    with p3:
        if st.button("✅ Light-Load Staten Island Run", use_container_width=True):
            apply_preset("AM Run", "Staten Island", "Running Late", "School-Age", 8)

    st.write("")
    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("📋 Incident Telemetry Input")
            st.caption("Adjust parameters below—risk score, gauge, and sensitivity insights update automatically.")

            c1, c2 = st.columns(2)
            with c1:
                run_type = st.selectbox("🕒 Run Type", RUN_TYPES, key="run_type_input")
                boro = st.selectbox("📍 Borough", BOROUGHS, key="boro_input")
                breakdown = st.selectbox("⚙️ Incident Type", INCIDENT_TYPES, key="breakdown_input")

            with c2:
                school_age = st.selectbox("🏫 School Category", SCHOOL_TYPES, key="school_age_input")
                students = st.number_input(
                    "👥 Students on Board",
                    min_value=0,
                    max_value=1000,
                    step=1,
                    key="students_input",
                )

            st.write("")
            log_clicked = st.button("📌 RECORD INCIDENT TO DISPATCH AUDIT LOG", use_container_width=True)

        # Live Dispatch Ticket Card
        badge_class = "badge-danger" if breakdown == "Breakdown" else "badge-warn"
        load_tag = (
            "High Occupancy" if students >= 35 else ("Moderate Load" if students >= 15 else "Light Load")
        )

        st.html(f"""
        <div class="dispatch-card" style="margin-top:12px;">
            <div class="dispatch-header">
                <div>
                    <span style="font-size: 11px; color: #94a3b8; font-weight: 700;">ACTIVE DISPATCH TELEMETRY</span>
                    <div style="font-size: 17px; font-weight: 800; color: #67e8f9;">{boro} • {run_type}</div>
                </div>
                <span class="{badge_class}">{breakdown.upper()}</span>
            </div>
            <div class="dispatch-grid">
                <div class="dispatch-item">
                    <div class="dispatch-item-label">Operating Borough</div>
                    <div class="dispatch-item-val">📍 {boro}</div>
                </div>
                <div class="dispatch-item">
                    <div class="dispatch-item-label">Schedule Window</div>
                    <div class="dispatch-item-val">🕒 {run_type}</div>
                </div>
                <div class="dispatch-item">
                    <div class="dispatch-item-label">School Division</div>
                    <div class="dispatch-item-val">🏫 {school_age}</div>
                </div>
                <div class="dispatch-item">
                    <div class="dispatch-item-label">Passenger Count</div>
                    <div class="dispatch-item-val" style="font-family: 'JetBrains Mono', monospace;">
                        👥 {students} <span style="font-size: 11px; color: #67e8f9; font-weight: 500;">({load_tag})</span>
                    </div>
                </div>
            </div>
        </div>
        """)

    # Live Inference & Sensitivity
    prob, sensitivity_df = compute_local_sensitivity(run_type, boro, breakdown, school_age, students)
    tier_label, tier_color, banner_class = classify_risk_tier(prob, alert_threshold)

    if log_clicked:
        st.session_state.audit_log.insert(0, {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Borough": boro,
            "Run_Type": run_type,
            "Incident": breakdown,
            "Division": school_age,
            "Students": students,
            "Risk_Prob (%)": round(prob * 100, 1),
            "Classification": tier_label,
        })
        st.toast("Incident logged to Session Audit Trail.", icon="✅")

    with right_col:
        with st.container(border=True):
            st.subheader("🎯 Real-Time Risk Assessment")
            render_svg_gauge(prob * 100.0, alert_threshold * 100.0, tier_color)

            if tier_label == "HIGH RISK":
                st.html(f"""
                <div class="{banner_class}">
                    <h2>⚠️ {tier_label} ({prob * 100:.1f}%)</h2>
                    <p>
                        Exceeds the {alert_threshold * 100:.0f}% dispatch threshold. Escalate to regional
                        coordinator, verify GPS telemetry, and stage a relief vehicle if unresolved.
                    </p>
                </div>
                """)
            elif tier_label == "ELEVATED":
                st.html(f"""
                <div class="{banner_class}">
                    <h2>⚡ {tier_label} RISK ({prob * 100:.1f}%)</h2>
                    <p>
                        Approaching alert threshold. Maintain active telemetry watch and alert school
                        liaison of potential schedule slippage.
                    </p>
                </div>
                """)
            else:
                st.html(f"""
                <div class="{banner_class}">
                    <h2>✅ {tier_label} ({prob * 100:.1f}%)</h2>
                    <p>
                        Below alert threshold. Continue routine route monitoring under standard
                        operating protocols.
                    </p>
                </div>
                """)

        # Passenger Load Sensitivity Strip
        with st.container(border=True):
            st.markdown("**📈 Passenger Load Risk Curve (0 → 80 Students)**")
            load_steps = [0, 10, 20, 30, 45, 60, 80]
            curve_df = pd.DataFrame([{
                "Run_Type": run_type,
                "Boro": boro,
                "Breakdown_or_Running_Late": breakdown,
                "School_Age_or_PreK": school_age,
                "Number_Of_Students_On_The_Bus": s,
            } for s in load_steps])
            curve_probs = predict_batch_probabilities(curve_df) * 100.0
            chart_data = pd.DataFrame({"Students": load_steps, "Delay Risk (%)": np.round(curve_probs, 1)}).set_index("Students")
            st.line_chart(chart_data, height=160, color="#22d3ee")

    # Counterfactual / What-If Explainability Table
    st.write("")
    with st.container(border=True):
        st.subheader("🧠 Local Explainability: What-If Factor Sensitivity")
        st.caption(
            "Shows how altering a single variable from the current incident shifts the model's predicted delay probability."
        )

        cols_html = ""
        for _, row in sensitivity_df.iterrows():
            delta = row["Delta (%)"]
            sign = "+" if delta > 0 else ""
            d_color = "#fb7185" if delta > 0.5 else ("#34d399" if delta < -0.5 else "#94a3b8")
            cols_html += f"""
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(148,163,184,0.18); border-radius:12px; padding:14px;">
                <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700;">{row['Factor']}</div>
                <div style="font-size:14px; font-weight:700; color:#f1f5f9; margin:4px 0 8px 0;">{row['Counterfactual Scenario']}</div>
                <div style="display:flex; justify-content:space-between; align-items:baseline;">
                    <span style="font-family:'JetBrains Mono',monospace; font-size:16px; font-weight:700; color:#67e8f9;">
                        {row['New Risk (%)']:.1f}%
                    </span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:13px; font-weight:700; color:{d_color};">
                        {sign}{delta:.1f}%
                    </span>
                </div>
            </div>
            """

        st.html(f"""
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;">
            {cols_html}
        </div>
        """)


# ------------------------------------------
# TAB 2: NETWORK HOTSPOT MATRIX
# ------------------------------------------
with tab_matrix:
    with st.container(border=True):
        st.subheader("🗺️ Cross-Borough Delay Risk Heatmap")
        st.caption(
            "Simulates delay probability across all 5 NYC boroughs and all schedule/incident combinations simultaneously."
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            matrix_school = st.selectbox("🏫 Filter School Division", SCHOOL_TYPES, key="matrix_school")
        with m_col2:
            matrix_students = st.slider("👥 Simulated Passenger Load", 0, 100, 25, key="matrix_students")

        combos = [
            ("AM Run", "Breakdown"),
            ("PM Run", "Breakdown"),
            ("AM Run", "Running Late"),
            ("PM Run", "Running Late"),
        ]

        header_cells = "".join([f"<th>{r}<br><span style='color:#67e8f9;'>{inc}</span></th>" for r, inc in combos])
        body_rows = ""

        for b_name in BOROUGHS:
            row_df = pd.DataFrame([{
                "Run_Type": r,
                "Boro": b_name,
                "Breakdown_or_Running_Late": inc,
                "School_Age_or_PreK": matrix_school,
                "Number_Of_Students_On_The_Bus": matrix_students,
            } for r, inc in combos])

            row_probs = predict_batch_probabilities(row_df) * 100.0
            cells_html = ""
            for p_val in row_probs:
                if p_val >= alert_threshold * 100.0:
                    bg = "rgba(244, 63, 94, 0.35)"
                    border = "1px solid rgba(251, 113, 133, 0.6)"
                elif p_val >= alert_threshold * 65.0:
                    bg = "rgba(245, 158, 11, 0.28)"
                    border = "1px solid rgba(251, 191, 36, 0.5)"
                else:
                    bg = "rgba(16, 185, 129, 0.24)"
                    border = "1px solid rgba(52, 211, 153, 0.45)"

                cells_html += f"""
                <td>
                    <div class="heatmap-cell" style="background:{bg}; border:{border};">
                        {p_val:.1f}%
                    </div>
                </td>
                """

            body_rows += f"""
            <tr>
                <td class="row-label">📍 {b_name}</td>
                {cells_html}
            </tr>
            """

        st.html(f"""
        <div style="overflow-x:auto; margin-top:10px;">
            <table class="heatmap-table">
                <thead>
                    <tr>
                        <th style="text-align:left;">Borough</th>
                        {header_cells}
                    </tr>
                </thead>
                <tbody>
                    {body_rows}
                </tbody>
            </table>
        </div>
        """)


# ------------------------------------------
# TAB 3: BATCH FLEET CSV SCORER
# ------------------------------------------
with tab_batch:
    with st.container(border=True):
        st.subheader("📂 Batch Fleet Incident Scoring")
        st.caption(
            "Upload a CSV file containing multiple active bus reports to score and prioritize your fleet in bulk."
        )

        sample_df = pd.DataFrame([
            {"Run_Type": "AM Run", "Boro": "Bronx", "Breakdown_or_Running_Late": "Breakdown", "School_Age_or_PreK": "School-Age", "Number_Of_Students_On_The_Bus": 38},
            {"Run_Type": "PM Run", "Boro": "Brooklyn", "Breakdown_or_Running_Late": "Running Late", "School_Age_or_PreK": "Pre-K", "Number_Of_Students_On_The_Bus": 14},
            {"Run_Type": "AM Run", "Boro": "Queens", "Breakdown_or_Running_Late": "Breakdown", "School_Age_or_PreK": "School-Age", "Number_Of_Students_On_The_Bus": 29},
            {"Run_Type": "PM Run", "Boro": "Manhattan", "Breakdown_or_Running_Late": "Running Late", "School_Age_or_PreK": "School-Age", "Number_Of_Students_On_The_Bus": 22},
            {"Run_Type": "AM Run", "Boro": "Staten Island", "Breakdown_or_Running_Late": "Running Late", "School_Age_or_PreK": "Pre-K", "Number_Of_Students_On_The_Bus": 9},
        ])

        dl_col, up_col = st.columns([1, 2])
        with dl_col:
            st.download_button(
                label="⬇️ Download Sample CSV Template",
                data=sample_df.to_csv(index=False).encode("utf-8"),
                file_name="sample_bus_incidents.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with up_col:
            uploaded_file = st.file_uploader("Upload Fleet Incident CSV", type=["csv"], label_visibility="collapsed")

        required_cols = [
            "Run_Type",
            "Boro",
            "Breakdown_or_Running_Late",
            "School_Age_or_PreK",
            "Number_Of_Students_On_The_Bus",
        ]

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                missing_cols = [c for c in required_cols if c not in batch_df.columns]

                if missing_cols:
                    st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
                else:
                    batch_probs = predict_batch_probabilities(batch_df[required_cols])
                    scored_df = batch_df.copy()
                    scored_df["Delay_Risk_Prob"] = np.round(batch_probs * 100.0, 1)
                    scored_df["Risk_Tier"] = [
                        classify_risk_tier(p, alert_threshold)[0] for p in batch_probs
                    ]
                    scored_df = scored_df.sort_values("Delay_Risk_Prob", ascending=False).reset_index(drop=True)

                    high_cnt = int((scored_df["Risk_Tier"] == "HIGH RISK").sum())
                    elev_cnt = int((scored_df["Risk_Tier"] == "ELEVATED").sum())
                    low_cnt = int((scored_df["Risk_Tier"] == "LOW RISK").sum())

                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Total Fleet Reports", len(scored_df))
                    k2.metric("High Risk Alerts", high_cnt)
                    k3.metric("Elevated Watch", elev_cnt)
                    k4.metric("Low Risk", low_cnt)

                    st.dataframe(
                        scored_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Delay_Risk_Prob": st.column_config.ProgressColumn(
                                "Delay Risk (%)",
                                format="%.1f%%",
                                min_value=0,
                                max_value=100,
                            ),
                        },
                    )

                    st.download_button(
                        label="📥 Export Prioritized Dispatch CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="scored_fleet_dispatch.csv",
                        mime="text/csv",
                    )
            except Exception as err:
                st.error(f"Error processing CSV file: {err}")


# ------------------------------------------
# TAB 4: AUDIT LOG & MODEL DIAGNOSTICS
# ------------------------------------------
with tab_diag:
    d_left, d_right = st.columns([1.15, 0.85], gap="large")

    with d_left:
        with st.container(border=True):
            st.subheader("🧾 Session Dispatch Audit Log")
            st.caption("Tracks incidents explicitly recorded during this browser session.")

            if st.session_state.audit_log:
                log_df = pd.DataFrame(st.session_state.audit_log)
                st.dataframe(log_df, use_container_width=True, hide_index=True)

                b1, b2 = st.columns(2)
                with b1:
                    st.download_button(
                        "📥 Export Audit Log (CSV)",
                        data=log_df.to_csv(index=False).encode("utf-8"),
                        file_name="dispatch_audit_log.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with b2:
                    if st.button("🗑️ Clear Audit Log", use_container_width=True):
                        st.session_state.audit_log = []
                        st.rerun()
            else:
                st.info(
                    "No incidents logged yet. Use **Record Incident to Dispatch Audit Log** in the first tab to save assessments."
                )

    with d_right:
        with st.container(border=True):
            st.subheader("🔬 Model Feature Importance")
            st.caption(f"Inspecting learned feature weights from `{algo_name}`")

            if model_importances is not None and len(model_importances) == len(features):
                imp_df = pd.DataFrame({
                    "Feature": features,
                    "Weight": model_importances,
                }).sort_values("Weight", ascending=False)

                st.dataframe(
                    imp_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Weight": st.column_config.ProgressColumn(
                            "Relative Importance",
                            format="%.4f",
                            min_value=0.0,
                            max_value=float(imp_df["Weight"].max()) or 1.0,
                        )
                    },
                )
            else:
                st.write("**Expected Model Input Columns (`feature_columns.pkl`):**")
                st.dataframe(
                    pd.DataFrame({"Encoded Column": features}),
                    use_container_width=True,
                    hide_index=True,
                )

# ==========================================
# 9. FOOTER
# ==========================================

st.html("""
<div class="footer">
    <h4>🚌 Public Transport Delay Risk Prediction System</h4>
    <p>Supervised Machine Learning • Real-Time Telemetry • Counterfactual Explainability</p>
    <p>Developed by <strong>Deepak Prajapati</strong> | Version 3.0</p>
</div>
""")
