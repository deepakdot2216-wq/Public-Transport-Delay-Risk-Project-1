import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bus Delay Intelligence",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================


@st.cache_resource
def load_model():
    model = joblib.load("delay_risk_model.pkl")
    features = joblib.load("feature_columns.pkl")
    return model, features


model, features = load_model()

# ==========================================
# 3. CUSTOM GLASSMORPHIC CSS & FONTS
# ==========================================

st.html("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>
/* Global Typography & Ambient Background */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background-color: #060d18;
    background-image:
        radial-gradient(at 12% 10%, rgba(6, 182, 212, 0.14) 0px, transparent 45%),
        radial-gradient(at 88% 18%, rgba(37, 99, 235, 0.14) 0px, transparent 45%),
        radial-gradient(at 50% 90%, rgba(16, 185, 129, 0.08) 0px, transparent 50%);
    color: #e2e8f0;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1420px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background: rgba(9, 18, 32, 0.92);
    backdrop-filter: blur(16px);
    border-right: 1px solid rgba(56, 189, 248, 0.18);
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {
    color: #67e8f9 !important;
}

/* Pulsing Online Dot */
@keyframes pulse-ring {
    0% { transform: scale(0.85); opacity: 0.9; }
    70% { transform: scale(1.8); opacity: 0; }
    100% { transform: scale(1.8); opacity: 0; }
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
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.05em;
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

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(14, 34, 58, 0.85), rgba(7, 74, 94, 0.72), rgba(15, 42, 74, 0.85));
    backdrop-filter: blur(14px);
    border: 1px solid rgba(103, 232, 249, 0.28);
    border-radius: 22px;
    padding: 30px 34px;
    margin-bottom: 22px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.35);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 20px;
}

.hero-title {
    font-size: 34px;
    font-weight: 800;
    margin: 0 0 8px 0;
    background: linear-gradient(90deg, #ffffff, #a5f3fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: #cbd5e1;
    font-size: 15px;
    margin: 0 0 14px 0;
}

.hero-tags {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.hero-tag {
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #bae6fd;
    padding: 4px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    font-weight: 600;
}

/* Custom KPI Strip Cards */
.kpi-card {
    background: rgba(15, 29, 48, 0.72);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 16px;
    padding: 18px 20px;
    transition: transform 0.2s ease, border-color 0.2s ease;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
}

.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(103, 232, 249, 0.55);
}

.kpi-label {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 6px;
    font-weight: 700;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 24px;
    font-weight: 700;
    color: #67e8f9;
    margin-bottom: 4px;
}

.kpi-sub {
    font-size: 12px;
    color: #64748b;
}

/* Container Borders */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(13, 26, 44, 0.72);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 18px;
    padding: 6px;
}

/* Inputs */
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

/* Primary CTA Button */
.stButton > button {
    background: linear-gradient(90deg, #06b6d4, #2563eb);
    color: white;
    border: 1px solid rgba(103, 232, 249, 0.4);
    border-radius: 12px;
    font-weight: 700;
    letter-spacing: 0.03em;
    min-height: 50px;
    width: 100%;
    box-shadow: 0 6px 20px rgba(6, 182, 212, 0.25);
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #22d3ee, #3b82f6);
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(34, 211, 238, 0.4);
    color: white;
}

/* Live Dispatch Card (Right Panel) */
.dispatch-card {
    background: linear-gradient(160deg, rgba(16, 33, 56, 0.9), rgba(10, 22, 38, 0.95));
    border: 1px solid rgba(103, 232, 249, 0.25);
    border-radius: 16px;
    padding: 20px;
}

.dispatch-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px dashed rgba(148, 163, 184, 0.25);
    padding-bottom: 12px;
    margin-bottom: 16px;
}

.dispatch-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
}

.dispatch-item {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 12px;
    padding: 12px 14px;
}

.dispatch-item-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 4px;
}

.dispatch-item-val {
    font-size: 15px;
    font-weight: 700;
    color: #f1f5f9;
}

.badge-warn {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(251, 191, 36, 0.4);
    color: #fcd34d;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}

.badge-danger {
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(251, 113, 133, 0.45);
    color: #fda4af;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
}

/* Prediction Result Banners */
.risk-high {
    background: linear-gradient(135deg, rgba(88, 22, 42, 0.9), rgba(127, 29, 46, 0.85));
    border: 1px solid #fb7185;
    border-radius: 18px;
    padding: 26px;
    box-shadow: 0 10px 30px rgba(244, 63, 94, 0.22);
}

.risk-low {
    background: linear-gradient(135deg, rgba(13, 66, 56, 0.9), rgba(17, 94, 80, 0.85));
    border: 1px solid #34d399;
    border-radius: 18px;
    padding: 26px;
    box-shadow: 0 10px 30px rgba(16, 185, 129, 0.2);
}

.risk-high h2, .risk-low h2 {
    color: #ffffff;
    font-size: 26px;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.risk-high p, .risk-low p {
    color: #f1f5f9;
    font-size: 14.5px;
    margin: 0;
    line-height: 1.5;
}

/* Sidebar Info Box */
.side-card {
    background: rgba(15, 29, 48, 0.7);
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
}

.side-card small {
    color: #94a3b8;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    display: block;
}

.side-card strong {
    color: #e2e8f0;
    font-size: 14px;
}

/* Tabs Styling */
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
    padding: 24px;
    font-size: 13px;
    background: rgba(13, 26, 44, 0.75);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 18px;
    margin-top: 28px;
}

.footer h4 {
    color: #67e8f9;
    font-size: 18px;
    margin: 0 0 6px 0;
}
</style>
""")

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================


def prepare_features(run_type_val, boro_val, breakdown_val, school_age_val, students_val):
    df = pd.DataFrame({
        "Run_Type": [run_type_val],
        "Boro": [boro_val],
        "Breakdown_or_Running_Late": [breakdown_val],
        "School_Age_or_PreK": [school_age_val],
        "Number_Of_Students_On_The_Bus": [students_val],
    })
    df_encoded = pd.get_dummies(df)
    return df_encoded.reindex(columns=features, fill_value=0)


def create_gauge_chart(probability_pct):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_pct,
            number={"suffix": "%", "font": {"size": 36, "color": "#f8fafc", "family": "JetBrains Mono"}},
            title={"text": "High Delay Probability", "font": {"size": 14, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"color": "#94a3b8"}},
                "bar": {"color": "#fb7185" if probability_pct >= 50 else "#34d399", "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [65, 100], "color": "rgba(244, 63, 94, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#67e8f9", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


def create_borough_comparison_chart(run_type_val, breakdown_val, school_age_val, students_val, selected_boro):
    boroughs = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
    probs = []
    classes = list(model.classes_) if hasattr(model, "classes_") else []

    for b in boroughs:
        row = prepare_features(run_type_val, b, breakdown_val, school_age_val, students_val)
        if hasattr(model, "predict_proba") and 1 in classes:
            p = float(model.predict_proba(row)[0][classes.index(1)]) * 100
        else:
            p = float(model.predict(row)[0]) * 100
        probs.append(round(p, 1))

    colors = ["#22d3ee" if b == selected_boro else "rgba(71, 85, 105, 0.65)" for b in boroughs]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=boroughs,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(103, 232, 249, 0.5)", width=1)),
            text=[f"{p:.1f}%" for p in probs],
            textposition="outside",
            textfont=dict(color="#e2e8f0", family="JetBrains Mono", size=12),
        )
    )
    fig.update_layout(
        title=dict(
            text="Cross-Borough Delay Risk Comparison (Same Incident Profile)",
            font=dict(size=14, color="#cbd5e1"),
        ),
        xaxis=dict(range=[0, 112], showgrid=True, gridcolor="rgba(148, 163, 184, 0.12)", title="Risk (%)"),
        yaxis=dict(autorange="reversed"),
        height=240,
        margin=dict(l=10, r=30, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Plus Jakarta Sans"),
    )
    return fig


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("## 🚌 Bus Intelligence")
    st.caption("Predictive Transit Analytics")

    st.html("""
    <div style="margin: 10px 0 16px 0;">
        <span class="status-pill"><span class="status-dot"></span> MODEL ACTIVE</span>
    </div>
    """)

    st.markdown("### System Specs")

    st.html("""
    <div class="side-card">
        <small>Model Architecture</small>
        <strong>Supervised Classification</strong>
    </div>
    <div class="side-card">
        <small>Fleet Domain</small>
        <strong>NYC School Bus Operations</strong>
    </div>
    <div class="side-card">
        <small>Training Source</small>
        <strong>NYC Bus Breakdown & Delays</strong>
    </div>
    """)

    st.divider()

    st.markdown("### Project Credits")
    st.html("""
    <div class="side-card">
        <small>Lead Developer</small>
        <strong>Deepak Prajapati</strong>
    </div>
    """)

    st.caption("Version 2.5 | Glassmorphic Analytics UI")

# ==========================================
# 6. DASHBOARD HEADER
# ==========================================

st.html("""
<div class="hero-card">
    <div>
        <h1 class="hero-title">🚌 Bus Delay Intelligence</h1>
        <p class="hero-sub">
            Real-time machine learning risk scoring for NYC school bus incidents and fleet disruptions.
        </p>
        <div class="hero-tags">
            <span class="hero-tag">📍 NYC 5 Boroughs</span>
            <span class="hero-tag">🤖 ML Classification</span>
            <span class="hero-tag">⚡ Real-Time Telemetry</span>
        </div>
    </div>
    <div>
        <span class="status-pill"><span class="status-dot"></span> ENGINE READY</span>
    </div>
</div>
""")

# ==========================================
# 7. KPI OVERVIEW STRIP
# ==========================================

st.html(f"""
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 24px;">
    <div class="kpi-card">
        <div class="kpi-label">System Status</div>
        <div class="kpi-value" style="color: #34d399;">ONLINE</div>
        <div class="kpi-sub">Inference pipeline active</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Prediction Engine</div>
        <div class="kpi-value">Classifier</div>
        <div class="kpi-sub">Binary delay risk scoring</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Fleet Scope</div>
        <div class="kpi-value">NYC Bus</div>
        <div class="kpi-sub">School-Age & Pre-K routes</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Encoded Features</div>
        <div class="kpi-value">{len(features)}</div>
        <div class="kpi-sub">Aligned model input columns</div>
    </div>
</div>
""")

# ==========================================
# 8. MAIN INTERACTIVE WORKSPACE
# ==========================================

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    with st.container(border=True):
        st.subheader("📋 Incident Parameters")
        st.caption("Configure the bus report below. The dispatch ticket on the right updates live.")

        c1, c2 = st.columns(2)
        with c1:
            run_type = st.selectbox("🕒 Run Type", ["AM Run", "PM Run"])
            boro = st.selectbox(
                "📍 Borough",
                ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"],
            )
            breakdown = st.selectbox("⚙️ Incident Type", ["Breakdown", "Running Late"])

        with c2:
            school_age = st.selectbox("🏫 School Category", ["School-Age", "Pre-K"])
            students = st.number_input(
                "👥 Students on Board",
                min_value=0,
                max_value=1000,
                value=20,
                step=1,
            )

        st.write("")
        analyze_clicked = st.button("⚡ ANALYZE DELAY RISK", use_container_width=True)

with right:
    with st.container(border=True):
        st.subheader("📡 Live Dispatch Ticket")
        st.caption("Real-time preview of parameters queued for model inference")

        badge_class = "badge-danger" if breakdown == "Breakdown" else "badge-warn"
        load_status = (
            "High Occupancy" if students >= 35 else ("Moderate Load" if students >= 15 else "Light Load")
        )

        st.html(f"""
        <div class="dispatch-card">
            <div class="dispatch-header">
                <div>
                    <span style="font-size: 12px; color: #94a3b8; font-weight: 700;">DISPATCH PREVIEW</span>
                    <div style="font-size: 18px; font-weight: 800; color: #67e8f9;">{boro} • {run_type}</div>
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
                        👥 {students} <span style="font-size: 11px; color: #67e8f9; font-weight: 500;">({load_status})</span>
                    </div>
                </div>
            </div>
        </div>
        """)

# ==========================================
# 9. PREDICTION ENGINE & VISUAL ANALYTICS
# ==========================================

if "analysis_ready" not in st.session_state:
    st.session_state.analysis_ready = False

if analyze_clicked:
    st.session_state.analysis_ready = True
    st.session_state.last_inputs = (run_type, boro, breakdown, school_age, students)

if st.session_state.analysis_ready:
    in_run, in_boro, in_break, in_school, in_students = st.session_state.last_inputs

    st.divider()
    st.subheader("🎯 Delay Risk Assessment")

    data = prepare_features(in_run, in_boro, in_break, in_school, in_students)
    prediction = model.predict(data)
    result = int(prediction[0])

    risk_probability = None
    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(data)[0]
        classes = list(model.classes_)
        if 1 in classes:
            risk_probability = float(probabilities[classes.index(1)])
        confidence = float(max(probabilities))

    res_col1, res_col2 = st.columns([1.05, 0.95], gap="large")

    with res_col1:
        if result == 1:
            st.html("""
            <div class="risk-high">
                <h2>⚠️ HIGH DELAY RISK DETECTED</h2>
                <p>
                    The model classifies this incident as high-risk for extended transit delay.
                    Immediate dispatch monitoring and contingency routing are advised.
                </p>
            </div>
            """)
            st.write("")
            st.warning(
                "**Operational Protocol:** Notify school transportation coordinator, "
                "track GPS telemetry closely, and prepare a backup vehicle if breakdown persists."
            )
        else:
            st.html("""
            <div class="risk-low">
                <h2>✅ LOW DELAY RISK</h2>
                <p>
                    The model predicts minimal disruption impact for this incident profile.
                    Standard route monitoring procedures apply.
                </p>
            </div>
            """)
            st.write("")
            st.success(
                "**Operational Protocol:** Maintain routine route tracking and log incident "
                "status under standard operating procedures."
            )

        if confidence is not None:
            st.metric("Model Prediction Confidence", f"{confidence * 100:.2f}%")

    with res_col2:
        with st.container(border=True):
            if risk_probability is not None:
                st.plotly_chart(
                    create_gauge_chart(risk_probability * 100),
                    use_container_width=True,
                )
            else:
                st.info("Probability gauge unavailable: loaded model does not expose `predict_proba`.")

    # Cross-Borough Sensitivity Chart
    if hasattr(model, "predict_proba"):
        with st.container(border=True):
            st.plotly_chart(
                create_borough_comparison_chart(in_run, in_break, in_school, in_students, in_boro),
                use_container_width=True,
            )

    st.caption(
        "Disclaimer: Predictions are generated from historical NYC bus breakdown patterns "
        "and serve as decision-support guidance rather than a guarantee of live traffic outcomes."
    )

# ==========================================
# 10. DOCUMENTATION TABS
# ==========================================

st.divider()

tab1, tab2, tab3 = st.tabs([
    "📖 About Project",
    "⚙️ Inference Workflow",
    "📊 Feature Schema",
])

with tab1:
    st.subheader("Public Transport Delay Risk Prediction")
    st.write(
        "This system applies supervised machine learning to historical NYC school bus breakdown "
        "and delay records to flag high-risk incidents early for dispatch teams."
    )

with tab2:
    st.subheader("End-to-End Prediction Pipeline")
    st.markdown("""
1. **Parameter Capture:** Collect run window, borough, incident category, school tier, and student count.
2. **One-Hot Encoding:** Transform categorical attributes into binary indicator columns via `pd.get_dummies()`.
3. **Schema Alignment:** Reindex encoded inputs against `feature_columns.pkl` with zero-filling for unseen categories.
4. **Risk Scoring:** Compute binary risk class and probability estimates using `delay_risk_model.pkl`.
5. **Visual Telemetry:** Render probability gauges and cross-borough comparative risk insights.
    """)

with tab3:
    st.subheader("Model Input Parameters")
    feature_data = pd.DataFrame({
        "Feature": [
            "Run_Type",
            "Boro",
            "Breakdown_or_Running_Late",
            "School_Age_or_PreK",
            "Number_Of_Students_On_The_Bus",
        ],
        "Type": ["Categorical", "Categorical", "Categorical", "Categorical", "Numerical"],
        "Description": [
            "AM or PM bus schedule window",
            "NYC operating borough",
            "Nature of bus disruption (Breakdown vs. Running Late)",
            "Student division (School-Age vs. Pre-K)",
            "Total students aboard at incident time",
        ],
    })
    st.dataframe(feature_data, use_container_width=True, hide_index=True)

# ==========================================
# 11. FOOTER
# ==========================================

st.html("""
<div class="footer">
    <h4>🚌 Public Transport Delay Risk Prediction System</h4>
    <p>Machine Learning • Predictive Analytics • Streamlit & Plotly</p>
    <p>Developed by <strong>Deepak Prajapati</strong> | Academic ML Project • Version 2.5</p>
</div>
""")
