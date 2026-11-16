
import streamlit as st
import joblib
import pandas as pd

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bus Delay Intelligence",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded"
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
# 3. CUSTOM CSS
# ==========================================

st.html("""
<style>

.stApp {
    background: linear-gradient(135deg, #08111f, #101f35, #102c40);
    color: #e2e8f0;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, p, label {
    color: #e2e8f0;
}

.hero {
    background: linear-gradient(120deg, #102c48, #075b70, #123e61);
    border: 1px solid #24718a;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.25);
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 10px;
    color: white;
}

.hero p {
    color: #c7e8f5;
    font-size: 15px;
    margin-bottom: 8px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #67e8f9;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172b43, #14253a);
    border: 1px solid #294660;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.15);
}

div[data-testid="stMetricLabel"] {
    color: #9fb7ca;
}

div[data-testid="stMetricValue"] {
    color: #67e8f9;
    font-weight: bold;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(19, 39, 60, 0.75);
    border: 1px solid #294660;
    border-radius: 17px;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #0891b2, #2563eb);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    min-height: 48px;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #06b6d4, #3b82f6);
    border: 1px solid #67e8f9;
    color: white;
}

div[data-baseweb="select"] > div {
    background-color: #172b43;
    border-color: #36536e;
    border-radius: 9px;
}

div[data-testid="stNumberInput"] input {
    background-color: #172b43;
    color: white;
}

div[data-testid="stProgress"] > div > div {
    background-color: #06b6d4;
}

.risk-high {
    background: linear-gradient(120deg, #491e30, #672638);
    border: 1px solid #fb7185;
    border-radius: 17px;
    padding: 25px;
    text-align: center;
    color: #fecdd3;
}

.risk-low {
    background: linear-gradient(120deg, #104237, #155e50);
    border: 1px solid #34d399;
    border-radius: 17px;
    padding: 25px;
    text-align: center;
    color: #a7f3d0;
}

.risk-high h2, .risk-low h2 {
    color: white;
    font-size: 27px;
}

.risk-high p, .risk-low p {
    color: #f1f5f9;
    font-size: 15px;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 25px;
    font-size: 13px;
    background: #12253a;
    border: 1px solid #294660;
    border-radius: 15px;
    margin-top: 25px;
}

.footer h4 {
    color: #67e8f9;
    font-size: 19px;
}

[data-testid="stSidebar"] {
    background: #0c192a;
    border-right: 1px solid #294660;
}

/* ONLY SIDEBAR HEADING COLOUR CHANGED */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4 {
    color: #67e8f9 !important;
}

</style>
""")

# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 🚌 Bus Intelligence")

    st.caption("Machine Learning Prediction Platform")

    st.divider()

    st.markdown("### System Information")

    st.success("Model Successfully Loaded")

    st.markdown("**Model Type**")
    st.write("Classification")

    st.markdown("**Transport Mode**")
    st.write("School Buses")

    st.markdown("**Dataset**")
    st.write("NYC Bus Breakdown & Delays")

    st.divider()

    st.markdown("### Project Details")

    st.write("Developed by: Deepak Prajapati")

    st.write("Public Transport Delay Risk Prediction System")

    st.divider()

    st.caption("Version 2.0 | ML Dashboard")

# ==========================================
# 5. DASHBOARD HEADER
# ==========================================

st.html("""
<div class="hero">

    <h1>🚌 Bus Delay Intelligence Dashboard</h1>

    <p>
        Advanced Machine Learning Platform for
        Public Transport Delay Risk Prediction
    </p>

    <p>
        📍 NYC Bus Operations
         | 
        🤖 AI & Machine Learning
         | 
        📊 Predictive Analytics
    </p>

</div>
""")

# ==========================================
# 6. SYSTEM OVERVIEW
# ==========================================

st.subheader("📊 System Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("System Status", "ONLINE", "Model Ready")

with col2:
    st.metric("Prediction Engine", "ML Model", "Classification")

with col3:
    st.metric("Transport Type", "School Bus", "NYC Operations")

with col4:
    st.metric("Input Features", len(features), "Model Features")

st.write("")

# ==========================================
# 7. MAIN DASHBOARD
# ==========================================

left, right = st.columns(
    [1.15, 0.85],
    gap="large"
)

# ==========================================
# 8. BUS INCIDENT INPUT
# ==========================================

with left:

    with st.container(border=True):

        st.subheader("📋 Bus Incident Information")

        st.write(
            "Provide the bus incident information "
            "to analyze its potential delay risk."
        )

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                run_type = st.selectbox(
                    "🕒 Run Type",
                    ["AM Run", "PM Run"]
                )

                boro = st.selectbox(
                    "📍 Borough",
                    [
                        "Bronx",
                        "Brooklyn",
                        "Manhattan",
                        "Queens",
                        "Staten Island"
                    ]
                )

                breakdown = st.selectbox(
                    "⚙️ Incident Type",
                    ["Breakdown", "Running Late"]
                )

            with col2:

                school_age = st.selectbox(
                    "🏫 School Category",
                    ["School-Age", "Pre-K"]
                )

                students = st.number_input(
                    "👥 Students on Board",
                    min_value=0,
                    max_value=1000,
                    value=20,
                    step=1
                )

            st.write("")

            submitted = st.form_submit_button(
                "🔍 ANALYZE DELAY RISK",
                use_container_width=True
            )

# ==========================================
# 9. INCIDENT OVERVIEW
# ==========================================

with right:

    with st.container(border=True):

        st.subheader("📌 Incident Overview")

        st.write("Current selected bus information")

        st.markdown("**📍 Operating Borough**")
        st.info(boro)

        st.markdown("**🕒 Bus Schedule**")
        st.info(run_type)

        st.markdown("**⚙️ Incident Category**")
        st.info(breakdown)

        st.markdown("**🏫 School Category**")
        st.info(school_age)

        st.markdown("**👥 Number of Students**")
        st.metric("Students on Board", students)

# ==========================================
# 10. PREDICTION ENGINE
# ==========================================

if submitted:

    st.divider()

    st.subheader("🎯 Prediction Analysis")

    # Prepare input data

    data = pd.DataFrame({
        "Run_Type": [run_type],
        "Boro": [boro],
        "Breakdown_or_Running_Late": [breakdown],
        "School_Age_or_PreK": [school_age],
        "Number_Of_Students_On_The_Bus": [students]
    })

    # Convert categorical data

    data = pd.get_dummies(data)

    # Match training features

    data = data.reindex(
        columns=features,
        fill_value=0
    )

    # Generate prediction

    prediction = model.predict(data)

    result = int(prediction[0])

    # ======================================
    # 11. PROBABILITY CALCULATION
    # ======================================

    risk_probability = None
    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(data)[0]

        classes = list(model.classes_)

        if 1 in classes:

            risk_probability = float(
                probabilities[classes.index(1)]
            )

        confidence = float(max(probabilities))

    # ======================================
    # 12. DISPLAY RESULT
    # ======================================

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if result == 1:

            st.html("""
            <div class="risk-high">
                <h2>⚠️ HIGH DELAY RISK</h2>
                <p>
                    The machine learning model predicts
                    a high delay risk for this incident.
                </p>
            </div>
            """)

        else:

            st.html("""
            <div class="risk-low">
                <h2>✅ LOW DELAY RISK</h2>
                <p>
                    The machine learning model predicts
                    a low delay risk for this incident.
                </p>
            </div>
            """)

    # ======================================
    # 13. MODEL CONFIDENCE
    # ======================================

    with result_col2:

        with st.container(border=True):

            st.subheader("📊 Model Confidence")

            if confidence is not None:

                st.metric(
                    "Prediction Confidence",
                    f"{confidence * 100:.2f}%"
                )

                st.progress(confidence)

            else:

                st.info(
                    "This model does not support "
                    "probability-based confidence."
                )

            if risk_probability is not None:

                st.markdown("**High Risk Probability**")

                st.metric(
                    "Risk Probability",
                    f"{risk_probability * 100:.2f}%"
                )

                st.progress(risk_probability)

    # ======================================
    # 14. PREDICTION SUMMARY
    # ======================================

    st.write("")

    with st.container(border=True):

        st.subheader("📋 Prediction Summary")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Borough", boro)

        with c2:
            st.metric("Run Type", run_type)

        with c3:
            st.metric("Incident", breakdown)

        with c4:
            st.metric("Students", students)

        st.divider()

        if result == 1:

            st.warning(
                "Recommended Action: Monitor the bus incident "
                "and consider notifying the concerned "
                "transport authorities."
            )

        else:

            st.success(
                "Recommended Action: Continue normal bus "
                "monitoring and follow standard procedures."
            )

    st.caption(
        "Note: This is a machine learning prediction based "
        "on historical data. It is not a guarantee of actual "
        "bus performance."
    )

# ==========================================
# 15. INFORMATION TABS
# ==========================================

st.divider()

tab1, tab2, tab3 = st.tabs([
    "📖 About Project",
    "⚙️ How It Works",
    "📊 Input Features"
])

# ABOUT PROJECT

with tab1:

    st.subheader("Public Transport Delay Risk Prediction")

    st.write(
        "This project uses machine learning to classify "
        "school bus incidents into high and low delay risk."
    )

    st.write(
        "The objective is to support better monitoring "
        "and decision-making in public transportation."
    )

# HOW IT WORKS

with tab2:

    st.subheader("Prediction Workflow")

    st.markdown("""
    1. Enter bus incident information.
    2. Convert categorical values into numerical features.
    3. Send the prepared data to the trained ML model.
    4. Generate the delay risk prediction.
    5. Display the result and available probability estimates.
    """)

# INPUT FEATURES

with tab3:

    st.subheader("Model Input Parameters")

    feature_data = pd.DataFrame({

        "Feature": [
            "Run_Type",
            "Boro",
            "Breakdown_or_Running_Late",
            "School_Age_or_PreK",
            "Number_Of_Students_On_The_Bus"
        ],

        "Description": [
            "AM or PM bus schedule",
            "Operating borough",
            "Type of bus incident",
            "School-Age or Pre-K",
            "Number of students on board"
        ]

    })

    st.dataframe(
        feature_data,
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 16. FOOTER
# ==========================================

st.html("""
<div class="footer">

    <h4>🚌 Public Transport Delay Risk Prediction System</h4>

    <p>Machine Learning | Predictive Analytics | Streamlit</p>

    <p>Developed by Deepak Prajapati</p>

    <p>Academic Machine Learning Project | Version 2.0</p>

</div>
""")
