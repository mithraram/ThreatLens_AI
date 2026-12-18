
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ThreatLens AI | Security Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. EMERALD LUXE DARK THEME
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: linear-gradient(
        135deg,
        #101C18,
        #172421 55%,
        #1D3028
    );
    color: #F1F7F3;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: #14231E;
    border-right: 1px solid #345B49;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1 {
    color: #9BE7C4 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #D5F5E5 !important;
    font-weight: 700 !important;
}

p, label {
    color: #C4D8CC;
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #203B30,
        #172B24
    );
    border: 1px solid #47765D;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.2);
}

div[data-testid="stMetricValue"] {
    color: #9BE7C4 !important;
    font-weight: 800;
}

div[data-testid="stMetricLabel"] {
    color: #E9C46A !important;
}

/* Buttons */

.stButton button,
.stDownloadButton button {
    background: linear-gradient(
        90deg,
        #287C65,
        #3A9D78
    );
    color: white;
    border: 1px solid #70C9A0;
    border-radius: 10px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #9BE7C4;
    color: #14231E;
    border: 1px solid #9BE7C4;
}

/* Inputs */

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #203B30;
    border-color: #47765D;
}

/* Dataframe */

div[data-testid="stDataFrame"] {
    border: 1px solid #47765D;
    border-radius: 12px;
}

/* Dividers */

hr {
    border-color: #345B49;
}

/* Alerts */

div[data-testid="stAlert"] {
    background-color: #203B30;
    border: 1px solid #47765D;
    border-radius: 12px;
}

/* Captions */

.stCaption {
    color: #9BE7C4 !important;
}

/* Footer */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "threatlens_model.pkl"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"

TEST_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "UNSW-NB15"
    / "UNSW_NB15_testing-set.csv"
)


# =====================================================
# 4. LOAD MODEL AND DATA
# =====================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURE_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)

    return model, features


@st.cache_data
def load_test_data():
    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {TEST_PATH}"
        )

    return pd.read_csv(TEST_PATH)


try:
    model, feature_columns = load_model()
    data = load_test_data()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# =====================================================
# 5. DATA PREPROCESSING
# =====================================================

required_columns = ["label", "attack_cat", "id"]

if not all(column in data.columns for column in required_columns):
    st.error("The testing dataset is missing required columns.")
    st.stop()

X = data.drop(
    columns=["label", "attack_cat", "id"]
)

y = data["label"]

X = pd.get_dummies(
    X,
    drop_first=True
)

X = X.reindex(
    columns=feature_columns,
    fill_value=0
)


# =====================================================
# 6. MODEL PREDICTIONS
# =====================================================

predictions = model.predict(X)

accuracy = accuracy_score(y, predictions)

report = classification_report(
    y,
    predictions,
    output_dict=True,
    zero_division=0
)

results = data[
    ["id", "attack_cat", "label"]
].copy()

results["Predicted Label"] = predictions

results["Prediction"] = [
    "Attack" if value == 1 else "Normal"
    for value in predictions
]

results["Actual Traffic"] = [
    "Attack" if value == 1 else "Normal"
    for value in y
]

total_records = len(data)
attack_count = int((predictions == 1).sum())
normal_count = int((predictions == 0).sum())

attack_precision = report["1"]["precision"]
attack_recall = report["1"]["recall"]
attack_f1 = report["1"]["f1-score"]


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🛡️ ThreatLens AI")

st.sidebar.caption("INTELLIGENT SECURITY ANALYTICS")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "Traffic Explorer",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM STATUS")

st.sidebar.success("Model loaded successfully")

st.sidebar.info("Dataset: UNSW-NB15")

st.sidebar.caption(
    "Educational defensive cybersecurity project"
)


# =====================================================
# 8. DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    st.title("🛡️ ThreatLens AI")

    st.subheader(
        "Intelligent Cybersecurity Threat Detection System"
    )

    st.write(
        "Machine-learning-powered network traffic analysis "
        "and suspicious activity identification."
    )

    st.caption(
        "EMERALD LUXE EDITION  •  SECURITY ANALYTICS"
    )

    st.divider()

    st.subheader("📊 Security Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Total Records",
        f"{total_records:,}"
    )

    col3.metric(
        "Detected Attacks",
        f"{attack_count:,}"
    )

    col4.metric(
        "Normal Traffic",
        f"{normal_count:,}"
    )

    st.divider()

    # Traffic distribution

    st.subheader("🌐 Network Traffic Distribution")

    traffic_data = pd.DataFrame({
        "Traffic Type": ["Normal", "Attack"],
        "Records": [normal_count, attack_count]
    })

    fig = px.pie(
        traffic_data,
        names="Traffic Type",
        values="Records",
        hole=0.55,
        color="Traffic Type",
        color_discrete_map={
            "Normal": "#9BE7C4",
            "Attack": "#E9C46A"
        }
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker=dict(
            line=dict(
                color="#172421",
                width=3
            )
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D5F5E5"),
        showlegend=True,
        margin=dict(t=30, b=20, l=20, r=20)
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    # Recent prediction records

    st.subheader("🔍 Recent Prediction Records")

    st.dataframe(
        results.head(10),
        width="stretch",
        hide_index=True
    )


# =====================================================
# 9. TRAFFIC EXPLORER
# =====================================================

elif page == "Traffic Explorer":

    st.title("🌐 Traffic Explorer")

    st.write(
        "Explore and filter network traffic predictions."
    )

    st.divider()

    selected_type = st.selectbox(
        "Select Traffic Type",
        [
            "All",
            "Attack",
            "Normal"
        ]
    )

    filtered_data = results.copy()

    if selected_type != "All":
        filtered_data = filtered_data[
            filtered_data["Prediction"] == selected_type
        ]

    st.metric(
        "Filtered Records",
        f"{len(filtered_data):,}"
    )

    st.dataframe(
        filtered_data.head(500),
        width="stretch",
        hide_index=True
    )

    csv_data = filtered_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Traffic Report",
        data=csv_data,
        file_name="ThreatLens_Traffic_Report.csv",
        mime="text/csv"
    )


# =====================================================
# 10. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.write(
        "Evaluation metrics for the trained Random Forest model."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Precision",
        f"{attack_precision:.3f}"
    )

    col2.metric(
        "Recall",
        f"{attack_recall:.3f}"
    )

    col3.metric(
        "F1 Score",
        f"{attack_f1:.3f}"
    )

    st.divider()

    # Confusion matrix

    st.subheader("🎯 Confusion Matrix")

    matrix = confusion_matrix(
        y,
        predictions
    )

    fig2 = px.imshow(
        matrix,
        text_auto=True,
        x=["Predicted Normal", "Predicted Attack"],
        y=["Actual Normal", "Actual Attack"],
        color_continuous_scale=[
            "#172421",
            "#287C65",
            "#9BE7C4"
        ],
        labels={
            "x": "Prediction",
            "y": "Actual",
            "color": "Records"
        }
    )

    fig2.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D5F5E5"),
        margin=dict(t=30, b=30)
    )

    st.plotly_chart(
        fig2,
        width="stretch"
    )

    st.divider()

    # Classification metrics chart

    st.subheader("📊 Classification Metrics")

    metrics_data = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Score": [
            attack_precision,
            attack_recall,
            attack_f1
        ]
    })

    fig3 = px.bar(
        metrics_data,
        x="Metric",
        y="Score",
        text="Score",
        color="Metric",
        color_discrete_sequence=[
            "#9BE7C4",
            "#287C65",
            "#E9C46A"
        ]
    )

    fig3.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside"
    )

    fig3.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D5F5E5"),
        yaxis=dict(
            range=[0, 1.15],
            title="Score"
        ),
        showlegend=False
    )

    st.plotly_chart(
        fig3,
        width="stretch"
    )

    st.caption(
        "Metrics are calculated on the UNSW-NB15 testing dataset."
    )


# =====================================================
# 11. ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("💡 About ThreatLens AI")

    st.write(
        "ThreatLens AI is an educational machine-learning "
        "project designed to analyze network traffic records "
        "and classify them as normal or potentially malicious."
    )

    st.subheader("🧠 Technologies Used")

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Random Forest Classifier",
        "Plotly",
        "Streamlit",
        "Joblib"
    ]

    for technology in technologies:
        st.write(f"• {technology}")

    st.divider()

    st.subheader("📂 Dataset Information")

    st.write(
        "Dataset: UNSW-NB15"
    )

    st.write(
        f"Testing records: {total_records:,}"
    )

    st.write(
        "Task: Binary classification of normal and attack traffic."
    )

    st.warning(
        "This project analyzes an offline public dataset. "
        "It does not monitor live network traffic or provide "
        "production-grade security protection."
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <h4 style="color:#9BE7C4;">🛡️ ThreatLens AI</h4>
        <p style="color:#A9C5B5;">
            Intelligent Cybersecurity Threat Detection System
        </p>
        <p style="color:#E9C46A; font-size:12px;">
            EMERALD LUXE EDITION • UNSW-NB15 DATASET
        </p>
        <p style="color:#78988A; font-size:11px;">
            Educational defensive cybersecurity project
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
