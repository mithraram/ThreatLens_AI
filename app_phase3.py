import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ThreatLens AI | Security Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "phase2_random_forest.joblib"
SELECTED_MODEL_PATH = BASE_DIR / "models" / "phase2_selected_model.json"
TEST_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "UNSW-NB15"
    / "UNSW_NB15_testing-set.csv"
)

# ============================================================
# 2. EMERALD LUXE DARK THEME
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp {
        background: linear-gradient(135deg, #101C18, #172421 55%, #1D3028);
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
        max-width: 1550px;
    }
    h1 { color: #9BE7C4 !important; font-weight: 800 !important; }
    h2, h3 { color: #D5F5E5 !important; font-weight: 700 !important; }
    p, label { color: #C4D8CC; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #203B30, #172B24);
        border: 1px solid #47765D;
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 5px 18px rgba(0,0,0,0.2);
    }
    div[data-testid="stMetricValue"] {
        color: #9BE7C4 !important;
        font-weight: 800;
    }
    div[data-testid="stMetricLabel"] { color: #E9C46A !important; }
    .stButton button, .stDownloadButton button {
        background: linear-gradient(90deg, #287C65, #3A9D78);
        color: white;
        border: 1px solid #70C9A0;
        border-radius: 10px;
        font-weight: 600;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        background: #9BE7C4;
        color: #14231E;
        border: 1px solid #9BE7C4;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #203B30;
        border-color: #47765D;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #47765D;
        border-radius: 12px;
    }
    hr { border-color: #345B49; }
    div[data-testid="stAlert"] {
        background-color: #203B30;
        border: 1px solid #47765D;
        border-radius: 12px;
    }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 3. LOAD MODEL, THRESHOLD AND DEFAULT DATA
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Phase 2 model not found: {MODEL_PATH}\n"
            "Run src/phase2_model_evaluation.py first."
        )
    model_data = joblib.load(MODEL_PATH)

    # Phase 2 saves a dictionary: {"pipeline": fitted_pipeline, "threshold": float}.
    if isinstance(model_data, dict):
        pipeline = model_data.get("pipeline")
        if pipeline is None:
            raise KeyError("The saved model dictionary does not contain 'pipeline'.")
        return pipeline

    # Backward compatibility if a pipeline was saved directly.
    if not hasattr(model_data, "predict_proba"):
        raise TypeError("The saved model is neither a pipeline nor a supported model dictionary.")
    return model_data


def find_threshold(value):
    """Find a threshold field in the saved Phase 2 metadata."""
    if isinstance(value, dict):
        for key, item in value.items():
            if "threshold" in str(key).lower():
                try:
                    return float(item)
                except (TypeError, ValueError):
                    pass
        for item in value.values():
            found = find_threshold(item)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = find_threshold(item)
            if found is not None:
                return found
    return None


@st.cache_data
def load_threshold():
    # Use the exact threshold saved alongside the Phase 2 pipeline.
    if MODEL_PATH.exists():
        try:
            model_data = joblib.load(MODEL_PATH)
            if isinstance(model_data, dict):
                threshold = float(model_data.get("threshold", 0.5))
                if 0 < threshold < 1:
                    return threshold
        except (OSError, TypeError, ValueError):
            pass

    # Backward-compatible fallback to the selected-model metadata.
    if SELECTED_MODEL_PATH.exists():
        try:
            metadata = json.loads(SELECTED_MODEL_PATH.read_text(encoding="utf-8"))
            threshold = find_threshold(metadata)
            if threshold is not None and 0 < threshold < 1:
                return threshold
        except (OSError, json.JSONDecodeError):
            pass
    return 0.5


@st.cache_data
def load_default_data():
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"UNSW-NB15 testing data not found: {TEST_PATH}")
    return pd.read_csv(TEST_PATH)


def get_model_feature_names(model):
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return list(names)

    # Compatibility fallback for a Pipeline whose preprocessing step stores names.
    for step in getattr(model, "named_steps", {}).values():
        names = getattr(step, "feature_names_in_", None)
        if names is not None:
            return list(names)

    raise AttributeError(
        "Could not read the feature schema from the saved model. "
        "The Phase 2 model must be trained with a pandas DataFrame."
    )


def prepare_features(raw_data, model):
    """Keep only the training feature columns; never pass labels into the model."""
    feature_names = get_model_feature_names(model)
    excluded = {"label", "attack_cat", "id"}
    available = [column for column in raw_data.columns if column not in excluded]

    if not available:
        raise ValueError("The CSV does not contain usable network traffic features.")

    features = raw_data.drop(
        columns=[column for column in excluded if column in raw_data.columns],
        errors="ignore",
    ).copy()

    missing = [column for column in feature_names if column not in features.columns]
    extra = [column for column in features.columns if column not in feature_names]

    # Add absent training fields as missing values. The fitted imputers in the
    # Phase 2 pipeline handle these values. Extra upload columns are ignored.
    for column in missing:
        features[column] = np.nan

    features = features.reindex(columns=feature_names)

    return features, missing, extra


@st.cache_data(show_spinner="Analyzing network traffic with the Phase 2 model...")
def predict_records(raw_data, model_path, threshold):
    model_data = joblib.load(model_path)
    model = model_data["pipeline"] if isinstance(model_data, dict) else model_data
    feature_names = get_model_feature_names(model)

    features = raw_data.drop(
        columns=[
            column for column in ["label", "attack_cat", "id"]
            if column in raw_data.columns
        ],
        errors="ignore",
    ).copy()

    for column in feature_names:
        if column not in features.columns:
            features[column] = np.nan
    features = features.reindex(columns=feature_names)

    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    positive_index = classes.index(1) if 1 in classes else classes.index(True)
    attack_scores = probabilities[:, positive_index]
    predictions = (attack_scores >= threshold).astype(int)

    output = pd.DataFrame(index=raw_data.index)
    if "id" in raw_data.columns:
        output["Record ID"] = raw_data["id"].values
    else:
        output["Record ID"] = np.arange(1, len(raw_data) + 1)

    if "attack_cat" in raw_data.columns:
        output["Attack Category"] = raw_data["attack_cat"].fillna("Unknown").astype(str).values

    output["Model Score"] = attack_scores
    output["Predicted Label"] = predictions
    output["Prediction"] = np.where(predictions == 1, "Attack", "Normal")
    output["Severity"] = np.where(
        predictions == 0,
        "Normal",
        np.where(attack_scores >= 0.90, "Critical",
                 np.where(attack_scores >= 0.75, "High", "Medium")),
    )

    if "label" in raw_data.columns:
        output["Actual Label"] = raw_data["label"].values
        output["Actual Traffic"] = np.where(
            raw_data["label"].values == 1, "Attack", "Normal"
        )

    # Include selected original fields to help analysts inspect each record.
    display_fields = [
        column for column in
        ["proto", "service", "state", "dur", "spkts", "dpkts", "sbytes", "dbytes"]
        if column in raw_data.columns
    ]
    for column in display_fields:
        output[column] = raw_data[column].values

    return output


def get_estimator_and_preprocessor(model):
    preprocessor = None
    estimator = None
    for step in getattr(model, "named_steps", {}).values():
        if hasattr(step, "get_feature_names_out"):
            preprocessor = step
        if hasattr(step, "feature_importances_"):
            estimator = step
    return preprocessor, estimator


def get_feature_importance(model):
    preprocessor, estimator = get_estimator_and_preprocessor(model)
    if estimator is None:
        return pd.DataFrame(columns=["Feature", "Importance"])

    importances = estimator.feature_importances_
    names = None
    if preprocessor is not None:
        try:
            names = preprocessor.get_feature_names_out()
        except Exception:
            names = None

    if names is None or len(names) != len(importances):
        names = [f"Feature {index + 1}" for index in range(len(importances))]

    frame = pd.DataFrame({"Feature": names, "Importance": importances})
    return frame.sort_values("Importance", ascending=False).head(15)


# ============================================================
# 4. SIDEBAR AND INPUT DATA
# ============================================================

st.sidebar.markdown("# 🛡️ ThreatLens AI")
st.sidebar.caption("INTELLIGENT SECURITY ANALYTICS")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "Threat Alerts",
        "Traffic Explorer",
        "Model Performance",
        "Feature Insights",
        "About Project",
    ],
)

st.sidebar.divider()
st.sidebar.markdown("### DATA SOURCE")
uploaded_file = st.sidebar.file_uploader(
    "Upload network traffic CSV",
    type=["csv"],
    help="Use a CSV with the same network feature columns used during Phase 2 training.",
)

st.sidebar.caption("Default source: UNSW-NB15 testing dataset")
st.sidebar.divider()
st.sidebar.markdown("### SYSTEM STATUS")

try:
    model = load_model()
    threshold = load_threshold()

    if uploaded_file is not None:
        try:
            source_data = pd.read_csv(uploaded_file)
            source_name = uploaded_file.name
        except Exception as error:
            st.error(f"Could not read the uploaded CSV: {error}")
            st.stop()
    else:
        source_data = load_default_data()
        source_name = "UNSW-NB15 testing dataset"

    if source_data.empty:
        st.error("The selected dataset is empty.")
        st.stop()

    if len(source_data) > 500000:
        st.error("This dashboard currently limits analysis to 500,000 rows per upload.")
        st.stop()

    features, missing_features, extra_features = prepare_features(source_data, model)
    results = predict_records(source_data, str(MODEL_PATH), threshold)

except Exception as error:
    st.sidebar.error("System not ready")
    st.error(f"Unable to prepare the dashboard: {error}")
    st.info(
        "Check that Phase 2 completed successfully and that "
        "models/phase2_random_forest.joblib and the UNSW-NB15 dataset exist."
    )
    st.stop()

st.sidebar.success("Phase 2 Random Forest loaded")
st.sidebar.caption(f"Model threshold: {threshold:.4f}")
st.sidebar.caption(f"Records analyzed: {len(results):,}")
st.sidebar.caption("Educational defensive cybersecurity project")

if missing_features:
    st.warning(
        f"{len(missing_features)} expected feature column(s) were missing from the input "
        "and were supplied as missing values for the model's fitted imputers."
    )
if extra_features:
    st.caption(f"Ignored {len(extra_features)} extra CSV column(s) not used during training.")

# ============================================================
# 5. SHARED METRICS AND CHART HELPERS
# ============================================================

total_records = len(results)
attack_count = int((results["Predicted Label"] == 1).sum())
normal_count = total_records - attack_count
attack_rate = attack_count / total_records if total_records else 0
has_labels = (
    "label" in source_data.columns
    and source_data["label"].dropna().isin([0, 1]).all()
)

def add_footer():
    st.divider()
    st.markdown(
        """
        <div style="text-align:center; padding:15px;">
            <h4 style="color:#9BE7C4;">🛡️ ThreatLens AI</h4>
            <p style="color:#A9C5B5;">Intelligent Cybersecurity Threat Detection System</p>
            <p style="color:#E9C46A; font-size:12px;">EMERALD LUXE EDITION • DEFENSIVE SECURITY ANALYTICS</p>
            <p style="color:#78988A; font-size:11px;">
                Educational project. Model predictions require analyst review.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D5F5E5"),
        margin=dict(t=35, b=25, l=20, r=20),
    )
    return fig


# ============================================================
# 6. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":
    st.title("🛡️ ThreatLens AI")
    st.subheader("Intelligent Cybersecurity Threat Detection System")
    st.write(
        "Analyze network traffic records, identify potentially suspicious activity, "
        "and review model-generated alerts."
    )
    st.caption(f"EMERALD LUXE EDITION  •  DATA SOURCE: {source_name}")
    st.divider()

    st.subheader("📊 Security Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("Detected Attacks", f"{attack_count:,}")
    c3.metric("Normal Traffic", f"{normal_count:,}")
    c4.metric("Predicted Attack Rate", f"{attack_rate * 100:.2f}%")

    if has_labels:
        actual = source_data["label"].astype(int).to_numpy()
        predicted = results["Predicted Label"].to_numpy()
        accuracy = accuracy_score(actual, predicted)
        st.caption(f"Measured accuracy on this labeled dataset: {accuracy * 100:.2f}%")
    else:
        st.info("This CSV has no valid label column. Predictions are shown without evaluation metrics.")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("🌐 Predicted Traffic Distribution")
        traffic = pd.DataFrame({
            "Traffic Type": ["Normal", "Attack"],
            "Records": [normal_count, attack_count],
        })
        fig = px.pie(
            traffic,
            names="Traffic Type",
            values="Records",
            hole=0.58,
            color="Traffic Type",
            color_discrete_map={"Normal": "#9BE7C4", "Attack": "#E9C46A"},
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_chart(fig), width="stretch")

    with right:
        st.subheader("🚨 Alert Severity")
        severity_order = ["Critical", "High", "Medium", "Normal"]
        severity_counts = (
            results["Severity"].value_counts()
            .reindex(severity_order, fill_value=0)
            .rename_axis("Severity")
            .reset_index(name="Records")
        )
        fig = px.bar(
            severity_counts,
            x="Severity",
            y="Records",
            color="Severity",
            color_discrete_map={
                "Critical": "#E76F51",
                "High": "#E9C46A",
                "Medium": "#61A5A8",
                "Normal": "#3A9D78",
            },
        )
        st.plotly_chart(style_chart(fig), width="stretch")

    st.divider()
    st.subheader("🔎 Latest Model Alerts")
    alerts = results[results["Predicted Label"] == 1].sort_values(
        "Model Score", ascending=False
    )
    if alerts.empty:
        st.success("No records were classified as attacks in this dataset.")
    else:
        st.dataframe(alerts.head(15), width="stretch", hide_index=True)

# ============================================================
# 7. THREAT ALERTS
# ============================================================

elif page == "Threat Alerts":
    st.title("🚨 Threat Alerts")
    st.write(
        "Review records classified as potentially suspicious by the Phase 2 model. "
        "Severity is assigned from the model score and is intended for triage."
    )
    alerts = results[results["Predicted Label"] == 1].copy()
    alerts = alerts.sort_values("Model Score", ascending=False)

    a1, a2, a3 = st.columns(3)
    a1.metric("Total Alerts", f"{len(alerts):,}")
    a2.metric("Critical Alerts", f"{(alerts['Severity'] == 'Critical').sum():,}")
    a3.metric("High Alerts", f"{(alerts['Severity'] == 'High').sum():,}")

    severity_filter = st.multiselect(
        "Filter by severity",
        ["Critical", "High", "Medium"],
        default=["Critical", "High", "Medium"],
    )
    filtered_alerts = alerts[alerts["Severity"].isin(severity_filter)]

    st.subheader("Alert Records")
    if filtered_alerts.empty:
        st.success("No alerts match the selected severity filters.")
    else:
        st.dataframe(filtered_alerts, width="stretch", hide_index=True)

    st.info(
        "Analyst note: A model alert is a prediction, not proof of an attack. "
        "Review the original traffic context before taking action."
    )

# ============================================================
# 8. TRAFFIC EXPLORER
# ============================================================

elif page == "Traffic Explorer":
    st.title("🌐 Traffic Explorer")
    st.write("Search, filter and export the model's traffic classifications.")
    st.divider()

    selected_type = st.selectbox(
        "Predicted traffic type",
        ["All", "Attack", "Normal"],
    )
    selected_severity = st.multiselect(
        "Severity",
        ["Critical", "High", "Medium", "Normal"],
        default=["Critical", "High", "Medium", "Normal"],
    )

    filtered = results.copy()
    if selected_type != "All":
        filtered = filtered[filtered["Prediction"] == selected_type]
    filtered = filtered[filtered["Severity"].isin(selected_severity)]

    search_text = st.text_input("Search records by ID or protocol/service/state")
    if search_text:
        searchable = filtered.astype(str).apply(
            lambda column: column.str.contains(search_text, case=False, na=False)
        ).any(axis=1)
        filtered = filtered[searchable]

    st.metric("Filtered Records", f"{len(filtered):,}")
    st.dataframe(filtered.head(2000), width="stretch", hide_index=True)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download filtered traffic CSV",
        data=csv_bytes,
        file_name="ThreatLens_Traffic_Analysis.csv",
        mime="text/csv",
    )
    if len(filtered) > 2000:
        st.caption("The table displays the first 2,000 matching rows. The CSV download contains all matching rows.")

# ============================================================
# 9. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":
    st.title("📈 Model Performance")
    st.write("Evaluation of the selected Phase 2 Random Forest on the currently loaded data.")
    st.caption(f"Decision threshold loaded from Phase 2 metadata: {threshold:.4f}")
    st.divider()

    if not has_labels:
        st.warning(
            "Performance metrics cannot be calculated because this dataset does not "
            "contain a valid binary 'label' column. Upload labeled data to evaluate it."
        )
    else:
        y_true = source_data["label"].astype(int).to_numpy()
        y_pred = results["Predicted Label"].to_numpy()

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        m2.metric("Precision", f"{precision * 100:.2f}%")
        m3.metric("Recall", f"{recall * 100:.2f}%")
        m4.metric("F1 Score", f"{f1 * 100:.2f}%")
        m5.metric("False Positive Rate", f"{fpr * 100:.2f}%")

        left, right = st.columns(2)
        with left:
            st.subheader("🎯 Confusion Matrix")
            matrix_frame = pd.DataFrame(
                matrix,
                index=["Actual Normal", "Actual Attack"],
                columns=["Predicted Normal", "Predicted Attack"],
            )
            fig = px.imshow(
                matrix_frame,
                text_auto=True,
                color_continuous_scale=["#172421", "#287C65", "#9BE7C4"],
                labels={"x": "Prediction", "y": "Actual", "color": "Records"},
            )
            st.plotly_chart(style_chart(fig), width="stretch")

        with right:
            st.subheader("📊 Classification Metrics")
            metric_frame = pd.DataFrame({
                "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "False Positive Rate"],
                "Score": [accuracy, precision, recall, f1, fpr],
            })
            fig = px.bar(
                metric_frame,
                x="Metric",
                y="Score",
                text="Score",
                color="Metric",
                color_discrete_sequence=["#9BE7C4", "#287C65", "#E9C46A", "#61A5A8", "#E76F51"],
            )
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig.update_yaxes(range=[0, 1.15])
            st.plotly_chart(style_chart(fig), width="stretch")

        st.caption(
            f"Confusion matrix counts — TN: {tn:,} | FP: {fp:,} | "
            f"FN: {fn:,} | TP: {tp:,}"
        )
        st.caption(
            "Metrics are calculated on the currently loaded labeled dataset. "
            "Do not treat metrics from an arbitrary uploaded dataset as an independent test result."
        )

# ============================================================
# 10. FEATURE INSIGHTS
# ============================================================

elif page == "Feature Insights":
    st.title("🧠 Feature Insights")
    st.write(
        "Global feature importance from the trained Random Forest. "
        "These values show which transformed input features contributed most "
        "to the model across its training process."
    )
    importance = get_feature_importance(model)
    if importance.empty:
        st.warning("Feature importance is not available from this saved model.")
    else:
        fig = px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#287C65", "#9BE7C4"],
        )
        st.plotly_chart(style_chart(fig), width="stretch")
        st.dataframe(importance, width="stretch", hide_index=True)

    st.info(
        "Feature importance is a global model-level explanation. It does not prove "
        "that a particular feature caused an individual alert."
    )

# ============================================================
# 11. ABOUT PROJECT
# ============================================================

elif page == "About Project":
    st.title("💡 About ThreatLens AI")
    st.write(
        "ThreatLens AI is an educational defensive cybersecurity project that uses "
        "machine learning to classify network traffic records as normal or potentially "
        "malicious."
    )

    st.subheader("✨ Dashboard Capabilities")
    capabilities = [
        "Analyze the UNSW-NB15 testing dataset",
        "Upload compatible network traffic CSV files",
        "Classify records using the Phase 2 Random Forest pipeline",
        "Assign triage severity to model-generated alerts",
        "Explore traffic and export filtered results",
        "Review evaluation metrics when ground-truth labels are available",
        "View global Random Forest feature importance",
    ]
    for item in capabilities:
        st.write(f"• {item}")

    st.subheader("🧰 Technologies Used")
    st.write(
        "Python • Pandas • NumPy • Scikit-learn • Random Forest • "
        "Plotly • Streamlit • Joblib"
    )

    st.subheader("📂 Dataset and Model")
    st.write("Dataset: UNSW-NB15")
    st.write("Selected Phase 2 model: Random Forest")
    st.write(f"Model threshold: {threshold:.4f}")
    st.write(f"Current data source: {source_name}")

    st.warning(
        "This dashboard analyzes offline datasets and uploaded CSV files. "
        "It does not capture live network traffic, block connections, or replace "
        "professional security monitoring."
    )

add_footer()
