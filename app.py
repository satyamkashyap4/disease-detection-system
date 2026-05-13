"""
Multiple Disease Prediction System — Polished Edition
------------------------------------------------------
Improvements over original:
  • Rich themed UI with custom CSS (dark teal medical palette)
  • Per-feature descriptive labels + help tooltips for all 3 diseases
  • Prediction confidence bar (classic ML predict_proba)
  • SHAP bar-chart rendered in Streamlit (not just a raw dataframe)
  • LIME table coloured by contribution sign
  • DL model path normalisation fix (heart_disease vs heart)
  • Dataset quality: completeness % + visual missing-value heatmap
  • Clinical validation: bar-chart of accuracy by model + CSV download
  • Real-time monitoring: gauge-style metric cards + colour-coded risk
  • IoT: range-checked payload validation with warnings per field
  • Sidebar footer with version badge
"""

import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

# ── Optional IoT import ────────────────────────────────────────────────────────
try:
    from iot_stream import MQTTWearableClient
    _MQTT_AVAILABLE = True
except ImportError:
    _MQTT_AVAILABLE = False

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediPredict — Disease Prediction System",
    layout="wide",
    page_icon="🩺",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Global typography & base ── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d2d3a 0%, #0a2230 100%);
        border-right: 1px solid #1e4a5c;
    }
    section[data-testid="stSidebar"] * {
        color: #b8d4de !important;
    }
    section[data-testid="stSidebar"] .nav-link.active {
        background-color: #1a4a5c !important;
        border-radius: 8px;
    }
    .sidebar-logo {
        text-align: center;
        padding: 1rem 0 0.5rem;
        font-size: 1.5rem;
        letter-spacing: 0.05em;
        color: #5ecfeb !important;
        font-weight: 600;
    }
    .sidebar-tagline {
        text-align: center;
        font-size: 0.72rem;
        color: #5a8a9a !important;
        padding-bottom: 1rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    /* ── Page header banner ── */
    .page-header {
        background: linear-gradient(135deg, #0d3d50 0%, #0f5068 100%);
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
        border: 1px solid #1e6a84;
    }
    .page-header-icon {
        font-size: 2.5rem;
        line-height: 1;
    }
    .page-header h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 600;
        color: #e0f4fa;
        letter-spacing: -0.01em;
    }
    .page-header p {
        margin: 0.2rem 0 0;
        font-size: 0.88rem;
        color: #7bbdcc;
    }

    /* ── Metric cards ── */
    .metric-row { display: flex; gap: 12px; margin-bottom: 1rem; }
    .metric-card {
        flex: 1;
        background: #0d3344;
        border: 1px solid #1c5068;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .mc-label {
        font-size: 0.78rem;
        color: #5a8a9a;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .metric-card .mc-value {
        font-size: 1.75rem;
        font-weight: 600;
        color: #5ecfeb;
    }
    .metric-card .mc-sub {
        font-size: 0.78rem;
        color: #7bbdcc;
    }

    /* ── Risk result banners ── */
    .result-positive {
        background: #3d1010;
        border: 1px solid #a83232;
        border-left: 5px solid #e05050;
        border-radius: 8px;
        padding: 1rem 1.4rem;
        color: #f5b0b0;
        font-size: 1.1rem;
        font-weight: 500;
    }
    .result-negative {
        background: #0d3320;
        border: 1px solid #2a6644;
        border-left: 5px solid #3daf6e;
        border-radius: 8px;
        padding: 1rem 1.4rem;
        color: #9de6bd;
        font-size: 1.1rem;
        font-weight: 500;
    }

    /* ── Confidence bar ── */
    .conf-bar-wrap {
        background: #12293a;
        border-radius: 999px;
        height: 10px;
        margin-top: 8px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 10px;
        border-radius: 999px;
        transition: width 0.5s ease;
    }

    /* ── Feature input section ── */
    .feature-section-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #5ecfeb;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 1rem 0 0.5rem;
        padding-bottom: 4px;
        border-bottom: 1px solid #1c5068;
    }

    /* ── Explanation containers ── */
    .explain-header {
        font-size: 0.85rem;
        font-weight: 600;
        color: #5ecfeb;
        margin: 1.2rem 0 0.5rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    /* ── IoT risk pill ── */
    .risk-high {
        display: inline-block;
        background: #5c1a1a;
        color: #f5a0a0;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .risk-normal {
        display: inline-block;
        background: #0d3d24;
        color: #7de0aa;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    /* ── General tweaks ── */
    div[data-testid="stForm"] {
        background: #0a2230;
        border: 1px solid #1e4a5c;
        border-radius: 10px;
        padding: 1.2rem;
    }
    .stNumberInput > label, .stSelectbox > label, .stTextInput > label, .stTextArea > label {
        font-size: 0.82rem !important;
        color: #7bbdcc !important;
    }
    .stButton > button {
        background: #0f5068;
        color: #e0f4fa;
        border: 1px solid #1e7a9a;
        border-radius: 8px;
        font-weight: 500;
        transition: background 0.2s;
    }
    .stButton > button:hover {
        background: #1a7090;
        border-color: #2ea0c0;
    }
    hr { border-color: #1c4a5c; }

    /* ── Sidebar version badge ── */
    .sidebar-version {
        text-align: center;
        font-size: 0.7rem;
        color: #3a6a7a !important;
        padding: 0.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Constants ──────────────────────────────────────────────────────────────────
WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORKING_DIR, "dataset")
MODELS_DIR = os.path.join(WORKING_DIR, "saved_models")
CLINICAL_LOG_PATH = os.path.join(WORKING_DIR, "clinical_validation_log.csv")

MODEL_FILES = {
    "Diabetes": "diabetes_model.sav",
    "Heart Disease": "heart_disease_model.sav",
    "Parkinsons": "parkinsons_model.sav",
}

# DL model names (note: heart_disease not heart)
DL_MODEL_NAMES = {
    "Diabetes": "diabetes_dl.h5",
    "Heart Disease": "heart_disease_dl.h5",
    "Parkinsons": "parkinsons_dl.h5",
}

DATASET_FILES = {
    "Diabetes": ("diabetes.csv", "Outcome"),
    "Heart Disease": ("heart.csv", "target"),
    "Parkinsons": ("parkinsons.csv", "status"),
}

DISEASE_ICONS = {
    "Diabetes": "💉",
    "Heart Disease": "❤️",
    "Parkinsons": "🧠",
}

# Feature labels with human-readable display names + help text
FEATURE_META = {
    "Diabetes": [
        ("Pregnancies", "Pregnancies", "Number of times pregnant"),
        ("Glucose", "Glucose (mg/dL)", "Plasma glucose concentration (2h oral glucose test)"),
        ("BloodPressure", "Blood Pressure (mm Hg)", "Diastolic blood pressure"),
        ("SkinThickness", "Skin Thickness (mm)", "Triceps skin fold thickness"),
        ("Insulin", "Insulin (μU/mL)", "2-Hour serum insulin"),
        ("BMI", "BMI (kg/m²)", "Body mass index"),
        ("DiabetesPedigreeFunction", "Diabetes Pedigree", "Diabetes pedigree function (genetic score)"),
        ("Age", "Age (years)", "Patient age in years"),
    ],
    "Heart Disease": [
        ("age", "Age (years)", "Patient age"),
        ("sex", "Sex (0=F, 1=M)", "Biological sex"),
        ("cp", "Chest Pain Type (0–3)", "0=typical angina, 1=atypical, 2=non-anginal, 3=asymptomatic"),
        ("trestbps", "Resting BP (mm Hg)", "Resting blood pressure"),
        ("chol", "Cholesterol (mg/dL)", "Serum cholesterol"),
        ("fbs", "Fasting Blood Sugar >120 (0/1)", "1 if fasting blood sugar > 120 mg/dL"),
        ("restecg", "Resting ECG (0–2)", "0=normal, 1=ST-T abnormality, 2=LV hypertrophy"),
        ("thalach", "Max Heart Rate", "Maximum heart rate achieved"),
        ("exang", "Exercise Induced Angina (0/1)", "1=yes, 0=no"),
        ("oldpeak", "ST Depression", "ST depression induced by exercise relative to rest"),
        ("slope", "Slope of Peak ST (0–2)", "Slope of the peak exercise ST segment"),
        ("ca", "Major Vessels (0–3)", "Number of major vessels coloured by fluoroscopy"),
        ("thal", "Thalassemia (0–3)", "0=normal, 1=fixed defect, 2=reversible defect"),
    ],
    "Parkinsons": [
        ("MDVP:Fo(Hz)", "Avg Vocal Frequency (Hz)", "Average vocal fundamental frequency"),
        ("MDVP:Fhi(Hz)", "Max Vocal Frequency (Hz)", "Maximum vocal fundamental frequency"),
        ("MDVP:Flo(Hz)", "Min Vocal Frequency (Hz)", "Minimum vocal fundamental frequency"),
        ("MDVP:Jitter(%)", "Jitter (%)", "Frequency variation (%)"),
        ("MDVP:Jitter(Abs)", "Jitter (Abs)", "Absolute jitter"),
        ("MDVP:RAP", "RAP Jitter", "Relative average perturbation"),
        ("MDVP:PPQ", "PPQ Jitter", "Five-point period perturbation quotient"),
        ("Jitter:DDP", "DDP Jitter", "Average absolute difference of differences of periods"),
        ("MDVP:Shimmer", "Shimmer", "Amplitude variation"),
        ("MDVP:Shimmer(dB)", "Shimmer (dB)", "Amplitude variation in dB"),
        ("Shimmer:APQ3", "APQ3 Shimmer", "3-point amplitude perturbation quotient"),
        ("Shimmer:APQ5", "APQ5 Shimmer", "5-point amplitude perturbation quotient"),
        ("MDVP:APQ", "APQ Shimmer", "11-point amplitude perturbation quotient"),
        ("Shimmer:DDA", "DDA Shimmer", "Average absolute differences between consecutive differences"),
        ("NHR", "NHR", "Noise-to-harmonics ratio"),
        ("HNR", "HNR (dB)", "Harmonics-to-noise ratio"),
        ("RPDE", "RPDE", "Recurrence period density entropy"),
        ("DFA", "DFA", "Detrended fluctuation analysis"),
        ("spread1", "Spread1", "Nonlinear measure of fundamental frequency variation"),
        ("spread2", "Spread2", "Nonlinear measure of fundamental frequency variation"),
        ("D2", "D2", "Correlation dimension"),
        ("PPE", "PPE", "Pitch period entropy"),
    ],
}

FEATURE_LABELS = {k: [f[0] for f in v] for k, v in FEATURE_META.items()}


# ── Helper: page header ────────────────────────────────────────────────────────
def page_header(icon: str, title: str, subtitle: str):
    st.markdown(
        f"""<div class="page-header">
            <div class="page-header-icon">{icon}</div>
            <div><h1>{title}</h1><p>{subtitle}</p></div>
        </div>""",
        unsafe_allow_html=True,
    )


# ── Model loaders ──────────────────────────────────────────────────────────────
def load_pickle_model(model_name: str):
    path = os.path.join(MODELS_DIR, MODEL_FILES[model_name])
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_dl_model(model_name: str):
    path = os.path.join(MODELS_DIR, DL_MODEL_NAMES[model_name])
    if not os.path.exists(path):
        return None, path
    try:
        from tensorflow import keras
        return keras.models.load_model(path), path
    except Exception as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False)
def load_dataset(model_name: str) -> pd.DataFrame:
    file_name, _ = DATASET_FILES[model_name]
    path = os.path.join(DATA_DIR, file_name)
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def get_default_row(model_name: str) -> list:
    df = load_dataset(model_name)
    _, target = DATASET_FILES[model_name]
    if df.empty:
        return [0.0] * len(FEATURE_LABELS[model_name])
    if target in df.columns:
        df = df.drop(columns=[target])
    if model_name == "Parkinsons" and "name" in df.columns:
        df = df.drop(columns=["name"])
    return [float(v) for v in df.iloc[0].tolist()]


# ── Explainability ─────────────────────────────────────────────────────────────
def _classifier_fn(model):
    """Return a predict_proba-style callable for any sklearn/SVC model."""
    def fn(x):
        if hasattr(model, "predict_proba"):
            proba = np.asarray(model.predict_proba(x))
            if proba.ndim == 1:
                proba = np.column_stack([1 - proba, proba])
            return proba
        if hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(x))
            if scores.ndim == 1:
                pos = 1.0 / (1.0 + np.exp(-scores))
                return np.column_stack([1 - pos, pos])
            exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            return exp_s / np.sum(exp_s, axis=1, keepdims=True)
        raise ValueError("Model has neither predict_proba nor decision_function.")
    return fn


def try_shap_explain(model, feature_names: list, user_values: list, model_name: str):
    try:
        import shap
    except ImportError:
        st.info("Install `shap` for SHAP explanations.")
        return
    background = load_dataset(model_name)
    _, target = DATASET_FILES[model_name]
    for drop_col in [target, "name"]:
        if drop_col in background.columns:
            background = background.drop(columns=[drop_col])
    background = background[feature_names].head(100)
    sample = pd.DataFrame([user_values], columns=feature_names)
    try:
        explainer = shap.Explainer(model, background)
        shap_values = explainer(sample)
        values = np.array(shap_values.values).reshape(-1)
        importance_df = pd.DataFrame({
            "Feature": feature_names, "Contribution": values
        }).sort_values("Contribution", key=np.abs, ascending=True)
        # Display as a simple bar chart using streamlit
        st.markdown('<div class="explain-header">🔍 SHAP Feature Contributions</div>', unsafe_allow_html=True)
        chart_df = importance_df.tail(10).set_index("Feature")
        st.bar_chart(chart_df["Contribution"])
        with st.expander("Raw SHAP values"):
            st.dataframe(importance_df.iloc[::-1].reset_index(drop=True), use_container_width=True)
    except Exception as exc:
        st.warning(f"SHAP failed: {exc}")


def try_lime_explain(model, feature_names: list, user_values: list, model_name: str):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        st.info("Install `lime` for LIME explanations.")
        return
    df = load_dataset(model_name)
    _, target = DATASET_FILES[model_name]
    for drop_col in [target, "name"]:
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])
    x_data = df[feature_names]
    if x_data.empty:
        st.warning("No dataset rows available for LIME.")
        return
    try:
        explainer = LimeTabularExplainer(
            training_data=x_data.values,
            feature_names=feature_names,
            class_names=["Negative", "Positive"],
            mode="classification",
        )
        fn = _classifier_fn(model)
        exp = explainer.explain_instance(
            np.array(user_values), fn,
            num_features=min(10, len(feature_names)),
        )
        lime_list = exp.as_list()
        lime_df = pd.DataFrame(lime_list, columns=["Rule", "Weight"])
        lime_df["Direction"] = lime_df["Weight"].apply(lambda w: "🔴 Towards Positive" if w > 0 else "🟢 Towards Negative")
        lime_df["Weight"] = lime_df["Weight"].round(4)
        st.markdown('<div class="explain-header">🔬 LIME Feature Contributions</div>', unsafe_allow_html=True)
        st.dataframe(lime_df, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.warning(f"LIME failed: {exc}")


# ── Prediction page ────────────────────────────────────────────────────────────
def render_prediction_page(model_name: str):
    icon = DISEASE_ICONS[model_name]
    page_header(icon, f"{model_name} Risk Prediction",
                "Enter patient data below to assess disease risk using ML or Deep Learning models.")

    # ── Model selection ──
    col_info, col_model = st.columns([3, 1])
    with col_model:
        model_type = st.selectbox("Model type", ["Classic ML (.sav)", "Deep Learning (.h5)"],
                                  key=f"model_type_{model_name}")
    model = None
    if model_type == "Classic ML (.sav)":
        model = load_pickle_model(model_name)
        if model is None:
            st.error(f"Classic ML model not found at `saved_models/{MODEL_FILES[model_name]}`.")
            return
    else:
        model, info = load_dl_model(model_name)
        if model is None:
            st.warning(f"Deep Learning model not available ({info}). Train via `python train_deep_learning.py`.")
            return

    with col_info:
        st.caption(f"Model loaded ✔  •  {model_type}  •  Features: {len(FEATURE_LABELS[model_name])}")

    # ── Feature inputs ──
    feature_meta = FEATURE_META[model_name]
    feature_names = [f[0] for f in feature_meta]
    default_values = get_default_row(model_name)
    inputs = []

    st.markdown('<div class="feature-section-title">Patient Feature Inputs</div>', unsafe_allow_html=True)
    cols_per_row = 3
    col_groups = [st.columns(cols_per_row) for _ in range((len(feature_meta) + cols_per_row - 1) // cols_per_row)]
    for idx, (raw_name, display_name, help_text) in enumerate(feature_meta):
        row_idx = idx // cols_per_row
        col_idx = idx % cols_per_row
        default_val = float(default_values[idx]) if idx < len(default_values) else 0.0
        with col_groups[row_idx][col_idx]:
            value = st.number_input(
                display_name,
                value=default_val,
                step=0.1,
                format="%.4f",
                help=help_text,
                key=f"{model_name}_{raw_name}",
            )
            inputs.append(float(value))

    st.markdown("---")

    # ── Explanation toggles ──
    col_sh, col_lm, col_btn = st.columns([1, 1, 2])
    with col_sh:
        enable_shap = st.checkbox("Show SHAP", key=f"shap_{model_name}")
    with col_lm:
        enable_lime = st.checkbox(
            "Show LIME",
            key=f"lime_{model_name}",
            disabled=(model_type != "Classic ML (.sav)"),
            help="LIME is available for Classic ML models only.",
        )

    with col_btn:
        predict_btn = st.button(f"🔮  Run {model_name} Prediction", key=f"btn_{model_name}",
                                use_container_width=True)

    if predict_btn:
        sample = np.array(inputs).reshape(1, -1)
        try:
            prediction = model.predict(sample)
            if model_type == "Deep Learning (.h5)":
                predicted_label = int(float(np.array(prediction).reshape(-1)[0]) > 0.5)
            else:
                predicted_label = int(np.array(prediction).reshape(-1)[0])

            # Confidence
            confidence_pct = None
            if model_type == "Classic ML (.sav)" and hasattr(model, "predict_proba"):
                proba = model.predict_proba(sample)[0]
                confidence_pct = float(proba[predicted_label]) * 100
            elif model_type == "Deep Learning (.h5)":
                raw = float(np.array(model.predict(sample)).reshape(-1)[0])
                confidence_pct = raw * 100 if predicted_label == 1 else (1 - raw) * 100

            # Result banner
            if predicted_label == 1:
                st.markdown(
                    f'<div class="result-positive">⚠️  {icon} <strong>{model_name} risk: POSITIVE</strong> — '
                    f'This patient shows signs of {model_name.lower()}. Please consult a clinician.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-negative">✅  {icon} <strong>{model_name} risk: NEGATIVE</strong> — '
                    f'No immediate {model_name.lower()} risk detected based on entered data.</div>',
                    unsafe_allow_html=True,
                )

            # Confidence bar
            if confidence_pct is not None:
                bar_color = "#e05050" if predicted_label == 1 else "#3daf6e"
                st.markdown(
                    f"""<div style="margin-top:10px">
                    <span style="font-size:0.8rem;color:#7bbdcc">Model confidence: <strong style="color:#e0f4fa">{confidence_pct:.1f}%</strong></span>
                    <div class="conf-bar-wrap">
                        <div class="conf-bar-fill" style="width:{confidence_pct:.1f}%;background:{bar_color}"></div>
                    </div></div>""",
                    unsafe_allow_html=True,
                )
                st.caption("⚠️ This is a decision-support tool, not a certified diagnosis. Always consult a qualified clinician.")

            # Explanations
            if enable_shap:
                try_shap_explain(model, feature_names, inputs, model_name)
            if enable_lime and model_type == "Classic ML (.sav)":
                try_lime_explain(model, feature_names, inputs, model_name)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


# ── Dataset quality page ───────────────────────────────────────────────────────
def dataset_quality_page():
    page_header("📊", "Dataset Quality Review",
                "Inspect dataset completeness, distribution, and suitability before retraining.")
    for model_name in DATASET_FILES:
        st.subheader(f"{DISEASE_ICONS[model_name]}  {model_name}")
        df = load_dataset(model_name)
        if df.empty:
            st.warning(f"Dataset not found for {model_name}.")
            continue
        missing_total = int(df.isna().sum().sum())
        completeness = 100.0 * (1 - missing_total / (len(df) * len(df.columns)))
        _, target = DATASET_FILES[model_name]
        if target in df.columns:
            class_counts = df[target].value_counts()
            class_balance = " | ".join([f"Class {k}: {v}" for k, v in class_counts.items()])
        else:
            class_balance = "N/A"

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Features", str(len(df.columns) - 1))
        c3.metric("Completeness", f"{completeness:.1f}%")
        c4.metric("Missing Cells", str(missing_total))

        st.caption(f"Class distribution: {class_balance}")

        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.dataframe(df.head(5), use_container_width=True)
        with col_b:
            missing_series = df.isna().sum()
            missing_series = missing_series[missing_series > 0]
            if not missing_series.empty:
                st.write("Columns with missing values:")
                st.bar_chart(missing_series)
            else:
                st.success("No missing values detected.")

        with st.expander("Numeric summary"):
            st.dataframe(df.describe(), use_container_width=True)
        st.divider()


# ── Medical collaboration page ─────────────────────────────────────────────────
def medical_collaboration_page():
    page_header("🏥", "Medical Collaboration & Clinical Validation",
                "Log hospital feedback to track real-world model accuracy over time.")

    with st.form("clinical_feedback_form"):
        c1, c2 = st.columns(2)
        with c1:
            hospital_name = st.text_input("Hospital / Clinic Name")
            clinician_name = st.text_input("Clinician Name")
            model_name = st.selectbox("Disease Model", list(DATASET_FILES.keys()))
        with c2:
            prediction_outcome = st.selectbox("Model Prediction", ["Positive", "Negative"])
            clinical_outcome = st.selectbox("Clinical Ground Truth", ["Positive", "Negative"])
            notes = st.text_area("Clinical Notes (optional)", height=95)
        submitted = st.form_submit_button("💾  Save Validation Record", use_container_width=True)

    if submitted:
        if not hospital_name.strip() or not clinician_name.strip():
            st.warning("Please fill in hospital and clinician name before saving.")
        else:
            record = pd.DataFrame([{
                "timestamp": datetime.utcnow().isoformat(),
                "hospital": hospital_name.strip(),
                "clinician": clinician_name.strip(),
                "model": model_name,
                "prediction": prediction_outcome,
                "ground_truth": clinical_outcome,
                "is_correct": prediction_outcome == clinical_outcome,
                "notes": notes.strip(),
            }])
            if os.path.exists(CLINICAL_LOG_PATH):
                existing = pd.read_csv(CLINICAL_LOG_PATH)
                output = pd.concat([existing, record], ignore_index=True)
            else:
                output = record
            output.to_csv(CLINICAL_LOG_PATH, index=False)
            st.success("✅ Validation record saved successfully.")

    if os.path.exists(CLINICAL_LOG_PATH):
        log_df = pd.read_csv(CLINICAL_LOG_PATH)
        if not log_df.empty:
            st.subheader("Validation Log")

            # Summary metrics
            overall_acc = 100.0 * float(log_df["is_correct"].mean())
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Total Records", str(len(log_df)))
            mc2.metric("Overall Accuracy", f"{overall_acc:.1f}%")
            mc3.metric("Hospitals", str(log_df["hospital"].nunique()))

            # Per-model accuracy chart
            model_acc = (log_df.groupby("model")["is_correct"]
                         .mean()
                         .mul(100)
                         .round(1)
                         .rename("Accuracy (%)"))
            col_chart, col_table = st.columns([1, 2])
            with col_chart:
                st.caption("Accuracy by model")
                st.bar_chart(model_acc)
            with col_table:
                st.caption("All records")
                st.dataframe(log_df, use_container_width=True, hide_index=True)

            # CSV download
            csv_bytes = log_df.to_csv(index=False).encode()
            st.download_button("⬇️  Download CSV", data=csv_bytes,
                               file_name="clinical_validation_log.csv", mime="text/csv")


# ── Real-time monitoring page ──────────────────────────────────────────────────
def realtime_monitoring_page():
    page_header("📡", "Real-Time Wearable Monitoring",
                "Ingest live vitals over MQTT or generate synthetic samples for demonstration.")

    # ── Session state init ──
    if "stream_data" not in st.session_state:
        st.session_state.stream_data = []
    if "mqtt_client" not in st.session_state:
        st.session_state.mqtt_client = MQTTWearableClient() if _MQTT_AVAILABLE else None

    # ── Risk scoring ──
    def build_stream_row(heart_rate, spo2, glucose, timestamp=None):
        warnings = []
        if heart_rate < 50 or heart_rate > 120:
            warnings.append(f"HR={heart_rate} out of normal range")
        if spo2 < 92:
            warnings.append(f"SpO₂={spo2:.1f}% critically low")
        if glucose > 180:
            warnings.append(f"Glucose={glucose:.0f} mg/dL elevated")
        risk_score = float((heart_rate / 200.0) + ((100 - spo2) / 20.0) + (glucose / 300.0))
        risk_label = "High Risk" if risk_score > 1.2 else "Normal"
        return {
            "timestamp": timestamp or datetime.utcnow().strftime("%H:%M:%S"),
            "heart_rate": int(heart_rate),
            "spo2": round(float(spo2), 1),
            "glucose": round(float(glucose), 1),
            "risk_score": round(risk_score, 3),
            "risk_label": risk_label,
            "alerts": "; ".join(warnings),
        }

    def ingest_payloads(payloads):
        accepted = 0
        for p in payloads:
            hr, o2, glc = p.get("heart_rate"), p.get("spo2"), p.get("glucose")
            if None in (hr, o2, glc):
                continue
            st.session_state.stream_data.append(
                build_stream_row(float(hr), float(o2), float(glc), p.get("timestamp"))
            )
            accepted += 1
        return accepted

    # ── MQTT section ──
    mqtt_client = st.session_state.mqtt_client
    st.subheader("MQTT Wearable Connection")

    if not _MQTT_AVAILABLE:
        st.warning("paho-mqtt is not installed. MQTT features are unavailable. Run: `pip install paho-mqtt`")
    else:
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            mqtt_host = st.text_input("Broker Host", value="localhost")
        with mc2:
            mqtt_port = st.number_input("Port", min_value=1, max_value=65535, value=1883)
        with mc3:
            mqtt_topic = st.text_input("Topic", value="health/wearable/vitals")

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("🔌 Connect MQTT"):
                try:
                    client_id = f"medipredict-{np.random.randint(1000, 9999)}"
                    mqtt_client.connect(mqtt_host, int(mqtt_port), mqtt_topic, client_id=client_id)
                    st.success(f"Connected to {mqtt_host}:{int(mqtt_port)}")
                except Exception as exc:
                    st.error(f"MQTT connection failed: {exc}")
        with b2:
            if st.button("📥 Pull Messages"):
                payloads = mqtt_client.pull_messages()
                accepted = ingest_payloads(payloads)
                st.info(f"Pulled {len(payloads)} messages — {accepted} accepted.")
        with b3:
            if st.button("🔴 Disconnect"):
                mqtt_client.disconnect()
                st.warning("Disconnected.")

        status_color = "#3daf6e" if (mqtt_client and mqtt_client.connected) else "#888"
        st.caption(
            f'<span style="color:{status_color}">●</span>  MQTT: '
            f'{"Connected" if (mqtt_client and mqtt_client.connected) else "Disconnected"} &nbsp;|&nbsp; '
            f'Expected payload: <code>{{"heart_rate":82,"spo2":97.4,"glucose":118,"timestamp":"16:20:00"}}</code>',
            unsafe_allow_html=True,
        )

        auto_col1, auto_col2 = st.columns([1, 2])
        with auto_col1:
            auto_poll = st.checkbox("Auto polling", value=False)
        with auto_col2:
            poll_interval = st.slider("Interval (s)", 1, 15, 3)
        if auto_poll:
            try:
                from streamlit_autorefresh import st_autorefresh
                st_autorefresh(interval=poll_interval * 1000, key="mqtt_auto")
                if mqtt_client and mqtt_client.connected:
                    ingest_payloads(mqtt_client.pull_messages())
            except ImportError:
                st.warning("Install `streamlit-autorefresh` for auto polling.")

    st.divider()

    # ── Simulate sample ──
    col_gen, col_clr = st.columns([1, 1])
    with col_gen:
        if st.button("⚡ Generate Synthetic Sample"):
            hr = int(np.clip(np.random.normal(78, 12), 45, 165))
            o2 = float(np.clip(np.random.normal(97, 1.5), 88, 100))
            glc = float(np.clip(np.random.normal(115, 18), 70, 220))
            st.session_state.stream_data.append(build_stream_row(hr, o2, glc))
    with col_clr:
        if st.button("🗑️ Clear Stream Data"):
            st.session_state.stream_data = []

    # ── Live data display ──
    if st.session_state.stream_data:
        stream_df = pd.DataFrame(st.session_state.stream_data)
        latest = stream_df.iloc[-1]

        # Gauge-style metric row
        st.subheader("Latest Reading")
        risk_cls = "risk-high" if latest["risk_label"] == "High Risk" else "risk-normal"
        risk_icon = "⚠️" if latest["risk_label"] == "High Risk" else "✅"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Heart Rate", f"{latest['heart_rate']} bpm",
                  delta=None, help="Normal: 60–100 bpm")
        m2.metric("SpO₂", f"{latest['spo2']}%",
                  delta=None, help="Normal: ≥ 95%")
        m3.metric("Glucose", f"{latest['glucose']} mg/dL",
                  delta=None, help="Normal fasting: 70–100 mg/dL")
        m4.metric("Risk Score", f"{latest['risk_score']:.3f}")
        st.markdown(
            f'<div style="margin-bottom:1rem">{risk_icon} Risk level: '
            f'<span class="{risk_cls}">{latest["risk_label"]}</span></div>',
            unsafe_allow_html=True,
        )
        if latest.get("alerts"):
            st.warning(f"⚠️ Alerts: {latest['alerts']}")

        # Trend chart
        st.subheader("Vital Trends")
        st.line_chart(
            stream_df[["heart_rate", "spo2", "glucose"]].tail(50),
            use_container_width=True,
        )
        with st.expander("Full stream log"):
            st.dataframe(stream_df, use_container_width=True, hide_index=True)
    else:
        st.info("No data yet. Click **Generate Synthetic Sample** or connect an MQTT source.")


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🩺 MediPredict</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">AI Disease Risk Platform</div>', unsafe_allow_html=True)

    selected = option_menu(
        menu_title="Navigation",
        options=[
            "Diabetes Prediction",
            "Heart Disease Prediction",
            "Parkinsons Prediction",
            "Dataset Quality",
            "Medical Collaboration",
            "Real-Time Monitoring",
        ],
        menu_icon="hospital-fill",
        icons=["activity", "heart-pulse", "brain", "database", "clipboard2-pulse", "wifi"],
        default_index=0,
        styles={
            "container": {"background-color": "transparent", "padding": "0"},
            "icon": {"color": "#5ecfeb", "font-size": "15px"},
            "nav-link": {
                "font-size": "14px",
                "color": "#b8d4de",
                "border-radius": "8px",
                "margin": "2px 0",
            },
            "nav-link-selected": {
                "background-color": "#1a4a5c",
                "color": "#e0f4fa",
                "font-weight": "500",
            },
        },
    )

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-version">v2.0 · Decision Support Only<br>'
        'Not a certified diagnostic tool.</div>',
        unsafe_allow_html=True,
    )

# ── Route to page ──────────────────────────────────────────────────────────────
if selected == "Diabetes Prediction":
    render_prediction_page("Diabetes")
elif selected == "Heart Disease Prediction":
    render_prediction_page("Heart Disease")
elif selected == "Parkinsons Prediction":
    render_prediction_page("Parkinsons")
elif selected == "Dataset Quality":
    dataset_quality_page()
elif selected == "Medical Collaboration":
    medical_collaboration_page()
elif selected == "Real-Time Monitoring":
    realtime_monitoring_page()