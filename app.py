from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ---------------------------------------------------------------------
# App configuration and model loading
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="CardioLens | Heart Health Model",
    page_icon="♥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATHS = [
    BASE_DIR / "models" / "heart_disease_model.pkl",
    BASE_DIR / "heart_disease_model.pkl",
]
SCALER_PATHS = [
    BASE_DIR / "models" / "scaler.pkl",
    BASE_DIR / "scaler.pkl",
]

FEATURE_ORDER = [
    "Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak",
    "Sex_M", "ChestPainType_ATA", "ChestPainType_NAP", "ChestPainType_TA",
    "RestingECG_Normal", "RestingECG_ST", "ExerciseAngina_Y",
    "ST_Slope_Flat", "ST_Slope_Up",
]
NUMERIC_COLUMNS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]

@st.cache_resource(show_spinner="Loading the trained model…")
def load_artifacts():
    model_path = next((p for p in MODEL_PATHS if p.exists()), None)
    scaler_path = next((p for p in SCALER_PATHS if p.exists()), None)
    if model_path is None or scaler_path is None:
        raise FileNotFoundError(
            "Model files are missing. Expected models/heart_disease_model.pkl "
            "and models/scaler.pkl beside app.py."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
    expected = list(getattr(model, "feature_names_in_", []))
    if expected and expected != FEATURE_ORDER:
        raise ValueError("The model feature schema does not match this app.")
    scaler_features = list(getattr(scaler, "feature_names_in_", []))
    if scaler_features and scaler_features != NUMERIC_COLUMNS:
        raise ValueError("The scaler feature schema does not match this app.")
    return model, scaler

try:
    model, scaler = load_artifacts()
    artifacts_ready = True
except Exception as exc:
    model, scaler = None, None
    artifacts_ready = False
    load_error = str(exc)

# ---------------------------------------------------------------------
# Theme: all custom colors are explicitly paired for light and dark mode.
# ---------------------------------------------------------------------
if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "Light"

theme = st.session_state.ui_theme
dark = theme == "Dark"

if dark:
    C = {
        "bg": "#0B1220", "surface": "#111C2E", "surface2": "#17243A",
        "text": "#F1F5F9", "muted": "#A9B8CC", "border": "#2A3A52",
        "accent": "#60A5FA", "accent_hover": "#93C5FD",
        "green": "#34D399", "red": "#FDA4AF", "input": "#142238",
        "shadow": "0 8px 28px rgba(0,0,0,.22)",
    }
else:
    C = {
        "bg": "#F4F7FB", "surface": "#FFFFFF", "surface2": "#EEF3F9",
        "text": "#17243A", "muted": "#52647C", "border": "#DCE5EF",
        "accent": "#1769AA", "accent_hover": "#0E548E",
        "green": "#087F5B", "red": "#B4233A", "input": "#FFFFFF",
        "shadow": "0 8px 28px rgba(27,52,82,.07)",
    }

st.markdown(f"""
<style>
:root {{
  color-scheme: {"dark" if dark else "light"};
  --app-bg: {C["bg"]}; --surface: {C["surface"]};
  --surface-2: {C["surface2"]}; --app-text: {C["text"]};
  --muted: {C["muted"]}; --border: {C["border"]};
  --accent: {C["accent"]}; --accent-hover: {C["accent_hover"]};
}}
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
  background: var(--app-bg) !important; color: var(--app-text) !important;
}}
[data-testid="stAppViewContainer"] * {{ color-scheme: {"dark" if dark else "light"}; }}
[data-testid="stMain"] .block-container {{
  max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem;
}}
[data-testid="stSidebar"] {{
  background: var(--surface) !important; border-right: 1px solid var(--border);
}}
[data-testid="stSidebar"] * {{ color: var(--app-text) !important; }}
h1,h2,h3,h4,p,li,label,.stMarkdown,.stCaption,.stText {{
  color: var(--app-text);
}}
p,li,[data-testid="stCaptionContainer"] {{ color: var(--muted); }}
[data-testid="stMetric"] {{
  background: var(--surface) !important; border: 1px solid var(--border);
  border-radius: 16px; padding: 17px 18px; box-shadow: var(--shadow);
}}
[data-testid="stMetricLabel"] p {{ color: var(--muted) !important; }}
[data-testid="stMetricValue"] {{ color: var(--app-text) !important; }}
[data-testid="stMetricDelta"] {{ color: var(--muted) !important; }}
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {{
  background: {C["input"]} !important; color: {C["text"]} !important;
  border-color: var(--border) !important; border-radius: 10px !important;
}}
input, textarea {{ color: {C["text"]} !important; }}
div[data-baseweb="select"] *, [data-baseweb="popover"] *,
[role="listbox"] *, [role="option"] {{
  color: {C["text"]} !important;
}}
[role="listbox"], [data-baseweb="popover"] {{
  background: {C["surface"]} !important;
}}
.stButton > button, .stFormSubmitButton > button {{
  width: 100%; min-height: 46px; border-radius: 11px;
  background: {C["accent"]}; color: #FFFFFF !important;
  border: 1px solid {C["accent"]}; font-weight: 650;
}}
.stButton > button:hover, .stFormSubmitButton > button:hover {{
  background: {C["accent_hover"]}; border-color: {C["accent_hover"]};
  color: #FFFFFF !important;
}}
button[kind="secondary"] {{
  background: var(--surface) !important; color: var(--app-text) !important;
  border-color: var(--border) !important;
}}
hr {{ border-color: var(--border) !important; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stForm"] {{
  background: var(--surface); border: 1px solid var(--border);
  padding: 22px; border-radius: 18px;
}}
[data-testid="stExpander"] {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px;
}}
.hero {{
  background: linear-gradient(120deg, {C["surface"]}, {C["surface2"]});
  border: 1px solid var(--border); border-radius: 22px;
  padding: 30px 32px; margin-bottom: 22px;
}}
.eyebrow {{ color: {C["accent"]}; font-size: .78rem; font-weight: 750;
  letter-spacing: .13em; text-transform: uppercase; }}
.hero h1 {{ font-size: clamp(2rem, 4vw, 3rem); line-height: 1.12;
  letter-spacing: -.04em; margin: 10px 0 12px; color: {C["text"]}; }}
.hero p {{ max-width: 760px; font-size: 1.02rem; line-height: 1.65;
  color: {C["muted"]}; margin-bottom: 0; }}
.panel {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; padding: 20px 22px; box-shadow: var(--shadow);
}}
.panel-title {{ font-size: 1.04rem; font-weight: 700; margin-bottom: 5px; }}
.muted {{ color: {C["muted"]}; }}
.result-good, .result-watch {{
  border-radius: 16px; padding: 22px; border: 1px solid;
  background: {C["surface"]};
}}
.result-good {{ border-color: {C["green"]}; }}
.result-watch {{ border-color: {C["red"]}; }}
.result-label {{ font-size: 1.3rem; font-weight: 750; }}
.result-value {{ font-size: 2.4rem; font-weight: 800; letter-spacing: -.04em; }}
.footer {{ color: {C["muted"]}; font-size: .82rem; text-align: center;
  padding-top: 24px; }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Sidebar navigation and theme switch
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ♥ CardioLens")
    st.caption("HEART HEALTH • ML ANALYTICS")
    st.divider()
    st.markdown("**Appearance**")
    st.radio(
        "Choose interface theme", ["Light", "Dark"],
        key="ui_theme", horizontal=True, label_visibility="collapsed",
    )
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Patient assessment", "Model insights", "About"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Model information**")
    st.markdown("**Algorithm**  \nLogistic Regression")
    st.markdown("**Reported accuracy**  \n89.13%")
    st.markdown("**Input variables**  \n11 clinical / demographic inputs")
    st.divider()
    st.caption("A portfolio machine-learning demonstration by Ansh Gupta.")

# Theme selection triggers rerun; the selected value is applied to every page.
if not artifacts_ready:
    st.error(f"Unable to load prediction artifacts: {load_error}")
    st.info("Check that both model files are present in the `models/` directory.")
    st.stop()

# ---------------------------------------------------------------------
# Shared page header
# ---------------------------------------------------------------------
def page_header(kicker, title, description):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{kicker}</div>'
        f'<h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )

def footer():
    st.markdown(
        '<div class="footer">CardioLens · Machine Learning Demonstration · '
        'Not a medical device or diagnostic service</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
if page == "Overview":
    page_header(
        "DATA SCIENCE PROJECT / 01",
        "Heart health, explored through machine learning.",
        "An interactive demonstration of a Logistic Regression model trained "
        "to classify heart-disease outcomes from a set of clinical attributes.",
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test accuracy", "89.13%")
    m2.metric("Recall", "91.18%")
    m3.metric("ROC–AUC", "0.9341")
    m4.metric("Model", "Logistic Regression")

    st.markdown("### Explore the application")
    a, b = st.columns(2)
    with a:
        st.markdown(
            '<div class="panel"><div class="panel-title">Patient assessment</div>'
            '<p class="muted">Enter the supported patient attributes and run '
            'the trained model to inspect its predicted class and model score.</p>'
            '</div>', unsafe_allow_html=True
        )
    with b:
        st.markdown(
            '<div class="panel"><div class="panel-title">Model insights</div>'
            '<p class="muted">Review the model coefficients and the reported '
            'evaluation metrics used to describe the trained classifier.</p>'
            '</div>', unsafe_allow_html=True
        )
    st.markdown("### Project workflow")
    st.write("1. Collect patient attributes.")
    st.write("2. Apply the saved StandardScaler to the five numerical variables.")
    st.write("3. Encode categorical variables using the same one-hot column schema.")
    st.write("4. Generate a class prediction and the model's probability-like score.")
    st.info(
        "The displayed evaluation metrics are the project results supplied with "
        "the model. They describe evaluation data, not guaranteed performance "
        "on new patients."
    )
    footer()

# ---------------------------------------------------------------------
# Patient assessment
# ---------------------------------------------------------------------
elif page == "Patient assessment":
    page_header(
        "MODEL INFERENCE / 02",
        "Patient assessment",
        "Provide the model inputs below. All fields are required to produce a prediction.",
    )
    st.warning(
        "For educational demonstration only. Do not use this output to diagnose, "
        "rule out, or make treatment decisions about heart disease."
    )
    with st.form("patient_form", clear_on_submit=False):
        st.markdown("#### Demographic information")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=120, value=45, step=1)
        with c2:
            sex = st.selectbox("Sex (dataset category)", ["Male", "Female"])

        st.markdown("#### Clinical measurements")
        c1, c2, c3 = st.columns(3)
        with c1:
            resting_bp = st.number_input(
                "Resting blood pressure (mmHg)", min_value=50, max_value=250,
                value=120, step=1, help="Resting systolic blood pressure."
            )
        with c2:
            cholesterol = st.number_input(
                "Serum cholesterol (mg/dL)", min_value=0, max_value=700,
                value=200, step=1
            )
        with c3:
            max_hr = st.number_input(
                "Maximum heart rate (bpm)", min_value=50, max_value=250,
                value=150, step=1
            )

        c1, c2 = st.columns(2)
        with c1:
            fasting_bs = st.selectbox(
                "Fasting blood sugar above 120 mg/dL", ["No", "Yes"]
            )
            resting_ecg = st.selectbox(
                "Resting ECG", ["Normal", "ST", "LVH"]
            )
        with c2:
            exercise_angina = st.selectbox(
                "Exercise-induced angina", ["No", "Yes"]
            )
            chest_pain = st.selectbox(
                "Chest pain type", ["ASY", "ATA", "NAP", "TA"],
                help="ASY: asymptomatic; ATA: atypical angina; NAP: non-anginal pain; TA: typical angina."
            )

        st.markdown("#### Exercise-related measurement")
        c1, c2 = st.columns(2)
        with c1:
            oldpeak = st.number_input(
                "Oldpeak (ST depression)", min_value=-3.0, max_value=10.0,
                value=0.0, step=0.1, format="%.1f"
            )
        with c2:
            st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

        submitted = st.form_submit_button("Run model assessment", type="primary")

    if submitted:
        # Exact training schema: 15 columns, in the model's stored order.
        row = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": 1 if fasting_bs == "Yes" else 0,
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            "Sex_M": 1 if sex == "Male" else 0,
            "ChestPainType_ATA": 1 if chest_pain == "ATA" else 0,
            "ChestPainType_NAP": 1 if chest_pain == "NAP" else 0,
            "ChestPainType_TA": 1 if chest_pain == "TA" else 0,
            "RestingECG_Normal": 1 if resting_ecg == "Normal" else 0,
            "RestingECG_ST": 1 if resting_ecg == "ST" else 0,
            "ExerciseAngina_Y": 1 if exercise_angina == "Yes" else 0,
            "ST_Slope_Flat": 1 if st_slope == "Flat" else 0,
            "ST_Slope_Up": 1 if st_slope == "Up" else 0,
        }
        input_df = pd.DataFrame([row], columns=FEATURE_ORDER)
        input_df[NUMERIC_COLUMNS] = scaler.transform(input_df[NUMERIC_COLUMNS])

        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        positive_index = list(model.classes_).index(1)
        negative_index = list(model.classes_).index(0)
        positive_score = float(probabilities[positive_index])
        negative_score = float(probabilities[negative_index])

        st.divider()
        st.markdown("### Model output")
        if prediction == 1:
            st.markdown(
                f'<div class="result-watch"><div class="result-label" '
                f'style="color:{C["red"]}">Model classified this record as: '
                f'Class 1</div><div class="result-value" '
                f'style="color:{C["red"]}">{positive_score:.1%}</div>'
                f'<p class="muted">Model score for the heart-disease-positive class</p></div>',
                unsafe_allow_html=True,
            )
            st.error(
                "The model output is positive. This is not a diagnosis. "
                "A qualified healthcare professional should assess symptoms "
                "and clinical findings."
            )
        else:
            st.markdown(
                f'<div class="result-good"><div class="result-label" '
                f'style="color:{C["green"]}">Model classified this record as: '
                f'Class 0</div><div class="result-value" '
                f'style="color:{C["green"]}">{negative_score:.1%}</div>'
                f'<p class="muted">Model score for the heart-disease-negative class</p></div>',
                unsafe_allow_html=True,
            )
            st.info(
                "The model output is negative. This does not rule out heart disease "
                "or replace clinical evaluation."
            )

        st.caption(
            "Important: predict_proba output is shown as the model's class score. "
            "It has not been established here as a calibrated clinical probability."
        )
        left, right = st.columns(2)
        with left:
            st.metric("Positive-class score", f"{positive_score:.1%}")
        with right:
            st.metric("Negative-class score", f"{negative_score:.1%}")

        with st.expander("View submitted input summary"):
            summary = pd.DataFrame(
                [
                    ("Age", f"{age} years"),
                    ("Sex", sex),
                    ("Resting blood pressure", f"{resting_bp} mmHg"),
                    ("Cholesterol", f"{cholesterol} mg/dL"),
                    ("Fasting blood sugar >120 mg/dL", fasting_bs),
                    ("Resting ECG", resting_ecg),
                    ("Maximum heart rate", f"{max_hr} bpm"),
                    ("Exercise-induced angina", exercise_angina),
                    ("Oldpeak", f"{oldpeak:.1f}"),
                    ("Chest pain type", chest_pain),
                    ("ST slope", st_slope),
                ],
                columns=["Input", "Value"],
            )
            st.dataframe(summary, use_container_width=True, hide_index=True)
    footer()

# ---------------------------------------------------------------------
# Model insights
# ---------------------------------------------------------------------
elif page == "Model insights":
    page_header(
        "MODEL INTERPRETABILITY / 03",
        "Inside the model",
        "A transparent view of the saved Logistic Regression estimator and "
        "the evaluation metrics reported for this project.",
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", "89.13%")
    m2.metric("Recall", "91.18%")
    m3.metric("ROC–AUC", "0.9341")

    st.markdown("### Model coefficient overview")
    if hasattr(model, "coef_"):
        coef = pd.DataFrame({
            "Feature": FEATURE_ORDER,
            "Coefficient": np.asarray(model.coef_).ravel(),
        })
        coef["Absolute magnitude"] = coef["Coefficient"].abs()
        coef = coef.sort_values("Absolute magnitude", ascending=True)
        fig = px.bar(
            coef, x="Coefficient", y="Feature", orientation="h",
            color="Coefficient",
            color_continuous_scale=["#D97786", "#A7B4C6", "#168A72"],
            title="Logistic Regression coefficients",
        )
        fig.update_layout(
            height=560, paper_bgcolor=C["surface"], plot_bgcolor=C["surface"],
            font_color=C["text"], coloraxis_showscale=False,
            margin=dict(l=10, r=15, t=55, b=20),
        )
        fig.update_xaxes(title="Coefficient (model scale)", zeroline=True,
                         gridcolor=C["border"])
        fig.update_yaxes(title="", gridcolor=C["border"])
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Coefficient sign indicates direction of association with the model's "
            "positive class, holding other encoded inputs constant. Magnitudes "
            "should be interpreted cautiously because binary and scaled numerical "
            "features have different units."
        )
    else:
        st.info("Coefficient details are not available for this estimator.")

    st.markdown("### Evaluation metrics")
    metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Recall", "ROC-AUC"],
        "Reported result": ["89.13%", "91.18%", "0.9341"],
        "What it describes": [
            "Share of all test records classified correctly.",
            "Share of positive cases correctly identified in the evaluation set.",
            "Ability to rank positive cases above negative cases across thresholds.",
        ],
    })
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.warning(
        "These are the reported project metrics. The confusion matrix, precision, "
        "F1-score, validation protocol and threshold analysis are not reconstructed "
        "in this interface because they are not loaded from the supplied artifacts."
    )
    footer()

# ---------------------------------------------------------------------
# About
# ---------------------------------------------------------------------
else:
    page_header(
        "PROJECT NOTES / 04",
        "About this project",
        "A machine-learning portfolio project demonstrating a complete inference "
        "path from structured patient inputs to a trained classifier output.",
    )
    st.markdown("### Dataset features used")
    feature_table = pd.DataFrame([
        ("Age", "Age in years"),
        ("Sex", "Dataset category: Male / Female"),
        ("ChestPainType", "ASY, ATA, NAP or TA"),
        ("RestingBP", "Resting blood pressure (mmHg)"),
        ("Cholesterol", "Serum cholesterol (mg/dL)"),
        ("FastingBS", "Fasting blood sugar above 120 mg/dL"),
        ("RestingECG", "Normal, ST or LVH"),
        ("MaxHR", "Maximum heart rate"),
        ("ExerciseAngina", "Exercise-induced angina"),
        ("Oldpeak", "ST depression value"),
        ("ST_Slope", "Up, Flat or Down"),
    ], columns=["Variable", "Description"])
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

    st.markdown("### Inference pipeline")
    st.code(
        "Patient inputs\n"
        "    ↓\n"
        "Categorical encoding (training-compatible columns)\n"
        "    ↓\n"
        "StandardScaler on Age, RestingBP, Cholesterol, MaxHR, Oldpeak\n"
        "    ↓\n"
        "Logistic Regression\n"
        "    ↓\n"
        "Predicted class + predict_proba scores",
        language="text",
    )
    st.markdown("### Technology")
    st.write("Python · Pandas · NumPy · Scikit-learn · Joblib · Streamlit · Plotly")
    st.markdown("### Limitations and responsible use")
    st.write(
        "- This is an educational model demonstration, not a medical device."
    )
    st.write(
        "- Model outputs depend on the training dataset and may not generalize "
        "to every population or clinical setting."
    )
    st.write(
        "- A negative output must not be interpreted as proof that a person "
        "does not have heart disease."
    )
    st.write(
        "- Do not enter identifiable patient information. No patient history "
        "is intentionally stored by this application."
    )
    footer()
