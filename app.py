from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "heart_disease_model.pkl"
SCALER_PATH = ROOT / "models" / "scaler.pkl"

# These are the exact columns expected by the supplied LogisticRegression
# artifact. The order is intentionally fixed to match model.feature_names_in_.
MODEL_FEATURES = [
    "Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak",
    "Sex_M", "ChestPainType_ATA", "ChestPainType_NAP", "ChestPainType_TA",
    "RestingECG_Normal", "RestingECG_ST", "ExerciseAngina_Y",
    "ST_Slope_Flat", "ST_Slope_Up",
]
NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]

# Results transcribed from the uploaded HEART(2).ipynb notebook.
# These are held-out test-set results unless explicitly marked CV.
MODEL_RESULTS = pd.DataFrame(
    [
        {"Model": "Logistic Regression", "Accuracy": 89.13, "Recall": 91.18, "ROC-AUC": 0.9341},
        {"Model": "Decision Tree", "Accuracy": 75.00, "Recall": 76.47, "ROC-AUC": 0.7482},
        {"Model": "Random Forest", "Accuracy": 85.33, "Recall": 85.29, "ROC-AUC": 0.9302},
    ]
)

# Notebook-derived evaluation detail for Logistic Regression.
LR_CONFUSION = np.array([[71, 11], [9, 93]])
LR_CLASS_REPORT = pd.DataFrame(
    [
        {"Class": "0 — No heart disease", "Precision": 0.89, "Recall": 0.87, "F1-score": 0.88, "Support": 82},
        {"Class": "1 — Heart disease", "Precision": 0.89, "Recall": 0.91, "F1-score": 0.90, "Support": 102},
        {"Class": "Macro average", "Precision": 0.89, "Recall": 0.89, "F1-score": 0.89, "Support": 184},
        {"Class": "Weighted average", "Precision": 0.89, "Recall": 0.89, "F1-score": 0.89, "Support": 184},
    ]
)

# Notebook-derived Random Forest feature importance (top 10).
RF_IMPORTANCE = pd.DataFrame(
    [
        ("ST_Slope_Up", 0.171001),
        ("MaxHR", 0.123020),
        ("ST_Slope_Flat", 0.110290),
        ("Oldpeak", 0.103364),
        ("Age", 0.087082),
        ("Cholesterol", 0.085671),
        ("ExerciseAngina_Y", 0.082705),
        ("RestingBP", 0.074186),
        ("ChestPainType_ATA", 0.036545),
        ("Sex_M", 0.035165),
    ],
    columns=["Feature", "Importance"],
)

# Notebook-derived Decision Tree feature importance (top 10).
DT_IMPORTANCE = pd.DataFrame(
    [
        ("ST_Slope_Up", 0.705091),
        ("MaxHR", 0.103654),
        ("Oldpeak", 0.065247),
        ("Sex_M", 0.031559),
        ("ChestPainType_NAP", 0.031156),
        ("Cholesterol", 0.024272),
        ("RestingBP", 0.022157),
        ("Age", 0.012764),
        ("ChestPainType_ATA", 0.004101),
        ("FastingBS", 0.000000),
    ],
    columns=["Feature", "Importance"],
)

FEATURES = [
    ("Age", "Age in years", "Numeric"),
    ("Sex", "Male / Female dataset category", "Categorical"),
    ("Chest pain type", "ASY, ATA, NAP or TA", "Categorical"),
    ("Resting blood pressure", "Resting blood pressure (mmHg)", "Numeric"),
    ("Cholesterol", "Serum cholesterol (mg/dL)", "Numeric"),
    ("Fasting blood sugar", "1 if above 120 mg/dL; otherwise 0", "Binary"),
    ("Resting ECG", "Normal, ST or LVH", "Categorical"),
    ("Maximum heart rate", "Maximum heart rate achieved (bpm)", "Numeric"),
    ("Exercise angina", "Exercise-induced angina: Yes / No", "Categorical"),
    ("Oldpeak", "ST depression value", "Numeric"),
    ("ST slope", "Up, Flat or Down", "Categorical"),
]

THEMES = {
    "Light": {
        "page": "#F3F6FA", "sidebar": "#FFFFFF", "surface": "#FFFFFF",
        "surface_alt": "#EDF2F8", "text": "#17243A", "muted": "#52647C",
        "subtle": "#718096", "border": "#DCE5EF", "accent": "#1769AA",
        "accent_soft": "#E7F1FA", "success": "#147D64", "warning_bg": "#FFF7E6",
        "warning_text": "#76520D", "danger": "#B54758", "plot": "#FFFFFF",
        "input": "#FFFFFF", "shadow": "0 10px 28px rgba(26, 48, 75, .06)",
    },
    "Dark": {
        "page": "#101722", "sidebar": "#151F2D", "surface": "#1B2736",
        "surface_alt": "#243246", "text": "#F1F5FA", "muted": "#C0CCDA",
        "subtle": "#A1B0C2", "border": "#34465B", "accent": "#72B7F2",
        "accent_soft": "#213B54", "success": "#55C7A5", "warning_bg": "#40351F",
        "warning_text": "#FFE2A1", "danger": "#F08C9A", "plot": "#1B2736",
        "input": "#202D3D", "shadow": "0 10px 28px rgba(0, 0, 0, .18)",
    },
}

# ---------------------------------------------------------------------
# Theme selection and readable CSS
# ---------------------------------------------------------------------
if "site_theme" not in st.session_state:
    st.session_state.site_theme = "Light"

with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
          <div class="brand-title">❤️ Heart Disease Prediction</div>
          <div class="brand-caption">MACHINE LEARNING · HEALTH ANALYTICS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-section-label">APPEARANCE</div>', unsafe_allow_html=True)
    st.radio(
        "Choose appearance",
        ["Light", "Dark"],
        horizontal=True,
        key="site_theme",
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown('<div class="side-section-label">NAVIGATION</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        ["Overview", "Patient assessment", "Model insights", "About this project"],
        label_visibility="collapsed",
        key="active_page",
    )

theme_name = st.session_state.site_theme
C = THEMES[theme_name]
dark = theme_name == "Dark"

st.markdown(
    f"""
    <style>
    :root {{
      color-scheme: {"dark" if dark else "light"};
      --app-page: {C["page"]};
      --app-sidebar: {C["sidebar"]};
      --app-surface: {C["surface"]};
      --app-surface-alt: {C["surface_alt"]};
      --app-text: {C["text"]};
      --app-muted: {C["muted"]};
      --app-subtle: {C["subtle"]};
      --app-border: {C["border"]};
      --app-accent: {C["accent"]};
      --app-accent-soft: {C["accent_soft"]};
    }}
    html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {{
      background: var(--app-page) !important;
      color: var(--app-text) !important;
    }}
    [data-testid="stHeader"] {{ background: transparent !important; }}
    [data-testid="stSidebar"] {{
      background: var(--app-sidebar) !important;
      border-right: 1px solid var(--app-border);
    }}
    [data-testid="stSidebar"] > div:first-child {{ background: var(--app-sidebar) !important; }}
    [data-testid="stMain"] .block-container {{
      max-width: 1320px;
      padding-top: 2.1rem;
      padding-bottom: 2.2rem;
    }}
    [data-testid="stSidebar"] .block-container {{
      padding-top: 1.7rem;
    }}
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] span,
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
    label, legend, [data-testid="stCaptionContainer"], small {{
      color: var(--app-text) !important;
    }}
    [data-testid="stCaptionContainer"] p {{ color: var(--app-muted) !important; }}
    h1, h2, h3, h4, h5, h6 {{ color: var(--app-text) !important; letter-spacing: -.025em; }}
    a {{ color: var(--app-accent) !important; }}
    hr {{ border-color: var(--app-border) !important; }}
    [data-testid="stRadio"] label {{ color: var(--app-text) !important; }}
    [data-testid="stRadio"] div[role="radiogroup"] {{ gap: .65rem; }}
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea, [data-baseweb="select"] > div {{
      background: {C["input"]} !important;
      color: {C["text"]} !important;
      -webkit-text-fill-color: {C["text"]} !important;
      border-color: var(--app-border) !important;
      border-radius: 9px !important;
    }}
    [data-baseweb="select"] span, [data-baseweb="select"] input {{
      color: {C["text"]} !important;
      -webkit-text-fill-color: {C["text"]} !important;
    }}
    [data-testid="stNumberInput"] button {{
      background: {C["surface_alt"]} !important;
      color: {C["text"]} !important;
      border-color: var(--app-border) !important;
    }}
    [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {{
      background: {C["surface"]} !important;
      color: {C["text"]} !important;
      border: 1px solid var(--app-border) !important;
    }}
    [role="option"], [role="option"] * {{
      background: {C["surface"]} !important;
      color: {C["text"]} !important;
    }}
    [role="option"]:hover {{ background: {C["surface_alt"]} !important; }}
    [data-testid="stForm"] {{
      background: {C["surface"]} !important;
      border: 1px solid var(--app-border) !important;
      border-radius: 16px !important;
      padding: 1.1rem 1.2rem !important;
    }}
    [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {{
      background: {C["accent"]} !important;
      color: {"#102033" if dark else "#FFFFFF"} !important;
      border: 1px solid {C["accent"]} !important;
      border-radius: 9px !important;
      font-weight: 700 !important;
      min-height: 2.7rem;
    }}
    [data-testid="stButton"] button:hover, [data-testid="stFormSubmitButton"] button:hover {{
      filter: brightness(1.08);
      border-color: {C["accent"]} !important;
    }}
    [data-testid="stAlert"] {{ border-radius: 11px !important; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
      border: 1px solid var(--app-border) !important;
      border-radius: 10px !important;
      overflow: hidden;
    }}
    .brand-wrap {{ padding: .25rem .1rem 1.1rem; }}
    .brand-title {{ color: var(--app-text); font-size: 1.02rem; font-weight: 800; line-height: 1.3; }}
    .brand-caption {{ color: var(--app-subtle); font-size: .60rem; letter-spacing: .08em; margin-top: .45rem; }}
    .side-section-label {{ color: var(--app-muted); font-size: .65rem; font-weight: 800; letter-spacing: .12em; margin: .55rem 0 .65rem; }}
    .hero {{
      background: linear-gradient(120deg, {C["surface"]}, {C["surface_alt"]});
      border: 1px solid var(--app-border); border-radius: 20px;
      padding: 1.8rem 2rem; margin: 0 0 1.2rem;
      box-shadow: {C["shadow"]};
    }}
    .eyebrow {{ color: var(--app-accent); font-size: .64rem; font-weight: 850; letter-spacing: .16em; text-transform: uppercase; }}
    .hero-title {{ color: var(--app-text); font-size: clamp(1.9rem, 3.1vw, 2.75rem); line-height: 1.12; font-weight: 800; letter-spacing: -.045em; margin: .8rem 0 .65rem; }}
    .hero-copy {{ color: var(--app-muted); font-size: .94rem; line-height: 1.7; max-width: 850px; margin: 0; }}
    .metric-card {{
      background: {C["surface"]}; border: 1px solid var(--app-border); border-radius: 14px;
      padding: 1rem 1.1rem; min-height: 106px; box-shadow: {C["shadow"]};
    }}
    .metric-label {{ color: var(--app-muted); font-size: .72rem; margin-bottom: .55rem; }}
    .metric-value {{ color: var(--app-text); font-size: 1.75rem; font-weight: 780; line-height: 1.1; }}
    .metric-help {{ color: var(--app-subtle); font-size: .66rem; margin-top: .45rem; }}
    .info-card {{
      background: {C["surface"]}; border: 1px solid var(--app-border); border-radius: 14px;
      padding: 1.15rem 1.25rem; height: 100%; box-shadow: {C["shadow"]};
    }}
    .info-card h3 {{ font-size: 1rem; margin: 0 0 .5rem; color: var(--app-text); }}
    .info-card p {{ font-size: .84rem; line-height: 1.6; margin: 0; color: var(--app-muted); }}
    .section-kicker {{ color: var(--app-accent); font-size: .65rem; font-weight: 800; letter-spacing: .13em; }}
    .callout {{
      background: {C["warning_bg"]}; color: {C["warning_text"]};
      border: 1px solid {C["warning_text"]}55; border-radius: 10px;
      padding: .85rem 1rem; font-size: .78rem; line-height: 1.55; margin: .75rem 0 1rem;
    }}
    .result-panel {{
      background: {C["surface"]}; border: 1px solid var(--app-border); border-radius: 15px;
      padding: 1.25rem; box-shadow: {C["shadow"]};
    }}
    .result-title {{ font-size: 1.12rem; font-weight: 800; color: var(--app-text); margin-bottom: .35rem; }}
    .result-copy {{ color: var(--app-muted); font-size: .82rem; line-height: 1.6; }}
    .footer {{ text-align: center; color: var(--app-subtle); font-size: .67rem; padding: 1.8rem 0 .4rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Model loading and schema checks
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler file not found: {SCALER_PATH}")
    estimator = joblib.load(MODEL_PATH)
    fitted_scaler = joblib.load(SCALER_PATH)

    model_columns = list(getattr(estimator, "feature_names_in_", []))
    scaler_columns = list(getattr(fitted_scaler, "feature_names_in_", []))
    if model_columns and model_columns != MODEL_FEATURES:
        raise ValueError("The model feature schema does not match this app's expected input columns.")
    if scaler_columns and scaler_columns != NUMERIC_FEATURES:
        raise ValueError("The scaler feature schema does not match the expected numeric columns.")
    if getattr(estimator, "n_features_in_", len(MODEL_FEATURES)) != len(MODEL_FEATURES):
        raise ValueError("The model does not accept the expected 15 encoded input features.")
    return estimator, fitted_scaler


def hero(eyebrow: str, title: str, copy: str):
    st.markdown(
        f"""
        <section class="hero">
          <div class="eyebrow">{eyebrow}</div>
          <div class="hero-title">{title}</div>
          <p class="hero-copy">{copy}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, help_text: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, subtitle: str | None = None):
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)


def build_model_input(values: dict, fitted_scaler) -> pd.DataFrame:
    """Encode inputs exactly as get_dummies(drop_first=True) did in the notebook."""
    row = {
        "Age": float(values["Age"]),
        "RestingBP": float(values["RestingBP"]),
        "Cholesterol": float(values["Cholesterol"]),
        "FastingBS": int(values["FastingBS"]),
        "MaxHR": float(values["MaxHR"]),
        "Oldpeak": float(values["Oldpeak"]),
        "Sex_M": int(values["Sex"] == "M"),
        "ChestPainType_ATA": int(values["ChestPainType"] == "ATA"),
        "ChestPainType_NAP": int(values["ChestPainType"] == "NAP"),
        "ChestPainType_TA": int(values["ChestPainType"] == "TA"),
        "RestingECG_Normal": int(values["RestingECG"] == "Normal"),
        "RestingECG_ST": int(values["RestingECG"] == "ST"),
        "ExerciseAngina_Y": int(values["ExerciseAngina"] == "Y"),
        "ST_Slope_Flat": int(values["ST_Slope"] == "Flat"),
        "ST_Slope_Up": int(values["ST_Slope"] == "Up"),
    }
    frame = pd.DataFrame([row], columns=MODEL_FEATURES)
    # The notebook fitted StandardScaler on exactly these five columns.
    frame.loc[:, NUMERIC_FEATURES] = fitted_scaler.transform(frame[NUMERIC_FEATURES])
    return frame.astype(float)


def plot_layout(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor=C["plot"],
        plot_bgcolor=C["plot"],
        font=dict(color=C["text"], family="Inter, Arial, sans-serif", size=12),
        margin=dict(l=18, r=18, t=42, b=22),
        legend=dict(font=dict(color=C["text"])),
    )
    fig.update_xaxes(
        color=C["muted"], gridcolor=C["border"], linecolor=C["border"],
        tickfont=dict(color=C["muted"]), title_font=dict(color=C["muted"]),
    )
    fig.update_yaxes(
        color=C["muted"], gridcolor=C["border"], linecolor=C["border"],
        tickfont=dict(color=C["muted"]), title_font=dict(color=C["muted"]),
    )
    return fig


def footer():
    st.markdown(
        '<div class="footer">Heart Disease Prediction · Machine Learning Demonstration · Not a medical device or diagnostic service</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Sidebar model information
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.markdown('<div class="side-section-label">MODEL INFORMATION</div>', unsafe_allow_html=True)
    st.markdown(f"**Algorithm**  \nLogistic Regression")
    st.markdown(f"**Reported accuracy**  \n89.13%")
    st.markdown(f"**Input variables**  \n11 clinical / demographic inputs")
    st.markdown("---")
    st.caption("Portfolio machine-learning project by Ansh Gupta.")

# ---------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------
if page == "Overview":
    hero(
        "DATA SCIENCE PROJECT / 01",
        "Heart health, explored through machine learning.",
        "An interactive demonstration of the Logistic Regression model developed in the project notebook. Explore the model evaluation, inspect its workflow, and test the saved estimator using the same feature encoding and scaling approach.",
    )

    cols = st.columns(4, gap="medium")
    with cols[0]:
        metric_card("Test accuracy", "89.13%", "Logistic Regression")
    with cols[1]:
        metric_card("Positive-class recall", "91.18%", "Heart disease class")
    with cols[2]:
        metric_card("ROC-AUC", "0.9341", "Held-out test set")
    with cols[3]:
        metric_card("Test records", "184", "20% stratified test split")

    st.write("")
    section_title("Explore the application", "Use the navigation in the sidebar to move between the main project sections.")
    a, b = st.columns(2, gap="medium")
    with a:
        st.markdown(
            """
            <div class="info-card">
              <h3>🩺 Patient assessment</h3>
              <p>Enter the 11 clinical and demographic attributes used by the model. The app applies the saved scaler and matching categorical encoding before generating a prediction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """
            <div class="info-card">
              <h3>📊 Model insights</h3>
              <p>Explore the notebook's model comparison, Logistic Regression confusion matrix, classification report, ROC-AUC result, and tree-based feature importance.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    section_title("Project workflow", "The workflow below follows the steps implemented in HEART(2).ipynb.")
    workflow = [
        ("01", "Data inspection", "918 rows and 12 columns; check data types, nulls and duplicates."),
        ("02", "Exploratory analysis", "Inspect numerical distributions, category relationships, outliers and correlations."),
        ("03", "Data preparation", "Replace zero cholesterol and resting blood pressure values with their non-zero column means; one-hot encode categorical variables."),
        ("04", "Train / test split", "Use an 80/20 stratified split with random_state=42."),
        ("05", "Feature scaling", "Fit StandardScaler on training data and transform the test data for five numerical columns."),
        ("06", "Model evaluation", "Compare Logistic Regression, Decision Tree and Random Forest using accuracy, recall and ROC-AUC."),
    ]
    for code, title, detail in workflow:
        with st.container(border=True):
            x, y = st.columns([0.55, 5])
            with x:
                st.markdown(f"**{code}**")
            with y:
                st.markdown(f"**{title}**  \n{detail}")

    st.markdown(
        '<div class="callout"><b>Responsible use:</b> This is an educational machine-learning project. It is not a medical device, does not diagnose disease, and must not be used to make treatment decisions.</div>',
        unsafe_allow_html=True,
    )
    footer()

elif page == "Patient assessment":
    hero(
        "MODEL INFERENCE / 02",
        "Patient assessment",
        "Enter the model input values below. All 11 input variables are required. The app uses the saved Logistic Regression model and the training-compatible preprocessing schema.",
    )
    st.markdown(
        '<div class="callout"><b>Educational use only.</b> Do not use this prediction to diagnose, rule out, or make treatment decisions about heart disease. If you have symptoms or concerns, seek professional medical care.</div>',
        unsafe_allow_html=True,
    )

    try:
        model, scaler = load_artifacts()
        with st.form("patient_assessment_form", clear_on_submit=False):
            section_title("Demographic information")
            c1, c2 = st.columns(2, gap="large")
            with c1:
                age = st.number_input("Age (years)", min_value=18, max_value=100, value=45, step=1)
            with c2:
                sex = st.selectbox("Sex (dataset category)", ["M", "F"], format_func=lambda x: "Male" if x == "M" else "Female")

            st.write("")
            section_title("Clinical measurements")
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                resting_bp = st.number_input("Resting blood pressure (mmHg)", min_value=60, max_value=250, value=120, step=1)
            with c2:
                cholesterol = st.number_input("Serum cholesterol (mg/dL)", min_value=0, max_value=700, value=200, step=1, help="The notebook replaced zero cholesterol values with the mean of non-zero values during data cleaning.")
            with c3:
                max_hr = st.number_input("Maximum heart rate (bpm)", min_value=40, max_value=250, value=150, step=1)

            c1, c2 = st.columns(2, gap="large")
            with c1:
                fasting_bs = st.selectbox("Fasting blood sugar above 120 mg/dL", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            with c2:
                exercise_angina = st.selectbox("Exercise-induced angina", ["N", "Y"], format_func=lambda x: "Yes" if x == "Y" else "No")

            c1, c2 = st.columns(2, gap="large")
            with c1:
                resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
            with c2:
                chest_pain = st.selectbox(
                    "Chest pain type",
                    ["ASY", "ATA", "NAP", "TA"],
                    format_func=lambda x: {
                        "ASY": "Asymptomatic (ASY)",
                        "ATA": "Atypical angina (ATA)",
                        "NAP": "Non-anginal pain (NAP)",
                        "TA": "Typical angina (TA)",
                    }[x],
                )

            st.write("")
            section_title("Exercise-related measurement")
            c1, c2 = st.columns(2, gap="large")
            with c1:
                oldpeak = st.number_input("Oldpeak (ST depression)", min_value=-3.0, max_value=7.0, value=0.0, step=0.1, format="%.1f")
            with c2:
                st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

            submitted = st.form_submit_button("Run model assessment", use_container_width=False)

        if submitted:
            values = {
                "Age": age,
                "Sex": sex,
                "RestingBP": resting_bp,
                "Cholesterol": cholesterol,
                "FastingBS": fasting_bs,
                "MaxHR": max_hr,
                "Oldpeak": oldpeak,
                "RestingECG": resting_ecg,
                "ChestPainType": chest_pain,
                "ExerciseAngina": exercise_angina,
                "ST_Slope": st_slope,
            }

            # Match notebook cleaning for the two zero-coded numeric fields.
            # The notebook computed these replacements from the dataset. We
            # recover the exact means from the scaler's fitted training stats
            # only when available; otherwise ask the user to enter non-zero values.
            if resting_bp == 0 or cholesterol == 0:
                st.error("Please enter non-zero values for resting blood pressure and cholesterol. The notebook replaced zero values with dataset-derived non-zero means; those exact means are not stored in the deployed scaler.")
            else:
                input_frame = build_model_input(values, scaler)
                prediction = int(model.predict(input_frame)[0])
                scores = model.predict_proba(input_frame)[0]
                positive_index = list(model.classes_).index(1)
                negative_index = list(model.classes_).index(0)
                positive_score = float(scores[positive_index])
                negative_score = float(scores[negative_index])

                st.write("")
                section_title("Model output")
                if prediction == 1:
                    st.error("The model classified this input as: Heart disease (class 1).")
                    result_copy = "The trained model assigned this input to the positive class. This is not a diagnosis or a clinical risk estimate."
                else:
                    st.success("The model classified this input as: No heart disease (class 0).")
                    result_copy = "The trained model assigned this input to the negative class. This does not rule out heart disease or replace clinical assessment."

                st.markdown(
                    f'<div class="result-panel"><div class="result-title">Prediction summary</div><div class="result-copy">{result_copy}</div></div>',
                    unsafe_allow_html=True,
                )
                st.write("")
                p1, p2 = st.columns(2, gap="medium")
                with p1:
                    metric_card("Model score for class 1", f"{positive_score:.1%}", "predict_proba output · not a calibrated clinical probability")
                with p2:
                    metric_card("Model score for class 0", f"{negative_score:.1%}", "predict_proba output · not a calibrated clinical probability")

                score_df = pd.DataFrame(
                    {"Class": ["No heart disease (0)", "Heart disease (1)"], "Model score": [negative_score, positive_score]}
                )
                fig = px.bar(
                    score_df, x="Class", y="Model score", color="Class",
                    color_discrete_sequence=[C["accent"], C["danger"]],
                    text=score_df["Model score"].map(lambda v: f"{v:.1%}"),
                )
                fig.update_traces(textposition="outside", cliponaxis=False)
                fig.update_yaxes(range=[0, 1], tickformat=".0%")
                st.plotly_chart(plot_layout(fig, 300), use_container_width=True)

                with st.expander("View the encoded model input"):
                    st.dataframe(input_frame, use_container_width=True, hide_index=True)
                st.caption("The two class scores are raw outputs from the model's predict_proba method. The notebook does not document probability calibration.")
    except Exception as exc:
        st.error(f"Unable to load or use the model artifacts: {exc}")
        st.info("Check that models/heart_disease_model.pkl and models/scaler.pkl are present in the GitHub repository.")

    footer()

elif page == "Model insights":
    hero(
        "MODEL INTERPRETABILITY / 03",
        "Inside the model",
        "A notebook-grounded view of the three classifiers evaluated in HEART(2).ipynb, with detailed results for the selected Logistic Regression model.",
    )

    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        metric_card("Logistic Regression accuracy", "89.13%", "184-record held-out test set")
    with m2:
        metric_card("Positive-class recall", "91.18%", "Class 1 · heart disease")
    with m3:
        metric_card("ROC-AUC", "0.9341", "Logistic Regression")

    st.write("")
    section_title("Model comparison", "Held-out test results copied from the notebook outputs. The notebook's final comparison here contains Logistic Regression, Decision Tree and Random Forest.")
    comparison = MODEL_RESULTS.copy()
    comparison["Accuracy"] = comparison["Accuracy"].map(lambda x: f"{x:.2f}%")
    comparison["Recall"] = comparison["Recall"].map(lambda x: f"{x:.2f}%")
    comparison["ROC-AUC"] = comparison["ROC-AUC"].map(lambda x: f"{x:.4f}")
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    chart_df = MODEL_RESULTS.melt(id_vars="Model", value_vars=["Accuracy", "Recall"], var_name="Metric", value_name="Score")
    fig = px.bar(
        chart_df, x="Model", y="Score", color="Metric", barmode="group",
        color_discrete_sequence=[C["accent"], C["success"]], text_auto=".1f",
    )
    fig.update_yaxes(title="Score (%)", range=[0, 100])
    st.plotly_chart(plot_layout(fig, 360), use_container_width=True)

    st.write("")
    section_title("Logistic Regression · confusion matrix", "Rows are actual classes; columns are predicted classes. Values are from the notebook's test-set output.")
    cm_col, report_col = st.columns([1, 1.25], gap="large")
    with cm_col:
        cm_fig = px.imshow(
            LR_CONFUSION,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            text_auto=True,
            color_continuous_scale="Blues" if not dark else "Teal",
            aspect="auto",
        )
        cm_fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(plot_layout(cm_fig, 330), use_container_width=True)
        st.caption("TN = 71 · FP = 11 · FN = 9 · TP = 93")
    with report_col:
        st.markdown("**Classification report**")
        st.dataframe(LR_CLASS_REPORT, use_container_width=True, hide_index=True)
        st.caption("The positive class (1) recall is 93 / 102 = 91.18%.")

    st.write("")
    section_title("Tree-based feature importance", "The notebook reports these feature importances for the baseline Decision Tree and Random Forest models. They are not Logistic Regression coefficients.")
    tab_dt, tab_rf = st.tabs(["Decision Tree", "Random Forest"])
    with tab_dt:
        fig = px.bar(
            DT_IMPORTANCE.sort_values("Importance"),
            x="Importance", y="Feature", orientation="h",
            color_discrete_sequence=[C["accent"]],
        )
        st.plotly_chart(plot_layout(fig, 420), use_container_width=True)
        st.caption("The notebook's Decision Tree importance output ranks ST_Slope_Up highest (0.705091).")
    with tab_rf:
        fig = px.bar(
            RF_IMPORTANCE.sort_values("Importance"),
            x="Importance", y="Feature", orientation="h",
            color_discrete_sequence=[C["success"]],
        )
        st.plotly_chart(plot_layout(fig, 420), use_container_width=True)
        st.caption("The notebook's Random Forest importance output ranks ST_Slope_Up highest (0.171001), followed by MaxHR (0.123020).")

    st.write("")
    section_title("Hyperparameter tuning notes", "Cross-validation scores below are kept separate from the held-out test results.")
    tuning = pd.DataFrame(
        [
            {"Model": "Decision Tree · ROC-AUC search", "CV folds": 5, "Best CV score": "0.8879", "Best settings": "entropy · max_depth=4 · min_samples_leaf=10 · min_samples_split=2"},
            {"Model": "Decision Tree · Recall search", "CV folds": 5, "Best CV score": "0.8717", "Best settings": "gini · max_depth=4 · min_samples_leaf=10 · min_samples_split=2"},
            {"Model": "Random Forest · ROC-AUC search", "CV folds": 5, "Best CV score": "0.9273", "Best settings": "300 trees · max_depth=10 · min_samples_leaf=2 · min_samples_split=2"},
            {"Model": "Random Forest · Recall search", "CV folds": 5, "Best CV score": "0.9161", "Best settings": "100 trees · max_depth=7 · min_samples_leaf=4 · min_samples_split=10"},
        ]
    )
    st.dataframe(tuning, use_container_width=True, hide_index=True)
    st.markdown(
        "<div class='callout'>The notebook's selected deployed artifact is Logistic Regression. Decision Tree and Random Forest tuning results are shown as experiments, not as the model currently used for patient predictions.</div>",
        unsafe_allow_html=True,
    )
    footer()

elif page == "About this project":
    hero(
        "PROJECT NOTES / 04",
        "About this project",
        "This portfolio project follows the workflow documented in the supplied Jupyter notebook: exploratory data analysis, data cleaning, encoding, scaling, model training, evaluation and model comparison.",
    )

    section_title("Dataset snapshot", "Values below are taken directly from the notebook's initial dataset inspection.")
    a, b, c, d = st.columns(4, gap="medium")
    with a:
        metric_card("Records", "918", "Rows in heart.csv")
    with b:
        metric_card("Columns", "12", "Including target")
    with c:
        metric_card("Missing values", "0", "Across all columns")
    with d:
        metric_card("Duplicate rows", "0", "At initial inspection")

    section_title("Dataset variables")
    feature_df = pd.DataFrame(FEATURES, columns=["Variable", "Description", "Type"])
    st.dataframe(feature_df, use_container_width=True, hide_index=True)

    section_title("Data cleaning and preprocessing", "This summary follows the notebook's actual preprocessing cells.")
    clean_steps = [
        ("Zero-value handling", "The notebook replaces zero values in Cholesterol and RestingBP with the mean of the non-zero values in each respective column."),
        ("Categorical encoding", "The notebook applies pandas get_dummies(..., drop_first=True) to encode categorical columns."),
        ("Target", "HeartDisease is the binary target variable: 0 or 1."),
        ("Train/test split", "train_test_split uses test_size=0.2, random_state=42 and stratify=y."),
        ("Scaling", "StandardScaler is fitted on the training data and applied to the test data for Age, RestingBP, Cholesterol, MaxHR and Oldpeak."),
    ]
    for title, detail in clean_steps:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(detail)

    section_title("Inference pipeline")
    st.code(
        """Patient inputs (11 fields)
        ↓
Categorical encoding (same get_dummies/drop_first schema)
        ↓
StandardScaler on Age, RestingBP, Cholesterol, MaxHR, Oldpeak
        ↓
Saved Logistic Regression model
        ↓
Predicted class + predict_proba scores""",
        language="text",
    )

    section_title("Technology")
    st.write("Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Streamlit · Plotly · Joblib")

    section_title("Limitations and responsible use")
    st.markdown(
        """
        - This is an educational machine-learning demonstration, not a medical device.
        - The model reflects patterns in the dataset used for training and may not generalize to every population or clinical setting.
        - A negative prediction must not be interpreted as proof that a person does not have heart disease.
        - The displayed `predict_proba` values are model scores; the notebook does not document a probability-calibration procedure.
        - Do not enter identifiable patient information.
        """
    )
    footer()
