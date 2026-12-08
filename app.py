from pathlib import Path
import warnings

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# App configuration and model loading
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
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

NAV_ITEMS = [
    "Overview",
    "Patient Assessment",
    "Model Insights",
    "About This Project",
]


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
# Session state for theme & navigation
# ---------------------------------------------------------------------
if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "Dark"
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Overview"

dark = st.session_state.ui_theme == "Dark"

if dark:
    C = {
        "bg": "#060D0A",
        "bg_grad": "radial-gradient(circle at 88% 8%, rgba(16, 185, 129, 0.16) 0%, rgba(6, 13, 10, 0) 42%)",
        "sidebar": "#08120E",
        "surface": "#0C1813",
        "surface2": "#10211A",
        "surface_glass": "rgba(12, 24, 19, 0.88)",
        "text": "#F8FAFC",
        "muted": "#CBD5E1",
        "border": "#1B3126",
        "border_strong": "rgba(16, 185, 129, 0.35)",
        "accent": "#10B981",
        "accent_bright": "#34D399",
        "accent_hover": "#059669",
        "accent_soft": "rgba(16, 185, 129, 0.14)",
        "green": "#34D399",
        "red": "#FB7185",
        "input": "#0A1510",
        "shadow": "0 10px 30px rgba(0, 0, 0, 0.35)",
        "table_head": "#0F1E17",
        "table_highlight": "rgba(16, 185, 129, 0.18)",
    }
else:
    C = {
        "bg": "#F4F7F6",
        "bg_grad": "radial-gradient(circle at 88% 8%, rgba(16, 185, 129, 0.08) 0%, rgba(244, 247, 246, 0) 45%)",
        "sidebar": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface2": "#F0FDF4",
        "surface_glass": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#334155",
        "border": "#DCE5E1",
        "border_strong": "rgba(5, 150, 105, 0.35)",
        "accent": "#059669",
        "accent_bright": "#10B981",
        "accent_hover": "#047857",
        "accent_soft": "rgba(5, 150, 105, 0.10)",
        "green": "#059669",
        "red": "#DC2626",
        "input": "#FFFFFF",
        "shadow": "0 6px 24px rgba(15, 23, 42, 0.06)",
        "table_head": "#F8FAFC",
        "table_highlight": "rgba(16, 185, 129, 0.12)",
    }

# ---------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
  color-scheme: {"dark" if dark else "light"};
  --app-bg: {C["bg"]};
  --sidebar-bg: {C["sidebar"]};
  --surface: {C["surface"]};
  --surface-2: {C["surface2"]};
  --app-text: {C["text"]};
  --muted: {C["muted"]};
  --border: {C["border"]};
  --accent: {C["accent"]};
  --accent-bright: {C["accent_bright"]};
  --accent-hover: {C["accent_hover"]};
  --accent-soft: {C["accent_soft"]};
}}
/* Hide Streamlit's built-in menu */
[data-testid="stMainMenu"] {{
    display: none !important;
}}
html, body, [data-testid="stAppViewContainer"] {{
  background-color: var(--app-bg) !important;
  background-image: {C["bg_grad"]} !important;
  color: var(--app-text) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

[data-testid="stHeader"] {{
  background: transparent !important;
}}

[data-testid="stAppViewContainer"] * {{
  color-scheme: {"dark" if dark else "light"};
}}

[data-testid="stMain"] .block-container {{
  max-width: 1280px;
  padding-top: 1.5rem;
  padding-bottom: 2.5rem;
}}

/* Sidebar */
[data-testid="stSidebar"] {{
  background: var(--sidebar-bg) !important;
  border-right: 1px solid var(--border) !important;
}}
[data-testid="stSidebarHeader"] {{
  padding: 0.9rem 1rem 0.25rem 1rem !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
}}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button,
[data-testid="collapsedControl"] button
{{
  width: 38px !important;
  height: 38px !important;
  border-radius: 10px !important;
  border: 1px solid {C["border"]} !important;
  background-color: {C["surface"]} !important;
  color: {C["text"]} !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  box-shadow: {C["shadow"]} !important;
}}
[data-testid="stSidebarCollapseButton"] *,
[data-testid="stExpandSidebarButton"] *,
[data-testid="collapsedControl"] *
{{
  fill: {C["text"]} !important;
  color: {C["text"]} !important;
}}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
  padding-top: 0.5rem;
}}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label {{
  color: var(--app-text);
}}

/* Typography */
h1, h2, h3, h4, .stMarkdown, .stText {{
  color: var(--app-text) !important;
}}
p, li, [data-testid="stCaptionContainer"] {{
  color: var(--muted);
}}

/* Sidebar Navigation Buttons */
[data-testid="stSidebar"] .stButton > button {{
  width: 100%;
  justify-content: flex-start !important;
  text-align: left !important;
  padding: 0.62rem 0.9rem !important;
  border-radius: 10px !important;
  font-weight: 500 !important;
  font-size: 0.92rem !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  color: var(--muted) !important;
  box-shadow: none !important;
  transition: all 0.18s ease !important;
  min-height: 42px !important;
}}
[data-testid="stSidebar"] .stButton > button > div {{
  width: 100%;
  display: flex;
  justify-content: flex-start !important;
  align-items: center;
  gap: 8px;
}}
[data-testid="stSidebar"] .stButton > button:hover {{
  background: var(--accent-soft) !important;
  color: var(--app-text) !important;
  border-color: var(--border) !important;
}}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
  background: linear-gradient(90deg, {C["accent"]} 0%, {C["accent_hover"]} 100%) !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  border: 1px solid {C["accent"]} !important;
  box-shadow: 0 4px 14px rgba(16, 185, 129, 0.25) !important;
}}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {{
  color: #FFFFFF !important;
}}

/* Form & Primary Buttons */
[data-testid="stMain"] .stButton > button[kind="primary"],
[data-testid="stMain"] .stFormSubmitButton > button,
[data-testid="stMain"] button[kind="primaryFormSubmit"] {{
  width: 100%;
  min-height: 42px;
  border-radius: 10px;
  background: linear-gradient(90deg, {C["accent"]} 0%, {C["accent_hover"]} 100%) !important;
  color: #FFFFFF !important;
  border: 1px solid {C["accent"]} !important;
  font-weight: 600 !important;
  box-shadow: 0 4px 14px rgba(16, 185, 129, 0.22);
}}
[data-testid="stMain"] .stButton > button[kind="primary"] p,
[data-testid="stMain"] .stButton > button[kind="primary"] span,
[data-testid="stMain"] .stFormSubmitButton > button p,
[data-testid="stMain"] .stFormSubmitButton > button span,
[data-testid="stMain"] button[kind="primaryFormSubmit"] p {{
  color: #FFFFFF !important;
}}
[data-testid="stMain"] .stButton > button[kind="secondary"] {{
  width: 100%;
  min-height: 42px;
  border-radius: 10px;
  background: var(--surface) !important;
  color: var(--app-text) !important;
  border: 1px solid var(--border) !important;
  font-weight: 600 !important;
}}
[data-testid="stMain"] .stButton > button[kind="secondary"] p,
[data-testid="stMain"] .stButton > button[kind="secondary"] span {{
  color: var(--app-text) !important;
}}
[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
[data-testid="stMain"] .stFormSubmitButton > button:hover {{
  background: {C["accent_hover"]} !important;
  border-color: {C["accent_hover"]} !important;
  color: #FFFFFF !important;
}}

/* Inputs, Selects, Forms */
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"],
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div,
[data-testid="stNumberInput"] > div,
[data-testid="stNumberInput"] > div > div,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
  background-color: {C["input"]} !important;
  color: {C["text"]} !important;
  border-color: var(--border) !important;
  border-radius: 10px !important;
}}
[data-testid="stNumberInput"] > div {{
  overflow: hidden !important;
}}
[data-testid="stNumberInput"] button {{
  background-color: {C["surface2"]} !important;
  color: {C["text"]} !important;
  border-color: var(--border) !important;
}}
[data-testid="stNumberInput"] button svg {{
  fill: {C["text"]} !important;
}}
input, textarea {{
  color: {C["text"]} !important;
}}
div[data-baseweb="select"] *,
[data-baseweb="popover"] *,
[role="listbox"] *,
[role="option"] {{
  color: {C["text"]} !important;
}}
[role="listbox"],
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
ul[data-baseweb="menu"],
[role="option"] {{
  background-color: {C["surface"]} !important;
  color: {C["text"]} !important;
}}
[data-baseweb="popover"] {{
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}}
[role="option"]:hover,
[role="option"][aria-selected="true"] {{
  background-color: {C["surface2"]} !important;
}}
[data-testid="stAlert"],
[data-testid="stAlert"] > div {{
  background-color: {C["surface"]} !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  color: {C["text"]} !important;
}}
[data-testid="stAlert"] * {{
  color: {C["text"]} !important;
}}
[data-testid="stForm"] {{
  background: var(--surface);
  border: 1px solid var(--border);
  padding: 24px;
  border-radius: 16px;
  box-shadow: {C["shadow"]};
}}
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {{
  background-color: var(--surface) !important;
  border: 1px solid var(--border);
  border-radius: 12px;
  color: var(--app-text) !important;
}}
[data-testid="stExpander"] summary:hover {{
  background-color: var(--surface-2) !important;
}}
[data-testid="stExpander"] summary * {{
  color: var(--app-text) !important;
}}

/* Metrics */
[data-testid="stMetric"] {{
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  padding: 16px 18px !important;
  box-shadow: {C["shadow"]} !important;
}}
[data-testid="stMetricLabel"] p {{
  color: var(--muted) !important;
}}
[data-testid="stMetricValue"] {{
  color: var(--app-text) !important;
}}

hr {{
  border-color: var(--border) !important;
}}

/* Custom Dashboard Cards */
.eyebrow {{
  color: var(--accent-bright);
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-bottom: 0.35rem;
}}
.hero-title {{
  font-size: clamp(1.9rem, 3.6vw, 2.75rem);
  font-weight: 800;
  line-height: 1.12;
  letter-spacing: -0.03em;
  color: var(--app-text);
  margin: 0 0 0.55rem 0;
}}
.hero-desc {{
  font-size: 0.98rem;
  line-height: 1.55;
  color: var(--muted);
  max-width: 660px;
  margin: 0;
}}

.kpi-card {{
  background: {C["surface_glass"]};
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  display: flex;
  align-items: center;
  gap: 16px;
  box-shadow: {C["shadow"]};
  height: 100%;
}}
.kpi-icon {{
  width: 44px;
  height: 44px;
  border-radius: 11px;
  background: var(--accent-soft);
  border: 1px solid {C["border_strong"]};
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: var(--accent-bright);
}}
.kpi-val {{
  font-size: 1.55rem;
  font-weight: 800;
  line-height: 1.15;
  color: var(--app-text);
  letter-spacing: -0.02em;
}}
.kpi-lbl {{
  font-size: 0.82rem;
  color: var(--muted);
  margin-top: 2px;
  font-weight: 500;
}}

.dash-card {{
  background: {C["surface_glass"]};
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 22px 24px;
  box-shadow: {C["shadow"]};
  height: 100%;
}}
.dash-card-header {{
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
}}
.dash-card-title {{
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--app-text);
  margin: 0;
}}
.dash-card p {{
  font-size: 0.92rem;
  line-height: 1.6;
  color: var(--muted);
  margin-bottom: 10px;
}}
.dash-card p:last-child {{
  margin-bottom: 0;
}}
.hl-green {{
  color: var(--accent-bright);
  font-weight: 600;
}}

.obj-list {{
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 11px;
}}
.obj-item {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 0.92rem;
  color: var(--app-text);
}}
.obj-check {{
  width: 20px;
  height: 20px;
  border-radius: 50%;
  background: var(--accent-soft);
  color: var(--accent-bright);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}

/* Workflow Steps */
.wf-grid {{
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 8px;
  align-items: stretch;
  margin-top: 8px;
}}
@media (max-width: 1100px) {{
  .wf-grid {{
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }}
}}
@media (max-width: 600px) {{
  .wf-grid {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }}
}}
.wf-step {{
  background: {C["input"]};
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 12px 6px;
  text-align: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 7px;
}}
.wf-step.active {{
  background: var(--accent-soft);
  border: 1px solid var(--accent-bright);
  box-shadow: 0 0 14px rgba(16, 185, 129, 0.2);
}}
.wf-step-lbl {{
  font-size: 0.72rem;
  font-weight: 600;
  line-height: 1.25;
  color: var(--app-text);
}}

/* Model Comparison Table */
.cmp-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
  margin-top: 4px;
  border: 1px solid var(--border);
}}
.cmp-table th {{
  text-align: left;
  padding: 11px 14px;
  color: var(--app-text);
  font-weight: 700;
  border: 1px solid var(--border);
  background: {C["table_head"]};
}}
.cmp-table td {{
  padding: 11px 14px;
  color: var(--app-text);
  border: 1px solid var(--border);
}}
.cmp-table tr.best-row td {{
  background: {C["table_highlight"]};
  color: var(--accent-bright);
  font-weight: 700;
}}
.cmp-table tr:last-child td {{
  border-bottom: none;
}}

/* Disclaimer Banner */
.disclaimer-bar {{
  background: {C["surface_glass"]};
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 13px 18px;
  display: flex;
  align-items: center;
  gap: 12px;
  margin-top: 18px;
  font-size: 0.86rem;
  color: var(--muted);
}}

/* Sidebar Model Info & Disclaimer */
.sb-section-lbl {{
  font-size: 0.70rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted) !important;
  margin: 14px 0 8px 2px;
}}
.sb-info-row {{
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px 4px;
}}
.sb-info-icon {{
  width: 30px;
  height: 30px;
  border-radius: 8px;
  background: var(--accent-soft);
  border: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--accent-bright);
  flex-shrink: 0;
}}
.sb-info-title {{
  font-size: 0.74rem;
  color: var(--muted) !important;
  line-height: 1.2;
}}
.sb-info-val {{
  font-size: 0.86rem;
  font-weight: 600;
  color: var(--app-text) !important;
  line-height: 1.3;
}}
.sb-disclaimer {{
  background: {C["surface"]};
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
  margin-top: 16px;
  display: flex;
  align-items: flex-start;
  gap: 10px;
}}

/* Prediction Result Cards */
.result-good, .result-watch {{
  border-radius: 16px;
  padding: 22px 24px;
  border: 1px solid;
  background: var(--surface);
  box-shadow: {C["shadow"]};
}}
.result-good {{ border-color: {C["green"]}; }}
.result-watch {{ border-color: {C["red"]}; }}
.result-label {{ font-size: 1.2rem; font-weight: 700; }}
.result-value {{ font-size: 2.4rem; font-weight: 800; letter-spacing: -0.03em; margin: 4px 0; }}
.footer {{
  color: var(--muted);
  font-size: 0.8rem;
  text-align: center;
  padding-top: 24px;
}}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# SVG Icons (inline, zero external dependencies)
# ---------------------------------------------------------------------
SVG_BRAND = """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M19.5 12.572l-7.5 7.428l-7.5 -7.428a5 5 0 1 1 7.5 -6.566a5 5 0 1 1 7.5 6.572"/><path d="M7 12h2l1.5 -3l2 6l1.5 -3h3"/></svg>"""
SVG_TROPHY = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0V4zM7 6H4a2 2 0 0 0-2 2v1a3 3 0 0 0 3 3h2M17 6h3a2 2 0 0 1 2 2v1a3 3 0 0 1-3 3h-2"/></svg>"""
SVG_PULSE = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l3-9 4 18 3-9h4"/></svg>"""
SVG_CHART = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 20V10M12 20V4M6 20v-6"/></svg>"""
SVG_LAYERS = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>"""
SVG_TARGET = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>"""
SVG_FLAG = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>"""
SVG_CHECK = """<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>"""
SVG_SHIELD = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>"""
SVG_INFO = """<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>"""

HEART_HERO_SVG = f"""
<div style="display:flex;align-items:center;justify-content:flex-end;gap:0;padding-top:4px;">
  <svg width="210" height="96" viewBox="0 0 210 96" fill="none" xmlns="http://www.w3.org/2000/svg" style="filter: drop-shadow(0 0 12px rgba(16,185,129,0.45));">
    <path d="M0 54 H42 L50 38 L58 70 L68 22 L78 76 L86 54 H122" stroke="{C['accent_bright']}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>
    <g transform="translate(126, 8)">
      <path d="M40 72 C24 58, 8 44, 8 27 C8 16, 17 8, 27 8 C34 8, 38 12, 40 16 C42 12, 46 8, 53 8 C63 8, 72 16, 72 27 C72 44, 56 58, 40 72 Z" fill="rgba(16,185,129,0.16)" stroke="{C['accent_bright']}" stroke-width="2.2"/>
      <path d="M22 36 H31 L36 25 L41 47 L46 31 L50 36 H58" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </svg>
</div>
"""

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:12px;padding:4px 2px 14px 2px;border-bottom:1px solid {C['border']};">
      <div style="width:40px;height:40px;border-radius:11px;background:linear-gradient(135deg,{C['accent']},{C['accent_hover']});display:flex;align-items:center;justify-content:center;color:#FFFFFF;flex-shrink:0;box-shadow:0 4px 12px rgba(16,185,129,0.3);">
        {SVG_BRAND}
      </div>
      <div>
        <div style="font-size:1.22rem;font-weight:800;line-height:1.18;letter-spacing:-0.02em;color:{C['text']};">Heart Disease Prediction</div>
        <div style="font-size:0.74rem;color:{C['muted']};margin-top:2px;">Machine Learning • Health Analytics</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section-lbl">NAVIGATION</div>', unsafe_allow_html=True)
    NAV_ICONS = {
        "Overview": ":material/dashboard:",
        "Patient Assessment": ":material/clinical_notes:",
        "Model Insights": ":material/analytics:",
        "About This Project": ":material/info:",
    }
    for item in NAV_ITEMS:
        is_active = st.session_state.nav_page == item
        if st.button(
            f"{NAV_ICONS[item]}  {item}",
            key=f"nav_{item}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.nav_page = item
            st.rerun()

    st.markdown('<div class="sb-section-lbl">MODEL INFORMATION</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sb-info-row">
      <div class="sb-info-icon">{SVG_LAYERS}</div>
      <div>
        <div class="sb-info-title">Algorithm</div>
        <div class="sb-info-val">Logistic Regression</div>
      </div>
    </div>
    <div class="sb-info-row">
      <div class="sb-info-icon">{SVG_TARGET}</div>
      <div>
        <div class="sb-info-title">Reported Accuracy</div>
        <div class="sb-info-val">89.13%</div>
      </div>
    </div>
    <div class="sb-info-row">
      <div class="sb-info-icon">{SVG_CHART}</div>
      <div>
        <div class="sb-info-title">Input Variables</div>
        <div class="sb-info-val">11 clinical inputs</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="sb-disclaimer">
      <div style="color:{C['accent_bright']};flex-shrink:0;margin-top:2px;">{SVG_SHIELD}</div>
      <div>
        <div style="font-size:0.82rem;font-weight:700;color:{C['text']};margin-bottom:2px;">Educational Use Only</div>
        <div style="font-size:0.74rem;line-height:1.4;color:{C['muted']};">Not a substitute for professional medical advice.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

if not artifacts_ready:
    st.error(f"Unable to load prediction artifacts: {load_error}")
    st.info("Check that both model files are present in the `models/` directory.")
    st.stop()

page = st.session_state.nav_page


# ---------------------------------------------------------------------
# Shared Header (with Theme Switch) & Footer
# ---------------------------------------------------------------------
def render_header(kicker: str, title: str, description: str, show_heart: bool = False):
    dark = st.session_state.ui_theme == "Dark"

    col_left, col_right = st.columns([0.74, 0.26])

    with col_left:
        st.markdown(
            f'<div class="eyebrow">{kicker}</div>'
            f'<h1 class="hero-title">{title}</h1>'
            f'<p class="hero-desc">{description}</p>',
            unsafe_allow_html=True,
        )

    with col_right:
        t1, t2, t3 = st.columns([1, 1, 0.65])

        with t1:
            if st.button(
                "☀ Light",
                key="theme_light_btn",
                type="primary" if not dark else "secondary",
                use_container_width=True,
            ):
                if dark:
                    st.session_state.ui_theme = "Light"
                    st.rerun()

        with t2:
            if st.button(
                "🌙 Dark",
                key="theme_dark_btn",
                type="primary" if dark else "secondary",
                use_container_width=True,
            ):
                if not dark:
                    st.session_state.ui_theme = "Dark"
                    st.rerun()

        with t3:
            github_color = "#F8FAFC" if dark else "#111827"

            st.markdown(
                f"""
                <a href="https://github.com/AnshForge/Heart-Disease-Prediction"
                   target="_blank"
                   style="
                       display:flex;
                       align-items:center;
                       justify-content:center;
                       gap:6px;
                       padding:10px 4px;
                       color:{github_color};
                       text-decoration:none;
                       font-weight:600;
                       font-size:14px;
                   ">
                    <svg width="20" height="20" viewBox="0 0 24 24"
                         fill="currentColor"
                         xmlns="http://www.w3.org/2000/svg">
                        <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.56v-2.02c-3.2.7-3.87-1.36-3.87-1.36-.53-1.34-1.28-1.7-1.28-1.7-1.05-.72.08-.71.08-.71 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.23-1.28-5.23-5.7 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.43-2.69 5.4-5.25 5.69.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z"/>
                    </svg>
                    GitHub
                </a>
                """,
                unsafe_allow_html=True,
            )
        if show_heart:
            st.markdown(HEART_HERO_SVG, unsafe_allow_html=True)

def footer():
    st.markdown(
        '<div class="footer">Heart Disease Prediction · Machine Learning Demonstration · '
        'Not a medical device or diagnostic service</div>',
        unsafe_allow_html=True,
    )
  


# ---------------------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------------------
if page == "Overview":
    render_header(
        "OVERVIEW / 01",
        "Heart Disease Prediction",
        "An intelligent machine learning application for analyzing clinical health indicators and estimating heart disease patterns.",
        show_heart=True,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 4 KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, SVG_TROPHY, "89.13%", "Model Accuracy"),
        (k2, SVG_PULSE, "91.18%", "Model Recall"),
        (k3, SVG_CHART, "0.9341", "ROC-AUC"),
        (k4, SVG_LAYERS, "4", "Models Evaluated"),
    ]
    for col, icon, val, lbl in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
              <div class="kpi-icon">{icon}</div>
              <div>
                <div class="kpi-val">{val}</div>
                <div class="kpi-lbl">{lbl}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # Project Overview + Objectives
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(f"""
        <div class="dash-card">
          <div class="dash-card-header">
            <span style="color:{C['accent_bright']};">{SVG_TARGET}</span>
            <h3 class="dash-card-title">Project Overview</h3>
          </div>
          <p>
            Heart disease is one of the leading causes of death worldwide. Early prediction using
            machine learning can assist healthcare professionals in identifying high-risk patients
            and support timely medical intervention.
          </p>
          <p>
            This project evaluates multiple machine learning classification algorithms and selects
            the best-performing model based on <span class="hl-green">Accuracy, Recall</span> and
            <span class="hl-green">ROC-AUC Score</span>, then deploys the best model using Streamlit.
          </p>
        </div>
        """, unsafe_allow_html=True)

    with c_right:
        objectives = [
            "Predict heart disease using patient clinical data.",
            "Compare multiple machine learning models.",
            "Evaluate model performance.",
            "Deploy the best-performing model using Streamlit.",
            "Build a clean and interactive web application.",
        ]
        obj_html = "".join(
            f'<li class="obj-item"><span class="obj-check">{SVG_CHECK}</span><span>{o}</span></li>'
            for o in objectives
        )
        st.markdown(f"""
        <div class="dash-card">
          <div class="dash-card-header">
            <span style="color:{C['accent_bright']};">{SVG_FLAG}</span>
            <h3 class="dash-card-title">Objectives</h3>
          </div>
          <ul class="obj-list">{obj_html}</ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # Project Workflow
    wf_steps = [
        ("Data Collection", False),
        ("Data Cleaning", False),
        ("EDA", False),
        ("Feature Engineering", False),
        ("Model Training", False),
        ("Evaluation", False),
        ("Model Selection", False),
        ("Deployment", False),
    ]
    wf_html = "".join(
        f'<div class="wf-step {"active" if active else ""}">'
        f'<div style="color:{C["accent_bright"] if active else C["muted"]};">{SVG_LAYERS}</div>'
        f'<div class="wf-step-lbl">{label}</div></div>'
        for label, active in wf_steps
    )
    st.markdown(f"""
    <div class="dash-card">
      <div class="dash-card-header">
        <span style="color:{C['accent_bright']};">{SVG_LAYERS}</span>
        <h3 class="dash-card-title">Project Workflow</h3>
      </div>
      <div class="wf-grid">{wf_html}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # Model Performance Comparison (full width for complete visibility)
    st.markdown(f"""
    <div class="dash-card" style="overflow-x:auto;">
      <div class="dash-card-header">
        <span style="color:{C['accent_bright']};">{SVG_CHART}</span>
        <h3 class="dash-card-title">Model Performance Comparison</h3>
      </div>
      <table class="cmp-table" style="min-width:520px;">
        <thead>
          <tr>
            <th>Model</th>
            <th>Accuracy</th>
            <th>Recall</th>
            <th>ROC-AUC</th>
          </tr>
        </thead>
        <tbody>
          <tr class="best-row">
            <td>Logistic Regression</td>
            <td>89.13%</td>
            <td>91.18%</td>
            <td>0.9341</td>
          </tr>
          <tr>
            <td>Decision Tree</td>
            <td>77.17%</td>
            <td>82.35%</td>
            <td>0.8355</td>
          </tr>
          <tr>
            <td>Random Forest</td>
            <td>85.33%</td>
            <td>87.25%</td>
            <td>0.9252</td>
          </tr>
          <tr>
            <td>XGBoost</td>
            <td>88.04%</td>
            <td>89.22%</td>
            <td>0.9262</td>
          </tr>
        </tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)

    # Educational Disclaimer Banner
    st.markdown(f"""
    <div class="disclaimer-bar">
      <span style="color:{C['accent_bright']};flex-shrink:0;">{SVG_INFO}</span>
      <span><strong>Note:</strong> This project is intended for educational purposes only. The predictions should not be considered professional medical advice.</span>
    </div>
    """, unsafe_allow_html=True)
    footer()

# ---------------------------------------------------------------------
# Page 2: Patient Assessment
# ---------------------------------------------------------------------
elif page == "Patient Assessment":
    render_header(
        "MODEL INFERENCE / 02",
        "Patient Assessment",
        "Enter the patient's clinical information to generate a machine learning prediction.",
    )
    st.warning(
        "For educational demonstration only. Do not use this output to diagnose, "
        "rule out, or make treatment decisions about heart disease."
    )
    with st.form("patient_form", clear_on_submit=False):
        st.markdown("#### Demographic Information")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", min_value=18, max_value=120, value=45, step=1)
        with c2:
            sex = st.selectbox("Sex (dataset category)", ["Male", "Female"])

        st.markdown("#### Clinical Information")
        c1, c2, c3 = st.columns(3)
        with c1:
            chest_pain = st.selectbox(
                "Chest pain type", ["ASY", "ATA", "NAP", "TA"],
                help="ASY: asymptomatic; ATA: atypical angina; NAP: non-anginal pain; TA: typical angina."
            )
        with c2:
            resting_bp = st.number_input(
                "Resting blood pressure (mmHg)", min_value=50, max_value=250,
                value=120, step=1, help="Resting systolic blood pressure."
            )
        with c3:
            cholesterol = st.number_input(
                "Serum cholesterol (mg/dL)", min_value=0, max_value=700,
                value=200, step=1
            )

        c1, c2 = st.columns(2)
        with c1:
            fasting_bs = st.selectbox(
                "Fasting blood sugar above 120 mg/dL", ["No", "Yes"]
            )
        with c2:
            resting_ecg = st.selectbox(
                "Resting ECG", ["Normal", "ST", "LVH"]
            )

        st.markdown("#### Exercise and Cardiac Information")
        c1, c2 = st.columns(2)
        with c1:
            max_hr = st.number_input(
                "Maximum heart rate (bpm)", min_value=50, max_value=250,
                value=150, step=1
            )
            oldpeak = st.number_input(
                "Oldpeak (ST depression)", min_value=-3.0, max_value=10.0,
                value=0.0, step=0.1, format="%.1f"
            )
        with c2:
            exercise_angina = st.selectbox(
                "Exercise-induced angina", ["No", "Yes"]
            )
            st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

        submitted = st.form_submit_button("Analyze Heart Health", type="primary")

    if submitted:
        # Match the training notebook's preprocessing
        if cholesterol == 0:
            cholesterol = 245

        if resting_bp == 0:
            resting_bp = 133

        # Exact training schema: 15 columns, in the model's stored ord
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
        st.markdown("### Prediction Results")

        if prediction == 1:
            res_class = "result-watch"
            res_color = C["red"]
            res_title = "Heart disease pattern detected"
            res_sub = "Based on the information provided, the model classified this record into the heart-disease class."
            res_icon = SVG_PULSE
        else:
            res_class = "result-good"
            res_color = C["green"]
            res_title = "No heart disease pattern detected"
            res_sub = "Based on the information provided, the model classified this record into the no-heart-disease class."
            res_icon = SVG_SHIELD

        st.markdown(
            f'<div class="{res_class}">'
            f'  <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">'
            f'    <div style="width:40px;height:40px;border-radius:10px;background:rgba(16,185,129,0.12);border:1px solid {res_color};display:flex;align-items:center;justify-content:center;color:{res_color};flex-shrink:0;">{res_icon}</div>'
            f'    <div class="result-label" style="color:{res_color};margin:0;">{res_title}</div>'
            f'  </div>'
            f'  <p style="color:{C["text"]};font-size:0.95rem;line-height:1.55;margin:0;">{res_sub}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        # Model Score Breakdown + Horizontal Comparison Bar
        pos_pct = positive_score * 100.0
        neg_pct = negative_score * 100.0
        st.markdown(f"""
        <div class="dash-card">
          <div class="dash-card-header">
            <span style="color:{C['accent_bright']};">{SVG_CHART}</span>
            <h3 class="dash-card-title">Model Score Breakdown</h3>
          </div>
          <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-bottom:16px;">
            <div style="background:{C['input']};border:1px solid {C['border']};border-radius:12px;padding:14px 16px;">
              <div style="font-size:0.82rem;color:{C['muted']};font-weight:600;">Heart disease prediction score</div>
              <div style="font-size:1.65rem;font-weight:800;color:{C['red']};margin-top:4px;">{positive_score:.1%}</div>
            </div>
            <div style="background:{C['input']};border:1px solid {C['border']};border-radius:12px;padding:14px 16px;">
              <div style="font-size:0.82rem;color:{C['muted']};font-weight:600;">No heart disease prediction score</div>
              <div style="font-size:1.65rem;font-weight:800;color:{C['green']};margin-top:4px;">{negative_score:.1%}</div>
            </div>
          </div>
          <div style="width:100%;height:14px;border-radius:999px;overflow:hidden;display:flex;background:{C['input']};border:1px solid {C['border']};">
            <div style="width:{pos_pct:.2f}%;background:{C['red']};height:100%;"></div>
            <div style="width:{neg_pct:.2f}%;background:{C['green']};height:100%;"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:{C['muted']};margin-top:8px;">
            <span>Heart disease: {positive_score:.1%}</span>
            <span>No heart disease: {negative_score:.1%}</span>
          </div>
          <p style="font-size:0.84rem;color:{C['muted']};margin:12px 0 0 0;">
            These percentages represent the model's prediction scores. They are not medically calibrated probabilities.
          </p>
        </div>
        """, unsafe_allow_html=True)

        # Medical Disclaimer
        st.markdown(f"""
        <div class="disclaimer-bar" style="margin-top:14px;margin-bottom:14px;">
          <span style="color:{C['accent_bright']};flex-shrink:0;">{SVG_INFO}</span>
          <span>
            This is an educational machine-learning prediction, not a medical diagnosis.
            A negative result does not guarantee that someone is free from heart disease.
            Consult a qualified healthcare professional for medical evaluation.
          </span>
        </div>
        """, unsafe_allow_html=True)

        # Submitted Patient Information
        with st.expander("View Patient Information"):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"""
                <table class="cmp-table">
                  <thead><tr><th colspan="2">Demographic &amp; Exercise Inputs</th></tr></thead>
                  <tbody>
                    <tr><td><strong>Age</strong></td><td>{age} years</td></tr>
                    <tr><td><strong>Sex</strong></td><td>{sex}</td></tr>
                    <tr><td><strong>Exercise-induced angina</strong></td><td>{exercise_angina}</td></tr>
                    <tr><td><strong>ST depression (Oldpeak)</strong></td><td>{oldpeak:.1f}</td></tr>
                    <tr><td><strong>ST slope</strong></td><td>{st_slope}</td></tr>
                  </tbody>
                </table>
                """, unsafe_allow_html=True)
            with col_b:
                st.markdown(f"""
                <table class="cmp-table">
                  <thead><tr><th colspan="2">Clinical Measurements</th></tr></thead>
                  <tbody>
                    <tr><td><strong>Resting blood pressure</strong></td><td>{resting_bp} mmHg</td></tr>
                    <tr><td><strong>Serum cholesterol</strong></td><td>{cholesterol} mg/dL</td></tr>
                    <tr><td><strong>Fasting blood sugar &gt; 120 mg/dL</strong></td><td>{fasting_bs}</td></tr>
                    <tr><td><strong>Resting ECG</strong></td><td>{resting_ecg}</td></tr>
                    <tr><td><strong>Maximum heart rate</strong></td><td>{max_hr} bpm</td></tr>
                    <tr><td><strong>Chest pain type</strong></td><td>{chest_pain}</td></tr>
                  </tbody>
                </table>
                """, unsafe_allow_html=True)
    footer()

# ---------------------------------------------------------------------
# Page 3: Model Insights
# ---------------------------------------------------------------------
elif page == "Model Insights":
    render_header(
        "MODEL INTERPRETABILITY / 03",
        "Model Insights",
        "Explore model performance, evaluation metrics, and the machine learning approach used in this project.",
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", "89.13%")
    m2.metric("Recall", "91.18%")
    m3.metric("ROC–AUC", "0.9341")

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="dash-card" style="overflow-x:auto;">
      <div class="dash-card-header">
        <span style="color:{C['accent_bright']};">{SVG_CHART}</span>
        <h3 class="dash-card-title">Model Performance Comparison</h3>
      </div>
      <table class="cmp-table" style="min-width:520px;">
        <thead>
          <tr>
            <th>Model</th>
            <th>Accuracy</th>
            <th>Recall</th>
            <th>ROC-AUC</th>
          </tr>
        </thead>
        <tbody>
          <tr class="best-row">
            <td>Logistic Regression</td>
            <td>89.13%</td>
            <td>91.18%</td>
            <td>0.9341</td>
          </tr>
          <tr>
            <td>Decision Tree</td>
            <td>77.17%</td>
            <td>82.35%</td>
            <td>0.8355</td>
          </tr>
          <tr>
            <td>Random Forest</td>
            <td>85.33%</td>
            <td>87.25%</td>
            <td>0.9252</td>
          </tr>
          <tr>
            <td>XGBoost</td>
            <td>88.04%</td>
            <td>89.22%</td>
            <td>0.9262</td>
          </tr>
        </tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="dash-card" style="overflow-x:auto;">
      <div class="dash-card-header">
        <span style="color:{C['accent_bright']};">{SVG_TARGET}</span>
        <h3 class="dash-card-title">Evaluation Metrics</h3>
      </div>
      <table class="cmp-table" style="min-width:520px;">
        <thead>
          <tr>
            <th>Metric</th>
            <th>Reported Result</th>
            <th>What It Describes</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Accuracy</strong></td>
            <td>89.13%</td>
            <td>Share of all test records classified correctly.</td>
          </tr>
          <tr>
            <td><strong>Recall</strong></td>
            <td>91.18%</td>
            <td>Share of positive cases correctly identified in the evaluation set.</td>
          </tr>
          <tr>
            <td><strong>ROC-AUC</strong></td>
            <td>0.9341</td>
            <td>Ability to rank positive cases above negative cases across thresholds.</td>
          </tr>
        </tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    st.warning(
        "These are the reported project metrics. The confusion matrix, precision, "
        "F1-score, validation protocol and threshold analysis are not reconstructed "
        "in this interface because they are not loaded from the supplied artifacts."
    )
    footer()

# ---------------------------------------------------------------------
# Page 4: About This Project
# ---------------------------------------------------------------------
else:
    render_header(
        "PROJECT NOTES / 04",
        "About This Project",
        "A machine-learning portfolio project demonstrating a complete inference "
        "path from structured patient inputs to a trained classifier output.",
    )
    st.markdown("### Dataset features used")
    features_rows = [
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
    ]
    feat_html = "".join(
        f"<tr><td><strong>{var}</strong></td><td>{desc}</td></tr>"
        for var, desc in features_rows
    )
    st.markdown(f"""
    <div class="dash-card" style="overflow-x:auto;">
      <table class="cmp-table" style="min-width:460px;">
        <thead>
          <tr>
            <th>Variable</th>
            <th>Description</th>
          </tr>
        </thead>
        <tbody>{feat_html}</tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technology")
    st.write("Python · Pandas · NumPy · Scikit-learn · Joblib · Streamlit")
    footer()
