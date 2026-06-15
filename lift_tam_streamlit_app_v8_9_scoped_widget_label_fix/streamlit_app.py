from __future__ import annotations

import gc
import base64
import io
import zipfile
import re
import html
import copy
import time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import requests

try:
    import folium
    from streamlit_folium import st_folium
except Exception:
    folium = None
    st_folium = None

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    import shapefile  # pyshp; reads RRC shapefiles without heavy GIS dependencies
except Exception:
    shapefile = None

from lift_tam_tool.defaults import (
    default_settings, default_stage_thresholds, default_lift_rules, default_basin_reference,
    default_product_economics, default_contacts, default_confidence_weights,
)
from lift_tam_tool.data import read_uploaded_file, read_uploaded_columns, read_uploaded_preview, estimate_csv_rows_from_bytes, infer_column_map, standardize_production_data, build_well_tracker, FIELD_ALIASES, normalize_contacts
from lift_tam_tool.confidence import compute_bbl_bopd_confidence
from lift_tam_tool.economics import apply_forecast_and_transitions, apply_economics, build_alerts, build_operator_tam, forecast_for_single_well, operator_match_key
from lift_tam_tool.lift import recommend_lift_vectorized
from lift_tam_tool.export import export_workbook, export_sales_package_for_operator
from lift_tam_tool.decline import arps_rate, months_to_threshold



def load_asset_base64(filename: str) -> str:
    path = Path(__file__).parent / "assets" / filename
    try:
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    except Exception:
        return ""


def load_logo_base64() -> str:
    return load_asset_base64("flowco-logo-b.png")


st.set_page_config(page_title="Polaris Production Intelligence", layout="wide", page_icon="🛢️")

st.markdown("""
<style>
:root {
    --flowco-navy: #002f6c;
    --flowco-blue: #0066b3;
    --ink: #14213d;
    --muted: #667085;
    --bg: #f6f8fb;
    --card: #ffffff;
    --line: #d9e2ec;
    --soft-blue: #edf6ff;
    --soft-green: #eaf7ef;
    --soft-amber: #fff7e8;
    --soft-red: #fdecec;
}

html, body, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 8% 10%, rgba(0, 102, 179, 0.14), transparent 26%),
        radial-gradient(circle at 92% 6%, rgba(27, 158, 119, 0.13), transparent 24%),
        radial-gradient(circle at 50% 100%, rgba(242, 169, 0, 0.10), transparent 28%),
        linear-gradient(135deg, #f6f8fb 0%, #eef6ff 52%, #f7fbff 100%);
    font-family: "Aptos", "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
}

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(0,47,108,0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,47,108,0.035) 1px, transparent 1px);
    background-size: 34px 34px;
    mask-image: linear-gradient(to bottom, rgba(0,0,0,0.55), rgba(0,0,0,0.08));
}

.block-container {
    max-width: 99vw !important;
    padding-top: 0.75rem;
    padding-left: 0.85rem;
    padding-right: 0.85rem;
    padding-bottom: 8rem;
}

h1, h2, h3 {
    color: var(--ink);
    letter-spacing: -0.025em;
}

[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, rgba(237,246,255,0.98) 0%, rgba(255,255,255,0.98) 48%, rgba(234,247,239,0.92) 100%);
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {
    color: var(--ink);
}

.sidebar-card {
    border: 1px solid var(--line);
    background: #ffffff;
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin: 0.55rem 0;
    box-shadow: 0 6px 18px rgba(20, 33, 61, 0.05);
}

.sidebar-title {
    color: var(--flowco-navy);
    font-weight: 800;
    font-size: 1.05rem;
    margin-bottom: 0.2rem;
}

.sidebar-small {
    color: var(--muted);
    font-size: 0.84rem;
}

.hero-card {
    width: 100%;
    box-sizing: border-box;
    padding: 1.1rem 1.35rem;
    border-radius: 18px;
    background:
        linear-gradient(135deg, rgba(255,255,255,0.96) 0%, rgba(237,246,255,0.94) 38%, rgba(220,239,255,0.96) 100%),
        radial-gradient(circle at 20% 10%, rgba(0,102,179,0.28), transparent 20%);
    border: 1px solid #c9dff5;
    box-shadow: 0 12px 28px rgba(0, 47, 108, 0.10);
    margin-bottom: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
}

.hero-left { min-width: 0; }

.hero-logo {
    max-width: 145px;
    width: 11vw;
    min-width: 96px;
    object-fit: contain;
}

.hero-title {
    color: var(--flowco-navy);
    font-size: 2.15rem;
    font-weight: 850;
    margin: 0 0 0.25rem 0;
    line-height: 1.05;
}

.hero-subtitle {
    color: #344054;
    font-size: 1.02rem;
    margin: 0;
}

.hero-pill {
    display: inline-block;
    padding: 0.28rem 0.62rem;
    border: 1px solid #b8d6f0;
    border-radius: 999px;
    font-size: 0.78rem;
    color: var(--flowco-navy);
    background: rgba(255,255,255,0.72);
    margin-right: 0.35rem;
    margin-top: 0.72rem;
    font-weight: 700;
}

.section-card {
    padding: 0.95rem 1.1rem;
    border: 1px solid var(--line);
    border-radius: 15px;
    background:
        linear-gradient(180deg, rgba(255,255,255,0.98), rgba(255,255,255,0.92)),
        linear-gradient(90deg, rgba(0,102,179,0.08), rgba(27,158,119,0.06));
    box-shadow: 0 6px 18px rgba(20, 33, 61, 0.045);
    margin-bottom: 0.85rem;
}

.section-title {
    font-size: 1.18rem;
    font-weight: 800;
    color: var(--flowco-navy);
    margin: 0;
}

.section-subtitle {
    color: var(--muted);
    margin-top: 0.22rem;
    margin-bottom: 0;
    font-size: 0.92rem;
}

.workflow-card {
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 1rem;
    background:
        linear-gradient(145deg, rgba(255,255,255,0.98), rgba(237,246,255,0.82));
    min-height: 118px;
    box-shadow: 0 6px 16px rgba(20, 33, 61, 0.04);
}

.workflow-icon {
    display: inline-block;
    color: #ffffff;
    background: var(--flowco-navy);
    border-radius: 999px;
    font-weight: 800;
    padding: 0.28rem 0.56rem;
    font-size: 0.82rem;
}

.workflow-title {
    color: var(--ink);
    font-weight: 800;
    margin-top: 0.65rem;
}

.workflow-text {
    color: var(--muted);
    font-size: 0.88rem;
    margin-top: 0.25rem;
}

.badge {
    display: inline-block;
    padding: 0.32rem 0.65rem;
    border-radius: 999px;
    font-weight: 800;
    font-size: 0.82rem;
    margin-right: 0.4rem;
    border: 1px solid transparent;
}

.badge-blue {background: var(--soft-blue); color: var(--flowco-navy); border-color: #b8d6f0;}
.badge-green {background: var(--soft-green); color: #087f5b; border-color: #b7e4c7;}
.badge-amber {background: var(--soft-amber); color: #9a6700; border-color: #ffd899;}
.badge-red {background: var(--soft-red); color: #b42318; border-color: #fac5c0;}
.badge-gray {background: #f2f4f7; color: #475467; border-color: #e4e7ec;}

.status-chip {
    display: inline-block;
    padding: 0.28rem 0.58rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 800;
    margin: 0.12rem 0.15rem 0.12rem 0;
}
.status-good {background:#eaf7ef; color:#087f5b; border:1px solid #b7e4c7;}
.status-warn {background:#fff7e8; color:#9a6700; border:1px solid #ffd899;}
.status-bad {background:#fdecec; color:#b42318; border:1px solid #fac5c0;}

.callout-blue {
    border-left: 6px solid var(--flowco-blue);
    background: #edf6ff;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.65rem 0;
}

.callout-green {
    border-left: 6px solid #1b9e77;
    background: #eaf7ef;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.65rem 0;
}

.calc-box {
    border: 1px solid var(--line);
    border-left: 6px solid var(--flowco-blue);
    border-radius: 14px;
    background: #ffffff;
    padding: 1rem 1.1rem;
    margin: 0.7rem 0;
    box-shadow: 0 5px 14px rgba(20, 33, 61, 0.035);
}

.calc-title {
    color: var(--flowco-navy);
    font-weight: 850;
    font-size: 1.05rem;
    margin-bottom: 0.35rem;
}

.calc-formula {
    font-family: Consolas, Monaco, monospace;
    background: #f5f8fb;
    border: 1px solid #e1e8f0;
    padding: 0.55rem 0.65rem;
    border-radius: 10px;
    margin: 0.35rem 0;
    color: #102033;
    white-space: pre-wrap;
}

div[data-testid="stMetric"] {
    background:
        linear-gradient(180deg, #ffffff 0%, #f2f8ff 100%);
    border: 1px solid var(--line);
    padding: 0.84rem 0.95rem;
    border-radius: 15px;
    box-shadow: 0 5px 14px rgba(20, 33, 61, 0.04);
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-weight: 700;
}

div[data-testid="stMetricValue"] {
    color: var(--flowco-navy);
    font-family: "Aptos Display", "Segoe UI", sans-serif;
    font-size: 1.48rem;
    font-weight: 850;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: rgba(255,255,255,0.78);
    border-radius: 15px;
    padding: 0.28rem;
    border: 1px solid var(--line);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 11px;
    padding: 0.62rem 0.78rem;
    font-weight: 800;
}

.stTabs [aria-selected="true"] {
    background: var(--soft-blue);
    color: var(--flowco-navy);
}

div[data-testid="stExpander"] {
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
    background: white;
    box-shadow: 0 3px 10px rgba(20, 33, 61, 0.025);
}

.stDataFrame {
    border-radius: 12px;
    overflow: hidden;
}

button[kind="primary"] {
    border-radius: 11px !important;
    font-weight: 800 !important;
    background: var(--flowco-navy) !important;
}

hr {
    border: none;
    height: 1px;
    background: var(--line);
    margin: 0.9rem 0;
}

.bottom-spacer {
    height: 110px;
}
.accent-strip {
    height: 7px;
    border-radius: 999px;
    margin: 0.15rem 0 0.9rem 0;
    background: linear-gradient(90deg, #002f6c, #0066b3, #1b9e77, #f2a900);
    box-shadow: 0 5px 16px rgba(0,102,179,0.18);
}
.color-band {
    padding: 0.85rem 1rem;
    border-radius: 16px;
    background:
        linear-gradient(135deg, rgba(0,47,108,0.95), rgba(0,102,179,0.88)),
        radial-gradient(circle at top right, rgba(242,169,0,0.45), transparent 35%);
    color: white;
    margin-bottom: 0.85rem;
    box-shadow: 0 10px 26px rgba(0,47,108,0.16);
}
.color-band b { color: white; }
.page-chip {
    display: inline-block;
    margin: 0.35rem 0 0.85rem 0;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(0,76,151,0.13), rgba(40,167,69,0.10));
    border: 1px solid rgba(0,76,151,0.18);
    color: #0b3a75;
    font-weight: 700;
}
.quick-card {
    border-radius: 18px;
    padding: 0.9rem 1rem;
    background: #ffffff;
    border: 1px solid rgba(0,76,151,0.14);
    box-shadow: 0 4px 18px rgba(0,35,75,0.05);
    min-height: 96px;
}
.quick-card h4 { margin: 0 0 0.25rem 0; color: #073b7a; }
.quick-card p { margin: 0; color: #526173; font-size: 0.86rem; }
.metro-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(120px, 1fr));
    gap: 0.75rem;
    margin: 0.75rem 0 1rem 0;
}
.metro-tile {
    border-radius: 18px;
    padding: 1rem;
    color: white;
    min-height: 108px;
    box-shadow: 0 12px 28px rgba(10, 36, 82, 0.14);
    border: 1px solid rgba(255,255,255,0.28);
}
.metro-tile b { display: block; font-size: 1.02rem; margin-bottom: 0.25rem; }
.metro-tile span { font-size: 0.82rem; opacity: 0.92; }
.tile-blue { background: linear-gradient(135deg, #0b3a75, #0b70b7); }
.tile-green { background: linear-gradient(135deg, #0f766e, #1b9e77); }
.tile-orange { background: linear-gradient(135deg, #b45309, #f59e0b); }
.tile-purple { background: linear-gradient(135deg, #4c1d95, #7c3aed); }
.tile-red { background: linear-gradient(135deg, #991b1b, #ef4444); }
.tile-gray { background: linear-gradient(135deg, #334155, #64748b); }
@media (max-width: 1300px) { .metro-grid { grid-template-columns: repeat(3, minmax(120px, 1fr)); } }

.quick-start-box {
    border: 2px solid rgba(0,76,151,0.22);
    border-left: 7px solid var(--flowco-blue);
    border-radius: 17px;
    background:
        linear-gradient(135deg, rgba(255,255,255,0.98), rgba(232,244,255,0.94));
    box-shadow: 0 10px 22px rgba(16, 42, 82, 0.075);
    padding: 0.62rem 0.72rem;
    margin: 0.55rem 0 0.62rem 0;
}
.quick-start-title-row {
    display: flex;
    align-items: center;
    justify-content: flex-start;
    gap: 0.55rem;
    margin-bottom: 0.42rem;
}
.quick-start-title {
    color: var(--flowco-navy);
    font-weight: 950;
    font-size: 1.0rem;
}
.quick-start-steps {
    display: grid;
    grid-template-columns: repeat(5, minmax(105px, 1fr));
    gap: 0.35rem;
}
.quick-start-step {
    background: white;
    border: 1px solid rgba(0,76,151,0.15);
    border-radius: 12px;
    padding: 0.40rem 0.46rem;
    color: #24364f;
    font-size: 0.69rem;
    line-height: 1.15;
    min-height: 43px;
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.7);
}
.quick-start-step b {
    display: block;
    font-size: 0.71rem;
    color: var(--flowco-navy);
    margin-bottom: 0.08rem;
}
.quick-start-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    margin-right: 0.16rem;
    border-radius: 999px;
    color: white;
    background: linear-gradient(135deg, var(--flowco-blue), #0b70b7);
    font-size: 0.64rem;
    font-weight: 900;
}
.home-overview-layout {
    display: grid;
    grid-template-columns: 0.92fr 0.76fr;
    gap: 0.62rem;
    align-items: start;
}
.home-nav-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(96px, 1fr));
    gap: 0.34rem;
    margin: 0;
}
.home-nav-tile {
    display: block;
    text-decoration: none !important;
    border-radius: 11px;
    min-height: 42px;
    padding: 0.38rem 0.44rem;
    color: white !important;
    box-shadow: 0 5px 11px rgba(16, 42, 82, 0.10);
    border: 1px solid rgba(255,255,255,0.18);
    transition: transform 0.08s ease, filter 0.08s ease;
}
.home-nav-tile:hover {
    transform: translateY(-1px);
    filter: brightness(1.05);
}
.home-nav-tile b {
    display: block;
    font-size: 0.70rem;
    margin-bottom: 0.06rem;
}
.home-nav-tile span {
    font-size: 0.54rem;
    opacity: 0.94;
    line-height: 1.05;
}
.home-nav-blue,
.home-nav-green,
.home-nav-orange,
.home-nav-purple,
.home-nav-red,
.home-nav-slate {
    background: linear-gradient(135deg, #102b5e, #0b4d91);
}
.built-card {
    border-radius: 16px;
    overflow: hidden;
    height: 286px;
    box-shadow: 0 12px 24px rgba(16, 42, 82, 0.14);
    border: 1px solid rgba(255,255,255,0.35);
    background: #0b0d12;
    display: flex;
    align-items: center;
    justify-content: center;
}
.built-card img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
}
@media (max-width: 1200px) {
    .quick-start-steps { grid-template-columns: repeat(2, minmax(110px, 1fr)); }
}
@media (max-width: 1100px) {
    .home-overview-layout { grid-template-columns: 1fr; }
    .built-card { height: 420px; }
}

/* Compact top navigation tabs */
div[role="radiogroup"] {
    display: flex !important;
    flex-wrap: wrap;
    align-items: center !important;
    gap: 0.18rem;
    background: rgba(255,255,255,0.72);
    border: 1px solid rgba(0,76,151,0.10);
    border-radius: 13px;
    padding: 0.18rem 0.25rem;
    box-shadow: 0 4px 12px rgba(16, 42, 82, 0.025);
}
div[role="radiogroup"] > label,
div[role="radiogroup"] label[data-baseweb="radio"] {
    min-width: auto !important;
    flex: 0 0 auto !important;
    margin: 0 !important;
    padding: 0.17rem 0.35rem !important;
    border-radius: 8px !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    background: #132f63 !important;
    box-shadow: none !important;
    min-height: 25px !important;
    line-height: 1 !important;
    display: flex !important;
    align-items: center !important;
    transform: none !important;
}
div[role="radiogroup"] label > div:first-child,
div[role="radiogroup"] [data-testid="stWidgetLabel"] + div,
div[role="radiogroup"] input[type="radio"] {
    display: none !important;
}
div[role="radiogroup"] > label:hover,
div[role="radiogroup"] label[data-baseweb="radio"]:hover {
    background: #0b70b7 !important;
    border-color: rgba(255,255,255,0.30) !important;
    transform: none !important;
}
div[role="radiogroup"] label:has(input:checked),
div[role="radiogroup"] label[aria-checked="true"] {
    background: #0b70b7 !important;
    border-color: rgba(241,90,36,0.60) !important;
    box-shadow: inset 0 -2px 0 #f15a24 !important;
}
div[role="radiogroup"] [data-testid="stMarkdownContainer"] p,
div[role="radiogroup"] label p {
    color: white !important;
    font-weight: 780 !important;
    font-size: 0.68rem !important;
    line-height: 1 !important;
    white-space: normal !important;
    margin: 0 !important;
}
div[role="radiogroup"] label > div:first-child {
    padding-top: 0 !important;
}

.overview-banner {
    border-radius: 22px;
    padding: 1.1rem 1.25rem;
    margin: 0.6rem 0 1rem 0;
    background: linear-gradient(115deg, #073b7a 0%, #0b70b7 52%, #1b9e77 100%);
    color: white;
    box-shadow: 0 12px 32px rgba(0, 76, 151, 0.18);
}
.overview-banner h2 { margin: 0; color: white; font-size: 1.45rem; }
.overview-banner p { margin: 0.3rem 0 0 0; color: rgba(255,255,255,0.88); }
div[data-testid="stExpander"] summary p {
    font-weight: 800 !important;
    color: var(--flowco-navy) !important;
}
.stDataFrame [role="grid"] {
    border: 1px solid rgba(0,102,179,0.12);
}

/* v7.6 toolbar spacing */
section[data-testid="stMain"] .block-container {
    padding-top: 3.15rem !important;
}


/* v7.8 polished UI */
.stApp {
    background:
        radial-gradient(circle at 18% 12%, rgba(22, 96, 159, 0.30), transparent 32%),
        radial-gradient(circle at 84% 8%, rgba(241, 90, 36, 0.16), transparent 28%),
        linear-gradient(135deg, #071426 0%, #0b2344 42%, #102b5e 100%) !important;
}
section[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, #f8fbff 0%, #eef6ff 58%, #f7fbff 100%) !important;
    border-right: 1px solid rgba(0,76,151,0.14);
}
section[data-testid="stSidebar"] * {
    color: #14213d !important;
}
section[data-testid="stSidebar"] .stButton > button {
    color: #102b5e !important;
    background: #ffffff !important;
    border: 1px solid rgba(0,76,151,0.18) !important;
}
section[data-testid="stSidebar"] .stMetric,
section[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: rgba(255,255,255,0.84) !important;
    border-radius: 14px;
    border: 1px solid rgba(0,76,151,0.14);
    padding: 0.5rem 0.6rem;
}
section[data-testid="stMain"] .block-container {
    padding-top: 3.45rem !important;
}
.hero-card {
    background:
        linear-gradient(135deg, rgba(255,255,255,0.97), rgba(231,243,255,0.92)) !important;
    border: 1px solid rgba(255,255,255,0.35) !important;
    box-shadow: 0 18px 36px rgba(0,0,0,0.16) !important;
}
.accent-strip {
    height: 8px !important;
    border-radius: 999px !important;
    background: linear-gradient(90deg, #f15a24, #0b70b7, #2e8b57, #ffca3a) !important;
    margin: 0.55rem 0 0.8rem 0 !important;
}
.top-nav-label {
    color: #f7fbff !important;
    font-weight: 900 !important;
    letter-spacing: 0.02em;
}
div[role="radiogroup"] {
    background: rgba(8, 24, 48, 0.88) !important;
    border: 1px solid rgba(255,255,255,0.20) !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 30px rgba(0,0,0,0.16) !important;
    padding: 0.28rem 0.35rem !important;
}
div[role="radiogroup"] > label,
div[role="radiogroup"] label[data-baseweb="radio"] {
    min-height: 26px !important;
    padding: 0.20rem 0.44rem !important;
    border-radius: 9px !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    background: linear-gradient(135deg, #102b5e, #0b4d91) !important;
    box-shadow: none !important;
    transform: none !important;
}
div[role="radiogroup"] > label:nth-child(2),
div[role="radiogroup"] label[data-baseweb="radio"]:nth-child(2) { background: linear-gradient(135deg, #0f766e, #188a6b) !important; }
div[role="radiogroup"] > label:nth-child(3),
div[role="radiogroup"] label[data-baseweb="radio"]:nth-child(3) { background: linear-gradient(135deg, #b45309, #ea7c1b) !important; }
div[role="radiogroup"] > label:nth-child(4),
div[role="radiogroup"] label[data-baseweb="radio"]:nth-child(4) { background: linear-gradient(135deg, #4c1d95, #6d28d9) !important; }
div[role="radiogroup"] > label:nth-child(5),
div[role="radiogroup"] label[data-baseweb="radio"]:nth-child(5) { background: linear-gradient(135deg, #991b1b, #dc2626) !important; }
div[role="radiogroup"] > label:hover,
div[role="radiogroup"] label[data-baseweb="radio"]:hover {
    filter: brightness(1.12) !important;
}
div[role="radiogroup"] label:has(input:checked),
div[role="radiogroup"] label[aria-checked="true"] {
    background: linear-gradient(135deg, #f15a24, #ff8a3d) !important;
    border-color: rgba(255,255,255,0.80) !important;
    box-shadow: 0 0 0 2px rgba(255,255,255,0.16) !important;
}
div[role="radiogroup"] [data-testid="stMarkdownContainer"] p,
div[role="radiogroup"] label p {
    color: white !important;
    font-size: 0.69rem !important;
    font-weight: 850 !important;
}
.quick-start-box {
    background:
        linear-gradient(135deg, rgba(255,255,255,0.98), rgba(236,246,255,0.94)) !important;
    border: 1px solid rgba(255,255,255,0.58) !important;
    border-left: 8px solid #f15a24 !important;
    box-shadow: 0 16px 34px rgba(0,0,0,0.16) !important;
}
.quick-start-title {
    color: #102b5e !important;
    font-size: 1.05rem !important;
}
.quick-start-step {
    background:
        linear-gradient(135deg, #102b5e 0%, #0b4d91 100%) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    box-shadow: 0 8px 18px rgba(16, 42, 82, 0.12) !important;
}
.quick-start-step b {
    color: white !important;
}
.quick-start-num {
    background: #f15a24 !important;
}
div[data-testid="stMetric"],
.element-container:has([data-testid="stMetric"]) {
    background: transparent !important;
}
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.93) !important;
    border: 1px solid rgba(255,255,255,0.55) !important;
    border-radius: 16px !important;
    padding: 0.70rem 0.75rem !important;
    box-shadow: 0 12px 26px rgba(0,0,0,0.12) !important;
}
.overview-nav-button-area div.stButton > button {
    min-height: 50px !important;
    border-radius: 13px !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    background: linear-gradient(135deg, #102b5e, #0b4d91) !important;
    box-shadow: 0 10px 22px rgba(0,0,0,0.14) !important;
    font-weight: 900 !important;
}
.overview-nav-button-area div.stButton > button:hover {
    color: white !important;
    filter: brightness(1.10);
    border-color: rgba(255,255,255,0.55) !important;
}
.overview-nav-button-area div[data-testid="column"]:nth-child(2n) div.stButton > button {
    background: linear-gradient(135deg, #0f766e, #188a6b) !important;
}
.overview-image-card {
    display: flex;
    justify-content: center;
    align-items: flex-start;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.20);
    border-radius: 18px;
    padding: 0.35rem;
    box-shadow: 0 14px 30px rgba(0,0,0,0.16);
}
.overview-image-card img {
    width: 100% !important;
    max-width: 325px !important;
    height: auto !important;
    border-radius: 14px !important;
    display: block !important;
}
div[data-testid="stExpander"],
div[data-testid="stDataFrame"],
div[data-testid="stTable"],
.stDataFrame {
    background: rgba(255,255,255,0.92) !important;
    border-radius: 14px !important;
}
.section-card, .overview-banner, .color-band {
    background: rgba(255,255,255,0.93) !important;
}


/* v7.9 blue overview cleanup */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section[data-testid="stMain"] {
    background:
        radial-gradient(circle at 8% 10%, rgba(0,113,188,0.30), transparent 26%),
        radial-gradient(circle at 92% 8%, rgba(241,90,36,0.16), transparent 24%),
        linear-gradient(135deg, #06101f 0%, #0b2344 44%, #102b5e 100%) !important;
}
section[data-testid="stMain"] .block-container {
    background: transparent !important;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8fbff 0%, #eef6ff 58%, #f7fbff 100%) !important;
    border-right: 1px solid rgba(0,76,151,0.14);
}
section[data-testid="stSidebar"] * {
    color: #14213d !important;
}
section[data-testid="stSidebar"] .stButton > button {
    color: #102b5e !important;
    background: #ffffff !important;
    border: 1px solid rgba(0,76,151,0.18) !important;
}
.hero-card,
.quick-start-box,
div[data-testid="stExpander"],
[data-testid="stMetric"],
.section-card {
    background: rgba(255,255,255,0.94) !important;
    color: #14213d !important;
}
.top-nav-label {
    color: #ffffff !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.45);
}
div[role="radiogroup"] {
    background: rgba(6, 16, 31, 0.92) !important;
}
.command-center-card {
    background: rgba(255,255,255,0.95);
    color: #14213d;
    border: 1px solid rgba(255,255,255,0.55);
    border-radius: 18px;
    padding: 1.0rem;
    box-shadow: 0 16px 34px rgba(0,0,0,0.16);
    min-height: 355px;
}
.command-center-card h3,
.command-center-card h4,
.command-center-card p,
.command-center-card div {
    color: #14213d;
}
.command-step {
    border-left: 5px solid #0b70b7;
    background: linear-gradient(135deg, #ffffff, #edf6ff);
    border-radius: 12px;
    padding: 0.70rem 0.80rem;
    margin: 0.55rem 0;
    box-shadow: 0 8px 18px rgba(16,42,82,0.07);
}
.command-step.active {
    border-left-color: #f15a24;
}
.command-center-card div.stButton > button {
    background: linear-gradient(135deg, #102b5e, #0b4d91) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
    border-radius: 12px !important;
    font-weight: 850 !important;
}
.overview-image-card {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.22) !important;
    border-radius: 18px !important;
    padding: 0.45rem !important;
    box-shadow: 0 16px 34px rgba(0,0,0,0.18) !important;
}
.overview-image-card img {
    border-radius: 14px !important;
    width: 100% !important;
    height: auto !important;
}
.quick-start-step {
    color: #ffffff !important;
}
.quick-start-step b {
    color: #ffffff !important;
}


/* v8.0 command center expansion */
.command-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(92px, 1fr));
    gap: 0.55rem;
    margin: 0.75rem 0 0.85rem 0;
}
.command-kpi {
    border-radius: 14px;
    background: linear-gradient(135deg, #ffffff, #edf6ff);
    border: 1px solid rgba(0,76,151,0.15);
    padding: 0.62rem 0.68rem;
    box-shadow: 0 8px 18px rgba(16,42,82,0.08);
}
.command-kpi-label {
    font-size: 0.68rem;
    color: #526173 !important;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.02em;
}
.command-kpi-value {
    font-size: 1.15rem;
    color: #102b5e !important;
    font-weight: 950;
    line-height: 1.25;
}
.command-kpi-note {
    font-size: 0.68rem;
    color: #667085 !important;
    line-height: 1.15;
}
.command-recommendation {
    border-radius: 15px;
    background: linear-gradient(135deg, #102b5e, #0b4d91);
    color: white !important;
    padding: 0.82rem 0.90rem;
    margin: 0.70rem 0;
    border: 1px solid rgba(255,255,255,0.22);
    box-shadow: 0 10px 22px rgba(16,42,82,0.14);
}
.command-recommendation * {
    color: white !important;
}
.command-mini-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(110px, 1fr));
    gap: 0.55rem;
    margin: 0.72rem 0;
}
.command-mini {
    background: #ffffff;
    border: 1px solid rgba(0,76,151,0.13);
    border-radius: 14px;
    padding: 0.62rem 0.68rem;
    box-shadow: 0 8px 18px rgba(16,42,82,0.06);
}
.command-mini b {
    color: #102b5e !important;
}
.command-mini span {
    display: block;
    color: #667085 !important;
    font-size: 0.72rem;
    margin-top: 0.18rem;
}
.command-action-strip {
    background: rgba(241,90,36,0.10);
    border: 1px solid rgba(241,90,36,0.22);
    border-left: 5px solid #f15a24;
    border-radius: 14px;
    padding: 0.62rem 0.70rem;
    margin: 0.72rem 0 0.85rem 0;
    color: #14213d !important;
}
@media (max-width: 1200px) {
    .command-kpi-grid { grid-template-columns: repeat(2, minmax(92px, 1fr)); }
    .command-mini-row { grid-template-columns: 1fr; }
}



/* v8.6 clean contrast reset
   This replaces the layered v8.1-v8.5 CSS. Avoid broad rules like
   section[data-testid="stMain"] label { color:white }, because that breaks
   dropdowns, expanders, and light header cards.
*/

/* Keep the app background blue/navy. */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section[data-testid="stMain"] {
    background:
        radial-gradient(circle at 8% 10%, rgba(0,113,188,0.30), transparent 26%),
        radial-gradient(circle at 92% 8%, rgba(241,90,36,0.16), transparent 24%),
        linear-gradient(135deg, #06101f 0%, #0b2344 44%, #102b5e 100%) !important;
}

/* Text directly on the dark page should be white. Do NOT target all labels globally. */
section[data-testid="stMain"] h1,
section[data-testid="stMain"] h2,
section[data-testid="stMain"] h3,
section[data-testid="stMain"] h4,
section[data-testid="stMain"] h5,
section[data-testid="stMain"] h6,
.top-nav-label,
.home-actions-title {
    color: #ffffff !important;
}

/* Light cards and panels use dark text. */
.hero-card,
.hero-card *,
.quick-start-box,
.quick-start-box *,
.command-html-card,
.command-html-card *,
.command-kpi,
.command-kpi *,
.command-mini,
.command-mini *,
.command-action-strip,
.command-action-strip *,
.section-card,
.section-card *,
.overview-banner,
.overview-banner *,
div[data-testid="stExpander"],
div[data-testid="stExpander"] *,
details[data-testid="stExpander"],
details[data-testid="stExpander"] *,
summary,
summary *,
div[data-testid="stDataFrame"],
div[data-testid="stDataFrame"] *,
div[data-testid="stTable"],
div[data-testid="stTable"] *,
[data-testid="stMetric"],
[data-testid="stMetric"] *,
div[data-testid="stAlert"],
div[data-testid="stAlert"] *,
div[role="alert"],
div[role="alert"] * {
    color: #10213f !important;
    opacity: 1 !important;
}

/* Header subtitle is on a light card, so force dark. */
.hero-card .hero-subtitle,
.hero-card p,
.hero-card span,
.hero-card div {
    color: #26374f !important;
    opacity: 1 !important;
}
.hero-card .hero-title {
    color: #10213f !important;
}

/* Pills in the header stay dark text on light pills. */
.hero-pill,
.hero-chip,
.hero-pill *,
.hero-chip * {
    color: #10213f !important;
    background: #ffffff !important;
}

/* Quick Start blue cards are the exception: white text. */
.quick-start-step,
.quick-start-step *,
.quick-start-box .quick-start-step,
.quick-start-box .quick-start-step *,
.quick-start-num,
.quick-start-num * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Command Center dark recommendation bar is also white text. */
.command-recommendation,
.command-recommendation *,
.command-html-card .command-recommendation,
.command-html-card .command-recommendation * {
    color: #ffffff !important;
}

/* Main nav tabs stay white text. */
div[role="radiogroup"],
div[role="radiogroup"] *,
div[role="radiogroup"] label,
div[role="radiogroup"] label *,
div[role="radiogroup"] [data-testid="stMarkdownContainer"] *,
div[role="radiogroup"] [data-testid="stWidgetLabel"] * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Select boxes, dropdowns, text inputs, number inputs, date inputs:
   white field, black text. This includes the visible selected value and dropdown menu. */
.stSelectbox,
.stSelectbox *,
.stMultiSelect,
.stMultiSelect *,
.stTextInput,
.stTextInput *,
.stNumberInput,
.stNumberInput *,
.stDateInput,
.stDateInput *,
.stTimeInput,
.stTimeInput *,
.stTextArea,
.stTextArea *,
[data-baseweb],
[data-baseweb] *,
input,
textarea,
select,
option,
div[role="listbox"],
div[role="listbox"] *,
ul[role="listbox"],
ul[role="listbox"] *,
li[role="option"],
li[role="option"] *,
div[role="option"],
div[role="option"] *,
div[role="menu"],
div[role="menu"] * {
    color: #10213f !important;
    opacity: 1 !important;
}

/* Keep actual form surfaces light. */
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="base-input"],
[data-baseweb="textarea"],
input,
textarea,
select,
div[role="listbox"],
ul[role="listbox"],
div[role="menu"] {
    background: #ffffff !important;
    background-color: #ffffff !important;
}

/* Placeholder text should be readable gray. */
input::placeholder,
textarea::placeholder,
[data-baseweb] [class*="placeholder"],
[data-baseweb] [class*="Placeholder"] {
    color: #667085 !important;
    opacity: 1 !important;
}

/* Widget labels: dark when attached to a light control or inside a light expander/card. */
div[data-testid="stWidgetLabel"],
div[data-testid="stWidgetLabel"] *,
label[data-testid="stWidgetLabel"],
label[data-testid="stWidgetLabel"] *,
div[data-testid="stExpander"] label,
div[data-testid="stExpander"] label *,
.section-card label,
.section-card label *,
.command-html-card label,
.command-html-card label *,
.quick-start-box label,
.quick-start-box label * {
    color: #10213f !important;
}

/* If a label sits directly on the navy page outside a light panel, make it white. */
section[data-testid="stMain"] > div label,
section[data-testid="stMain"] > div [data-testid="stCaptionContainer"] {
    color: #ffffff !important;
}

/* Help/info bars: light background, dark text. */
.color-band,
.info-band,
.help-band,
.note-band,
div[class*="color-band"],
div[class*="info-band"],
div[class*="help-band"],
div[class*="note-band"],
div[data-testid="stAlert"],
div[role="alert"] {
    background: #eef8f2 !important;
    color: #10213f !important;
    border-left: 6px solid #1b9e77 !important;
    border-radius: 12px !important;
}
.color-band *,
.info-band *,
.help-band *,
.note-band *,
div[class*="color-band"] *,
div[class*="info-band"] *,
div[class*="help-band"] *,
div[class*="note-band"] *,
div[data-testid="stAlert"] *,
div[role="alert"] * {
    color: #10213f !important;
}

/* Buttons: stable orange in normal/hover/focus/active. */
.stButton > button:not(:disabled),
.stDownloadButton > button:not(:disabled),
div[data-testid="stButton"] button:not(:disabled),
div[data-testid="stDownloadButton"] button:not(:disabled),
button[data-testid^="stBaseButton"]:not(:disabled),
button[kind="primary"]:not(:disabled),
button[kind="secondary"]:not(:disabled),
div[data-testid="stFormSubmitButton"] button:not(:disabled) {
    background: linear-gradient(135deg, #f15a24, #ff8a3d) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255,255,255,0.55) !important;
    border-radius: 12px !important;
    box-shadow: 0 8px 18px rgba(241,90,36,0.24) !important;
    font-weight: 850 !important;
}
.stButton > button:not(:disabled):hover,
.stButton > button:not(:disabled):focus,
.stButton > button:not(:disabled):active,
.stDownloadButton > button:not(:disabled):hover,
.stDownloadButton > button:not(:disabled):focus,
.stDownloadButton > button:not(:disabled):active,
button[data-testid^="stBaseButton"]:not(:disabled):hover,
button[data-testid^="stBaseButton"]:not(:disabled):focus,
button[data-testid^="stBaseButton"]:not(:disabled):active {
    background: linear-gradient(135deg, #f15a24, #ff8a3d) !important;
    color: #ffffff !important;
    filter: brightness(1.04);
}
.stButton > button:not(:disabled) *,
.stDownloadButton > button:not(:disabled) *,
button[data-testid^="stBaseButton"]:not(:disabled) * {
    color: #ffffff !important;
}

/* Disabled buttons stay gray but readable. */
.stButton > button:disabled,
.stDownloadButton > button:disabled,
button:disabled {
    background: rgba(255,255,255,0.55) !important;
    color: rgba(16,33,63,0.62) !important;
    border: 1px solid rgba(255,255,255,0.45) !important;
    box-shadow: none !important;
}
.stButton > button:disabled *,
.stDownloadButton > button:disabled *,
button:disabled * {
    color: rgba(16,33,63,0.62) !important;
}

/* Sidebar remains light/readable. */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8fbff 0%, #eef6ff 58%, #f7fbff 100%) !important;
}
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] *,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #10213f !important;
}
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] button {
    color: #ffffff !important;
}


/* v8.7 navy-zone text fix
   Keep text white on dark/navy sections, without changing dropdowns/inputs/light cards.
*/

/* Metric cards are sitting on the navy background, so make their text white. */
section[data-testid="stMain"] [data-testid="stMetric"],
section[data-testid="stMain"] [data-testid="stMetric"] *,
section[data-testid="stMain"] [data-testid="stMetricLabel"],
section[data-testid="stMain"] [data-testid="stMetricLabel"] *,
section[data-testid="stMain"] [data-testid="stMetricValue"],
section[data-testid="stMain"] [data-testid="stMetricValue"] * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* But if a metric ever appears inside an explicitly light panel, keep it dark. */
.hero-card [data-testid="stMetric"],
.hero-card [data-testid="stMetric"] *,
.quick-start-box [data-testid="stMetric"],
.quick-start-box [data-testid="stMetric"] *,
.section-card [data-testid="stMetric"],
.section-card [data-testid="stMetric"] *,
div[data-testid="stExpander"] [data-testid="stMetric"],
div[data-testid="stExpander"] [data-testid="stMetric"] *,
.command-html-card [data-testid="stMetric"],
.command-html-card [data-testid="stMetric"] * {
    color: #10213f !important;
}

/* Command-center headings and action area are directly on the navy zone. */
.command-title,
.home-actions-title,
section[data-testid="stMain"] .command-title,
section[data-testid="stMain"] .home-actions-title {
    color: #ffffff !important;
    opacity: 1 !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.35);
}

/* Status/action strip on the navy background should read like a dark callout, not dark text on dark. */
.command-action-strip,
.command-action-strip *,
section[data-testid="stMain"] .command-action-strip,
section[data-testid="stMain"] .command-action-strip * {
    color: #ffffff !important;
    opacity: 1 !important;
}
.command-action-strip {
    background: rgba(241, 90, 36, 0.18) !important;
    border: 1px solid rgba(241, 90, 36, 0.38) !important;
    border-left: 6px solid #f15a24 !important;
}

/* v8.8 removed broad main-page markdown/caption white rule. */

/* Re-protect light areas after the direct navy text rule above. */
.hero-card [data-testid="stMarkdownContainer"] p,
.quick-start-box [data-testid="stMarkdownContainer"] p,
.section-card [data-testid="stMarkdownContainer"] p,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stDataFrame"] *,
div[data-testid="stTable"] *,
div[data-testid="stAlert"] *,
div[role="alert"] *,
.command-mini,
.command-mini *,
.command-kpi,
.command-kpi *,
input,
textarea,
select,
option,
[data-baseweb],
[data-baseweb] *,
div[role="listbox"],
div[role="listbox"] *,
div[role="option"],
div[role="option"] * {
    color: #10213f !important;
}

/* Keep dark quickstart cards and top nav white. */
.quick-start-step,
.quick-start-step *,
div[role="radiogroup"],
div[role="radiogroup"] *,
.command-recommendation,
.command-recommendation * {
    color: #ffffff !important;
}

/* Header subtitle is on a light card, so keep it dark. */
.hero-card .hero-subtitle,
.hero-card .hero-subtitle *,
.hero-card p {
    color: #26374f !important;
}


/* v8.8 scoped text fix
   Fix strategy:
   - Do NOT force generic Streamlit markdown/labels to white.
   - Only custom dark sections get white text.
   - Streamlit widgets/dropdowns/inputs/expanders keep dark text.
*/

/* Header card/subtitle: light background = dark text. */
.hero-card,
.hero-card *,
.hero-card p,
.hero-card span,
.hero-card div,
.hero-card [data-testid="stMarkdownContainer"] p {
    color: #10213f !important;
    opacity: 1 !important;
}
.hero-card .hero-subtitle,
.hero-card p {
    color: #26374f !important;
}

/* Custom dark/navy zones only. */
.navy-text,
.navy-text *,
.command-title,
.home-actions-title,
.top-nav-label,
section[data-testid="stMain"] .command-title,
section[data-testid="stMain"] .home-actions-title,
section[data-testid="stMain"] .top-nav-label {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Dark cards that are supposed to be white text. */
.quick-start-step,
.quick-start-step *,
.command-recommendation,
.command-recommendation *,
div[role="radiogroup"],
div[role="radiogroup"] *,
div[role="radiogroup"] label,
div[role="radiogroup"] label * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Metrics on navy background = white text. */
section[data-testid="stMain"] [data-testid="stMetric"],
section[data-testid="stMain"] [data-testid="stMetric"] *,
section[data-testid="stMain"] [data-testid="stMetricLabel"],
section[data-testid="stMain"] [data-testid="stMetricLabel"] *,
section[data-testid="stMain"] [data-testid="stMetricValue"],
section[data-testid="stMain"] [data-testid="stMetricValue"] * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Metrics inside light panels/cards = dark text. */
.hero-card [data-testid="stMetric"],
.hero-card [data-testid="stMetric"] *,
.quick-start-box [data-testid="stMetric"],
.quick-start-box [data-testid="stMetric"] *,
.section-card [data-testid="stMetric"],
.section-card [data-testid="stMetric"] *,
div[data-testid="stExpander"] [data-testid="stMetric"],
div[data-testid="stExpander"] [data-testid="stMetric"] *,
.command-html-card [data-testid="stMetric"],
.command-html-card [data-testid="stMetric"] * {
    color: #10213f !important;
}

/* Light containers: always dark text. */
.command-html-card,
.command-html-card *,
.command-mini,
.command-mini *,
.command-kpi,
.command-kpi *,
.command-action-strip,
.command-action-strip *,
.quick-start-box,
.quick-start-box *,
.section-card,
.section-card *,
div[data-testid="stExpander"],
div[data-testid="stExpander"] *,
details[data-testid="stExpander"],
details[data-testid="stExpander"] *,
summary,
summary *,
div[data-testid="stDataFrame"],
div[data-testid="stDataFrame"] *,
div[data-testid="stTable"],
div[data-testid="stTable"] *,
div[data-testid="stAlert"],
div[data-testid="stAlert"] *,
div[role="alert"],
div[role="alert"] * {
    color: #10213f !important;
    opacity: 1 !important;
}

/* Re-apply intentional dark-card exceptions after the light-container rule. */
.quick-start-step,
.quick-start-step *,
.quick-start-num,
.quick-start-num *,
.command-recommendation,
.command-recommendation *,
.command-html-card .command-recommendation,
.command-html-card .command-recommendation *,
div[role="radiogroup"],
div[role="radiogroup"] *,
div[role="radiogroup"] label,
div[role="radiogroup"] label * {
    color: #ffffff !important;
}

/* All form controls/dropdowns/fill-in spaces = dark text on light control. */
.stSelectbox,
.stSelectbox *,
.stMultiSelect,
.stMultiSelect *,
.stTextInput,
.stTextInput *,
.stNumberInput,
.stNumberInput *,
.stDateInput,
.stDateInput *,
.stTimeInput,
.stTimeInput *,
.stTextArea,
.stTextArea *,
.stFileUploader,
.stFileUploader *,
[data-baseweb],
[data-baseweb] *,
input,
textarea,
select,
option,
div[role="listbox"],
div[role="listbox"] *,
ul[role="listbox"],
ul[role="listbox"] *,
li[role="option"],
li[role="option"] *,
div[role="option"],
div[role="option"] *,
div[role="menu"],
div[role="menu"] * {
    color: #10213f !important;
    opacity: 1 !important;
}

/* Force actual control backgrounds light. */
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="base-input"],
[data-baseweb="textarea"],
input,
textarea,
select,
div[role="listbox"],
ul[role="listbox"],
div[role="menu"] {
    background: #ffffff !important;
    background-color: #ffffff !important;
}

/* Placeholder text. */
input::placeholder,
textarea::placeholder,
[data-baseweb] [class*="placeholder"],
[data-baseweb] [class*="Placeholder"] {
    color: #667085 !important;
    opacity: 1 !important;
}

/* Help/info bars = readable. */
.color-band,
.info-band,
.help-band,
.note-band,
div[class*="color-band"],
div[class*="info-band"],
div[class*="help-band"],
div[class*="note-band"],
div[data-testid="stAlert"],
div[role="alert"] {
    background: #eef8f2 !important;
    color: #10213f !important;
    border-left: 6px solid #1b9e77 !important;
}
.color-band *,
.info-band *,
.help-band *,
.note-band *,
div[class*="color-band"] *,
div[class*="info-band"] *,
div[class*="help-band"] *,
div[class*="note-band"] *,
div[data-testid="stAlert"] *,
div[role="alert"] * {
    color: #10213f !important;
}


/* v8.9 scoped widget-label and navy text fix
   This fixes the split:
   - labels/headings on navy = white
   - actual dropdown/input text = black
   - labels inside light expanders/cards = black
*/

/* Direct navy-zone headings and plain Streamlit headers. */
section[data-testid="stMain"] h1,
section[data-testid="stMain"] h2,
section[data-testid="stMain"] h3,
section[data-testid="stMain"] h4,
section[data-testid="stMain"] h5,
section[data-testid="stMain"] h6,
section[data-testid="stMain"] .navy-text,
section[data-testid="stMain"] .navy-text *,
section[data-testid="stMain"] .small-note,
section[data-testid="stMain"] .small-note * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Top-level widget labels on the navy background should be white. */
section[data-testid="stMain"] div[data-testid="stWidgetLabel"],
section[data-testid="stMain"] div[data-testid="stWidgetLabel"] *,
section[data-testid="stMain"] label[data-testid="stWidgetLabel"],
section[data-testid="stMain"] label[data-testid="stWidgetLabel"] *,
section[data-testid="stMain"] .stCheckbox label,
section[data-testid="stMain"] .stCheckbox label *,
section[data-testid="stMain"] .stSelectbox > label,
section[data-testid="stMain"] .stSelectbox > label *,
section[data-testid="stMain"] .stMultiSelect > label,
section[data-testid="stMain"] .stMultiSelect > label *,
section[data-testid="stMain"] .stTextInput > label,
section[data-testid="stMain"] .stTextInput > label *,
section[data-testid="stMain"] .stNumberInput > label,
section[data-testid="stMain"] .stNumberInput > label *,
section[data-testid="stMain"] .stFileUploader > label,
section[data-testid="stMain"] .stFileUploader > label *,
section[data-testid="stMain"] .stSlider > label,
section[data-testid="stMain"] .stSlider > label * {
    color: #ffffff !important;
    opacity: 1 !important;
    text-shadow: 0 1px 2px rgba(0,0,0,0.28);
}

/* Actual controls/dropdowns/select values stay black on white. */
section[data-testid="stMain"] [data-baseweb],
section[data-testid="stMain"] [data-baseweb] *,
section[data-testid="stMain"] input,
section[data-testid="stMain"] input *,
section[data-testid="stMain"] textarea,
section[data-testid="stMain"] textarea *,
section[data-testid="stMain"] select,
section[data-testid="stMain"] option,
section[data-testid="stMain"] div[role="listbox"],
section[data-testid="stMain"] div[role="listbox"] *,
section[data-testid="stMain"] ul[role="listbox"],
section[data-testid="stMain"] ul[role="listbox"] *,
section[data-testid="stMain"] li[role="option"],
section[data-testid="stMain"] li[role="option"] *,
section[data-testid="stMain"] div[role="option"],
section[data-testid="stMain"] div[role="option"] *,
section[data-testid="stMain"] div[role="menu"],
section[data-testid="stMain"] div[role="menu"] * {
    color: #10213f !important;
    opacity: 1 !important;
    text-shadow: none !important;
}

/* Actual control surfaces stay light. */
section[data-testid="stMain"] [data-baseweb="select"],
section[data-testid="stMain"] [data-baseweb="select"] > div,
section[data-testid="stMain"] [data-baseweb="input"],
section[data-testid="stMain"] [data-baseweb="input"] > div,
section[data-testid="stMain"] [data-baseweb="base-input"],
section[data-testid="stMain"] [data-baseweb="textarea"],
section[data-testid="stMain"] input,
section[data-testid="stMain"] textarea,
section[data-testid="stMain"] select,
section[data-testid="stMain"] div[role="listbox"],
section[data-testid="stMain"] ul[role="listbox"],
section[data-testid="stMain"] div[role="menu"] {
    background: #ffffff !important;
    background-color: #ffffff !important;
}

/* Placeholder text. */
section[data-testid="stMain"] input::placeholder,
section[data-testid="stMain"] textarea::placeholder,
section[data-testid="stMain"] [data-baseweb] [class*="placeholder"],
section[data-testid="stMain"] [data-baseweb] [class*="Placeholder"] {
    color: #667085 !important;
    opacity: 1 !important;
}

/* Labels inside light expanders/cards should be dark, not white. */
section[data-testid="stMain"] div[data-testid="stExpander"] div[data-testid="stWidgetLabel"],
section[data-testid="stMain"] div[data-testid="stExpander"] div[data-testid="stWidgetLabel"] *,
section[data-testid="stMain"] div[data-testid="stExpander"] label,
section[data-testid="stMain"] div[data-testid="stExpander"] label *,
section[data-testid="stMain"] details[data-testid="stExpander"] div[data-testid="stWidgetLabel"],
section[data-testid="stMain"] details[data-testid="stExpander"] div[data-testid="stWidgetLabel"] *,
section[data-testid="stMain"] details[data-testid="stExpander"] label,
section[data-testid="stMain"] details[data-testid="stExpander"] label *,
section[data-testid="stMain"] .section-card div[data-testid="stWidgetLabel"],
section[data-testid="stMain"] .section-card div[data-testid="stWidgetLabel"] *,
section[data-testid="stMain"] .command-html-card div[data-testid="stWidgetLabel"],
section[data-testid="stMain"] .command-html-card div[data-testid="stWidgetLabel"] *,
section[data-testid="stMain"] .quick-start-box div[data-testid="stWidgetLabel"],
section[data-testid="stMain"] .quick-start-box div[data-testid="stWidgetLabel"] * {
    color: #10213f !important;
    opacity: 1 !important;
    text-shadow: none !important;
}

/* Progress bar/status text on navy should be white. */
section[data-testid="stMain"] div[data-testid="stProgress"],
section[data-testid="stMain"] div[data-testid="stProgress"] *,
section[data-testid="stMain"] div[data-testid="stStatusWidget"],
section[data-testid="stMain"] div[data-testid="stStatusWidget"] *,
section[data-testid="stMain"] .stProgress,
section[data-testid="stMain"] .stProgress *,
section[data-testid="stMain"] .stSpinner,
section[data-testid="stMain"] .stSpinner * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* Metric cards and other navy-zone status text stay white. */
section[data-testid="stMain"] [data-testid="stMetric"],
section[data-testid="stMain"] [data-testid="stMetric"] *,
section[data-testid="stMain"] [data-testid="stMetricLabel"],
section[data-testid="stMain"] [data-testid="stMetricLabel"] *,
section[data-testid="stMain"] [data-testid="stMetricValue"],
section[data-testid="stMain"] [data-testid="stMetricValue"] * {
    color: #ffffff !important;
    opacity: 1 !important;
}

/* But metrics inside light containers stay dark. */
section[data-testid="stMain"] .hero-card [data-testid="stMetric"],
section[data-testid="stMain"] .hero-card [data-testid="stMetric"] *,
section[data-testid="stMain"] .command-html-card [data-testid="stMetric"],
section[data-testid="stMain"] .command-html-card [data-testid="stMetric"] *,
section[data-testid="stMain"] div[data-testid="stExpander"] [data-testid="stMetric"],
section[data-testid="stMain"] div[data-testid="stExpander"] [data-testid="stMetric"] * {
    color: #10213f !important;
}

/* Single-well forecast callouts and direct markdown on navy. */
section[data-testid="stMain"] .navy-zone,
section[data-testid="stMain"] .navy-zone *,
section[data-testid="stMain"] .transition-point,
section[data-testid="stMain"] .transition-point * {
    color: #ffffff !important;
}

/* Keep top nav white text but give every tab a distinct color. */
div[role="radiogroup"] label,
div[role="radiogroup"] label *,
div[role="radiogroup"] [data-testid="stMarkdownContainer"] p {
    color: #ffffff !important;
    opacity: 1 !important;
}

div[role="radiogroup"] > label:nth-of-type(1), div[role="radiogroup"] > div:nth-child(1) label { background: linear-gradient(135deg, #f97316, #fb923c) !important; }
div[role="radiogroup"] > label:nth-of-type(2), div[role="radiogroup"] > div:nth-child(2) label { background: linear-gradient(135deg, #059669, #34d399) !important; }
div[role="radiogroup"] > label:nth-of-type(3), div[role="radiogroup"] > div:nth-child(3) label { background: linear-gradient(135deg, #d97706, #f59e0b) !important; }
div[role="radiogroup"] > label:nth-of-type(4), div[role="radiogroup"] > div:nth-child(4) label { background: linear-gradient(135deg, #7c3aed, #a855f7) !important; }
div[role="radiogroup"] > label:nth-of-type(5), div[role="radiogroup"] > div:nth-child(5) label { background: linear-gradient(135deg, #dc2626, #ef4444) !important; }
div[role="radiogroup"] > label:nth-of-type(6), div[role="radiogroup"] > div:nth-child(6) label { background: linear-gradient(135deg, #0891b2, #22d3ee) !important; }
div[role="radiogroup"] > label:nth-of-type(7), div[role="radiogroup"] > div:nth-child(7) label { background: linear-gradient(135deg, #0d9488, #2dd4bf) !important; }
div[role="radiogroup"] > label:nth-of-type(8), div[role="radiogroup"] > div:nth-child(8) label { background: linear-gradient(135deg, #9333ea, #c084fc) !important; }
div[role="radiogroup"] > label:nth-of-type(9), div[role="radiogroup"] > div:nth-child(9) label { background: linear-gradient(135deg, #16a34a, #86efac) !important; }
div[role="radiogroup"] > label:nth-of-type(10), div[role="radiogroup"] > div:nth-child(10) label { background: linear-gradient(135deg, #e11d48, #fb7185) !important; }
div[role="radiogroup"] > label:nth-of-type(11), div[role="radiogroup"] > div:nth-child(11) label { background: linear-gradient(135deg, #ea580c, #fdba74) !important; }
div[role="radiogroup"] > label:nth-of-type(12), div[role="radiogroup"] > div:nth-child(12) label { background: linear-gradient(135deg, #db2777, #f472b6) !important; }
div[role="radiogroup"] > label:nth-of-type(13), div[role="radiogroup"] > div:nth-child(13) label { background: linear-gradient(135deg, #4f46e5, #818cf8) !important; }

/* Light header card remains dark text. */
.hero-card,
.hero-card *,
.hero-card p,
.hero-card span,
.hero-card div,
.hero-card .hero-subtitle {
    color: #26374f !important;
    opacity: 1 !important;
}
.hero-card .hero-title {
    color: #10213f !important;
}

</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=1800, show_spinner=False)
def get_live_prices(default_oil=85.0, default_gas=2.50):
    oil, gas = default_oil, default_gas
    if yf is None:
        return oil, gas

    def _last_price(ticker):
        try:
            hist = yf.Ticker(ticker).history(period="10d")
            if hist is not None and not hist.empty and "Close" in hist:
                close = hist["Close"].dropna()
                if not close.empty:
                    return round(float(close.iloc[-1]), 2)
        except Exception:
            pass
        try:
            hist = yf.download(ticker, period="10d", progress=False, auto_adjust=False)
            if hist is not None and not hist.empty and "Close" in hist:
                close = hist["Close"].dropna()
                if not close.empty:
                    return round(float(close.iloc[-1]), 2)
        except Exception:
            pass
        return None

    oil_live = _last_price("CL=F")
    gas_live = _last_price("NG=F")
    if oil_live is not None:
        oil = oil_live
    if gas_live is not None:
        gas = gas_live
    return oil, gas


def safe_float(value, fallback):
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except Exception:
        pass
    return float(fallback)


def optimize_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["float64"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="float")
    for col in out.select_dtypes(include=["int64"]).columns:
        out[col] = pd.to_numeric(out[col], downcast="integer")
    return out


class UploadedBytes:
    """Small wrapper so stored upload bytes can be read like a Streamlit UploadedFile."""
    def __init__(self, name: str, raw: bytes):
        self.name = name
        self._raw = raw

    @property
    def size(self):
        return len(self._raw or b"")

    def getvalue(self) -> bytes:
        return self._raw


def raw_upload_available() -> bool:
    return (
        st.session_state.get("raw_df") is not None
        or st.session_state.get("raw_file_bytes") is not None
    )


def get_raw_upload_file():
    raw_bytes = st.session_state.get("raw_file_bytes")
    raw_name = st.session_state.get("raw_file_name", "uploaded.csv")
    if raw_bytes is None:
        return None
    return UploadedBytes(raw_name, raw_bytes)


def clear_uploaded_source():
    st.session_state.raw_df = None
    st.session_state.raw_file_bytes = None
    st.session_state.raw_file_name = ""
    st.session_state.raw_file_size = 0
    st.session_state.raw_file_columns = []
    st.session_state.raw_file_rows_est = None
    st.session_state.upload_preview_df = pd.DataFrame()
    st.session_state.last_uploaded_signature = ""


def mapped_source_columns() -> list[str]:
    """Only load columns that the model actually uses."""
    cols = []
    for col in st.session_state.get("column_map", {}).values():
        if col and str(col).strip() and col not in cols:
            cols.append(col)
    return cols


def load_model_input_dataframe() -> pd.DataFrame:
    """Load only mapped columns for building the model."""
    if st.session_state.get("raw_df") is not None:
        return st.session_state.raw_df

    upload_file = get_raw_upload_file()
    if upload_file is None:
        return pd.DataFrame()

    usecols = mapped_source_columns()
    return optimize_df(read_uploaded_file(upload_file, usecols=usecols))




def init_state():
    if "settings" not in st.session_state:
        s = default_settings()
        if s.get("use_live_prices_on_start", True):
            oil_live, gas_live = get_live_prices(s["oil_price"], s["gas_price"])
            s["oil_price"], s["gas_price"] = oil_live, gas_live
            s["price_source"] = "Live futures via yfinance when available; fallback defaults if unavailable"
        st.session_state.settings = s
    defaults = {
        "stage_thresholds": default_stage_thresholds(),
        "lift_rules": default_lift_rules(),
        "basin_reference": default_basin_reference(),
        "product_economics": default_product_economics(),
        "contacts": default_contacts(),
        "confidence_weights": default_confidence_weights(),
        "raw_df": None,
        "raw_file_bytes": None,
        "raw_file_name": "",
        "raw_file_size": 0,
        "raw_file_columns": [],
        "raw_file_rows_est": None,
        "upload_preview_df": pd.DataFrame(),
        "column_map": {},
        "well_tracker": pd.DataFrame(),
        "alerts": pd.DataFrame(),
        "operator_tam": pd.DataFrame(),
        "location_data": pd.DataFrame(),
        "rrc_location_data": pd.DataFrame(),
        "rrc_location_stats": {},
        "keep_raw_after_build": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()
if not st.session_state.get("live_price_initialized", False):
    _oil_live, _gas_live = get_live_prices(st.session_state.settings.get("oil_price", 85.0), st.session_state.settings.get("gas_price", 2.50))
    st.session_state.settings["oil_price"] = _oil_live
    st.session_state.settings["gas_price"] = _gas_live
    st.session_state.live_price_initialized = True



def section_header(title: str, subtitle: str = "", icon: str = ""):
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-title">{(icon + " ") if icon else ""}{title}</div>
            <div class="section-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(text: str, color: str = "blue") -> str:
    color = color if color in ["blue", "green", "amber", "red", "gray"] else "blue"
    return f'<span class="badge badge-{color}">{text}</span>'


def stage_color(stage: str) -> str:
    s = str(stage or "").lower()
    if "initial" in s:
        return "green"
    if "upper" in s:
        return "blue"
    if "core" in s:
        return "amber"
    if "late" in s:
        return "amber"
    if "end" in s:
        return "gray"
    return "blue"


def priority_color(priority: str) -> str:
    p = str(priority or "").lower()
    if "top" in p:
        return "red"
    if "high" in p:
        return "amber"
    if "medium" in p:
        return "blue"
    return "gray"


def workflow_card(icon: str, title: str, text: str):
    st.markdown(
        f"""
        <div class="workflow-card">
            <div class="workflow-icon">{icon}</div>
            <div class="workflow-title">{title}</div>
            <div class="workflow-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def export_table_button(df: pd.DataFrame, filename: str, key: str, label: str = "Download as CSV"):
    if df is None or df.empty:
        return
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8"),
        filename,
        "text/csv",
        key=key,
    )


def format_percent_columns_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Show confidence/variance/percentage columns as 00.00% style strings without changing downloads."""
    if df is None or df.empty:
        return df
    out = df.copy()
    percent_terms = ["confidence", "variance", "gross_margin_pct", "margin_pct", "water_cut"]
    for col in out.columns:
        low = str(col).lower()
        if any(term in low for term in percent_terms):
            def fmt(x):
                try:
                    if pd.isna(x):
                        return ""
                    v = float(x)
                    if abs(v) <= 1.5:
                        return f"{v:.2%}"
                    return f"{v:.2f}%"
                except Exception:
                    return x
            out[col] = out[col].map(fmt)
    return out


def normalize_api_for_match(value) -> str:
    s = str(value or "").strip()
    return "".join(ch for ch in s if ch.isdigit())


def api_prefix_code(value) -> str:
    digits = normalize_api_for_match(value)
    return digits[:2] if len(digits) >= 2 else ""


def api_state_guess(value) -> str:
    prefix = api_prefix_code(value)
    mapping = {
        "42": "Texas",
        "30": "New Mexico",
        "33": "North Dakota",
        "05": "Colorado",
        "35": "Oklahoma",
        "43": "Utah",
        "49": "Texas",
    }
    return mapping.get(prefix, "Unknown / not mapped")


def texas_drilling_search_url(api="", well_name="", operator="") -> str:
    # Link only. The integrated map uses coordinates from the uploaded data/location file.
    from urllib.parse import urlencode
    params = {
        "api_no": str(api or ""),
        "county": "",
        "lease_key": "",
        "well_name": str(well_name or ""),
        "operator_name": str(operator or ""),
        "field_formation": "",
    }
    return "https://www.texas-drilling.com/map-search?" + urlencode(params)


def coordinates_look_valid(lat, lon, api_value=None, state_value=None, country_value=None) -> bool:
    """Reject placeholder or mis-mapped coordinates before the map uses them."""
    try:
        lat = float(lat)
        lon = float(lon)
    except Exception:
        return False

    if pd.isna(lat) or pd.isna(lon):
        return False
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return False

    # This catches the prior Africa/Atlantic issue from 0-ish or wrong X/Y columns.
    if abs(lat) < 1 and abs(lon) < 20:
        return False

    api_digits = normalize_api_for_match(api_value)
    state = str(state_value or "").upper().strip()
    country = str(country_value or "").upper().strip()
    us_states = {
        "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","ID","IL","IN","IA","KS","KY",
        "LA","ME","MD","MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ","NM","NY","NC","ND",
        "OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VT","VA","WA","WV","WI","WY"
    }
    looks_us = (
        len(api_digits) >= 8
        or state in us_states
        or country in {"US", "USA", "UNITED STATES", "UNITED STATES OF AMERICA"}
    )
    if looks_us and not (15 <= lat <= 75 and -180 <= lon <= -45):
        return False

    return True


def clean_coordinate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce, sign-correct, swap obvious lat/lon errors, and flag invalid coordinates."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if "latitude" not in out.columns:
        out["latitude"] = np.nan
    if "longitude" not in out.columns:
        out["longitude"] = np.nan
    if "api" not in out.columns:
        out["api"] = ""
    if "state" not in out.columns:
        out["state"] = ""
    if "country" not in out.columns:
        out["country"] = ""

    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")

    # If latitude/longitude are obviously swapped, fix them.
    swap_mask = out["latitude"].abs().gt(90) & out["longitude"].abs().le(90)
    if swap_mask.any():
        tmp = out.loc[swap_mask, "latitude"].copy()
        out.loc[swap_mask, "latitude"] = out.loc[swap_mask, "longitude"]
        out.loc[swap_mask, "longitude"] = tmp

    # US longitudes should normally be negative. Correct common positive-longitude exports.
    positive_us_lon = out["latitude"].between(15, 75) & out["longitude"].between(45, 180)
    if positive_us_lon.any():
        out.loc[positive_us_lon, "longitude"] = -out.loc[positive_us_lon, "longitude"].abs()

    out["coordinate_valid"] = out.apply(
        lambda r: coordinates_look_valid(
            r.get("latitude"),
            r.get("longitude"),
            r.get("api"),
            r.get("state"),
            r.get("country"),
        ),
        axis=1,
    )
    out["coordinate_issue"] = np.where(out["coordinate_valid"], "", "Missing/invalid/suspicious coordinate")
    return out


def normalize_location_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a separate well-location file for merging into Well Tracker."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["api", "well_name", "operator", "latitude", "longitude", "location_source", "coordinate_valid"])

    def ncol(c):
        return "".join(ch for ch in str(c).upper() if ch.isalnum())

    cols = {ncol(c): c for c in df.columns}

    def pick(*names):
        for name in names:
            key = ncol(name)
            if key in cols:
                return cols[key]
        return None

    api_col = pick("api", "api_uwi", "api uwi", "api number", "api no", "api_no", "api10", "api14")
    well_col = pick("well_name", "well name", "well", "lease", "lease name")
    op_col = pick("operator", "operator name", "current operator", "company", "company name", "account", "account name")
    state_col = pick("state", "state province", "stateprovince", "province")
    country_col = pick("country")
    lat_col = pick("latitude", "lat", "surface latitude", "surface lat", "bh latitude", "bhl latitude", "bottom hole latitude")
    lon_col = pick("longitude", "long", "lon", "lng", "surface longitude", "surface long", "bh longitude", "bhl longitude", "bottom hole longitude")

    out = pd.DataFrame(index=df.index)
    out["api"] = df[api_col].astype(str).str.strip() if api_col else ""
    out["well_name"] = df[well_col].astype(str).str.strip() if well_col else ""
    out["operator"] = df[op_col].astype(str).str.strip() if op_col else ""
    out["state"] = df[state_col].astype(str).str.strip() if state_col else ""
    out["country"] = df[country_col].astype(str).str.strip() if country_col else ""
    out["latitude"] = pd.to_numeric(df[lat_col], errors="coerce") if lat_col else np.nan
    out["longitude"] = pd.to_numeric(df[lon_col], errors="coerce") if lon_col else np.nan
    out["location_source"] = "uploaded location file"
    out["api_match"] = out["api"].apply(normalize_api_for_match)

    out = clean_coordinate_frame(out)
    out = out[out["coordinate_valid"]].copy()
    return out.reset_index(drop=True)


def apply_location_data(wt: pd.DataFrame, location_df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing latitude/longitude in Well Tracker from uploaded/RRC location data."""
    if wt is None or wt.empty:
        return pd.DataFrame()

    out = wt.copy()
    if "latitude" not in out.columns:
        out["latitude"] = np.nan
    if "longitude" not in out.columns:
        out["longitude"] = np.nan

    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")

    # Treat placeholder 0/0 or invalid source coordinates as missing so API/cache matches can fill them.
    if "api" in out.columns:
        valid_existing = [
            coordinates_look_valid(lat, lon, api_value=api, state_value=state, country_value="")
            for lat, lon, api, state in zip(
                out["latitude"],
                out["longitude"],
                out["api"].fillna(""),
                out.get("state", pd.Series("", index=out.index)).fillna(""),
            )
        ]
    else:
        valid_existing = [
            coordinates_look_valid(lat, lon)
            for lat, lon in zip(out["latitude"], out["longitude"])
        ]
    valid_existing = pd.Series(valid_existing, index=out.index)
    out.loc[~valid_existing, ["latitude", "longitude"]] = np.nan

    out["api_match_generic"] = out["api"].apply(normalize_api_for_match) if "api" in out.columns else ""
    out["api_match_rrc"] = out["api"].apply(api10_for_texas_rrc) if "api" in out.columns else ""

    if location_df is not None and not location_df.empty:
        loc = location_df.dropna(subset=["latitude", "longitude"]).copy()
        if "api" not in loc.columns:
            loc["api"] = ""

        loc["api_match_rrc"] = loc["api"].apply(api10_for_texas_rrc)
        if "api10" in loc.columns:
            loc["api_match_rrc"] = loc["api_match_rrc"].where(
                loc["api_match_rrc"].astype(str).str.len() > 0,
                loc["api10"].apply(api10_for_texas_rrc),
            )
        loc["api_match_generic"] = loc["api"].apply(normalize_api_for_match)

        loc_rrc = loc[loc["api_match_rrc"].astype(str).str.len() > 0].drop_duplicates("api_match_rrc", keep="first")
        if not loc_rrc.empty:
            merge_cols = [c for c in [
                "api_match_rrc", "latitude", "longitude", "location_source", "rrc_fips", "rrc_api8",
                "rrc_reliability", "rrc_symnum", "rrc_wellid", "rrc_surface_id"
            ] if c in loc_rrc.columns]
            out = out.merge(
                loc_rrc[merge_cols].rename(columns={"latitude": "rrc_latitude", "longitude": "rrc_longitude"}),
                on="api_match_rrc",
                how="left",
            )
            out["latitude"] = out["latitude"].where(out["latitude"].notna(), out["rrc_latitude"])
            out["longitude"] = out["longitude"].where(out["longitude"].notna(), out["rrc_longitude"])
            if "location_source" not in out.columns:
                out["location_source"] = ""
            source_col = "location_source" if "location_source" in loc_rrc.columns else None
            if source_col:
                src_map = loc_rrc.set_index("api_match_rrc")[source_col]
                out["rrc_location_source"] = out["api_match_rrc"].map(src_map)
                out["location_source"] = np.where(out["rrc_latitude"].notna(), out["rrc_location_source"].fillna("Texas RRC embedded API cache"), out["location_source"])
                out = out.drop(columns=["rrc_location_source"], errors="ignore")
            else:
                out["location_source"] = np.where(out["rrc_latitude"].notna(), "Texas RRC embedded API cache", out["location_source"])
            out["location_source"] = out["location_source"].replace("", "production data")
            out = out.drop(columns=["rrc_latitude", "rrc_longitude"], errors="ignore")

        loc_generic = loc[loc["api_match_generic"].astype(str).str.len() > 0].drop_duplicates("api_match_generic", keep="first")
        if not loc_generic.empty:
            merge_cols = [c for c in ["api_match_generic", "latitude", "longitude", "location_source"] if c in loc_generic.columns]
            out = out.merge(
                loc_generic[merge_cols].rename(
                    columns={
                        "latitude": "uploaded_latitude",
                        "longitude": "uploaded_longitude",
                        "location_source": "uploaded_location_source",
                    }
                ),
                on="api_match_generic",
                how="left",
            )
            out["latitude"] = out["latitude"].where(out["latitude"].notna(), out["uploaded_latitude"])
            out["longitude"] = out["longitude"].where(out["longitude"].notna(), out["uploaded_longitude"])
            if "location_source" not in out.columns:
                out["location_source"] = ""
            out["location_source"] = np.where(out["uploaded_latitude"].notna(), out["uploaded_location_source"], out["location_source"])
            out["location_source"] = out["location_source"].replace("", "production data")
            out = out.drop(columns=["uploaded_latitude", "uploaded_longitude", "uploaded_location_source"], errors="ignore")
    else:
        out["location_source"] = "production data"

    out = clean_coordinate_frame(out)
    if "api" in out.columns and "api_state_guess" not in out.columns:
        out["api_state_guess"] = out["api"].apply(api_state_guess)
    out = out.drop(columns=["api_match_generic", "api_match_rrc"], errors="ignore")
    return out


def location_available_df(wt: pd.DataFrame) -> pd.DataFrame:
    if wt is None or wt.empty:
        return pd.DataFrame()
    out = clean_coordinate_frame(wt)
    return out[out["coordinate_valid"]].copy()


def apply_location_filters(df: pd.DataFrame, op_filter: str = "", basin_filter: str = "", well_filter: str = "", stage_filter=None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    view = df.copy()
    stage_filter = stage_filter or []

    if op_filter and "operator" in view.columns:
        view = view[view["operator"].astype(str).str.contains(op_filter, case=False, na=False)]
    if basin_filter and "basin" in view.columns:
        view = view[view["basin"].astype(str).str.contains(basin_filter, case=False, na=False)]
    if well_filter:
        mask = pd.Series(False, index=view.index)
        for col in ["well_name", "api"]:
            if col in view.columns:
                mask = mask | view[col].astype(str).str.contains(well_filter, case=False, na=False)
        view = view[mask]
    if stage_filter and "current_stage" in view.columns:
        view = view[view["current_stage"].astype(str).isin(stage_filter)]

    return view


def well_map_label(row: pd.Series) -> str:
    well = str(row.get("well_name", "Well"))
    api = str(row.get("api", ""))
    op = str(row.get("operator", ""))
    basin = str(row.get("basin", ""))
    bopd = row.get("current_bopd", 0)
    try:
        bopd_txt = f"{float(bopd):,.0f} BOPD"
    except Exception:
        bopd_txt = "BOPD N/A"
    return f"{well} | {api} | {op} | {basin} | {bopd_txt}"


def marker_color_for_stage(stage) -> str:
    s = str(stage or "").lower()
    if "initial" in s:
        return "#1b9e77"
    if "upper" in s:
        return "#0066b3"
    if "core" in s:
        return "#f2a900"
    if "late" in s:
        return "#e76f51"
    if "end" in s:
        return "#9aa4b2"
    return "#d64545"


def popup_html_for_well(row: pd.Series) -> str:
    def val(col, default=""):
        x = row.get(col, default)
        if pd.isna(x):
            return default
        return x

    link = texas_drilling_search_url(val("api"), val("well_name"), val("operator"))
    return f"""
    <div style="font-family: Arial; min-width: 260px; max-width: 360px;">
        <h4 style="margin:0 0 6px 0; color:#002f6c;">{val('well_name', 'Well')}</h4>
        <b>API:</b> {val('api')}<br>
        <b>Operator:</b> {val('operator')}<br>
        <b>Basin:</b> {val('basin')}<br>
        <b>Stage:</b> {val('current_stage')}<br>
        <b>Current BOPD:</b> {float(val('current_bopd', 0) or 0):,.1f}<br>
        <b>Recommended lift:</b> {val('recommended_lift')}<br>
        <b>Equipment:</b> {val('equipment_product')}<br>
        <b>Next stage:</b> {val('next_stage')}<br>
        <b>Next transition:</b> {val('next_transition_date')}<br>
        <b>BOPD confidence:</b> {float(val('bbl_bopd_confidence', 0) or 0):.2%}<br>
        <b>Risk-adj. GM:</b> ${float(val('risk_adjusted_annual_gm', 0) or 0):,.0f}<br>
        <b>Lat/Lon:</b> {float(val('latitude', 0) or 0):.5f}, {float(val('longitude', 0) or 0):.5f}<br>
        <b>Contact:</b> {val('contact_name')} {val('email')} {val('phone')}<br>
        <a href="{link}" target="_blank">Open external drilling search</a>
    </div>
    """


def build_folium_well_map(df: pd.DataFrame, max_pins: int = 750, selected_label: str = ""):
    """Build a satellite Folium map for wells with coordinates."""
    if df.empty or folium is None:
        return None

    plot_df = location_available_df(df).copy()
    if plot_df.empty:
        return None

    plot_df["_map_label"] = plot_df.apply(well_map_label, axis=1)
    selected_row = pd.DataFrame()
    if selected_label:
        selected_row = plot_df[plot_df["_map_label"] == selected_label].head(1)

    if not selected_row.empty:
        rest = plot_df[plot_df["_map_label"] != selected_label].head(max(int(max_pins) - 1, 0))
        plot_df = pd.concat([selected_row, rest], ignore_index=True)
        center = [float(selected_row.iloc[0]["latitude"]), float(selected_row.iloc[0]["longitude"])]
        zoom = 13
    else:
        plot_df = plot_df.head(int(max_pins))
        center = [float(plot_df["latitude"].median()), float(plot_df["longitude"].median())]
        zoom = 8

    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Street Map", overlay=False, control=True, show=False).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite",
        overlay=False,
        control=True,
        show=True,
    ).add_to(m)

    for _, row in plot_df.iterrows():
        is_selected = selected_label and row.get("_map_label") == selected_label
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=10 if is_selected else 5,
            weight=4 if is_selected else 2,
            color="#ffcc00" if is_selected else marker_color_for_stage(row.get("current_stage")),
            fill=True,
            fill_color="#ffcc00" if is_selected else marker_color_for_stage(row.get("current_stage")),
            fill_opacity=0.95 if is_selected else 0.84,
            popup=folium.Popup(popup_html_for_well(row), max_width=420),
            tooltip=f"{row.get('well_name', '')} | {row.get('operator', '')} | {float(row.get('current_bopd', 0) or 0):,.0f} BOPD",
        ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


def api10_for_texas_rrc(value) -> str:
    """Return Texas 10-digit API form used for joining to RRC map layers.

    RRC surface well files store API as an 8-digit county+well id. The production
    file normally has 10 digits with state code 42 + county + well id.
    """
    digits = normalize_api_for_match(value)
    if len(digits) >= 10 and digits[:2] == "42":
        return digits[:10]
    if len(digits) == 8:
        return "42" + digits
    return ""


def texas_api10_set_from_df(df: pd.DataFrame) -> set[str]:
    if df is None or df.empty or "api" not in df.columns:
        return set()
    out = set()
    for value in df["api"].dropna().astype(str):
        api10 = api10_for_texas_rrc(value)
        if api10:
            out.add(api10)
    return out


def texas_fips_from_api10_set(api10s: set[str]) -> set[str]:
    return {str(api10)[2:5] for api10 in api10s if len(str(api10)) >= 10 and str(api10).startswith("42")}


def read_rrc_surface_points_from_zip(uploaded_file, needed_api10s: set[str]) -> tuple[pd.DataFrame, dict]:
    """Read Texas RRC Well Layers zip and return API->lat/lon matches.

    Supports either:
    1) The full county-bundle zip containing many county zips named well001.zip, etc.
    2) One county well zip containing well<FIPS>s.shp/.shx/.dbf directly.

    To keep Streamlit fast, this only opens county zips needed by the Texas API numbers in the model.
    """
    stats = {
        "status": "not_started",
        "needed_texas_apis": len(needed_api10s or []),
        "needed_counties": 0,
        "county_zips_scanned": 0,
        "surface_records_checked": 0,
        "matched_locations": 0,
        "missing_county_zips": [],
        "message": "",
    }

    if shapefile is None:
        stats["status"] = "error"
        stats["message"] = "pyshp/shapefile package is not installed. Add pyshp to requirements.txt."
        return pd.DataFrame(), stats

    if uploaded_file is None:
        stats["status"] = "error"
        stats["message"] = "No RRC zip uploaded."
        return pd.DataFrame(), stats

    needed_api10s = set(needed_api10s or [])
    if not needed_api10s:
        stats["status"] = "error"
        stats["message"] = "No Texas API numbers were found in the current Well Tracker. Build the model first or check API format."
        return pd.DataFrame(), stats

    needed_fips = texas_fips_from_api10_set(needed_api10s)
    stats["needed_counties"] = len(needed_fips)

    raw = uploaded_file.getvalue()
    rows = []

    def parse_county_zip(county_zip_bytes: bytes, fips_hint: str = ""):
        local_rows = []
        with zipfile.ZipFile(io.BytesIO(county_zip_bytes)) as county_zip:
            names = county_zip.namelist()
            lower_to_name = {Path(n).name.lower(): n for n in names}
            fips_candidates = []
            if fips_hint:
                fips_candidates.append(fips_hint)
            for nm in lower_to_name:
                m = re.match(r"well(\d{3})s\.(shp|dbf|shx)$", nm)
                if m and m.group(1) not in fips_candidates:
                    fips_candidates.append(m.group(1))

            for fips in fips_candidates:
                prefix = f"well{fips}s"
                shp_name = lower_to_name.get(prefix + ".shp")
                shx_name = lower_to_name.get(prefix + ".shx")
                dbf_name = lower_to_name.get(prefix + ".dbf")
                if not (shp_name and shx_name and dbf_name):
                    continue

                reader = shapefile.Reader(
                    shp=io.BytesIO(county_zip.read(shp_name)),
                    shx=io.BytesIO(county_zip.read(shx_name)),
                    dbf=io.BytesIO(county_zip.read(dbf_name)),
                    encoding="latin1",
                )
                fields = [field[0] for field in reader.fields[1:]]
                idx = {name.upper(): i for i, name in enumerate(fields)}

                for sr in reader.iterShapeRecords():
                    stats["surface_records_checked"] += 1
                    rec = sr.record
                    api8 = str(rec[idx["API"]]).strip() if "API" in idx else ""
                    api10 = "42" + api8 if len(api8) == 8 else api10_for_texas_rrc(api8)
                    if api10 not in needed_api10s:
                        continue

                    lat = rec[idx["LAT83"]] if "LAT83" in idx else None
                    lon = rec[idx["LONG83"]] if "LONG83" in idx else None

                    if (lat is None or lon is None or pd.isna(lat) or pd.isna(lon)) and "LAT27" in idx and "LONG27" in idx:
                        lat = rec[idx["LAT27"]]
                        lon = rec[idx["LONG27"]]
                    if (lat is None or lon is None or pd.isna(lat) or pd.isna(lon)) and sr.shape.points:
                        lon, lat = sr.shape.points[0][0], sr.shape.points[0][1]

                    local_rows.append(
                        {
                            "api": api10,
                            "api10": api10,
                            "well_name": "",
                            "operator": "",
                            "latitude": pd.to_numeric(lat, errors="coerce"),
                            "longitude": pd.to_numeric(lon, errors="coerce"),
                            "location_source": "Texas RRC Well Layers by County",
                            "rrc_fips": fips,
                            "rrc_api8": api8,
                            "rrc_reliability": str(rec[idx["RELIAB"]]).strip() if "RELIAB" in idx else "",
                            "rrc_symnum": rec[idx["SYMNUM"]] if "SYMNUM" in idx else "",
                            "rrc_wellid": str(rec[idx["WELLID"]]).strip() if "WELLID" in idx else "",
                            "rrc_surface_id": rec[idx["SURFACE_ID"]] if "SURFACE_ID" in idx else "",
                        }
                    )
        return local_rows

    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as outer_zip:
            outer_names = outer_zip.namelist()
            lower_names = {Path(n).name.lower(): n for n in outer_names}

            county_zip_names = {
                m.group(1): lower_names[nm]
                for nm in lower_names
                for m in [re.match(r"well(\d{3})\.zip$", nm)]
                if m
            }

            if county_zip_names:
                for fips in sorted(needed_fips):
                    inner_name = county_zip_names.get(fips)
                    if not inner_name:
                        stats["missing_county_zips"].append(fips)
                        continue
                    stats["county_zips_scanned"] += 1
                    rows.extend(parse_county_zip(outer_zip.read(inner_name), fips))
            else:
                stats["county_zips_scanned"] = 1
                rows.extend(parse_county_zip(raw, ""))

        loc = pd.DataFrame(rows)
        if not loc.empty:
            loc = clean_coordinate_frame(loc)
            loc = loc[loc["coordinate_valid"]].copy()
            loc["api_match"] = loc["api10"].astype(str)
            loc = loc.drop_duplicates("api_match", keep="first").reset_index(drop=True)

        stats["matched_locations"] = len(loc)
        stats["status"] = "ok"
        stats["message"] = f"Matched {len(loc):,} Texas RRC locations from {stats['county_zips_scanned']:,} county zip(s)."
        return loc, stats

    except Exception as exc:
        stats["status"] = "error"
        stats["message"] = f"Could not read RRC well layer zip: {exc}. Make sure this is the RRC Well Layers ZIP or the full RRC county-bundle ZIP containing well###.zip files."
        return pd.DataFrame(), stats


def combine_location_sources(*frames: pd.DataFrame) -> pd.DataFrame:
    valid = [df for df in frames if isinstance(df, pd.DataFrame) and not df.empty]
    if not valid:
        return pd.DataFrame()
    out = pd.concat(valid, ignore_index=True, sort=False)
    if "api" in out.columns:
        out["api_match"] = out["api"].apply(api10_for_texas_rrc)
        out["api_match"] = out["api_match"].where(out["api_match"].astype(str).str.len() > 0, out["api"].apply(normalize_api_for_match))
        out = out.drop_duplicates("api_match", keep="first")
        out = out.drop(columns=["api_match"], errors="ignore")
    return out.reset_index(drop=True)



@st.cache_data(show_spinner=False)
def load_embedded_rrc_location_cache() -> pd.DataFrame:
    for name in ["rrc_api_location_cache.csv.gz", "rrc_api_location_cache.csv"]:
        path = Path(__file__).parent / "assets" / name
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception:
                return pd.DataFrame()
    return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def lookup_public_api_locations(api_values_tuple: tuple[str, ...], max_apis: int = 6000) -> pd.DataFrame:
    """Look up missing well coordinates from public state GIS APIs.

    Current automatic online sources:
    - New Mexico OCD Active Oil and Gas Wells layer, API field `id`
    - North Dakota DMR/NDIC Wells FeatureServer layer, API field `api_no`

    Texas is handled separately by the embedded RRC cache packaged with the app.
    """
    api_values = [str(a).strip() for a in api_values_tuple if str(a).strip()]
    if not api_values:
        return pd.DataFrame()
    api_values = list(dict.fromkeys(api_values))[:int(max_apis)]

    def state_prefix(api):
        d = normalize_api_for_match(api)
        return d[:2] if len(d) >= 2 else ""

    def variants(api):
        raw = str(api or "").strip()
        d = normalize_api_for_match(raw)
        vals = []
        if raw:
            vals.append(raw)
        if len(d) >= 10:
            vals.append(f"{d[:2]}-{d[2:5]}-{d[5:10]}")
            vals.append(d[:10])
        if len(d) >= 12:
            vals.append(f"{d[:2]}-{d[2:5]}-{d[5:10]}-{d[10:]}")
            vals.append(d)
        return list(dict.fromkeys([v for v in vals if v]))

    def sql_quote(value):
        return "'" + str(value).replace("'", "''") + "'"

    def chunked(seq, n):
        for i in range(0, len(seq), n):
            yield seq[i:i+n]

    def webmercator_to_lonlat(x, y):
        try:
            x = float(x); y = float(y)
            if abs(x) <= 180 and abs(y) <= 90:
                return x, y
            lon = (x / 20037508.34) * 180.0
            lat = (y / 20037508.34) * 180.0
            lat = 180.0 / np.pi * (2 * np.arctan(np.exp(lat * np.pi / 180.0)) - np.pi / 2.0)
            return lon, lat
        except Exception:
            return np.nan, np.nan

    def request_arcgis(service_url, apis, api_field, source_name, out_fields):
        rows = []
        if not apis:
            return rows

        # Query by variants, but keep chunks short so ArcGIS where clauses do not get too long.
        all_variants = []
        for api in apis:
            all_variants.extend(variants(api))
        all_variants = list(dict.fromkeys(all_variants))

        for batch in chunked(all_variants, 35):
            where = f"{api_field} IN ({','.join(sql_quote(v) for v in batch)})"
            params = {
                "where": where,
                "outFields": out_fields,
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "json",
            }
            try:
                resp = requests.get(service_url, params=params, timeout=25)
                if resp.status_code != 200:
                    continue
                payload = resp.json()
                for feat in payload.get("features", []):
                    attrs = feat.get("attributes", {}) or {}
                    geom = feat.get("geometry", {}) or {}
                    api_raw = attrs.get(api_field) or attrs.get(api_field.upper()) or attrs.get(api_field.lower()) or ""
                    lat = attrs.get("latitude") or attrs.get("LATITUDE") or attrs.get("lat") or attrs.get("LAT")
                    lon = attrs.get("longitude") or attrs.get("LONGITUDE") or attrs.get("lon") or attrs.get("LON") or attrs.get("long") or attrs.get("LONG")
                    if lat is None or lon is None:
                        lon, lat = webmercator_to_lonlat(geom.get("x"), geom.get("y"))
                    rows.append({
                        "api": str(api_raw).strip(),
                        "well_name": attrs.get("name") or attrs.get("well_name") or attrs.get("WELL_NAME") or "",
                        "operator": attrs.get("ogrid_name") or attrs.get("operator") or attrs.get("OPERATOR") or "",
                        "county": attrs.get("county") or attrs.get("COUNTY") or "",
                        "latitude": lat,
                        "longitude": lon,
                        "location_source": source_name,
                    })
            except Exception:
                continue
        return rows

    nm_apis = [a for a in api_values if state_prefix(a) == "30"]
    nd_apis = [a for a in api_values if state_prefix(a) == "33"]

    rows = []
    rows.extend(request_arcgis(
        "https://nhnm-gisweb.unm.edu/arcgis/rest/services/NMEDB/ActiveOilandGasWells/MapServer/3/query",
        nm_apis,
        "id",
        "New Mexico OCD public GIS API",
        "id,name,latitude,longitude,ogrid_name,status,county",
    ))
    rows.extend(request_arcgis(
        "https://gis.dmr.nd.gov/dmrpublicservices/rest/services/OilGasPublicMapDataVectorTiles/Wells/FeatureServer/0/query",
        nd_apis,
        "api_no",
        "North Dakota DMR/NDIC public GIS API",
        "api_no,well_name,operator,status",
    ))

    loc = pd.DataFrame(rows)
    if loc.empty:
        return loc
    loc["api_match_generic"] = loc["api"].apply(normalize_api_for_match)
    loc = loc[loc["api_match_generic"].astype(str).str.len() > 0].copy()
    loc = clean_coordinate_frame(loc)
    loc = loc[loc["coordinate_valid"]].copy()
    return loc.drop_duplicates("api_match_generic", keep="first").reset_index(drop=True)





def build_model():
    if not raw_upload_available():
        st.warning("Upload production data first.")
        return

    t0 = time.perf_counter()
    progress = st.progress(0, text="Starting model build...")
    status = st.empty()
    s = st.session_state.settings

    try:
        progress.progress(10, text="Loading mapped columns only...")
        source_df = load_model_input_dataframe()
        if source_df is None or source_df.empty:
            st.warning("Could not load mapped production data. Check the upload and column mapping.")
            progress.empty(); status.empty()
            return

        progress.progress(25, text="Standardizing production data...")
        df_std = standardize_production_data(source_df, st.session_state.column_map, s["analysis_date"], float(s["days_per_month"]))

        progress.progress(45, text="Estimating current BOPD and basin assumptions...")
        tracker = build_well_tracker(df_std, st.session_state.basin_reference, s)

        progress.progress(60, text="Calculating BOPD confidence...")
        tracker = compute_bbl_bopd_confidence(tracker, st.session_state.confidence_weights, s)

        progress.progress(75, text="Forecasting lift transitions...")
        tracker = apply_forecast_and_transitions(tracker, s, st.session_state.stage_thresholds, st.session_state.lift_rules)

        progress.progress(88, text="Applying economics and contacts...")
        tracker = apply_economics(tracker, st.session_state.product_economics, s, st.session_state.contacts)

        sort_cols = [c for c in ["current_stage_order", "current_bopd"] if c in tracker.columns]
        if sort_cols:
            tracker = tracker.sort_values(sort_cols, ascending=[True, False][:len(sort_cols)]).reset_index(drop=True)

        progress.progress(96, text="Building alerts and operator TAM...")
        tracker = optimize_df(tracker)
        st.session_state.well_tracker = tracker
        st.session_state.alerts = optimize_df(build_alerts(tracker, st.session_state.contacts))
        st.session_state.operator_tam = optimize_df(build_operator_tam(tracker))
        st.session_state.last_build_seconds = round(time.perf_counter() - t0, 2)

        if not st.session_state.keep_raw_after_build:
            st.session_state.raw_df = None

        del source_df, df_std, tracker
        gc.collect()
        progress.progress(100, text=f"Model built in {st.session_state.last_build_seconds:.1f} sec")
        status.success(f"Model built: {len(st.session_state.well_tracker):,} wells and {len(st.session_state.alerts):,} alerts in {st.session_state.last_build_seconds:.1f} sec.")
    except Exception as exc:
        progress.empty()
        status.error(f"Build failed: {exc}")
        raise



def metric_row():
    wt, alerts, tam = st.session_state.well_tracker, st.session_state.alerts, st.session_state.operator_tam
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Wells modeled", f"{len(wt):,}" if not wt.empty else "0")
    c2.metric("Alert wells", f"{len(alerts):,}" if not alerts.empty else "0")
    c3.metric("Risk-adj. TAM", f"${tam['risk_adjusted_annual_gm'].sum():,.0f}" if not tam.empty else "$0")
    c4.metric("Avg BOPD confidence", f"{wt['bbl_bopd_confidence'].mean():.2%}" if not wt.empty and "bbl_bopd_confidence" in wt else "0.0%")
    c5.metric("Avg BOPD variance", f"{wt['bbl_bopd_variance'].mean():.2%}" if not wt.empty and "bbl_bopd_variance" in wt else "0.0%")


def filtered_table(df, label, default_page=1, default_size=250, height=560):
    if df.empty:
        st.info(f"No {label} to display.")
        return
    hidden_cols = ["alert_timing_reason", "alert_sort_days", "stage_adjustment_note", "sales_stage_adjusted", "rolled_forward_stages"]
    df = df.drop(columns=[c for c in hidden_cols if c in df.columns], errors="ignore")
    with st.expander(f"Filter {label}", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        op = c1.text_input("Operator", key=f"{label}_op")
        basin = c2.text_input("Basin", key=f"{label}_basin")
        well = c3.text_input("Well/API", key=f"{label}_well")
        stage = c4.multiselect("Stage", sorted(df["current_stage"].dropna().astype(str).unique()) if "current_stage" in df else [], key=f"{label}_stage")
    view = df
    if op and "operator" in view:
        view = view[view["operator"].astype(str).str.contains(op, case=False, na=False)]
    if basin and "basin" in view:
        view = view[view["basin"].astype(str).str.contains(basin, case=False, na=False)]
    if well:
        mask = pd.Series(False, index=view.index)
        for col in ["well_name", "api"]:
            if col in view:
                mask = mask | view[col].astype(str).str.contains(well, case=False, na=False)
        view = view[mask]
    if stage and "current_stage" in view:
        view = view[view["current_stage"].astype(str).isin(stage)]

    page_size = st.selectbox(f"{label} rows per page", [50, 100, 250, 500, 1000], index=[50, 100, 250, 500, 1000].index(default_size) if default_size in [50,100,250,500,1000] else 2, key=f"{label}_pagesize")
    max_page = max(int(np.ceil(len(view) / page_size)), 1)
    page = st.number_input(f"{label} page", min_value=1, max_value=max_page, value=min(default_page, max_page), step=1, key=f"{label}_page")
    start = (page - 1) * page_size
    sort_note = " Default sort is current life stage first, then current BOPD highest to lowest." if label == "Well Tracker" else ""
    st.caption(f"Showing rows {start+1:,}-{min(start+page_size, len(view)):,} of {len(view):,} filtered rows. The model/export still contains all rows.{sort_note}")
    st.dataframe(format_percent_columns_for_display(view.iloc[start:start+page_size]), use_container_width=True, height=height)
    st.download_button(f"Download filtered {label} CSV", view.to_csv(index=False).encode("utf-8"), f"{label.lower().replace(' ','_')}_filtered.csv", "text/csv")


def build_lift_transition_points(forecast: pd.DataFrame) -> pd.DataFrame:
    """Return one row every time the forecasted lift method changes."""
    if forecast.empty or "lift_method" not in forecast.columns:
        return pd.DataFrame(columns=["month", "date", "lift_method", "equipment_product"])

    changes = forecast["lift_method"].astype(str).ne(forecast["lift_method"].astype(str).shift())
    points = forecast.loc[changes, ["month", "date", "forecast_bopd", "lift_method", "equipment_product"]].copy()
    points = points[points["month"] > 0]
    return points


def chart_or_data_toggle(label: str, fig: go.Figure, df: pd.DataFrame, key: str, columns=None, height: int = 360):
    mode_col, download_col = st.columns([4, 1])
    with mode_col:
        mode = st.radio(
            f"{label}: view",
            ["Chart", "Data"],
            horizontal=True,
            key=f"{key}_mode",
            label_visibility="collapsed",
        )
    show_df = df[[c for c in columns if c in df.columns]].copy() if columns else df.copy()
    with download_col:
        export_table_button(show_df, f"{key}.csv", f"{key}_download", "Download CSV")
    if mode == "Chart":
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.dataframe(format_percent_columns_for_display(show_df.head(300)), use_container_width=True, height=height)
        st.caption("Showing first 300 rows to keep the page fast.")


def plot_single_well(row, method, di, b, terminal, months):
    s = dict(st.session_state.settings)
    s["_lift_rules_for_single_well"] = st.session_state.lift_rules
    forecast = forecast_for_single_well(row, s, method=method, di=di, b=b, terminal=terminal, forecast_months=months)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_bopd"], mode="lines", name="Oil forecast BOPD"))
    for _, thr in st.session_state.stage_thresholds[st.session_state.stage_thresholds["transition_bopd"] > 0].iterrows():
        fig.add_hline(y=float(thr["transition_bopd"]), line_dash="dash", annotation_text=f'{thr["transition_bopd"]:,.0f} BOPD')
    fig.update_layout(title="Oil Production Rate Forecast", xaxis_title="Date", yaxis_title="BOPD", height=430, legend_orientation="h")
    chart_or_data_toggle("Oil production forecast", fig, forecast, "oil_forecast_data", ["month", "date", "forecast_bopd", "lift_method", "equipment_product"])

    fluid_fig = go.Figure()
    fluid_fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_bopd"], mode="lines", name="Oil BOPD"))
    fluid_fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_gas_mcfd"], mode="lines", name="Gas MCFD"))
    fluid_fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_water_bwpd"], mode="lines", name="Water BWPD"))
    fluid_fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_liquid_blpd"], mode="lines", name="Liquid BLPD"))
    fluid_fig.update_layout(title="Oil / Gas / Water / Liquid Profile", xaxis_title="Date", yaxis_title="Rate", height=360, legend_orientation="h")
    chart_or_data_toggle("Oil/gas/water/liquid profile", fluid_fig, forecast, "fluid_profile_data", ["month", "date", "forecast_bopd", "forecast_gas_mcfd", "forecast_water_bwpd", "forecast_liquid_blpd"])

    cfig = go.Figure()
    cfig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_cum_oil_bbl"], mode="lines", name="Cumulative oil BBL"))
    cfig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_cum_gas_mcf"], mode="lines", name="Cumulative gas MCF"))
    cfig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_cum_water_bbl"], mode="lines", name="Cumulative water BBL"))
    cfig.update_layout(title="Cumulative Production Forecast", xaxis_title="Date", yaxis_title="Cumulative volume", height=330, legend_orientation="h")
    chart_or_data_toggle("Cumulative production forecast", cfig, forecast, "cum_forecast_data", ["month", "date", "forecast_cum_oil_bbl", "forecast_cum_gas_mcf", "forecast_cum_water_bbl"])

    efig = go.Figure()
    efig.add_trace(go.Scatter(x=forecast["date"], y=forecast["oil_revenue_per_day"], mode="lines", name="Oil revenue/day"))
    efig.add_trace(go.Scatter(x=forecast["date"], y=forecast["gas_revenue_per_day"], mode="lines", name="Gas revenue/day"))
    efig.add_trace(go.Scatter(x=forecast["date"], y=forecast["operating_cost_per_day"], mode="lines", name="Operating cost/day"))
    efig.add_trace(go.Scatter(x=forecast["date"], y=forecast["net_revenue_per_day"], mode="lines", name="Net production revenue/day"))
    efig.update_layout(title="Production Revenue / Cost Forecast", xaxis_title="Date", yaxis_title="$/day", height=330, legend_orientation="h")
    chart_or_data_toggle("Production revenue/cost forecast", efig, forecast, "econ_forecast_data", ["month", "date", "oil_revenue_per_day", "gas_revenue_per_day", "operating_cost_per_day", "net_revenue_per_day"])

    gfig = go.Figure()
    gfig.add_trace(go.Scatter(x=forecast["date"], y=forecast["forecast_glr_scf_bbl"], mode="lines", name="GLR profile"))
    gfig.update_layout(title="GLR Profile", xaxis_title="Date", yaxis_title="scf/bbl", height=300, legend_orientation="h")
    chart_or_data_toggle("GLR profile", gfig, forecast, "glr_profile_data", ["month", "date", "forecast_glr_scf_bbl"])

    return forecast



def scenario_definitions(reference_settings: dict) -> dict:
    oil = float(reference_settings.get("oil_price", 85.0))
    gas = float(reference_settings.get("gas_price", 2.50))
    op_cost = float(reference_settings.get("operating_cost_per_bbl", 6.0))
    req_margin = float(reference_settings.get("required_margin_per_bbl", 20.0))
    conf_cap = float(reference_settings.get("confidence_cap", 0.95))
    variance_scale = float(reference_settings.get("variance_scale", 0.90))
    return {
        "Base": {
            "description": "Uses the current live/manual assumptions without stress adjustment.",
            "oil_price": oil,
            "gas_price": gas,
            "operating_cost_per_bbl": op_cost,
            "required_margin_per_bbl": req_margin,
            "confidence_cap": conf_cap,
            "variance_scale": variance_scale,
            "explanation": "Best estimate case. Oil and gas prices flow directly into production economics and lift-rule margin checks.",
        },
        "Conservative": {
            "description": "Stress case: lower commodity prices, higher operating cost, tighter margin requirements, and slightly lower confidence ceiling.",
            "oil_price": round(oil * 0.85, 2),
            "gas_price": round(gas * 0.80, 2),
            "operating_cost_per_bbl": round(op_cost * 1.10, 2),
            "required_margin_per_bbl": round(req_margin + 5.0, 2),
            "confidence_cap": min(conf_cap, 0.85),
            "variance_scale": min(0.98, variance_scale + 0.10),
            "explanation": "Fewer wells should pass margin screens. Risk-adjusted TAM will usually fall because oil/gas revenue is lower and cost/margin hurdles are higher.",
        },
        "Aggressive": {
            "description": "Upside case: stronger commodity prices, slightly lower operating cost, lower margin hurdle, and a higher confidence ceiling.",
            "oil_price": round(oil * 1.15, 2),
            "gas_price": round(gas * 1.20, 2),
            "operating_cost_per_bbl": round(op_cost * 0.95, 2),
            "required_margin_per_bbl": max(0.0, round(req_margin - 3.0, 2)),
            "confidence_cap": min(0.97, conf_cap + 0.02),
            "variance_scale": max(0.50, variance_scale - 0.05),
            "explanation": "More wells may pass margin screens. Risk-adjusted TAM will usually increase because oil/gas revenue is higher and economic hurdles are lower.",
        },
    }


def build_scenario_table(reference_settings: dict) -> pd.DataFrame:
    cases = scenario_definitions(reference_settings)
    return pd.DataFrame([
        {
            "case": name,
            "definition": cfg["description"],
            "oil_price": cfg["oil_price"],
            "gas_price": cfg["gas_price"],
            "operating_cost_per_bbl": cfg["operating_cost_per_bbl"],
            "required_margin_per_bbl": cfg["required_margin_per_bbl"],
            "confidence_cap": cfg["confidence_cap"],
            "variance_scale": cfg["variance_scale"],
            "price_effect": cfg["explanation"],
        }
        for name, cfg in cases.items()
    ])


def build_data_quality_report(wt: pd.DataFrame, alerts: pd.DataFrame) -> pd.DataFrame:
    if wt is None or wt.empty:
        return pd.DataFrame([
            {"check": "Production file prepared", "count": 1 if raw_upload_available() else 0, "percent": np.nan, "meaning": "Header has been loaded; build the model for well-level quality."},
            {"check": "Raw rows estimated", "count": st.session_state.get("raw_file_rows_est") or 0, "percent": np.nan, "meaning": "Approximate CSV row count from upload bytes."},
        ])
    n = max(len(wt), 1)
    def cnt(mask):
        return int(pd.Series(mask, index=wt.index).fillna(False).sum())
    oil_cols = [c for c in ["f3_oil", "f6_oil", "f9_oil", "f12_oil", "f36_oil"] if c in wt.columns]
    water_cols = [c for c in ["f3_water", "f6_water", "f9_water", "f12_water", "f36_water"] if c in wt.columns]
    api = wt.get("api", pd.Series("", index=wt.index)).astype(str)
    texas_api = api.str.replace(r"\D", "", regex=True).str.startswith("42")
    rows = [
        ("Modeled wells", len(wt), "Total wells flowing through the model."),
        ("Missing API", cnt(api.str.strip().isin(["", "nan", "None"])), "API is needed for reliable matching, map joins, and deduping."),
        ("Duplicate API", int(api[api.str.len() > 0].duplicated().sum()), "Duplicates may double count TAM or multiple records for one well."),
        ("Missing operator", cnt(wt.get("operator", pd.Series("", index=wt.index)).astype(str).str.strip().isin(["", "nan", "None"])), "Operator drives account view, contacts, and sales export."),
        ("Missing basin", cnt(wt.get("basin", pd.Series("", index=wt.index)).astype(str).str.strip().isin(["", "nan", "None"])), "Basin drives decline defaults and tail-fit grouping."),
        ("Current BOPD missing/zero", cnt(pd.to_numeric(wt.get("current_bopd", 0), errors="coerce").fillna(0) <= 0), "These wells have weak or unusable lift timing."),
        ("Usable oil history", cnt(wt[oil_cols].sum(axis=1) > 0) if oil_cols else 0, "At least one F3/F6/F9/F12/F36 oil period is populated."),
        ("Missing water production data", cnt(~wt.get("water_data_available", pd.Series(False, index=wt.index)).fillna(False)), "If water is missing, DCA uses the editable missing-water-cut assumption so liquid does not always equal oil."),
        ("Backtest eligible wells", cnt((pd.to_numeric(wt.get("f3_oil", 0), errors="coerce").fillna(0) > 0) & (pd.to_numeric(wt.get("f12_oil", 0), errors="coerce").fillna(0) > 0)), "Wells with enough history to compare early forecast vs later actual rate."),
        ("Texas APIs detected", cnt(texas_api), "These can be matched to Texas RRC Well Layers by API."),
        ("Texas RRC location matches", len(st.session_state.get("rrc_location_data", pd.DataFrame())), "API-to-lat/long matches currently loaded from RRC shapefiles."),
        ("Actionable alerts", len(alerts) if isinstance(alerts, pd.DataFrame) else 0, "Alerts after stale outreach windows are rolled forward/filtered."),
    ]
    return pd.DataFrame([{"check": a, "count": b, "percent": (b / n if a != "Modeled wells" else 1.0), "meaning": c} for a, b, c in rows])


def build_backtest_report(wt: pd.DataFrame, settings: dict, min_actual_bopd: float | None = None, cap_error: float | None = None) -> pd.DataFrame:
    """Well-level backtest.

    This intentionally does NOT create one big total/average headline error. A single
    total percent can look misleading because low-rate wells can produce huge percentage
    errors even when the BOPD miss is small. Instead, every well gets its own error,
    error band, and diagnosis.
    """
    required = ["f3_oil", "f9_oil", "f12_oil"]
    dpm = float(settings.get("days_per_month", 30.44))
    method = settings.get("forecast_method", "Modified Arps")
    terminal = float(settings.get("terminal_annual_decline", 0.10))
    min_actual_bopd = float(min_actual_bopd if min_actual_bopd is not None else settings.get("backtest_min_actual_bopd", 50.0))

    if wt is None or wt.empty or not all(c in wt.columns for c in required):
        return pd.DataFrame()

    sample = wt.copy()
    f3 = pd.to_numeric(sample["f3_oil"], errors="coerce").fillna(0)
    f6 = pd.to_numeric(sample.get("f6_oil", 0), errors="coerce").fillna(0)
    f9 = pd.to_numeric(sample["f9_oil"], errors="coerce").fillna(0)
    f12 = pd.to_numeric(sample["f12_oil"], errors="coerce").fillna(0)

    # Actual later rate = oil produced between months 9 and 12 divided by days.
    actual_q12_trailing = (f12 - f9) / (3 * dpm)

    # Require monotonically increasing cumulative oil and a meaningful later actual rate.
    eligible = (f3 > 0) & (f6.ge(f3)) & (f9.ge(f6)) & (f12.gt(f9)) & actual_q12_trailing.ge(min_actual_bopd)
    sample = sample[eligible].copy()
    if sample.empty:
        return pd.DataFrame()

    f3_s = pd.to_numeric(sample["f3_oil"], errors="coerce").fillna(0)
    f6_s = pd.to_numeric(sample.get("f6_oil", 0), errors="coerce").fillna(0)
    f9_s = pd.to_numeric(sample["f9_oil"], errors="coerce").fillna(0)
    f12_s = pd.to_numeric(sample["f12_oil"], errors="coerce").fillna(0)

    q3_avg = f3_s / (3 * dpm)
    q3_to_q6_actual = (f6_s - f3_s) / (3 * dpm)
    actual_q12_trailing = (f12_s - f9_s) / (3 * dpm)

    pred_q12 = arps_rate(
        q3_avg,
        9,
        pd.to_numeric(sample.get("di_annual_used", settings.get("default_annual_decline", 0.65)), errors="coerce").fillna(settings.get("default_annual_decline", 0.65)),
        pd.to_numeric(sample.get("b_factor_used", settings.get("default_b_factor", 0.9)), errors="coerce").fillna(settings.get("default_b_factor", 0.9)),
        method,
        terminal,
    )

    error_bopd = pred_q12 - actual_q12_trailing
    abs_error_bopd = error_bopd.abs()
    pct_error = (abs_error_bopd / actual_q12_trailing.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    error_band = pd.cut(
        pct_error,
        bins=[-0.001, 0.25, 0.50, 1.00, np.inf],
        labels=["Good: ≤25%", "Usable: 25-50%", "Weak: 50-100%", "Poor: >100%"],
    ).astype(str)

    direction = np.select(
        [error_bopd.gt(0), error_bopd.lt(0)],
        ["Over-forecast", "Under-forecast"],
        default="On target",
    )

    diagnosis = np.select(
        [
            pct_error.le(0.25),
            error_bopd.gt(0) & q3_to_q6_actual.lt(q3_avg * 0.60),
            error_bopd.lt(0) & q3_to_q6_actual.gt(q3_avg * 0.85),
            actual_q12_trailing.lt(100),
            pct_error.gt(1.0),
        ],
        [
            "Good match",
            "Early decline steeper than model",
            "Well held up better than model",
            "Low later rate makes % error sensitive",
            "Large well-level miss; tune decline assumptions",
        ],
        default="Review",
    )

    out = pd.DataFrame({
        "operator": sample.get("operator", ""),
        "basin": sample.get("basin", ""),
        "well_name": sample.get("well_name", ""),
        "api": sample.get("api", ""),
        "q3_avg_bopd": q3_avg,
        "actual_q3_to_q6_bopd": q3_to_q6_actual,
        "predicted_month12_bopd_from_f3": pred_q12,
        "actual_month12_trailing_bopd": actual_q12_trailing,
        "error_bopd": error_bopd,
        "abs_error_bopd": abs_error_bopd,
        "well_level_abs_percent_error": pct_error,
        "error_band": error_band,
        "forecast_direction": direction,
        "diagnosis": diagnosis,
        "di_annual_used": sample.get("di_annual_used", np.nan),
        "b_factor_used": sample.get("b_factor_used", np.nan),
        "bbl_bopd_confidence": sample.get("bbl_bopd_confidence", np.nan),
        "current_stage": sample.get("current_stage", ""),
        "current_bopd": sample.get("current_bopd", np.nan),
    }).dropna(subset=["well_level_abs_percent_error"])

    # Put the most problematic wells first for tuning.
    return out.sort_values(["error_band", "abs_error_bopd"], ascending=[False, False])


def operator_view_tables(operator: str):
    wt = st.session_state.well_tracker
    alerts = st.session_state.alerts
    contacts = st.session_state.contacts
    key = operator_match_key(operator)
    op_wt = wt[wt["operator"].apply(operator_match_key) == key].copy() if not wt.empty and "operator" in wt.columns else pd.DataFrame()
    op_alerts = alerts[alerts["operator"].apply(operator_match_key) == key].copy() if not alerts.empty and "operator" in alerts.columns else pd.DataFrame()
    op_col = "operator" if "operator" in contacts.columns else ("company_name" if "company_name" in contacts.columns else None)
    op_contacts = contacts[contacts[op_col].apply(operator_match_key) == key].copy() if op_col and not contacts.empty else pd.DataFrame()
    def _sort(df):
        if df.empty:
            return df
        out = df.copy()
        if "current_stage" in out.columns and "current_bopd" in out.columns:
            out = out[~((out["current_stage"].astype(str) == "End-of-Life") & (pd.to_numeric(out["current_bopd"], errors="coerce").fillna(0) <= 3))].copy()
        out["_days"] = pd.to_numeric(out.get("days_to_transition", np.nan), errors="coerce").replace(0, np.nan).fillna(99999)
        out["_bopd"] = pd.to_numeric(out.get("current_bopd", 0), errors="coerce").fillna(0)
        out["_priority"] = pd.to_numeric(out.get("priority_score", 0), errors="coerce").fillna(0)
        sort_cols = [c for c in ["_days", "basin", "_bopd", "_priority"] if c in out.columns]
        asc = [True, True, False, False][:len(sort_cols)]
        return out.sort_values(sort_cols, ascending=asc).drop(columns=["_days", "_bopd", "_priority"], errors="ignore")
    return _sort(op_wt), _sort(op_alerts), op_contacts


logo_b64 = load_logo_base64()
side_logo_b64 = load_asset_base64("flowco-f-logo.png")
logo_html = f'<img class="hero-logo" src="data:image/png;base64,{logo_b64}" alt="Flowco logo">' if logo_b64 else '<div class="hero-logo"></div>'

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-left">
            <div class="hero-title">Polaris Production Intelligence</div>
            <p class="hero-subtitle" style="color:#26374f !important; opacity:1 !important;">Forecast production, predict lift timing, rank operator opportunities, map opportunities, and export a sales-ready tracker that is easier for non-technical users to follow.</p>
            <span class="hero-pill">Arps DCA</span>
            <span class="hero-pill">Lift timing</span>
            <span class="hero-pill">BOPD confidence</span>
            <span class="hero-pill">Risk-adjusted TAM</span>
            <span class="hero-pill">Operator alerts</span>
        </div>
        {logo_html}
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="accent-strip"></div>', unsafe_allow_html=True)

with st.sidebar:
    if side_logo_b64:
        st.markdown(f'<div style="text-align:center; margin:0.15rem 0 0.8rem 0; background:transparent;"><img src="data:image/png;base64,{side_logo_b64}" style="max-width:104px; width:58%; background:transparent;" alt="Flowco F logo"></div>', unsafe_allow_html=True)
    elif logo_b64:
        st.markdown(f'<div style="text-align:center; margin-bottom:0.7rem; background:transparent;"><img src="data:image/png;base64,{logo_b64}" style="max-width:145px; width:80%; background:transparent;" alt="Flowco logo"></div>', unsafe_allow_html=True)

    wt = st.session_state.well_tracker
    alerts = st.session_state.alerts
    raw_loaded = raw_upload_available()
    model_built = not wt.empty

    raw_chip = '<span class="status-chip status-good">Raw data loaded</span>' if raw_loaded else '<span class="status-chip status-warn">No raw data</span>'
    model_chip = '<span class="status-chip status-good">Model built</span>' if model_built else '<span class="status-chip status-warn">Model not built</span>'
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-title">Model controls</div>
            <div class="sidebar-small">Build, refresh, and monitor the current run.</div>
            <div style="margin-top:0.45rem;">{raw_chip}{model_chip}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Build / rebuild model", key="sidebar_build_model", disabled=not raw_loaded):
        build_model()
        st.success("Model rebuilt.")
        st.rerun()

    if st.button("Refresh live prices", key="sidebar_refresh_prices"):
        oil, gas = get_live_prices(st.session_state.settings.get("oil_price", 85.0), st.session_state.settings.get("gas_price", 2.50))
        st.session_state.settings["oil_price"] = oil
        st.session_state.settings["gas_price"] = gas
        st.session_state["assump_oil_price"] = oil
        st.session_state["assump_gas_price"] = gas
        st.rerun()

    if st.button("Clear model/data", key="sidebar_clear_model"):
        clear_uploaded_source()
        st.session_state.well_tracker = pd.DataFrame()
        st.session_state.alerts = pd.DataFrame()
        st.session_state.operator_tam = pd.DataFrame()
        st.session_state.location_data = pd.DataFrame()
        st.session_state.rrc_location_data = pd.DataFrame()
        st.session_state.rrc_location_stats = {}
        gc.collect()
        st.rerun()

    st.markdown("---")
    st.metric("Wells modeled", f"{len(wt):,}" if model_built else "0")
    st.metric("Alert wells", f"{len(alerts):,}" if not alerts.empty else "0")
    if model_built and "bbl_bopd_confidence" in wt:
        st.metric("Avg BOPD confidence", f"{wt['bbl_bopd_confidence'].mean():.2%}")
    if model_built and "risk_adjusted_annual_gm" in wt:
        st.metric("Risk-adj. TAM", f"${wt['risk_adjusted_annual_gm'].sum():,.0f}")

    if model_built and not alerts.empty:
        st.markdown("---")
        st.markdown("#### Hot Alerts")
        hot_cols = [c for c in ["operator", "well_name", "current_bopd", "days_to_contact", "days_to_transition", "priority_bucket"] if c in alerts.columns]
        hot = alerts[hot_cols].head(3).copy() if hot_cols else pd.DataFrame()
        if not hot.empty:
            for _, r in hot.iterrows():
                st.markdown(
                    f"<div class='sidebar-card'><b>{str(r.get('operator',''))[:22]}</b><br>"
                    f"<span class='sidebar-small'>{str(r.get('well_name',''))[:28]} | "
                    f"{float(r.get('current_bopd',0) or 0):,.0f} BOPD | "
                    f"{str(r.get('priority_bucket',''))}</span></div>",
                    unsafe_allow_html=True,
                )

    st.markdown("---")
    st.markdown("#### Live Prices")
    st.write("Oil:", f"**${st.session_state.settings.get('oil_price', 0):,.2f}/bbl**")
    st.write("Gas:", f"**${st.session_state.settings.get('gas_price', 0):,.2f}/mcf**")

    with st.expander("Run checklist", expanded=False):
        st.markdown("1. Upload data")
        st.markdown("2. Data Quality")
        st.markdown("3. Assumptions")
        st.markdown("4. Well Tracker / Alerts")
        st.markdown("5. Operator Account")
        st.markdown("6. Export")

page_labels = ["🏠 Overview", "📤 Upload Data", "🧪 Data Quality", "⚙️ Assumptions", "🛢️ Well Tracker", "🚨 Alerts", "🏢 Operator TAM", "👥 Operator Account", "📈 Single Well DCA", "📍 Well Location", "📦 Export", "🧰 Manual Model", "🧮 Calculations"]
page_slugs = {
    "overview": page_labels[0],
    "upload": page_labels[1],
    "quality": page_labels[2],
    "assumptions": page_labels[3],
    "tracker": page_labels[4],
    "alerts": page_labels[5],
    "tam": page_labels[6],
    "account": page_labels[7],
    "dca": page_labels[8],
    "map": page_labels[9],
    "export": page_labels[10],
    "manual": page_labels[11],
    "calculations": page_labels[12],
}
try:
    requested_section = st.query_params.get("section", None)
except Exception:
    requested_section = None
if isinstance(requested_section, list):
    requested_section = requested_section[0] if requested_section else None
if requested_section in page_slugs and st.session_state.get("_last_section_param") != requested_section:
    st.session_state["main_page_nav"] = page_slugs[requested_section]
    st.session_state["_last_section_param"] = requested_section

st.markdown("<div class='top-nav-label'>Main sections</div>", unsafe_allow_html=True)
if "pending_page_nav" in st.session_state:
    st.session_state["main_page_nav"] = st.session_state.pop("pending_page_nav")

page = st.radio("Main sections", page_labels, index=0, key="main_page_nav", horizontal=True, label_visibility="collapsed")



if page == page_labels[0]:
    st.markdown("""
    <div class="quick-start-box">
        <div class="quick-start-title-row">
            <div class="quick-start-title">Quick start</div>
        </div>
        <div class="quick-start-steps">
            <div class="quick-start-step"><b><span class="quick-start-num">1</span>Upload</b>Production + contacts</div>
            <div class="quick-start-step"><b><span class="quick-start-num">2</span>Build</b>Run model forecast</div>
            <div class="quick-start-step"><b><span class="quick-start-num">3</span>Validate</b>Check Data Quality</div>
            <div class="quick-start-step"><b><span class="quick-start-num">4</span>Review</b>Tracker + Alerts</div>
            <div class="quick-start-step"><b><span class="quick-start-num">5</span>Export</b>Operator package</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Upload, build, and sales export controls", expanded=False):
        ov_up1, ov_up2 = st.columns(2)
        with ov_up1:
            overview_uploaded = st.file_uploader("Upload production data", type=["csv", "xlsx", "xlsm"], key="overview_production_upload")
        with ov_up2:
            overview_contacts = st.file_uploader("Upload contacts", type=["csv", "xlsx", "xlsm"], key="overview_contacts_upload")

        if overview_contacts is not None:
            contact_sig = f"{overview_contacts.name}-{overview_contacts.size}"
            if st.session_state.get("overview_last_contacts_signature") != contact_sig:
                with st.spinner("Reading contacts..."):
                    st.session_state.contacts = normalize_contacts(read_uploaded_file(overview_contacts))
                st.session_state.overview_last_contacts_signature = contact_sig
                if not st.session_state.well_tracker.empty:
                    st.session_state.alerts = optimize_df(build_alerts(st.session_state.well_tracker, st.session_state.contacts))
                st.success(f"Contacts loaded: {len(st.session_state.contacts):,} rows.")

        if overview_uploaded is not None:
            upload_signature = f"{overview_uploaded.name}-{overview_uploaded.size}"
            if st.session_state.get("last_uploaded_signature") != upload_signature:
                with st.spinner("Preparing production upload..."):
                    raw_bytes = overview_uploaded.getvalue()
                    st.session_state.raw_file_bytes = raw_bytes
                    st.session_state.raw_file_name = overview_uploaded.name
                    st.session_state.raw_file_size = overview_uploaded.size
                    st.session_state.raw_df = None
                    st.session_state.upload_preview_df = pd.DataFrame()
                    header_file = UploadedBytes(overview_uploaded.name, raw_bytes)
                    columns = read_uploaded_columns(header_file)
                    st.session_state.raw_file_columns = columns
                    if str(overview_uploaded.name).lower().endswith(".csv"):
                        st.session_state.raw_file_rows_est = estimate_csv_rows_from_bytes(raw_bytes)
                    else:
                        st.session_state.raw_file_rows_est = None
                    st.session_state.column_map = infer_column_map(columns)
                    st.session_state.last_uploaded_signature = upload_signature
                st.success(f"Prepared {overview_uploaded.name}: {len(columns):,} columns.")
            else:
                st.info(f"Prepared file: {overview_uploaded.name}")

        action_cols = st.columns([1, 1, 2])
        with action_cols[0]:
            if st.button("Build / refresh model", type="primary", key="overview_build_model", disabled=not raw_upload_available()):
                build_model()
                st.rerun()
        with action_cols[1]:
            if st.button("Go to Upload Data", key="overview_go_upload"):
                st.session_state["pending_page_nav"] = page_labels[1]
                st.rerun()
        with action_cols[2]:
            st.caption("Use Upload Data for detailed column mapping and preview controls.")

        if not st.session_state.well_tracker.empty:
            st.markdown("#### Sales export package")
            op_list = sorted([x for x in st.session_state.well_tracker["operator"].dropna().astype(str).unique() if x.strip() and x.strip().upper() not in ["N/A", "NA", "NONE"]]) if "operator" in st.session_state.well_tracker.columns else []
            if op_list:
                op_export_home = st.selectbox("Operator", op_list, key="overview_sales_export_operator")
                op_wt, op_alerts, op_contacts = operator_view_tables(op_export_home)
                sx1, sx2, sx3 = st.columns(3)
                sx1.metric("Operator wells", f"{len(op_wt):,}")
                sx2.metric("Operator alerts", f"{len(op_alerts):,}")
                sx3.metric("Contacts", f"{len(op_contacts):,}")
                sales_bytes_home = export_sales_package_for_operator(
                    st.session_state.well_tracker,
                    st.session_state.alerts,
                    st.session_state.contacts,
                    op_export_home,
                    st.session_state.settings,
                )
                clean_home = re.sub(r"[^A-Za-z0-9_-]+", "_", op_export_home[:40]).strip("_") or "operator"
                st.download_button(
                    f"Download {op_export_home} sales package",
                    sales_bytes_home,
                    f"{clean_home}_sales_package.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    key=f"overview_sales_download_{clean_home}",
                )

    try:
        metric_row()
    except Exception as exc:
        st.warning(f"Overview metrics could not render: {exc}")

    built_img = Path(__file__).parent / "assets" / "built_for_journey.png"

    left, right = st.columns([1.45, 1.0], vertical_alignment="top")
    with left:
        wt = st.session_state.well_tracker
        alerts_df = st.session_state.alerts
        contacts_df = st.session_state.contacts

        if wt.empty:
            command_html = """
            <div class="command-html-card">
                <div class="command-title navy-text">Polaris command center</div>
                <div class="command-recommendation">
                    <b>Recommended next action:</b> upload production data, confirm the mapped columns, then build the model.
                </div>
                <div class="command-mini-row">
                    <div class="command-mini"><b>1. Load data</b><span>Production data creates the well list and forecast inputs.</span></div>
                    <div class="command-mini"><b>2. Add contacts</b><span>Contacts connect alert wells to operator outreach.</span></div>
                    <div class="command-mini"><b>3. Build model</b><span>Forecasts, lift stages, alerts, and exports are created after build.</span></div>
                </div>
                <div class="command-action-strip">
                    <b>Status:</b> no model has been built yet.
                </div>
            </div>
            """
        else:
            total_wells = len(wt)
            alert_count = len(alerts_df)
            contact_count = len(contacts_df)

            avg_bopd = pd.to_numeric(wt.get("current_bopd", pd.Series(dtype=float)), errors="coerce").mean()
            avg_bopd_txt = f"{avg_bopd:,.0f}" if pd.notna(avg_bopd) else "—"

            try:
                avg_conf = pd.to_numeric(wt.get("bbl_bopd_confidence", wt.get("forecast_confidence", pd.Series(dtype=float))), errors="coerce").mean()
                avg_conf_txt = f"{avg_conf:.1%}" if pd.notna(avg_conf) else "—"
            except Exception:
                avg_conf_txt = "—"

            try:
                risk_tam = pd.to_numeric(wt.get("risk_adjusted_annual_gm", pd.Series(dtype=float)), errors="coerce").sum()
                risk_tam_txt = f"${risk_tam:,.0f}" if pd.notna(risk_tam) else "$0"
            except Exception:
                risk_tam_txt = "$0"

            try:
                lat = pd.to_numeric(wt.get("latitude", pd.Series(index=wt.index)), errors="coerce")
                lon = pd.to_numeric(wt.get("longitude", pd.Series(index=wt.index)), errors="coerce")
                mapped_count = int((lat.notna() & lon.notna() & (lat.abs() > 0.01) & (lon.abs() > 0.01)).sum())
                map_txt = f"{mapped_count:,}"
            except Exception:
                map_txt = "—"

            try:
                top_operator = (
                    alerts_df["operator"].dropna().astype(str).value_counts().index[0]
                    if alert_count and "operator" in alerts_df.columns
                    else "No alert operator yet"
                )
            except Exception:
                top_operator = "No alert operator yet"
            top_operator_safe = html.escape(str(top_operator))

            if alert_count > 0:
                recommended_action = "Review Alerts and export the top operator package."
            elif total_wells > 0 and contact_count == 0:
                recommended_action = "Upload contacts so the alert list becomes sales-ready."
            else:
                recommended_action = "Check Data Quality, then tune assumptions if alerts look too broad or too narrow."

            command_html = f"""
            <div class="command-html-card">
                <div class="command-title navy-text">Polaris command center</div>
                <div class="command-recommendation"><b>Recommended next action:</b> {recommended_action}</div>
                <div class="command-kpi-grid">
                    <div class="command-kpi"><div class="command-kpi-label">Wells modeled</div><div class="command-kpi-value">{total_wells:,}</div><div class="command-kpi-note">Current build</div></div>
                    <div class="command-kpi"><div class="command-kpi-label">Active alerts</div><div class="command-kpi-value">{alert_count:,}</div><div class="command-kpi-note">Current settings</div></div>
                    <div class="command-kpi"><div class="command-kpi-label">Risk-adj. TAM</div><div class="command-kpi-value">{risk_tam_txt}</div><div class="command-kpi-note">Modeled opportunity</div></div>
                    <div class="command-kpi"><div class="command-kpi-label">Mapped wells</div><div class="command-kpi-value">{map_txt}</div><div class="command-kpi-note">Coordinate matches</div></div>
                </div>
                <div class="command-mini-row">
                    <div class="command-mini"><b>Top alert operator</b><span>{top_operator_safe}</span></div>
                    <div class="command-mini"><b>Avg current BOPD</b><span>{avg_bopd_txt} BOPD</span></div>
                    <div class="command-mini"><b>Avg confidence</b><span>{avg_conf_txt}</span></div>
                </div>
                <div class="command-action-strip"><b>Sales workflow:</b> check Data Quality, review Alerts, then export the operator package.</div>
            </div>
            """

        st.markdown(command_html, unsafe_allow_html=True)

        st.markdown('<div class="home-actions-title navy-text">Next actions</div>', unsafe_allow_html=True)
        next_cols = st.columns(4)
        with next_cols[0]:
            if st.button("Upload", use_container_width=True, key="home_go_upload"):
                st.session_state["pending_page_nav"] = page_labels[1]
                st.rerun()
        with next_cols[1]:
            if st.button("Quality", use_container_width=True, key="home_check_quality"):
                st.session_state["pending_page_nav"] = page_labels[2]
                st.rerun()
        with next_cols[2]:
            if st.button("Alerts", use_container_width=True, key="home_review_alerts"):
                st.session_state["pending_page_nav"] = page_labels[5]
                st.rerun()
        with next_cols[3]:
            if st.button("Export", use_container_width=True, key="home_export_package"):
                st.session_state["pending_page_nav"] = page_labels[10]
                st.rerun()

    with right:
        if built_img.exists():
            st.markdown('<div class="overview-image-card">', unsafe_allow_html=True)
            st.image(str(built_img), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)


if page == page_labels[1]:
    section_header("Upload Production Data", "Load the raw production export and confirm column mapping before building the model.")

    top_u1, top_u2 = st.columns([1, 3])
    with top_u1:
        if st.button("Build / Refresh model", type="primary", key="upload_top_build", disabled=not raw_upload_available()):
            build_model()
            st.success("Model built.")
            st.rerun()
    with top_u2:
        st.caption("Upload data and confirm the mapping, then rebuild from this button or from the sidebar.")

    up_col1, up_col2 = st.columns(2)
    with up_col1:
        uploaded = st.file_uploader("Upload production data CSV/XLSX", type=["csv", "xlsx", "xlsm"], key="production_upload")
    with up_col2:
        contact_file_top = st.file_uploader("Upload contacts CSV/XLSX", type=["csv", "xlsx", "xlsm"], key="contacts_upload_top")
        if contact_file_top is not None:
            with st.spinner("Reading contacts..."):
                st.session_state.contacts = normalize_contacts(read_uploaded_file(contact_file_top))
            st.success(f"Contacts loaded: {len(st.session_state.contacts):,} rows.")
            if not st.session_state.well_tracker.empty:
                st.session_state.alerts = optimize_df(build_alerts(st.session_state.well_tracker, st.session_state.contacts))

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        st.session_state.keep_raw_after_build = st.checkbox(
            "Keep full raw dataframe in memory after build",
            value=st.session_state.keep_raw_after_build,
            help="Leave this off for better performance. The app can rebuild from the uploaded file bytes without keeping every raw column as a dataframe.",
        )
    with c2:
        if st.button("Clear model from memory"):
            clear_uploaded_source()
            st.session_state.well_tracker = pd.DataFrame()
            st.session_state.alerts = pd.DataFrame()
            st.session_state.operator_tam = pd.DataFrame()
            gc.collect()
            st.success("Cleared.")
    with c3:
        st.caption("Fast mode reads only headers first, then only the mapped columns when building the model.")

    if uploaded is not None:
        upload_signature = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.get("last_uploaded_signature") != upload_signature:
            with st.spinner("Preparing upload header and column map..."):
                raw_bytes = uploaded.getvalue()
            st.session_state.raw_file_bytes = raw_bytes
            st.session_state.raw_file_name = uploaded.name
            st.session_state.raw_file_size = uploaded.size
            st.session_state.raw_df = None
            st.session_state.upload_preview_df = pd.DataFrame()

            header_file = UploadedBytes(uploaded.name, raw_bytes)
            columns = read_uploaded_columns(header_file)
            st.session_state.raw_file_columns = columns
            if str(uploaded.name).lower().endswith(".csv"):
                st.session_state.raw_file_rows_est = estimate_csv_rows_from_bytes(raw_bytes)
            else:
                st.session_state.raw_file_rows_est = None

            st.session_state.column_map = infer_column_map(columns)
            st.session_state.last_uploaded_signature = upload_signature
            row_txt = f"{st.session_state.raw_file_rows_est:,} estimated rows" if st.session_state.raw_file_rows_est is not None else "row count loads during build"
            st.success(f"Prepared {uploaded.name}: {row_txt}, {len(columns):,} columns. Full data will load only mapped columns during build.")
            st.rerun()
        else:
            st.info(f"Prepared file: {uploaded.name}")

    if raw_upload_available():
        raw_name = st.session_state.get("raw_file_name") or "uploaded file"
        raw_cols = st.session_state.get("raw_file_columns") or (list(st.session_state.raw_df.columns) if st.session_state.raw_df is not None else [])
        raw_rows_est = st.session_state.get("raw_file_rows_est")
        row_text = f"{raw_rows_est:,} estimated rows" if raw_rows_est is not None else "rows counted during model build"
        size_mb = (st.session_state.get("raw_file_size") or 0) / 1024 / 1024

        st.markdown(
            f'<div class="callout-green"><b>Prepared production data:</b> {raw_name} | {row_text} | {len(raw_cols):,} columns | {size_mb:,.1f} MB. Full file preview is off by default for speed.</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.get("raw_file_bytes") is not None:
            st.download_button(
                "Download original uploaded file",
                st.session_state.raw_file_bytes,
                st.session_state.raw_file_name or "uploaded_file.csv",
                key="download_original_upload",
            )

        with st.expander("Preview uploaded data", expanded=False):
            preview_rows = st.selectbox("Preview rows", [10, 25, 50, 100, 250], index=1, key="raw_preview_rows")
            preview_cols = st.multiselect(
                "Preview columns",
                raw_cols,
                default=list(raw_cols[: min(12, len(raw_cols))]),
                key="raw_preview_cols",
            )
            if st.button("Load preview only", key="load_raw_preview"):
                if preview_cols:
                    st.session_state.upload_preview_df = read_uploaded_preview(get_raw_upload_file(), columns=preview_cols, nrows=preview_rows)
                else:
                    st.warning("Choose at least one preview column.")
            if isinstance(st.session_state.upload_preview_df, pd.DataFrame) and not st.session_state.upload_preview_df.empty:
                st.dataframe(st.session_state.upload_preview_df, use_container_width=True, height=360)
            else:
                st.caption("Click Load preview only to read a small sample. This avoids loading the full spreadsheet on every rerun.")

        with st.expander("Column mapping", expanded=True):
            st.caption("Map the required fields once, then build the model. The model build will read only these mapped source columns.")
            columns = [""] + list(raw_cols)
            new_map = {}
            map_cols = st.columns(3)
            for i, field in enumerate(FIELD_ALIASES.keys()):
                current = st.session_state.column_map.get(field)
                idx = columns.index(current) if current in columns else 0
                with map_cols[i % 3]:
                    val = st.selectbox(field, columns, index=idx, key=f"map_{field}")
                    new_map[field] = val or None
            st.session_state.column_map = new_map

            mapped_cols = mapped_source_columns()
            st.caption(f"Mapped source columns to load during build: {len(mapped_cols):,}. This is much faster than loading all raw columns.")

        st.caption("Use the Build / Refresh model button at the top of this tab or in the sidebar after checking the mapping.")


if page == page_labels[2]:
    section_header("Data Quality", "Audit the uploaded file and model quality before trusting alerts or TAM.")
    wt = st.session_state.well_tracker
    alerts = st.session_state.alerts
    dq = build_data_quality_report(wt, alerts)
    if wt.empty:
        st.info("Upload data and build the model to see well-level data quality checks.")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Modeled wells", f"{len(wt):,}" if not wt.empty else "0")
    q2.metric("Actionable alerts", f"{len(alerts):,}" if isinstance(alerts, pd.DataFrame) else "0")
    q3.metric("RRC location matches", f"{len(st.session_state.get('rrc_location_data', pd.DataFrame())):,}")
    q4.metric("Backtest eligible", f"{int(dq.loc[dq['check'].eq('Backtest eligible wells'), 'count'].iloc[0]) if 'Backtest eligible wells' in dq['check'].values else 0:,}")
    st.dataframe(format_percent_columns_for_display(dq), use_container_width=True, hide_index=True, height=420)
    export_table_button(dq, "data_quality_report.csv", "data_quality_report_download")

    with st.expander("Forecast confidence: what it means and how it is calculated", expanded=True):
        st.markdown("""
        **Forecast confidence is not a guarantee.** It is a relative score that says how comfortable the model is with the decline forecast.

        Current formula:

        `forecast_confidence = 55% × tail_fit_score + 45% × transition_proximity_score`

        - **tail_fit_score** is higher when enough same-basin wells support the tail decline behavior.
        - **transition_proximity_score** is higher when the transition happens closer inside the forecast window and lower when the model has to extrapolate far into the future.
        - **BOPD confidence** is still the confidence used in TAM and risk-adjusted economics. Forecast confidence is shown so you can audit whether the timing forecast is believable.
        """)
        if not wt.empty and "forecast_confidence" in wt.columns:
            conf_bins = pd.cut(wt["forecast_confidence"], bins=[0, .4, .55, .7, .85, 1], labels=["Very Low", "Low", "Moderate", "Moderate-High", "High"])
            st.dataframe(conf_bins.value_counts().rename_axis("forecast_confidence_band").reset_index(name="well_count"), use_container_width=True, hide_index=True)

    with st.expander("Backtesting: well-by-well forecast check", expanded=True):
        st.caption("Backtesting checks each well by pretending only early production was known, forecasting later oil rate, then comparing that forecast to actual later production. Use it to find which wells/basins need decline tuning.")
        bctl1, bctl2, bctl3 = st.columns(3)
        bt_min_actual = bctl1.number_input(
            "Minimum actual month-12 BOPD",
            value=float(st.session_state.settings.get("backtest_min_actual_bopd", 50.0)),
            min_value=0.0,
            step=5.0,
            key="bt_min_actual",
            help="Raising this removes tiny-rate wells where percentage error can explode."
        )
        st.session_state.settings["backtest_min_actual_bopd"] = bt_min_actual

        bt = build_backtest_report(wt, st.session_state.settings, bt_min_actual, None)
        if bt.empty:
            st.info("No wells pass the current backtest filters. Lower the minimum actual BOPD or check F3/F6/F9/F12 oil data.")
        else:
            band_counts = bt["error_band"].value_counts().reindex(["Good: ≤25%", "Usable: 25-50%", "Weak: 50-100%", "Poor: >100%"]).fillna(0).astype(int)
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Backtested wells", f"{len(bt):,}")
            b2.metric("Good wells ≤25%", f"{band_counts.get('Good: ≤25%', 0):,}")
            b3.metric("Usable wells 25-50%", f"{band_counts.get('Usable: 25-50%', 0):,}")
            b4.metric("Needs review >50%", f"{int(band_counts.get('Weak: 50-100%', 0) + band_counts.get('Poor: >100%', 0)):,}")

            st.markdown("<div class='callout-green'><b>Error note:</b> <code>error_bopd</code> keeps the sign, so negative means the model under-forecasted and positive means it over-forecasted. <code>abs_error_bopd</code> removes the sign and only shows the size of the miss.</div>", unsafe_allow_html=True)
            st.caption("No total/average % error is shown because it can be misleading. Use the table to see which wells and basins need tuning.")
            with st.expander("What do the backtest columns mean?", expanded=False):
                st.markdown("""
                - **predicted_month12_bopd_from_f3** = the model's month-12 BOPD estimate using only the early production window.
                - **actual_month12_trailing_bopd** = the actual later month-12 oil rate used as the check target.
                - **error_bopd** = predicted month-12 BOPD minus actual month-12 trailing BOPD.
                    - Positive = the model **over-forecasted** production.
                    - Negative = the model **under-forecasted** production.
                - **abs_error_bopd** = the same error with the sign removed, so it only shows the size of the miss.
                - **well_level_abs_percent_error** = `abs_error_bopd / actual_month12_trailing_bopd`.
                - A high error is not automatically bad data. It can also mean noisy early history, an unusual well, a workover/change in behavior, or basin decline assumptions that need tuning.
                """)

            left, right = st.columns([1, 2])
            with left:
                selected_band = st.multiselect(
                    "Show error bands",
                    ["Good: ≤25%", "Usable: 25-50%", "Weak: 50-100%", "Poor: >100%"],
                    default=["Poor: >100%", "Weak: 50-100%", "Usable: 25-50%", "Good: ≤25%"],
                    key="bt_error_band_filter"
                )
            with right:
                basin_filter = st.text_input("Filter basin/operator/well/API", key="bt_search", placeholder="Example: DELAWARE or EOG or API")

            view = bt[bt["error_band"].isin(selected_band)].copy() if selected_band else bt.copy()
            if basin_filter:
                q = basin_filter.strip().upper()
                text_cols = [c for c in ["basin", "operator", "well_name", "api"] if c in view.columns]
                mask = pd.Series(False, index=view.index)
                for c in text_cols:
                    mask = mask | view[c].astype(str).str.upper().str.contains(q, na=False)
                view = view[mask]

            show_cols = [
                "error_band", "forecast_direction", "diagnosis", "operator", "basin", "well_name", "api",
                "q3_avg_bopd", "predicted_month12_bopd_from_f3", "actual_month12_trailing_bopd",
                "error_bopd", "abs_error_bopd", "well_level_abs_percent_error",
                "di_annual_used", "b_factor_used", "bbl_bopd_confidence",
            ]
            st.dataframe(
                format_percent_columns_for_display(view[[c for c in show_cols if c in view.columns]].head(500)),
                use_container_width=True,
                height=430,
            )
            export_table_button(view, "well_level_backtest_results.csv", "backtest_download")




if page == page_labels[3]:
    section_header("Editable Assumptions", "Every major model assumption is editable here before rebuilding forecasts and alerts.")
    s = st.session_state.settings
    if "scenario_reference_settings" not in st.session_state:
        st.session_state.scenario_reference_settings = dict(s)

    with st.expander("Live prices and model timing", expanded=True):
        c0, c1, c2, c3, c4 = st.columns(5)
        if c0.button("Refresh live oil/gas prices"):
            oil, gas = get_live_prices(s["oil_price"], s["gas_price"])
            s["oil_price"], s["gas_price"] = oil, gas
            st.session_state.settings = s
            st.session_state["assump_oil_price"] = oil
            st.session_state["assump_gas_price"] = gas
            st.success(f"Updated: Oil ${oil}/bbl, Gas ${gas}/mcf")
            st.rerun()
        with c1:
            s["analysis_date"] = st.date_input("Analysis date / forecast start", value=s["analysis_date"], key="assump_analysis_date")
            s["days_per_month"] = st.number_input("Days per month", value=float(s["days_per_month"]), step=0.01, key="assump_days_per_month")
        with c2:
            s["oil_price"] = st.number_input("Oil price ($/bbl)", value=float(s["oil_price"]), step=0.5, key="assump_oil_price")
            s["gas_price"] = st.number_input("Gas price ($/mcf)", value=float(s["gas_price"]), step=0.1, key="assump_gas_price")
        with c3:
            s["operating_cost_per_bbl"] = st.number_input("Operating cost ($/bbl)", value=float(s["operating_cost_per_bbl"]), step=0.5, key="assump_operating_cost")
            s["required_margin_per_bbl"] = st.number_input("Required margin ($/bbl)", value=float(s["required_margin_per_bbl"]), step=0.5, key="assump_required_margin")
        with c4:
            s["forecast_months"] = st.number_input("Forecast months", value=int(s["forecast_months"]), min_value=1, max_value=600, step=12, key="assump_forecast_months")
            s["lead_time_months"] = st.number_input("Lead time before crossing (months)", value=float(s["lead_time_months"]), step=0.5, key="assump_lead_time_months")
            s["immediate_transition_days"] = st.number_input("Immediate transition window (days)", value=int(s.get("immediate_transition_days", 60)), min_value=0, max_value=365, step=15, key="assump_immediate_days")

    with st.expander("Total confidence weights (informational only)", expanded=False):
        st.caption("These diagnose model quality, but economics and priority use BOPD confidence as the confidence input.")
        c1, c2, c3, c4 = st.columns(4)
        s["total_weight_bbl_bopd"] = c1.number_input("BBL/BOPD weight", value=float(s["total_weight_bbl_bopd"]), step=0.05, key="assump_total_weight_bbl_bopd")
        s["total_weight_forecast"] = c2.number_input("Forecast/tail fit weight", value=float(s["total_weight_forecast"]), step=0.05, key="assump_total_weight_forecast")
        s["total_weight_economics"] = c3.number_input("Economics weight", value=float(s["total_weight_economics"]), step=0.05, key="assump_total_weight_economics")

    st.session_state.settings = s

    with st.expander("Stage thresholds", expanded=False):
        st.session_state.stage_thresholds = st.data_editor(st.session_state.stage_thresholds, num_rows="dynamic", use_container_width=True, height=260, key="stage_thresholds_editor")
        export_table_button(st.session_state.stage_thresholds, "stage_thresholds.csv", "stage_thresholds_download")
    with st.expander("Lift decision rules", expanded=False):
        st.markdown("""
        These rules recommend the **equipment/lift method** from BOPD, GLR, and margin.  
        The default BOPD ranges now line up closely with the stage thresholds.

        - **Stage thresholds** answer: "Where is the well in its life?"
        - **Lift rules** answer: "What product/lift method fits this well right now?"
        - **min_margin_per_bbl** is the editable margin requirement for ESP, ESP or HPGL, HPGL, Conventional Gas Lift, Gas Lift or HPGL, and Plunger Lift.

        Later, these rules can be expanded with water cut, pressure, depth, gas availability, and operator preference.
        """)
        st.session_state.lift_rules = st.data_editor(st.session_state.lift_rules, num_rows="dynamic", use_container_width=True, height=300, key="lift_rules_editor")
        export_table_button(st.session_state.lift_rules, "lift_decision_rules.csv", "lift_rules_download")
    with st.expander("Product and equipment economics", expanded=False):
        st.caption("sales_cycle_days is editable. It is used to calculate Contact Date = Lead Alert Date - sales_cycle_days.")
        st.session_state.product_economics = st.data_editor(st.session_state.product_economics, num_rows="dynamic", use_container_width=True, height=300, key="product_economics_editor")
        export_table_button(st.session_state.product_economics, "product_equipment_economics.csv", "product_economics_download")
    with st.expander("BBL/BOPD confidence weights", expanded=False):
        st.markdown("""
        **Average BOPD confidence** is the average of the row-level BBL/BOPD confidence values across all modeled wells.
        A young well can still show high BOPD confidence if it has a valid F3/F6 period and the calculated current BOPD is internally consistent.
        If that feels too generous, lower the weight or scoring strength for early-month data here.
        """)
        st.session_state.confidence_weights = st.data_editor(st.session_state.confidence_weights, num_rows="dynamic", use_container_width=True, height=280, key="confidence_weights_editor")
        export_table_button(st.session_state.confidence_weights, "bopd_confidence_weights.csv", "confidence_weights_download")

    with st.expander("Scenario comparison: Base / Conservative / Aggressive", expanded=False):
        st.caption("Base = current case. Conservative lowers commodity prices and raises hurdles. Aggressive raises prices and lowers hurdles. Rebuild after applying.")
        if st.button("Use current assumptions as scenario reference", key="set_scenario_reference"):
            st.session_state.scenario_reference_settings = dict(st.session_state.settings)
            st.success("Scenario reference reset to current assumptions.")
        scenario_table = build_scenario_table(st.session_state.scenario_reference_settings)
        selected_case = st.selectbox("Scenario case", ["Base", "Conservative", "Aggressive"], index=["Base", "Conservative", "Aggressive"].index(s.get("scenario_case", "Base")) if s.get("scenario_case", "Base") in ["Base", "Conservative", "Aggressive"] else 0)
        st.dataframe(format_percent_columns_for_display(scenario_table), use_container_width=True, hide_index=True)
        cfg = scenario_definitions(st.session_state.scenario_reference_settings)[selected_case]
        st.info(cfg["explanation"])
        if st.button("Apply selected scenario to assumptions", type="primary", key="apply_scenario_case"):
            for k in ["oil_price", "gas_price", "operating_cost_per_bbl", "required_margin_per_bbl", "confidence_cap", "variance_scale"]:
                s[k] = cfg[k]
            s["scenario_case"] = selected_case
            st.session_state.settings = s
            st.success(f"Applied {selected_case} scenario. Rebuild the model to update alerts, TAM, and sales exports.")
            st.rerun()
    with st.expander("Operator contacts", expanded=False):
        st.markdown("""
        Upload a contact list like the attached file. Columns such as **First Name**, **Last Name**, **Company Name**,
        **Email**, **Phone Number**, **Contact Owner**, **Brand**, **Create Date**, and **Job Title** are recognized.
        The app also creates normalized fields used by Alerts: operator, contact_name, email, phone, title, and owner.
        """)
        contact_file = st.file_uploader("Upload contacts CSV/XLSX", type=["csv", "xlsx", "xlsm"], key="contacts_upload")
        if contact_file is not None:
            st.session_state.contacts = normalize_contacts(read_uploaded_file(contact_file))
            st.success(f"Contacts uploaded and normalized: {len(st.session_state.contacts):,} rows.")
            if not st.session_state.well_tracker.empty:
                st.session_state.alerts = optimize_df(build_alerts(st.session_state.well_tracker, st.session_state.contacts))

        st.session_state.contacts = st.data_editor(
            st.session_state.contacts,
            num_rows="dynamic",
            use_container_width=True,
            height=320,
            key="contacts_editor",
            column_config={
                "operator": st.column_config.TextColumn("operator", help="Normalized match field for Alerts. Usually same as Company Name."),
                "company_name": st.column_config.TextColumn("Company Name"),
                "contact_name": st.column_config.TextColumn("contact_name"),
                "first_name": st.column_config.TextColumn("First Name"),
                "last_name": st.column_config.TextColumn("Last Name"),
                "job_title": st.column_config.TextColumn("Job Title"),
                "title": st.column_config.TextColumn("title"),
                "email": st.column_config.TextColumn("Email"),
                "phone_number": st.column_config.TextColumn("Phone Number"),
                "phone": st.column_config.TextColumn("phone"),
                "mobile_phone": st.column_config.TextColumn("mobile_phone"),
                "office_phone": st.column_config.TextColumn("office_phone"),
                "contact_owner": st.column_config.TextColumn("Contact Owner"),
                "owner": st.column_config.TextColumn("owner"),
                "brand": st.column_config.TextColumn("Brand"),
                "create_date": st.column_config.TextColumn("Create Date"),
                "linkedin": st.column_config.TextColumn("LinkedIn"),
                "notes": st.column_config.TextColumn("notes"),
            },
        )
        export_table_button(st.session_state.contacts, "operator_contacts.csv", "contacts_download")

        if not st.session_state.well_tracker.empty:
            st.session_state.alerts = optimize_df(build_alerts(st.session_state.well_tracker, st.session_state.contacts))
            st.caption("Alerts contact fields are updated from the current operator contacts table.")

    if st.button("Rebuild with updated assumptions", type="primary"):
        build_model()
        st.success("Updated.")

if page == page_labels[4]:
    section_header("Well Tracker", "Sorted by current life stage first, then highest current BOPD within each stage.")
    st.markdown('<div class="callout-blue"><b>Default view:</b> early-life/high-BOPD wells first so the sales workflow can stay with operators through the full well lifecycle.</div>', unsafe_allow_html=True)
    metric_row()
    if st.session_state.well_tracker.empty:
        st.info("Build the model first.")
    else:
        cols = ["current_stage_order", "well_name", "api", "operator", "basin", "completion_date", "months_producing", "current_bopd", "current_glr", "current_stage", "recommended_lift", "equipment_product", "next_stage", "next_transition_date", "lead_alert_date", "contact_date", "days_to_contact", "days_to_alert", "alert_status", "annual_gross_margin_per_unit", "risk_adjusted_annual_gm", "risk_confidence_used", "risk_variance_used", "bbl_bopd_confidence", "bbl_bopd_variance", "total_confidence", "total_variance", "priority_bucket", "priority_score", "tail_support_count", "tail_reference_bopd", "tail_fit_score"]
        filtered_table(st.session_state.well_tracker[[c for c in cols if c in st.session_state.well_tracker.columns]], "Well Tracker", 1, 250, 620)

if page == page_labels[5]:
    section_header("Alerts", "Prioritized lift transition opportunities with contact timing and economics.")
    st.markdown('<div class="callout-green"><b>Alert logic:</b> alerts require a future contact date inside the lookahead window, or a near-term lift transition. 0/negative contact days are not normal alerts.</div>', unsafe_allow_html=True)
    if st.session_state.alerts.empty:
        st.info("No alerts yet.")
    else:
        metric_row()
        filtered_table(st.session_state.alerts, "Alerts", 1, 250, 620)
        with st.expander("Priority score weights", expanded=False):
            st.markdown("""
            <div class="section-card">
                <div class="section-title">How priority is calculated</div>
                <div class="section-subtitle">
                    <code>priority_score = 100 × weighted average(urgency, BOPD confidence, economics percentile, stage urgency)</code><br>
                    Stale past outreach windows are not automatically Top Priority. They are rolled forward/filtered unless the actual transition is near-term.
                </div>
            </div>
            """, unsafe_allow_html=True)
            s = st.session_state.settings
            c1, c2, c3, c4 = st.columns(4)
            s["priority_weight_urgency"] = c1.number_input("Urgency weight", value=float(s.get("priority_weight_urgency", 0.40)), step=0.05, key="alerts_priority_urgency", help="Timing score. Higher weight favors wells with closer future contact/transition timing.")
            s["priority_weight_confidence"] = c2.number_input("Confidence weight", value=float(s.get("priority_weight_confidence", 0.25)), step=0.05, key="alerts_priority_confidence")
            s["priority_weight_economics"] = c3.number_input("Economics weight", value=float(s.get("priority_weight_economics", 0.25)), step=0.05, key="alerts_priority_economics")
            s["priority_weight_stage"] = c4.number_input("Stage urgency weight", value=float(s.get("priority_weight_stage", 0.10)), step=0.05, key="alerts_priority_stage", help="Lifecycle score. Higher weight favors Core/Late-Life transition windows over earlier-stage wells.")
            s["max_alert_lookahead_days"] = c4.number_input("Max alert lookahead days", value=int(s.get("max_alert_lookahead_days", 180)), min_value=1, max_value=730, step=30, key="alerts_max_lookahead")
            s["min_end_of_life_bopd_for_alert"] = c3.number_input("Min End-of-Life BOPD included in alerts", value=float(s.get("min_end_of_life_bopd_for_alert", 3.0)), min_value=0.0, max_value=50.0, step=1.0, key="alerts_min_eol_bopd", help="End-of-Life wells at or below this BOPD are excluded from Alerts.")
            st.session_state.settings = s
            if st.button("Rebuild alerts with priority weights", key="rebuild_priority_weights"):
                build_model()
                st.success("Priority weights applied.")

if page == page_labels[6]:
    section_header("Operator TAM", "Operator-level opportunity summary using risk-adjusted annual gross margin.")
    if st.session_state.operator_tam.empty:
        st.info("No TAM yet.")
    else:
        st.markdown("TAM is aggregated by operator as the sum of `annual gross margin x BOPD confidence x (1 - BOPD variance)` for modeled wells.")
        filtered_table(st.session_state.operator_tam, "Operator TAM", 1, 250, 520)
        top = st.session_state.operator_tam.head(15)
        fig = go.Figure(go.Bar(x=top["operator"].astype(str), y=top["risk_adjusted_annual_gm"]))
        fig.update_layout(title="Top Operators by Risk-Adjusted Annual Gross Margin", xaxis_title="Operator", yaxis_title="$ Risk-adjusted annual GM", height=430)
        st.plotly_chart(fig, use_container_width=True)

if page == page_labels[7]:
    section_header("Operator Account View", "Sales-focused account summary with top wells, contacts, and export package.")
    wt = st.session_state.well_tracker
    if wt.empty:
        st.info("Build the model first.")
    else:
        operators = sorted(wt["operator"].dropna().astype(str).unique())
        st.markdown("<div class='navy-text small-note'>Choose an operator account below to populate the account view, contacts, top wells, and alert tables.</div>", unsafe_allow_html=True)
        selected_operator = st.selectbox("Select operator account", operators, key="operator_account_select")
        op_wt, op_alerts, op_contacts = operator_view_tables(selected_operator)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Modeled wells", f"{len(op_wt):,}")
        m2.metric("Actionable alerts", f"{len(op_alerts):,}")
        m3.metric("Risk-adj. annual GM", f"${pd.to_numeric(op_wt.get('risk_adjusted_annual_gm', pd.Series(dtype=float)), errors='coerce').fillna(0).sum():,.0f}")
        m4.metric("Avg BOPD", f"{pd.to_numeric(op_wt.get('current_bopd', pd.Series(dtype=float)), errors='coerce').mean():,.0f}" if not op_wt.empty else "0")
        m5.metric("Contacts", f"{len(op_contacts):,}")

        st.markdown("#### Account timing buckets")
        if not op_wt.empty and "days_to_transition" in op_wt.columns:
            d = pd.to_numeric(op_wt["days_to_transition"], errors="coerce")
            bucket_df = pd.DataFrame([
                {"bucket": "0-30 days", "wells": int(d.between(0, 30, inclusive='both').sum())},
                {"bucket": "31-90 days", "wells": int(d.between(31, 90, inclusive='both').sum())},
                {"bucket": "91-180 days", "wells": int(d.between(91, 180, inclusive='both').sum())},
                {"bucket": "181-365 days", "wells": int(d.between(181, 365, inclusive='both').sum())},
                {"bucket": ">365 days / none", "wells": int((d > 365).sum() + d.isna().sum())},
            ])
            st.dataframe(bucket_df, use_container_width=True, hide_index=True)

        sales_cols = ["basin", "well_name", "api", "current_bopd", "current_stage", "next_stage", "days_to_transition", "next_transition_date", "recommended_lift", "equipment_product", "next_stage_recommended_lift", "next_stage_equipment_product", "risk_adjusted_annual_gm", "bbl_bopd_confidence", "forecast_confidence", "priority_bucket", "priority_reason"]
        st.markdown("#### Top wells to discuss")
        st.dataframe(format_percent_columns_for_display(op_wt[[c for c in sales_cols if c in op_wt.columns]].head(100)), use_container_width=True, height=420)
        st.markdown("#### Top alerts for this operator")
        if op_alerts.empty:
            st.info("No actionable alerts for this operator under current timing rules.")
        else:
            st.dataframe(format_percent_columns_for_display(op_alerts[[c for c in sales_cols + ["contact_name", "email", "phone"] if c in op_alerts.columns]].head(100)), use_container_width=True, height=360)
        st.markdown("#### Contacts")
        if op_contacts.empty:
            st.info("No contacts matched to this operator yet.")
        else:
            st.dataframe(op_contacts, use_container_width=True, height=260)

        sales_bytes = export_sales_package_for_operator(op_wt, op_alerts, op_contacts, selected_operator, st.session_state.settings)
        st.download_button(
            "Download sales package for selected operator",
            sales_bytes,
            f"{selected_operator[:40].replace('/', '-').replace(' ', '_')}_sales_package.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            key="operator_account_sales_export",
        )


if page == page_labels[8]:
    section_header("Single Well DCA", "Tune decline assumptions and inspect forecasted lift method changes for one well.")

    with st.expander("Global DCA model settings and basin reference", expanded=False):
        st.markdown("""
        <div class="callout-blue">
        These settings affect the full model when you rebuild. The selected-well controls farther down only change the chart you are viewing.
        Basin reference values are used first by basin; fallback values are only used when basin values are missing.
        </div>
        """, unsafe_allow_html=True)

        s = st.session_state.settings
        d1, d2, d3, d4 = st.columns(4)
        methods = ["Auto Smart Arps", "Exponential", "Harmonic", "Hyperbolic", "Modified Arps", "Tail Fit Adjusted", "Fallback Decline"]
        s["forecast_method"] = d1.selectbox("Default decline model", methods, index=methods.index(s["forecast_method"]) if s["forecast_method"] in methods else 4, key="dca_global_default_model")
        s["default_annual_decline"] = d1.number_input("Fallback Di annual", value=float(s["default_annual_decline"]), step=0.01, key="dca_global_fallback_di")
        s["default_b_factor"] = d2.number_input("Fallback b exponent", value=float(s["default_b_factor"]), step=0.05, key="dca_global_fallback_b")
        s["terminal_annual_decline"] = d2.number_input("Terminal annual decline", value=float(s["terminal_annual_decline"]), step=0.01, key="dca_global_terminal")
        s["min_annual_decline"] = d3.number_input("Min Di annual", value=float(s["min_annual_decline"]), step=0.01, key="dca_global_min_di")
        s["max_annual_decline"] = d3.number_input("Max Di annual", value=float(s["max_annual_decline"]), step=0.01, key="dca_global_max_di")
        s["allow_growth_forecast"] = d4.checkbox("Allow growth forecast", value=bool(s["allow_growth_forecast"]), key="dca_global_allow_growth", help="Normally off. When off, forecasts cannot increase above current BOPD.")
        s["tail_fit_enabled"] = d4.checkbox("Use historical tail fit blend", value=bool(s["tail_fit_enabled"]), key="dca_global_tail_fit", help="When on, blends basin Di with a Di solved toward historical tail BOPD.")
        st.session_state.settings = s

        st.markdown("#### Historical tail fit settings")
        t1, t2, t3, t4 = st.columns(4)
        s["tail_fit_weight"] = t1.number_input("Tail influence on Di", value=float(s["tail_fit_weight"]), min_value=0.0, max_value=1.0, step=0.05, key="dca_tail_weight", help="0 = basin Di only, 1 = tail-implied Di only.")
        s["tail_fit_target_months"] = t1.number_input("Assumed months to reach tail", value=float(s["tail_fit_target_months"]), step=6.0, key="dca_tail_months")
        s["tail_fit_start_bopd"] = t2.number_input("Historical tail upper BOPD", value=float(s["tail_fit_start_bopd"]), step=25.0, key="dca_tail_upper")
        s["tail_fit_end_bopd"] = t2.number_input("Historical tail lower BOPD", value=float(s["tail_fit_end_bopd"]), step=10.0, key="dca_tail_lower")
        s["tail_fit_min_count"] = t3.number_input("Min same-basin tail wells", value=int(s["tail_fit_min_count"]), step=1, key="dca_tail_min_count")
        s["tail_fit_fallback_bopd"] = t4.number_input("Fallback tail rate", value=float(s["tail_fit_fallback_bopd"]), step=10.0, key="dca_tail_fallback")
        st.session_state.settings = s

        st.markdown("#### Basin reference")
        st.session_state.basin_reference = st.data_editor(st.session_state.basin_reference, num_rows="dynamic", use_container_width=True, height=360, key="dca_basin_reference_editor")
        export_table_button(st.session_state.basin_reference, "basin_reference.csv", "basin_reference_download")

        if st.button("Rebuild model with DCA settings", type="primary", key="dca_global_rebuild", disabled=not raw_upload_available()):
            build_model()
            st.success("DCA settings applied and model rebuilt.")
            st.rerun()

    wt = st.session_state.well_tracker
    if wt.empty:
        st.info("Build the model first.")
    else:
        c1, c2, c3 = st.columns(3)
        op = c1.text_input("Operator", key="single_op")
        basin = c2.text_input("Basin", key="single_basin")
        well = c3.text_input("Well/API", key="single_well")
        view = wt
        if op:
            view = view[view["operator"].astype(str).str.contains(op, case=False, na=False)]
        if basin:
            view = view[view["basin"].astype(str).str.contains(basin, case=False, na=False)]
        if well:
            view = view[view["well_name"].astype(str).str.contains(well, case=False, na=False) | view["api"].astype(str).str.contains(well, case=False, na=False)]
        st.write(f"{len(view):,} matching wells")
        options = view.head(250).index.tolist()
        if not options:
            st.warning("No matching wells.")
        else:
            selected = st.selectbox("Select well", options, format_func=lambda i: f"{wt.loc[i,'well_name']} | {wt.loc[i,'api']} | {wt.loc[i,'operator']}")
            row = wt.loc[selected]

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Current BOPD", f"{row['current_bopd']:,.1f}")
            c2.metric("Current stage", str(row["current_stage"]))
            c3.metric("Next stage", str(row.get("next_stage", "")))
            c4.metric("BOPD confidence used", f"{row['bbl_bopd_confidence']:.2%}")
            c5.metric("Total confidence info", f"{row['total_confidence']:.2%}")
            c6.metric("Risk-adj. GM", f"${row['risk_adjusted_annual_gm']:,.0f}")

            st.markdown(
                badge(f"Current stage: {row['current_stage']}", stage_color(row['current_stage'])) +
                badge(f"Recommended: {row['recommended_lift']}", "blue") +
                badge(f"Priority: {row.get('priority_bucket', 'N/A')}", priority_color(row.get('priority_bucket', ''))),
                unsafe_allow_html=True,
            )


            with st.expander("DCA controls for this chart", expanded=True):
                cc1, cc2, cc3, cc4, cc5 = st.columns(5)
                methods = ["Auto Smart Arps", "Exponential", "Harmonic", "Hyperbolic", "Modified Arps", "Tail Fit Adjusted", "Fallback Decline"]
                method = cc1.selectbox("Decline model", methods, index=methods.index(st.session_state.settings["forecast_method"]) if st.session_state.settings["forecast_method"] in methods else 4, key="single_decline_model")

                di = cc2.number_input("Di annual", value=safe_float(row.get("di_annual_used", np.nan), st.session_state.settings["default_annual_decline"]), step=0.01, key="single_di_annual")

                if method in ["Exponential", "Fallback Decline"]:
                    b_default = 0.0
                    b_disabled = True
                    b_help = "Exponential decline does not use b. It is forced to 0."
                elif method == "Harmonic":
                    b_default = 1.0
                    b_disabled = True
                    b_help = "Harmonic decline is the b=1 case."
                else:
                    b_default = safe_float(row.get("b_factor_used", np.nan), st.session_state.settings["default_b_factor"])
                    b_disabled = False
                    b_help = "Hyperbolic/Modified Arps use b to control curve flattening."
                b = cc3.number_input("b exponent", value=b_default, step=0.05, key=f"single_b_exponent_{method.replace(' ', '_')}", disabled=b_disabled, help=b_help)

                terminal = cc4.number_input("Terminal annual decline", value=safe_float(st.session_state.settings["terminal_annual_decline"], 0.10), step=0.01, key=f"single_terminal_decline_{method.replace(' ', '_')}", help="Mainly affects Modified Arps / Tail Fit Adjusted. It is shown for consistency across models.")
                fmonths = cc5.number_input("Forecast months", value=int(st.session_state.settings["forecast_months"]), min_value=1, max_value=600, step=12, key="single_forecast_months")

                wc_source = "reported water cut" if bool(row.get("water_data_available", False)) else "missing-water assumption"
                wc_default = safe_float(row.get("current_water_cut", np.nan), st.session_state.settings.get("missing_water_cut_assumption", 0.20))
                if not bool(row.get("water_data_available", False)):
                    wc_default = safe_float(st.session_state.settings.get("missing_water_cut_assumption", 0.20), 0.20)
                water_cut_override = st.slider("Water cut used in this chart", min_value=0.0, max_value=0.95, value=float(min(max(wc_default, 0.0), 0.95)), step=0.01, key="single_water_cut_override", help=f"Default source: {wc_source}. If uploaded water volumes exist, the app calculates water cut by well. If missing, this slider is the assumption.")
                st.session_state.settings["missing_water_cut_assumption"] = water_cut_override if not bool(row.get("water_data_available", False)) else st.session_state.settings.get("missing_water_cut_assumption", 0.20)
                st.caption(f"Water cut source: {wc_source}. If the raw upload has no water volumes for this well, water cut cannot be calculated directly and this assumption is used. Liquid = oil + estimated water.")

            row_for_chart = row.copy()
            row_for_chart["chart_water_cut_override"] = water_cut_override
            forecast = plot_single_well(row_for_chart, method, di, b, terminal, fmonths)

            eur = float(forecast["forecast_cum_oil_bbl"].iloc[-1]) if not forecast.empty else 0.0
            st.subheader("Estimated EUR")
            st.markdown(f"<div class='navy-text' style='font-size:42px; font-weight:700; margin-top:-12px; color:#ffffff !important;'>{eur:,.0f} bbl</div>", unsafe_allow_html=True)

            transition_points = build_lift_transition_points(forecast)
            st.subheader("Lift Transition Points")
            if transition_points.empty:
                st.markdown("<div class='navy-text'>No lift method switches within the selected forecast period.</div>", unsafe_allow_html=True)
            else:
                for _, point in transition_points.iterrows():
                    st.markdown(f"<div class='navy-text'>Month {int(point['month'])}: Switch to {point['lift_method']}</div>", unsafe_allow_html=True)

            st.subheader("Forecast Table")
            table_cols = ["month", "date", "forecast_bopd", "forecast_glr_scf_bbl", "forecast_cum_oil_bbl", "lift_method", "equipment_product"]
            single_forecast_table = forecast[[c for c in table_cols if c in forecast.columns]].rename(columns={
                "month": "Time (months)",
                "forecast_bopd": "Rate",
                "forecast_glr_scf_bbl": "GLR",
                "forecast_cum_oil_bbl": "Cumulative",
                "lift_method": "Lift Method",
                "equipment_product": "Equipment",
            })
            export_table_button(single_forecast_table, "single_well_forecast_table.csv", "single_well_forecast_table_download")
            st.dataframe(
                format_percent_columns_for_display(single_forecast_table.head(int(fmonths) + 1)),
                use_container_width=True,
                height=380,
            )

            with st.expander("Combined model average timing", expanded=True):
                th = safe_float(row.get("next_transition_threshold_bopd", np.nan), np.nan)
                q_now = safe_float(row.get("current_bopd", 0), 0)
                include_tail_avg = st.checkbox(
                    "Include Tail Fit in average when support is available",
                    value=False,
                    key="single_include_tail_average",
                    help="Off by default. Tail Fit can improve late-life behavior when basin support is strong, but it can bias the average if support is weak."
                )
                if np.isfinite(th) and th > 0 and q_now > th:
                    exp_m = months_to_threshold(pd.Series([q_now]), th, pd.Series([di]), pd.Series([0.0]), "Exponential", terminal, int(fmonths)).iloc[0]
                    harm_m = months_to_threshold(pd.Series([q_now]), th, pd.Series([di]), pd.Series([1.0]), "Harmonic", terminal, int(fmonths)).iloc[0]
                    mod_m = months_to_threshold(pd.Series([q_now]), th, pd.Series([di]), pd.Series([b]), "Modified Arps", terminal, int(fmonths)).iloc[0]
                    vals = pd.Series([exp_m, harm_m, mod_m], index=["Exponential", "Harmonic", "Modified Arps"]).dropna()
                    tail_support = safe_float(row.get("tail_support_count", 0), 0)
                    tail_min = safe_float(st.session_state.settings.get("tail_fit_min_count", 5), 5)
                    if include_tail_avg and tail_support >= tail_min:
                        tail_di = safe_float(row.get("tail_fit_di_annual", di), di)
                        tail_m = months_to_threshold(pd.Series([q_now]), th, pd.Series([tail_di]), pd.Series([b]), "Tail Fit Adjusted", terminal, int(fmonths)).iloc[0]
                        if pd.notna(tail_m):
                            vals.loc["Tail Fit Adjusted"] = tail_m
                    elif include_tail_avg:
                        st.caption(f"Tail Fit not included because support count ({tail_support:.0f}) is below the minimum ({tail_min:.0f}).")
                    if not vals.empty:
                        avg_m = vals.mean()
                        st.metric("Average months to next lift transition", f"{avg_m:.1f}")
                        st.caption("Math: average months = mean(valid model months). Tail Fit is optional because it should only be used when historical support is strong.")
                        st.dataframe(pd.DataFrame({"model": vals.index, "months_to_transition": vals.values}), use_container_width=True, hide_index=True)
                    else:
                        st.info("No model crosses the next threshold inside the selected forecast horizon.")
                else:
                    st.info("This well does not have a valid future threshold for a combined model average.")


if page == page_labels[9]:
    section_header("Well Location", "Filter uploaded wells and show matched coordinates on an interactive satellite map.")

    if st.session_state.well_tracker.empty:
        st.info("Build the model first. The map uses the uploaded/model wells and automatically applies available API→location sources.")
    else:
        embedded_cache = load_embedded_rrc_location_cache()

        # Start with packaged/uploaded location sources.
        combined_locations = combine_location_sources(st.session_state.location_data, st.session_state.rrc_location_data, embedded_cache)
        wt_base = apply_location_data(st.session_state.well_tracker, combined_locations)
        all_clean = clean_coordinate_frame(wt_base)
        if "api_state_guess" not in all_clean.columns and "api" in all_clean.columns:
            all_clean["api_state_guess"] = all_clean["api"].apply(api_state_guess)

        with st.expander("Map filters", expanded=True):
            f1, f2, f3, f4 = st.columns(4)
            op_filter = f1.text_input("Operator", key="simple_map_operator", placeholder="Example: EOG")
            basin_filter = f2.text_input("Basin", key="simple_map_basin", placeholder="Example: DELAWARE")
            well_filter = f3.text_input("Well/API", key="simple_map_well", placeholder="Well name or API")
            stage_options = sorted(all_clean["current_stage"].dropna().astype(str).unique()) if not all_clean.empty and "current_stage" in all_clean else []
            stage_filter = f4.multiselect("Stage", stage_options, key="simple_map_stage")
            max_pins = st.selectbox("Max pins shown", [100, 250, 500, 750, 1000, 1500, 2500], index=3, key="simple_map_max_pins")
            auto_lookup = st.checkbox("Auto lookup missing New Mexico / North Dakota API coordinates", value=False, key="map_auto_public_lookup", help="Uses public state GIS APIs for filtered wells. Texas uses the packaged RRC cache.")

        filtered_prelookup = apply_location_filters(all_clean, op_filter, basin_filter, well_filter, stage_filter)
        missing_prelookup = filtered_prelookup[~filtered_prelookup.get("coordinate_valid", pd.Series(False, index=filtered_prelookup.index))].copy()

        public_locations = pd.DataFrame()
        lookup_note = ""
        if auto_lookup and not missing_prelookup.empty and "api" in missing_prelookup.columns:
            missing_apis = tuple(missing_prelookup["api"].dropna().astype(str).unique().tolist())
            # Only source prefixes currently supported online.
            supported = [a for a in missing_apis if api_prefix_code(a) in {"30", "33"}]
            if supported:
                lookup_batch = supported[:6000]
                with st.spinner(f"Looking up {len(lookup_batch):,} missing NM/ND API locations from public GIS services..."):
                    public_locations = lookup_public_api_locations(tuple(lookup_batch), max_apis=6000)
                if not public_locations.empty:
                    combined_locations = combine_location_sources(st.session_state.location_data, st.session_state.rrc_location_data, embedded_cache, public_locations)
                    wt_base = apply_location_data(st.session_state.well_tracker, combined_locations)
                    all_clean = clean_coordinate_frame(wt_base)
                    if "api_state_guess" not in all_clean.columns and "api" in all_clean.columns:
                        all_clean["api_state_guess"] = all_clean["api"].apply(api_state_guess)
                    lookup_note = f"Public API lookup added {len(public_locations):,} NM/ND coordinate matches."
                else:
                    lookup_note = "Public API lookup ran but returned no NM/ND matches. This can happen if the public GIS service is unavailable or the API format differs."
            else:
                lookup_note = "No supported NM/ND APIs found in the current filter. Texas uses the packaged cache; other states need another source."

        filtered_all = apply_location_filters(all_clean, op_filter, basin_filter, well_filter, stage_filter)
        view = filtered_all[filtered_all["coordinate_valid"]].copy()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Filtered wells", f"{len(filtered_all):,}")
        m2.metric("Mapped wells", f"{len(view):,}")
        m3.metric("Missing coordinates", f"{len(filtered_all)-len(view):,}")
        m4.metric("TX/NM/ND matches", f"{len(embedded_cache) + (len(public_locations) if isinstance(public_locations, pd.DataFrame) else 0):,}")

        if lookup_note:
            if "added" in lookup_note.lower():
                st.success(lookup_note)
            else:
                st.info(lookup_note)

        st.caption("Map sources: uploaded lat/long when present, packaged Texas RRC API cache, and optional live public GIS lookup for New Mexico and North Dakota filtered wells.")

        if not filtered_all.empty and "api" in filtered_all.columns:
            prefix_summary = filtered_all.copy()
            prefix_summary["api_prefix"] = prefix_summary["api"].apply(api_prefix_code)
            prefix_summary["state_guess"] = prefix_summary["api"].apply(api_state_guess)
            prefix_summary["mapped"] = prefix_summary["coordinate_valid"].astype(bool)
            prefix_summary = prefix_summary.groupby(["api_prefix", "state_guess"], dropna=False).agg(
                well_count=("api", "count"),
                mapped_wells=("mapped", "sum"),
            ).reset_index().sort_values("well_count", ascending=False)
        else:
            prefix_summary = pd.DataFrame()

        if view.empty:
            st.info("Exact pins were not found for this filter yet, so an approximate basin/operator map is shown below.")
            approximate_centers = {
                "DELAWARE": (31.75, -103.45), "MIDLAND": (31.95, -101.95), "WILLISTON": (47.8, -103.3),
                "DENVER-JULESBURG": (40.25, -104.7), "ANADARKO": (35.5, -98.2), "UINTA": (40.1, -109.5),
                "WESTERN GULF": (29.2, -95.7), "POWDER RIVER": (43.5, -106.0), "EAGLE FORD": (28.7, -98.5),
            }
            approx = filtered_all.copy()
            if "basin" in approx.columns and not approx.empty:
                approx["_center"] = approx["basin"].astype(str).str.upper().map(approximate_centers)
                approx = approx[approx["_center"].notna()].copy()
                if not approx.empty:
                    approx["latitude"] = approx["_center"].apply(lambda x: x[0])
                    approx["longitude"] = approx["_center"].apply(lambda x: x[1])
                    grouped = approx.groupby(["basin", "operator"], dropna=False).agg(
                        latitude=("latitude", "mean"),
                        longitude=("longitude", "mean"),
                        wells=("api", "count"),
                        avg_bopd=("current_bopd", "mean"),
                    ).reset_index()
                    st.caption("Approximate view is grouped by basin/operator and is not a substitute for exact well coordinates.")
                    if folium is None or st_folium is None:
                        st.map(grouped.rename(columns={"latitude":"lat", "longitude":"lon"}), latitude="lat", longitude="lon", size="wells")
                    else:
                        fmap = folium.Map(location=[float(grouped["latitude"].mean()), float(grouped["longitude"].mean())], zoom_start=5, tiles=None)
                        folium.TileLayer(
                            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                            attr="Esri",
                            name="Satellite",
                            overlay=False,
                            control=True,
                        ).add_to(fmap)
                        for _, r in grouped.head(int(max_pins)).iterrows():
                            popup = f"<b>{r.get('operator','')}</b><br>{r.get('basin','')}<br>Wells: {int(r.get('wells',0)):,}<br>Avg BOPD: {float(r.get('avg_bopd',0) or 0):,.0f}"
                            folium.CircleMarker(
                                location=[float(r["latitude"]), float(r["longitude"])],
                                radius=max(6, min(24, 4 + np.sqrt(float(r.get("wells", 1) or 1)))),
                                popup=popup,
                                color="#0b70b7",
                                fill=True,
                                fill_opacity=0.65,
                            ).add_to(fmap)
                        st_folium(fmap, use_container_width=True, height=760, returned_objects=[])
                else:
                    if not prefix_summary.empty:
                        st.dataframe(prefix_summary, use_container_width=True, hide_index=True, height=200)
                    cols = [c for c in ["operator", "basin", "well_name", "api", "api_state_guess", "latitude", "longitude", "coordinate_issue"] if c in filtered_all.columns]
                    if cols:
                        st.dataframe(filtered_all[cols].head(250), use_container_width=True, height=320)
            else:
                if not prefix_summary.empty:
                    st.dataframe(prefix_summary, use_container_width=True, hide_index=True, height=200)
                cols = [c for c in ["operator", "basin", "well_name", "api", "api_state_guess", "latitude", "longitude", "coordinate_issue"] if c in filtered_all.columns]
                if cols:
                    st.dataframe(filtered_all[cols].head(250), use_container_width=True, height=320)
        else:
            if not prefix_summary.empty:
                with st.expander("Filtered well map coverage by API prefix / state", expanded=False):
                    st.dataframe(prefix_summary, use_container_width=True, hide_index=True)
            select_df = view.copy()
            select_df["_map_label"] = select_df.apply(well_map_label, axis=1)
            selected_label = st.selectbox("Highlight one well", [""] + select_df["_map_label"].head(5000).tolist(), key="simple_map_selected")
            if folium is None or st_folium is None:
                st.map(view.rename(columns={"latitude":"lat", "longitude":"lon"}), latitude="lat", longitude="lon", size=18)
            else:
                fmap = build_folium_well_map(view, int(max_pins), selected_label)
                st_folium(fmap, use_container_width=True, height=820, returned_objects=[])
            export_cols = [c for c in ["operator","basin","well_name","api","api_state_guess","latitude","longitude","current_bopd","current_stage","recommended_lift","equipment_product","days_to_transition","risk_adjusted_annual_gm","location_source"] if c in view.columns]
            export_table_button(view[export_cols], "filtered_mapped_wells.csv", "simple_map_export", "Download filtered mapped wells")


if page == page_labels[10]:
    section_header("Export", "Download the model outputs to Excel or CSV for review and sharing.")
    if st.session_state.well_tracker.empty:
        st.info("Build the model first.")
    else:
        if st.button("Prepare full Excel export"):
            export_bytes = export_workbook(st.session_state.well_tracker, st.session_state.alerts, st.session_state.operator_tam, st.session_state.settings, st.session_state.basin_reference, st.session_state.stage_thresholds, st.session_state.lift_rules, st.session_state.product_economics, st.session_state.contacts)
            st.download_button("Download Excel workbook", export_bytes, "lift_transition_alerts_export_v6_4.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
        st.download_button("Download Alerts CSV", st.session_state.alerts.to_csv(index=False).encode("utf-8"), "lift_transition_alerts.csv", "text/csv")
        st.download_button("Download Well Tracker CSV", st.session_state.well_tracker.to_csv(index=False).encode("utf-8"), "well_tracker.csv", "text/csv")

        st.markdown("### Sales export by operator")
        op_list = sorted([x for x in st.session_state.well_tracker["operator"].dropna().astype(str).unique() if x.strip() and x.strip().upper() not in ["N/A", "NA", "NONE"]]) if "operator" in st.session_state.well_tracker.columns else []
        if op_list:
            st.markdown("<div class='navy-text small-note'>Select an operator first. The sales package will be built only for that selected operator.</div>", unsafe_allow_html=True)
            op_export = st.selectbox("Operator for sales package", op_list, key="sales_export_operator_select")
            op_wt, op_alerts, op_contacts = operator_view_tables(op_export)
            p1, p2, p3 = st.columns(3)
            p1.metric("Selected operator wells", f"{len(op_wt):,}")
            p2.metric("Selected operator alerts", f"{len(op_alerts):,}")
            p3.metric("Contacts", f"{len(op_contacts):,}")
            sales_bytes = export_sales_package_for_operator(
                st.session_state.well_tracker,
                st.session_state.alerts,
                st.session_state.contacts,
                op_export,
                st.session_state.settings,
            )
            clean_name = re.sub(r"[^A-Za-z0-9_-]+", "_", op_export[:40]).strip("_") or "operator"
            st.download_button(
                f"Download {op_export} sales package",
                sales_bytes,
                f"{clean_name}_sales_package.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                key=f"export_tab_sales_package_{clean_name}",
            )



if page == page_labels[11]:
    section_header("Manual Model", "Single-well decision engine plus optional small-table batch modeling.")
    st.markdown('<div class="color-band"><b>Use case:</b> quick one-off modeling when you want to test a well manually instead of uploading the full production dataset.</div>', unsafe_allow_html=True)

    def manual_recommend_lift(rate, glr, oil_price, operating_cost, req_margin, plunger_th, gl_th, hpgl_th, esp_th):
        net = oil_price - operating_cost
        if rate >= esp_th and net >= req_margin:
            return "ESP", "ESP", "ESP candidate / high-rate"
        if rate >= hpgl_th and net >= req_margin and glr >= 400:
            return "HPGL", "HPGL", "HPGL candidate"
        if rate >= gl_th:
            return "Conventional Gas Lift", "Gas Lift", "Gas Lift range"
        if rate >= plunger_th:
            return "Plunger Lift", "Plunger Lift", "Plunger / late-life range"
        return "End-of-Life Review", "Review", "End-of-Life / review"

    with st.expander("Single-well inputs", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        manual_well = c1.text_input("Well name", value="", key="manual_single_well_name", placeholder="Optional")
        q0 = c1.number_input("Production Rate (BOPD)", min_value=0.0, value=0.0, step=25.0, key="manual_q0")
        glr = c2.number_input("GLR (scf/bbl)", min_value=0.0, value=0.0, step=100.0, key="manual_glr")
        oil_price = c3.number_input("Oil Price ($/bbl)", min_value=0.0, value=float(st.session_state.settings.get("oil_price", 0.0)), step=0.5, key="manual_oil_price")
        operating_cost = c4.number_input("Operating Cost ($/bbl)", min_value=0.0, value=float(st.session_state.settings.get("operating_cost_per_bbl", 0.0)), step=0.5, key="manual_op_cost")

        c5, c6, c7, c8 = st.columns(4)
        req_margin = c5.number_input("Required Margin ($/bbl)", min_value=0.0, value=float(st.session_state.settings.get("required_margin_per_bbl", 0.0)), step=1.0, key="manual_req_margin")
        di0 = c6.number_input("Di annual", min_value=0.0, max_value=0.99, value=0.65, step=0.05, key="manual_di")
        b0 = c7.number_input("b exponent", min_value=0.0, max_value=2.0, value=0.90, step=0.05, key="manual_b")
        terminal = c8.number_input("Terminal annual decline", min_value=0.0, max_value=0.99, value=0.10, step=0.01, key="manual_terminal")

        t1, t2, t3, t4, t5 = st.columns(5)
        plunger_th = t1.number_input("Plunger threshold", min_value=0.0, value=300.0, step=25.0, key="manual_plunger_th")
        gl_th = t2.number_input("Gas Lift threshold", min_value=0.0, value=500.0, step=25.0, key="manual_gl_th")
        hpgl_th = t3.number_input("HPGL threshold", min_value=0.0, value=800.0, step=25.0, key="manual_hpgl_th")
        esp_th = t4.number_input("ESP threshold", min_value=0.0, value=2000.0, step=50.0, key="manual_esp_th")
        forecast_months = t5.number_input("Forecast months", min_value=1, max_value=600, value=240, step=12, key="manual_forecast_months")

    if q0 <= 0:
        st.info("Enter a production rate to calculate recommendation, stage, transition timing, and curves.")
    else:
        lift_name, equip, stage = manual_recommend_lift(q0, glr, oil_price, operating_cost, req_margin, plunger_th, gl_th, hpgl_th, esp_th)
        net_margin = oil_price - operating_cost
        lower_thresholds = [x for x in [esp_th, hpgl_th, gl_th, plunger_th] if x < q0 and x > 0]
        next_threshold = max(lower_thresholds) if lower_thresholds else np.nan

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Recommended lift", lift_name)
        m2.metric("Lifecycle stage", stage)
        m3.metric("Net margin", f"${net_margin:,.2f}/bbl")
        m4.metric("Next threshold", f"{next_threshold:,.0f} BOPD" if pd.notna(next_threshold) else "None")

        months = np.arange(0, int(forecast_months) + 1)
        fig = go.Figure()
        method_months = {}
        for method, bf in [("Exponential", 0.0), ("Harmonic", 1.0), ("Modified Arps", b0)]:
            y = arps_rate(q0, months, di0, bf, method, terminal)
            fig.add_trace(go.Scatter(x=months, y=y, mode="lines", name=method))
            if pd.notna(next_threshold):
                method_months[method] = months_to_threshold(pd.Series([q0]), next_threshold, pd.Series([di0]), pd.Series([bf]), method, terminal, int(forecast_months)).iloc[0]
        if pd.notna(next_threshold):
            fig.add_hline(y=float(next_threshold), line_dash="dash", annotation_text="Next threshold")
        fig.update_layout(title=f"Manual forecast: {manual_well or 'Manual well'}", xaxis_title="Months", yaxis_title="BOPD", height=520)
        st.plotly_chart(fig, use_container_width=True)

        if method_months:
            mt = pd.DataFrame({"model": list(method_months.keys()), "months_to_transition": list(method_months.values())}).dropna()
            if not mt.empty:
                st.metric("Average months to next transition", f"{mt['months_to_transition'].mean():.1f}")
                st.dataframe(mt, use_container_width=True, hide_index=True)

    with st.expander("Optional batch upload", expanded=False):
        st.caption("Upload a small CSV/XLSX with columns: well_name, current_bopd, glr, di_annual, b_factor, terminal_decline, threshold_bopd, oil_price, operating_cost.")
        manual_file = st.file_uploader("Upload manual model inputs", type=["csv", "xlsx", "xlsm"], key="manual_model_file")
        if manual_file is None:
            template = pd.DataFrame(columns=["well_name", "current_bopd", "glr", "di_annual", "b_factor", "terminal_decline", "threshold_bopd", "oil_price", "operating_cost"])
            st.dataframe(template, use_container_width=True, hide_index=True)
        else:
            dfm = read_uploaded_file(manual_file)
            dfm.columns = [str(c).strip().lower().replace(" ", "_") for c in dfm.columns]
            for c in ["current_bopd", "glr", "di_annual", "b_factor", "terminal_decline", "threshold_bopd", "oil_price", "operating_cost"]:
                if c in dfm.columns:
                    dfm[c] = pd.to_numeric(dfm[c], errors="coerce")
            if "well_name" not in dfm.columns:
                dfm["well_name"] = [f"Manual Well {i+1}" for i in range(len(dfm))]
            if "current_bopd" not in dfm.columns or "threshold_bopd" not in dfm.columns:
                st.error("Manual model needs at least current_bopd and threshold_bopd.")
            else:
                s = st.session_state.settings
                current = pd.to_numeric(dfm["current_bopd"], errors="coerce")
                threshold = pd.to_numeric(dfm["threshold_bopd"], errors="coerce")
                di = pd.to_numeric(dfm.get("di_annual", s.get("default_annual_decline", 0.65)), errors="coerce").fillna(s.get("default_annual_decline", 0.65))
                bfac = pd.to_numeric(dfm.get("b_factor", s.get("default_b_factor", 0.9)), errors="coerce").fillna(s.get("default_b_factor", 0.9))
                term = float(s.get("terminal_annual_decline", 0.10))
                dfm["exp_months_to_threshold"] = months_to_threshold(current, threshold, di, 0.0, "Exponential", term, int(s.get("forecast_months", 240)))
                dfm["harmonic_months_to_threshold"] = months_to_threshold(current, threshold, di, 1.0, "Harmonic", term, int(s.get("forecast_months", 240)))
                dfm["modified_arps_months_to_threshold"] = months_to_threshold(current, threshold, di, bfac, "Modified Arps", term, int(s.get("forecast_months", 240)))
                dfm["avg_months_to_threshold"] = dfm[["exp_months_to_threshold", "harmonic_months_to_threshold", "modified_arps_months_to_threshold"]].mean(axis=1)
                temp = pd.DataFrame({"current_bopd": current, "current_glr": pd.to_numeric(dfm.get("glr", 0), errors="coerce").fillna(0)})
                try:
                    rec = recommend_lift_vectorized(temp, s, st.session_state.lift_rules)
                    dfm["recommended_lift"] = rec["recommended_lift"]
                    dfm["equipment_product"] = rec["equipment_product"]
                except Exception:
                    dfm["recommended_lift"] = "Review"
                    dfm["equipment_product"] = "Review"
                st.dataframe(dfm, use_container_width=True, height=420)
                export_table_button(dfm, "manual_model_results.csv", "manual_model_export", "Download manual model results")


if page == page_labels[12]:
    section_header("Calculations and Equations", "Full equation audit trail arranged in the same order as the app tabs.")

    with st.expander("1. Upload Data / Standardization", expanded=True):
        st.markdown("""
        **Mapped fields:** API, well name, operator, basin, county/state, completion date, cumulative oil, cumulative gas, cumulative water, and optional current BOPD.

        `months_producing = (analysis_date - completion_date) / days_per_month`

        `period_avg_BOPD = cumulative_oil_bbl / (period_months × days_per_month)`

        `current_BOPD = uploaded_current_BOPD if available, otherwise DCA-estimated current rate`
        """)

    with st.expander("2. Data Quality / Backtesting", expanded=True):
        st.markdown("""
        **Backtesting test:** use early production to forecast a later rate, then compare it to actual later production.

        `q3_avg_BOPD = first_3_month_oil / (3 × days_per_month)`

        `actual_month12_trailing_BOPD = (first_12_month_oil - first_9_month_oil) / (3 × days_per_month)`

        `error_BOPD = predicted_month12_BOPD - actual_month12_trailing_BOPD`

        `abs_error_BOPD = ABS(error_BOPD)`

        `well_level_abs_percent_error = abs_error_BOPD / actual_month12_trailing_BOPD`

        **Interpretation:** positive `error_BOPD` = over-forecast. Negative `error_BOPD` = under-forecast.
        """)

    with st.expander("3. Assumptions / Scenarios", expanded=True):
        st.markdown("""
        **Scenario cases change:** oil price, gas price, operating cost, required margin, confidence cap, and variance scale.

        `net_margin_per_bbl = oil_price - operating_cost_per_bbl`

        `gas_revenue = gas_MCF × gas_price`

        `oil_revenue = oil_BBL × oil_price`

        Conservative case lowers price assumptions and raises the hurdle. Aggressive case raises price assumptions and lowers the hurdle.
        """)

    with st.expander("4. Decline Curve Forecasting", expanded=True):
        st.markdown("""
        **Exponential decline**

        `q(t) = q_i × e^(-D_i × t)`

        **Hyperbolic / Modified Arps**

        `q(t) = q_i / (1 + b × D_i × t)^(1 / b)`

        **Harmonic decline**

        `q(t) = q_i / (1 + D_i × t)`

        **Cumulative production approximation from monthly rates**

        `monthly_oil_BBL = forecast_BOPD × days_per_month`
        """)

    with st.expander("5. Stage / Lift Timing", expanded=True):
        st.markdown("""
        `current_stage = BOPD threshold bucket containing current_BOPD`

        `next_transition_threshold = lower BOPD threshold for the next lifecycle stage`

        `months_to_transition = first month where forecast_BOPD <= next_transition_threshold`

        `next_transition_date = analysis_date + months_to_transition × days_per_month`

        `lead_alert_date = next_transition_date - lead_time_months`

        `contact_date = lead_alert_date - sales_cycle_days`
        """)

    with st.expander("6. Lift Recommendation", expanded=True):
        st.markdown("""
        A lift rule is eligible when all of these are true:

        `current_BOPD >= min_BOPD`

        `current_BOPD <= max_BOPD`

        `current_GLR >= min_GLR`

        `current_GLR <= max_GLR`

        `net_margin_per_bbl >= min_margin_per_bbl`

        The app chooses the first eligible rule by `priority_rank`.
        """)

    with st.expander("7. Confidence / Variance", expanded=True):
        st.markdown("""
        **BOPD confidence** is the confidence used in economics, risk-adjusted margin, TAM, and the confidence portion of priority.

        **Total confidence** is still shown for diagnosis, but it is informational only.

        `BOPD_variance = min_variance + (1 - BOPD_confidence) × variance_scale`

        Variance here is an uncertainty proxy, not a true statistical variance from repeated field measurements.
        """)

    with st.expander("8. Alerts / Priority", expanded=True):
        st.markdown("""
        Alerts require a future contact date within the lookahead window or a near-term transition.

        `urgency_score = timing score from days_to_contact / days_to_transition`

        `priority_score = 100 × weighted_average(urgency, BOPD_confidence, economics_rank, stage_urgency)`

        `risk_adjusted_GM = annual_GM × BOPD_confidence × (1 - BOPD_variance)`

        End-of-Life wells at or below the editable BOPD cutoff are excluded from Alerts.
        """)

    with st.expander("9. Single Well DCA / Combined Model Average", expanded=True):
        st.markdown("""
        `combined_average_months = AVERAGE(valid Exponential months, Harmonic months, Modified Arps months)`

        Tail Fit is optional in the combined average because it should only be included when historical support is strong.

        `gas_MCFD = oil_BOPD × GLR / 1000`

        `liquid_BLPD = oil_BOPD + estimated_water_BWPD`

        `water_cut = water / (oil + water)` when water data exists.
        """)

    with st.expander("10. Well Location / Map", expanded=True):
        st.markdown("""
        `API_prefix = first two API digits`

        Texas API prefix `42` uses the packaged Texas RRC coordinate cache.

        New Mexico prefix `30` and North Dakota prefix `33` can use public GIS lookup when enabled.

        Rows map only when valid latitude/longitude are available.
        """)

    with st.expander("11. Sales Export", expanded=True):
        st.markdown("""
        Operator export filters the full model by selected operator, then sorts by:

        `days_to_transition ASC`

        `contact timing ASC`

        `current_BOPD DESC`

        `risk_adjusted_GM DESC`
        """)

