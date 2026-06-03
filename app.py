"""
NEPSE AlphaVector v2 — Enhanced Nepal Stock Exchange Analytics Platform
Modern UI · 60+ Indicators · 5-Model AI Ensemble · Smart Caching
"""

from __future__ import annotations

import datetime
import random
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as _components
import requests

import data_utils as du
from nepse_stocks import ALL_STOCKS, NEPSE_STOCKS, STOCK_SECTOR_MAP

# --------------------------------------------------------------------------- #
#  Page config                                                                 #
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="NEPSE AlphaVector",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
#  Fonts                                                                       #
# --------------------------------------------------------------------------- #

st.markdown("""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap">
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
#  CSS — dark/light theme tokens + advanced animations                        #
# --------------------------------------------------------------------------- #

st.markdown("""<style>

/* ═══════════════════════════════════════════════════════════
   THEME TOKENS
═══════════════════════════════════════════════════════════ */
:root, html[data-theme="dark"] {
    --bg-page:       #050810;
    --bg-sidebar:    #070b14;
    --bg-card:       #0c1422;
    --bg-card-hover: #111e30;
    --bg-glass:      rgba(12,20,34,0.82);
    --bg-input:      #0c1422;
    --border:        #182030;
    --border-hover:  #253a58;
    --border-glow:   rgba(0,229,160,0.25);
    --text-primary:  #eef4ff;
    --text-body:     #c8d6e8;
    --text-muted:    #7a96b8;
    --text-faint:    #3d5470;
    --text-sym:      #8ec8f0;
    --accent:        #00e5a0;
    --accent2:       #00b4ff;
    --accent-bg:     rgba(0,229,160,0.08);
    --accent-border: rgba(0,229,160,0.28);
    --up:            #00e5a0;
    --down:          #ff3d5a;
    --neutral:       #4a6080;
    --gold:          #f5a700;
    --blue:          #0088ff;
    --purple:        #a855f7;
    --info-bg:       rgba(0,140,255,0.06);
    --info-border:   rgba(0,140,255,0.18);
    --info-text:     #6a9abf;
    --plot-bg:       #070b14;
    --shadow-card:   0 4px 24px rgba(0,0,0,0.55);
    --shadow-glow:   0 0 20px rgba(0,229,160,0.12);
    --grad-accent:   linear-gradient(135deg, #00e5a0, #0088ff);
    --grad-down:     linear-gradient(135deg, #ff3d5a, #ff8c00);
    --scrollbar-bg:  #050810;
    --scrollbar-thumb: #182030;
}

html[data-theme="light"] {
    --bg-page:       #f2f5fb;
    --bg-sidebar:    #ffffff;
    --bg-card:       #ffffff;
    --bg-card-hover: #eef3fb;
    --bg-glass:      rgba(255,255,255,0.90);
    --bg-input:      #f7f9fd;
    --border:        #d8e2f0;
    --border-hover:  #a8bedc;
    --border-glow:   rgba(0,184,124,0.20);
    --text-primary:  #0a1628;
    --text-body:     #1c2d44;
    --text-muted:    #4a6080;
    --text-faint:    #8aa0be;
    --text-sym:      #1a3a6e;
    --accent:        #00b87c;
    --accent2:       #0066cc;
    --accent-bg:     rgba(0,184,124,0.07);
    --accent-border: rgba(0,184,124,0.28);
    --up:            #00924f;
    --down:          #d42040;
    --neutral:       #7090b0;
    --gold:          #a07000;
    --blue:          #0055cc;
    --purple:        #7c3aed;
    --info-bg:       rgba(0,80,200,0.04);
    --info-border:   rgba(0,80,200,0.16);
    --info-text:     #3a5a80;
    --plot-bg:       #ffffff;
    --shadow-card:   0 2px 14px rgba(0,0,0,0.07);
    --shadow-glow:   0 0 12px rgba(0,184,124,0.10);
    --grad-accent:   linear-gradient(135deg, #00b87c, #0066cc);
    --grad-down:     linear-gradient(135deg, #d42040, #e08000);
    --scrollbar-bg:  #f2f5fb;
    --scrollbar-thumb: #c4cedc;
}

/* ═══ BASE ═══ */
html, body { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp, .stApp p, .stApp label, .stApp span, .stApp div,
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Inter', -apple-system, sans-serif;
}
code, pre, .mono, [data-testid="stCode"],
[data-testid="stMarkdown"] code {
    font-family: 'JetBrains Mono', monospace !important;
}
.stApp { background-color: var(--bg-page) !important; color: var(--text-body); transition: background-color 0.3s, color 0.3s; }
.main  { background-color: var(--bg-page) !important; }
.main .block-container { padding: 1rem 1.5rem; max-width: 1680px; }
section.main > div { background-color: var(--bg-page) !important; }
[data-testid="stHeader"] { background-color: var(--bg-sidebar) !important; backdrop-filter: blur(12px); border-bottom: 1px solid var(--border); }
[data-testid="stToolbar"] { background: transparent !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
    background: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-body) !important; }
[data-testid="stSidebar"] .block-container { padding: 0.75rem; }

/* Text */
.stApp, .stApp p, .stApp span, .stMarkdown p { color: var(--text-body) !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4   { color: var(--text-primary) !important; }
label, .stFormLabel label { color: var(--text-muted) !important; font-size: 0.77rem !important; font-weight: 500 !important; letter-spacing: 0.03em; }

/* Expander */
[data-testid="stExpander"], [data-baseweb="accordion"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
[data-testid="stExpanderDetails"], [data-baseweb="accordion"] > div > div { background-color: var(--bg-card) !important; }
[data-testid="stExpander"] summary, [data-baseweb="accordion"] button {
    background-color: var(--bg-card) !important;
    color: var(--text-body) !important;
}

/* Inputs */
.stTextInput > div > div > input, .stTextInput input,
.stNumberInput > div > div > input, .stNumberInput input,
.stTextArea textarea {
    background-color: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-body) !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    transition: border-color 0.2s !important;
}
.stTextInput > div > div > input:focus, .stNumberInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-border) !important;
}
.stTextInput > div, .stNumberInput > div {
    background-color: var(--bg-input) !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
}
.stNumberInput button { background-color: var(--bg-card) !important; border-color: var(--border) !important; color: var(--text-body) !important; }

/* Selectbox */
[data-testid="stSelectbox"] > div > div,
[data-testid="stSelectbox"] [data-baseweb="select"] {
    background-color: var(--bg-input) !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background-color: var(--bg-input) !important; color: var(--text-body) !important; }
[data-testid="stSelectbox"] span { color: var(--text-body) !important; }

/* Multiselect */
[data-testid="stMultiSelect"] [data-baseweb="select"] {
    background-color: var(--bg-input) !important;
    border-color: var(--border) !important;
    border-radius: 8px !important;
}
[data-testid="stMultiSelect"] [data-baseweb="select"] > div { background-color: var(--bg-input) !important; color: var(--text-body) !important; }
[data-baseweb="tag"] { background-color: var(--accent-bg) !important; border-color: var(--accent-border) !important; color: var(--accent) !important; border-radius: 6px !important; }
[data-baseweb="tag"] span { color: var(--accent) !important; }

/* Dropdown menus */
[data-baseweb="popover"] { background: var(--bg-card) !important; }
[data-baseweb="menu"] { background: var(--bg-card) !important; border: 1px solid var(--border) !important; border-radius: 10px !important; }
[data-baseweb="menu"] li, [data-baseweb="option"] { background: var(--bg-card) !important; color: var(--text-body) !important; }
[data-baseweb="menu"] li:hover, [data-baseweb="option"]:hover { background: var(--bg-card-hover) !important; }
ul[data-baseweb="menu"] { background: var(--bg-card) !important; }

/* Slider */
[data-baseweb="slider"] > div:first-child { background: var(--border) !important; }
[data-baseweb="slider"] [role="progressbar"] { background: var(--accent) !important; }
[data-baseweb="slider"] [role="slider"] { background: var(--accent) !important; border-color: var(--accent) !important; box-shadow: 0 0 0 4px var(--accent-bg) !important; }
[data-testid="stTickBar"], [data-testid="stTickBar"] > div > div { color: var(--text-faint) !important; }

/* Checkbox / radio */
[data-baseweb="checkbox"] span { border-color: var(--border) !important; background: var(--bg-input) !important; }
[data-baseweb="checkbox"] [aria-checked="true"] span { background: var(--accent) !important; border-color: var(--accent) !important; }
.stCheckbox label, .stRadio label { color: var(--text-body) !important; }

/* Buttons */
.stButton > button {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-body) !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    letter-spacing: 0.01em !important;
    transition: all 0.18s cubic-bezier(0.4,0,0.2,1) !important;
}
.stButton > button:hover {
    background: var(--accent-bg) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(0,229,160,0.15) !important;
}
.stButton > button[kind="primary"] {
    background: var(--grad-accent) !important;
    border-color: transparent !important;
    color: #050810 !important;
}
.stButton > button[kind="primary"]:hover { opacity: 0.90 !important; }

/* Alerts */
[data-testid="stAlert"] { border-radius: 10px !important; }
div[data-baseweb="notification"][kind="info"]     { background: var(--info-bg) !important; border-color: var(--info-border) !important; color: var(--info-text) !important; border-radius: 10px !important; }
div[data-baseweb="notification"][kind="positive"] { background: rgba(0,229,160,0.08) !important; border-color: rgba(0,229,160,0.22) !important; color: var(--up) !important; border-radius: 10px !important; }
div[data-baseweb="notification"][kind="warning"]  { background: rgba(245,167,0,0.08) !important; border-color: rgba(245,167,0,0.22) !important; color: var(--gold) !important; border-radius: 10px !important; }
div[data-baseweb="notification"][kind="negative"] { background: rgba(255,61,90,0.08) !important; border-color: rgba(255,61,90,0.22) !important; color: var(--down) !important; border-radius: 10px !important; }

/* Dataframe */
[data-testid="stDataFrame"] { border-radius: 10px !important; overflow: hidden !important; }
[data-testid="stDataFrame"] iframe { border-radius: 10px !important; }

/* Progress / spinner */
[data-testid="stProgress"] > div { background: var(--border) !important; border-radius: 6px !important; }
[data-testid="stProgress"] > div > div { background: var(--grad-accent) !important; border-radius: 6px !important; }
[data-testid="stSpinner"] > div { border-top-color: var(--accent) !important; }
.stSpinner > div { border-color: var(--accent) transparent transparent transparent !important; }

/* Tabs */
[data-baseweb="tab-list"] { background: var(--bg-card) !important; border-color: var(--border) !important; border-radius: 10px !important; padding: 3px !important; }
[data-baseweb="tab"] { color: var(--text-muted) !important; background: transparent !important; border-radius: 8px !important; font-weight: 500 !important; }
[aria-selected="true"][data-baseweb="tab"] { color: var(--accent) !important; background: var(--accent-bg) !important; border-color: transparent !important; }

/* Misc */
[data-testid="stJson"] { background: var(--bg-card) !important; border-radius: 10px !important; }
small, .stCaption, [data-testid="stCaptionContainer"] { color: var(--text-faint) !important; }
hr { border-color: var(--border) !important; margin: 0.75rem 0 !important; }
[data-testid="stMetricDelta"] svg { display: none; }

/* ═══ SCROLLBAR ═══ */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--scrollbar-bg); }
::-webkit-scrollbar-thumb { background: var(--scrollbar-thumb); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ═══ KEYFRAMES ═══ */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
@keyframes shimmer {
    0%   { background-position: -400% 0; }
    100% { background-position:  400% 0; }
}
@keyframes pulseRing {
    0%   { box-shadow: 0 0 0 0   rgba(0,229,160,0.5); }
    70%  { box-shadow: 0 0 0 9px rgba(0,229,160,0.0); }
    100% { box-shadow: 0 0 0 0   rgba(0,229,160,0.0); }
}
@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.2; }
}
@keyframes gradShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes scanline {
    0%   { transform: translateY(-100%); }
    100% { transform: translateY(400%); }
}
@keyframes countUp {
    from { opacity: 0; transform: scale(0.85); }
    to   { opacity: 1; transform: scale(1); }
}

/* ═══ BRAND / HEADER ═══ */
.brand-wrap {
    display: flex; align-items: center; gap: 11px;
    padding: 0.9rem 0 1.3rem;
    animation: fadeUp 0.4s ease both;
}
.brand-icon {
    width: 42px; height: 42px; border-radius: 10px;
    background: var(--grad-accent);
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
    box-shadow: 0 0 20px rgba(0,229,160,0.35), 0 4px 12px rgba(0,0,0,0.3);
    flex-shrink: 0;
    animation: pulseRing 3s ease-out infinite;
}
.brand-name {
    font-size: 1.25rem; font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.03em;
    background: var(--grad-accent);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.brand-sub { font-size: 0.67rem; color: var(--text-faint); text-transform: uppercase; letter-spacing: 0.12em; margin-top: 1px; }

/* ═══ KPI CARDS ═══ */
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.25s, box-shadow 0.25s, transform 0.2s;
    box-shadow: var(--shadow-card);
    animation: fadeUp 0.35s ease both;
    backdrop-filter: blur(6px);
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    opacity: 0;
    transition: opacity 0.3s;
}
.kpi-card:hover {
    border-color: var(--border-glow);
    box-shadow: var(--shadow-card), var(--shadow-glow);
    transform: translateY(-2px);
}
.kpi-card:hover::before { opacity: 1; }

/* Stagger */
.kpi-card:nth-child(1) { animation-delay: 0.00s; }
.kpi-card:nth-child(2) { animation-delay: 0.06s; }
.kpi-card:nth-child(3) { animation-delay: 0.12s; }
.kpi-card:nth-child(4) { animation-delay: 0.18s; }
.kpi-card:nth-child(5) { animation-delay: 0.24s; }
.kpi-card:nth-child(6) { animation-delay: 0.30s; }

.kpi-label {
    font-size: 0.66rem; color: var(--text-faint);
    text-transform: uppercase; letter-spacing: 0.1em;
    margin-bottom: 5px; font-weight: 600;
}
.kpi-value {
    font-size: 1.55rem; font-weight: 800;
    color: var(--text-primary);
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -0.02em;
    animation: countUp 0.4s ease both;
}
.kpi-sub { font-size: 0.73rem; margin-top: 4px; font-weight: 500; }

/* ═══ SEMANTIC COLOURS ═══ */
.up   { color: var(--up)   !important; }
.down { color: var(--down) !important; }
.neu  { color: var(--neutral) !important; }

/* ═══ STATUS PILL ═══ */
.status-pill {
    display: inline-flex; align-items: center; gap: 5px;
    border-radius: 20px; padding: 3px 11px;
    font-size: 0.69rem; font-weight: 700; letter-spacing: 0.06em;
}
.status-pill.open   { background: rgba(0,229,160,0.10); color: var(--up);   border: 1px solid rgba(0,229,160,0.28); }
.status-pill.closed { background: rgba(255,61,90,0.10);  color: var(--down); border: 1px solid rgba(255,61,90,0.26); }

/* ═══ LIVE DOT ═══ */
.live-dot {
    display: inline-block; width: 7px; height: 7px;
    border-radius: 50%; vertical-align: middle; margin-right: 3px;
}
.live-dot.green { background: var(--up);   animation: pulseRing 2s ease-out infinite; }
.live-dot.red   { background: var(--down); animation: blink 1.1s ease-in-out infinite; }
.live-dot.gold  { background: var(--gold); }

/* ═══ SECTOR GRID ═══ */
.sector-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; animation: fadeUp 0.3s ease both; }
.sector-item {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    display: flex; justify-content: space-between; align-items: center;
    transition: background-color 0.2s, border-color 0.2s, transform 0.15s;
    cursor: default;
}
.sector-item:hover { background: var(--bg-card-hover); border-color: var(--border-hover); transform: translateX(2px); }
.sector-name { font-size: 0.7rem; color: var(--text-muted); font-weight: 500; }
.sector-chg  { font-size: 0.74rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
.sector-bar-track { width: 32px; height: 2px; border-radius: 2px; background: var(--border); overflow: hidden; margin-top: 3px; }
.sector-bar-fill  { height: 100%; border-radius: 2px; transition: width 0.5s ease; }

/* ═══ MOVERS TABLE ═══ */
.movers-wrap {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: var(--shadow-card);
    animation: fadeUp 0.3s ease both;
}
.movers-header {
    padding: 9px 12px; border-bottom: 1px solid var(--border);
    font-size: 0.70rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.09em; display: flex; align-items: center; gap: 6px;
    color: var(--text-muted); background: var(--bg-card);
}
.movers-row {
    display: grid; grid-template-columns: 18px 1fr auto auto;
    padding: 6px 12px; border-bottom: 1px solid var(--border);
    align-items: center; gap: 8px; font-size: 0.77rem;
    transition: background-color 0.15s;
}
.movers-row:last-child { border-bottom: none; }
.movers-row:hover { background: var(--bg-card-hover); }
.rank { color: var(--text-faint); font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; }
.sym  { color: var(--text-sym); font-weight: 700; letter-spacing: 0.01em; }
.ltp  { color: var(--text-body); font-family: 'JetBrains Mono', monospace; }
.chg-up   { color: var(--up);   font-family: 'JetBrains Mono', monospace; font-weight: 700; }
.chg-down { color: var(--down); font-family: 'JetBrains Mono', monospace; font-weight: 700; }
.chg-bar-track { width: 36px; height: 3px; border-radius: 2px; background: var(--border); overflow: hidden; margin-top: 2px; }
.chg-bar-fill  { height: 100%; border-radius: 2px; }

/* ═══ INFO BOX ═══ */
.info-box {
    background: var(--info-bg); border: 1px solid var(--info-border);
    border-radius: 10px; padding: 0.7rem 1rem;
    font-size: 0.82rem; color: var(--info-text);
    line-height: 1.55;
}

/* ═══ SIGNAL BOXES ═══ */
.signal-card {
    border-radius: 14px; padding: 1.2rem 1.5rem;
    font-weight: 700; font-size: 1.1rem; letter-spacing: 0.02em;
    text-align: center; position: relative; overflow: hidden;
    animation: fadeUp 0.4s ease both;
}
.signal-card::after {
    content: '';
    position: absolute; top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: linear-gradient(45deg, transparent 30%, rgba(255,255,255,0.04) 50%, transparent 70%);
    animation: shimmer 3s ease-in-out infinite;
    background-size: 400% 100%;
}
.signal-buy      { background: rgba(0,229,160,0.10); color: var(--up);   border: 1px solid rgba(0,229,160,0.30); box-shadow: 0 4px 20px rgba(0,229,160,0.15); }
.signal-strongbuy{ background: rgba(0,229,160,0.18); color: var(--up);   border: 2px solid rgba(0,229,160,0.45); box-shadow: 0 4px 24px rgba(0,229,160,0.25); }
.signal-sell     { background: rgba(255,61,90,0.10);  color: var(--down); border: 1px solid rgba(255,61,90,0.30); box-shadow: 0 4px 20px rgba(255,61,90,0.15); }
.signal-strongsell{ background: rgba(255,61,90,0.18);  color: var(--down); border: 2px solid rgba(255,61,90,0.45); box-shadow: 0 4px 24px rgba(255,61,90,0.25); }
.signal-hold     { background: rgba(245,167,0,0.10);  color: var(--gold); border: 1px solid rgba(245,167,0,0.30); box-shadow: 0 4px 20px rgba(245,167,0,0.15); }

/* ═══ INDICATOR GAUGE ═══ */
.gauge-wrap { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
.gauge-label { font-size: 0.73rem; color: var(--text-muted); min-width: 80px; font-weight: 500; }
.gauge-bar { flex: 1; height: 6px; border-radius: 4px; background: var(--border); overflow: hidden; }
.gauge-fill { height: 100%; border-radius: 4px; transition: width 0.6s cubic-bezier(0.4,0,0.2,1); }
.gauge-val { font-size: 0.72rem; font-family: 'JetBrains Mono', monospace; color: var(--text-muted); min-width: 36px; text-align: right; }

/* ═══ CACHE BADGE ═══ */
.cache-badge {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 0.66rem; color: var(--text-faint);
    font-family: 'JetBrains Mono', monospace;
    padding: 3px 8px; border-radius: 5px;
    background: var(--bg-card); border: 1px solid var(--border);
}

/* ═══ SCREENER TABLE ═══ */
.screener-row {
    display: grid; grid-template-columns: 1fr auto auto auto auto;
    padding: 7px 12px; border-bottom: 1px solid var(--border);
    align-items: center; gap: 12px; font-size: 0.78rem;
    transition: background-color 0.15s;
}
.screener-row:hover { background: var(--bg-card-hover); }

/* ═══ AI SIGNAL SCORE RING ═══ */
.score-ring-wrap { text-align: center; padding: 0.5rem; }
.score-value { font-size: 2.2rem; font-weight: 900; font-family: 'JetBrains Mono', monospace; }
.score-label { font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.1em; margin-top: 2px; }

/* ═══ INDICATOR CONSENSUS GRID ═══ */
.consensus-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
.consensus-item {
    display: flex; justify-content: space-between; align-items: center;
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 0.76rem;
    transition: background-color 0.15s;
}
.consensus-item:hover { background: var(--bg-card-hover); }
.c-bull { color: var(--up);   background: rgba(0,229,160,0.06);  border-color: rgba(0,229,160,0.15) !important; }
.c-bear { color: var(--down); background: rgba(255,61,90,0.06);  border-color: rgba(255,61,90,0.15)  !important; }
.c-neut { color: var(--neutral); }
.c-pill {
    font-size: 0.66rem; font-weight: 700; border-radius: 4px;
    padding: 2px 7px; font-family: 'JetBrains Mono', monospace;
}
.c-pill-bull { background: rgba(0,229,160,0.15); color: var(--up); }
.c-pill-bear { background: rgba(255,61,90,0.15);  color: var(--down); }
.c-pill-neut { background: rgba(74,96,128,0.15);  color: var(--neutral); }

/* ═══ GLASSMORPHISM CHART HEADER ═══ */
.chart-header {
    display: flex; align-items: center; justify-content: space-between;
    background: var(--bg-glass); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 14px; margin-bottom: 8px;
    backdrop-filter: blur(8px);
}
.chart-sym { font-size: 1.1rem; font-weight: 800; color: var(--text-primary); }
.chart-ltp { font-size: 1.2rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }

/* ═══ NAV RADIO ═══ */
[data-testid="stRadio"] > div { gap: 2px !important; }
[data-testid="stRadio"] label {
    border-radius: 8px !important; padding: 5px 8px !important;
    transition: background-color 0.15s !important; cursor: pointer !important;
}
[data-testid="stRadio"] label:hover { background: var(--bg-card-hover) !important; }

/* ═══ TOOLTIP ICON ═══ */
.tip { color: var(--text-faint); font-size: 0.72rem; cursor: help; }


/* ═══════════════════════════════════════════════════════════
   MOBILE RESPONSIVE — phones and small tablets
═══════════════════════════════════════════════════════════ */
@media (max-width: 768px) {

    /* Tighter page padding */
    .main .block-container {
        padding: 0.5rem 0.6rem !important;
        max-width: 100% !important;
    }

    /* Sidebar collapses by default on mobile — Streamlit handles this */
    [data-testid="stSidebar"] {
        min-width: 220px !important;
        max-width: 260px !important;
    }

    /* KPI cards — single column stack */
    .kpi-card {
        padding: 0.7rem 0.9rem !important;
        margin-bottom: 6px !important;
    }
    .kpi-value {
        font-size: 1.15rem !important;
    }
    .kpi-label {
        font-size: 0.60rem !important;
    }

    /* Sector grid — single column on mobile */
    .sector-grid {
        grid-template-columns: 1fr !important;
    }

    /* Movers table — compact */
    .movers-row {
        padding: 5px 8px !important;
        font-size: 0.70rem !important;
        gap: 5px !important;
    }
    .movers-header {
        padding: 7px 8px !important;
        font-size: 0.65rem !important;
    }

    /* Charts — full width, shorter height */
    [data-testid="stPlotlyChart"] {
        width: 100% !important;
    }

    /* Signal cards */
    .signal-card {
        padding: 0.8rem 1rem !important;
        font-size: 0.95rem !important;
    }

    /* Headings */
    .stApp h2 {
        font-size: 1.2rem !important;
    }

    /* Info box */
    .info-box {
        font-size: 0.75rem !important;
        padding: 0.5rem 0.75rem !important;
    }

    /* Consensus grid — single column */
    .consensus-grid {
        grid-template-columns: 1fr !important;
    }

    /* Screener rows */
    .screener-row {
        grid-template-columns: 1fr auto auto !important;
        font-size: 0.70rem !important;
        padding: 5px 8px !important;
    }

    /* Brand */
    .brand-name {
        font-size: 1rem !important;
    }
    .brand-icon {
        width: 34px !important;
        height: 34px !important;
        font-size: 16px !important;
    }

    /* Buttons — full width touch targets */
    .stButton > button {
        font-size: 0.78rem !important;
        padding: 0.4rem 0.6rem !important;
    }

    /* Dataframe — scrollable */
    [data-testid="stDataFrame"] {
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch !important;
    }

    /* Hide scrollbar bar on mobile */
    ::-webkit-scrollbar { width: 3px; height: 3px; }

    /* Status pill smaller */
    .status-pill {
        font-size: 0.60rem !important;
        padding: 2px 7px !important;
    }
}

@media (max-width: 480px) {
    /* Very small phones */
    .main .block-container {
        padding: 0.4rem 0.4rem !important;
    }
    .kpi-value {
        font-size: 1.0rem !important;
    }
    .movers-wrap {
        font-size: 0.68rem !important;
    }
}

</style>""", unsafe_allow_html=True)

# ── Theme persistence JS ─────────────────────────────────────────────────────
_components.html("""
<script>
(function(){
    const stored = localStorage.getItem('av_theme') || 'dark';
    window.parent.document.documentElement.setAttribute('data-theme', stored);
    window.parent._avSetTheme = function(t){
        window.parent.document.documentElement.setAttribute('data-theme', t);
        localStorage.setItem('av_theme', t);
    };
})();
</script>
""", height=0)


# --------------------------------------------------------------------------- #
#  Plotly theme helpers                                                        #
# --------------------------------------------------------------------------- #

C_UP   = "#00e5a0"
C_DOWN = "#ff3d5a"
C_BLUE = "#0088ff"
C_GOLD = "#f5a700"
C_PURP = "#a855f7"
C_CYAN = "#06b6d4"


def _is_light() -> bool:
    return st.session_state.get("_theme", "dark") == "light"


def _get_layout() -> dict:
    if _is_light():
        return dict(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
            font=dict(family="JetBrains Mono, monospace", color="#1c2d44", size=11),
            xaxis=dict(gridcolor="#dde8f5", linecolor="#c8d8ec", tickfont=dict(size=10, color="#4a6080"), showgrid=True),
            yaxis=dict(gridcolor="#dde8f5", linecolor="#c8d8ec", tickfont=dict(size=10, color="#4a6080"), showgrid=True),
            margin=dict(l=52, r=20, t=44, b=40),
            hoverlabel=dict(bgcolor="#ffffff", bordercolor="#c8d8ec", font_size=12, font_color="#1c2d44"),
            legend=dict(bgcolor="rgba(255,255,255,0.96)", bordercolor="#d8e2f0", borderwidth=1),
        )
    return dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#070b14",
        font=dict(family="JetBrains Mono, monospace", color="#c8d6e8", size=11),
        xaxis=dict(gridcolor="#111a28", linecolor="#182030", tickfont=dict(size=10), showgrid=True),
        yaxis=dict(gridcolor="#111a28", linecolor="#182030", tickfont=dict(size=10), showgrid=True),
        margin=dict(l=52, r=20, t=44, b=40),
        hoverlabel=dict(bgcolor="#0c1422", bordercolor="#182030", font_size=12),
        legend=dict(bgcolor="rgba(7,11,20,0.92)", bordercolor="#182030", borderwidth=1),
    )


def _apply(fig: go.Figure, title: str = "", h: int = None) -> go.Figure:
    lbl = "#4a6080" if _is_light() else "#7a96b8"
    fig.update_layout(**_get_layout(), title=dict(text=title, font=dict(size=12, color=lbl)))
    if h:
        fig.update_layout(height=h)
    return fig


# --------------------------------------------------------------------------- #
#  Session state                                                               #
# --------------------------------------------------------------------------- #

def _init() -> None:
    defaults = {
        "watchlist":      ["NABIL", "NICA", "NTC", "UPPER", "HIDCL"],
        "portfolio":      {},
        "alerts":         [],
        "selected_stock": "NABIL",
        "active_page":    "Dashboard",
        "chart_days":     365,
        "ai_result":      None,
        "hist_sym":       "NABIL",
        "_theme":         "dark",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()


# --------------------------------------------------------------------------- #
#  Sidebar                                                                     #
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown("""
    <div class="brand-wrap">
        <div class="brand-icon">⚡</div>
        <div>
            <div class="brand-name">AlphaVector</div>
            <div class="brand-sub">NEPSE Analytics Platform</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    pages = [
        "📊 Dashboard",
        "🕯️ Charts",
        "📜 History",
        "🤖 AI Signals",
        "📋 Screener",
        "💼 Portfolio",
        "⚡ Backtest",
        "⭐ Watchlist",
        "⚙️ Settings",
    ]
    selected_page = st.radio("Navigation", pages, label_visibility="collapsed")
    page = selected_page.split(" ", 1)[1]

    st.markdown("---")

    # NEPSE index mini widget
    try:
        mkt       = du.fetch_market_summary()
        direction = "▲" if mkt["change"] >= 0 else "▼"
        clr       = "up" if mkt["change"] >= 0 else "down"
        dot_c     = "green" if mkt["market_open"] else "red"
        pill_c    = "open"  if mkt["market_open"] else "closed"
        pill_t    = "OPEN"  if mkt["market_open"] else "CLOSED"
        st.markdown(f"""
        <div class="kpi-card" style="margin-bottom:0.55rem">
            <div class="kpi-label">NEPSE Index</div>
            <div class="kpi-value">{mkt['index']:,.2f}</div>
            <div class="kpi-sub {clr}" style="margin-top:4px">
                {direction} {abs(mkt['change']):.2f} &nbsp;({abs(mkt['change_pct']):.2f}%)
            </div>
            <div style="display:flex;align-items:center;justify-content:space-between;margin-top:7px">
                <span class="kpi-sub neu" style="font-family:'JetBrains Mono',monospace;font-size:0.68rem">
                    Rs {mkt['turnover']/1e7:.1f} Cr
                </span>
                <span class="status-pill {pill_c}">
                    <span class="live-dot {dot_c}"></span>{pill_t}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    except Exception:
        st.warning("Market data unavailable")
        mkt = {"index": 0, "change": 0, "change_pct": 0, "turnover": 0, "transactions": 0, "market_open": False}

    now_str = datetime.datetime.now().strftime("%b %d  %H:%M")
    st.markdown(f'<div class="cache-badge">🕐 {now_str}</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    cur_theme     = st.session_state.get("_theme", "dark")
    toggle_label  = "☀️ Light Mode" if cur_theme == "dark" else "🌙 Dark Mode"
    if st.button(toggle_label, use_container_width=True, key="theme_toggle_btn"):
        new_theme = "light" if cur_theme == "dark" else "dark"
        st.session_state["_theme"] = new_theme
        st.rerun()

    if st.button("🔄 Refresh Data", use_container_width=True):
        du.clear_all_caches()
        st.rerun()

    _t = st.session_state.get("_theme", "dark")
    _components.html(
        f"<script>window.parent.document.documentElement.setAttribute('data-theme','{_t}');"
        f"localStorage.setItem('av_theme','{_t}');</script>",
        height=0,
    )


# --------------------------------------------------------------------------- #
#  Chart builders                                                              #
# --------------------------------------------------------------------------- #

def build_ohlcv_chart(df: pd.DataFrame, symbol: str, overlays: List[str] = None) -> go.Figure:
    overlays = overlays or []
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.02, row_heights=[0.78, 0.22],
    )
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing=dict(line=dict(color=C_UP, width=1), fillcolor=C_UP),
        decreasing=dict(line=dict(color=C_DOWN, width=1), fillcolor=C_DOWN),
        name=symbol, line_width=1,
    ), row=1, col=1)

    overlay_cfg = {
        "MA5":   (C_PURP, 1.0, "dot"),
        "MA10":  ("#ff9900", 1.0, "dot"),
        "MA20":  (C_BLUE, 1.3, "solid"),
        "MA50":  (C_GOLD, 1.5, "solid"),
        "MA200": ("#e040fb", 1.7, "solid"),
    }
    for ma, (color, width, dash) in overlay_cfg.items():
        if ma in overlays and ma in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[ma], name=ma,
                line=dict(color=color, width=width, dash=dash), opacity=0.88,
            ), row=1, col=1)

    if "BB" in overlays and "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color=C_PURP, width=1, dash="dot"), opacity=0.6), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
            line=dict(color=C_PURP, width=1, dash="dot"), opacity=0.6,
            fill="tonexty", fillcolor="rgba(168,85,247,0.04)"), row=1, col=1)

    vol_colors = [C_UP if c >= o else C_DOWN for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
        name="Volume", marker_line_width=0, opacity=0.75), row=2, col=1)
    if "Vol_MA20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["Vol_MA20"], name="Vol MA20",
            line=dict(color=C_GOLD, width=1.2), opacity=0.8), row=2, col=1)

    fig.update_layout(
        **_get_layout(), height=520, xaxis_rangeslider_visible=False,
        hovermode="x unified",
        title=dict(text=f"{symbol} — Daily", font=dict(size=13, color="#7a96b8" if not _is_light() else "#4a6080")),
    )
    fig.update_yaxes(title_text="Price (Rs)", row=1, col=1, title_font_size=10)
    fig.update_yaxes(title_text="Volume",     row=2, col=1, title_font_size=10)
    return fig


def build_pro_chart(
    df: pd.DataFrame,
    symbol: str,
    overlays: List[str],
    indicators: List[str],
) -> go.Figure:
    _PANEL_ORDER = ["RSI", "MACD", "Stoch", "CCI", "ADX", "CMF", "MFI"]
    ind_rows     = [i for i in _PANEL_ORDER if i in indicators]
    n_ind        = len(ind_rows)
    total_rows   = 2 + n_ind

    if n_ind:
        row_heights  = [0.54, 0.16] + [round(0.30 / n_ind, 3)] * n_ind
    else:
        row_heights  = [0.74, 0.26]
    subplot_titles = ["", "Volume"] + ind_rows

    fig = make_subplots(
        rows=total_rows, cols=1, shared_xaxes=True,
        vertical_spacing=0.012, row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing=dict(line=dict(color=C_UP, width=1),   fillcolor=C_UP),
        decreasing=dict(line=dict(color=C_DOWN, width=1), fillcolor=C_DOWN),
        name=symbol,
        hovertext=[
            f"<b>{symbol}</b><br>O:{o:.2f}  H:{h:.2f}  L:{l:.2f}  C:{c:.2f}<br>Vol:{v:,}"
            for o, h, l, c, v in zip(df["Open"], df["High"], df["Low"], df["Close"], df["Volume"])
        ], hoverinfo="text",
    ), row=1, col=1)

    # MA overlays
    ma_cfg = {
        "MA5":   (C_PURP, 1.0, "dot"),
        "MA10":  ("#ff9900", 1.0, "dot"),
        "MA20":  (C_BLUE,  1.3, "solid"),
        "MA50":  (C_GOLD,  1.5, "solid"),
        "MA200": ("#e040fb", 1.8, "solid"),
    }
    for ma, (color, width, dash) in ma_cfg.items():
        if ma in overlays and ma in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[ma], name=ma,
                line=dict(color=color, width=width, dash=dash), opacity=0.9,
                hovertemplate=f"{ma}: %{{y:.2f}}<extra></extra>",
            ), row=1, col=1)

    # Bollinger Bands
    if "BB" in overlays and "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color="#7c3aed", width=1, dash="dot"), opacity=0.7,
            hovertemplate="BB+: %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
            line=dict(color="#7c3aed", width=1, dash="dot"), opacity=0.7,
            fill="tonexty", fillcolor="rgba(124,58,237,0.05)",
            hovertemplate="BB-: %{y:.2f}<extra></extra>"), row=1, col=1)
        if "BB_Mid" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["BB_Mid"], name="BB Mid",
                line=dict(color="#7c3aed", width=0.8, dash="dash"), opacity=0.45,
                hovertemplate="BB mid: %{y:.2f}<extra></extra>"), row=1, col=1)

    # Keltner Channels
    if "KC" in overlays and "KC_Upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["KC_Upper"], name="KC Upper",
            line=dict(color=C_CYAN, width=1, dash="dot"), opacity=0.65,
            hovertemplate="KC+: %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["KC_Lower"], name="KC Lower",
            line=dict(color=C_CYAN, width=1, dash="dot"), opacity=0.65,
            fill="tonexty", fillcolor="rgba(6,182,212,0.04)",
            hovertemplate="KC-: %{y:.2f}<extra></extra>"), row=1, col=1)

    # Donchian Channels
    if "DC" in overlays and "DC_Upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["DC_Upper"], name="DC Upper",
            line=dict(color="#f59e0b", width=1, dash="dot"), opacity=0.6,
            hovertemplate="DC+: %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["DC_Lower"], name="DC Lower",
            line=dict(color="#f59e0b", width=1, dash="dot"), opacity=0.6,
            hovertemplate="DC-: %{y:.2f}<extra></extra>"), row=1, col=1)

    # Ichimoku
    if "Ichimoku" in overlays and "Tenkan" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["Tenkan"], name="Tenkan",
            line=dict(color="#ef4444", width=1), opacity=0.8,
            hovertemplate="Tenkan: %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["Kijun"], name="Kijun",
            line=dict(color="#3b82f6", width=1), opacity=0.8,
            hovertemplate="Kijun: %{y:.2f}<extra></extra>"), row=1, col=1)

    # PSAR
    if "PSAR" in overlays and "PSAR" in df.columns:
        psar_up = df["PSAR"].where(df.get("PSAR_Trend", pd.Series(1, index=df.index)) > 0)
        psar_dn = df["PSAR"].where(df.get("PSAR_Trend", pd.Series(1, index=df.index)) < 0)
        fig.add_trace(go.Scatter(x=df.index, y=psar_up, name="PSAR Bull",
            mode="markers", marker=dict(color=C_UP, size=3, symbol="circle"),
            hovertemplate="PSAR Bull: %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=psar_dn, name="PSAR Bear",
            mode="markers", marker=dict(color=C_DOWN, size=3, symbol="circle"),
            hovertemplate="PSAR Bear: %{y:.2f}<extra></extra>"), row=1, col=1)

    # Volume bars
    vol_colors = [
        f"rgba(0,229,160,0.75)" if c >= o else f"rgba(255,61,90,0.75)"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"],
        marker_color=vol_colors, name="Volume", marker_line_width=0,
        hovertemplate="Vol: %{y:,.0f}<extra></extra>"), row=2, col=1)
    if "Vol_MA20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["Vol_MA20"], name="Vol MA20",
            line=dict(color=C_GOLD, width=1.2), opacity=0.85,
            hovertemplate="Vol MA20: %{y:,.0f}<extra></extra>"), row=2, col=1)

    # Indicator subplots
    for idx, ind in enumerate(ind_rows):
        r = 3 + idx
        if ind == "RSI" and "RSI" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                line=dict(color=C_BLUE, width=1.5),
                hovertemplate="RSI: %{y:.1f}<extra></extra>"), row=r, col=1)
            fig.add_hrect(y0=70, y1=100, fillcolor=C_DOWN, opacity=0.04, line_width=0, row=r, col=1)
            fig.add_hrect(y0=0,  y1=30,  fillcolor=C_UP,   opacity=0.04, line_width=0, row=r, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color=C_DOWN, opacity=0.4, row=r, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color=C_UP,   opacity=0.4, row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)

        elif ind == "MACD" and "MACD" in df.columns:
            hist_colors = [C_UP if v >= 0 else C_DOWN for v in df["MACD_Hist"].fillna(0)]
            fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD Hist",
                marker_color=hist_colors, opacity=0.6, marker_line_width=0,
                hovertemplate="Hist: %{y:.4f}<extra></extra>"), row=r, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                line=dict(color=C_BLUE, width=1.5),
                hovertemplate="MACD: %{y:.4f}<extra></extra>"), row=r, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
                line=dict(color=C_GOLD, width=1.2),
                hovertemplate="Signal: %{y:.4f}<extra></extra>"), row=r, col=1)
            fig.add_hline(y=0, line_dash="dot", line_color="#3d5470", opacity=0.5, row=r, col=1)

        elif ind == "Stoch" and "Stoch_K" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["Stoch_K"], name="%K",
                line=dict(color=C_BLUE, width=1.4),
                hovertemplate="%%K: %{y:.1f}<extra></extra>"), row=r, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["Stoch_D"], name="%D",
                line=dict(color=C_GOLD, width=1.2, dash="dot"),
                hovertemplate="%%D: %{y:.1f}<extra></extra>"), row=r, col=1)
            fig.add_hrect(y0=80, y1=100, fillcolor=C_DOWN, opacity=0.04, line_width=0, row=r, col=1)
            fig.add_hrect(y0=0,  y1=20,  fillcolor=C_UP,   opacity=0.04, line_width=0, row=r, col=1)
            fig.add_hline(y=80, line_dash="dash", line_color=C_DOWN, opacity=0.4, row=r, col=1)
            fig.add_hline(y=20, line_dash="dash", line_color=C_UP,   opacity=0.4, row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)

        elif ind == "CCI" and "CCI" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["CCI"], name="CCI",
                line=dict(color=C_PURP, width=1.5),
                hovertemplate="CCI: %{y:.1f}<extra></extra>"), row=r, col=1)
            fig.add_hline(y=100,  line_dash="dash", line_color=C_DOWN, opacity=0.4, row=r, col=1)
            fig.add_hline(y=-100, line_dash="dash", line_color=C_UP,   opacity=0.4, row=r, col=1)
            fig.add_hline(y=0,    line_dash="dot",  line_color="#3d5470", opacity=0.4, row=r, col=1)

        elif ind == "ADX" and "ADX" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["ADX"], name="ADX",
                line=dict(color=C_GOLD, width=1.8),
                hovertemplate="ADX: %{y:.1f}<extra></extra>"), row=r, col=1)
            if "DI_Plus" in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df["DI_Plus"], name="DI+",
                    line=dict(color=C_UP, width=1.2, dash="dot"),
                    hovertemplate="DI+: %{y:.1f}<extra></extra>"), row=r, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["DI_Minus"], name="DI−",
                    line=dict(color=C_DOWN, width=1.2, dash="dot"),
                    hovertemplate="DI−: %{y:.1f}<extra></extra>"), row=r, col=1)
            fig.add_hline(y=25, line_dash="dash", line_color=C_GOLD, opacity=0.5, row=r, col=1)

        elif ind == "CMF" and "CMF" in df.columns:
            cmf_colors = [C_UP if v >= 0 else C_DOWN for v in df["CMF"].fillna(0)]
            fig.add_trace(go.Bar(x=df.index, y=df["CMF"], name="CMF",
                marker_color=cmf_colors, opacity=0.75, marker_line_width=0,
                hovertemplate="CMF: %{y:.3f}<extra></extra>"), row=r, col=1)
            fig.add_hline(y=0.05,  line_dash="dash", line_color=C_UP,   opacity=0.3, row=r, col=1)
            fig.add_hline(y=-0.05, line_dash="dash", line_color=C_DOWN, opacity=0.3, row=r, col=1)
            fig.add_hline(y=0,     line_dash="dot",  line_color="#3d5470", opacity=0.5, row=r, col=1)

        elif ind == "MFI" and "MFI" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["MFI"], name="MFI",
                line=dict(color=C_CYAN, width=1.5),
                hovertemplate="MFI: %{y:.1f}<extra></extra>"), row=r, col=1)
            fig.add_hline(y=80, line_dash="dash", line_color=C_DOWN, opacity=0.4, row=r, col=1)
            fig.add_hline(y=20, line_dash="dash", line_color=C_UP,   opacity=0.4, row=r, col=1)
            fig.update_yaxes(range=[0, 100], row=r, col=1)

    # Range selectors
    rangeselector = dict(
        buttons=[
            dict(count=7,  label="1W",  step="day",   stepmode="backward"),
            dict(count=1,  label="1M",  step="month", stepmode="backward"),
            dict(count=3,  label="3M",  step="month", stepmode="backward"),
            dict(count=6,  label="6M",  step="month", stepmode="backward"),
            dict(count=1,  label="1Y",  step="year",  stepmode="backward"),
            dict(count=3,  label="3Y",  step="year",  stepmode="backward"),
            dict(count=5,  label="5Y",  step="year",  stepmode="backward"),
            dict(step="all", label="ALL"),
        ],
        bgcolor="#eef3fb" if _is_light() else "#0c1422",
        activecolor="#00b87c" if _is_light() else "#00e5a0",
        bordercolor="#d8e2f0" if _is_light() else "#182030",
        font=dict(color="#4a6080" if _is_light() else "#7a96b8", size=11),
        x=0, y=1.02,
    )

    _CONFLICT = {"xaxis", "yaxis", "legend"}
    _base = {k: v for k, v in _get_layout().items() if k not in _CONFLICT}
    _xaxis = dict(_get_layout()["xaxis"])
    _xaxis.update(rangeselector=rangeselector, rangeslider=dict(visible=False), type="date")

    fig.update_layout(**_base)
    fig.update_layout(
        xaxis=_xaxis,
        height=280 + 120 * total_rows,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        dragmode="zoom",
        newshape_line_color=C_GOLD,
        title=dict(text=f"<b>{symbol}</b> — Daily", font=dict(size=14, color="#0a1628" if _is_light() else "#eef4ff")),
        legend=dict(
            bgcolor="rgba(255,255,255,0.96)" if _is_light() else "rgba(7,11,20,0.93)",
            bordercolor="#d8e2f0" if _is_light() else "#182030", borderwidth=1,
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
            font=dict(size=10),
        ),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color="#3d5470", activecolor="#00e5a0"),
    )
    fig.update_yaxes(title_text="Price (Rs)", row=1, col=1,
                     title_font=dict(size=10, color="#4a6080"),
                     gridcolor="#dde8f5" if _is_light() else "#111a28", tickfont=dict(size=10))
    fig.update_yaxes(title_text="Vol", row=2, col=1,
                     title_font=dict(size=10, color="#4a6080"), tickfont=dict(size=9))
    fig.update_xaxes(showspikes=True, spikecolor="#7a96b8" if not _is_light() else "#8aa0be",
                     spikethickness=1, spikedash="dot", spikemode="across")
    fig.update_yaxes(showspikes=True, spikecolor="#3d5470", spikethickness=1,
                     spikedash="dot", spikemode="across", row=1, col=1)
    return fig


# --------------------------------------------------------------------------- #
#  HTML component builders                                                     #
# --------------------------------------------------------------------------- #

SECTOR_META = {
    "Commercial Banks":           ("🏦", "Banks"),
    "Development Banks":          ("🏛️", "Dev Banks"),
    "Finance Companies":          ("💳", "Finance"),
    "Microfinance":               ("🤝", "Microfi"),
    "Life Insurance":             ("❤️", "Life Ins"),
    "Non-Life Insurance":         ("🛡️", "Non-Life"),
    "Hydropower":                 ("⚡", "Hydro"),
    "Manufacturing & Processing": ("🏭", "Manufact"),
    "Hotels & Tourism":           ("🏨", "Hotels"),
    "Trading":                    ("🔄", "Trading"),
    "Telecom & Others":           ("📡", "Telecom"),
    "Mutual Funds":               ("📦", "Mut Fund"),
}


def _sector_panel_html(sector_prices: Dict[str, Dict]) -> str:
    MAX_CHG = 3.0
    items = ""
    for sector, data in sector_prices.items():
        emoji, short = SECTOR_META.get(sector, ("📊", sector[:8]))
        chg   = data.get("avg_chg", 0.0)
        cls   = "up" if chg >= 0 else "down"
        sign  = "+" if chg >= 0 else ""
        bar_w = min(int(abs(chg) / MAX_CHG * 100), 100)
        bar_c = "#00e5a0" if chg >= 0 else "#ff3d5a"
        items += f"""
        <div class="sector-item">
            <div style="display:flex;align-items:center;gap:5px;min-width:0">
                <span style="font-size:0.76rem">{emoji}</span>
                <div>
                    <span class="sector-name">{short}</span>
                    <div class="sector-bar-track">
                        <div class="sector-bar-fill" style="width:{bar_w}%;background:{bar_c}"></div>
                    </div>
                </div>
            </div>
            <span class="sector-chg {cls}">{sign}{chg:.2f}%</span>
        </div>"""
    return f'<div class="sector-grid">{items}</div>'


def _movers_html(title: str, icon: str, rows: List[Dict], val_key: str, fmt: str) -> str:
    MAX_CHG = 5.0
    html = f'<div class="movers-wrap"><div class="movers-header">{icon} {title}</div>'
    for i, r in enumerate(rows, 1):
        sym  = r.get("Symbol", "")
        val  = r.get(val_key, 0)
        chg  = r.get("Change%", 0)
        bar_html = ""
        if fmt == "pct":
            cls      = "chg-up" if chg >= 0 else "chg-down"
            sign     = "+" if chg >= 0 else ""
            val_str  = f'<span class="{cls}">{sign}{val:.2f}%</span>'
            ltp_str  = f'<span class="ltp">Rs {r.get("LTP",0):,.1f}</span>'
            bar_w    = min(int(abs(chg) / MAX_CHG * 100), 100)
            bar_c    = "#00e5a0" if chg >= 0 else "#ff3d5a"
            bar_html = (
                f'<div class="chg-bar-track">'
                f'<div class="chg-bar-fill" style="width:{bar_w}%;background:{bar_c}"></div>'
                f'</div>'
            )
        elif fmt == "vol":
            val_str = f'<span class="neu">{val/1e5:.2f}L</span>'
            ltp_str = f'<span class="ltp">{sym}</span>'
            sym = ""
        elif fmt == "turn":
            val_str = f'<span class="neu">{val/1e7:.2f}Cr</span>'
            ltp_str = f'<span class="ltp">{sym}</span>'
            sym = ""
        else:
            val_str = f'<span class="neu">{val}</span>'
            ltp_str = ""
        html += f"""
        <div class="movers-row">
            <span class="rank">{i}</span>
            <div><span class="sym">{r.get("Symbol","")}</span>{bar_html}</div>
            {ltp_str}
            {val_str}
        </div>"""
    html += "</div>"
    return html


def _signal_class(signal: str) -> str:
    return {
        "STRONG BUY":  "signal-strongbuy",
        "BUY":         "signal-buy",
        "HOLD":        "signal-hold",
        "SELL":        "signal-sell",
        "STRONG SELL": "signal-strongsell",
    }.get(signal, "signal-hold")


def _signal_emoji(signal: str) -> str:
    return {
        "STRONG BUY":  "🚀 STRONG BUY",
        "BUY":         "📈 BUY",
        "HOLD":        "⏸️ HOLD",
        "SELL":        "📉 SELL",
        "STRONG SELL": "🔴 STRONG SELL",
    }.get(signal, signal)


# --------------------------------------------------------------------------- #
#  PAGE: Dashboard                                                             #
# --------------------------------------------------------------------------- #

def page_dashboard() -> None:
    st.markdown("## 📊 Market Dashboard")

    try:
        mkt = du.fetch_market_summary()
    except Exception as e:
        st.error(f"Market data error: {e}")
        mkt = {"index": 0, "change": 0, "change_pct": 0, "turnover": 0, "transactions": 0, "market_open": False}

    clr   = "up" if mkt["change"] >= 0 else "down"
    arrow = "▲" if mkt["change"] >= 0 else "▼"
    kpi_cols = st.columns(5)
    kpi_data = [
        ("NEPSE Index",   f"{mkt['index']:,.2f}",            f'{arrow} {abs(mkt["change"]):.2f} ({abs(mkt["change_pct"]):.2f}%)', clr),
        ("Turnover",      f"{mkt['turnover']/1e7:.1f} Cr",   "Today's turnover",                                                  "neu"),
        ("Transactions",  f"{mkt['transactions']:,}",         "Total trades",                                                      "neu"),
        ("Market Status", "Open" if mkt["market_open"] else "Closed",
         "Trading active" if mkt["market_open"] else "Next: Mon 11:00",
         "up" if mkt["market_open"] else "down"),
        ("Last Updated",  datetime.datetime.now().strftime("%H:%M:%S"),
         datetime.datetime.now().strftime("%b %d, %Y"), "neu"),
    ]
    for col, (label, val, sub, c) in zip(kpi_cols, kpi_data):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="font-size:1.3rem">{val}</div>'
            f'<div class="kpi-sub {c}">{sub}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Fetch sector data
    with st.spinner("Fetching live market data…"):
        _day_seed = int(datetime.date.today().strftime("%Y%m%d"))
        _day_rng  = random.Random(_day_seed)
        sector_samples: Dict[str, List[str]] = {}
        all_syms: List[str] = []
        for sector, tickers in NEPSE_STOCKS.items():
            sample = _day_rng.sample(tickers, min(6, len(tickers)))
            sector_samples[sector] = sample
            all_syms.extend(sample)
        all_syms    = sorted(set(all_syms))
        prices_all  = du.fetch_multiple_live_prices(all_syms)

        sector_prices: Dict[str, Dict] = {}
        for sector, sample in sector_samples.items():
            chgs = [prices_all[s]["change_pct"] for s in sample if s in prices_all and prices_all[s].get("change_pct") is not None]
            sector_prices[sector] = {"avg_chg": round(np.mean(chgs), 2) if chgs else 0.0}

        rows_all = []
        for sym, d in prices_all.items():
            ltp  = d.get("ltp")  or 0
            chg  = d.get("change_pct") or 0
            vol  = d.get("volume") or 0
            turn = d.get("turnover") or ltp * vol
            if ltp > 0:
                rows_all.append({"Symbol": sym, "LTP": ltp, "Change%": chg, "Volume": vol, "Turnover": turn})
        df_all = pd.DataFrame(rows_all) if rows_all else pd.DataFrame()

    col_main, col_right = st.columns([3, 1])

    with col_right:
        st.markdown("**📂 Sector Performance**")
        st.markdown(_sector_panel_html(sector_prices), unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        if not df_all.empty:
            gainers  = df_all.nlargest(9, "Change%").to_dict("records")
            losers   = df_all.nsmallest(9, "Change%").to_dict("records")
            top_vol  = df_all.nlargest(9, "Volume").to_dict("records")
            top_turn = df_all.nlargest(9, "Turnover").to_dict("records")
        else:
            gainers = losers = top_vol = top_turn = []

        g_col, l_col = st.columns(2)
        with g_col:
            st.markdown(_movers_html("Gainers", "🚀", gainers, "Change%", "pct"), unsafe_allow_html=True)
        with l_col:
            st.markdown(_movers_html("Losers", "📉", losers, "Change%", "pct"), unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        v_col, t_col = st.columns(2)
        with v_col:
            st.markdown(_movers_html("Top Volume", "📊", top_vol, "Volume", "vol"), unsafe_allow_html=True)
        with t_col:
            st.markdown(_movers_html("Top Turnover", "💰", top_turn, "Turnover", "turn"), unsafe_allow_html=True)

    with col_main:
        st.markdown("**📈 NEPSE Index — Historical**")
        with st.spinner("Loading chart…"):
            idx_hist = du.compute_indicators_cached(
                "NEPSE", 365, int(mkt["index"]) if mkt["index"] > 0 else 2782
            )
        fig_idx = build_ohlcv_chart(idx_hist, "NEPSE", overlays=["MA20", "MA50"])
        st.plotly_chart(fig_idx, use_container_width=True)

        st.markdown("**🌍 Sector Heatmap**")
        sect_df = pd.DataFrame([
            {"Sector": k, "Avg Change%": v["avg_chg"], "Stocks": len(NEPSE_STOCKS.get(k, []))}
            for k, v in sector_prices.items()
        ]).sort_values("Avg Change%", ascending=False)
        fig_heat = px.treemap(
            sect_df, path=["Sector"], values="Stocks",
            color="Avg Change%",
            color_continuous_scale=["#ff3d5a", "#182030", "#00e5a0"],
            color_continuous_midpoint=0,
        )
        fig_heat.update_layout(**_get_layout(), height=290)
        fig_heat.update_traces(textinfo="label+value", textfont_size=11)
        st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("---")
    st.markdown("**⭐ Watchlist Snapshot**")
    if st.session_state["watchlist"]:
        wl_prices = du.fetch_multiple_live_prices(st.session_state["watchlist"])
        wl_cols   = st.columns(min(len(st.session_state["watchlist"]), 5))
        for col, sym in zip(wl_cols, st.session_state["watchlist"][:5]):
            d   = wl_prices.get(sym, {})
            ltp = d.get("ltp") or 0.0
            chg = d.get("change_pct") or 0.0
            cls = "up" if chg >= 0 else "down"
            arrow2 = "▲" if chg >= 0 else "▼"
            col.markdown(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">{sym} <span style="color:var(--text-faint);font-size:0.64rem">{STOCK_SECTOR_MAP.get(sym,"")[:6]}</span></div>'
                f'<div class="kpi-value" style="font-size:1.1rem">Rs {ltp:,.2f}</div>'
                f'<div class="kpi-sub {cls}">{arrow2} {abs(chg):.2f}%</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="info-box">Add stocks to your watchlist to see them here.</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
#  PAGE: Charts                                                                #
# --------------------------------------------------------------------------- #

def page_charts() -> None:
    st.markdown("## 🕯️ Professional Charts")

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        sym = st.selectbox(
            "Symbol",
            ALL_STOCKS,
            index=ALL_STOCKS.index(st.session_state["selected_stock"])
                  if st.session_state["selected_stock"] in ALL_STOCKS else 0,
            key="chart_sym",
        )
    with c2:
        overlays = st.multiselect(
            "Overlays",
            ["MA5", "MA10", "MA20", "MA50", "MA200", "BB", "KC", "DC", "Ichimoku", "PSAR"],
            default=["MA20", "MA50", "BB"],
            key="chart_overlays",
        )
    with c3:
        days = st.selectbox("Period", [90, 180, 365, 730, 1095], index=2, key="chart_days_sel",
                            format_func=lambda d: {90:"3M",180:"6M",365:"1Y",730:"2Y",1095:"3Y"}.get(d,str(d)))

    indicators = st.multiselect(
        "Indicator Panels",
        ["RSI", "MACD", "Stoch", "CCI", "ADX", "CMF", "MFI"],
        default=["RSI", "MACD"],
        key="chart_inds",
    )

    st.session_state["selected_stock"] = sym

    with st.spinner(f"Loading {sym}…"):
        ltp, chg, vol = du.fetch_single_live_price(sym)
        df = du.compute_indicators_cached(sym, days=days, base_price=ltp)

    # Chart header
    arrow2 = "▲" if (chg or 0) >= 0 else "▼"
    cls    = "up" if (chg or 0) >= 0 else "down"
    st.markdown(
        f'<div class="chart-header">'
        f'<div><span class="chart-sym">{sym}</span>'
        f'<span style="color:var(--text-faint);font-size:0.75rem;margin-left:8px">{STOCK_SECTOR_MAP.get(sym,"")}</span></div>'
        f'<div style="text-align:right">'
        f'<span class="chart-ltp {cls}">Rs {(ltp or 0):,.2f}</span>'
        f'<span class="{cls}" style="font-size:0.82rem;margin-left:10px;font-weight:600">{arrow2} {abs(chg or 0):.2f}%</span>'
        f'<span style="color:var(--text-faint);font-size:0.72rem;margin-left:10px">Vol: {(vol or 0):,}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    fig = build_pro_chart(df, sym, overlays, indicators)
    st.plotly_chart(fig, use_container_width=True, config={
        "scrollZoom": True,
        "displayModeBar": True,
        "modeBarButtonsToAdd": ["drawline", "drawopenpath", "eraseshape"],
        "modeBarButtonsToRemove": ["autoScale2d", "lasso2d"],
        "toImageButtonOptions": {"format": "png", "filename": f"{sym}_chart", "scale": 2},
    })

    # Quick indicator summary
    if len(df) > 0:
        latest = df.iloc[-1]
        st.markdown("**📊 Indicator Snapshot**")
        ic1, ic2, ic3, ic4, ic5, ic6 = st.columns(6)
        def _kv(col, label, val, fmt="%.1f", cls_fn=None):
            v = float(val) if not pd.isna(val) else 0.0
            c = cls_fn(v) if cls_fn else "neu"
            col.markdown(
                f'<div class="kpi-card" style="padding:0.6rem 0.8rem">'
                f'<div class="kpi-label">{label}</div>'
                f'<div class="kpi-value" style="font-size:1.0rem {"; color:var(--up)" if c=="up" else ("; color:var(--down)" if c=="down" else "")}">'
                f'{fmt % v}</div></div>',
                unsafe_allow_html=True,
            )
        _kv(ic1, "RSI", latest.get("RSI", 50),   "%.1f", lambda v: "up" if v<35 else ("down" if v>65 else "neu"))
        _kv(ic2, "MACD Hist", latest.get("MACD_Hist", 0), "%.3f", lambda v: "up" if v>0 else "down")
        _kv(ic3, "ADX",  latest.get("ADX",  0),  "%.1f", lambda v: "up" if v>25 else "neu")
        _kv(ic4, "CCI",  latest.get("CCI",  0),  "%.0f", lambda v: "up" if v<-100 else ("down" if v>100 else "neu"))
        _kv(ic5, "MFI",  latest.get("MFI",  50), "%.1f", lambda v: "up" if v<25 else ("down" if v>75 else "neu"))
        _kv(ic6, "Stoch K", latest.get("Stoch_K", 50), "%.1f", lambda v: "up" if v<25 else ("down" if v>75 else "neu"))


# --------------------------------------------------------------------------- #
#  PAGE: AI Signals                                                            #
# --------------------------------------------------------------------------- #

def page_ai() -> None:
    st.markdown("## 🤖 AI Signals & Analysis")
    st.markdown(
        '<div class="info-box">5-model ensemble (RF + GB + ET + XGBoost + LightGBM) with '
        'stacking, Platt calibration, and 60+ technical features. '
        'TimeSeriesSplit(7) cross-validation. Multi-horizon target (3d/5d/10d).</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        sym  = st.selectbox("Select Stock", ALL_STOCKS,
                            index=ALL_STOCKS.index(st.session_state["selected_stock"])
                            if st.session_state["selected_stock"] in ALL_STOCKS else 0,
                            key="ai_sym")
    with c2:
        days = st.selectbox("Training Data", [365, 730, 1095, 1825], index=1,
                            format_func=lambda d: f"{d//365}Y",
                            key="ai_days")

    st.session_state["selected_stock"] = sym
    run_col, _ = st.columns([1, 3])
    if not run_col.button("▶ Run AI Analysis", use_container_width=True):
        st.markdown('<div class="info-box">Select a stock and click Run AI Analysis to generate signals.</div>', unsafe_allow_html=True)
        return

    prog = st.progress(0, text="Fetching live price…")
    ltp, chg, vol = du.fetch_single_live_price(sym)
    prog.progress(15, text="Generating historical data…")
    df = du.compute_indicators_cached(sym, days=days, base_price=ltp)
    prog.progress(55, text="Training 5-model ensemble…")
    result = du.train_ai_model(sym, df)
    prog.progress(100, text="Done!")
    time.sleep(0.3)
    prog.empty()

    if result is None:
        st.error("Insufficient data for model training. Try a longer period or a different stock.")
        return

    st.session_state["ai_result"] = result

    signal = result["signal"]
    prob   = result["buy_probability"]
    blend  = result["blended_score"]
    sig_cls = _signal_class(signal)
    sig_lbl = _signal_emoji(signal)

    # ── Main signal + score ────────────────────────────────────────────────
    col_sig, col_score, col_meta = st.columns([2, 1, 2])

    with col_sig:
        pct_str = f"{blend*100:.1f}%"
        st.markdown(
            f'<div class="signal-card {sig_cls}" style="padding:1.5rem 2rem;">'
            f'<div style="font-size:1.6rem;letter-spacing:0.02em">{sig_lbl}</div>'
            f'<div style="font-size:0.82rem;opacity:0.75;margin-top:6px;font-weight:400">Blended Score: {pct_str}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_score:
        prob_pct = int(round(prob * 100))
        col_color = C_UP if prob >= 0.55 else (C_DOWN if prob < 0.45 else C_GOLD)
        st.markdown(
            f'<div class="kpi-card" style="text-align:center;padding:1.2rem">'
            f'<div class="kpi-label">ML Probability</div>'
            f'<div class="score-value" style="color:{col_color}">{prob_pct}%</div>'
            f'<div class="score-label">Buy within 5d</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_meta:
        n_mod = result.get("n_models", 3)
        xgb_s = "✅ XGBoost" if result.get("has_xgb") else "⚠️ XGBoost (not installed)"
        lgb_s = "✅ LightGBM" if result.get("has_lgb") else "⚠️ LightGBM (not installed)"
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Model Ensemble</div>'
            f'<div style="font-size:0.78rem;color:var(--text-body);line-height:1.8">'
            f'RF + GradBoost + ExtraTrees<br>{xgb_s}<br>{lgb_s}'
            f'</div>'
            f'<div class="kpi-label" style="margin-top:8px">Stacking + Calibration</div>'
            f'<div style="font-size:0.78rem;color:var(--accent)">LogisticRegression meta-learner</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── CV metrics ────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    cv_acc  = result.get("cv_accuracy", 0)
    cv_f1   = result.get("cv_f1", 0)
    cv_auc  = result.get("cv_auc", 0)
    metrics = [
        ("CV Accuracy",   f"{cv_acc*100:.1f}%",  "up" if cv_acc > 0.55 else "neu"),
        ("CV F1 Score",   f"{cv_f1:.3f}",         "up" if cv_f1  > 0.50 else "neu"),
        ("CV ROC-AUC",    f"{cv_auc:.3f}",        "up" if cv_auc > 0.55 else "neu"),
        ("Features",      str(result["n_features"]), "neu"),
        ("Train Samples", str(result["n_samples"]),  "neu"),
        ("Bull/Bear",     f"{result['bull_count']} / {result['bear_count']}", "up" if result['bull_count'] > result['bear_count'] else "down"),
    ]
    for col, (label, val, c) in zip([m1, m2, m3, m4, m5, m6], metrics):
        col.markdown(
            f'<div class="kpi-card" style="padding:0.7rem 0.9rem">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="font-size:1.1rem">{val}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Technical consensus grid ───────────────────────────────────────────
    col_cons, col_imp = st.columns([1, 1])

    with col_cons:
        st.markdown("**⚡ Indicator Consensus**")
        scores = result.get("signal_scores", {})
        LABELS = {
            "RSI": "RSI (14)",  "MACD": "MACD Hist", "ADX": "ADX+DI",
            "BB": "Bollinger",  "OBV": "OBV Signal", "CMF": "CMF (20)",
            "PSAR": "Parabolic SAR", "Stoch": "Stochastic",
            "CCI": "CCI (20)", "EMA": "EMA Cross",
        }
        items_html = ""
        for key, v in scores.items():
            label = LABELS.get(key, key)
            if v > 0:
                cls2, pill, pill_cls, icon = "c-bull", "BUY", "c-pill-bull", "▲"
            elif v < 0:
                cls2, pill, pill_cls, icon = "c-bear", "SELL", "c-pill-bear", "▼"
            else:
                cls2, pill, pill_cls, icon = "c-neut", "NEUTRAL", "c-pill-neut", "—"
            items_html += (
                f'<div class="consensus-item {cls2}">'
                f'<span style="font-size:0.74rem;font-weight:600">{label}</span>'
                f'<span class="c-pill {pill_cls}">{icon} {pill}</span>'
                f'</div>'
            )
        st.markdown(f'<div class="consensus-grid">{items_html}</div>', unsafe_allow_html=True)

    with col_imp:
        st.markdown("**🏆 Feature Importance**")
        if result.get("feature_importance") is not None and len(result["feature_importance"]) > 0:
            fi = result["feature_importance"].head(12)
            fig_fi = go.Figure(go.Bar(
                x=fi.values, y=fi.index, orientation="h",
                marker=dict(
                    color=[f"rgba(0,229,160,{0.4 + 0.6*v/fi.values.max()})" for v in fi.values],
                    line_width=0,
                ),
            ))
            _apply(fig_fi, h=340)
            fig_fi.update_layout(showlegend=False, xaxis_title="Importance",
                                 margin=dict(l=110, r=20, t=20, b=40))
            fig_fi.update_xaxes(tickformat=".3f")
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance not available.")

    st.markdown("---")

    # ── Price chart with AI signal overlaid ───────────────────────────────
    st.markdown("**📈 Price Action + Probability Gauge**")
    df90 = df.tail(90).copy()
    if len(df90) > 0:
        fig_c = build_ohlcv_chart(df90, sym, overlays=["MA20", "MA50", "BB"])
        fig_c.update_layout(height=380)
        col_chart, col_gauge = st.columns([3, 1])
        with col_chart:
            st.plotly_chart(fig_c, use_container_width=True)
        with col_gauge:
            # Animated probability gauges for each indicator group
            st.markdown("**Signal Gauges**")
            GAUGES = [
                ("RSI",     scores.get("RSI", 0)),
                ("MACD",    scores.get("MACD", 0)),
                ("ADX",     scores.get("ADX", 0)),
                ("Volume",  scores.get("OBV", 0)),
                ("CMF",     scores.get("CMF", 0)),
                ("EMA",     scores.get("EMA", 0)),
            ]
            gauge_html = ""
            for lbl, sc in GAUGES:
                pct   = int((sc + 1) / 2 * 100)
                clr   = "#00e5a0" if sc > 0 else ("#ff3d5a" if sc < 0 else "#4a6080")
                label = "Bull" if sc > 0 else ("Bear" if sc < 0 else "Neut")
                gauge_html += (
                    f'<div class="gauge-wrap">'
                    f'<span class="gauge-label">{lbl}</span>'
                    f'<div class="gauge-bar"><div class="gauge-fill" style="width:{pct}%;background:{clr}"></div></div>'
                    f'<span class="gauge-val" style="color:{clr}">{label}</span>'
                    f'</div>'
                )
            # Blended score bar
            blend_pct = int(blend * 100)
            blend_clr = "#00e5a0" if blend >= 0.55 else ("#ff3d5a" if blend < 0.45 else "#f5a700")
            gauge_html += (
                f'<hr style="margin:8px 0">'
                f'<div class="gauge-wrap">'
                f'<span class="gauge-label" style="font-weight:700;color:var(--text-body)">Score</span>'
                f'<div class="gauge-bar"><div class="gauge-fill" style="width:{blend_pct}%;background:{blend_clr}"></div></div>'
                f'<span class="gauge-val" style="color:{blend_clr};font-weight:700">{blend_pct}%</span>'
                f'</div>'
            )
            st.markdown(gauge_html, unsafe_allow_html=True)

    st.markdown("---")
    # ── Batch scan top stocks ──────────────────────────────────────────────
    st.markdown("**🔍 Quick AI Scan — Top Stocks**")
    st.markdown('<div class="info-box">Fast scan using pre-trained signals on the last 365 days. '
                'Uses only RF for speed. Full analysis above is the primary signal.</div>', unsafe_allow_html=True)
    scan_stocks = ["NABIL", "NICA", "NTC", "UPPER", "HIDCL", "HBL", "EBL", "NLIC", "CHCL", "ADBL"]

    if st.button("🔍 Run Batch Scan", use_container_width=False):
        scan_results = []
        with st.spinner("Scanning…"):
            for s_sym in scan_stocks:
                try:
                    s_df     = du.compute_indicators_cached(s_sym, 365)
                    s_result = du.train_ai_model(s_sym, s_df)
                    if s_result:
                        scan_results.append({
                            "Symbol":  s_sym,
                            "Signal":  s_result["signal"],
                            "Score%":  round(s_result["blended_score"] * 100, 1),
                            "Accuracy":f"{s_result['cv_accuracy']*100:.1f}%",
                            "Sector":  STOCK_SECTOR_MAP.get(s_sym, ""),
                        })
                except Exception:
                    pass

        if scan_results:
            scan_df = pd.DataFrame(scan_results).sort_values("Score%", ascending=False)
            def _sig_style(v):
                if "BUY" in str(v):   return "color:#00e5a0;font-weight:700"
                if "SELL" in str(v):  return "color:#ff3d5a;font-weight:700"
                return "color:#f5a700"
            st.dataframe(
                scan_df.style.map(_sig_style, subset=["Signal"]),
                use_container_width=True, height=280,
            )


# --------------------------------------------------------------------------- #
#  PAGE: Screener                                                              #
# --------------------------------------------------------------------------- #

def page_screener() -> None:
    st.markdown("## 📋 Stock Screener")
    st.markdown('<div class="info-box">Filter NEPSE stocks by sector, change %, and volume. '
                'Live data is fetched in bulk — first load may take a moment.</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        sectors = ["All Sectors"] + list(NEPSE_STOCKS.keys())
        sel_sector = st.selectbox("Sector", sectors, key="sc_sector")
    with c2:
        min_chg = st.slider("Min Change%", -10.0, 0.0, -5.0, step=0.5, key="sc_min_chg")
    with c3:
        max_chg = st.slider("Max Change%", 0.0, 15.0, 10.0, step=0.5, key="sc_max_chg")
    with c4:
        min_vol = st.number_input("Min Volume", value=0, step=1000, key="sc_min_vol")

    if sel_sector == "All Sectors":
        pool = ALL_STOCKS
    else:
        pool = NEPSE_STOCKS.get(sel_sector, [])

    if not pool:
        st.info("No stocks match.")
        return

    sample = pool if len(pool) <= 60 else random.sample(pool, 60)
    with st.spinner(f"Loading {len(sample)} stocks…"):
        prices = du.fetch_multiple_live_prices(sample)

    rows = [
        {"Symbol": sym, "Sector": STOCK_SECTOR_MAP.get(sym, ""),
         "LTP": d["ltp"], "Change%": d["change_pct"],
         "Volume": d["volume"], "Turnover": d.get("turnover", 0)}
        for sym, d in prices.items()
        if d.get("ltp") and d.get("change_pct") is not None
        and min_chg <= d["change_pct"] <= max_chg
        and d.get("volume", 0) >= min_vol
    ]

    if not rows:
        st.warning("No stocks match the current filters.")
        return

    df_sc = pd.DataFrame(rows).sort_values("Change%", ascending=False).reset_index(drop=True)
    st.markdown(f"**{len(df_sc)} stocks matched**")

    def _chg_style(v):
        if isinstance(v, float):
            return "color: #00e5a0; font-weight:600" if v > 0 else "color: #ff3d5a; font-weight:600"
        return ""

    st.dataframe(
        df_sc.style
            .map(_chg_style, subset=["Change%"])
            .format({"LTP": "{:.2f}", "Change%": "{:+.2f}%", "Volume": "{:,.0f}", "Turnover": "{:,.0f}"}),
        use_container_width=True, height=440,
    )

    # Sector bar
    if len(df_sc) > 2:
        st.markdown("---")
        sector_avg = df_sc.groupby("Sector")["Change%"].mean().sort_values()
        colors = [C_UP if v >= 0 else C_DOWN for v in sector_avg.values]
        fig_sc = go.Figure(go.Bar(x=sector_avg.values, y=sector_avg.index, orientation="h",
            marker=dict(color=colors, line_width=0)))
        _apply(fig_sc, "Sector Average Change%", h=max(200, 30 * len(sector_avg)))
        fig_sc.update_layout(showlegend=False)
        fig_sc.update_xaxes(ticksuffix="%")
        st.plotly_chart(fig_sc, use_container_width=True)


# --------------------------------------------------------------------------- #
#  PAGE: Portfolio                                                             #
# --------------------------------------------------------------------------- #

def page_portfolio() -> None:
    st.markdown("## 💼 Portfolio Tracker")

    c1, c2, c3 = st.columns(3)
    with c1:
        add_sym = st.selectbox("Symbol", ALL_STOCKS, key="port_sym")
    with c2:
        add_qty = st.number_input("Qty", min_value=1, value=10, key="port_qty")
    with c3:
        add_price = st.number_input("Avg Buy Price (Rs)", min_value=1.0, value=100.0, key="port_price")

    if st.button("➕ Add to Portfolio", use_container_width=True):
        st.session_state["portfolio"][add_sym] = {"qty": add_qty, "avg_buy": add_price}
        st.success(f"Added {add_qty} × {add_sym} @ Rs {add_price:.2f}")
        st.rerun()

    syms = list(st.session_state["portfolio"].keys())
    if not syms:
        st.markdown('<div class="info-box">Your portfolio is empty. Add positions above.</div>', unsafe_allow_html=True)
        return

    with st.spinner("Updating portfolio prices…"):
        prices = du.fetch_multiple_live_prices(syms)

    rows = []
    for sym, pos in st.session_state["portfolio"].items():
        ltp   = (prices.get(sym, {}).get("ltp") or pos["avg_buy"])
        qty   = pos["qty"]
        inv   = qty * pos["avg_buy"]
        curr  = qty * ltp
        pl    = curr - inv
        pl_pct= (pl / inv * 100) if inv else 0
        rows.append({"Symbol": sym, "Qty": qty, "Avg Buy": pos["avg_buy"],
                     "LTP": ltp, "Invested": inv, "Current": curr,
                     "P&L": pl, "P&L%": pl_pct})

    port_df = pd.DataFrame(rows)
    total_inv  = port_df["Invested"].sum()
    total_curr = port_df["Current"].sum()
    total_pl   = total_curr - total_inv
    total_pl_p = (total_pl / total_inv * 100) if total_inv else 0

    k1, k2, k3, k4 = st.columns(4)
    k_data = [
        ("Invested",    f"Rs {total_inv:,.0f}",  "neu"),
        ("Current",     f"Rs {total_curr:,.0f}", "up" if total_curr >= total_inv else "down"),
        ("Total P&L",   f"Rs {total_pl:+,.0f}",  "up" if total_pl >= 0 else "down"),
        ("Return",      f"{total_pl_p:+.2f}%",   "up" if total_pl_p >= 0 else "down"),
    ]
    for col, (label, val, c) in zip([k1, k2, k3, k4], k_data):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="font-size:1.2rem">{val}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    def _pl_style(v):
        if isinstance(v, float):
            return "color: #00e5a0; font-weight:600" if v >= 0 else "color: #ff3d5a; font-weight:600"
        return ""

    st.dataframe(
        port_df.style.map(_pl_style, subset=["P&L", "P&L%"]).format({
            "Avg Buy": "{:.2f}", "LTP": "{:.2f}",
            "Invested": "{:,.0f}", "Current": "{:,.0f}",
            "P&L": "{:+,.0f}", "P&L%": "{:+.2f}%",
        }),
        use_container_width=True, height=260,
    )

    col_pie, col_bar = st.columns(2)
    with col_pie:
        fig_pie = px.pie(port_df, names="Symbol", values="Current", hole=0.45,
                         color_discrete_sequence=[C_UP, C_BLUE, C_GOLD, C_DOWN, C_PURP, C_CYAN])
        _apply(fig_pie, "Portfolio Allocation", h=310)
        st.plotly_chart(fig_pie, use_container_width=True)
    with col_bar:
        colors  = [C_UP if v >= 0 else C_DOWN for v in port_df["P&L"]]
        fig_bar = go.Figure(go.Bar(x=port_df["Symbol"], y=port_df["P&L"],
            marker_color=colors, marker_line_width=0))
        _apply(fig_bar, "P&L per Holding", h=310)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    col_rem, _ = st.columns([2, 5])
    with col_rem:
        rem_sym = st.selectbox("Remove Symbol", syms, key="rem_sym")
        if st.button("🗑️ Remove Position", use_container_width=True):
            del st.session_state["portfolio"][rem_sym]
            st.success(f"Removed {rem_sym}.")
            st.rerun()


# --------------------------------------------------------------------------- #
#  PAGE: Backtest                                                              #
# --------------------------------------------------------------------------- #

def page_backtest() -> None:
    st.markdown("## ⚡ Strategy Backtester")
    st.markdown(
        '<div class="info-box">Simulate a trading strategy on generated historical data. '
        'Tracks equity curve and reports Sharpe ratio, max drawdown, and total return.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        bt_sym  = st.selectbox("Stock", ALL_STOCKS, key="bt_sym")
        bt_days = st.slider("Period (days)", 90, 730, 365)
    with c2:
        strategy = st.selectbox("Strategy",
            ["RSI Reversal", "MACD Crossover", "MA Crossover", "Bollinger Mean Revert",
             "Stoch Reversal", "CCI Reversal", "PSAR Trend"])
        initial_capital = st.number_input("Capital (Rs)", value=100000, step=10000)
    with c3:
        stop_loss   = st.slider("Stop Loss %",   0, 20, 5)
        take_profit = st.slider("Take Profit %", 0, 50, 15)

    if not st.button("▶ Run Backtest", use_container_width=True):
        return

    with st.spinner("Running backtest…"):
        ltp, _, _ = du.fetch_single_live_price(bt_sym)
        hist = du.generate_historical_data(bt_sym, days=bt_days, base_price=ltp)
        hist = du.compute_indicators(hist)
        hist = hist.dropna(subset=["RSI", "MACD", "MA20", "MA50"]).copy()

        hist["Signal"] = 0
        if strategy == "RSI Reversal":
            hist["Signal"] = np.where(hist["RSI"] < 30, 1, np.where(hist["RSI"] > 70, -1, 0))
        elif strategy == "MACD Crossover":
            cu = (hist["MACD"] > hist["MACD_Signal"]) & (hist["MACD"].shift(1) <= hist["MACD_Signal"].shift(1))
            cd = (hist["MACD"] < hist["MACD_Signal"]) & (hist["MACD"].shift(1) >= hist["MACD_Signal"].shift(1))
            hist["Signal"] = np.where(cu, 1, np.where(cd, -1, 0))
        elif strategy == "MA Crossover":
            cu = (hist["MA20"] > hist["MA50"]) & (hist["MA20"].shift(1) <= hist["MA50"].shift(1))
            cd = (hist["MA20"] < hist["MA50"]) & (hist["MA20"].shift(1) >= hist["MA50"].shift(1))
            hist["Signal"] = np.where(cu, 1, np.where(cd, -1, 0))
        elif strategy == "Bollinger Mean Revert":
            hist["Signal"] = np.where(hist["Close"] < hist["BB_Lower"], 1,
                                      np.where(hist["Close"] > hist["BB_Upper"], -1, 0))
        elif strategy == "Stoch Reversal":
            hist["Signal"] = np.where(hist["Stoch_K"] < 20, 1,
                                      np.where(hist["Stoch_K"] > 80, -1, 0))
        elif strategy == "CCI Reversal":
            hist["Signal"] = np.where(hist["CCI"] < -100, 1, np.where(hist["CCI"] > 100, -1, 0))
        elif strategy == "PSAR Trend" and "PSAR_Trend" in hist.columns:
            cu = (hist["PSAR_Trend"] > 0) & (hist["PSAR_Trend"].shift(1) <= 0)
            cd = (hist["PSAR_Trend"] < 0) & (hist["PSAR_Trend"].shift(1) >= 0)
            hist["Signal"] = np.where(cu, 1, np.where(cd, -1, 0))

        cash     = float(initial_capital)
        position = entry_price = 0.0
        equity: List[float] = []

        for _, row in hist.iterrows():
            price = float(row["Close"])
            sig   = int(row["Signal"])
            if position > 0 and entry_price > 0:
                pnl_pct = (price - entry_price) / entry_price * 100
                if pnl_pct <= -stop_loss or pnl_pct >= take_profit:
                    cash, position, entry_price = position * price, 0.0, 0.0
            if sig == 1 and position == 0 and price > 0:
                position, entry_price, cash = cash / price, price, 0.0
            elif sig == -1 and position > 0:
                cash, position, entry_price = position * price, 0.0, 0.0
            equity.append(cash + position * price)

        hist["Equity"]    = equity
        hist["Drawdown"]  = (hist["Equity"].cummax() - hist["Equity"]) / hist["Equity"].cummax() * 100
        hist["Bh_Equity"] = initial_capital * (hist["Close"] / hist["Close"].iloc[0])

        final_val  = equity[-1] if equity else initial_capital
        total_ret  = (final_val / initial_capital - 1) * 100
        max_dd     = hist["Drawdown"].max()
        daily_ret  = hist["Equity"].pct_change().dropna()
        sharpe     = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0
        bh_ret     = (hist["Bh_Equity"].iloc[-1] / initial_capital - 1) * 100
        n_trades   = (hist["Signal"] != 0).sum()
        win_trades = 0
        if n_trades > 0:
            sig_idx = hist[hist["Signal"] != 0].index
            for i in range(len(sig_idx) - 1):
                if hist.loc[sig_idx[i], "Signal"] == 1:
                    entry = hist.loc[sig_idx[i], "Close"]
                    exit_ = hist.loc[sig_idx[i + 1], "Close"]
                    if exit_ > entry:
                        win_trades += 1

    kpi_cols = st.columns(6)
    for col, (label, value) in zip(kpi_cols, [
        ("Final Value",  f"Rs {final_val:,.0f}"),
        ("Total Return", f"{total_ret:+.2f}%"),
        ("B&H Return",   f"{bh_ret:+.2f}%"),
        ("Sharpe",       f"{sharpe:.2f}"),
        ("Max Drawdown", f"{max_dd:.2f}%"),
        ("# Trades",     str(n_trades)),
    ]):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="font-size:1.1rem">{value}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=hist.index, y=hist["Equity"], name=strategy,
        line=dict(color=C_BLUE, width=2)))
    fig_eq.add_trace(go.Scatter(x=hist.index, y=hist["Bh_Equity"], name="Buy & Hold",
        line=dict(color=C_GOLD, width=1.5, dash="dash")))
    _apply(fig_eq, "Equity Curve", h=360)
    st.plotly_chart(fig_eq, use_container_width=True)

    fig_dd = go.Figure(go.Scatter(x=hist.index, y=-hist["Drawdown"], fill="tozeroy",
        name="Drawdown", line=dict(color=C_DOWN, width=1)))
    _apply(fig_dd, "Drawdown (%)", h=190)
    st.plotly_chart(fig_dd, use_container_width=True)

    st.markdown("**Signal Log (last 30)**")
    trade_df = hist[hist["Signal"] != 0][["Close", "Signal", "Equity"]].copy()
    trade_df["Action"] = trade_df["Signal"].map({1: "BUY", -1: "SELL"})
    trade_df = trade_df.rename(columns={"Close": "Price", "Equity": "Portfolio Value"}).tail(30)
    def _action_style(v):
        return "color:#00e5a0;font-weight:700" if v == "BUY" else "color:#ff3d5a;font-weight:700"
    st.dataframe(
        trade_df[["Price", "Action", "Portfolio Value"]].style
            .map(_action_style, subset=["Action"])
            .format({"Price": "{:.2f}", "Portfolio Value": "{:,.0f}"}),
        use_container_width=True, height=260,
    )


# --------------------------------------------------------------------------- #
#  PAGE: History                                                               #
# --------------------------------------------------------------------------- #

def page_history() -> None:
    st.markdown("## 📜 Full Stock History")
    st.markdown(
        '<div class="info-box">Full simulated history from estimated IPO date to today. '
        'Scroll-zoom, pan, and range buttons for navigation.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        symbol = st.selectbox("Symbol", ALL_STOCKS,
            index=ALL_STOCKS.index(st.session_state["selected_stock"])
            if st.session_state["selected_stock"] in ALL_STOCKS else 0,
            key="hist_sym")
    with c2:
        overlays = st.multiselect("Overlays", ["MA20", "MA50", "MA200", "BB", "MA5", "MA10"],
            default=["MA50", "MA200"], key="hist_overlays")
    with c3:
        indicators = st.multiselect("Indicators", ["RSI", "MACD", "Stoch", "CCI", "ADX"],
            default=["RSI"], key="hist_indicators")

    st.session_state["selected_stock"] = symbol
    rng_seed   = abs(hash(symbol)) % (2**16)
    years_back = (rng_seed % 18) + 5
    total_days = years_back * 252

    with st.spinner(f"Loading full history for {symbol} (~{years_back} years)…"):
        ltp, chg, _ = du.fetch_single_live_price(symbol)
        hist_full   = du.compute_indicators_cached(symbol, total_days, int(ltp or 0))

    ath       = hist_full["High"].max()
    atl       = hist_full["Low"].min()
    ath_date  = hist_full["High"].idxmax().strftime("%b %Y")
    atl_date  = hist_full["Low"].idxmin().strftime("%b %Y")
    first_p   = hist_full["Close"].iloc[0]
    last_p    = hist_full["Close"].iloc[-1]
    total_ret = (last_p / first_p - 1) * 100
    annualised= ((last_p / first_p) ** (1 / years_back) - 1) * 100

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    cards = [
        ("All-Time High",  f"Rs {ath:,.2f}",      ath_date,       "up"),
        ("All-Time Low",   f"Rs {atl:,.2f}",       atl_date,       "down"),
        ("Total Return",   f"{total_ret:+.1f}%",   f"{years_back}Y period", "up" if total_ret >= 0 else "down"),
        ("Ann. Return",    f"{annualised:+.1f}%",  "CAGR",                  "up" if annualised >= 0 else "down"),
        ("History",        f"{years_back} Years",  hist_full.index[0].strftime("%b %Y") + " → today", "neu"),
        ("Current Price",  f"Rs {last_p:,.2f}",    f"{chg:+.2f}%" if chg else "—", "up" if (chg or 0) >= 0 else "down"),
    ]
    for col, (label, val, sub, cls) in zip([k1, k2, k3, k4, k5, k6], cards):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="font-size:1.05rem">{val}</div>'
            f'<div class="kpi-sub {cls}">{sub}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    fig_full = build_pro_chart(hist_full, symbol, overlays, indicators)
    fig_full.update_layout(height=fig_full.layout.height + 80)
    st.plotly_chart(fig_full, use_container_width=True, config={
        "scrollZoom": True,
        "displayModeBar": True,
        "modeBarButtonsToAdd": ["drawline", "drawopenpath", "eraseshape"],
        "modeBarButtonsToRemove": ["autoScale2d", "lasso2d"],
        "toImageButtonOptions": {"format": "png", "filename": f"{symbol}_history", "scale": 2},
    })

    # Annual returns
    st.markdown("---")
    st.markdown("**📅 Yearly Returns**")
    hist_full["Year"]    = hist_full.index.year
    yearly               = hist_full.groupby("Year")["Close"].agg(["first", "last"])
    yearly["Return%"]    = (yearly["last"] / yearly["first"] - 1) * 100
    yearly["AvgVol"]     = hist_full.groupby("Year")["Volume"].mean().values
    yearly = yearly.reset_index()

    bar_colors = [C_UP if r >= 0 else C_DOWN for r in yearly["Return%"]]
    fig_yr = go.Figure()
    fig_yr.add_trace(go.Bar(x=yearly["Year"], y=yearly["Return%"], marker_color=bar_colors,
        marker_line_width=0, name="Annual Return",
        hovertemplate="<b>%{x}</b><br>Return: %{y:+.2f}%<extra></extra>"))
    fig_yr.add_hline(y=0, line_dash="dot", line_color="#3d5470", opacity=0.6)
    _apply(fig_yr, "Annual Return (%)", h=260)
    fig_yr.update_layout(showlegend=False, bargap=0.25)
    fig_yr.update_yaxes(ticksuffix="%")
    st.plotly_chart(fig_yr, use_container_width=True)

    col_vol, col_stats = st.columns([3, 2])
    with col_vol:
        st.markdown("**📊 Average Daily Volume by Year**")
        vol_colors = [C_BLUE] * len(yearly)
        max_vol_yr = yearly["AvgVol"].idxmax()
        if max_vol_yr is not None:
            vol_colors[max_vol_yr] = C_GOLD
        fig_vol = go.Figure(go.Bar(x=yearly["Year"], y=yearly["AvgVol"],
            marker_color=vol_colors, marker_line_width=0,
            hovertemplate="<b>%{x}</b><br>Avg Vol: %{y:,.0f}<extra></extra>"))
        _apply(fig_vol, h=240)
        fig_vol.update_layout(showlegend=False, bargap=0.3)
        st.plotly_chart(fig_vol, use_container_width=True)

    with col_stats:
        st.markdown("**📋 Year-by-Year Summary**")
        display_df = yearly[["Year", "first", "last", "Return%"]].copy()
        display_df.columns = ["Year", "Open", "Close", "Return%"]
        def _yr_style(v):
            if isinstance(v, float):
                return "color: #00e5a0; font-weight:600" if v > 0 else "color: #ff3d5a; font-weight:600"
            return ""
        st.dataframe(
            display_df.style.map(_yr_style, subset=["Return%"])
                .format({"Open": "{:.2f}", "Close": "{:.2f}", "Return%": "{:+.2f}%"}),
            use_container_width=True,
            height=min(35 * len(yearly) + 38, 440),
        )

    best_yr  = yearly.loc[yearly["Return%"].idxmax()]
    worst_yr = yearly.loc[yearly["Return%"].idxmin()]
    st.markdown(
        f'<div style="display:flex;gap:12px;margin-top:6px">'
        f'<div class="kpi-card" style="flex:1"><div class="kpi-label">🏆 Best Year</div>'
        f'<div class="kpi-value" style="font-size:1.1rem;color:var(--up)">'
        f'{int(best_yr["Year"])} &nbsp; {best_yr["Return%"]:+.2f}%</div></div>'
        f'<div class="kpi-card" style="flex:1"><div class="kpi-label">📉 Worst Year</div>'
        f'<div class="kpi-value" style="font-size:1.1rem;color:var(--down)">'
        f'{int(worst_yr["Year"])} &nbsp; {worst_yr["Return%"]:+.2f}%</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
#  PAGE: Watchlist                                                             #
# --------------------------------------------------------------------------- #

def page_watchlist() -> None:
    st.markdown("## ⭐ Watchlist")

    col_add, col_search = st.columns([2, 3])
    with col_add:
        available = [s for s in ALL_STOCKS if s not in st.session_state["watchlist"]]
        new_sym   = st.selectbox("Add Stock", available or ["— all added —"], key="wl_add")
        if st.button("➕ Add", use_container_width=True) and available:
            st.session_state["watchlist"].append(new_sym)
            st.rerun()
    with col_search:
        search = st.text_input("🔍 Search", placeholder="Type symbol…")

    if not st.session_state["watchlist"]:
        st.markdown('<div class="info-box">Your watchlist is empty. Add stocks above.</div>', unsafe_allow_html=True)
        return

    filtered = [s for s in st.session_state["watchlist"] if search.upper() in s] if search else st.session_state["watchlist"]
    with st.spinner("Loading watchlist prices…"):
        prices = du.fetch_multiple_live_prices(filtered)

    for sym in filtered:
        d   = prices.get(sym, {})
        ltp = d.get("ltp") or 0.0
        chg = d.get("change_pct") or 0.0
        vol = d.get("volume") or 0
        cls   = "up" if chg >= 0 else "down"
        arrow = "▲" if chg >= 0 else "▼"

        col_info, col_remove = st.columns([8, 1])
        with col_info:
            st.markdown(
                f'<div class="kpi-card" style="padding:0.7rem 1rem;margin-bottom:4px">'
                f'<div style="display:flex;justify-content:space-between;align-items:center">'
                f'<div><strong style="font-size:0.95rem;color:var(--text-sym)">{sym}</strong> '
                f'<span style="color:var(--text-faint);font-size:0.7rem">{STOCK_SECTOR_MAP.get(sym,"")}</span></div>'
                f'<div style="text-align:right">'
                f'<span style="font-size:1.05rem;font-weight:700;font-family:JetBrains Mono,monospace">Rs {ltp:,.2f}</span> '
                f'<span class="{cls}" style="font-family:JetBrains Mono,monospace;font-size:0.8rem;font-weight:700"> {arrow} {abs(chg):.2f}%</span> '
                f'<span style="color:var(--text-faint);font-size:0.72rem;margin-left:8px">Vol: {vol:,}</span>'
                f'</div></div></div>',
                unsafe_allow_html=True,
            )
        with col_remove:
            if st.button("✕", key=f"rem_{sym}", use_container_width=True):
                st.session_state["watchlist"].remove(sym)
                st.rerun()

    st.markdown("---")
    if st.button("🗑️ Clear Watchlist", use_container_width=True):
        st.session_state["watchlist"].clear()
        st.rerun()


# --------------------------------------------------------------------------- #
#  PAGE: Settings                                                              #
# --------------------------------------------------------------------------- #

def page_settings() -> None:
    st.markdown("## ⚙️ Settings & Diagnostics")

    st.subheader("Connectivity Test")
    st.markdown(
        '<div class="info-box">Tests connectivity to data sources. '
        'If endpoints fail, the app uses simulated data automatically.</div>',
        unsafe_allow_html=True,
    )

    endpoints = {
        "ShareSansar Market Summary": "https://www.sharesansar.com/market-summary",
        "ShareSansar Today Price":    "https://www.sharesansar.com/today-share-price",
        "MeroLagani (NABIL)":         "https://merolagani.com/CompanyDetail.aspx?symbol=NABIL",
        "Google (Internet check)":    "https://www.google.com",
    }

    if st.button("🔍 Run Connectivity Test", use_container_width=True):
        results = []
        for name, url in endpoints.items():
            try:
                t0      = time.time()
                r       = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
                elapsed = round(time.time() - t0, 2)
                ok      = r.status_code < 400
                results.append({"Endpoint": name, "Status": r.status_code, "Latency (s)": elapsed, "OK": "✅" if ok else "⚠️"})
            except Exception as e:
                results.append({"Endpoint": name, "Status": str(e)[:40], "Latency (s)": "—", "OK": "❌"})
        st.dataframe(pd.DataFrame(results), use_container_width=True)

    st.markdown("---")
    st.subheader("Cache Management")
    cache_info = du.get_cache_info()

    col_c1, col_c2, col_c3 = st.columns(3)
    col_c1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">📁 Streamlit Cache Dir</div>'
        f'<div class="kpi-value" style="font-size:0.72rem;word-break:break-all">{cache_info["st_cache_dir"]}</div></div>',
        unsafe_allow_html=True,
    )
    col_c2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">🗄️ SQLite Cache DB</div>'
        f'<div class="kpi-value" style="font-size:0.72rem;word-break:break-all">{cache_info["sqlite_db"]}</div></div>',
        unsafe_allow_html=True,
    )
    col_c3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">💾 Cache Size</div>'
        f'<div class="kpi-value">{cache_info["size_mb"]} MB</div>'
        f'<div class="kpi-sub neu">Live: {cache_info["live_entries"]} · Expired: {cache_info["expired_entries"]}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">'
        '⏱️ <b>Live prices</b> 5 min &nbsp;|&nbsp; <b>Market summary</b> 10 min &nbsp;|&nbsp; '
        '<b>Historical OHLCV + Indicators</b> 1 h &nbsp;|&nbsp; <b>AI models</b> 1 h<br>'
        '📌 SQLite + Streamlit persist="disk" cache survives app restarts. '
        'Use buttons below to force a full refresh.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🧹 Clear All Caches", use_container_width=True):
            with st.spinner("Clearing…"):
                du.clear_all_caches()
            st.success("✅ All caches cleared.")
    with c2:
        if st.button("🔄 Clear Live Prices Only", use_container_width=True):
            du.fetch_multiple_live_prices.clear()
            du.fetch_single_live_price.clear()
            du.fetch_market_summary.clear()
            du.fetch_top_movers.clear()
            st.success("✅ Live-price caches cleared.")
    with c3:
        if st.button("🗜️ Vacuum Expired Cache", use_container_width=True):
            du._cache_vacuum()
            st.success("✅ Expired cache entries removed.")

    st.markdown("---")
    st.subheader("AI Model Info")
    st.markdown(
        '<div class="info-box">'
        '<b>Model Ensemble:</b> RandomForest + GradientBoosting + ExtraTrees + XGBoost* + LightGBM*<br>'
        '<b>Meta-learner:</b> LogisticRegression via StackingClassifier<br>'
        '<b>Calibration:</b> CalibratedClassifierCV (Platt / sigmoid)<br>'
        '<b>CV:</b> TimeSeriesSplit(7) — respects temporal order<br>'
        '<b>Features:</b> 50+ indicators across Oscillator, Trend, Volatility, Volume, and Candle categories<br>'
        '<b>Target:</b> Multi-horizon ensemble (3d / 5d / 10d ≥ +2% majority vote)<br>'
        '<b>Blend:</b> 65% ML probability + 35% technical consensus (10 indicators)<br>'
        '* XGBoost / LightGBM optional — installed by requirements.txt</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("About")
    st.markdown(
        '<div class="info-box"><strong>NEPSE AlphaVector v2</strong> — Nepal Stock Exchange Analytics Platform<br>'
        'Stack: Streamlit · Plotly · scikit-learn · XGBoost · LightGBM · pandas<br>'
        'Data: ShareSansar · MeroLagani · Falls back to seeded simulation · SQLite disk cache</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
#  Router                                                                      #
# --------------------------------------------------------------------------- #

if   page == "Dashboard": page_dashboard()
elif page == "Charts":    page_charts()
elif page == "History":   page_history()
elif page == "AI Signals":page_ai()
elif page == "Screener":  page_screener()
elif page == "Portfolio": page_portfolio()
elif page == "Backtest":  page_backtest()
elif page == "Watchlist": page_watchlist()
elif page == "Settings":  page_settings()
