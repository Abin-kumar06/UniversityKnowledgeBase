"""
app.py - University Knowledge Base: Streamlit Application Entry Point.

Tabs:
  1. 🎓 Student Search Panel
  2. 🛠️  Admin Panel
  3. 🤖  Admin AI Agent (optional, requires GROQ_API_KEY)
"""

from __future__ import annotations
import io
import json
import os
import re
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from datetime import datetime
from loguru import logger
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load environment variables
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Path setup so src/ imports work whether launched from project root or not
# ---------------------------------------------------------------------------
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.admin_agent import AdminAgent
from src.chroma_store import ChromaStore
from src.retriever import UniversityRetriever
from src.schemas import DocMetadata, SearchFilter, AIClassificationResult
from src.utils import suggest_metadata_from_filename
from src.student_agent import StudentAgent
from src.ai_classifier import classify_uploaded_file
from src.ui_helpers import (
    render_source_citation,
    render_onboarding_banner,
    render_submission_pipeline,
    render_kb_health_pill,
)
from src.analytics import (
    compute_dept_distribution,
    compute_doc_type_distribution,
    compute_verification_rate,
    compute_priority_breakdown,
    compute_access_split,
    compute_year_distribution,
    get_pending_queue_count,
    get_recent_sources,
)
from src.demo_data import seed_demo_kb, reset_demo_kb

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="University Knowledge Base",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global Styles — Premium Dark Academic Aesthetic
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* ── Google Fonts ─────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── CSS Variables ────────────────────────────────────────────────── */
    :root {
        --bg-primary:      #080c14;
        --bg-secondary:    #0d1320;
        --bg-card:         #111827;
        --bg-elevated:     #162032;
        --border:          #1e2d45;
        --border-light:    #243347;
        --accent-gold:     #c9a84c;
        --accent-gold-dim: #c9a84c33;
        --accent-blue:     #3b82f6;
        --accent-blue-dim: #3b82f622;
        --accent-teal:     #14b8a6;
        --accent-red:      #f43f5e;
        --text-primary:    #e8edf5;
        --text-secondary:  #7a8fa8;
        --text-muted:      #4a5c70;
        --font-display:    'Playfair Display', Georgia, serif;
        --font-body:       'DM Sans', sans-serif;
        --font-mono:       'JetBrains Mono', monospace;
        --radius-sm:       6px;
        --radius-md:       10px;
        --radius-lg:       16px;
        --shadow-card:     0 4px 24px rgba(0,0,0,0.4);
        --shadow-glow:     0 0 32px rgba(201,168,76,0.08);
    }

    /* ── Base Reset ───────────────────────────────────────────────────── */
    html, body, .stApp {
        background-color: var(--bg-primary) !important;
        font-family: var(--font-body);
        color: var(--text-primary);
    }

    /* ── Sidebar ──────────────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
        border-right: 1px solid var(--border) !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }

    /* ── Streamlit base overrides ─────────────────────────────────────── */
    .block-container { padding-top: 1.5rem !important; }

    h1, h2, h3 {
        font-family: var(--font-display) !important;
        color: var(--text-primary) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-secondary) !important;
        border-bottom: 1px solid var(--border) !important;
        gap: 0;
        padding: 0 8px;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: var(--font-body) !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        color: var(--text-secondary) !important;
        border-bottom: 2px solid transparent !important;
        padding: 12px 20px !important;
        transition: all 0.2s ease !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent-gold) !important;
        border-bottom: 2px solid var(--accent-gold) !important;
        background: transparent !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 1.5rem !important;
    }

    /* ── Buttons ──────────────────────────────────────────────────────── */
    .stButton > button {
        font-family: var(--font-body) !important;
        font-weight: 500 !important;
        font-size: 0.875rem !important;
        border-radius: var(--radius-sm) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #b8941f, var(--accent-gold)) !important;
        border: none !important;
        color: #0a0a0a !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 12px rgba(201,168,76,0.25) !important;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 4px 20px rgba(201,168,76,0.4) !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button[kind="secondary"] {
        background: var(--bg-elevated) !important;
        border: 1px solid var(--border-light) !important;
        color: var(--text-primary) !important;
    }

    /* ── Inputs ───────────────────────────────────────────────────────── */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        background: var(--bg-elevated) !important;
        border: 1px solid var(--border-light) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-body) !important;
        font-size: 0.875rem !important;
    }
    .stTextInput input:focus, .stNumberInput input:focus {
        border-color: var(--accent-gold) !important;
        box-shadow: 0 0 0 2px var(--accent-gold-dim) !important;
    }

    /* ── Expanders ────────────────────────────────────────────────────── */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
        font-family: var(--font-body) !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        color: var(--text-primary) !important;
    }
    .streamlit-expanderContent {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-top: none !important;
        border-radius: 0 0 var(--radius-md) var(--radius-md) !important;
        padding: 1.25rem !important;
    }

    /* ── Alerts ──────────────────────────────────────────────────────── */
    .stSuccess, .stWarning, .stError, .stInfo {
        border-radius: var(--radius-sm) !important;
        font-family: var(--font-body) !important;
        font-size: 0.875rem !important;
    }

    /* ── Dataframe ────────────────────────────────────────────────────── */
    .stDataFrame {
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
        overflow: hidden;
    }

    /* ── Chat ─────────────────────────────────────────────────────────── */
    .stChatMessage {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
        margin-bottom: 0.75rem !important;
        padding: 1rem !important;
    }
    .stChatMessage [data-testid="stChatMessageContent"] {
        margin-top: 0 !important;
    }
    .stChatMessage [data-testid="stChatMessageAvatar"] {
        width: 38px !important;
        height: 38px !important;
    }

    /* ── Hero Header ──────────────────────────────────────────────────── */
    .hero-header {
        position: relative;
        background: linear-gradient(135deg, #0d1727 0%, #111e33 50%, #0d1727 100%);
        border: 1px solid var(--border-light);
        border-radius: var(--radius-lg);
        padding: 36px 40px;
        margin-bottom: 28px;
        overflow: hidden;
    }
    .hero-header::before {
        content: '';
        position: absolute;
        top: -60px; right: -60px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(201,168,76,0.12) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-header::after {
        content: '';
        position: absolute;
        bottom: -40px; left: 30%;
        width: 140px; height: 140px;
        background: radial-gradient(circle, rgba(59,130,246,0.07) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title {
        font-family: var(--font-display);
        font-size: 2rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0 0 6px;
        letter-spacing: -0.01em;
        line-height: 1.2;
        position: relative;
        z-index: 1;
    }
    .hero-title span { color: var(--accent-gold); }
    .hero-subtitle {
        font-family: var(--font-body);
        font-size: 0.9rem;
        font-weight: 400;
        color: var(--text-secondary);
        margin: 0;
        position: relative;
        z-index: 1;
        letter-spacing: 0.02em;
    }
    .hero-pills {
        display: flex;
        gap: 8px;
        margin-top: 16px;
        position: relative;
        z-index: 1;
    }
    .hero-pill {
        background: rgba(255,255,255,0.04);
        border: 1px solid var(--border-light);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.72rem;
        font-family: var(--font-mono);
        color: var(--text-muted);
        letter-spacing: 0.05em;
    }

    /* ── Section Heading ──────────────────────────────────────────────── */
    .section-heading {
        font-family: var(--font-display);
        font-size: 1.35rem;
        font-weight: 600;
        color: var(--text-primary);
        margin: 0 0 4px;
    }
    .section-caption {
        font-size: 0.82rem;
        color: var(--text-muted);
        margin: 0 0 20px;
        font-family: var(--font-body);
    }

    /* ── Result Card ──────────────────────────────────────────────────── */
    .result-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent-gold);
        border-radius: var(--radius-md);
        padding: 18px 22px;
        margin-bottom: 12px;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .result-card:hover {
        border-color: var(--border-light);
        box-shadow: var(--shadow-card);
    }
    .result-card.internal { border-left-color: var(--accent-red); }

    .result-card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 10px;
        gap: 12px;
    }
    .result-card-title {
        font-family: var(--font-body);
        font-weight: 600;
        font-size: 0.9rem;
        color: var(--text-primary);
        flex: 1;
    }
    .result-card-badges { display: flex; gap: 6px; align-items: center; flex-shrink: 0; }

    .result-card-body {
        font-size: 0.875rem;
        color: #9bafc4;
        line-height: 1.7;
        margin: 0 0 12px;
        font-family: var(--font-body);
    }
    .result-card-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        font-size: 0.75rem;
        color: var(--text-muted);
        font-family: var(--font-mono);
        border-top: 1px solid var(--border);
        padding-top: 10px;
    }
    .result-meta-item { display: flex; align-items: center; gap: 4px; }
    .result-meta-label { color: var(--text-muted); }
    .result-meta-value { color: var(--text-secondary); }

    /* ── Badges ───────────────────────────────────────────────────────── */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.72rem;
        font-weight: 600;
        font-family: var(--font-mono);
        letter-spacing: 0.03em;
        white-space: nowrap;
    }
    .badge-score {
        background: var(--accent-gold-dim);
        color: var(--accent-gold);
        border: 1px solid #c9a84c44;
    }
    .badge-public {
        background: rgba(20,184,166,0.12);
        color: var(--accent-teal);
        border: 1px solid rgba(20,184,166,0.3);
    }
    .badge-internal {
        background: rgba(244,63,94,0.1);
        color: var(--accent-red);
        border: 1px solid rgba(244,63,94,0.25);
    }
    .badge-rank {
        background: rgba(201,168,76,0.1);
        color: var(--accent-gold);
        border: 1px solid rgba(201,168,76,0.2);
        font-size: 0.7rem;
        padding: 2px 8px;
    }

    /* ── Stat Card ────────────────────────────────────────────────────── */
    .stat-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 22px 18px;
        text-align: center;
        transition: border-color 0.2s ease;
        position: relative;
        overflow: hidden;
    }
    .stat-card::after {
        content: '';
        position: absolute;
        bottom: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-gold), transparent);
        opacity: 0.6;
    }
    .stat-card:hover { border-color: var(--border-light); }
    .stat-number {
        font-family: var(--font-display);
        font-size: 2.25rem;
        font-weight: 700;
        color: var(--accent-gold);
        line-height: 1;
        margin-bottom: 6px;
    }
    .stat-label {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-family: var(--font-body);
    }

    /* ── Sidebar Custom ───────────────────────────────────────────────── */
    .sidebar-title {
        font-family: var(--font-display);
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: 0.01em;
    }
    .sidebar-divider {
        border: none;
        border-top: 1px solid var(--border);
        margin: 16px 0;
    }
    .sidebar-stat-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        font-size: 0.82rem;
    }
    .sidebar-stat-key { color: var(--text-muted); font-family: var(--font-body); }
    .sidebar-stat-val {
        color: var(--text-secondary);
        font-family: var(--font-mono);
        font-size: 0.78rem;
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 4px;
        padding: 1px 8px;
    }
    .sidebar-topic-chip {
        display: inline-block;
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-family: var(--font-mono);
        color: var(--text-muted);
        margin: 2px 2px 2px 0;
    }
    .sidebar-key-status {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.8rem;
        padding: 10px 12px;
        border-radius: var(--radius-sm);
        font-family: var(--font-body);
    }
    .sidebar-key-ok {
        background: rgba(20,184,166,0.1);
        border: 1px solid rgba(20,184,166,0.25);
        color: var(--accent-teal);
    }
    .sidebar-key-missing {
        background: rgba(59,130,246,0.08);
        border: 1px solid rgba(59,130,246,0.2);
        color: #7ab3f0;
    }

    /* ── Empty State ──────────────────────────────────────────────────── */
    .empty-state {
        text-align: center;
        padding: 60px 20px;
        color: var(--text-muted);
    }
    .empty-state-icon { font-size: 2.5rem; margin-bottom: 12px; }
    .empty-state-title {
        font-family: var(--font-display);
        font-size: 1.1rem;
        color: var(--text-secondary);
        margin-bottom: 6px;
    }
    .empty-state-body { font-size: 0.83rem; line-height: 1.6; }

    /* ── Danger Zone ──────────────────────────────────────────────────── */
    .danger-banner {
        background: rgba(244,63,94,0.07);
        border: 1px solid rgba(244,63,94,0.2);
        border-radius: var(--radius-sm);
        padding: 12px 16px;
        font-size: 0.83rem;
        color: #f87295;
        font-family: var(--font-body);
        margin-bottom: 16px;
    }

    /* ── Example Prompts ──────────────────────────────────────────────── */
    .prompt-chip {
        display: inline-block;
        background: var(--bg-elevated);
        border: 1px solid var(--border-light);
        border-radius: var(--radius-sm);
        padding: 6px 14px;
        font-size: 0.8rem;
        color: var(--text-secondary);
        font-family: var(--font-body);
        margin: 4px 4px 4px 0;
        cursor: default;
        font-style: italic;
    }

    /* ── Filter Strip ─────────────────────────────────────────────────── */
    .filter-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.07em;
        font-family: var(--font-body);
        margin-bottom: 6px;
    }

    /* ── Results Summary Banner ───────────────────────────────────────── */
    .results-summary {
        background: rgba(201,168,76,0.07);
        border: 1px solid rgba(201,168,76,0.2);
        border-radius: var(--radius-sm);
        padding: 10px 16px;
        font-size: 0.85rem;
        color: var(--accent-gold);
        font-family: var(--font-body);
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* ── Priority Badges ─────────────────────────────────────────────── */
    .badge-priority-high {
        background: rgba(244,63,94,0.12);
        color: #fb7185;
        border: 1px solid rgba(244,63,94,0.3);
    }
    .badge-priority-medium {
        background: rgba(251,191,36,0.12);
        color: #fbbf24;
        border: 1px solid rgba(251,191,36,0.3);
    }
    .badge-priority-low {
        background: rgba(52,211,153,0.1);
        color: #34d399;
        border: 1px solid rgba(52,211,153,0.25);
    }

    /* ── AI Suggestion Card ───────────────────────────────────────────── */
    .ai-card {
        background: linear-gradient(135deg, #0f1f3a 0%, #0d1a30 100%);
        border: 1px solid rgba(59,130,246,0.3);
        border-left: 4px solid #3b82f6;
        border-radius: var(--radius-md);
        padding: 20px 24px;
        margin: 14px 0 20px;
        position: relative;
        overflow: hidden;
    }
    .ai-card::before {
        content: '';
        position: absolute;
        top: -40px; right: -40px;
        width: 120px; height: 120px;
        background: radial-gradient(circle, rgba(59,130,246,0.1) 0%, transparent 70%);
        border-radius: 50%;
    }
    .ai-card-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 14px;
    }
    .ai-card-title {
        font-family: var(--font-display);
        font-size: 1rem;
        font-weight: 600;
        color: #93c5fd;
        position: relative;
        z-index: 1;
    }
    .ai-card-source {
        font-size: 0.7rem;
        font-family: var(--font-mono);
        padding: 2px 8px;
        border-radius: 4px;
        background: rgba(59,130,246,0.15);
        color: #60a5fa;
        border: 1px solid rgba(59,130,246,0.2);
    }
    .ai-tag-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 10px;
        margin-top: 8px;
    }
    .ai-tag-item {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: var(--radius-sm);
        padding: 10px 12px;
    }
    .ai-tag-label {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        font-family: var(--font-body);
        margin-bottom: 4px;
    }
    .ai-tag-value {
        font-size: 0.88rem;
        font-weight: 600;
        color: var(--text-primary);
        font-family: var(--font-mono);
    }
    .ai-conf-bar {
        height: 3px;
        border-radius: 2px;
        margin-top: 6px;
        background: var(--bg-elevated);
        overflow: hidden;
    }
    .ai-conf-fill {
        height: 100%;
        border-radius: 2px;
        transition: width 0.4s ease;
    }
    .ai-conf-fill.high   { background: #34d399; }
    .ai-conf-fill.med    { background: #fbbf24; }
    .ai-conf-fill.low    { background: #f87171; }
    .ai-summary {
        margin-top: 14px;
        padding-top: 12px;
        border-top: 1px solid rgba(59,130,246,0.15);
        font-size: 0.82rem;
        color: var(--text-secondary);
        font-family: var(--font-body);
        line-height: 1.6;
        position: relative;
        z-index: 1;
    }

    /* ── Diff Row (Approvals) ─────────────────────────────────────────── */
    .diff-row {
        display: flex;
        gap: 12px;
        align-items: center;
        font-size: 0.8rem;
        font-family: var(--font-mono);
        padding: 4px 0;
    }
    .diff-label  { color: var(--text-muted); min-width: 90px; }
    .diff-ai     { color: #60a5fa; background: rgba(59,130,246,0.1); padding: 1px 8px; border-radius: 4px; }
    .diff-contrib { color: #fbbf24; background: rgba(251,191,36,0.1); padding: 1px 8px; border-radius: 4px; }
    .diff-match  { color: #34d399; font-size: 0.72rem; }
    .diff-mismatch { color: #f87171; font-size: 0.72rem; }

    /* ── Pulse Animation ──────────────────────────────────────────────── */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.35; }
    }

    /* ── Analytics Cards ──────────────────────────────────────────────── */
    .analytics-kpi {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 18px 16px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .analytics-kpi::after {
        content: '';
        position: absolute;
        bottom: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent-blue), transparent);
        opacity: 0.5;
    }
    .analytics-kpi-number {
        font-family: var(--font-display);
        font-size: 2rem;
        font-weight: 700;
        color: var(--accent-blue);
        line-height: 1;
        margin-bottom: 5px;
    }
    .analytics-kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }

    /* ── Verification Bar ─────────────────────────────────────────────── */
    .ver-bar-wrap {
        background: var(--bg-elevated);
        border-radius: 4px;
        height: 7px;
        overflow: hidden;
        margin-top: 4px;
    }
    .ver-bar-fill {
        height: 100%;
        border-radius: 4px;
        background: linear-gradient(90deg, #34d399, #14b8a6);
        transition: width 0.5s ease;
    }

    /* ── Sample Prompt Buttons ────────────────────────────────────────── */
    .sample-prompt-label {
        font-size: 0.73rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 8px;
        font-family: var(--font-body);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _access_badge(access: str) -> str:
    if access == "internal":
        return '<span class="badge badge-internal">⬤ internal</span>'
    return '<span class="badge badge-public">⬥ public</span>'


def _score_badge(score: float) -> str:
    return f'<span class="badge badge-score">↑ {score * 100:.1f}%</span>'


def _rank_badge(n: int) -> str:
    return f'<span class="badge badge-rank">#{n}</span>'


def _meta_item(icon: str, label: str, value: str) -> str:
    if not value:
        return ""
    return (
        f'<span class="result-meta-item">'
        f'<span class="result-meta-label">{icon} {label}</span>'
        f'<span class="result-meta-value">&nbsp;{value}</span>'
        f"</span>"
    )


def _render_ai_suggestion_card(ai_res) -> None:
    """Render the AI suggestion card with confidence bars for all tag fields."""
    from src.schemas import AIClassificationResult

    source_label = "Groq LLM" if getattr(ai_res, "source", "heuristic") == "llm" else "Heuristic"
    source_color = "#60a5fa" if source_label == "Groq LLM" else "#94a3b8"

    def _conf_class(c: float) -> str:
        if c >= 0.7:  return "high"
        if c >= 0.4:  return "med"
        return "low"

    def _tag_item(label: str, value, confidence: float, reasoning: str = "") -> str:
        pct = int(confidence * 100)
        cls = _conf_class(confidence)
        tooltip = f' title="{reasoning}"' if reasoning else ""
        return (
            f'<div class="ai-tag-item"{tooltip}>'
            f'<div class="ai-tag-label">{label}</div>'
            f'<div class="ai-tag-value">{value if value else "—"}</div>'
            f'<div class="ai-conf-bar">'
            f'<div class="ai-conf-fill {cls}" style="width:{pct}%"></div>'
            f'</div>'
            f'<div style="font-size:0.65rem;color:var(--text-muted);margin-top:3px;font-family:var(--font-mono)">{pct}% confidence</div>'
            f'</div>'
        )

    fields_html = (
        _tag_item("🏛 Department", ai_res.department.value,  ai_res.department.confidence,  ai_res.department.reasoning)
        + _tag_item("🏷 Topic",      ai_res.topic.value,       ai_res.topic.confidence,       ai_res.topic.reasoning)
        + _tag_item("📅 Year",       ai_res.year.value or "—", ai_res.year.confidence,        ai_res.year.reasoning)
        + _tag_item("🔒 Access",     ai_res.access.value,      ai_res.access.confidence,      ai_res.access.reasoning)
        + _tag_item("⚡ Priority",   ai_res.priority.value,    ai_res.priority.confidence,    ai_res.priority.reasoning)
        + _tag_item("📄 Doc Type",   ai_res.doc_type.value,    ai_res.doc_type.confidence,    ai_res.doc_type.reasoning)
    )

    summary_html = ""
    if ai_res.overall_summary:
        summary_html = (
            f'<div class="ai-summary">'
            f'<span style="color:var(--text-muted);font-size:0.72rem;font-weight:600;'
            f'text-transform:uppercase;letter-spacing:0.07em;">AI Summary · </span>'
            f'{ai_res.overall_summary}'
            f'</div>'
        )

    html = (
        f'<div class="ai-card">'
        f'<div class="ai-card-header">'
        f'<span style="font-size:1.3rem;">🤖</span>'
        f'<span class="ai-card-title">AI Metadata Suggestions</span>'
        f'<span class="ai-card-source" style="color:{source_color};">Source: {source_label}</span>'
        f'</div>'
        f'<div class="ai-tag-grid">{fields_html}</div>'
        f'{summary_html}'
        f'<div style="margin-top:10px;font-size:0.72rem;color:var(--text-muted);font-family:var(--font-body);">'
        f'✏️ All fields below are pre-filled with AI suggestions — edit freely before ingesting.'
        f'</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS & CACHED RESOURCES
# ═══════════════════════════════════════════════════════════════════════════

CHROMA_DIR = str(Path(__file__).parent / "chroma_db")


@st.cache_resource
def get_store() -> ChromaStore:
    use_groq = bool(os.getenv("GROQ_API_KEY"))
    return ChromaStore(persist_dir=CHROMA_DIR, use_openai=use_groq)


@st.cache_resource
def get_retriever() -> UniversityRetriever:
    return UniversityRetriever(store=get_store())


def get_agent():
    from src.admin_agent import AdminAgent
    return AdminAgent(get_store())


@st.cache_resource
def get_student_agent() -> StudentAgent:
    return StudentAgent(store=get_store())


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

store = get_store()
stats = store.get_stats()

# ── Initialize Session State ─────────────────────────────────────────────
if "user_profile" not in st.session_state:
    from src.schemas import UserProfile
    st.session_state.user_profile = UserProfile(user_id="anonymous", interests=[], privacy_opt_out=False)

if "is_admin" not in st.session_state:
    st.session_state.is_admin = False

if "is_contributor" not in st.session_state:
    st.session_state.is_contributor = False

if "contributor_id" not in st.session_state:
    st.session_state.contributor_id = None

with st.sidebar:
    st.markdown(
        '<div class="sidebar-title">🎓 University KB</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # Quick stats
    for key, val in [
        ("Total Chunks", stats.total_chunks),
        ("Unique Sources", stats.unique_sources),
    ]:
        st.markdown(
            f'<div class="sidebar-stat-row">'
            f'<span class="sidebar-stat-key">{key}</span>'
            f'<span class="sidebar-stat-val">{val}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    if stats.year_range[0]:
        st.markdown(
            f'<div class="sidebar-stat-row">'
            f'<span class="sidebar-stat-key">Year Range</span>'
            f'<span class="sidebar-stat-val">{stats.year_range[0]} – {stats.year_range[1]}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── KB Health Pill ───────────────────────────────────────────────────
    render_kb_health_pill(stats.total_chunks)

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    
    # ── Student Contributor Login ────────────────────────────────────────
    st.markdown(
        '<div style="font-size:0.75rem;font-weight:600;color:var(--text-muted);'
        'text-transform:uppercase;letter-spacing:0.07em;margin-bottom:8px;">Student Contributor</div>',
        unsafe_allow_html=True,
    )
    
    s_roll = st.text_input("Enter Roll Number to contribute", key="student_gate")
    if s_roll:
        if len(s_roll) >= 4:
            st.session_state.is_contributor = True
            st.session_state.contributor_id = s_roll
            st.success(f"✓ Contributor: {s_roll}")
        else:
            st.error("✕ Invalid Roll Number")
            st.session_state.is_contributor = False

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
    
    st.markdown(
        '<div style="font-size:0.75rem;font-weight:600;color:var(--text-muted);'
        'text-transform:uppercase;letter-spacing:0.07em;margin-bottom:8px;">Admin Authentication</div>',
        unsafe_allow_html=True,
    )
    
    admin_secret = os.getenv("ADMIN_SECRET", "admin123")
    user_secret = st.text_input("Enter Secret to unlock Admin features", type="password", key="admin_gate")
    
    if user_secret == admin_secret:
        st.session_state.is_admin = True
        st.success("✓ Admin Unlocked")
    else:
        st.session_state.is_admin = False
        if user_secret:
            st.error("✕ Invalid Secret")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    groq_set = bool(os.getenv("GROQ_API_KEY"))
    status_cls = "sidebar-key-ok" if groq_set else "sidebar-key-missing"
    status_icon = "✓" if groq_set else "○"
    status_text = (
        "Groq LLM + AI Agent active"
        if groq_set
        else "Local retrieval · AI Agent disabled"
    )
    st.markdown(
        f'<div class="sidebar-key-status {status_cls}">'
        f"<span>{status_icon}</span><span>{status_text}</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="position:fixed;bottom:18px;left:0;right:0;'
        'text-align:center;font-size:0.7rem;color:var(--text-muted);'
        'font-family:var(--font-mono)">v1.0 · ChromaDB · LangChain · Groq</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <div class="hero-header">
        <h1 class="hero-title">University <span>Knowledge Base</span></h1>
        <p class="hero-subtitle">
            Intelligent document retrieval — semantic search across handbooks,
            circulars &amp; policies
        </p>
        <div class="hero-pills">
            <span class="hero-pill">ChromaDB</span>
            <span class="hero-pill">LangChain</span>
            <span class="hero-pill">Streamlit</span>
            <span class="hero-pill">Groq LLM</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# First-run onboarding guide (shows when KB is empty)
render_onboarding_banner(is_empty=(stats.total_chunks == 0))

# ═══════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════

tab_labels = ["  🎓  Student Search  ", "  📈  Analytics  "]
is_admin = st.session_state.get("is_admin", False)
is_contributor = st.session_state.get("is_contributor", False)

if is_contributor:
    tab_labels += ["  📤  Contributor Portal  "]

if is_admin:
    tab_labels += ["  🛠️  Admin Panel  ", "  🤖  AI Agent  "]

tabs = st.tabs(tab_labels)
tab_student    = tabs[0]
tab_analytics  = tabs[1]  # always present

# Mapping tabs to labels
tab_contributor = None
tab_admin = None
tab_agent = None

current_idx = 2  # Analytics occupies index 1
if is_contributor:
    tab_contributor = tabs[current_idx]
    current_idx += 1

if is_admin:
    tab_admin = tabs[current_idx]
    tab_agent = tabs[current_idx + 1]

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — STUDENT SEARCH
# ═══════════════════════════════════════════════════════════════════════════

with tab_student:
    st.markdown(
        '<div class="section-heading">Campus Information Chatbot</div>'
        '<div class="section-caption">'
        "Ask anything about college rules, campus facilities, or academic policies. "
        "Use natural language to get instant answers from our verified internal sources."
        "</div>",
        unsafe_allow_html=True,
    )

    retriever = get_retriever()
    
    # ── Advanced Filters (Optional) ─────────────────────────────────────
    with st.expander("🛠️ Advanced Search Filters", expanded=False):
        all_topics = [""] + stats.unique_topics
        all_depts  = [""] + stats.unique_departments
        all_years  = [""] + ([str(y) for y in range(stats.year_range[1], stats.year_range[0] - 1, -1)] if stats.year_range[0] else [])
        
        f1, f2, f3, f4 = st.columns(4)
        with f1: f_topic = st.selectbox("Topic", all_topics, key="s_topic")
        with f2: f_dept = st.selectbox("Department", all_depts, key="s_dept")
        with f3: f_year = st.selectbox("Year", all_years, key="s_year")
        with f4: f_priority = st.selectbox("Priority", ["", "high", "medium", "low"], key="s_priority",
                                            format_func=lambda x: {"high": "🔴 High", "medium": "🟡 Medium", "low": "🟢 Low", "": "All Priorities"}.get(x, x))

    # ── Chat Logic ──────────────────────────────────────────────────────
    if "student_messages" not in st.session_state:
        st.session_state.student_messages = []
    
    # Render Chat History
    for msg in st.session_state.student_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "results" in msg and msg["results"]:
                with st.expander("📚 Verified Sources"):
                    for i, chunk in enumerate(msg["results"], 1):
                        render_source_citation(
                            rank=i,
                            source_file=chunk.metadata.get("source_file", "Unknown"),
                            content_snippet=chunk.content,
                            verification_status=chunk.metadata.get("verification_status", "pending"),
                            year=chunk.metadata.get("year", 0),
                            dept=chunk.metadata.get("department", ""),
                            access=chunk.metadata.get("access", "public"),
                            score=chunk.score,
                        )

    # ── Sample Prompt Buttons (shown when chat is empty) ───────────────────
    _SAMPLE_QUERIES = [
        ("📋", "What are the exam attendance rules?"),
        ("📘", "What is the fee structure for CSE?"),
        ("📅", "What were the 2023 circular updates?"),
        ("🎓", "What documents are required for graduation?"),
    ]
    if not st.session_state.student_messages:
        st.markdown('<div class="sample-prompt-label">Try asking</div>', unsafe_allow_html=True)
        _p_cols = st.columns(2)
        for _pi, (_picon, _ptext) in enumerate(_SAMPLE_QUERIES):
            if _p_cols[_pi % 2].button(
                f"{_picon} {_ptext}",
                key=f"_sample_q_{_pi}",
                use_container_width=True,
            ):
                st.session_state["_ux_pending_query"] = _ptext
                st.rerun()

    # Handle pending prompt from sample button
    _pending = st.session_state.pop("_ux_pending_query", None)

    # Chat Input
    if user_query := st.chat_input("Ask about rules, policies, or campus life...") or _pending:
        st.session_state.student_messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)
        
        with st.chat_message("assistant"):
            with st.spinner("Campus Assistant is thinking..."):
                s_agent = get_student_agent()
                graph_output = s_agent.ask(
                    query=user_query,
                    profile=st.session_state.user_profile,
                    history=st.session_state.get("student_history", [])
                )
                
                ai_answer = graph_output.get("answer", "I couldn't find a specific answer in the documents.")
                results = graph_output.get("results", [])
                
                # Persist history
                st.session_state.student_history = graph_output.get("history", [])
                
                # Display Answer
                st.markdown(ai_answer)
                
                # Show references if any
                if results:
                    with st.expander("📚 Verified Sources"):
                        for i, chunk in enumerate(results, 1):
                            render_source_citation(
                                rank=i,
                                source_file=chunk.metadata.get("source_file", "Unknown"),
                                content_snippet=chunk.content,
                                verification_status=chunk.metadata.get("verification_status", "pending"),
                                year=chunk.metadata.get("year", 0),
                                dept=chunk.metadata.get("department", ""),
                                access=chunk.metadata.get("access", "public"),
                                score=chunk.score,
                            )
                
                st.session_state.student_messages.append({
                    "role": "assistant", 
                    "content": ai_answer,
                    "results": results
                })
        
        st.rerun()

    # Clear Chat Button
    if st.session_state.student_messages:
        if st.sidebar.button("🗑️ Clear Student Chat"):
            st.session_state.student_messages = []
            st.session_state.student_history = []
            st.rerun()

# ═══════════════════════════════════════════════════════════════════════════
# TAB: ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════

with tab_analytics:
    st.markdown(
        '<div class="section-heading">System Health & Analytics</div>'
        '<div class="section-caption">Real-time overview of the University Knowledge Base.</div>',
        unsafe_allow_html=True,
    )
    
    _all_meta = get_store().get_all_metadata()
    _stats = get_store().get_stats()
    
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.markdown(
            f'<div class="analytics-kpi"><div class="analytics-kpi-number">{_stats.total_chunks}</div>'
            f'<div class="analytics-kpi-label">Total Chunks</div></div>', unsafe_allow_html=True
        )
    with a2:
        st.markdown(
            f'<div class="analytics-kpi"><div class="analytics-kpi-number">{_stats.unique_sources}</div>'
            f'<div class="analytics-kpi-label">Unique Sources</div></div>', unsafe_allow_html=True
        )
    with a3:
        _pending_cnt = get_pending_queue_count(_all_meta)
        st.markdown(
            f'<div class="analytics-kpi"><div class="analytics-kpi-number">{_pending_cnt}</div>'
            f'<div class="analytics-kpi-label">Pending Review</div></div>', unsafe_allow_html=True
        )
    with a4:
        _ver_rate = compute_verification_rate(_all_meta) * 100
        st.markdown(
            f'<div class="analytics-kpi"><div class="analytics-kpi-number">{_ver_rate:.0f}%</div>'
            f'<div class="analytics-kpi-label">Verified Data</div></div>', unsafe_allow_html=True
        )
        
    st.markdown("<br>", unsafe_allow_html=True)
    ac1, ac2 = st.columns(2)
    with ac1:
        st.markdown("#### 🏢 Department Coverage")
        dept_dist = compute_dept_distribution(_all_meta)
        if dept_dist:
            st.bar_chart(pd.DataFrame(list(dept_dist.items()), columns=["Dept", "Chunks"]).set_index("Dept"))
        else:
            st.info("No department data available.")
            
    with ac2:
        st.markdown("#### 📄 Document Types")
        type_dist = compute_doc_type_distribution(_all_meta)
        if type_dist:
            st.bar_chart(pd.DataFrame(list(type_dist.items()), columns=["Type", "Chunks"]).set_index("Type"))
        else:
            st.info("No document type data available.")
            
    st.markdown("---")
    st.markdown("#### 🕒 Recent Ingestions")
    recent = get_recent_sources(_all_meta, limit=5)
    if recent:
        for rm in recent:
            st.markdown(f"- **{rm.get('source_file')}** ({rm.get('department')}) — {rm.get('uploaded_time', 'Unknown')[:10]}")
    else:
        st.info("No recent ingestions.")
        
    st.markdown(
        '<div style="margin-top:20px;padding:15px;background:var(--bg-elevated);border-radius:var(--radius-md);border:1px dashed var(--border);color:var(--text-muted);font-size:0.8rem">'
        '<strong># [EXTENSION_POINT: RoleBasedAccessControl]</strong> — Future: display query volume per role here.<br>'
        '<strong># [EXTENSION_POINT: BulkIngestionMonitoring]</strong> — Future: display latest bulk job statuses here.'
        '</div>', unsafe_allow_html=True
    )

# ═══════════════════════════════════════════════════════════════════════════
# TAB: CONTRIBUTOR PORTAL
# ═══════════════════════════════════════════════════════════════════════════

if tab_contributor:
    with tab_contributor:
        st.markdown(
            '<div class="section-heading">Contributor Portal</div>'
            '<div class="section-caption">'
            "Submit new university circulars or policies. Your submissions will be "
            "audited by AI and then reviewed by a human admin before publishing."
            "</div>",
            unsafe_allow_html=True,
        )
        
        c_file = st.file_uploader("Upload Document for Review", type=["pdf", "docx"], key="cont_upload")

        # ── AI Classification (runs on file upload) ──────────────────────
        if c_file:
            if "cont_ai_result" not in st.session_state or st.session_state.get("cont_prev_file") != c_file.name:
                with st.spinner("🤖 AI is analysing your document…"):
                    # [EXTENSION_POINT: SmartMetadataRecommendation]
                    # Future: allow MetadataRecommender.suggest(c_file) to override or augment this
                    ai_raw = classify_uploaded_file(c_file)
                    st.session_state.cont_ai_result = AIClassificationResult.from_dict(ai_raw)
                    st.session_state.cont_ai_raw    = ai_raw
                    st.session_state.cont_prev_file = c_file.name

            ai_res = st.session_state.cont_ai_result
            _render_ai_suggestion_card(ai_res)

            # Pre-fill contributor fields using AI suggestions
            c_topic = st.text_input(
                "Short Topic Name",
                value=ai_res.topic.value,
                key="cont_topic",
                help="AI suggested this from your document content.",
            )
            c_dept = st.selectbox(
                "Department",
                ["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"],
                index=["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"].index(
                    ai_res.department.value if ai_res.department.value in ["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"] else "GENERAL"
                ),
                key="cont_dept",
            )
            ai_year = ai_res.year.value or datetime.now().year
            c_year = st.number_input("Year", min_value=2000, max_value=2100, value=int(ai_year), key="cont_year")
        else:
            c_topic = st.text_input("Short Topic Name (e.g. 'exam_rules')", key="cont_topic")
            c_dept = st.text_input("Department", value="GENERAL", key="cont_dept")
            c_year = st.number_input("Year", min_value=2000, max_value=2100, value=datetime.now().year, key="cont_year")

        if c_file and c_topic:
            with st.spinner("AI is auditing your submission…"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(c_file.name).suffix) as tmp:
                    tmp.write(c_file.read())
                    tmp_path = tmp.name

                # Combine AI classification + governance audit
                audit_report = get_agent().run(f"verify_contribution_tool for {tmp_path}")
                ai_json_str  = json.dumps(st.session_state.get("cont_ai_raw", {}), indent=2)
                combined_report = (
                    f"📊 **AI Classification:**\n```json\n{ai_json_str}\n```\n\n"
                    f"🔍 **Governance Audit:**\n{audit_report}"
                )
                st.info(combined_report)

                if st.button("🚀 Submit for Approval", type="primary"):
                    metadata = {
                        "source_file": c_file.name,
                        "topic": c_topic,
                        "department": c_dept,
                        "year": c_year,
                        "contributor_id": st.session_state.contributor_id,
                        "status": "archived",
                        "verification_status": "pending",
                        "audit_report": combined_report,
                        "priority": st.session_state.get("cont_ai_result", AIClassificationResult.from_dict({"department": {"value":"GENERAL"}})).priority.value if "cont_ai_result" in st.session_state else "medium",
                        "quality_score": 0.8,
                    }
                    res = get_agent().upsert_doc(tmp_path, metadata)
                    os.unlink(tmp_path)
                    st.success("✅ Submitted! Your document is now in the admin review queue.")
                    render_submission_pipeline("pending")
                    for k in ["cont_ai_result", "cont_ai_raw", "cont_prev_file"]:
                        st.session_state.pop(k, None)
                    st.cache_resource.clear()

if tab_admin:
    with tab_admin:
        agent = get_agent()

        st.markdown(
            '<div class="section-heading">Admin Panel</div>'
            '<div class="section-caption">'
            "Ingest, manage, inspect, and export knowledge-base documents."
            "</div>",
            unsafe_allow_html=True,
        )

        # ── A: KB Statistics ─────────────────────────────────────────────────
        with st.expander("📊  Knowledge Base Statistics", expanded=True):
            s   = get_store().get_stats()
            c1, c2, c3, c4, c5, c6 = st.columns(6)

            for col, number, label in [
                (c1, s.total_chunks,           "Total Chunks"),
                (c2, s.unique_sources,         "Unique Sources"),
                (c3, len(s.unique_topics),     "Topics"),
                (c4, len(s.unique_departments),"Departments"),
                (c5, getattr(s, "archived_chunks", 0), "Archived"),
                (c6, getattr(s, "obsolete_chunks", 0), "Obsolete"),
            ]:
                col.markdown(
                    f'<div class="stat-card">'
                    f'<div class="stat-number">{number}</div>'
                    f'<div class="stat-label">{label}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            if s.doc_type_counts:
                st.markdown(
                    '<div style="margin-top:18px;font-size:0.75rem;font-weight:600;'
                    'color:var(--text-muted);text-transform:uppercase;letter-spacing:0.07em;'
                    'margin-bottom:8px">Doc Type Distribution</div>',
                    unsafe_allow_html=True,
                )
                _dt_df = pd.DataFrame(
                    list(s.doc_type_counts.items()),
                    columns=["Document Type", "Chunks"]
                ).set_index("Document Type")
                st.bar_chart(_dt_df, use_container_width=True, height=160)

            # Verification rate progress bar
            if s.total_chunks > 0:
                _ver_rate = s.verified_chunks / s.total_chunks
                st.markdown(
                    f'<div style="margin-top:14px">'
                    f'<div style="display:flex;justify-content:space-between;'
                    f'font-size:0.75rem;color:var(--text-muted);margin-bottom:4px">'
                    f'<span>Verification Coverage</span>'
                    f'<span style="color:#34d399;font-weight:600">'
                    f'{s.verified_chunks}/{s.total_chunks} chunks ({_ver_rate*100:.0f}%)</span>'
                    f'</div>'
                    f'<div class="ver-bar-wrap">'
                    f'<div class="ver-bar-fill" style="width:{_ver_rate*100:.1f}%"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            if st.button("🔄  Refresh Stats", key="refresh_stats"):
                st.cache_resource.clear()
                st.rerun()


        # ── B: Ingest Document ───────────────────────────────────────────────
        with st.expander("📤  Ingest / Upsert Document", expanded=False):
            uploaded_file = st.file_uploader(
                "Upload document",
                type=["pdf", "docx", "html", "htm"],
                help="Supported formats: PDF, DOCX, HTML",
            )

            # ── AI Classification on upload ──────────────────────────────
            ai_result: AIClassificationResult | None = None
            if uploaded_file:
                cache_key = f"admin_ai_{uploaded_file.name}"
                if cache_key not in st.session_state:
                    with st.spinner("🤖 AI is analysing your document…"):
                        ai_raw = classify_uploaded_file(uploaded_file)
                        st.session_state[cache_key] = AIClassificationResult.from_dict(ai_raw)
                ai_result = st.session_state[cache_key]
                _render_ai_suggestion_card(ai_result)

            suggested = {}
            if uploaded_file:
                if ai_result:
                    suggested = {
                        "doc_type":   ai_result.doc_type.value,
                        "topic":      ai_result.topic.value,
                        "year":       ai_result.year.value or 2024,
                        "department": ai_result.department.value,
                        "access":     ai_result.access.value,
                        "priority":   ai_result.priority.value,
                        "version":    "1.0",
                        "section":    "",
                    }
                else:
                    suggested = suggest_metadata_from_filename(uploaded_file.name)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            m_doc_type = st.selectbox(
                "Doc Type",
                ["handbook", "circular", "policy", "other"],
                index=["handbook", "circular", "policy", "other"].index(
                    suggested.get("doc_type", "other")
                ),
                key="ingest_doc_type",
            )
            m_topic = st.text_input(
                "Topic", value=suggested.get("topic", ""), key="ingest_topic"
            )
            suggested_year = int(suggested.get("year", 2024))
            suggested_year = suggested_year if suggested_year >= 2000 else 2024
            m_year = st.number_input(
                "Year",
                min_value=2000, max_value=2100,
                value=suggested_year,
                key="ingest_year",
            )
        with col_m2:
            m_dept = st.selectbox(
                "Department",
                ["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"],
                index=(["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"].index(
                    suggested.get("department","GENERAL")
                ) if suggested.get("department","GENERAL") in ["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"] else 0),
                key="ingest_dept",
            )
            m_access = st.selectbox(
                "Access",
                ["public", "internal"],
                index=0 if suggested.get("access", "public") == "public" else 1,
                key="ingest_access",
            )
            m_version = st.text_input(
                "Version",
                value=suggested.get("version", "1.0"),
                key="ingest_version",
            )
        _priority_opts = ["high", "medium", "low"]
        m_priority = st.select_slider(
            "Priority",
            options=["low", "medium", "high"],
            value=suggested.get("priority", "medium"),
            key="ingest_priority",
            help="🔴 High = urgent/time-sensitive · 🟡 Medium = standard · 🟢 Low = supplementary",
        )
        m_section = st.text_input("Section (optional)", key="ingest_section")
        m_effective = st.date_input("Effective Date", value=datetime.now(), key="ingest_effective")

        # ── Real-time Duplication Advisor ────────────────────────────────
        if uploaded_file and m_topic and m_dept:
            dup_result = agent.detect_duplicates(
                {"topic": m_topic, "department": m_dept, "year": m_year}
            )
            if "NO_DUPLICATES" not in dup_result:
                st.markdown(
                    f'<div class="danger-banner" style="margin-top:10px; border-left:4px solid var(--accent-red);">'
                    f'<strong>⚠️ Duplicate Alert:</strong><br>{dup_result}</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div style="font-size:0.8rem; color:var(--accent-teal); margin-top:10px;">'
                    '✓ No duplicate topic/department detected.</div>',
                    unsafe_allow_html=True
                )

        st.markdown('<div style="margin-top:20px;"></div>', unsafe_allow_html=True)
        if st.button(
            "⬆️  Ingest Document",
            type="primary",
            disabled=not uploaded_file,
            key="ingest_btn",
            use_container_width=True
        ):
                if uploaded_file:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=Path(uploaded_file.name).suffix
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    admin_ai_cache_key = f"admin_ai_{uploaded_file.name}"
                    ai_classification_stored = None
                    if admin_ai_cache_key in st.session_state:
                        ai_classification_stored = st.session_state[admin_ai_cache_key].model_dump()

                    metadata_dict = {
                        "source_file": uploaded_file.name,
                        "doc_type": m_doc_type,
                        "topic": m_topic,
                        "year": m_year,
                        "department": m_dept,
                        "access": m_access,
                        "version": m_version,
                        "section": m_section,
                        "effective_date": m_effective.isoformat(),
                        "priority": m_priority,
                        "verification_status": "verified",
                        "status": "active",
                    }

                    with st.spinner("Ingesting…"):
                        result = agent.upsert_doc(tmp_path, metadata_dict)
                    os.unlink(tmp_path)

                    if "SUCCESS" in result or "✅" in result:
                        st.success(result)
                        st.cache_resource.clear()
                    elif "ERROR" in result or "❌" in result:
                        st.error(result)
                    else:
                        st.warning(result)

        # ── B2: Bulk Ingestion Monitor ──────────────────────────────────────
        with st.expander("📦  Bulk Ingestion Monitor", expanded=False):
            st.markdown(
                '<div class="section-caption">'
                "Upload multiple documents at once. Metadata provided below will be used as a template "
                "for all files in the batch. Files with formats like <code>.pdf</code>, <code>.docx</code>, <code>.html</code> "
                "are supported."
                "</div>",
                unsafe_allow_html=True,
            )

            bulk_files = st.file_uploader(
                "Select multiple files",
                type=["pdf", "docx", "html", "htm"],
                accept_multiple_files=True,
                help="Maximum transparency for batch uploads.",
                key="bulk_uploader"
            )

            if bulk_files:
                st.info(f"📋 {len(bulk_files)} files selected for batch ingestion.")
                
                # Batch Metadata Template
                with st.container():
                    st.markdown("##### 🛠️ Batch Metadata Template")
                    col_b1, col_b2 = st.columns(2)
                    with col_b1:
                        b_doc_type = st.selectbox("Doc Type", ["handbook", "circular", "policy", "other"], key="bulk_doc_type")
                        b_year = st.number_input("Year", min_value=2000, max_value=2100, value=datetime.now().year, key="bulk_year")
                    with col_b2:
                        b_dept = st.text_input("Department", value="GENERAL", key="bulk_dept")
                        b_access = st.selectbox("Access", ["public", "internal"], key="bulk_access")
                    
                    b_version = st.text_input("Version", value="1.0", key="bulk_version")
                    b_effective = st.date_input("Effective Date", value=datetime.now(), key="bulk_effective")

                if st.button("🚀  Start Bulk Ingestion", type="primary", use_container_width=True, key="start_bulk_btn"):
                    job_id = f"job_{int(datetime.now().timestamp())}"
                    files_to_process = []
                    
                    # Prepare temporary files
                    temp_paths = []
                    for f in bulk_files:
                        # [EXTENSION_POINT: BulkIngestionMonitoring]
                        # Future: BulkMonitor.emit(job_id, f.name, "processing")
                        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix) as tmp:
                            tmp.write(f.read())
                            temp_paths.append(tmp.name)
                            files_to_process.append({
                                "path": tmp.name,
                                "metadata": {
                                    "source_file": f.name,
                                    "doc_type": b_doc_type,
                                    "year": b_year,
                                    "department": b_dept,
                                    "access": b_access,
                                    "version": b_version,
                                    "effective_date": b_effective.isoformat(),
                                }
                            })

                    # Actual Processing Loop with st.status
                    with st.status("🛠️ Processing Batch...", expanded=True) as status:
                        st.write("Initializing ingestion job...")
                        
                        # We use the internal _bulk_ingest logic but step-by-step for UI progress
                        from src.admin_agent import _bulk_ingest
                        
                        # Instead of calling the full _bulk_ingest at once, we'll iterate here
                        # to show live progress in the UI.
                        report = agent.bulk_ingest(files_to_process, job_id)
                        
                        for detail in report.file_details:
                            if detail.status == "success":
                                st.write(f"✅ {detail.filename}: Ingested {detail.chunks} chunks.")
                            elif detail.status == "unsupported":
                                st.write(f"⚠️ {detail.filename}: Unsupported format.")
                            else:
                                st.write(f"❌ {detail.filename}: Failed - {detail.error}")
                        
                        status.update(label="✅ Batch Ingestion Complete!", state="complete", expanded=False)

                    # Cleanup temp files
                    for p in temp_paths:
                        if os.path.exists(p): os.unlink(p)

                    st.session_state.last_ingestion_report = report
                    st.cache_resource.clear()
                    st.rerun()

            # Display Last Report if exists
            if "last_ingestion_report" in st.session_state:
                rep = st.session_state.last_ingestion_report
                st.markdown("---")
                st.markdown(f"### 📊 Ingestion Report: `{rep.job_id}`")
                
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Total Files", rep.total_files)
                c2.metric("Success", rep.successful_files)
                c3.metric("Failed", rep.failed_files, delta=-rep.failed_files, delta_color="inverse")
                c4.metric("Unsupported", rep.unsupported_files)
                c5.metric("Chunks Created", rep.total_chunks)

                if rep.file_details:
                    df_rep = pd.DataFrame([d.model_dump() for d in rep.file_details])
                    st.table(df_rep)
                
                if st.button("🧹 Clear Report"):
                    del st.session_state.last_ingestion_report
                    st.rerun()

        # ── C: Delete by Metadata ────────────────────────────────────────────
        with st.expander("🗑️  Delete Documents by Metadata", expanded=False):
            st.markdown(
                '<div class="danger-banner">'
                "⚠️  Deletions are permanent and cannot be undone. "
                "Apply filters carefully before confirming."
                "</div>",
                unsafe_allow_html=True,
            )

            d1, d2, d3 = st.columns(3)
            with d1:
                d_topic   = st.text_input("Topic",   key="del_topic")
                d_year    = st.number_input(
                    "Year (0 = any)", min_value=0, max_value=2100, value=0, key="del_year"
                )
            with d2:
                d_dept    = st.text_input("Department", key="del_dept")
                d_version = st.text_input("Version",    key="del_version")
            with d3:
                d_access  = st.selectbox("Access",   ["", "public", "internal"], key="del_access")
                d_doctype = st.selectbox(
                    "Doc Type", ["", "handbook", "circular", "policy", "other"], key="del_doctype"
                )

            confirm_delete = st.checkbox(
                "I understand this is irreversible and confirm deletion"
            )

            if st.button(
                "🗑️  Delete Matching Chunks",
                type="secondary",
                disabled=not confirm_delete,
                key="delete_btn",
            ):
                filters: dict = {}
                if d_topic:   filters["topic"]    = d_topic
                if d_year:    filters["year"]     = d_year
                if d_dept:    filters["department"] = d_dept
                if d_version: filters["version"]  = d_version
                if d_access:  filters["access"]   = d_access
                if d_doctype: filters["doc_type"] = d_doctype

                if not filters:
                    st.error("Specify at least one filter to prevent accidental mass deletion.")
                else:
                    with st.spinner("Deleting…"):
                        result = agent.delete_by_metadata(filters)
                    if "SUCCESS" in result:
                        st.success(result)
                        st.cache_resource.clear()
                    else:
                        st.error(result)

        # ── D: Export Metadata ───────────────────────────────────────────────
        with st.expander("💾  Export Metadata Backup", expanded=False):
            all_meta = get_store().get_all_metadata()

            if not all_meta:
                st.markdown(
                    '<div class="empty-state" style="padding:30px 20px;">'
                    '<div class="empty-state-icon">📭</div>'
                    '<div class="empty-state-title">Nothing to export</div>'
                    '<div class="empty-state-body">Ingest documents first.</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                df = pd.DataFrame(all_meta)

                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    st.download_button(
                        "⬇️  Download JSON",
                        data=json.dumps(all_meta, indent=2).encode(),
                        file_name="kb_metadata_backup.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                with dl2:
                    csv_buf = io.StringIO()
                    df.to_csv(csv_buf, index=False)
                    st.download_button(
                        "⬇️  Download CSV",
                        data=csv_buf.getvalue().encode(),
                        file_name="kb_metadata_backup.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with dl3:
                    _s2 = get_store().get_stats()
                    _md_lines = [
                        "# University Knowledge Base — Status Report",
                        f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
                        "",
                        "## Summary",
                        "| Metric | Value |",
                        "|---|---|",
                        f"| Total Chunks | {_s2.total_chunks} |",
                        f"| Unique Sources | {_s2.unique_sources} |",
                        f"| Topics | {len(_s2.unique_topics)} |",
                        f"| Departments | {len(_s2.unique_departments)} |",
                        f"| Year Range | {_s2.year_range[0]} – {_s2.year_range[1]} |",
                        f"| Verified Chunks | {_s2.verified_chunks} |",
                        "",
                        "## Document Types",
                    ] + [f"- **{dt}**: {cnt} chunks" for dt, cnt in _s2.doc_type_counts.items()]
                    _md_lines += [
                        "",
                        "## Topics",
                    ] + [f"- `{t}`" for t in _s2.unique_topics]
                    st.download_button(
                        "⬇️  Download MD Report",
                        data="\n".join(_md_lines).encode(),
                        file_name="kb_status_report.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )

                st.dataframe(df, use_container_width=True, height=320)

        # ── E: Reindex Recommendation ────────────────────────────────────────
        with st.expander("🔄  Reindex Recommendation", expanded=False):
            st.caption(
                "Analyse the knowledge base for fragmentation, stale vectors, "
                "or coverage gaps."
            )
            if st.button("Analyse KB Health", key="health_btn"):
                with st.spinner("Analysing…"):
                    rec = agent.recommend_reindex()
                if "RECOMMENDATION" in rec.upper():
                    st.warning(rec)
                else:
                    st.success(rec)

        # ── G: Version Lineage & History Manager ─────────────────────────────
        with st.expander("📜 Version Lineage & History Manager", expanded=False):
            st.markdown(
                '<div style="font-size:0.85rem; color:var(--text-muted); margin-bottom:15px;">'
                "Inspect the lifecycle of specific circulars and perform rollbacks to previous versions."
                "</div>",
                unsafe_allow_html=True
            )
            
            vh1, vh2 = st.columns([2, 1])
            with vh1:
                h_topic = st.text_input("Topic to Inspect (e.g. 'exam_rules')", key="vh_topic")
            with vh2:
                h_dept = st.text_input("Department", value="GENERAL", key="vh_dept")
                
            if st.button("🔍  Fetch Version History"):
                if not h_topic:
                    st.error("Please enter a topic.")
                else:
                    history = get_store().get_version_history(h_topic, h_dept or "GENERAL")
                    if not history:
                        st.info(f"No history found for topic '{h_topic}'.")
                    else:
                        for doc in history:
                            status_color = "#34d399" if doc.get("status") == "active" else "#94a3b8"
                            if doc.get("status") == "obsolete": status_color = "#ef4444"
                            
                            with st.container():
                                st.markdown(
                                    f'<div style="padding:15px; border:1px solid var(--border-subtle); '
                                    f'border-radius:8px; margin-bottom:10px; border-left:5px solid {status_color};">'
                                    f'<div style="display:flex; justify-content:space-between;">'
                                    f'<strong>{doc.get("source_file")} (v{doc.get("version")})</strong>'
                                    f'<span style="background:{status_color}; color:white; padding:2px 8px; '
                                    f'border-radius:4px; font-size:0.7rem; font-weight:bold;">{doc.get("status").upper()}</span>'
                                    f'</div>'
                                    f'<div style="font-size:0.8rem; color:var(--text-muted); margin-top:5px;">'
                                    f'Effective: {doc.get("effective_date")} | Year: {doc.get("year")}</div>'
                                    f"</div>",
                                    unsafe_allow_html=True
                                )
                                
                                c1, c2, c3 = st.columns([1,1,1])
                                if doc.get("status") != "active":
                                    with c1:
                                        if st.button(f"Activate {doc.get('version')}", key=f"rollback_{doc.get('version')}_{doc.get('year')}"):
                                            with st.spinner("Rolling back..."):
                                                res = agent.rollback_version(h_topic, h_dept, doc.get("source_file"))
                                                st.success(res)
                                                st.cache_resource.clear()
                                                st.rerun()
                                
                                if doc.get("status") == "active":
                                    with c2:
                                        if st.button("Archive Old Docs", key=f"sup_{doc.get('version')}"):
                                            with st.spinner("Archiving..."):
                                                res = agent.supersede_document(h_topic, h_dept, doc.get("source_file"))
                                                st.success(res)
                                                st.cache_resource.clear()
                                                st.rerun()

        # ── I: Pending Approvals Queue ────────────────────────────────────────
        with st.expander("📥  Pending Approvals Queue", expanded=True):
            st.caption("Review student submissions, AI-suggested tags, and override before publishing.")

            # Fetch pending chunks
            all_meta = get_store().get_all_metadata()
            pending = [m for m in all_meta if m.get("verification_status") == "pending"]

            if not pending:
                st.markdown(
                    '<div class="empty-state" style="padding:40px 20px;">'
                    '<div class="empty-state-icon">📭</div>'
                    '<div class="empty-state-title">No pending submissions</div>'
                    '<div class="empty-state-body">All contributions have been reviewed.</div>'
                    '</div>',
                    unsafe_allow_html=True
                )
            else:
                pending_sources = {}
                for m in pending:
                    src = m.get("source_file")
                    pending_sources.setdefault(src, []).append(m)

                for src, metas in pending_sources.items():
                    m = metas[0]

                    # ── Parse AI classification from audit_report JSON block ──
                    ai_parsed: dict = {}
                    audit_text = m.get("audit_report", "")
                    try:
                        json_block = re.search(r"```json\n(.*?)\n```", audit_text, re.DOTALL)
                        if json_block:
                            ai_parsed = json.loads(json_block.group(1))
                    except Exception:
                        pass

                    # Priority badge for the queue card
                    contrib_priority = m.get("priority", "medium")
                    ai_priority      = ai_parsed.get("priority", "")
                    pmap = {"high": "badge-priority-high", "medium": "badge-priority-medium", "low": "badge-priority-low"}
                    priority_badge = (
                        f'<span class="badge {pmap.get(contrib_priority,"badge-priority-medium")}">'
                        f'{"🔴" if contrib_priority=="high" else "🟡" if contrib_priority=="medium" else "🟢"} {contrib_priority.upper()}</span>'
                    )

                    with st.container():
                        st.markdown(
                            f'<div style="padding:18px 20px; border:1px solid rgba(245,158,11,0.25); '
                            f'border-radius:10px; margin-bottom:12px; border-left:5px solid #f59e0b; '
                            f'background:rgba(245,158,11,0.04);">'
                            f'<div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">'
                            f'<strong style="font-size:0.95rem;">{src}</strong>'
                            f'<span>{priority_badge}</span>'
                            f'</div>'
                            f'<span style="font-size:0.8rem; color:var(--text-muted);">'
                            f'Submitted by <code>{m.get("contributor_id")}</code> · '
                            f'Topic: <code>{m.get("topic")}</code> · Dept: <code>{m.get("department")}</code>'
                            f'</span>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                        # ── AI vs Contributor diff ────────────────────────────
                        if ai_parsed:
                            with st.expander("🔍 AI Classification vs Contributor Tags"):
                                fields_compare = [
                                    ("Department", ai_parsed.get("department",""), m.get("department","")),
                                    ("Topic",      ai_parsed.get("topic",""),      m.get("topic","")),
                                    ("Year",       str(ai_parsed.get("year","")),  str(m.get("year",""))),
                                    ("Access",     ai_parsed.get("access",""),     m.get("access","")),
                                    ("Priority",   ai_parsed.get("priority",""),   m.get("priority","")),
                                    ("Doc Type",   ai_parsed.get("doc_type",""),   m.get("doc_type","")),
                                ]
                                diff_html = ""
                                for label, ai_val, contrib_val in fields_compare:
                                    match_icon = '✅' if str(ai_val).lower() == str(contrib_val).lower() else '⚡'
                                    diff_html += (
                                        f'<div class="diff-row">'
                                        f'<span class="diff-label">{label}</span>'
                                        f'<span class="diff-ai">🤖 {ai_val or "—"}</span>'
                                        f'<span style="color:var(--text-muted);">vs</span>'
                                        f'<span class="diff-contrib">👤 {contrib_val or "—"}</span>'
                                        f'<span>{match_icon}</span>'
                                        f'</div>'
                                    )
                                st.markdown(
                                    f'<div style="background:rgba(0,0,0,0.2);padding:14px 16px;border-radius:8px;">'
                                    f'{diff_html}</div>',
                                    unsafe_allow_html=True
                                )
                                if ai_parsed.get("overall_summary"):
                                    st.caption(f"🤖 AI Summary: {ai_parsed['overall_summary']}")

                        if m.get("audit_report"):
                            with st.expander("📄 Full Audit Report"):
                                st.code(m.get("audit_report"), language="markdown")

                        # ── Admin Override Controls ───────────────────────────
                        with st.expander("✏️ Override Metadata Before Publishing"):
                            ov1, ov2, ov3 = st.columns(3)
                            with ov1:
                                ov_dept = st.selectbox(
                                    "Final Department",
                                    ["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"],
                                    index=(["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"].index(m.get("department","GENERAL"))
                                           if m.get("department","GENERAL") in ["GENERAL","CSE","ECE","MECH","CIVIL","ADMIN","FINANCE","HR","IT"] else 0),
                                    key=f"ov_dept_{src}"
                                )
                                ov_topic = st.text_input("Final Topic", value=m.get("topic",""), key=f"ov_topic_{src}")
                            with ov2:
                                ov_access = st.selectbox("Access", ["public","internal"],
                                    index=0 if m.get("access","public")=="public" else 1, key=f"ov_access_{src}")
                                ov_priority = st.select_slider(
                                    "Priority", options=["low","medium","high"],
                                    value=m.get("priority","medium"), key=f"ov_priority_{src}")
                            with ov3:
                                ov_doc_type = st.selectbox(
                                    "Doc Type",
                                    ["handbook","circular","policy","poster","attendance","certificate","event","other"],
                                    index=(["handbook","circular","policy","poster","attendance","certificate","event","other"].index(m.get("doc_type","other"))
                                           if m.get("doc_type","other") in ["handbook","circular","policy","poster","attendance","certificate","event","other"] else 7),
                                    key=f"ov_doc_type_{src}"
                                )

                        # ── Action Buttons ────────────────────────────────────
                        bq1, bq2, bq_space = st.columns([1.2, 1, 2])
                        with bq1:
                            if st.button("✅ Approve & Publish", key=f"appr_{src}", type="primary"):
                                res_all = get_store()._collection.get(
                                    where={"source_file": {"$eq": src}}, include=["metadatas"]
                                )
                                ids = res_all["ids"]
                                final_meta = {
                                    "status": "active",
                                    "verification_status": "verified",
                                    "is_archived": False,
                                    "department": st.session_state.get(f"ov_dept_{src}", m.get("department","GENERAL")),
                                    "topic": st.session_state.get(f"ov_topic_{src}", m.get("topic","")),
                                    "access": st.session_state.get(f"ov_access_{src}", m.get("access","public")),
                                    "priority": st.session_state.get(f"ov_priority_{src}", m.get("priority","medium")),
                                    "doc_type": st.session_state.get(f"ov_doc_type_{src}", m.get("doc_type","other")),
                                    "verification_time": datetime.utcnow().isoformat(),
                                }
                                get_store().update_metadata(ids, final_meta)
                                st.success(f"✅ Published `{src}` with admin-confirmed metadata!")
                                st.cache_resource.clear()
                                st.rerun()
                        with bq2:
                            if st.button("❌ Reject", key=f"rej_{src}"):
                                res_all = get_store()._collection.get(
                                    where={"source_file": {"$eq": src}}, include=["metadatas"]
                                )
                                get_store().delete_chunks(res_all["ids"])
                                st.warning(f"Rejected and deleted `{src}`.")
                                st.cache_resource.clear()
                                st.rerun()
        # ── I: Demo Data Seeding ──────────────────────────────────────────────
        with st.expander("🧪  Demo Data Seeding", expanded=(s.total_chunks == 0)):
            st.markdown(
                '<div class="section-caption">'
                "Load sample university circulars and handbooks to instantly preview the system's capabilities. "
                "Perfect for first-time setup or demonstrations."
                "</div>",
                unsafe_allow_html=True,
            )
            
            dd1, dd2 = st.columns(2)
            with dd1:
                if st.button("📥 Load Sample Data", type="primary", use_container_width=True):
                    with st.spinner("Seeding demo data from `data/`..."):
                        report = seed_demo_kb(get_store())
                    if "❌" in report and "✅" not in report:
                        st.error(report)
                    else:
                        st.success(report)
                        st.cache_resource.clear()
                        st.rerun()
            with dd2:
                if st.button("🗑️ Reset Sample Data", use_container_width=True):
                    with st.spinner("Removing demo data..."):
                        report = reset_demo_kb(get_store())
                    st.success(report)
                    st.cache_resource.clear()
                    st.rerun()

        # ── J: Automated Deduplication Sweep ─────────────────────────────────
        with st.expander("🧹  Automated Deduplication Sweep", expanded=False):
            st.markdown(
                '<div class="section-caption">'
                "Scan the KB for superseded document versions and semantically redundant content. "
                "Identified duplicates will be moved to <code>archive_kb</code>."
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button("🚀  Run Duplicate Sweep", type="primary", key="sweep_btn"):
                with st.spinner("Sweeping for duplicates…"):
                    # [EXTENSION_POINT: DuplicateConflictEngine]
                    # Future: replace this basic sweep with ConflictEngine.full_scan()
                    from src.admin_agent import _auto_deduplicate
                    report = _auto_deduplicate(agent._store)
                
                if "SUCCESS" in report or "✅" in report:
                    st.success(report)
                    st.cache_resource.clear()
                else:
                    st.info(report)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — ADMIN AI AGENT
# ═══════════════════════════════════════════════════════════════════════════

if tab_agent:
    with tab_agent:
        st.markdown(
            '<div class="section-heading">Admin AI Agent</div>'
            '<div class="section-caption">'
            "Manage your knowledge base through natural-language conversation."
            "</div>",
            unsafe_allow_html=True,
        )

        if not os.getenv("GROQ_API_KEY"):
            st.markdown(
                '<div class="empty-state">'
                '<div class="empty-state-icon">🤖</div>'
                '<div class="empty-state-title">AI Agent Unavailable</div>'
                '<div class="empty-state-body">'
                "<code>GROQ_API_KEY</code> is not set in your environment.<br>"
                "Set the variable and restart the app to enable this feature.<br><br>"
                "All admin tasks remain available in the <strong>Admin Panel</strong> tab."
                "</div></div>",
                unsafe_allow_html=True,
            )
        else:
            agent_inst = get_agent()

            # Chat history in session state
            if "agent_messages" not in st.session_state:
                st.session_state.agent_messages = []

            # Display chat history (Standard Flow)
            for msg in st.session_state.agent_messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            # Input (remains at bottom naturally)
            if user_input := st.chat_input("Ask the Admin Agent… (e.g. 'Show KB stats')"):
                st.session_state.agent_messages.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.markdown(user_input)

                with st.chat_message("assistant"):
                    with st.spinner("Executing admin command…"):
                        response = agent_inst.run(user_input)
                    st.markdown(response)
                    st.session_state.agent_messages.append({"role": "assistant", "content": response})
                
                st.rerun()

            col_clear, col_space = st.columns([1, 3])
            with col_clear:
                if st.button("🗑️ Clear Chat", use_container_width=True):
                    st.session_state.agent_messages = []
                    st.rerun()

            # ─────────────────────────────────────────────────────────────────
            # DEBUG LOGS (Traceability)
            # ─────────────────────────────────────────────────────────────────
            with st.expander("🛠️ Debug Information (Agent Logs)", expanded=False):
                log_file = "data/agent_debug.log"
                if os.path.exists(log_file):
                    with open(log_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    st.text_area("Live Agent Logs (Last 50 events)", value="".join(lines[-50:]), height=300)
                    if st.button("🗑️ Clear Debug Logs"):
                        os.remove(log_file)
                        st.rerun()
                else:
                    st.info("No debug logs found yet. Run the agent first!")

        st.markdown("")
        st.markdown(
            '<div style="margin-top:30px; padding-top:20px; border-top:1px solid rgba(201,168,76,0.2);">'
            '<div class="section-caption" style="margin-bottom:15px;">💡 Example Prompts</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        examples = [
            "Show me the current KB statistics.",
            "Check for duplicate exam rules documents.",
            "Are there any reindexing recommendations?",
            "What topics are available in the knowledge base?",
            "Delete all chunks from year 2022 with topic exam_rules.",
        ]

        for ex in examples:
            st.markdown(
                f'<div class="prompt-chip" style="'
                'padding:10px 14px;margin:6px 0;'
                'background:rgba(201,168,76,0.08);border-left:3px solid #c9a84c;'
                'border-radius:4px;font-size:0.9rem;cursor:pointer;">'
                f'{ex}</div>',
                unsafe_allow_html=True,
            )
