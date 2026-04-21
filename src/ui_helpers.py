"""
ui_helpers.py — Reusable UI component renderers for University KB.

Pure HTML string generators and st.markdown wrappers.
Zero dependency on core KB logic — safe to import and call from app.py.
"""
from __future__ import annotations
from datetime import datetime
import streamlit as st


# ── Trust Badges ─────────────────────────────────────────────────────────────

def _trust_badge_html(
    verification_status: str,
    year: int | str,
    score: float,
    dept: str = "",
    access: str = "public",
) -> str:
    """Return an HTML string for a compact source-trust indicator row."""
    verified = verification_status == "verified"
    trust_icon  = "✅" if verified else "⏳"
    trust_label = "Verified" if verified else "Pending"
    trust_color = "#34d399" if verified else "#fbbf24"

    try:
        y = int(year)
    except (TypeError, ValueError):
        y = 0

    now_year = datetime.utcnow().year
    if y >= now_year - 1:
        fi, fl, fc = "🟢", "Current", "#34d399"
    elif y >= now_year - 3:
        fi, fl, fc = "🟡", "Recent", "#fbbf24"
    elif y > 0:
        fi, fl, fc = "🔴", "May be outdated", "#f87171"
    else:
        fi, fl, fc = "⚪", "Unknown year", "#94a3b8"

    score_pct = int(score * 100) if score else 0
    bar_color = "#34d399" if score_pct >= 70 else "#fbbf24" if score_pct >= 45 else "#f87171"
    access_icon = "🔒" if access == "internal" else "🌐"

    return (
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;'
        f'padding:5px 0;font-size:0.73rem;font-family:var(--font-mono);">'
        f'<span style="color:{trust_color};font-weight:600">{trust_icon} {trust_label}</span>'
        f'<span style="color:#4a5c70">·</span>'
        f'<span style="color:{fc}">{fi} {fl}</span>'
        f'<span style="color:#4a5c70">·</span>'
        f'<span style="color:#94a3b8">{access_icon} {access.capitalize()}</span>'
        f'<span style="color:#4a5c70">·</span>'
        f'<span style="color:#4a5c70">Match&nbsp;</span>'
        f'<span style="display:inline-flex;align-items:center;gap:4px">'
        f'<span style="display:inline-block;height:5px;width:48px;background:#1e2d45;'
        f'border-radius:3px;overflow:hidden;vertical-align:middle;">'
        f'<span style="display:block;height:100%;width:{score_pct}%;'
        f'background:{bar_color};border-radius:3px"></span></span>'
        f'<span style="color:{bar_color};font-weight:600">{score_pct}%</span>'
        f'</span></div>'
    )


def render_source_citation(
    rank: int,
    source_file: str,
    content_snippet: str,
    verification_status: str = "pending",
    year: int | str = 0,
    dept: str = "",
    access: str = "public",
    score: float = 0.0,
) -> None:
    """Render a single source citation card with trust indicators."""
    dept_html = (
        f'&nbsp;·&nbsp;<code style="font-size:0.7rem;color:#7ab3f0">{dept}</code>'
        if dept else ""
    )
    year_html = f"&nbsp;·&nbsp;📅 {year}" if year and str(year) != "0" else ""

    st.markdown(
        f'<div style="padding:12px 16px;border:1px solid var(--border);'
        f'border-left:3px solid var(--accent-gold);border-radius:var(--radius-md);'
        f'background:var(--bg-card);margin-bottom:10px;">'
        f'<div style="font-size:0.82rem;font-weight:600;color:var(--text-primary);'
        f'margin-bottom:4px;">#{rank} · {source_file}{dept_html}{year_html}</div>'
        + _trust_badge_html(verification_status, year, score, dept, access)
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(content_snippet[:400] + ("..." if len(content_snippet) > 400 else ""))


# ── Onboarding Banner ─────────────────────────────────────────────────────────

def render_onboarding_banner(is_empty: bool) -> None:
    """Show a first-run guide banner when the KB has no documents."""
    if not is_empty:
        return

    st.markdown(
        """
        <div style="background:linear-gradient(135deg,rgba(201,168,76,0.06),rgba(59,130,246,0.04));
        border:1px solid rgba(201,168,76,0.25);border-radius:var(--radius-lg);
        padding:26px 30px;margin-bottom:24px;">
          <div style="display:flex;align-items:center;gap:12px;margin-bottom:16px;">
            <span style="font-size:1.8rem">🚀</span>
            <div>
              <div style="font-family:var(--font-display);font-size:1.05rem;font-weight:700;
              color:var(--text-primary)">Welcome — Knowledge Base is Empty</div>
              <div style="font-size:0.8rem;color:var(--text-muted);margin-top:2px">
                Follow the steps below to get started. Use Admin Panel to ingest or load demo data.
              </div>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;">
            <div style="background:rgba(255,255,255,0.03);border:1px solid var(--border);
            border-radius:var(--radius-md);padding:14px;">
              <div style="font-size:1.1rem;margin-bottom:5px">🎓</div>
              <div style="font-weight:600;font-size:0.83rem;color:var(--text-primary);margin-bottom:3px">Students</div>
              <div style="font-size:0.76rem;color:var(--text-muted);line-height:1.5">
                Search campus policies and circulars using natural language.
              </div>
            </div>
            <div style="background:rgba(255,255,255,0.03);border:1px solid var(--border);
            border-radius:var(--radius-md);padding:14px;">
              <div style="font-size:1.1rem;margin-bottom:5px">📤</div>
              <div style="font-weight:600;font-size:0.83rem;color:var(--text-primary);margin-bottom:3px">Contributors</div>
              <div style="font-size:0.76rem;color:var(--text-muted);line-height:1.5">
                Enter your roll number in the sidebar, then upload documents for AI review.
              </div>
            </div>
            <div style="background:rgba(255,255,255,0.03);border:1px solid var(--border);
            border-radius:var(--radius-md);padding:14px;">
              <div style="font-size:1.1rem;margin-bottom:5px">🛠️</div>
              <div style="font-weight:600;font-size:0.83rem;color:var(--text-primary);margin-bottom:3px">Admins</div>
              <div style="font-size:0.76rem;color:var(--text-muted);line-height:1.5">
                Enter the admin secret to unlock ingestion, approvals, and AI agent tools.
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Submission Pipeline ───────────────────────────────────────────────────────

def render_submission_pipeline(current_stage: str = "submitted") -> None:
    """
    Visual stage tracker for contributor submissions.
    current_stage: 'submitted' | 'audited' | 'pending' | 'published'
    """
    stages = [
        ("submitted", "📤", "Submitted"),
        ("audited",   "🤖", "AI Audited"),
        ("pending",   "🕐", "Admin Review"),
        ("published", "✅", "Published"),
    ]
    stage_keys = [s[0] for s in stages]
    current_idx = stage_keys.index(current_stage) if current_stage in stage_keys else 0

    items_html = ""
    for i, (key, icon, label) in enumerate(stages):
        if i < current_idx:
            color, bg, dot = "#34d399", "rgba(52,211,153,0.1)", "#34d399"
        elif i == current_idx:
            color, bg, dot = "#c9a84c", "rgba(201,168,76,0.12)", "#c9a84c"
        else:
            color, bg, dot = "#4a5c70", "rgba(255,255,255,0.02)", "#4a5c70"

        connector = (
            f'<div style="flex:1;height:2px;'
            f'background:{"#34d399" if i < current_idx else "var(--border)"};'
            f'margin:0 4px;align-self:center;min-width:16px"></div>'
            if i < len(stages) - 1 else ""
        )
        items_html += (
            f'<div style="display:flex;flex-direction:column;align-items:center;gap:4px;min-width:64px">'
            f'<div style="width:36px;height:36px;border-radius:50%;background:{bg};'
            f'border:2px solid {dot};display:flex;align-items:center;'
            f'justify-content:center;font-size:0.95rem">{icon}</div>'
            f'<div style="font-size:0.66rem;font-weight:600;color:{color};'
            f'text-align:center;font-family:var(--font-body)">{label}</div>'
            f'</div>' + connector
        )

    st.markdown(
        f'<div style="background:var(--bg-card);border:1px solid var(--border);'
        f'border-radius:var(--radius-md);padding:18px 22px;margin-top:14px;">'
        f'<div style="font-size:0.72rem;font-weight:600;color:var(--text-muted);'
        f'text-transform:uppercase;letter-spacing:0.07em;margin-bottom:12px">Submission Status</div>'
        f'<div style="display:flex;align-items:center">{items_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── KB Health Pill ────────────────────────────────────────────────────────────

def render_kb_health_pill(total_chunks: int) -> None:
    """Render a colored health status pill (sidebar use)."""
    if total_chunks > 50:
        color, label = "#34d399", "Healthy"
    elif total_chunks > 0:
        color, label = "#fbbf24", "Sparse"
    else:
        color, label = "#f87171", "Empty"

    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;font-size:0.76rem;'
        f'color:var(--text-muted);font-family:var(--font-mono);'
        f'padding:6px 10px;background:var(--bg-elevated);border:1px solid var(--border);'
        f'border-radius:var(--radius-sm);margin:6px 0">'
        f'<span style="color:{color}">●</span>'
        f'<span>KB: <strong style="color:{color}">{label}</strong></span>'
        f'<span style="margin-left:auto">{total_chunks:,} chunks</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
