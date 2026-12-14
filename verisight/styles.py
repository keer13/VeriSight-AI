"""Modern, clean styling and UI components for VeriSight AI (no sidebar)."""

from __future__ import annotations

import streamlit as st

from .detector import paired_percentages

CUSTOM_CSS = """
<style>
    /* Hide sidebar and collapse toggle completely */
    section[data-testid="stSidebar"] { display: none !important; }
    [data-testid="collapsedControl"] { display: none !important; }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1140px;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Card polish for native st.container(border=True) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 16px !important;
        padding: 0.45rem 0.65rem;
    }

    /* Welcome hero */
    .vs-hero {
        text-align: center;
        padding: 0.5rem 0 1.6rem 0;
    }
    .vs-hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.15;
    }
    .vs-brand-accent {
        background: linear-gradient(90deg, #38BDF8 0%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .vs-hero-sub {
        color: #94A3B8;
        font-size: 1rem;
        margin: 0.45rem auto 0 auto;
        max-width: 560px;
    }

    /* Top workspace bar */
    .vs-topbar-title {
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .vs-topbar-sub {
        font-size: 0.88rem;
        color: #94A3B8;
        margin: 0.15rem 0 0 0;
    }

    /* Welcome card header */
    .vs-welcome-icon {
        font-size: 1.85rem;
        line-height: 1;
        margin-bottom: 0.45rem;
    }
    .vs-welcome-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
    }
    .vs-welcome-desc {
        font-size: 0.88rem;
        color: #94A3B8;
        margin: 0 0 0.75rem 0;
        line-height: 1.45;
    }

    /* Verdict banner */
    .vs-verdict {
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .vs-verdict-ai {
        background: rgba(244, 63, 94, 0.12);
        border: 1px solid rgba(244, 63, 94, 0.42);
    }
    .vs-verdict-human {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.42);
    }
    .vs-verdict-uncertain {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .vs-verdict-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin: 0;
    }
    .vs-verdict-note {
        font-size: 0.84rem;
        color: #CBD5E1;
        margin: 0.22rem 0 0 0;
    }

    .vs-badge {
        display: inline-block;
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .vs-badge-ai {
        background: rgba(244, 63, 94, 0.22);
        color: #FDA4AF;
        border: 1px solid rgba(244, 63, 94, 0.45);
    }
    .vs-badge-human {
        background: rgba(16, 185, 129, 0.22);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .vs-badge-uncertain {
        background: rgba(245, 158, 11, 0.22);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }

    /* Two horizontal probability bars */
    .vs-prob-card {
        background: rgba(17, 24, 39, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .vs-prob-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.45rem;
    }
    .vs-prob-label {
        font-size: 0.88rem;
        font-weight: 600;
        color: #E2E8F0;
    }
    .vs-prob-val {
        font-size: 1.35rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }
    .vs-bar-track {
        width: 100%;
        height: 10px;
        background: rgba(148, 163, 184, 0.16);
        border-radius: 999px;
        overflow: hidden;
    }
    .vs-bar-ai {
        height: 100%;
        background: linear-gradient(90deg, #FB7185 0%, #F43F5E 100%);
        border-radius: 999px;
    }
    .vs-bar-human {
        height: 100%;
        background: linear-gradient(90deg, #34D399 0%, #10B981 100%);
        border-radius: 999px;
    }

    /* Placeholder card */
    .vs-placeholder {
        background: rgba(17, 24, 39, 0.6);
        border: 1px dashed rgba(148, 163, 184, 0.25);
        border-radius: 14px;
        padding: 1.5rem 1.25rem;
        color: #94A3B8;
        font-size: 0.94rem;
        text-align: center;
    }

    /* Frame card footer */
    .vs-frame-meta {
        background: rgba(17, 24, 39, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: none;
        border-radius: 0 0 10px 10px;
        padding: 0.6rem 0.75rem;
        margin-bottom: 0.95rem;
    }
</style>
"""


def inject_styles() -> None:
    """Inject modern VeriSight AI styles."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_welcome_hero() -> None:
    """Render the centered welcome header."""
    st.markdown(
        """
        <div class="vs-hero">
            <h1 class="vs-hero-title">🛡️ Veri<span class="vs-brand-accent">Sight</span> AI</h1>
            <p class="vs-hero-sub">
                Detect AI-generated vs. human-created images and videos with calibrated deep-learning forensics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_verdict_banner(label: str, note: str = "") -> None:
    """Render the verdict banner for AI-Generated, Human-Created, or Uncertain."""
    if label == "AI-Generated":
        banner_cls = "vs-verdict-ai"
        badge_cls = "vs-badge-ai"
        title_color = "#FDA4AF"
        headline = "AI-Generated"
        default_note = "Strong synthetic generation signals detected."
    elif label == "Human-Created":
        banner_cls = "vs-verdict-human"
        badge_cls = "vs-badge-human"
        title_color = "#6EE7B7"
        headline = "Human-Created"
        default_note = "Consistent with authentic camera or human-created media."
    else:
        banner_cls = "vs-verdict-uncertain"
        badge_cls = "vs-badge-uncertain"
        title_color = "#FCD34D"
        headline = "Uncertain"
        default_note = "Prediction confidence is borderline or inconsistent."

    st.markdown(
        f"""
        <div class="vs-verdict {banner_cls}">
            <div>
                <p class="vs-verdict-title" style="color: {title_color};">{headline}</p>
                <p class="vs-verdict-note">{note or default_note}</p>
            </div>
            <span class="vs-badge {badge_cls}">{label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bars(ai_prob: float, prefix: str = "") -> None:
    """Render two horizontal bars for AI-generated and Human-created percentages (always summing to 100%)."""
    ai_pct, human_pct = paired_percentages(ai_prob)
    ai_title = f"{prefix}AI-Generated" if prefix else "AI-Generated"
    human_title = f"{prefix}Human-Created" if prefix else "Human-Created"

    st.markdown(
        f"""
        <div class="vs-prob-card">
            <div class="vs-prob-row">
                <span class="vs-prob-label">{ai_title}</span>
                <span class="vs-prob-val" style="color: #FDA4AF;">{ai_pct:.1f}%</span>
            </div>
            <div class="vs-bar-track">
                <div class="vs-bar-ai" style="width: {ai_pct:.1f}%;"></div>
            </div>
        </div>
        <div class="vs-prob-card">
            <div class="vs-prob-row">
                <span class="vs-prob-label">{human_title}</span>
                <span class="vs-prob-val" style="color: #6EE7B7;">{human_pct:.1f}%</span>
            </div>
            <div class="vs-bar-track">
                <div class="vs-bar-human" style="width: {human_pct:.1f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
