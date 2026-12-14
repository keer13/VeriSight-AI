"""Video Detection view for VeriSight AI (left preview + Analyse, right results + frame-wise breakdown)."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from ..detector import (
    AVAILABLE_ENGINES,
    VeriSightDetector,
    get_device_label,
    paired_percentages,
)
from ..styles import render_probability_bars, render_verdict_banner
from ..video_processor import VideoAnalysis, analyze_video

SUPPORTED_VIDEO_TYPES = ["mp4", "mov", "avi"]


def _build_frame_table(analysis: VideoAnalysis) -> pd.DataFrame:
    rows = []
    for f in analysis.frames:
        ai_pct, human_pct = paired_percentages(f.result.ai_probability)
        rows.append(
            {
                "Frame": f.frame_index,
                "Timestamp": f.timestamp_label,
                "AI-Generated (%)": ai_pct,
                "Human-Created (%)": human_pct,
                "Result": f.result.label,
            }
        )
    return pd.DataFrame(rows)


def render_video_workspace(
    detector: VeriSightDetector,
    filename: str,
    raw_bytes: bytes,
    engine: str,
    num_frames: int,
) -> None:
    """Render left video preview + Analyse button and right overall results + frame-wise strip."""
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    cache_key = f"{file_hash}:{engine}:{num_frames}"

    if "video_results" not in st.session_state:
        st.session_state["video_results"] = {}

    left_col, right_col = st.columns([1.0, 1.05], gap="large")

    with left_col:
        with st.container(border=True):
            st.video(raw_bytes)
            analyse_clicked = st.button(
                "Analyse",
                type="primary",
                width="stretch",
                key=f"analyse_video_{cache_key}",
            )

    with right_col:
        if analyse_clicked:
            progress_bar = st.progress(0.0, text="Preparing video analysis...")

            def _on_progress(fraction: float, message: str) -> None:
                progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)

            try:
                analysis = analyze_video(
                    video_bytes=raw_bytes,
                    filename=filename,
                    detector=detector,
                    engine=engine,
                    num_frames=num_frames,
                    progress_callback=_on_progress,
                )
                st.session_state["video_results"][cache_key] = analysis
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Could not analyse video '{filename}': {exc}")
                return
            finally:
                progress_bar.empty()

        analysis: VideoAnalysis | None = st.session_state["video_results"].get(cache_key)
        if analysis is None:
            st.markdown(
                """
                <div class="vs-placeholder">
                    Preview ready. Click <b style="color:#E2E8F0;">Analyse</b> to extract frames
                    and view frame-wise and overall results.
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        render_verdict_banner(
            label=analysis.overall_label,
            note=analysis.uncertainty_reason,
        )
        render_probability_bars(analysis.overall_ai_probability, prefix="Overall ")
        st.caption(
            f"{len(analysis.frames)} frames analysed · "
            f"{analysis.ai_frame_count} AI-Generated · "
            f"{analysis.human_frame_count} Human-Created · "
            f"{analysis.uncertain_frame_count} Uncertain"
        )

        with st.expander("Advanced Model Details", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                selected_engine = st.selectbox(
                    "Detection Model",
                    options=AVAILABLE_ENGINES,
                    index=AVAILABLE_ENGINES.index(engine),
                    key=f"video_engine_override_{file_hash}",
                )
            with c2:
                selected_frames = st.slider(
                    "Sampled Frames",
                    min_value=6,
                    max_value=20,
                    value=num_frames,
                    step=2,
                    key=f"video_frames_override_{file_hash}",
                )

            if selected_engine != engine or selected_frames != num_frames:
                st.session_state["selected_engine"] = selected_engine
                st.session_state["video_num_frames"] = selected_frames
                st.rerun()

            meta = analysis.metadata
            st.caption(
                f"Engine: **{analysis.engine}** · Device: **{get_device_label(detector.device)}** · "
                f"Time: **{analysis.total_inference_ms / 1000:.2f}s** · "
                f"Stream: **{meta.width}×{meta.height} @ {meta.fps:.1f} FPS ({meta.codec})**"
            )
            st.caption(
                f"Informative frames: **{analysis.informative_frame_count}/{len(analysis.frames)}** · "
                f"Median AI: **{analysis.median_ai_probability * 100:.1f}%** · "
                f"Range: **{analysis.min_ai_probability * 100:.1f}%–{analysis.peak_ai_probability * 100:.1f}%** · "
                f"Std: **±{analysis.std_ai_probability * 100:.1f}%**"
            )

            for model_name, scores in analysis.per_model_means.items():
                m_ai, m_human = paired_percentages(scores["ai"])
                st.write(f"- **{model_name} (mean):** AI-Generated `{m_ai:.1f}%` · Human-Created `{m_human:.1f}%`")

            st.dataframe(_build_frame_table(analysis), width="stretch", hide_index=True)

    st.markdown("#### Frame-wise Results")

    cols_per_row = 4
    for row_start in range(0, len(analysis.frames), cols_per_row):
        row_items = analysis.frames[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for col, frame in zip(cols, row_items):
            ai_pct, human_pct = paired_percentages(frame.result.ai_probability)
            label = frame.result.label

            if label == "AI-Generated":
                badge_cls = "vs-badge-ai"
                short_label = "AI"
            elif label == "Human-Created":
                badge_cls = "vs-badge-human"
                short_label = "Human"
            else:
                badge_cls = "vs-badge-uncertain"
                short_label = "Uncertain"

            with col:
                st.image(frame.thumbnail, width="stretch")
                st.markdown(
                    f"""
                    <div class="vs-frame-meta">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.3rem; margin-bottom:0.35rem;">
                            <span style="font-size:0.78rem; color:#CBD5E1; font-weight:600;">
                                Frame #{frame.frame_index} · {frame.timestamp_label}
                            </span>
                            <span class="vs-badge {badge_cls}" style="font-size:0.64rem; padding:0.12rem 0.42rem;">
                                {short_label}
                            </span>
                        </div>
                        <div style="display:flex; justify-content:space-between; font-size:0.76rem; color:#94A3B8;">
                            <span>AI: <b style="color:#FDA4AF;">{ai_pct:.1f}%</b></span>
                            <span>Human: <b style="color:#6EE7B7;">{human_pct:.1f}%</b></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
