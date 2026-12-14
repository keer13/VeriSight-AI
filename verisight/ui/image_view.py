"""Image Detection view for VeriSight AI (left preview + Analyse, right results + separate advanced details)."""

from __future__ import annotations

import hashlib
import io

import streamlit as st
from PIL import Image, ImageOps

from ..detector import (
    AVAILABLE_ENGINES,
    DetectionResult,
    VeriSightDetector,
    get_device_label,
    paired_percentages,
)
from ..styles import render_probability_bars, render_verdict_banner

SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


def render_image_workspace(
    detector: VeriSightDetector,
    filename: str,
    raw_bytes: bytes,
    engine: str,
) -> None:
    """Render left image preview + Analyse button and right AI results."""
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    cache_key = f"{file_hash}:{engine}"

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
        display_img = ImageOps.exif_transpose(pil_img)
    except Exception as exc:
        st.error(f"Could not read image '{filename}': {exc}")
        return

    if "image_results" not in st.session_state:
        st.session_state["image_results"] = {}

    left_col, right_col = st.columns([1.0, 1.05], gap="large")

    with left_col:
        with st.container(border=True):
            st.image(display_img, caption=filename, width="stretch")
            analyse_clicked = st.button(
                "Analyse",
                type="primary",
                width="stretch",
                key=f"analyse_image_{cache_key}",
            )

    with right_col:
        if analyse_clicked:
            with st.spinner("Analysing image..."):
                res = detector.predict_image(pil_img, engine=engine)
                st.session_state["image_results"][cache_key] = res

        result: DetectionResult | None = st.session_state["image_results"].get(cache_key)
        if result is None:
            st.markdown(
                """
                <div class="vs-placeholder">
                    Preview ready. Click <b style="color:#E2E8F0;">Analyse</b> to run AI detection.
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        render_verdict_banner(label=result.label, note=result.uncertainty_reason)
        render_probability_bars(result.ai_probability)

        with st.expander("Advanced Model Details", expanded=False):
            selected_engine = st.selectbox(
                "Detection Model",
                options=AVAILABLE_ENGINES,
                index=AVAILABLE_ENGINES.index(engine),
                key=f"image_engine_override_{file_hash}",
            )
            if selected_engine != engine:
                st.session_state["selected_engine"] = selected_engine
                st.rerun()

            st.caption(
                f"Engine: **{engine}** · Device: **{get_device_label(detector.device)}** · "
                f"Inference: **{result.inference_ms:.0f} ms** · "
                f"Resolution: **{display_img.width}×{display_img.height}**"
            )
            if result.conflict_detected:
                st.warning("Model disagreement detected between Smaug and ViT.")

            for model_name, scores in result.model_breakdown.items():
                m_ai, m_human = paired_percentages(scores["ai"])
                st.write(f"- **{model_name}:** AI-Generated `{m_ai:.1f}%` · Human-Created `{m_human:.1f}%`")
