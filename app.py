"""VeriSight AI — Welcome Cards & Split-View Detection Dashboard (No Sidebar)."""

from __future__ import annotations

import streamlit as st

from verisight.detector import AVAILABLE_ENGINES, ENGINE_SMAUG, VeriSightDetector
from verisight.styles import inject_styles, render_welcome_hero
from verisight.ui.image_view import SUPPORTED_IMAGE_TYPES, render_image_workspace
from verisight.ui.video_view import SUPPORTED_VIDEO_TYPES, render_video_workspace

st.set_page_config(
    page_title="VeriSight AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading VeriSight AI detection models...")
def load_detector() -> VeriSightDetector:
    """Instantiate and cache the detection engine across Streamlit reruns."""
    detector = VeriSightDetector()
    detector.ensure_loaded(ENGINE_SMAUG)
    return detector


def _render_welcome_page() -> None:
    """Render the welcome page with two side-by-side cards (Image & Video Detection)."""
    render_welcome_hero()

    col_img, col_vid = st.columns(2, gap="large")

    with col_img:
        with st.container(border=True):
            st.markdown(
                """
                <div class="vs-welcome-icon">🖼️</div>
                <div class="vs-welcome-title">Image Detection</div>
                <p class="vs-welcome-desc">
                    Upload a JPG, PNG, JPEG, or WEBP image to detect AI-generated vs. human-created content.
                </p>
                """,
                unsafe_allow_html=True,
            )
            img_upload = st.file_uploader(
                "Upload Image",
                type=SUPPORTED_IMAGE_TYPES,
                accept_multiple_files=False,
                key="welcome_image_uploader",
            )
            if img_upload is not None:
                st.session_state["active_media"] = {
                    "kind": "image",
                    "name": img_upload.name,
                    "bytes": img_upload.getvalue(),
                }
                st.rerun()

    with col_vid:
        with st.container(border=True):
            st.markdown(
                """
                <div class="vs-welcome-icon">🎬</div>
                <div class="vs-welcome-title">Video Detection</div>
                <p class="vs-welcome-desc">
                    Upload an MP4, MOV, or AVI video to analyse extracted frames and compute overall results.
                </p>
                """,
                unsafe_allow_html=True,
            )
            vid_upload = st.file_uploader(
                "Upload Video",
                type=SUPPORTED_VIDEO_TYPES,
                accept_multiple_files=False,
                key="welcome_video_uploader",
            )
            if vid_upload is not None:
                st.session_state["active_media"] = {
                    "kind": "video",
                    "name": vid_upload.name,
                    "bytes": vid_upload.getvalue(),
                }
                st.rerun()

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.expander("Advanced Model Settings", expanded=False):
        s_col1, s_col2 = st.columns(2, gap="large")
        with s_col1:
            current_engine = st.session_state.get("selected_engine", ENGINE_SMAUG)
            chosen_engine = st.selectbox(
                "Detection Model",
                options=AVAILABLE_ENGINES,
                index=AVAILABLE_ENGINES.index(current_engine),
                key="welcome_engine_selector",
            )
            st.session_state["selected_engine"] = chosen_engine
        with s_col2:
            current_frames = st.session_state.get("video_num_frames", 10)
            chosen_frames = st.slider(
                "Video frames to sample",
                min_value=6,
                max_value=20,
                value=current_frames,
                step=2,
                key="welcome_video_frames",
            )
            st.session_state["video_num_frames"] = chosen_frames


def main() -> None:
    inject_styles()
    detector = load_detector()

    if "selected_engine" not in st.session_state:
        st.session_state["selected_engine"] = ENGINE_SMAUG
    if "video_num_frames" not in st.session_state:
        st.session_state["video_num_frames"] = 10

    active_media = st.session_state.get("active_media")

    if active_media is None:
        _render_welcome_page()
        return

    kind = active_media["kind"]
    title_label = "Image Detection" if kind == "image" else "Video Detection"

    top_left, top_right = st.columns([4.5, 1.0])
    with top_left:
        st.markdown(
            f"""
            <div>
                <h2 class="vs-topbar-title">🛡️ Veri<span class="vs-brand-accent">Sight</span> AI</h2>
                <p class="vs-topbar-sub">{title_label} · {active_media["name"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_right:
        if st.button("← Upload New", width="stretch", key="back_to_welcome"):
            st.session_state.pop("active_media", None)
            st.rerun()

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    engine = st.session_state["selected_engine"]
    if kind == "image":
        render_image_workspace(
            detector=detector,
            filename=active_media["name"],
            raw_bytes=active_media["bytes"],
            engine=engine,
        )
    else:
        render_video_workspace(
            detector=detector,
            filename=active_media["name"],
            raw_bytes=active_media["bytes"],
            engine=engine,
            num_frames=st.session_state["video_num_frames"],
        )


if __name__ == "__main__":
    main()
