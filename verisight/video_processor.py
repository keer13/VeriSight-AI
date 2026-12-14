"""Video metadata inspection, frame extraction, and robust temporal AI detection."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import cv2
import numpy as np
from PIL import Image

from .detector import (
    AI_DECISION_THRESHOLD,
    ENGINE_ENSEMBLE,
    ENGINE_SMAUG,
    ENGINE_VIT,
    HUMAN_DECISION_THRESHOLD,
    DetectionResult,
    VeriSightDetector,
)


@dataclass
class VideoMetadata:
    """Technical metadata extracted from an uploaded video stream."""

    filename: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str


@dataclass
class FrameAnalysis:
    """Detection outcome for a single extracted video frame."""

    frame_index: int
    timestamp_sec: float
    timestamp_label: str
    thumbnail: Image.Image
    result: DetectionResult


@dataclass
class VideoAnalysis:
    """Aggregated frame-wise and overall detection report for a video."""

    metadata: VideoMetadata
    frames: List[FrameAnalysis]
    overall_ai_probability: float
    overall_human_probability: float
    overall_label: str  # "AI-Generated", "Human-Created", or "Uncertain"
    uncertainty_reason: str
    median_ai_probability: float
    peak_ai_probability: float
    min_ai_probability: float
    std_ai_probability: float
    ai_frame_count: int
    human_frame_count: int
    uncertain_frame_count: int
    informative_frame_count: int
    total_inference_ms: float
    engine: str
    per_model_means: dict[str, dict[str, float]] = field(default_factory=dict)


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.d for crisp timeline display."""
    seconds = max(0.0, float(seconds))
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def _decode_fourcc(fourcc_int: int) -> str:
    """Convert OpenCV integer FourCC code to a readable string."""
    if fourcc_int <= 0:
        return "Unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    cleaned = "".join(c if 32 <= ord(c) <= 126 else "" for c in chars).strip()
    return cleaned or "Unknown"


def _make_thumbnail(pil_image: Image.Image, max_width: int = 420) -> Image.Image:
    """Create an aspect-preserving thumbnail for UI rendering."""
    w, h = pil_image.size
    if w <= max_width:
        return pil_image.copy()
    scale = max_width / float(w)
    return pil_image.resize((max_width, max(1, round(h * scale))), Image.Resampling.LANCZOS)


def _compute_sample_indices(total_frames: int, num_frames: int) -> List[int]:
    """Select evenly spaced frame indices, avoiding extreme edge fade frames when possible."""
    if total_frames <= 0:
        return []
    target_count = min(max(1, num_frames), total_frames)
    if target_count == 1:
        return [total_frames // 2]

    if total_frames >= target_count + 4:
        start_idx = max(1, int(round(total_frames * 0.04)))
        end_idx = min(total_frames - 2, int(round(total_frames * 0.96)))
        if end_idx <= start_idx:
            start_idx, end_idx = 0, total_frames - 1
    else:
        start_idx, end_idx = 0, max(0, total_frames - 1)

    indices = np.linspace(start_idx, end_idx, num=target_count, dtype=int).tolist()
    seen = set()
    unique: List[int] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            unique.append(int(idx))
    return unique


def _trimmed_mean(scores: np.ndarray) -> float:
    """Compute outlier-resistant mean by trimming one min/max when enough frames exist."""
    if len(scores) >= 5:
        sorted_scores = np.sort(scores)
        trim = 1 if len(scores) < 12 else max(1, len(scores) // 10)
        return float(np.mean(sorted_scores[trim:-trim]))
    return float(np.mean(scores))


def _classify_video(
    overall_ai: float,
    std_ai: float,
    ai_count: int,
    human_count: int,
    informative_count: int,
    uncertain_count: int,
    total_count: int,
    per_model_means: dict[str, dict[str, float]],
    engine: str,
) -> tuple[str, str]:
    """Determine overall video verdict with safeguards against false AI calls and conflicts."""
    if informative_count < 2 and total_count >= 2:
        return (
            "Uncertain",
            "Too few informative video frames (e.g., low detail or solid fades) for reliable detection.",
        )
    if informative_count == 0:
        return "Uncertain", "No informative video frames could be analyzed."

    if engine == ENGINE_ENSEMBLE and ENGINE_SMAUG in per_model_means and ENGINE_VIT in per_model_means:
        smaug_m = per_model_means[ENGINE_SMAUG]["ai"]
        vit_m = per_model_means[ENGINE_VIT]["ai"]
        opposite = (smaug_m >= 0.5 and vit_m < 0.5) or (smaug_m < 0.5 and vit_m >= 0.5)
        if abs(smaug_m - vit_m) >= 0.45 and opposite and (0.15 < smaug_m < 0.85):
            return (
                "Uncertain",
                "Detection models produced conflicting predictions across video frames.",
            )

    ai_ratio = ai_count / informative_count

    if std_ai >= 0.25 and ai_count >= 1 and human_count >= 1:
        return (
            "Uncertain",
            "Frames show conflicting AI and human signals across the video.",
        )

    if overall_ai >= AI_DECISION_THRESHOLD and ai_ratio >= 0.50:
        return "AI-Generated", ""

    if overall_ai <= HUMAN_DECISION_THRESHOLD and ai_ratio < 0.30:
        return "Human-Created", ""

    if uncertain_count > informative_count / 2:
        return (
            "Uncertain",
            "Most sampled frames fell into the borderline confidence range.",
        )

    return (
        "Uncertain",
        "Frame-level scores are borderline or inconsistent across the video.",
    )


def extract_video_frames(
    video_bytes: bytes,
    filename: str,
    num_frames: int = 10,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> tuple[VideoMetadata, List[tuple[int, float, Image.Image]]]:
    """Decode uploaded video bytes and extract uniformly sampled RGB frames."""
    suffix = os.path.splitext(filename)[1].lower() or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError(
                f"Could not open video '{filename}'. Please verify it is a valid MP4, MOV, or AVI file."
            )

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0 or fps > 240.0:
                fps = 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            codec = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))

            extracted: List[tuple[int, float, Image.Image]] = []

            if total_frames > 0:
                indices = _compute_sample_indices(total_frames, num_frames)
                for step, frame_idx in enumerate(indices):
                    if progress_callback:
                        progress_callback(
                            (step + 1) / max(1, len(indices)) * 0.35,
                            f"Extracting frame {step + 1}/{len(indices)}...",
                        )
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        continue
                    if width == 0 or height == 0:
                        height, width = frame_bgr.shape[:2]
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    ts_sec = pos_msec / 1000.0 if pos_msec > 0 else frame_idx / fps
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    extracted.append((frame_idx, ts_sec, Image.fromarray(rgb)))

            if not extracted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                all_frames: List[tuple[int, float, np.ndarray]] = []
                idx = 0
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    if width == 0 or height == 0:
                        height, width = frame_bgr.shape[:2]
                    all_frames.append((idx, idx / fps, frame_bgr))
                    idx += 1
                total_frames = len(all_frames)
                if total_frames == 0:
                    raise ValueError(f"No decodable video frames found in '{filename}'.")
                for sample_idx in _compute_sample_indices(total_frames, num_frames):
                    f_idx, ts_sec, f_bgr = all_frames[sample_idx]
                    rgb = cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)
                    extracted.append((f_idx, ts_sec, Image.fromarray(rgb)))

            duration_seconds = total_frames / fps if total_frames > 0 else 0.0
            metadata = VideoMetadata(
                filename=filename,
                width=width,
                height=height,
                fps=fps,
                total_frames=total_frames,
                duration_seconds=duration_seconds,
                codec=codec,
            )
            return metadata, extracted
        finally:
            cap.release()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def analyze_video(
    video_bytes: bytes,
    filename: str,
    detector: VeriSightDetector,
    engine: str = ENGINE_SMAUG,
    num_frames: int = 10,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> VideoAnalysis:
    """Extract frames from a video and run calibrated frame-wise + overall AI detection."""
    t_start = time.perf_counter()

    metadata, raw_frames = extract_video_frames(
        video_bytes=video_bytes,
        filename=filename,
        num_frames=num_frames,
        progress_callback=progress_callback,
    )

    if not raw_frames:
        raise ValueError(f"Unable to extract any frames from '{filename}'.")

    pil_frames = [item[2] for item in raw_frames]

    if progress_callback:
        progress_callback(0.42, f"Analyzing {len(pil_frames)} extracted frames...")

    chunk_size = 4
    all_results: List[DetectionResult] = []
    for start in range(0, len(pil_frames), chunk_size):
        chunk = pil_frames[start : start + chunk_size]
        chunk_results = detector.predict_batch(
            chunk,
            engine=engine,
            smaug_crops=3,
            batch_size=len(chunk),
        )
        all_results.extend(chunk_results)
        if progress_callback:
            done_ratio = min(1.0, (start + len(chunk)) / len(pil_frames))
            progress_callback(
                0.42 + 0.56 * done_ratio,
                f"Analyzed {start + len(chunk)}/{len(pil_frames)} frames...",
            )

    frame_analyses: List[FrameAnalysis] = []
    for (frame_idx, ts_sec, pil_img), res in zip(raw_frames, all_results):
        frame_analyses.append(
            FrameAnalysis(
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                timestamp_label=format_timestamp(ts_sec),
                thumbnail=_make_thumbnail(pil_img),
                result=res,
            )
        )

    informative_frames = [f for f in frame_analyses if f.result.is_informative]
    informative_scores = np.array(
        [f.result.ai_probability for f in informative_frames], dtype=np.float64
    )

    if len(informative_scores) > 0:
        overall_ai = float(min(max(_trimmed_mean(informative_scores), 0.0), 1.0))
        median_ai = float(np.median(informative_scores))
        peak_ai = float(np.max(informative_scores))
        min_ai = float(np.min(informative_scores))
        std_ai = float(np.std(informative_scores))
    else:
        overall_ai = 0.5
        median_ai = 0.5
        peak_ai = 0.5
        min_ai = 0.5
        std_ai = 0.0

    overall_human = float(1.0 - overall_ai)

    ai_frame_count = sum(1 for f in informative_frames if f.result.label == "AI-Generated")
    human_frame_count = sum(1 for f in informative_frames if f.result.label == "Human-Created")
    uncertain_frame_count = sum(1 for f in frame_analyses if f.result.label == "Uncertain")

    per_model_means: dict[str, dict[str, float]] = {}
    if informative_frames:
        model_names = list(informative_frames[0].result.model_breakdown.keys())
        for m_name in model_names:
            m_scores = np.array(
                [f.result.model_breakdown[m_name]["ai"] for f in informative_frames],
                dtype=np.float64,
            )
            m_ai = float(min(max(_trimmed_mean(m_scores), 0.0), 1.0))
            per_model_means[m_name] = {"ai": m_ai, "human": 1.0 - m_ai}

    overall_label, uncertainty_reason = _classify_video(
        overall_ai=overall_ai,
        std_ai=std_ai,
        ai_count=ai_frame_count,
        human_count=human_frame_count,
        informative_count=len(informative_frames),
        uncertain_count=uncertain_frame_count,
        total_count=len(frame_analyses),
        per_model_means=per_model_means,
        engine=engine,
    )

    total_ms = (time.perf_counter() - t_start) * 1000.0
    if progress_callback:
        progress_callback(1.0, "Video analysis complete.")

    return VideoAnalysis(
        metadata=metadata,
        frames=frame_analyses,
        overall_ai_probability=overall_ai,
        overall_human_probability=overall_human,
        overall_label=overall_label,
        uncertainty_reason=uncertainty_reason,
        median_ai_probability=median_ai,
        peak_ai_probability=peak_ai,
        min_ai_probability=min_ai,
        std_ai_probability=std_ai,
        ai_frame_count=ai_frame_count,
        human_frame_count=human_frame_count,
        uncertain_frame_count=uncertain_frame_count,
        informative_frame_count=len(informative_frames),
        total_inference_ms=total_ms,
        engine=engine,
        per_model_means=per_model_means,
    )
