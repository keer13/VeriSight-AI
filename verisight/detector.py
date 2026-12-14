"""Calibrated AI-generated vs. human-created detection engine for images and video frames."""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

SMAUG_MODEL_ID = "abacusai/Smaug-AI-Image-Detector"
VIT_MODEL_ID = "aaronkantrowitz/ai-human-generated-image-detection"

ENGINE_SMAUG = "Smaug AI Detector"
ENGINE_ENSEMBLE = "Dual-Model Cross-Check (Smaug + ViT)"
ENGINE_VIT = "ViT AI Detector"

AVAILABLE_ENGINES = [ENGINE_SMAUG, ENGINE_ENSEMBLE, ENGINE_VIT]

# Decision thresholds calibrated to avoid false AI predictions on genuine media
# and surface "Uncertain" when confidence is borderline.
AI_DECISION_THRESHOLD = 0.65
HUMAN_DECISION_THRESHOLD = 0.35

MIN_IMAGE_SIDE_PX = 96
MIN_LUMA_STD = 6.0


def paired_percentages(ai_prob: float) -> tuple[float, float]:
    """Convert a probability in [0, 1] to rounded 1-decimal percentages summing to exactly 100.0."""
    clamped = min(max(float(ai_prob), 0.0), 1.0)
    ai_pct = round(clamped * 100.0, 1)
    human_pct = round(100.0 - ai_pct, 1)
    return ai_pct, human_pct


@dataclass
class DetectionResult:
    """Structured prediction output for a single image or video frame."""

    ai_probability: float
    human_probability: float
    label: str  # "AI-Generated", "Human-Created", or "Uncertain"
    confidence: float
    is_informative: bool = True
    uncertainty_reason: str = ""
    conflict_detected: bool = False
    inference_ms: float = 0.0
    model_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)


def detect_device() -> str:
    """Select the fastest available PyTorch compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_device_label(device: Optional[str] = None) -> str:
    """Human-readable hardware label for the active compute device."""
    dev = device or detect_device()
    if dev == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    if dev == "mps":
        return "Apple Silicon (MPS)"
    return "CPU"


def prepare_rgb_image(image: Image.Image) -> Image.Image:
    """Normalize EXIF orientation and ensure 3-channel RGB format."""
    transposed = ImageOps.exif_transpose(image)
    if transposed.mode != "RGB":
        if transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            rgba = transposed.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[3])
            return background
        return transposed.convert("RGB")
    return transposed


def check_image_informativeness(image: Image.Image) -> tuple[bool, str]:
    """Check whether an image/frame has enough resolution and visual detail to analyze reliably."""
    w, h = image.size
    if min(w, h) < MIN_IMAGE_SIDE_PX:
        return False, f"Resolution ({w}x{h}) is too small for reliable forensic detection."
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if float(np.std(gray)) < MIN_LUMA_STD:
        return False, "Image has near-uniform color or insufficient visual detail."
    return True, ""


def classify_probabilities(
    ai_prob: float,
    is_informative: bool = True,
    low_detail_reason: str = "",
    smaug_prob: Optional[float] = None,
    vit_prob: Optional[float] = None,
) -> tuple[str, str, bool]:
    """Map probability and cross-model agreement to a 3-way verdict + conflict flag."""
    if not is_informative:
        return (
            "Uncertain",
            low_detail_reason or "Insufficient visual detail for reliable classification.",
            False,
        )

    conflict_detected = False
    if smaug_prob is not None and vit_prob is not None:
        disagreement = abs(smaug_prob - vit_prob)
        opposite_sides = (smaug_prob >= 0.5 and vit_prob < 0.5) or (
            smaug_prob < 0.5 and vit_prob >= 0.5
        )
        if disagreement >= 0.45 and opposite_sides:
            conflict_detected = True
            if 0.15 < smaug_prob < 0.85:
                return (
                    "Uncertain",
                    "Conflicting predictions between detection models.",
                    True,
                )

    if ai_prob >= AI_DECISION_THRESHOLD:
        return "AI-Generated", "", conflict_detected
    if ai_prob <= HUMAN_DECISION_THRESHOLD:
        return "Human-Created", "", conflict_detected
    return (
        "Uncertain",
        "Prediction confidence is borderline (35%–65%).",
        conflict_detected,
    )


def _resolve_model_path(repo_id: str) -> str:
    """Resolve a HuggingFace model locally first, downloading only if absent."""
    try:
        return snapshot_download(repo_id=repo_id, local_files_only=True)
    except Exception:
        return snapshot_download(repo_id=repo_id)


def _load_smaug_module(snapshot_path: str):
    """Load smaug_image_detect.py from the model snapshot without polluting sys.path."""
    module_file = os.path.join(snapshot_path, "smaug_image_detect.py")
    spec = importlib.util.spec_from_file_location("verisight_smaug_detect", module_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Smaug detector script from {module_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["verisight_smaug_detect"] = module
    spec.loader.exec_module(module)
    return module


class _SmaugBackend:
    """Wrapper around abacusai/Smaug-AI-Image-Detector."""

    def __init__(self, device: str) -> None:
        self.device = device
        snapshot_path = _resolve_model_path(SMAUG_MODEL_ID)
        module = _load_smaug_module(snapshot_path)
        self.detector = module.SmaugImageDetect.from_pretrained(snapshot_path, device=device)

    @torch.no_grad()
    def predict_batch(
        self, images: List[Image.Image], crops: int = 3, batch_size: int = 8
    ) -> List[float]:
        if not images:
            return []
        probs = self.detector(images, crops=crops, batch_size=batch_size)
        return [float(min(max(p, 0.0), 1.0)) for p in probs]


class _ViTBackend:
    """Wrapper around aaronkantrowitz/ai-human-generated-image-detection."""

    def __init__(self, device: str) -> None:
        self.device = device
        model_path = _resolve_model_path(VIT_MODEL_ID)
        self.processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForImageClassification.from_pretrained(
            model_path, local_files_only=True
        )
        self.model.to(device)
        self.model.eval()
        self.ai_idx, self.human_idx = self._resolve_label_indices()

    def _resolve_label_indices(self) -> tuple[int, int]:
        id2label = getattr(self.model.config, "id2label", {}) or {}
        ai_idx = None
        human_idx = None
        for idx, name in id2label.items():
            lowered = str(name).lower()
            if "ai" in lowered or "fake" in lowered or "generated" in lowered:
                ai_idx = int(idx)
            elif "human" in lowered or "real" in lowered:
                human_idx = int(idx)
        if ai_idx is None or human_idx is None:
            return 1, 0
        return ai_idx, human_idx

    @torch.no_grad()
    def predict_batch(self, images: List[Image.Image], batch_size: int = 16) -> List[float]:
        if not images:
            return []
        ai_probs: List[float] = []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu()
            for row in probs:
                ai_p = float(row[self.ai_idx].item())
                human_p = float(row[self.human_idx].item())
                total = ai_p + human_p
                ai_probs.append(ai_p / total if total > 0 else 0.5)
        return ai_probs


class VeriSightDetector:
    """Detection engine supporting Smaug, Dual-Model Cross-Check, and ViT inference."""

    DUAL_SMAUG_WEIGHT = 0.85
    DUAL_VIT_WEIGHT = 0.15

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device or detect_device()
        self._smaug: Optional[_SmaugBackend] = None
        self._vit: Optional[_ViTBackend] = None

    def ensure_loaded(self, engine: str) -> None:
        """Lazily load only the backend(s) needed by the selected engine."""
        if engine in (ENGINE_SMAUG, ENGINE_ENSEMBLE) and self._smaug is None:
            self._smaug = _SmaugBackend(self.device)
        if engine in (ENGINE_ENSEMBLE, ENGINE_VIT) and self._vit is None:
            self._vit = _ViTBackend(self.device)

    def predict_image(
        self, image: Image.Image, engine: str = ENGINE_SMAUG
    ) -> DetectionResult:
        """Analyze a single image using 3-crop native-resolution inference."""
        return self.predict_batch([image], engine=engine, smaug_crops=3)[0]

    def predict_batch(
        self,
        images: Iterable[Image.Image],
        engine: str = ENGINE_SMAUG,
        smaug_crops: int = 3,
        batch_size: int = 8,
    ) -> List[DetectionResult]:
        """Analyze a batch of images or video frames with quality and conflict checks."""
        prepared = [prepare_rgb_image(img) for img in images]
        if not prepared:
            return []

        self.ensure_loaded(engine)
        t0 = time.perf_counter()

        informativeness = [check_image_informativeness(img) for img in prepared]

        smaug_probs: Optional[List[float]] = None
        vit_probs: Optional[List[float]] = None

        if engine in (ENGINE_SMAUG, ENGINE_ENSEMBLE) and self._smaug is not None:
            smaug_probs = self._smaug.predict_batch(
                prepared, crops=smaug_crops, batch_size=batch_size
            )
        if engine in (ENGINE_ENSEMBLE, ENGINE_VIT) and self._vit is not None:
            vit_probs = self._vit.predict_batch(prepared, batch_size=max(batch_size, 16))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = elapsed_ms / len(prepared)

        results: List[DetectionResult] = []
        for idx in range(len(prepared)):
            is_inf, inf_reason = informativeness[idx]
            breakdown: dict[str, dict[str, float]] = {}
            sp = smaug_probs[idx] if smaug_probs is not None else None
            vp = vit_probs[idx] if vit_probs is not None else None

            if sp is not None:
                breakdown[ENGINE_SMAUG] = {"ai": sp, "human": 1.0 - sp}
            if vp is not None:
                breakdown[ENGINE_VIT] = {"ai": vp, "human": 1.0 - vp}

            if engine == ENGINE_ENSEMBLE and sp is not None and vp is not None:
                ai_p = self.DUAL_SMAUG_WEIGHT * sp + self.DUAL_VIT_WEIGHT * vp
            elif sp is not None:
                ai_p = sp
            elif vp is not None:
                ai_p = vp
            else:
                raise RuntimeError(f"No backend available for engine: {engine}")

            ai_p = float(min(max(ai_p, 0.0), 1.0))
            if not is_inf:
                ai_p = 0.5
            human_p = float(1.0 - ai_p)

            label, uncertainty_reason, conflict_detected = classify_probabilities(
                ai_prob=ai_p,
                is_informative=is_inf,
                low_detail_reason=inf_reason,
                smaug_prob=sp if engine == ENGINE_ENSEMBLE else None,
                vit_prob=vp if engine == ENGINE_ENSEMBLE else None,
            )

            results.append(
                DetectionResult(
                    ai_probability=ai_p,
                    human_probability=human_p,
                    label=label,
                    confidence=max(ai_p, human_p),
                    is_informative=is_inf,
                    uncertainty_reason=uncertainty_reason,
                    conflict_detected=conflict_detected,
                    inference_ms=per_item_ms,
                    model_breakdown=breakdown,
                )
            )

        return results
