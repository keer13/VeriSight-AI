# VeriSight AI — Project Documentation

**VeriSight AI** is a Python and Streamlit application for forensic detection of AI-generated vs. human-created **images** and **videos**.

---

## 1. Scope & Capabilities

VeriSight AI contains **two modules**:

1. **Image Detection**
   - Supported formats: `JPG`, `JPEG`, `PNG` (including RGBA/transparent images), and `WEBP`.
   - Normalizes EXIF orientation and RGB channels, runs 3-crop native-resolution inference, and reports **AI-Generated**, **Human-Created**, or **Uncertain** along with two horizontal probability bars totaling `100.0%`.
2. **Video Detection**
   - Supported formats: `MP4`, `MOV`, and `AVI`.
   - Extracts uniformly spaced frames across the video timeline, analyzes each frame individually, aggregates scores using an outlier-resistant trimmed mean, and displays **frame-wise results** and **overall video results**.

---

## 2. Project Structure

```text
verisight/
├── app.py                        # Streamlit entry point (Welcome page + split workspace routing)
├── requirements.txt              # Python dependencies
├── README.md                     # Quick-start overview
├── DOCUMENTATION.md              # Full technical documentation
├── .streamlit/
│   └── config.toml               # Dark theme & server upload configuration (250 MB max)
└── verisight/
    ├── __init__.py               # Package version metadata
    ├── detector.py               # Model loading, calibration, conflict checks, & inference engine
    ├── video_processor.py        # OpenCV frame extraction & temporal aggregation
    ├── styles.py                 # Custom CSS (hidden sidebar, welcome hero, verdict & bar cards)
    └── ui/
        ├── __init__.py
        ├── image_view.py         # Image preview, Analyse action, results & advanced details
        └── video_view.py         # Video player, Analyse action, overall + frame-wise results
```

---

## 3. Detection Architecture (`verisight/detector.py`)

### Supported Engines

`VeriSightDetector` manages three selectable modes (`AVAILABLE_ENGINES`):

| Engine Constant | Display Name | Behavior |
|---|---|---|
| `ENGINE_SMAUG` *(default)* | `Smaug AI Detector` | Uses `abacusai/Smaug-AI-Image-Detector` (`_SmaugBackend`) with 3 native-resolution `528×528` crops (`smaug_crops=3`) and averaged logits. |
| `ENGINE_ENSEMBLE` | `Dual-Model Cross-Check (Smaug + ViT)` | Combines `Smaug` (`0.85` weight) and `ViT` (`0.15` weight) and flags strong opposite-side disagreements. |
| `ENGINE_VIT` | `ViT AI Detector` | Uses `aaronkantrowitz/ai-human-generated-image-detection` (`_ViTBackend`, `224×224` ViT classification). |

- **Offline-first Model Loading:** `_resolve_model_path()` checks the local HuggingFace cache (`local_files_only=True`) first and downloads from HuggingFace Hub only if absent.
- **Hardware Acceleration:** `detect_device()` automatically selects `cuda`, Apple Silicon `mps`, or `cpu`.
- **Image Preprocessing:** `prepare_rgb_image()` applies EXIF orientation (`ImageOps.exif_transpose`) and composites RGBA/palette-transparency images onto a white RGB background.

### Reliability, Conflict Handling & `Uncertain` Verdicts

`classify_probabilities()` maps probabilities into three labels (`AI-Generated`, `Human-Created`, `Uncertain`):

1. **Informativeness Check (`check_image_informativeness`)**
   - Images or frames smaller than `MIN_IMAGE_SIDE_PX` (`96 px`) or with near-uniform luminance (`MIN_LUMA_STD < 6.0`, e.g., black fade frames or solid cards) are marked `is_informative=False` and classified as **`Uncertain`**.
2. **Dual-Model Conflict Check**
   - In `ENGINE_ENSEMBLE` mode, if `Smaug` and `ViT` predict opposite sides (`>= 0.5` vs `< 0.5`) with `|smaug_prob - vit_prob| >= 0.45` and `Smaug` is not decisively confident (`0.15 < smaug_prob < 0.85`), the verdict becomes **`Uncertain`** (`"Conflicting predictions between detection models."`).
   - `conflict_detected=True` is also recorded in `DetectionResult` for visibility in **Advanced Model Details**.
3. **Decision Thresholds**
   - **`AI-Generated`:** `ai_prob >= 0.65` (`AI_DECISION_THRESHOLD`)
   - **`Human-Created`:** `ai_prob <= 0.35` (`HUMAN_DECISION_THRESHOLD`)
   - **`Uncertain`:** `0.35 < ai_prob < 0.65` (borderline confidence)

### Guaranteed 100% Paired Percentages

`paired_percentages(ai_prob)` calculates:
- `ai_pct = round(clamped * 100.0, 1)`
- `human_pct = round(100.0 - ai_pct, 1)`

This guarantees `AI-Generated % + Human-Created % == 100.0%` across every image bar, video overall bar, frame card, and data table row.

---

## 4. Video Processing Pipeline (`verisight/video_processor.py`)

1. **Stream Decoding & Metadata (`extract_video_frames`)**
   - Writes uploaded bytes to a temporary file (always deleted in `finally:`) and opens it via `cv2.VideoCapture`.
   - Extracts `width`, `height`, `fps`, `total_frames`, `duration_seconds`, and `codec`.
   - Samples `num_frames` (default `10`, adjustable `6`–`20`) uniformly between `4%` and `96%` of total frames (`_compute_sample_indices`) to skip edge black intro/outro fades, with a sequential-read fallback if seeking fails.
2. **Frame-Wise Inference (`analyze_video`)**
   - Evaluates extracted frames in batches of `4` using `smaug_crops=3` (preventing single-crop false AI spikes on compressed widescreen or portrait videos).
   - Creates aspect-preserving thumbnails (`max_width=420`) for UI rendering.
3. **Outlier-Resistant Aggregation & Overall Verdict (`_trimmed_mean`, `_classify_video`)**
   - Uninformative frames (`not result.is_informative`) remain visible in **Frame-wise Results** as `Uncertain`, but are excluded from overall video score aggregation.
   - `_trimmed_mean()` drops extreme min/max outlier frames when `>= 5` informative frames exist.
   - `_classify_video()` outputs:
     - **`Uncertain`** if fewer than `2` informative frames exist, if dual-model averages conflict, if frame scores show high variance across opposing classes (`std_ai >= 0.25` with both AI and Human frames), or if the majority of frames are borderline/uncertain.
     - **`AI-Generated`** when `overall_ai >= 0.65` and at least `50%` of informative frames are flagged AI.
     - **`Human-Created`** when `overall_ai <= 0.35` and fewer than `30%` of informative frames are flagged AI.

---

## 5. User Interface Flow (`app.py`, `styles.py`, `ui/`)

- **No Sidebar:** The Streamlit sidebar is collapsed and hidden via CSS (`verisight/styles.py`) for an uncluttered layout.
- **Welcome Page (`_render_welcome_page` in `app.py`):**
  - Displays two side-by-side cards: **Image Detection** and **Video Detection**, each with its own upload widget.
  - Includes a collapsed **Advanced Model Settings** expander below for choosing the detection engine or sampled frame count.
- **Analysis Workspace (`image_view.py`, `video_view.py`):**
  - **Left Column:** Media preview (`st.image` or `st.video`) and primary **Analyse** button.
  - **Right Column:** Verdict banner (`AI-Generated`, `Human-Created`, or `Uncertain`), two horizontal percentage bars (`100.0%` total), and a collapsed **Advanced Model Details** expander (engine, compute device, inference latency, per-model breakdown, conflict flag, and for videos: stream metadata, stats, and full frame table).
  - **Frame-wise Results (Video):** 4-column thumbnail grid showing each frame's number, timestamp (`MM:SS.ms`), verdict badge, and AI/Human percentages.
- **Session Caching:** Analysis results are cached in `st.session_state["image_results"]` and `st.session_state["video_results"]` keyed by SHA-256 hash + engine (+ frame count for videos), while `@st.cache_resource` keeps loaded models warm in memory.

---

## 6. Setup & Usage

### Prerequisites & Installation

```bash
cd /Users/keerthana/Desktop/verisight
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Streamlit App

```bash
/Users/keerthana/Desktop/verisight/.venv/bin/streamlit run /Users/keerthana/Desktop/verisight/app.py
```

### Programmatic Usage Example

```python
from PIL import Image
from verisight.detector import ENGINE_SMAUG, VeriSightDetector
from verisight.video_processor import analyze_video

detector = VeriSightDetector()

# Image detection
img = Image.open("sample.jpg")
img_result = detector.predict_image(img, engine=ENGINE_SMAUG)
print(img_result.label, img_result.ai_probability, img_result.human_probability)

# Video detection
with open("sample.mp4", "rb") as f:
    vid_result = analyze_video(f.read(), "sample.mp4", detector, engine=ENGINE_SMAUG, num_frames=10)
print(vid_result.overall_label, vid_result.overall_ai_probability)
```

---

## 7. Known Limitations

- Heavily edited real photos (e.g., partial AI inpainting) or brand-new unseen generative models may score near the borderline and return `Uncertain` or misclassify.
- Videos shorter than 2 informative frames (or entirely solid-color/fade clips) return `Uncertain` rather than guessing.
- Detection probabilities are forensic indicators, not definitive proof of origin.
