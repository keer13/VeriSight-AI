# VeriSight AI

**VeriSight AI** is a clean Python & Streamlit application for detecting AI-generated vs. human-created images and videos.

## Features

- **Welcome Hub:** Two side-by-side cards for **Image Detection** (`JPG`, `PNG`, `JPEG`, `WEBP`) and **Video Detection** (`MP4`, `MOV`, `AVI`), with no sidebar clutter.
- **Split Analysis View:** Media preview + **Analyse** button on the left; verdict (**AI-Generated**, **Human-Created**, or **Uncertain**) and two horizontal percentage bars (always totaling 100%) on the right.
- **Frame-wise Video Detection:** Extracts frames across the video, evaluates each with 3-crop native-resolution inference, filters low-detail fades, uses outlier-resistant aggregation, and displays frame-wise + overall results.
- **Advanced Model Details:** Existing detection engines (`Smaug AI Detector`, `Dual-Model Cross-Check (Smaug + ViT)`, and `ViT AI Detector`) and per-model breakdowns remain accessible separately under **Advanced Model Details** / **Advanced Model Settings**.

## Run

```bash
/Users/keerthana/Desktop/verisight/.venv/bin/streamlit run /Users/keerthana/Desktop/verisight/app.py
```
