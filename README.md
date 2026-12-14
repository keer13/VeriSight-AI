# VeriSight AI


**AI-Powered Image and Video Detection Platform**

VeriSight AI is a Python-based application that analyses images and videos to identify potential AI-generated content using deep-learning models.

Deployed link - https://keer13-verisight-ai-app-xxqe1o.streamlit.app 

### Features
- Image upload and AI detection.
- Video upload and frame-by-frame analysis.
- AI-generated and human-created probability scores.
- Smaug, ViT and Double Cross-Check modes.
- Interactive detection dashboard.

### Tech Stack
Python | Streamlit | PyTorch | Hugging Face | OpenCV | Pillow | Plotly

### Run Locally

```bash
git clone https://github.com/keer13/VeriSight-AI.git
cd VeriSight-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Note
Detection results are estimates, not definitive proof of image or video authenticity.

**Developed by Keerthana G.**
