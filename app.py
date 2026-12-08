import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image
from pathlib import Path
import base64, csv, io, time, uuid, zipfile
from timm.data import resolve_model_data_config, create_transform

st.set_page_config(page_title="Drone Vision AI – EuroSAT", page_icon="🛰️", layout="wide")
BASE_DIR = Path(__file__).parent
MODEL_ID = "hf-hub:cm93/resnet50-eurosat"
# Reihenfolge laut id2label des EuroSAT-Modells
LABELS = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
IMAGE_DIR = BASE_DIR / "saved_images"
FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES = FEEDBACK_DIR / "images"
for folder in (IMAGE_DIR, FEEDBACK_IMAGES):
    folder.mkdir(parents=True, exist_ok=True)
FEEDBACK_CSV = FEEDBACK_DIR / "feedback.csv"
FEEDBACK_FIELDS = ["id", "timestamp", "image_file", "predicted", "correct", "confidence", "hash", "source"]
CAMO_PATH = BASE_DIR / "flecktarn.jpg"
BANNER_PATH = BASE_DIR / "drone_banner.png"

@st.cache_resource(show_spinner="EuroSAT ResNet-50 wird von Hugging Face geladen …")
def load_model():
    model = timm.create_model(MODEL_ID, pretrained=True)
    model.eval()
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    return model, transform

def predict(image, model, transform):
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    return probabilities.cpu().numpy().astype(np.float32)

def image_hash(image, size=8):
    small = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    return np.packbits((pixels[:, 1:] > pixels[:, :-1]).flatten()).tobytes().hex()

def load_feedback():
    if not FEEDBACK_CSV.exists():
        return []
    with open(FEEDBACK_CSV, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if (FEEDBACK_IMAGES / r.get("image_file", "")).is_file()]

def save_feedback(image, predicted, correct, confidence, source):
    fid = uuid.uuid4().hex[:12]
    filename = f"fb_{fid}.jpg"
    image.convert("RGB").save(FEEDBACK_IMAGES / filename, quality=92)
    new_file = not FEEDBACK_CSV.exists()
    with open(FEEDBACK_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FEEDBACK_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({"id": fid, "timestamp": str(int(time.time())), "image_file": filename,
                         "predicted": predicted, "correct": correct, "confidence": f"{confidence:.2f}",
                         "hash": image_hash(image), "source": source})

def clear_score_cache():
    for key in list(st.session_state.keys()):
        if key.endswith("_scores"):
            st.session_state.pop(key, None)

# Flecktarn-Hintergrund und ursprüngliches Farbschema
if CAMO_PATH.exists():
    encoded = base64.b64encode(CAMO_PATH.read_bytes()).decode("utf-8")
    background = f'''background-image:linear-gradient(rgba(12,17,11,.78),rgba(12,17,11,.78)),url("data:image/jpeg;base64,{encoded}");background-size:cover;background-position:center;background-attachment:fixed;'''
else:
    background = "background-color:#252c22;"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');
:root{{--olive:#89965d;--olive-bright:#bdc98b;--panel:rgba(25,31,23,.96);--text:#eef0e7;--muted:#a8ad9e;--line:#46503b;}}
.stApp{{{background}color:var(--text);font-family:'Inter',sans-serif;}}
.block-container{{max-width:1180px;padding-top:1.5rem;padding-bottom:3rem;}}
h1,h2,h3{{font-family:'Barlow Condensed',sans-serif!important;letter-spacing:.7px;}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:21px;margin-bottom:16px;box-shadow:0 8px 25px rgba(0,0,0,.25);}}
.panel-title{{font-size:21px;font-weight:700;margin-bottom:12px;color:#f0f2e8;}}
.metric-label{{font-size:11px;color:var(--muted);letter-spacing:1.6px;font-weight:700;}}
.prediction{{font-family:'Barlow Condensed',sans-serif;font-size:36px;color:var(--olive-bright);margin-top:4px;}}
.badge-confirm,.badge-learned{{display:inline-block;background:#2b3a24;border:1px solid #6f8a4a;color:#cfe0a8;padding:3px 10px;border-radius:999px;font-size:10px;font-weight:700;letter-spacing:1.3px;margin-bottom:8px;}}
.small-note{{font-size:12px;color:var(--muted);}}
div[data-testid="stFileUploader"]{{background:#252c22;border:1px dashed #89965d;border-radius:13px;padding:14px;}}
.stButton>button{{background:#89965d;color:#11150f;border:0;border-radius:9px;font-weight:700;}}
.stButton>button:hover{{background:#b1bd82;color:#10140e;}}
.stProgress>div>div>div>div{{background-color:#a3ad73;}}
div[data-testid="stImage"] img{{border-radius:10px;}}
hr{{border-color:#41483a;}} footer{{visibility:hidden;}}
</style>
""", unsafe_allow_html=True)

if BANNER_PATH.exists():

