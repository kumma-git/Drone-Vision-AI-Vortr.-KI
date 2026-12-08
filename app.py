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

def build_zip(rows):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=FEEDBACK_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FEEDBACK_FIELDS})
        archive.writestr("feedback.csv", csv_buffer.getvalue())
        for row in rows:
            path = FEEDBACK_IMAGES / row["image_file"]
            if path.is_file():
                archive.write(path, f"images/{row['image_file']}")
    return buffer.getvalue()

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
    st.image(str(BANNER_PATH), use_container_width=True)
else:
    st.markdown(
        '<div class="panel"><div class="metric-label">EUROPA-SAT · SENTINEL-2</div>'
        '<div class="panel-title">Drone Vision AI</div>'
        '<div class="small-note">Banner nicht gefunden – lege <code>drone_banner.png</code> neben <code>app.py</code> ab.</div></div>',
        unsafe_allow_html=True,
    )

model, transform = load_model()
feedback_rows = load_feedback()
known_feedback = {r["hash"]: r for r in feedback_rows if r.get("hash")}

st.markdown(
    '<div class="panel">'
    '<div class="metric-label">EUROPA-SAT · 10 KLASSEN · RESNET-50</div>'
    '<h1 style="margin:6px 0 4px 0;">Drone Vision AI</h1>'
    '<div class="small-note">Lade Drohnen- oder Satellitenaufnahmen, prüfe die Vorhersage und bestätige oder korrigiere sie. '
    'Jede Rückmeldung landet im Feedback-Archiv und kann als ZIP exportiert werden.</div>'
    '</div>',
    unsafe_allow_html=True,
)

left, right = st.columns([2, 1], gap="large")

with left:
    st.markdown('<div class="panel-title">Aufnahmen</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Bilder auswählen (JPG, PNG, WEBP, TIF)",
        type=["jpg", "jpeg", "png", "webp", "tif", "tiff"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if not uploads:
        st.markdown('<div class="small-note">Noch keine Datei geladen.</div>', unsafe_allow_html=True)

    for uploaded in uploads or []:
        try:
            image = Image.open(uploaded)
            image.load()
        except Exception as error:
            st.warning(f"{uploaded.name}: Bild konnte nicht gelesen werden ({error}).")
            continue

        digest = image_hash(image)
        score_key = f"{digest}_scores"
        if score_key not in st.session_state:
            st.session_state[score_key] = predict(image, model, transform)
        probabilities = st.session_state[score_key]

        top_index = int(np.argmax(probabilities))
        top_label = LABELS[top_index]
        top_confidence = float(probabilities[top_index])

        st.divider()
        image_col, data_col = st.columns([1, 1], gap="medium")
        with image_col:
            st.image(image, use_container_width=True)
            st.markdown(f'<div class="small-note">{uploaded.name}</div>', unsafe_allow_html=True)
        with data_col:
            existing = known_feedback.get(digest)
            if existing:
                if existing["correct"] == existing["predicted"]:
                    st.markdown('<span class="badge-confirm">BESTÄTIGT</span>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="badge-learned">KORRIGIERT → {existing["correct"]}</span>', unsafe_allow_html=True)
            st.markdown('<div class="metric-label">VORHERSAGE</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prediction">{top_label}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-label">KONFIDENZ {top_confidence * 100:.1f} %</div>', unsafe_allow_html=True)

            st.markdown('<div class="metric-label" style="margin-top:12px;">TOP 3</div>', unsafe_allow_html=True)
            for index in np.argsort(probabilities)[::-1][:3]:
                st.markdown(
                    f'<div class="small-note">{LABELS[int(index)]} · {float(probabilities[int(index)]) * 100:.1f} %</div>',
                    unsafe_allow_html=True,
                )
                st.progress(float(probabilities[int(index)]))

            choice = st.selectbox(
                "Label für Feedback", LABELS, index=top_index, key=f"choice_{digest}"
            )
            confirm_col, fix_col = st.columns(2)
            if confirm_col.button("Bestätigen", key=f"confirm_{digest}"):
                save_feedback(image, top_label, top_label, top_confidence, uploaded.name)
                clear_score_cache()
                st.rerun()
            if fix_col.button("Korrektur speichern", key=f"fix_{digest}"):
                save_feedback(image, top_label, choice, top_confidence, uploaded.name)
                clear_score_cache()
                st.rerun()

with right:
    total = len(feedback_rows)
    confirmed = sum(1 for row in feedback_rows if row["correct"] == row["predicted"])
    corrected = total - confirmed
    mean_confidence = (
        np.mean([float(row["confidence"]) for row in feedback_rows if row.get("confidence")]) if total else 0.0
    )

    st.markdown('<div class="panel-title">Feedback-Archiv</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-label">EINTRÄGE</div><div class="prediction">{total}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="small-note">Bestätigt: {confirmed} · Korrigiert: {corrected}<br>'
        f'Ø Konfidenz: {mean_confidence * 100:.1f} %</div>',
        unsafe_allow_html=True,
    )

    if total:
        counts = {label: 0 for label in LABELS}
        for row in feedback_rows:
            if row["correct"] in counts:
                counts[row["correct"]] += 1
        st.markdown('<div class="metric-label" style="margin-top:14px;">VERTEILUNG (KORRIGIERT)</div>', unsafe_allow_html=True)
        for label, count in sorted(counts.items(), key=lambda item: item[1], reverse=True):
            if count:
                st.markdown(f'<div class="small-note">{label}: {count}</div>', unsafe_allow_html=True)

        st.download_button(
            "Archiv als ZIP",
            data=build_zip(feedback_rows),
            file_name=f"feedback_{int(time.time())}.zip",
            mime="application/zip",
            use_container_width=True,
        )

    if feedback_rows:
        st.markdown('<div class="metric-label" style="margin-top:16px;">LETZTE EINTRÄGE</div>', unsafe_allow_html=True)
        for row in sorted(feedback_rows, key=lambda r: int(r["timestamp"]), reverse=True)[:6]:
            thumb_col, text_col = st.columns([1, 2])
            with thumb_col:
                st.image(str(FEEDBACK_IMAGES / row["image_file"]), use_container_width=True)
            with text_col:
                stamp = time.strftime("%d.%m. %H:%M", time.localtime(int(row["timestamp"])))
                st.markdown(
                    f'<div class="small-note">{stamp}<br>{row["predicted"]} → <strong>{row["correct"]}</strong></div>',
                    unsafe_allow_html=True,
                )
    else:
        st.markdown('<div class="small-note">Noch kein Feedback gespeichert.</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="small-note" style="margin-top:16px;">Hinweis: Auf Streamlit Cloud ist das Dateisystem flüchtig – '
        'Archiv vor Redeploys als ZIP sichern.</div>',
        unsafe_allow_html=True,
    )
