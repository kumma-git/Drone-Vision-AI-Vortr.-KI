
import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path
import base64
import csv
import io
import time
import uuid
import zipfile
import html

from timm.data import resolve_model_data_config, create_transform


# ==========================================
# DRONE VISION AI
# ==========================================

APP_VERSION = "2.0"
MODEL_ID = "hf-hub:cm93/resnet50-eurosat"

LABELS = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

st.set_page_config(
    page_title="Drone Vision AI",
    page_icon="🛰️",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

CAMO_PATH = BASE_DIR / "flecktarn.jpg"
BANNER_PATH = BASE_DIR / "drone_banner.png"

FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES = FEEDBACK_DIR / "images"

FEEDBACK_IMAGES.mkdir(parents=True, exist_ok=True)

FEEDBACK_CSV = FEEDBACK_DIR / "feedback.csv"

FEEDBACK_FIELDS = [
    "id", "timestamp", "image_file",
    "predicted", "correct", "confidence",
    "hash", "source"
]

ACCENTS = {
    "Oliv": ("#89965d", "#bdc98b"),
    "Bernstein": ("#c9963f", "#e8c46a"),
    "Eisblau": ("#5f8fa8", "#9cc6dc"),
    "Signalrot": ("#a85f52", "#d99b8c")
}


# ==========================================
# MODELL
# ==========================================

@st.cache_resource(show_spinner="EuroSAT ResNet-50 wird geladen ...")
def load_model():

    model = timm.create_model(
        MODEL_ID,
        pretrained=True
    )

    model.eval()

    transform = create_transform(
        **resolve_model_data_config(model),
        is_training=False
    )

    return model, transform


def predict(image, model, transform):

    tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0)

    with torch.inference_mode():

        probabilities = torch.softmax(
            model(tensor),
            dim=1
        )[0]

    return probabilities.cpu().numpy().astype(np.float32)


# ==========================================
# HILFSFUNKTIONEN
# ==========================================

def image_hash(image, size=8):

    small = image.convert("L").resize(
        (size + 1, size),
        Image.Resampling.LANCZOS
    )

    pixels = np.asarray(small, dtype=np.int16)

    return np.packbits(
        (pixels[:, 1:] > pixels[:, :-1]).flatten()
    ).tobytes().hex()


def image_to_uri(image):

    buffer = io.BytesIO()

    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=88
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


def load_feedback():

    if not FEEDBACK_CSV.exists():
        return []

    with open(
        FEEDBACK_CSV,
        encoding="utf-8",
        newline=""
    ) as file:

        return [
            row for row in csv.DictReader(file)
            if (FEEDBACK_IMAGES / row.get("image_file", "")).is_file()
        ]


def save_feedback(image, predicted, correct, confidence, source):

    digest = image_hash(image)

    rows = load_feedback()

    # Vorhandenes Feedback aktualisieren
    for row in rows:

        if row.get("hash") == digest:

            row["predicted"] = predicted
            row["correct"] = correct
            row["confidence"] = f"{confidence:.2f}"
            row["timestamp"] = str(int(time.time()))
            row["source"] = source

            with open(
                FEEDBACK_CSV,
                "w",
                encoding="utf-8",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=FEEDBACK_FIELDS
                )

                writer.writeheader()
                writer.writerows(rows)

            return

    # Neues Feedback speichern
    fid = uuid.uuid4().hex[:12]
    filename = f"fb_{fid}.jpg"

    image.convert("RGB").save(
        FEEDBACK_IMAGES / filename,
        quality=92
    )

    new_file = not FEEDBACK_CSV.exists()

    with open(
        FEEDBACK_CSV,
        "a",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FEEDBACK_FIELDS
        )

        if new_file:
            writer.writeheader()

        writer.writerow({
            "id": fid,
            "timestamp": str(int(time.time())),
            "image_file": filename,
            "predicted": predicted,
            "correct": correct,
            "confidence": f"{confidence:.2f}",
            "hash": digest,
            "source": source
        })


def clear_score_cache():

    for key in list(st.session_state.keys()):

        if key.endswith("_scores"):
            st.session_state.pop(key, None)


def build_zip(rows):

    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        csv_buffer = io.StringIO()

        writer = csv.DictWriter(
            csv_buffer,
            fieldnames=FEEDBACK_FIELDS
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                field: row.get(field, "")
                for field in FEEDBACK_FIELDS
            })

        archive.writestr(
            "feedback.csv",
            csv_buffer.getvalue()
        )

        for row in rows:

            path = FEEDBACK_IMAGES / row["image_file"]

            if path.is_file():

                archive.write(
                    path,
                    f"images/{row['image_file']}"
                )

    return buffer.getvalue()


def confidence_color(value):

    if value >= 70:
        return "#a9d472"

    if value >= 40:
        return "#f0b954"

    return "#f08a70"


def confidence_class(value):

    if value >= 70:
        return "conf-high"

    if value >= 40:
        return "conf-mid"

    return "conf-low"


# ==========================================
# FLECKTARN HINTERGRUND
# ==========================================

if CAMO_PATH.exists():

    image_data = base64.b64encode(
        CAMO_PATH.read_bytes()
    ).decode("utf-8")

    background_css = f"""
        background-image:
            linear-gradient(
                rgba(10, 14, 9, 0.88),
                rgba(10, 14, 9, 0.88)
            ),
            url("data:image/jpeg;base64,{image_data}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    """

else:

    background_css = "background-color: #1e241c;"


# ==========================================
# DESIGN
# ==========================================

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --olive: #89965d;
    --olive-bright: #bdc98b;
    --panel: rgba(20, 25, 18, 0.97);
    --text: #f4f6ec;
    --muted: #cbd1bd;
    --line: #5c6849;
}}

.stApp {{
    {background_css}
    color: var(--text);
    font-family: 'Inter', sans-serif;
}}

.block-container {{
    max-width: 1180px;
    padding-top: 1rem;
    padding-bottom: 3rem;
}}

h1, h2, h3 {{
    font-family: 'Barlow Condensed', sans-serif !important;
    letter-spacing: 0.7px;
}}

.hud {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: rgba(12, 16, 10, 0.96);
    border: 1px solid var(--line);
    border-left: 4px solid var(--olive);
    border-radius: 12px;
    padding: 11px 16px;
    margin-bottom: 12px;
}}

.hud-left {{
    display: flex;
    align-items: center;
    gap: 10px;
}}

.hud-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--olive-bright);
    animation: pulse 2.2s infinite;
}}

@keyframes pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(189, 201, 139, .6); }}
    70% {{ box-shadow: 0 0 0 9px rgba(189, 201, 139, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(189, 201, 139, 0); }}
}}

.hud-title {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: 2.2px;
    color: white;
}}

.hud-sub {{
    font-size: 10px;
    letter-spacing: 2px;
    color: #c4cab6;
    font-weight: 600;
}}

.hud-right {{
    display: flex;
    gap: 14px;
    font-size: 10px;
    letter-spacing: 1.5px;
    color: #d2d8c4;
    font-weight: 600;
}}

.banner-strip {{
    width: 100%;
    height: 118px;
    object-fit: cover;
    border-radius: 12px;
    border: 1px solid var(--line);
    margin-bottom: 14px;
}}

.panel {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 21px;
    margin-bottom: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,.35);
}}

.panel-title {{
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 12px;
    color: white;
}}

.metric-label {{
    font-size: 11px;
    color: #d5dbc7;
    letter-spacing: 1.6px;
    font-weight: 700;
}}

.prediction {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 38px;
    font-weight: 700;
    color: #e9f3d0;
    margin-top: 4px;
    text-shadow: 0 2px 6px rgba(0,0,0,.55);
}}

.prediction.conf-high {{ color: #d6f4a4; }}
.prediction.conf-mid {{ color: #ffd479; }}
.prediction.conf-low {{ color: #ff9d84; }}

.small-note {{
    font-size: 12.5px;
    color: #d3d8c6;
    font-weight: 500;
    line-height: 1.5;
}}

.badge-confirm, .badge-learned, .badge-low {{
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 8px;
}}

.badge-confirm {{
    background: #24301d;
    border: 1px solid #8fae66;
    color: #dff0c0;
}}

.badge-learned {{
    background: #2f3d1f;
    border: 1px solid #a8c47a;
    color: #e2f2c6;
}}

.badge-low {{
    background: #4a2419;
    border: 1px solid #e07a63;
    color: #ffdcd2;
}}

.frame {{
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--line);
    background: #0f130c;
    margin-bottom: 10px;
}}

.frame img {{
    display: block;
    width: 100%;
}}

.corner {{
    position: absolute;
    width: 20px;
    height: 20px;
    border: 2px solid #d3e0ab;
}}

.corner.tl {{
    top: 10px;
    left: 10px;
    border-right: 0;
    border-bottom: 0;
}}

.corner.tr {{
    top: 10px;
    right: 10px;
    border-left: 0;
    border-bottom: 0;
}}

.corner.bl {{
    bottom: 10px;
    left: 10px;
    border-right: 0;
    border-top: 0;
}}

.corner.br {{
    bottom: 10px;
    right: 10px;
    border-left: 0;
    border-top: 0;
}}

.crosshair {{
    position: absolute;
    top: 50%;
    left: 50%;
    width: 26px;
    height: 26px;
    margin: -13px 0 0 -13px;
    border: 1px solid rgba(255,255,255,.7);
    border-radius: 50%;
}}

.crosshair::before,
.crosshair::after {{
    content: "";
    position: absolute;
    background: rgba(255,255,255,.7);
}}

.crosshair::before {{
    left: 50%;
    top: -7px;
    width: 1px;
    height: 5px;
}}

.crosshair::after {{
    left: 50%;
    bottom: -7px;
    width: 1px;
    height: 5px;
}}

.chip {{
    position: absolute;
    left: 12px;
    bottom: 12px;
    background: rgba(6,9,5,.95);
    border: 1.5px solid #cfe0a6;
    color: #f6fbe8;
    font-size: 12px;
    font-weight: 700;
    padding: 5px 11px;
    border-radius: 6px;
}}

.bar-row {{
    margin-bottom: 11px;
}}

.bar-head {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 13px;
    font-weight: 600;
    color: #eef2e3;
    margin-bottom: 4px;
}}

.bar-value {{
    font-weight: 700;
    color: white;
}}

.bar-track {{
    height: 9px;
    background: #151b12;
    border: 1px solid #3d4632;
    border-radius: 5px;
    overflow: hidden;
}}

.bar-fill {{
    height: 100%;
    border-radius: 4px;
}}

.zone-panel {{
    background: rgba(52, 45, 24, 0.97);
    border: 1px solid #8a7740;
    border-left: 4px solid #e5c46a;
    border-radius: 16px;
    padding: 21px;
    margin-bottom: 16px;
}}

div[data-testid="stFileUploader"] {{
    background: #1c2219;
    border: 1px dashed #a8bd7c;
    border-radius: 13px;
    padding: 14px;
}}

.stButton > button {{
    background: var(--olive);
    color: #0b0f08;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
}}

.stButton > button:hover {{
    background: var(--olive-bright);
    color: #0b0f08;
}}

div[data-testid="stDownloadButton"] > button {{
    background: var(--olive);
    color: #0b0f08;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
    width: 100%;
}}

div[data-testid="stImage"] img {{
    border-radius: 10px;
}}

hr {{
    border-color: #4d573f;
}}

footer {{
    visibility: hidden;
}}

section[data-testid="stSidebar"] {{
    background: rgba(12, 16, 10, 0.98);
    border-right: 1px solid var(--line);
}}

section[data-testid="stSidebar"] * {{
    color: #e8ecdf;
}}

@media (max-width: 700px) {{

    div[data-testid="stHorizontalBlock"] {{
        flex-direction: column;
        gap: 0.6rem;
    }}

    .block-container {{
        padding-left: 0.7rem;
        padding-right: 0.7rem;
    }}

    .hud {{
        flex-direction: column;
        align-items: flex-start;
        gap: 6px;
    }}

    .banner-strip {{
        height: 78px;
    }}

    .prediction {{
        font-size: 32px;
    }}
}}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SEITENLEISTE
# ==========================================

with st.sidebar:

    st.markdown("### EINSTELLUNGEN")

    accent_name = st.radio(
        "Akzentfarbe",
        list(ACCENTS.keys()),
        index=0
    )

    st.divider()

    st.caption("DRONE VISION AI")

    st.caption(f"Version {APP_VERSION}")

    st.caption("Modell: EuroSAT ResNet-50")

accent_main, accent_bright = ACCENTS[accent_name]

st.markdown(f"""
<style>
:root {{
    --olive: {accent_main};
    --olive-bright: {accent_bright};
}}
</style>
""", unsafe_allow_html=True)


# ==========================================
# KOPFZEILE
# ==========================================

st.markdown(f"""
<div class="hud">
    <div class="hud-left">
        <span class="hud-dot"></span>
        <div>
            <div class="hud-title">DRONE VISION AI</div>
            <div class="hud-sub">IMAGE CLASSIFICATION SYSTEM</div>
        </div>
    </div>

    <div class="hud-right">
        <span>EUROSAT RESNET-50</span>
        <span>{time.strftime("%d.%m.%Y %H:%M")}</span>
    </div>
</div>
""", unsafe_allow_html=True)

if BANNER_PATH.exists():

    banner_data = base64.b64encode(
        BANNER_PATH.read_bytes()
    ).decode("utf-8")

    st.markdown(
        f'<img class="banner-strip" '
        f'src="data:image/png;base64,{banner_data}">',
        unsafe_allow_html=True
    )


# ==========================================
# MODELL LADEN
# ==========================================

model, transform = load_model()

feedback_rows = load_feedback()

known_feedback = {
    row["hash"]: row
    for row in feedback_rows
    if row.get("hash")
}


# ==========================================
# HAUPTBEREICH
# ==========================================

st.markdown("""
<div class="panel">
    <div class="metric-label">EUROPA-SAT · SENTINEL-2 · 10 KLASSEN</div>
    <h1>LANDSCAPE ANALYSIS</h1>
    <p class="small-note">
        Analysiere Satelliten- und Drohnenaufnahmen.
        Prüfe die KI-Vorhersagen und verbessere die
        Feedback-Datenbank durch deine Korrekturen.
    </p>
</div>
""", unsafe_allow_html=True)


left, right = st.columns([1.5, 1], gap="large")


# ==========================================
# BILDEINGABE UND ANALYSE
# ==========================================

with left:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">01 / BILDEINGABE</div>
    </div>
    """, unsafe_allow_html=True)

    uploads = st.file_uploader(
        "Bilder auswählen",
        type=["jpg", "jpeg", "png", "webp", "tif", "tiff"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    st.markdown(
        '<p class="small-note">Unterstützte Formate: '
        'JPG · PNG · WEBP · TIF</p>',
        unsafe_allow_html=True
    )

    if not uploads:

        st.info("Wähle ein oder mehrere Bilder aus.")

    for uploaded in uploads or []:

        try:

            image = Image.open(
                io.BytesIO(uploaded.getvalue())
            )

            image = ImageOps.exif_transpose(image).convert("RGB")

        except Exception as error:

            st.warning(
                f"{uploaded.name}: Bild konnte nicht gelesen werden."
            )

            continue

        digest = image_hash(image)
        score_key = f"{digest}_scores"

        if score_key not in st.session_state:

            st.session_state[score_key] = predict(
                image,
                model,
                transform
            )

        probabilities = np.asarray(
            st.session_state[score_key],
            dtype=np.float32
        )

        top_index = int(np.argmax(probabilities))
        top_label = LABELS[top_index]
        top_confidence = float(probabilities[top_index]) * 100

        existing = known_feedback.get(digest)

        st.divider()

        image_col, data_col = st.columns(
            [1, 1],
            gap="medium"
        )

        with image_col:

            image_uri = image_to_uri(image)

            chip = (
                f'<div class="chip">{html.escape(top_label)} · '
                f'{top_confidence:.0f}%</div>'
            )

            st.markdown(f"""
            <div class="frame">
                <img src="{image_uri}">
                <div class="corner tl"></div>
                <div class="corner tr"></div>
                <div class="corner bl"></div>
                <div class="corner br"></div>
                <div class="crosshair"></div>
                {chip}
            </div>
            """, unsafe_allow_html=True)

            st.markdown(
                f'<p class="small-note">{html.escape(uploaded.name)}</p>',
                unsafe_allow_html=True
            )

        with data_col:

            if existing:

                if existing["correct"] == existing["predicted"]:

                    st.markdown(
                        '<span class="badge-confirm">BESTÄTIGT</span>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        f'<span class="badge-learned">'
                        f'KORRIGIERT → {html.escape(existing["correct"])}'
                        f'</span>',
                        unsafe_allow_html=True
                    )

            st.markdown(
                '<div class="metric-label">VORHERSAGE</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="prediction">{html.escape(top_label)}</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="metric-label">'
                f'KONFIDENZ {top_confidence:.1f} %</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="metric-label" style="margin-top:15px;">'
                'TOP 3 ERGEBNISSE</div>',
                unsafe_allow_html=True
            )

            for index in np.argsort(probabilities)[::-1][:3]:

                label = LABELS[int(index)]
                percentage = float(probabilities[int(index)]) * 100

                st.markdown(f"""
                <div class="bar-row">
                    <div class="bar-head">
                        <span>{html.escape(label)}</span>
                        <span class="bar-value">{percentage:.1f}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill"
                             style="width:{percentage:.2f}%;
                             background:{confidence_color(percentage)}">
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.divider()

            st.markdown("**War diese Vorhersage richtig?**")

            choice = st.selectbox(
                "Richtige Kategorie",
                LABELS,
                index=top_index,
                key=f"choice_{digest}"
            )

            confirm_col, fix_col = st.columns(2)

            if confirm_col.button(
                "✓ Richtig",
                key=f"confirm_{digest}",
                use_container_width=True
            ):

                save_feedback(
                    image,
                    top_label,
                    top_label,
                    top_confidence,
                    uploaded.name
                )

                st.toast("Bestätigung gespeichert!")
                st.rerun()

            if fix_col.button(
                "✎ Falsch",
                key=f"fix_{digest}",
                use_container_width=True
            ):

                save_feedback(
                    image,
                    top_label,
                    choice,
                    top_confidence,
                    uploaded.name
                )

                st.toast("Korrektur gespeichert!")
                st.rerun()


# ==========================================
# FEEDBACK-ARCHIV
# ==========================================

with right:

    feedback_rows = load_feedback()

    total = len(feedback_rows)

    confirmed = sum(
        1 for row in feedback_rows
        if row["correct"] == row["predicted"]
    )

    corrected = total - confirmed

    mean_confidence = (
        np.mean([
            float(row["confidence"])
            for row in feedback_rows
            if row.get("confidence")
        ])
        if total else 0
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">02 / FEEDBACK-ARCHIV</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="metric-label">GESPEICHERTE EINTRÄGE</div>'
        f'<div class="prediction">{total}</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div class="small-note">
        Bestätigt: {confirmed}<br>
        Korrigiert: {corrected}<br>
        Durchschnittliche Konfidenz: {mean_confidence:.1f}%
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    if total:

        counts = {
            label: 0
            for label in LABELS
        }

        for row in feedback_rows:

            if row["correct"] in counts:
                counts[row["correct"]] += 1

        st.markdown(
            '<div class="metric-label">KLASSENVERTEILUNG</div>',
            unsafe_allow_html=True
        )

        for label, count in sorted(
            counts.items(),
            key=lambda item: item[1],
            reverse=True
        ):

            if count:

                st.markdown(
                    f'<p class="small-note">'
                    f'{label}: <b>{count}</b></p>',
                    unsafe_allow_html=True
                )

        st.divider()

        st.download_button(
            "📦 ARCHIV ALS ZIP EXPORTIEREN",
            data=build_zip(feedback_rows),
            file_name=f"feedback_{int(time.time())}.zip",
            mime="application/zip",
            use_container_width=True
        )

        st.markdown(
            '<div class="metric-label" style="margin-top:18px;">'
            'LETZTE EINTRÄGE</div>',
            unsafe_allow_html=True
        )

        for row in sorted(
            feedback_rows,
            key=lambda r: int(r["timestamp"]),
            reverse=True
        )[:6]:

            thumb_col, text_col = st.columns([1, 2])

            with thumb_col:

                try:

                    st.image(
                        str(FEEDBACK_IMAGES / row["image_file"]),
                        use_container_width=True
                    )

                except Exception:
                    st.caption("Bild nicht verfügbar")

            with text_col:

                stamp = time.strftime(
                    "%d.%m. %H:%M",
                    time.localtime(int(row["timestamp"]))
                )

                st.markdown(f"""
                <div class="small-note">
                    {stamp}<br>
                    {html.escape(row["predicted"])}
                    →
                    <b>{html.escape(row["correct"])}</b>
                </div>
                """, unsafe_allow_html=True)

    else:

        st.info("Noch keine Feedback-Einträge vorhanden.")


# ==========================================
# SYSTEMINFORMATIONEN
# ==========================================

st.divider()

st.markdown("""
<div class="zone-panel">
    <div class="panel-title">03 / SYSTEMINFORMATIONEN</div>
    <p class="small-note">
        MODELL: RESNET-50<br>
        DATENSATZ: EURO-SAT<br>
        KLASSEN: 10<br>
        FRAMEWORK: PYTORCH / TIMM<br>
        MODELLQUELLE: HUGGING FACE
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="small-note" style="text-align:center;">'
    'DRONE VISION AI · IMAGE CLASSIFICATION SYSTEM · '
    f'VERSION {APP_VERSION}</p>',
    unsafe_allow_html=True
)
