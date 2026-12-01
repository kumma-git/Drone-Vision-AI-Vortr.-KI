import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageEnhance
from pathlib import Path
import base64
import csv
import io
import json
import random
import time
import uuid
import zipfile
import urllib.request

# ==========================================
# DRONE VISION AI – EuroSAT Edition
# ==========================================

st.set_page_config(
    page_title="Drone Vision AI – EuroSAT",
    page_icon="🛰️",
    layout="wide",
)

BASE_DIR = Path(__file__).parent

# --------------------------------------------------
# EuroSAT-Modell (ViT, 10 Klassen)
# --------------------------------------------------
EUROSAT_MODEL_URL = (
    "https://huggingface.co/aalonso-developer/"
    "vit-base-patch16-224-in21k-euroSat/resolve/main/tf_model.h5"
)
EUROSAT_MODEL_PATH = BASE_DIR / "eurosat_model.h5"
EUROSAT_LABELS_PATH = BASE_DIR / "eurosat_labels.txt"

EUROSAT_LABELS = [
    "River",
    "Highway",
    "Industrial",
    "Forest",
    "HerbaceousVegetation",
    "SeaLake",
    "Residential",
    "Pasture",
    "AnnualCrop",
    "PermanentCrop",
]

# --------------------------------------------------
# Altes Modell (optional, als Fallback)
# --------------------------------------------------
LEGACY_MODEL_PATH = BASE_DIR / "keras_model.h5"
LEGACY_LABELS_PATH = BASE_DIR / "labels.txt"

# --------------------------------------------------
# Gelerntes Modell (Nachtraining)
# --------------------------------------------------
MODEL_LEARNED_PATH = BASE_DIR / "keras_model_learned.h5"
EXTRA_LABELS_PATH = BASE_DIR / "labels_extra.txt"

CAMO_PATH = BASE_DIR / "flecktarn.jpg"
BANNER_PATH = BASE_DIR / "drone_banner.png"

# Speicherordner für hochgeladene Bilder
SAVED_IMAGES_DIR = BASE_DIR / "saved_images"
SAVED_IMAGES_DIR.mkdir(exist_ok=True)

# Speicherordner für Korrekturen (Feedback)
FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES_DIR = FEEDBACK_DIR / "images"
FEEDBACK_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_CSV = FEEDBACK_DIR / "feedback.csv"
TRAINING_STATS_PATH = FEEDBACK_DIR / "training_stats.json"

FEEDBACK_FIELDS = [
    "id",
    "timestamp",
    "image_file",
    "predicted",
    "correct",
    "confidence",
    "hash",
    "source",
]

IMAGE_SIZE = (224, 224)


# ==========================================
# HILFSFUNKTIONEN (Session)
# ==========================================

def clear_prediction_cache():

    for key in list(st.session_state.keys()):

        if key.endswith("_scores"):
            st.session_state.pop(key, None)


# ==========================================
# MODELL-DOWNLOAD (EuroSAT)
# ==========================================

def ensure_eurosat_model():
    """Lädt das EuroSAT-Modell von Hugging Face, falls nicht vorhanden."""
    if not EUROSAT_MODEL_PATH.exists():
        with st.spinner("EuroSAT-Modell wird von Hugging Face heruntergeladen …"):
            urllib.request.urlretrieve(EUROSAT_MODEL_URL, EUROSAT_MODEL_PATH)
    if not EUROSAT_LABELS_PATH.exists():
        EUROSAT_LABELS_PATH.write_text("\n".join(EUROSAT_LABELS), encoding="utf-8")


ensure_eurosat_model()


# ==========================================
# AKTIVES MODELL
# ==========================================

def active_model_path() -> Path:
    """Gelerntes Modell > EuroSAT > altes Modell."""
    if MODEL_LEARNED_PATH.exists():
        return MODEL_LEARNED_PATH
    if EUROSAT_MODEL_PATH.exists():
        return EUROSAT_MODEL_PATH
    return LEGACY_MODEL_PATH


def active_labels_path() -> Path:
    if MODEL_LEARNED_PATH.exists() or EUROSAT_MODEL_PATH.exists():
        return EUROSAT_LABELS_PATH
    return LEGACY_LABELS_PATH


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
                rgba(12, 17, 11, 0.78),
                rgba(12, 17, 11, 0.78)
            ),
            url("data:image/jpeg;base64,{image_data}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    """

else:
    background_css = "background-color: #252c22;"


# ==========================================
# DESIGN
# ==========================================

st.markdown(f"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --olive: #89965d;
    --olive-bright: #bdc98b;
    --panel: rgba(25, 31, 23, 0.96);
    --text: #eef0e7;
    --muted: #a8ad9e;
    --line: #46503b;
}}

.stApp {{
    {background_css}
    color: var(--text);
    font-family: 'Inter', sans-serif;
}}

.block-container {{
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}}

h1, h2, h3 {{
    font-family: 'Barlow Condensed', sans-serif !important;
    letter-spacing: 0.7px;
}}

.panel {{
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 21px;
    margin-bottom: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,.25);
}}

.panel-title {{
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 12px;
    color: #f0f2e8;
}}

.metric-label {{
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 1.6px;
    font-weight: 700;
}}

.prediction {{
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 36px;
    color: var(--olive-bright);
    margin-top: 4px;
}}

.badge-learned {{
    display: inline-block;
    background: #3c4a2a;
    border: 1px solid #89965d;
    color: #dbe6b8;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 8px;
}}

.badge-confirm {{
    display: inline-block;
    background: #2b3a24;
    border: 1px solid #6f8a4a;
    color: #cfe0a8;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 8px;
}}

.small-note {{
    font-size: 12px;
    color: var(--muted);
}}

div[data-testid="stFileUploader"] {{
    background: #252c22;
    border: 1px dashed #89965d;
    border-radius: 13px;
    padding: 14px;
}}

.stButton > button {{
    background: #89965d;
    color: #11150f;
    border: 0;
    border-radius: 9px;
    font-weight: 700;
}}

.stButton > button:hover {{
    background: #b1bd82;
    color: #10140e;
}}

.stProgress > div > div > div > div {{
    background-color: #a3ad73;
}}

div[data-testid="stImage"] img {{
    border-radius: 10px;
}}

hr {{
    border-color: #41483a;
}}

footer {{
    visibility: hidden;
}}

</style>
""", unsafe_allow_html=True)


# ==========================================
# BANNER
# ==========================================

if BANNER_PATH.exists():

    st.image(
        str(BANNER_PATH),
        use_container_width=True
    )

else:

    st.warning("drone_banner.png wurde nicht gefunden.")


# ==========================================
# MODELL LADEN
# ==========================================

@st.cache_resource
def load_model(path_string):

    return tf.keras.models.load_model(
        path_string,
        compile=False
    )


def last_dense_index(model):

    for index in range(len(model.layers) - 1, -1, -1):

        if isinstance(model.layers[index], tf.keras.layers.Dense):
            return index

    return len(model.layers) - 1


def build_prefix(model, cut, freeze=False):

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))

    x = inputs
    used = []

    for layer in model.layers[:cut]:

        if isinstance(layer, tf.keras.layers.InputLayer):
            continue

        if freeze:
            layer.trainable = False

        x = layer(x)
        used.append(layer)

    return inputs, x, used


@st.cache_resource
def get_embedder(path_string):

    model = load_model(path_string)

    cut = max(last_dense_index(model), 1)

    try:

        inputs, output, _ = build_prefix(model, cut)

        embedder = tf.keras.Model(inputs, output)

        embedder.predict(
            np.zeros((1, 224, 224, 3), dtype=np.float32),
            verbose=0
        )

        return "deep", embedder

    except Exception:
        return "pixel", None


# ==========================================
# LABELS LADEN
# ==========================================

def _read_label_file(path: Path):

    labels = []

    if not path.exists():
        return labels

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            parts = line.split(maxsplit=1)

            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1])
            else:
                labels.append(line)

    return labels


@st.cache_data(show_spinner=False)
def load_labels():

    labels = _read_label_file(active_labels_path())

    for extra in _read_label_file(EXTRA_LABELS_PATH):

        if extra not in labels:
            labels.append(extra)

    return labels


def add_extra_label(label: str):

    known = load_labels()

    if label in known:
        return

    with open(EXTRA_LABELS_PATH, "a", encoding="utf-8") as file:
        file.write(label + "\n")

    load_labels.clear()


# ==========================================
# BILD-HASH (Perceptual Difference Hash)
# ==========================================

def image_dhash(image: Image.Image, size: int = 8) -> str:

    small = image.convert("L").resize(
        (size + 1, size),
        Image.LANCZOS
    )

    pixels = np.asarray(small, dtype=np.int16)

    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()

    return np.packbits(bits).tobytes().hex()


def hash_distance(hash_a: str, hash_b: str) -> int:

    try:
        bytes_a = bytes.fromhex(hash_a)
        bytes_b = bytes.fromhex(hash_b)
    except ValueError:
        return 999

    return sum(bin(a ^ b).count("1") for a, b in zip(bytes_a, bytes_b))


# ==========================================
# FEEDBACK SPEICHER
# ==========================================

def load_feedback():

    if not FEEDBACK_CSV.exists():
        return []

    rows = []

    with open(FEEDBACK_CSV, "r", encoding="utf-8", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if not row.get("correct"):
                continue

            if not (FEEDBACK_IMAGES_DIR / row.get("image_file", "")).exists():
                continue

            rows.append(row)

    return rows


def append_feedback(row: dict):

    new_file = not FEEDBACK_CSV.exists()

    with open(FEEDBACK_CSV, "a", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=FEEDBACK_FIELDS)

        if new_file:
            writer.writeheader()

        writer.writerow(row)


def delete_feedback(feedback_id: str):

    rows = load_feedback()
    keep = []

    for row in rows:

        if row["id"] == feedback_id:
            (FEEDBACK_IMAGES_DIR / row["image_file"]).unlink(missing_ok=True)
        else:
            keep.append(row)

    with open(FEEDBACK_CSV, "w", encoding="utf-8", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=FEEDBACK_FIELDS)
        writer.writeheader()

        for row in keep:
            writer.writerow(row)


def store_feedback(image, predicted, correct, confidence, source):

    feedback_id = uuid.uuid4().hex[:12]

    filename = f"fb_{feedback_id}.jpg"

    image.convert("RGB").save(
        FEEDBACK_IMAGES_DIR / filename,
        quality=92
    )

    append_feedback({
        "id": feedback_id,
        "timestamp": str(int(time.time())),
        "image_file": filename,
        "predicted": predicted,
        "correct": correct,
        "confidence": f"{confidence:.2f}",
        "hash": image_dhash(image),
        "source": source,
    })

    return feedback_id


# ==========================================
# VORVERARBEITUNG & VORHERSAGE
# ==========================================

def preprocess(image: Image.Image):

    resized = image.convert("RGB").resize(IMAGE_SIZE)

    array = np.asarray(resized, dtype=np.float32)

    # EuroSAT / ViT-Normalisierung: (pixel / 127.5) - 1.0
    # entspricht rescale=1/255, mean=0.5, std=0.5
    array = (array / 127.5) - 1.0

    return np.expand_dims(array, axis=0)


def predict_scores(image, model, labels, base_count):

    raw = model.predict(preprocess(image), verbose=0)[0]

    # Falls das Modell Logits statt Softmax-Wahrscheinlichkeiten liefert:
    # negative Werte oder Summe deutlich ungleich 1 → Softmax anwenden.
    raw = np.asarray(raw, dtype=np.float32).flatten()

    if np.any(raw < 0) or not (0.95 <= float(raw.sum()) <= 1.05):

        raw = tf.nn.softmax(raw).numpy()

    scores = np.zeros(len(labels), dtype=np.float32)

    n = min(len(raw), len(labels))
    scores[:n] = raw[:n]

    total = float(scores.sum())

    if total > 0:
        scores = scores / total

    return scores


def pixel_descriptor(image):

    small = image.convert("RGB").resize((32, 32), Image.BILINEAR)

    array = np.asarray(small, dtype=np.float32) / 255.0

    parts = [array.mean(axis=2).flatten()]

    for channel in range(3):

        histogram, _ = np.histogram(
            array[:, :, channel],
            bins=8,
            range=(0.0, 1.0)
        )

        histogram = histogram.astype(np.float32)
        total = float(histogram.sum())

        parts.append(histogram / total if total else histogram)

    vector = np.concatenate(parts)
    vector = vector - vector.mean()

    norm = float(np.linalg.norm(vector))

    return vector / norm if norm else vector


def embed_image(image, embedder_kind, embedder):

    if embedder_kind != "deep" or embedder is None:
        return pixel_descriptor(image)

    vector = embedder.predict(preprocess(image), verbose=0)[0]

    vector = np.asarray(vector, dtype=np.float32).flatten()

    norm = float(np.linalg.norm(vector))

    return vector / norm if norm else vector


# ==========================================
# KORREKTUR-ERINNERUNG
# ==========================================

def lookup_correction(image, embedder_kind, embedder, feedback, threshold):

    if not feedback:
        return None

    if embedder_kind != "deep":
        threshold = max(0.60, threshold - 0.12)

    current_hash = image_dhash(image)

    best_dupe = None

    for row in feedback:

        distance = hash_distance(current_hash, row["hash"])

        if distance <= 8:

            if best_dupe is None or distance < best_dupe[0]:
                best_dupe = (distance, row)

    if best_dupe is not None:
        return {
            "type": "dupe",
            "label": best_dupe[1]["correct"],
            "similarity": 1.0,
            "row": best_dupe[1],
        }

    query = embed_image(image, embedder_kind, embedder)

    scored = []

    for row in feedback[:400]:

        path = FEEDBACK_IMAGES_DIR / row["image_file"]

        try:
            other = Image.open(path).convert("RGB")
        except Exception:
            continue

        similarity = float(
            np.dot(query, embed_image(other, embedder_kind, embedder))
        )

        scored.append((similarity, row))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)

    top = scored[:5]

    best_similarity, best_row = top[0]

    if best_similarity < threshold:
        return None

    votes = {}

    for similarity, row in top:

        if similarity < threshold - 0.05:
            continue

        votes[row["correct"]] = votes.get(row["correct"], 0) + similarity

    winner = max(votes, key=votes.get)

    if winner != best_row["correct"]:

        winner_similarity = max(
            similarity for similarity, row in top if row["correct"] == winner
        )

    else:
        winner_similarity = best_similarity

    return {
        "type": "knn",
        "label": winner,
        "similarity": winner_similarity,
        "row": best_row,
    }


# ==========================================
# NACHTRAINIEREN
# ==========================================

def augment(image: Image.Image, count: int = 8):

    variants = [image]

    width, height = image.size

    for _ in range(count):

        variant = image

        if random.random() < 0.5:
            variant = variant.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() < 0.6:
            variant = variant.rotate(
                random.uniform(-18, 18),
                resample=Image.BICUBIC,
                expand=False
            )

        if random.random() < 0.6:
            factor = random.uniform(0.78, 0.98)
            crop_w = int(width * factor)
            crop_h = int(height * factor)
            left = random.randint(0, width - crop_w)
            top = random.randint(0, height - crop_h)
            variant = variant.crop((left, top, left + crop_w, top + crop_h))
            variant = variant.resize((width, height), Image.BICUBIC)

        if random.random() < 0.5:
            variant = ImageEnhance.Brightness(variant).enhance(
                random.uniform(0.8, 1.2)
            )

        if random.random() < 0.4:
            variant = ImageEnhance.Contrast(variant).enhance(
                random.uniform(0.85, 1.15)
            )

        variants.append(variant.convert("RGB"))

    return variants


def finetune(all_labels, feedback, epochs=14):

    labels = list(all_labels)

    base_path = active_model_path()
    base_model = tf.keras.models.load_model(str(base_path), compile=False)

    dense_index = last_dense_index(base_model)

    inputs, x, frozen_layers = build_prefix(
        base_model,
        dense_index,
        freeze=True
    )

    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    output = tf.keras.layers.Dense(len(labels), activation="softmax")(x)

    model = tf.keras.Model(inputs, output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    images, targets = [], []

    for row in feedback:

        if row["correct"] not in labels:
            continue

        target = labels.index(row["correct"])

        try:
            original = Image.open(
                FEEDBACK_IMAGES_DIR / row["image_file"]
            ).convert("RGB")
        except Exception:
            continue

        for variant in augment(original):

            images.append(preprocess(variant)[0])
            targets.append(target)

    if not images:
        raise ValueError("Keine verwertbaren Korrektur-Bilder gefunden.")

    x_train = np.stack(images).astype(np.float32)
    y_train = np.array(targets, dtype=np.int32)

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=min(8, max(2, len(x_train))),
        verbose=0,
    )

    accuracy = float(history.history["accuracy"][-1])

    if len(feedback) >= 8:

        unfrozen = 0

        for layer in reversed(frozen_layers):

            if unfrozen >= 12:
                break

            if layer.__class__.__name__ == "BatchNormalization":
                continue

            layer.trainable = True
            unfrozen += 1

        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        history = model.fit(
            x_train,
            y_train,
            epochs=4,
            batch_size=min(8, max(2, len(x_train))),
            verbose=0,
        )

        accuracy = float(history.history["accuracy"][-1])

    model.save(MODEL_LEARNED_PATH)

    TRAINING_STATS_PATH.write_text(json.dumps({
        "accuracy": accuracy,
        "samples": len(feedback),
        "augmented": len(x_train),
        "classes": len(labels),
        "timestamp": int(time.time()),
    }))

    st.cache_resource.clear()

    return accuracy, len(x_train)


# ==========================================
# HAUPTBEREICH
# ==========================================

left, right = st.columns(
    [1.05, 1.35],
    gap="large"
)


# ==========================================
# LINKE SEITE
# ==========================================

with left:

    st.html("""
    <div class="panel">
        <div class="panel-title">01 / BILDEINGABE</div>
    </div>
    """)

    st.write(
        "Lade ein Bild hoch, das von deinem "
        "EuroSAT-Modell analysiert werden soll."
    )

    uploaded_file = st.file_uploader(
        "Bild auswählen",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

    st.html("""
    <p class="small-note">
        Unterstützte Formate: JPG, JPEG, PNG, WEBP
    </p>
    """)

    feedback_count = len(load_feedback())

    learned_model_active = MODEL_LEARNED_PATH.exists()

    st.html(f"""
    <div class="panel">
        <div class="panel-title">02 / MODELLSTATUS</div>

        <p>
            <span style="color:#b9c78a;">●</span>
            Aktives Modell:
            <b>{"gelerntes Modell" if learned_model_active else "EuroSAT (ViT)"}</b>
        </p>

        <p>
            <span style="color:#b9c78a;">●</span>
            Gelernte Korrekturen: <b>{feedback_count}</b>
        </p>

        <p>
            <span style="color:#b9c78a;">●</span>
            Klassen:
            <b>10 EuroSAT-Kategorien</b>
        </p>

        <p class="small-note">
            Eingabegröße: 224 × 224 Pixel
        </p>
    </div>
    """)

    if feedback_count > 0:

        st.session_state["learn_threshold"] = st.slider(
            "Empfindlichkeit der Erinnerung",
            min_value=0.70,
            max_value=0.99,
            value=st.session_state.get("learn_threshold", 0.88),
            step=0.01,
            help=(
                "Niedrig = mehr ähnliche Bilder werden übernommen, "
                "höher = nur sehr ähnliche Bilder."
            )
        )


# ==========================================
# RECHTE SEITE
# ==========================================

with right:

    st.html("""
    <div class="panel">
        <div class="panel-title">03 / ANALYSEERGEBNIS</div>
    </div>
    """)

    if uploaded_file is None:

        st.info(
            "Lade links ein Bild hoch, "
            "um die Klassifizierung zu starten."
        )

    else:

        image = Image.open(uploaded_file).convert("RGB")

        image_hash = image_dhash(image)

        state_key = f"fb_{image_hash}"

        st.image(
            image,
            caption="Hochgeladenes Bild",
            use_container_width=True
        )

        if st.button(
            "📥 Bild im App-Speicher speichern",
            use_container_width=True
        ):

            extension = Path(uploaded_file.name).suffix.lower()

            if extension not in [".jpg", ".jpeg", ".png", ".webp"]:
                extension = ".jpg"

            filename = f"image_{uuid.uuid4().hex[:10]}{extension}"

            (SAVED_IMAGES_DIR / filename).write_bytes(
                uploaded_file.getvalue()
            )

            st.success(
                f"Bild erfolgreich gespeichert: {filename}"
            )

        st.divider()

        try:

            model = load_model(str(active_model_path()))

            labels = load_labels()

            base_labels = _read_label_file(active_labels_path())

            scores_key = state_key + "_scores"

            if scores_key not in st.session_state:

                st.session_state[scores_key] = predict_scores(
                    image,
                    model,
                    labels,
                    len(base_labels)
                ).tolist()

            scores = np.array(
                st.session_state[scores_key],
                dtype=np.float32
            )

            if len(scores) != len(labels):
                scores = predict_scores(
                    image,
                    model,
                    labels,
                    len(base_labels)
                )

            model_index = int(np.argmax(scores))
            model_label = labels[model_index]
            model_confidence = float(scores[model_index]) * 100

            try:
                embedder_kind, embedder = get_embedder(
                    str(active_model_path())
                )
            except Exception:
                embedder_kind, embedder = "pixel", None

            feedback_rows = load_feedback()

            threshold = st.session_state.get("learn_threshold", 0.88)

            correction = lookup_correction(
                image,
                embedder_kind,
                embedder,
                feedback_rows,
                threshold
            )

            final_label = model_label
            final_confidence = model_confidence
            learned_note = None

            if correction is not None:

                if correction["type"] == "dupe":
                    final_label = correction["label"]
                    final_confidence = 100.0
                    learned_note = "dieses Bild wurde bereits korrigiert"

                elif (
                    correction["label"] != model_label
                    and correction["similarity"] >= threshold
                ):
                    final_label = correction["label"]
                    final_confidence = correction["similarity"] * 100
                    learned_note = (
                        f"ähnliches Bild gelernt "
                        f"(Ähnlichkeit {correction['similarity'] * 100:.0f}%)"
                    )

            if learned_note:

                st.html(
                    '<span class="badge-learned">'
                    'AUS DEINER KORREKTUR GELERNT</span>'
                )

            else:

                st.html(
                    '<span class="badge-confirm">'
                    'VORHERSAGE DES EUROSAT-MODELLS</span>'
                )

            st.html("""
            <div class="metric-label">
                WAHRSCHEINLICHSTE KLASSE
            </div>
            """)

            st.html(f"""
            <div class="prediction">{final_label}</div>

            <p class="small-note">
                Konfidenz: <b>{final_confidence:.1f}%</b>
                {f"· {learned_note}" if learned_note else ""}
            </p>
            """)

            if learned_note and final_label != model_label:

                st.html(f"""
                <p class="small-note">
                    Das Modell selbst sagte:
                    <b>{model_label}</b> ({model_confidence:.1f}%)
                </p>
                """)

            st.divider()

            st.markdown("**War diese Vorhersage richtig?**")

            saved_key = state_key + "_saved"
            wrong_key = state_key + "_wrong"

            if st.session_state.get(saved_key):

                st.success(
                    f"Danke! Gespeichert als: "
                    f"{st.session_state[saved_key]}"
                )

                if st.button("Weiteres Feedback geben"):
                    st.session_state.pop(saved_key, None)
                    st.session_state.pop(wrong_key, None)
                    st.rerun()

            else:

                col_yes, col_no = st.columns(2)

                if col_yes.button(
                    "✅ War richtig",
                    use_container_width=True
                ):

                    store_feedback(
                        image,
                        final_label,
                        final_label,
                        final_confidence,
                        "bestaetigt"
                    )

                    st.session_state[saved_key] = final_label
                    st.rerun()

                if col_no.button(
                    "❌ War falsch",
                    use_container_width=True
                ):

                    st.session_state[wrong_key] = True

                if st.session_state.get(wrong_key):

                    options = labels + ["➕ Neue Kategorie anlegen"]

                    default_index = (
                        options.index(final_label)
                        if final_label in options else 0
                    )

                    choice = st.selectbox(
                        "In welche Kategorie gehört das Bild wirklich?",
                        options=options,
                        index=default_index
                    )

                    new_label = ""

                    if choice == "➕ Neue Kategorie anlegen":

                        new_label = st.text_input(
                            "Name der neuen Kategorie",
                            placeholder="z. B. Panzer"
                        )

                    target_label = (
                        new_label.strip()
                        if choice == "➕ Neue Kategorie anlegen"
                        else choice
                    )

                    if st.button(
                        "💾 Korrektur speichern und KI beibringen",
                        use_container_width=True
                    ):

                        if not target_label:

                            st.warning("Bitte einen Kategorienamen eingeben.")

                        else:

                            add_extra_label(target_label)

                            store_feedback(
                                image,
                                final_label,
                                target_label,
                                final_confidence,
                                "korrigiert"
                            )

                            clear_prediction_cache()

                            st.session_state[saved_key] = target_label
                            st.rerun()

            st.divider()

            st.markdown("**Wahrscheinlichkeiten aller Klassen**")

            order = np.argsort(scores)[::-1]

            for index in order:

                if scores[index] <= 0.0005:
                    continue

                percentage = float(scores[index]) * 100

                st.write(
                    f"{labels[index]} — {percentage:.1f}%"
                )

                st.progress(
                    float(np.clip(scores[index], 0, 1))
                )

        except Exception as error:

            st.error(
                f"Das Modell konnte nicht ausgeführt werden: {error}"
            )


# ==========================================
# 04 / BILDERGALERIE
# ==========================================

st.divider()

st.html("""
<div class="panel">
    <div class="panel-title">
        04 / GESPEICHERTE BILDER
    </div>

    <p class="small-note">
        Deine gespeicherten Bilder in der Drone Vision AI App.
    </p>
</div>
""")

saved_images = sorted(
    [
        file for file in SAVED_IMAGES_DIR.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ],
    key=lambda file: file.stat().st_mtime,
    reverse=True
)

if not saved_images:

    st.info(
        "Noch keine Bilder gespeichert. "
        "Lade ein Bild hoch und klicke auf 'Bild im App-Speicher speichern'."
    )

else:

    st.write(
        f"**{len(saved_images)} gespeicherte Bilder**"
    )

    gallery_columns = st.columns(3)

    for index, image_path in enumerate(saved_images):

        with gallery_columns[index % 3]:

            gallery_image = Image.open(image_path)

            st.image(
                gallery_image,
                use_container_width=True
            )

            st.caption(image_path.name)


# ==========================================
# 05 / TRAINING MIT KORREKTUREN
# ==========================================

st.divider()

st.html("""
<div class="panel">
    <div class="panel-title">
        05 / KI MIT DEINEN KORREKTUREN TRAINIEREN
    </div>

    <p class="small-note">
        Jede Korrektur wird sofort gespeichert. Gleiche und ähnliche Bilder
        werden ab jetzt richtig erkannt. Mit "Modell nachtrainieren" passt
        sich zusätzlich der Klassifikator dauerhaft an.
    </p>
</div>
""")

feedback_rows = load_feedback()

if not feedback_rows:

    st.info(
        "Noch keine Korrekturen vorhanden. "
        "Analysiere ein Bild und klicke auf '❌ War falsch', "
        "um der KI etwas beizubringen."
    )

else:

    per_class = {}

    for row in feedback_rows:
        per_class[row["correct"]] = per_class.get(row["correct"], 0) + 1

    metric_a, metric_b, metric_c = st.columns(3)

    metric_a.metric("Korrekturen gesamt", len(feedback_rows))
    metric_b.metric("Kategorien betroffen", len(per_class))
    metric_c.metric(
        "Gelerntes Modell",
        "aktiv" if MODEL_LEARNED_PATH.exists() else "inaktiv"
    )

    try:
        active_kind, _ = get_embedder(str(active_model_path()))
    except Exception:
        active_kind = "pixel"

    st.html(f"""
    <p class="small-note">
        Merkmals-Erkennung:
        <b>{"Netz" if active_kind == "deep" else "Pixel-Fallback"}</b>
    </p>
    """)

    with st.expander("Verteilung der Korrekturen"):

        for label, count in sorted(
            per_class.items(),
            key=lambda item: item[1],
            reverse=True
        ):
            st.write(f"{label} — {count}")

    train_col, export_col = st.columns(2)

    with train_col:

        if st.button(
            "🧠 Modell mit Korrekturen nachtrainieren",
            use_container_width=True
        ):

            with st.spinner("Modell wird trainiert ..."):

                try:

                    accuracy, sample_count = finetune(
                        load_labels(),
                        feedback_rows
                    )

                    clear_prediction_cache()

                    st.success(
                        f"Training abgeschlossen. "
                        f"Trainings-Genauigkeit: {accuracy * 100:.1f}% "
                        f"auf {sample_count} angereicherten Bildern."
                    )

                    st.cache_data.clear()
                    st.rerun()

                except Exception as error:

                    st.error(f"Training fehlgeschlagen: {error}")

    with export_col:

        buffer = io.BytesIO()

        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:

            if FEEDBACK_CSV.exists():
                archive.write(FEEDBACK_CSV, "feedback.csv")

            for row in feedback_rows:

                path = FEEDBACK_IMAGES_DIR / row["image_file"]

                if path.exists():
                    archive.write(path, f"images/{row['image_file']}")

            if MODEL_LEARNED_PATH.exists():
                archive.write(MODEL_LEARNED_PATH, "keras_model_learned.h5")

        st.download_button(
            "📦 Korrekturen + Modell als ZIP sichern",
            data=buffer.getvalue(),
            file_name="drone_vision_feedback.zip",
            mime="application/zip",
            use_container_width=True
        )

    if TRAINING_STATS_PATH.exists():

        stats = json.loads(TRAINING_STATS_PATH.read_text())

        st.html(f"""
        <p class="small-note">
            Letztes Training: {stats.get("samples", 0)} Korrekturen ·
            Trainings-Genauigkeit {stats.get("accuracy", 0) * 100:.1f}% ·
            {stats.get("classes", 0)} Klassen
        </p>
        """)

    with st.expander("Korrekturen ansehen und löschen"):

        for row in reversed(feedback_rows[-60:]):

            row_col, info_col, del_col = st.columns([1, 3, 1])

            with row_col:

                path = FEEDBACK_IMAGES_DIR / row["image_file"]

                if path.exists():
                    st.image(str(path), use_container_width=True)

            with info_col:

                st.write(f"**{row['correct']}**")

                st.html(f"""
                <p class="small-note">
                    vorher: {row["predicted"]} ·
                    {row["source"]}
                </p>
                """)

            with del_col:

                if st.button("🗑️", key=f"del_{row['id']}"):

                    delete_feedback(row["id"])

                    clear_prediction_cache()
                    st.rerun()

    st.divider()

    if st.button("Alle Korrekturen und gelerntes Modell zurücksetzen"):

        for row in load_feedback():
            (FEEDBACK_IMAGES_DIR / row["image_file"]).unlink(missing_ok=True)

        FEEDBACK_CSV.unlink(missing_ok=True)
        MODEL_LEARNED_PATH.unlink(missing_ok=True)
        TRAINING_STATS_PATH.unlink(missing_ok=True)
        EXTRA_LABELS_PATH.unlink(missing_ok=True)

        st.cache_resource.clear()
        st.cache_data.clear()
        clear_prediction_cache()

        st.rerun()


# ==========================================
# FOOTER
# ==========================================

st.html("""
<div style="
    text-align:center;
    color:#a0a68f;
    font-size:11px;
    margin-top:25px;
    letter-spacing:1px;
">
    DRONE VISION AI · EUROSAT EDITION
    <br>
    AI IMAGE CLASSIFICATION SYSTEM
    <br><br>
    EDUCATIONAL PROJECT · MODEL PREDICTIONS MAY BE INCORRECT
</div>
""")
