"""
Train soil classification and yield prediction models.
Run this script once before starting the Flask app.
Expects dataset ZIP at: Soil types.zip  OR  folder: Soil types/
"""

import os, zipfile, pickle
import numpy as np
import cv2
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Config ────────────────────────────────────────────────────────────────────
ZIP_PATH    = "Soil types.zip"
DATASET_DIR = "Soil types"
IMG_SIZE    = (224, 224)
SOIL_CLASSES = ["Black Soil", "Red Soil", "Sandy Soil", "Clay Soil"]

# ── 1. Extract ZIP if needed ──────────────────────────────────────────────────
if not os.path.isdir(DATASET_DIR):
    if os.path.isfile(ZIP_PATH):
        print(f"Extracting {ZIP_PATH} ...")
        with zipfile.ZipFile(ZIP_PATH, "r") as z:
            z.extractall(".")
        print("Extraction complete.")
    else:
        print(f"[WARN] Dataset not found at '{ZIP_PATH}' or '{DATASET_DIR}'.")
        print("       Generating synthetic data for demo purposes.")

# ── 2. Feature extraction ─────────────────────────────────────────────────────
def extract_features(img_path):
    """Return 9-dim feature vector: mean+std of H, S, V channels."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    features = []
    for ch in cv2.split(hsv):
        features += [ch.mean(), ch.std(), float(np.percentile(ch, 50))]
    return features

# ── 3. Load dataset ───────────────────────────────────────────────────────────
X, y = [], []

if os.path.isdir(DATASET_DIR):
    for label in os.listdir(DATASET_DIR):
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(folder):
            continue
        count = 0
        for fname in os.listdir(folder):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            feats = extract_features(os.path.join(folder, fname))
            if feats:
                X.append(feats)
                y.append(label)
                count += 1
        print(f"  {label}: {count} images loaded")

# ── 4. Synthetic fallback (if no real data) ───────────────────────────────────
if len(X) < 20:
    print("Using synthetic data for soil model training ...")
    rng = np.random.default_rng(42)
    # Approximate HSV signatures per soil type
    profiles = {
        "Black Soil":  ([10,  8,  30], [5, 4, 10]),
        "Red Soil":    ([10, 80, 100], [5, 15, 20]),
        "Sandy Soil":  ([25, 40, 180], [8, 10, 25]),
        "Clay Soil":   ([20, 50,  90], [6, 12, 15]),
    }
    for soil, (mu, sigma) in profiles.items():
        for _ in range(200):
            feat = []
            for m, s in zip(mu, sigma):
                ch = rng.normal(m, s, IMG_SIZE[0] * IMG_SIZE[1]).clip(0, 255)
                feat += [ch.mean(), ch.std(), float(np.median(ch))]
            X.append(feat)
            y.append(soil)

X = np.array(X, dtype=np.float32)
y = [str(label) for label in y]   # ensure plain str, not np.str_
le = LabelEncoder()
y_enc = le.fit_transform(y)

print(f"\nTotal samples: {len(X)}, Classes: {list(le.classes_)}")

# ── 5. Train soil classifier ──────────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf.fit(X_tr, y_tr)
acc = accuracy_score(y_te, clf.predict(X_te))
print(f"Soil classifier accuracy: {acc*100:.1f}%")

with open("model_soil.pkl", "wb") as f:
    pickle.dump({"model": clf, "label_encoder": le}, f)
print("Saved model_soil.pkl")

# ── 6. Yield prediction model (synthetic) ────────────────────────────────────
# Features: [soil_encoded, temperature, rainfall]  → yield (tons/hectare)
YIELD_MAP = {
    "Black Soil":  (3.5, 0.04),
    "Red Soil":    (2.8, 0.03),
    "Sandy Soil":  (2.0, 0.025),
    "Clay Soil":   (4.0, 0.05),
}
rng2 = np.random.default_rng(0)
Xy, yy = [], []
for soil, (base, slope) in YIELD_MAP.items():
    enc_val = int(le.transform([str(soil)])[0])
    for _ in range(300):
        temp     = rng2.uniform(15, 40)
        rainfall = rng2.uniform(200, 1500)
        noise    = rng2.normal(0, 0.2)
        yld      = base + slope * rainfall + 0.01 * temp + noise
        Xy.append([enc_val, temp, rainfall])
        yy.append(max(0, yld))

reg = LinearRegression()
reg.fit(Xy, yy)
print(f"Yield model R²: {reg.score(Xy, yy):.3f}")

with open("model_yield.pkl", "wb") as f:
    pickle.dump({"model": reg, "label_encoder": le}, f)
print("Saved model_yield.pkl")
print("\nTraining complete. You can now run: python app.py")
